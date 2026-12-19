//! Local fixed-tick replay. Games record simulation input after action mapping. The
//! adapter restores the redacted tick-zero save and advances the same headless simulation
//! used by the game. Hardware events, render timing and debug controls stay out of the log.
use crate::{BuildProvenanceV1, CommentJsonV1, redact_save_json, sha256_hex};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Cursor, Read, Write},
    path::Path,
};

const SAVE: &str = "starting_save_redacted.json";
const JOURNAL: &str = "session_journal.jsonl";
pub const DIGEST_INTERVAL: u64 = 60;

/// What a replay stopped by its cancel token reports, whichever verifier ran it: Studio Play's
/// (`engine_editor::replay`) or an isolated debugger pin's (`engine_mcp`).
pub const REPLAY_CANCELLED: &str = "Replay cancelled";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionHeader {
    pub schema_version: u32,
    pub fixed_hz: u32,
    pub session_seed: u64,
    pub encounter_seed: u64,
    pub starting_unix_secs: i64,
    pub starting_area: String,
    pub build: BuildProvenanceV1,
}
impl SessionHeader {
    fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 || self.fixed_hz == 0 {
            Err("Unsupported replay version or fixed tick rate".into())
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TickRecord {
    tick: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    intents: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    digest: Option<String>,
}
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Row {
    Header(SessionHeader),
    Tick(TickRecord),
}

pub use engine_core::digest::canonical_digest;

pub struct JournalWriter<W> {
    output: W,
    previous: Option<Value>,
    tick: u64,
    failed: bool,
}
fn append(writer: &mut impl Write, row: &Row) -> Result<(), String> {
    let mut bytes = serde_json::to_vec(row).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    writer
        .write_all(&bytes)
        .and_then(|_| writer.flush())
        .map_err(|e| e.to_string())
}
impl<W: Write> JournalWriter<W> {
    pub fn new(mut output: W, header: SessionHeader) -> Result<Self, String> {
        header.validate()?;
        append(&mut output, &Row::Header(header))?;
        Ok(Self {
            output,
            previous: None,
            tick: 0,
            failed: false,
        })
    }
    /// Call after *each* consecutive simulation tick, starting at one. Provide the
    /// mapped frame input as an object and intents in their original dispatch order.
    /// Only changed inputs, one-shot intents and 60-tick checkpoints are persisted.
    pub fn record(
        &mut self,
        tick: u64,
        input: &Value,
        intents: &[Value],
        state: impl FnOnce() -> Result<Value, String>,
    ) -> Result<(), String> {
        if self.failed {
            return Err("Journal previously failed during a write".into());
        }
        if self.tick.checked_add(1) != Some(tick) || !input.is_object() {
            return Err(format!("Invalid replay tick {tick} or frame input object"));
        }
        let changed = self.previous.as_ref() != Some(input);
        let digest = if tick.is_multiple_of(DIGEST_INTERVAL) {
            Some(canonical_digest(state()?)?)
        } else {
            None
        };
        if changed || !intents.is_empty() || digest.is_some() {
            let row = TickRecord {
                tick,
                input: changed.then(|| input.clone()),
                intents: intents.to_vec(),
                digest,
            };
            if let Err(e) = append(&mut self.output, &Row::Tick(row)) {
                self.failed = true;
                return Err(e);
            }
            if changed {
                self.previous = Some(input.clone());
            }
        }
        self.tick = tick;
        Ok(())
    }
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn output(&self) -> &W {
        &self.output
    }
    pub fn into_inner(self) -> W {
        self.output
    }
}

impl JournalWriter<File> {
    /// Create the two session files consumed by the local pin exporter. A collision
    /// with a previously recorded session is an error.
    pub fn create(
        dir: &Path,
        header: SessionHeader,
        save: &Value,
        allowed_keys: &[&str],
    ) -> Result<Self, String> {
        header.validate()?;
        let bytes =
            serde_json::to_vec(&redact_save_json(save, allowed_keys)).map_err(|e| e.to_string())?;
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let save_path = dir.join(SAVE);
        let saved = {
            let mut file = File::create_new(&save_path).map_err(|e| e.to_string())?;
            file.write_all(&bytes).map_err(|e| e.to_string())
        };
        let result = saved.and_then(|()| {
            let journal = dir.join(JOURNAL);
            let out = File::create_new(&journal).map_err(|e| e.to_string())?;
            Self::new(out, header).inspect_err(|_| {
                let _ = fs::remove_file(&journal);
            })
        });
        if result.is_err() {
            let _ = fs::remove_file(save_path);
        }
        result
    }
}

/// Adapter for an adopting game's deterministic simulation (no renderer or live transport).
pub trait ReplayGame: Sized {
    fn step(&mut self, tick: u64, input: &Value, intents: &[Value]) -> Result<(), String>;
    fn canonical_state(&self) -> Result<Value, String>;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayReport {
    pub simulated_ticks: u64,
    pub verified_checkpoints: u64,
}

fn read_row(reader: &mut impl BufRead, buf: &mut String) -> Result<Option<Row>, String> {
    buf.clear();
    if reader.read_line(buf).map_err(|e| e.to_string())? == 0 {
        return Ok(None);
    }
    serde_json::from_str(buf)
        .map(Some)
        .map_err(|e| format!("Invalid replay journal: {e}"))
}

/// Verify the entire journal prefix captured when a pin was created. Require a digest
/// at every completed 60th tick and report the first divergent state.
pub fn verify<G: ReplayGame>(
    save: impl Read,
    mut journal: impl BufRead,
    through_tick: u64,
    restore: impl FnOnce(&SessionHeader, Value) -> Result<G, String>,
) -> Result<(G, ReplayReport), String> {
    let mut line = String::new();
    let Some(Row::Header(header)) = read_row(&mut journal, &mut line)? else {
        return Err("Missing replay header".into());
    };
    header.validate()?;
    let mut game = restore(
        &header,
        serde_json::from_reader(save).map_err(|e| e.to_string())?,
    )?;
    let mut report = ReplayReport::default();
    let mut input = None;
    let mut next = read_row(&mut journal, &mut line)?;
    for tick in 1..=through_tick {
        let record = match &next {
            Some(Row::Header(_)) => return Err("Unexpected second replay header".into()),
            Some(Row::Tick(r)) if r.tick < tick => {
                return Err(format!("Non-monotonic replay row at tick {}", r.tick));
            }
            Some(Row::Tick(r)) if r.tick == tick => {
                let Some(Row::Tick(r)) = next.take() else {
                    unreachable!()
                };
                next = read_row(&mut journal, &mut line)?;
                Some(r)
            }
            _ => None,
        };
        if let Some(value) = record.as_ref().and_then(|r| r.input.as_ref()) {
            if !value.is_object() {
                return Err(format!("Invalid frame input at tick {tick}"));
            }
            input = Some(value.clone());
        }
        let held = input.as_ref().ok_or("Missing first frame input")?;
        let intents = record.as_ref().map_or(&[][..], |r| r.intents.as_slice());
        game.step(tick, held, intents)?;
        let expected = record.as_ref().and_then(|r| r.digest.as_deref());
        if tick.is_multiple_of(DIGEST_INTERVAL) {
            let expected =
                expected.ok_or_else(|| format!("Missing state digest at tick {tick}"))?;
            let actual = canonical_digest(game.canonical_state()?)?;
            if expected != actual {
                return Err(format!(
                    "Replay diverged at tick {tick}: expected {expected}, got {actual}"
                ));
            }
            report.verified_checkpoints += 1;
        } else if expected.is_some() {
            return Err(format!("Unexpected state digest at tick {tick}"));
        }
        report.simulated_ticks = tick;
    }
    if next.is_some() {
        return Err("Journal has records after the pinned fixed tick".into());
    }
    Ok((game, report))
}

/// Replay a pin from its exported directory or the live session. For a live session,
/// consume only the byte prefixes and hashes frozen in comment.json.
pub fn verify_pin<G: ReplayGame>(
    pin: &Path,
    session: Option<&Path>,
    restore: impl FnOnce(&SessionHeader, Value) -> Result<G, String>,
) -> Result<(G, ReplayReport), String> {
    let file = File::open(pin.join("comment.json")).map_err(|e| e.to_string())?;
    let comment: CommentJsonV1 =
        serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
    let read = |name: &str| -> Result<Vec<u8>, String> {
        let art = comment
            .artifacts
            .iter()
            .find(|a| a.filename == name)
            .ok_or_else(|| format!("Pin lacks {name}"))?;
        let local = pin.join(name);
        let path = if local.is_file() {
            local
        } else {
            session.unwrap_or(pin).join(name)
        };
        let mut bytes = Vec::new();
        File::open(path)
            .and_then(|f| f.take(art.bytes).read_to_end(&mut bytes))
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 != art.bytes || sha256_hex(&bytes) != art.sha256 {
            return Err(format!("Pinned {name} size or digest mismatch"));
        }
        Ok(bytes)
    };
    verify(
        Cursor::new(read(SAVE)?),
        Cursor::new(read(JOURNAL)?),
        comment.paused_at_fixed_tick,
        restore,
    )
}
