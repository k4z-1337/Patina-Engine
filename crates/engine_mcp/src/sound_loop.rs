//! `sound_loop`: Studio's loop tab over MCP. It reads, checks and saves a track's loop points
//! with the code the loop tab runs ([`engine_sprite::project::sound_loop`]): the same sidecar,
//! limits, refusals and words. Each save this session made can be undone, newest first.
use crate::schema::{Access, Tool};
use crate::session::failure;
use engine_sprite::project::sound_loop;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// Loop saves `undo` can take back, as Studio's loop tab keeps its loop history.
const MAX_SAVES: usize = 128;

/// One loop save this session made: the sidecar text it replaced (`None` when there was none)
/// and the text it wrote.
struct Saved {
    sound: String,
    before: Option<String>,
    after: String,
}

#[derive(Default)]
pub(crate) struct Loops {
    saved: Vec<Saved>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Op {
    Read,
    Set,
    Undo,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    op: Op,
    path: Option<String>,
    #[serde(rename = "loop")]
    range: Option<[u64; 2]>,
    expected_revision: Option<String>,
    #[serde(default)]
    dry_run: bool,
}

/// A loop-tab refusal, in the loop tab's words, pointed at the argument it concerns.
fn refused(message: String, path: &str) -> Value {
    failure(
        "sound_loop_refused",
        message,
        path,
        "Use a project WAV or Ogg Vorbis track within export's limits, with readable metadata, and a loop inside the track.",
    )
}

fn required<'a, T>(value: Option<&'a T>, name: &str) -> Result<&'a T, Value> {
    value.ok_or_else(|| {
        failure(
            "missing_argument",
            format!("`{name}` is required for this op"),
            name,
            "Pass it as the sound_loop schema describes.",
        )
    })
}

impl Loops {
    /// Runs one `sound_loop` call on the project at `root`. Returns the result and, for a change
    /// written to disk, the label to record in the audit log.
    pub(crate) fn call(
        &mut self,
        root: &Path,
        args: Value,
        writable: bool,
    ) -> Result<(Value, Option<String>), Value> {
        let a: Args = crate::session::arguments(args)?;
        if !a.dry_run && !matches!(a.op, Op::Read) && !writable {
            return Err(failure(
                "permission_denied",
                "This session has read permission",
                "session",
                "The project owner can launch with --write to grant edits; dry_run previews need none.",
            ));
        }
        match a.op {
            Op::Read => {
                let path = required(a.path.as_ref(), "path")?;
                let track = sound_loop::read(root, path).map_err(|e| refused(e, "path"))?;
                let sound = &track.sound;
                Ok((
                    json!({"path": path, "sample_rate": sound.sample_rate, "channels": sound.channels,
                        "frames": sound.frames(), "duration_secs": sound.duration_secs(),
                        "loop": track.range(), "revision": sound_loop::revision(track.metadata.as_deref())}),
                    None,
                ))
            }
            Op::Set => {
                let path = required(a.path.as_ref(), "path")?;
                let range = *required(a.range.as_ref(), "loop")?;
                let expected = required(a.expected_revision.as_ref(), "expected_revision")?;
                let track = sound_loop::read(root, path).map_err(|e| refused(e, "path"))?;
                let revision = sound_loop::revision(track.metadata.as_deref());
                if *expected != revision {
                    let mut v = failure(
                        "revision_conflict",
                        "Audio metadata changed on disk",
                        "expected_revision",
                        "Read the track again and set its loop against the current revision.",
                    );
                    v["expected"] = json!(expected);
                    v["actual"] = json!(revision);
                    return Err(v);
                }
                sound_loop::check(range, track.sound.frames()).map_err(|e| refused(e, "loop"))?;
                let before = track.range();
                if a.dry_run {
                    return Ok((
                        json!({"path": path, "before": before, "loop": range, "revision": revision, "dry_run": true}),
                        None,
                    ));
                }
                let after = sound_loop::save(root, path, track.metadata.as_deref(), range)
                    .map_err(|e| refused(e, "path"))?;
                let revision = sound_loop::revision(Some(&after));
                if self.saved.len() == MAX_SAVES {
                    self.saved.remove(0);
                }
                self.saved.push(Saved {
                    sound: path.clone(),
                    before: track.metadata,
                    after,
                });
                Ok((
                    json!({"path": path, "before": before, "loop": range, "revision": revision, "dry_run": false}),
                    Some(format!("Edit loop points · {path}")),
                ))
            }
            Op::Undo => {
                let Some(last) = self.saved.last() else {
                    return Err(failure(
                        "nothing_to_undo",
                        "This session has saved no loop points to undo",
                        "op",
                        "Undo takes back this session's own sound_loop saves, newest first.",
                    ));
                };
                let path = last.sound.clone();
                let revision = sound_loop::revision(last.before.as_deref());
                if !a.dry_run {
                    sound_loop::restore(root, &last.sound, &last.after, last.before.as_deref())
                        .map_err(|e| refused(e, "path"))?;
                    self.saved.pop();
                }
                Ok((
                    json!({"path": path, "revision": revision, "dry_run": a.dry_run}),
                    (!a.dry_run).then(|| format!("Undo loop points · {path}")),
                ))
            }
        }
    }
}

pub(crate) fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "sound_loop",
        description: "Studio's loop tab: read a track's loop (sample frames) and revision, set it against that revision, or undo this session's last set. Supports dry_run.",
        access: Access::PreviewOrWrite,
        input: json!({"type":"object","properties":{"op":{"enum":["read","set","undo"]},"path":{"type":"string"},
            "loop":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2},
            "expected_revision":{"type":"string"},"dry_run":{"type":"boolean"}},
            "required":["op"],"additionalProperties":false}),
    }]
}
