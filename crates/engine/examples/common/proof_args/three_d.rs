//! Proof startup options for the authored 3D player. Include this file next
//! to the shared proof_args module. Neither parser loads assets or opens files.

use super::proof_args::{StartupError, decimal};
use std::path::PathBuf;

pub const MAX_PROOF_TICKS: u64 = 1_000_000;
pub const MAX_PROOF_CHECKPOINTS: u32 = 16;

const SMOKE: &str = "--smoke-ticks";
const FREEZE: &str = "--freeze-tick";
const DIGEST: &str = "--digest-ticks";
const CAPTURE: &str = "--capture";
const WEB_FREEZE: &str = "freeze_tick";
const WEB_DIGEST: &str = "digest_ticks";

#[derive(Debug, PartialEq, Eq)]
pub enum Mode {
    Live,
    Smoke(u64),
    /// Native callers must create this output exclusively. Web callers capture
    /// the presented canvas and have no local path.
    Freeze {
        tick: u64,
        capture: Option<PathBuf>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub struct ProofArgs {
    pub mode: Mode,
    pub digest_ticks: Vec<u64>,
}

fn tick(path: &'static str, value: &str) -> Result<u64, StartupError> {
    decimal(value).filter(|&v| v <= MAX_PROOF_TICKS).ok_or_else(|| {
        StartupError::invalid(path, "an ASCII decimal tick in 0..=1000000", value,
            "Use 0 or a positive integer up to 1000000 without signs, spaces or leading zeroes.")
    })
}

fn checkpoints(path: &'static str, value: &str) -> Result<Vec<u64>, StartupError> {
    let mut result = Vec::new();
    for (index, part) in (0u32..).zip(value.split(',')) {
        if index == MAX_PROOF_CHECKPOINTS {
            return Err(StartupError::invalid(
                path,
                "at most 16 checkpoints",
                "more than 16",
                "Split the list across separate runs.",
            ));
        }
        let n = tick(path, part)?;
        if result.last().is_some_and(|&prev| n <= prev) {
            return Err(StartupError::invalid(
                path,
                "strictly increasing checkpoints",
                value,
                "Remove duplicate ticks and list the rest in ascending order.",
            ));
        }
        result.push(n);
    }
    Ok(result)
}

fn finish(
    mode: Mode,
    requested: Option<Vec<u64>>,
    path: &'static str,
) -> Result<ProofArgs, StartupError> {
    let digest_ticks = match mode {
        Mode::Live => requested.unwrap_or_default(),
        Mode::Smoke(n) => {
            let ticks = requested.unwrap_or_else(|| vec![n]);
            if let Some(&last) = ticks.last()
                && last > n
            {
                return Err(StartupError::invalid(
                    path,
                    "last checkpoint at or before the smoke limit",
                    last.to_string(),
                    "Reduce the last checkpoint or increase --smoke-ticks.",
                ));
            }
            ticks
        }
        Mode::Freeze { tick, .. } => {
            let ticks = requested.unwrap_or_else(|| vec![tick]);
            if ticks != [tick] {
                return Err(StartupError::invalid(
                    path,
                    "only the frozen tick",
                    format!("{ticks:?}"),
                    "Omit the digest list or request only the frozen tick.",
                ));
            }
            ticks
        }
    };
    Ok(ProofArgs { mode, digest_ticks })
}

fn once<T>(slot: &mut Option<T>, path: &'static str, value: T) -> Result<(), StartupError> {
    if slot.is_some() {
        return Err(StartupError::invalid(
            path,
            "one occurrence",
            "duplicate",
            "Supply this option only once.",
        ));
    }
    *slot = Some(value);
    Ok(())
}

/// Native arguments after the executable name. Read with args_os to keep the
/// original capture path and report malformed ticks without a UTF-8 panic.
pub fn parse_native(
    args: impl IntoIterator<Item = impl AsRef<std::ffi::OsStr>>,
) -> Result<ProofArgs, StartupError> {
    let (mut smoke, mut freeze, mut capture, mut requested) = (None, None, None, None);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let flag = match arg.as_ref().to_str() {
            Some(SMOKE) => SMOKE,
            Some(FREEZE) => FREEZE,
            Some(DIGEST) => DIGEST,
            Some(CAPTURE) => CAPTURE,
            _ => {
                return Err(StartupError::invalid(
                    "argv",
                    "--smoke-ticks, --freeze-tick, --capture or --digest-ticks",
                    arg.as_ref().to_string_lossy(),
                    "Remove unknown options and pass each value separately.",
                ));
            }
        };
        let raw = args
            .next()
            .filter(|a| !a.as_ref().as_encoded_bytes().starts_with(b"--"))
            .ok_or_else(|| {
                StartupError::invalid(
                    flag,
                    "a value after this flag",
                    "missing",
                    "Supply the value as the next argument.",
                )
            })?;
        let value = raw.as_ref();
        if flag == CAPTURE {
            if value.to_str().is_some_and(|v| v.trim().is_empty())
                || value.as_encoded_bytes().contains(&0)
            {
                return Err(StartupError::invalid(
                    CAPTURE,
                    "a nonblank output path",
                    "invalid path",
                    "Give a new file name for the captured frame.",
                ));
            }
            once(&mut capture, flag, PathBuf::from(value))?;
            continue;
        }
        let value = value.to_str().ok_or_else(|| {
            StartupError::invalid(
                flag,
                "ASCII tick digits",
                "non-UTF-8 input",
                "Use ASCII decimal tick numbers.",
            )
        })?;
        match flag {
            SMOKE => once(&mut smoke, flag, tick(flag, value)?)?,
            FREEZE => once(&mut freeze, flag, tick(flag, value)?)?,
            _ => once(&mut requested, flag, checkpoints(flag, value)?)?,
        }
    }
    let mode = match (smoke, freeze, capture) {
        (Some(_), Some(_), _) => {
            return Err(StartupError::invalid(
                FREEZE,
                "a rendered run",
                SMOKE,
                "Choose state-only smoke or a frozen capture.",
            ));
        }
        (_, None, Some(_)) => {
            return Err(StartupError::invalid(
                CAPTURE,
                "a matching --freeze-tick",
                "no freeze tick",
                "Add --freeze-tick N or remove --capture.",
            ));
        }
        (None, Some(_), None) => {
            return Err(StartupError::invalid(
                CAPTURE,
                "one output path for a frozen frame",
                "missing",
                "Add --capture PATH.",
            ));
        }
        (None, Some(tick), Some(path)) => Mode::Freeze {
            tick,
            capture: Some(path),
        },
        (Some(n), None, None) => Mode::Smoke(n),
        (None, None, None) => Mode::Live,
    };
    finish(mode, requested, DIGEST)
}

fn hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

// Decode one form field, once, after splitting at the raw separators. Leave a
// malformed percent sign visible so it cannot turn an invalid tick into a number.
fn decode(raw: &str) -> String {
    let mut bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    while let Some((&byte, rest)) = bytes.split_first() {
        if let [b'%', high, low, tail @ ..] = bytes
            && let (Some(h), Some(l)) = (hex(*high), hex(*low))
        {
            out.push(h * 16 + l);
            bytes = tail;
        } else {
            out.push(if byte == b'+' { b' ' } else { byte });
            bytes = rest;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Parse raw window.location.search, with its optional leading question mark.
/// Unrelated application parameters are outside the proof namespace.
pub fn parse_browser(search: &str) -> Result<ProofArgs, StartupError> {
    let (mut freeze, mut requested) = (None, None);
    let query = search.strip_prefix('?').unwrap_or(search);
    for field in query.split('&') {
        let (key, raw) = field.split_once('=').unwrap_or((field, ""));
        let name = decode(key);
        match name.as_str() {
            WEB_FREEZE => once(&mut freeze, WEB_FREEZE, tick(WEB_FREEZE, &decode(raw))?)?,
            WEB_DIGEST => once(
                &mut requested,
                WEB_DIGEST,
                checkpoints(WEB_DIGEST, &decode(raw))?,
            )?,
            other
                if other.starts_with("proof_")
                    || [WEB_FREEZE, WEB_DIGEST].iter().any(|&key| {
                        other.trim_start().strip_prefix(key).is_some_and(|suffix| {
                            suffix.is_empty()
                                || suffix
                                    .starts_with(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        })
                    }) =>
            {
                return Err(StartupError::invalid(
                    "query",
                    "digest_ticks or freeze_tick",
                    name,
                    "Use an exact proof key with one value.",
                ));
            }
            _ => {}
        }
    }
    let mode = freeze.map_or(Mode::Live, |tick| Mode::Freeze {
        tick,
        capture: None,
    });
    finish(mode, requested, WEB_DIGEST)
}
