//! Shared, GPU-free proof argument grammar for the exported players.
//! Call before starting a window, loading a scene or emitting a ready marker.

/// The same failure can be printed for a CLI or serialized for a web startup error.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
pub struct StartupError {
    pub code: &'static str,
    pub path: &'static str,
    pub expected: &'static str,
    pub got: String,
    pub hint: &'static str,
}

impl StartupError {
    pub(super) fn invalid(
        path: &'static str,
        expected: &'static str,
        got: impl Into<String>,
        hint: &'static str,
    ) -> Self {
        Self {
            code: "invalid_input",
            path,
            expected,
            got: got.into(),
            hint,
        }
    }
}

impl std::fmt::Display for StartupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "code={} path={} expected={} got={:?}. {}",
            self.code, self.path, self.expected, self.got, self.hint
        )
    }
}

/// Canonical ASCII unsigned decimal, including zero. Rust's integer parser alone
/// would also accept a leading plus sign or redundant zeroes.
pub fn decimal(text: &str) -> Option<u64> {
    if text.is_empty()
        || text.len() > 20
        || (text.len() > 1 && text.starts_with('0'))
        || !text.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    text.parse().ok()
}

/// Scan the 2D player's arguments after the executable name. The existing 2D
/// movement, menu, interaction and destruction parsers own their other flags.
pub fn smoke_ticks(
    args: impl IntoIterator<Item = impl AsRef<std::ffi::OsStr>>,
) -> Result<Option<u64>, StartupError> {
    const FLAG: &str = "--smoke-ticks";
    let invalid = |got: &str| {
        StartupError::invalid(
            FLAG,
            "one --smoke-ticks N where N is an unsigned decimal u64",
            got,
            "Pass a separate number with no sign, whitespace or leading zeroes, or omit the flag for live play.",
        )
    };
    let mut args = args.into_iter();
    let mut ticks = None;
    while let Some(arg) = args.next() {
        let flag = arg.as_ref();
        if flag == FLAG {
            if ticks.is_some() {
                return Err(invalid("duplicate flag"));
            }
            let raw = args.next().ok_or_else(|| invalid("missing value"))?;
            let value = raw
                .as_ref()
                .to_str()
                .ok_or_else(|| invalid("non-UTF-8 value"))?;
            ticks = Some(decimal(value).ok_or_else(|| invalid(value))?);
        } else if flag.as_encoded_bytes().starts_with(FLAG.as_bytes()) {
            return Err(invalid("malformed flag"));
        }
    }
    Ok(ticks)
}
