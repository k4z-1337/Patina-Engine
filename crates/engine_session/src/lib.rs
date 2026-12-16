//! Rendezvous and local transport for Patina's shared live session (ADR-0014 Phase 1).
//!
//! One host per canonical project root serves several clients on this machine. The host binds
//! a local endpoint and writes a record, named by a digest of the root, into a per-user folder
//! only that user can read: the endpoint and a random per-session token. A client reads the
//! record, connects, and the two prove to each other that they hold the token without sending
//! it (each answers the other's random challenge with an HMAC-SHA-256 under the token), so a
//! process that took over a dead host's endpoint learns nothing and is refused. The host then
//! answers with one line, accepting or refusing, and the connection carries the client's
//! protocol.
//!
//! The token is a same-user guard, not authentication of people. Transport is a Unix domain
//! socket on Unix and a named pipe on Windows that rejects remote clients (`windows.rs`). It is
//! never TCP or a loopback port, which any local process or a browser page could reach. On any
//! other platform hosting is refused plainly, and clients never find a host.
//!
//! Editor tooling only. No runtime crate depends on this crate, and it never links into a
//! shipped game or the Wasm build.
#![forbid(unsafe_code)]
#![cfg(not(target_family = "wasm"))]

use serde::{Deserialize, Serialize};
use std::{
    fmt,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

/// The environment variable that overrides the per-user session folder (tests use it so they
/// never touch the user's own folder). It must name a folder only this user can read.
pub const SESSION_DIR_ENV: &str = "PATINA_SESSION_DIR";
/// The record's `format`, and the version this build writes and reads.
pub const RECORD_FORMAT: &str = "patina.session_record";
pub const RECORD_VERSION: u32 = 1;
/// Version 3 adds the bridge's lease heartbeat control line. A version 2 host would
/// parse it as an invalid request and a version 2 bridge would never renew a lease.
/// Both sides still use version 2's challenge and proof and [`END_OF_INPUT`] line.
pub const HANDSHAKE_VERSION: u32 = 3;
/// The line a client sends after its last frame. The host answers everything before it, then
/// closes the connection: the end of input a pipe cannot signal by half-closing. It is not
/// JSON, so no MCP frame is ever this line.
pub const END_OF_INPUT: &[u8] = b"\0patina-session-end\n";
/// The longest handshake line either side reads, in bytes.
const MAX_HANDSHAKE: u64 = 4096;
#[cfg(any(unix, windows))]
/// How long either side waits for the other's handshake line.
const HANDSHAKE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// A structured failure: a stable code, what went wrong, and what to do about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionError {
    pub code: String,
    pub message: String,
    pub hint: String,
}

impl SessionError {
    pub fn new(code: &str, message: impl Into<String>, hint: &str) -> Self {
        Self {
            code: code.to_owned(),
            message: message.into(),
            hint: hint.to_owned(),
        }
    }
    fn io(code: &str, what: &str, e: &io::Error, hint: &str) -> Self {
        Self::new(code, format!("{what}: {e}"), hint)
    }
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}). {}", self.message, self.code, self.hint)
    }
}

impl std::error::Error for SessionError {}

/// What a client asks of the host, sent as the connection's first line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hello {
    pub version: u32,
    /// The client's random challenge, 32 hex digits, that the host proves the token against.
    pub challenge: String,
    /// The grant the client was launched with. The host refuses a grant it does not hold
    /// itself, rather than quietly narrowing it.
    pub write: bool,
    pub execute: bool,
    /// The map the client was launched on, project-relative and `/`-separated, if it named one.
    pub scene: Option<String>,
}

/// The host's answer to a [`Hello`] it accepted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Welcome {
    /// The map the session holds, project-relative and `/`-separated.
    pub scene: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    format: String,
    version: u32,
    /// The canonical project root, for people reading the folder; the file name is its digest.
    root: String,
    endpoint: PathBuf,
    token: String,
}

/// The per-user folder holding session records and endpoints: [`SESSION_DIR_ENV`] if set,
/// else `$XDG_RUNTIME_DIR/patina`, else `~/.patina/sessions` on Unix and
/// `%LOCALAPPDATA%\Patina\sessions` on Windows. Nothing is created here.
///
/// # Errors
/// No folder can be named: none of those variables is set.
pub fn session_dir() -> Result<PathBuf, SessionError> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    if let Some(dir) = var(SESSION_DIR_ENV) {
        return Ok(PathBuf::from(dir));
    }
    if cfg!(windows) {
        if let Some(local) = var("LOCALAPPDATA") {
            return Ok(Path::new(&local).join("Patina").join("sessions"));
        }
    } else {
        if let Some(runtime) = var("XDG_RUNTIME_DIR") {
            return Ok(Path::new(&runtime).join("patina"));
        }
        if let Some(home) = var("HOME") {
            return Ok(Path::new(&home).join(".patina").join("sessions"));
        }
    }
    Err(SessionError::new(
        "session_dir_unknown",
        "No per-user folder for shared sessions could be named",
        "Set PATINA_SESSION_DIR to a folder only you can read.",
    ))
}

/// The name a project root's record and endpoint share: the first 24 hex digits of the
/// SHA-256 of the canonical root's bytes.
pub fn key(canonical_root: &Path) -> String {
    let mut hex = engine_core::digest::sha256_hex(canonical_root.as_os_str().as_encoded_bytes());
    hex.truncate(24);
    hex
}

fn same_token(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

fn new_token() -> Result<String, SessionError> {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes).map_err(|e| {
        SessionError::new(
            "session_token_failed",
            format!("Could not draw a random session token: {e}"),
            "Check the operating system's random source, then start the host again.",
        )
    })?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// Reads one line of at most [`MAX_HANDSHAKE`] bytes a byte at a time, so nothing after it is
/// consumed: the connection's protocol starts on the next byte.
fn read_line(mut stream: impl Read) -> io::Result<Vec<u8>> {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        if stream.read(&mut byte)? == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the connection closed during the handshake",
            ));
        }
        if byte[0] == b'\n' {
            return Ok(line);
        }
        line.push(byte[0]);
        if u64::try_from(line.len()).unwrap_or(u64::MAX) > MAX_HANDSHAKE {
            return Err(io::Error::other("handshake line exceeds 4 KiB"));
        }
    }
}

/// A fresh challenge (or pipe nonce): 128 random bits as 32 hex digits.
fn new_challenge() -> Result<String, SessionError> {
    let mut c = new_token()?;
    c.truncate(32);
    Ok(c)
}

fn is_challenge(c: &str) -> bool {
    c.len() == 32 && c.bytes().all(|b| b.is_ascii_hexdigit())
}

/// What `role` (`host` or `client`) sends to prove it holds `token`: HMAC-SHA-256 under the
/// token of both challenges, labelled with the role so neither side's proof is the other's.
fn proof(token: &str, role: &str, client: &str, host: &str) -> String {
    let message = format!("patina-session {role}\n{client}\n{host}");
    engine_core::digest::hmac_sha256(token.as_bytes(), message.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The host's side of the handshake: reads the client's [`Hello`], proves the token against its
/// challenge, and checks the client's proof in turn.
///
/// # Errors
/// The hello is missing, malformed or of another version, or the client's proof is wrong.
#[cfg(any(unix, windows))]
fn host_handshake<S>(stream: &mut S, token: &str) -> Result<Hello, SessionError>
where
    for<'a> &'a mut S: Read + Write,
{
    let bad = |message: String| {
        SessionError::new(
            "session_handshake_failed",
            message,
            "Attach with a `patina-mcp --stdio` of the same Patina build as the host.",
        )
    };
    let line = read_line(&mut *stream).map_err(|e| bad(e.to_string()))?;
    let value: serde_json::Value =
        serde_json::from_slice(&line).map_err(|e| bad(format!("Unreadable session hello: {e}")))?;
    // The version first, so a client of another build is told so, not that its hello is odd.
    let version = value.get("version").and_then(serde_json::Value::as_u64);
    if version != Some(u64::from(HANDSHAKE_VERSION)) {
        return Err(bad(format!(
            "The client speaks session handshake version {}, this host {HANDSHAKE_VERSION}",
            version.map_or_else(|| "(none)".to_owned(), |v| v.to_string())
        )));
    }
    let hello: Hello =
        serde_json::from_value(value).map_err(|e| bad(format!("Unreadable session hello: {e}")))?;
    if !is_challenge(&hello.challenge) {
        return Err(bad("The client's challenge is not 32 hex digits".to_owned()));
    }
    let ours = new_challenge()?;
    write_line(
        &mut *stream,
        &serde_json::json!({
            "challenge": ours,
            "proof": proof(token, "host", &hello.challenge, &ours),
        }),
    )
    .map_err(|e| bad(e.to_string()))?;
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Proof {
        proof: String,
    }
    let line = read_line(&mut *stream).map_err(|e| bad(e.to_string()))?;
    let theirs: Proof =
        serde_json::from_slice(&line).map_err(|e| bad(format!("Unreadable session proof: {e}")))?;
    if !same_token(
        &theirs.proof,
        &proof(token, "client", &hello.challenge, &ours),
    ) {
        return Err(SessionError::new(
            "session_token_mismatch",
            "The client's session token is not this host's",
            "Attach again: the host may have restarted since the client read its record.",
        ));
    }
    Ok(hello)
}

/// How a client's handshake ended short of a welcome.
enum Unanswered {
    /// The host closed the connection without a word: it is gone, or going.
    Gone,
    Refused(SessionError),
}

/// The client's side of the handshake up to the host's proof: sends the hello and checks the
/// host holds `token`. `Ok` carries the host's challenge, which the client's proof answers.
fn verify_host<S>(stream: &mut S, token: &str, hello: &Hello) -> Result<String, Unanswered>
where
    for<'a> &'a mut S: Read + Write,
{
    let failed = |e: io::Error| {
        Unanswered::Refused(SessionError::io(
            "session_handshake_failed",
            "The session host did not answer the handshake",
            &e,
            "The host may be stuck: stop it, or wait for it to finish, then attach again.",
        ))
    };
    write_line(&mut *stream, hello).map_err(failed)?;
    let answer = match read_line(&mut *stream) {
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Err(Unanswered::Gone),
        r => r.map_err(failed)?,
    };
    let answer: serde_json::Value =
        serde_json::from_slice(&answer).map_err(|e| failed(io::Error::other(e)))?;
    if answer["ok"] == false {
        return Err(Unanswered::Refused(refusal(&answer)));
    }
    let challenge = answer["challenge"].as_str().unwrap_or_default();
    let shown = answer["proof"].as_str().unwrap_or_default();
    if !is_challenge(challenge)
        || !same_token(shown, &proof(token, "host", &hello.challenge, challenge))
    {
        return Err(Unanswered::Refused(SessionError::new(
            "session_host_unverified",
            "The process serving this project's session endpoint could not prove it holds the session's token",
            "Another program may have taken a stopped host's endpoint. Start the host again; it publishes a fresh endpoint.",
        )));
    }
    Ok(challenge.to_owned())
}

/// The client's whole handshake: the host's proof, the client's, then the host's answer.
fn client_handshake<S>(
    stream: &mut S,
    token: &str,
    request: &Request,
) -> Result<Welcome, Unanswered>
where
    for<'a> &'a mut S: Read + Write,
{
    let hello = Hello {
        version: HANDSHAKE_VERSION,
        challenge: new_challenge().map_err(Unanswered::Refused)?,
        write: request.write,
        execute: request.execute,
        scene: request.scene.clone(),
    };
    let host = verify_host(stream, token, &hello)?;
    let failed = |e: io::Error| {
        Unanswered::Refused(SessionError::io(
            "session_handshake_failed",
            "The session host did not answer the handshake",
            &e,
            "The host may be stuck: stop it, or wait for it to finish, then attach again.",
        ))
    };
    write_line(
        &mut *stream,
        &serde_json::json!({"proof": proof(token, "client", &hello.challenge, &host)}),
    )
    .map_err(failed)?;
    let answer: serde_json::Value =
        serde_json::from_slice(&read_line(&mut *stream).map_err(failed)?)
            .map_err(|e| failed(io::Error::other(e)))?;
    if answer["ok"] == true {
        let scene = answer["scene"].as_str().unwrap_or_default().to_owned();
        return Ok(Welcome { scene });
    }
    Err(Unanswered::Refused(refusal(&answer)))
}

/// Whether a host that proves it holds `token` serves `endpoint`. A process that only holds
/// the endpoint, or a host's instance still closing, is not one.
#[cfg(windows)]
fn is_live(endpoint: &Path, token: &str) -> bool {
    let Ok(mut stream) = transport::connect(endpoint) else {
        return false;
    };
    let Ok(challenge) = new_challenge() else {
        return false;
    };
    let hello = Hello {
        version: HANDSHAKE_VERSION,
        challenge,
        write: false,
        execute: false,
        scene: None,
    };
    let live = verify_host(&mut stream, token, &hello).is_ok();
    let _ = stream.shutdown(std::net::Shutdown::Both);
    live
}

fn refusal(answer: &serde_json::Value) -> SessionError {
    let text = |k: &str| answer[k].as_str().unwrap_or_default().to_owned();
    SessionError {
        code: text("code"),
        message: text("message"),
        hint: text("hint"),
    }
}

fn write_line(mut stream: impl Write, value: &impl Serialize) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    stream.write_all(&bytes)?;
    stream.flush()
}

/// What [`Endpoint::accept`] returns once the endpoint is closed.
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
fn closed() -> io::Error {
    io::Error::new(
        io::ErrorKind::ConnectionAborted,
        "the session endpoint is closed",
    )
}

#[cfg(unix)]
mod transport {
    use super::*;
    use std::{
        fs,
        os::unix::{
            fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
            net::{UnixListener, UnixStream},
        },
    };

    pub type Stream = UnixStream;

    /// The longest endpoint path this host binds. Unix socket paths are limited to about
    /// 104 bytes (macOS) or 108 (Linux); a longer one is refused, not truncated.
    const MAX_ENDPOINT: usize = 100;

    /// Checks what a client trusts before it connects: the session folder, if there is one,
    /// is a real folder no other user can read, the record is a regular file only its owner can
    /// read, and its endpoint, once read, is this folder's own for this root. `Ok(false)`: no
    /// folder.
    pub fn check_client(
        dir: &Path,
        record: &Path,
        endpoint: Option<&Path>,
    ) -> Result<bool, SessionError> {
        match fs::symlink_metadata(dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
            _ => check_private_dir(dir)?,
        }
        let unsafe_record = |why: String| {
            SessionError::new(
                "session_record_unsafe",
                why,
                "Remove the record, then start the host again; it writes a fresh one.",
            )
        };
        match fs::symlink_metadata(record) {
            Err(_) => return Ok(true),
            Ok(m) if !m.is_file() => {
                return Err(unsafe_record(format!(
                    "{} is not a regular file",
                    record.display()
                )));
            }
            Ok(m) if m.permissions().mode() & 0o077 != 0 => {
                return Err(unsafe_record(format!(
                    "{} can be read by other users",
                    record.display()
                )));
            }
            Ok(_) => {}
        }
        let own = record.with_extension("sock");
        if let Some(endpoint) = endpoint
            && endpoint != own
        {
            return Err(unsafe_record(format!(
                "{} names the endpoint {}, not {}",
                record.display(),
                endpoint.display(),
                own.display()
            )));
        }
        Ok(true)
    }

    /// Checks an existing session folder is a real folder no other user can read.
    fn check_private_dir(dir: &Path) -> Result<(), SessionError> {
        let hint = "Set PATINA_SESSION_DIR to a folder only you can read.";
        match fs::symlink_metadata(dir) {
            Err(e) => Err(SessionError::io(
                "session_dir_failed",
                "Could not read the session folder",
                &e,
                hint,
            )),
            Ok(m) if !m.is_dir() => Err(SessionError::new(
                "session_dir_unsafe",
                format!("{} is not a folder", dir.display()),
                hint,
            )),
            Ok(m) if m.permissions().mode() & 0o077 != 0 => Err(SessionError::new(
                "session_dir_unsafe",
                format!(
                    "{} can be read by other users (mode {:o})",
                    dir.display(),
                    m.permissions().mode() & 0o777
                ),
                "Run `chmod 700` on it, or set PATINA_SESSION_DIR to a folder only you can read.",
            )),
            Ok(_) => Ok(()),
        }
    }

    /// Creates the session folder for this user only, or checks that an existing one is a
    /// real folder no other user can read.
    fn ensure_private_dir(dir: &Path) -> Result<(), SessionError> {
        match fs::symlink_metadata(dir) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)
                .map_err(|e| {
                    SessionError::io(
                        "session_dir_failed",
                        "Could not create the session folder",
                        &e,
                        "Set PATINA_SESSION_DIR to a folder only you can read.",
                    )
                }),
            _ => check_private_dir(dir),
        }
    }

    /// A bound host endpoint and its published record. Dropping it removes both (the record
    /// only while it is still this host's).
    pub struct Endpoint {
        listener: UnixListener,
        token: String,
        socket: PathBuf,
        record: PathBuf,
        closed: std::sync::atomic::AtomicBool,
    }

    impl Endpoint {
        /// Binds the endpoint for `canonical_root` and publishes its record. A record left by
        /// a host that is gone is replaced.
        ///
        /// # Errors
        /// A live host already serves the root, the session folder is unsafe, or binding or
        /// writing the record fails.
        pub fn bind(canonical_root: &Path) -> Result<Self, SessionError> {
            Self::bind_in(&session_dir()?, canonical_root)
        }

        /// [`Self::bind`] with the session folder `dir`.
        ///
        /// # Errors
        /// As [`Self::bind`].
        pub fn bind_in(dir: &Path, canonical_root: &Path) -> Result<Self, SessionError> {
            ensure_private_dir(dir)?;
            let key = key(canonical_root);
            let socket = dir.join(format!("{key}.sock"));
            let record = dir.join(format!("{key}.json"));
            if socket.as_os_str().len() > MAX_ENDPOINT {
                return Err(SessionError::new(
                    "session_path_too_long",
                    format!(
                        "The session endpoint {} is longer than {MAX_ENDPOINT} bytes",
                        socket.display()
                    ),
                    "Set PATINA_SESSION_DIR to a shorter folder only you can read.",
                ));
            }
            if fs::symlink_metadata(&socket).is_ok() {
                if UnixStream::connect(&socket).is_ok() {
                    return Err(SessionError::new(
                        "session_already_hosted",
                        format!(
                            "Another Patina host already serves {}",
                            canonical_root.display()
                        ),
                        "Attach to it with `patina-mcp --stdio`, or stop that host first.",
                    ));
                }
                // Left by a host that is gone.
                fs::remove_file(&socket).map_err(|e| {
                    SessionError::io(
                        "session_bind_failed",
                        "Could not remove a stale session endpoint",
                        &e,
                        "Remove it by hand, then start the host again.",
                    )
                })?;
            }
            let listener = UnixListener::bind(&socket).map_err(|e| {
                SessionError::io(
                    "session_bind_failed",
                    "Could not bind the session endpoint",
                    &e,
                    "Check the session folder is writable, then start the host again.",
                )
            })?;
            let endpoint = Self {
                listener,
                token: new_token()?,
                socket,
                record,
                closed: std::sync::atomic::AtomicBool::new(false),
            };
            fs::set_permissions(&endpoint.socket, fs::Permissions::from_mode(0o600))
                .and_then(|()| endpoint.publish(canonical_root))
                .map_err(|e| {
                    SessionError::io(
                        "session_bind_failed",
                        "Could not publish the session record",
                        &e,
                        "Check the session folder is writable, then start the host again.",
                    )
                })?;
            Ok(endpoint)
        }

        fn publish(&self, canonical_root: &Path) -> io::Result<()> {
            let record = Record {
                format: RECORD_FORMAT.to_owned(),
                version: RECORD_VERSION,
                root: canonical_root.to_string_lossy().into_owned(),
                endpoint: self.socket.clone(),
                token: self.token.clone(),
            };
            let tmp = self
                .record
                .with_extension(format!("json.{}.tmp", std::process::id()));
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp)?;
            write_line(&mut file, &record)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp, &self.record).inspect_err(|_| {
                let _ = fs::remove_file(&tmp);
            })
        }

        /// The published endpoint's path.
        pub fn path(&self) -> &Path {
            &self.socket
        }

        /// Waits for the next client.
        ///
        /// # Errors
        /// Accepting failed, or the endpoint is closed ([`Self::close`]).
        pub fn accept(&self) -> io::Result<Incoming> {
            if self.is_closed() {
                return Err(closed());
            }
            let (stream, _) = self.listener.accept()?;
            // The connection that woke a closed endpoint, or a client that came as it closed.
            if self.is_closed() {
                return Err(closed());
            }
            Ok(Incoming {
                stream,
                token: self.token.clone(),
            })
        }

        /// Stops serving: [`Self::accept`], waiting now or called later, returns an error, and
        /// the record and endpoint are withdrawn. A host that stays running after its session
        /// ends (Studio) closes the endpoint so its accepting thread ends too.
        pub fn close(&self) {
            if !self.closed.swap(true, std::sync::atomic::Ordering::SeqCst) {
                // Wakes an accept waiting now; it sees the endpoint is closed.
                let _ = UnixStream::connect(&self.socket);
            }
            self.withdraw();
        }

        fn is_closed(&self) -> bool {
            self.closed.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl Endpoint {
        /// Removes the record and the endpoint (the record only while it is still this
        /// host's), so no new client finds this host. Dropping the endpoint does the same; a
        /// host whose accepting thread still holds it calls this as it stops.
        pub fn withdraw(&self) {
            let ours = fs::read(&self.record)
                .ok()
                .and_then(|b| serde_json::from_slice::<Record>(&b).ok())
                .is_some_and(|r| same_token(&r.token, &self.token));
            if ours {
                let _ = fs::remove_file(&self.record);
                let _ = fs::remove_file(&self.socket);
            }
        }
    }

    impl Drop for Endpoint {
        fn drop(&mut self) {
            self.withdraw();
        }
    }

    /// A client that connected and has not yet been accepted or refused.
    pub struct Incoming {
        stream: UnixStream,
        token: String,
    }

    impl Incoming {
        /// Reads the client's [`Hello`] (waiting at most five seconds for each line), checks
        /// its version, and proves and checks the token both ways.
        ///
        /// # Errors
        /// The hello is missing, malformed or of another version, or the client's proof of the
        /// token is wrong.
        pub fn hello(&mut self) -> Result<Hello, SessionError> {
            let failed = |e: io::Error| {
                SessionError::io(
                    "session_handshake_failed",
                    "Could not time the handshake",
                    &e,
                    "Attach again.",
                )
            };
            self.stream
                .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
                .map_err(failed)?;
            let hello = host_handshake(&mut self.stream, &self.token);
            // The handshake's own failure is the one to report.
            let cleared = clear_timeout(&self.stream).map_err(failed);
            let hello = hello?;
            cleared?;
            Ok(hello)
        }

        /// Accepts the client: answers its hello, and returns the connection.
        ///
        /// # Errors
        /// Writing the answer failed.
        pub fn welcome(mut self, welcome: &Welcome) -> io::Result<UnixStream> {
            write_line(
                &mut self.stream,
                &serde_json::json!({"ok": true, "scene": welcome.scene}),
            )?;
            Ok(self.stream)
        }

        /// Refuses the client with `why`, and closes the connection.
        pub fn refuse(mut self, why: &SessionError) {
            let _ = write_line(
                &mut self.stream,
                &serde_json::json!({"ok": false, "code": why.code, "message": why.message, "hint": why.hint}),
            );
        }
    }

    /// Connects to `endpoint`, waiting at most [`HANDSHAKE_TIMEOUT`] for each handshake read;
    /// [`clear_timeout`] lifts that once the handshake is done.
    pub fn connect(endpoint: &Path) -> io::Result<UnixStream> {
        let stream = UnixStream::connect(endpoint)?;
        stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT))?;
        Ok(stream)
    }

    pub fn clear_timeout(stream: &UnixStream) -> io::Result<()> {
        match stream.set_read_timeout(None) {
            // Once the peer has closed, XNU refuses every socket option with EINVAL (22 on
            // Apple platforms). Such a socket never blocks a read: its buffered bytes and then
            // end of file come at once, so no time limit is left to lift.
            Err(e) if cfg!(target_vendor = "apple") && e.raw_os_error() == Some(22) => Ok(()),
            result => result,
        }
    }
}

#[cfg(windows)]
#[path = "windows.rs"]
mod transport;

#[cfg(not(any(unix, windows)))]
mod transport {
    use super::*;

    /// No transport exists on this platform yet; no value of this type is ever made.
    pub enum Stream {}

    impl Stream {
        pub fn try_clone(&self) -> io::Result<Self> {
            match *self {}
        }
        pub fn shutdown(&self, _: std::net::Shutdown) -> io::Result<()> {
            match *self {}
        }
    }
    impl Read for Stream {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            match *self {}
        }
    }
    impl Write for Stream {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            match *self {}
        }
        fn flush(&mut self) -> io::Result<()> {
            match *self {}
        }
    }

    /// Never made on this platform: [`Endpoint::bind`] refuses.
    pub struct Endpoint(Stream);

    impl Endpoint {
        /// Refused: no shared-session transport exists on this platform.
        ///
        /// # Errors
        /// Always.
        pub fn bind(canonical_root: &Path) -> Result<Self, SessionError> {
            Self::bind_in(Path::new(""), canonical_root)
        }
        /// Refused, as [`Self::bind`].
        ///
        /// # Errors
        /// Always.
        pub fn bind_in(_dir: &Path, _canonical_root: &Path) -> Result<Self, SessionError> {
            Err(SessionError::new(
                "session_host_unsupported",
                "Hosting a shared session is not available on this platform yet",
                "Run the agent with `patina-mcp --stdio` on its own session.",
            ))
        }
        pub fn path(&self) -> &Path {
            match self.0 {}
        }
        pub fn withdraw(&self) {
            match self.0 {}
        }
        pub fn close(&self) {
            match self.0 {}
        }
        pub fn accept(&self) -> io::Result<Incoming> {
            match self.0 {}
        }
    }

    pub struct Incoming(Stream);

    impl Incoming {
        pub fn hello(&mut self) -> Result<Hello, SessionError> {
            match self.0 {}
        }
        pub fn welcome(self, _: &Welcome) -> io::Result<Stream> {
            match self.0 {}
        }
        pub fn refuse(self, _: &SessionError) {
            match self.0 {}
        }
    }

    pub fn clear_timeout(stream: &Stream) -> io::Result<()> {
        match *stream {}
    }

    pub fn check_client(
        _dir: &Path,
        _record: &Path,
        _endpoint: Option<&Path>,
    ) -> Result<bool, SessionError> {
        Ok(false)
    }

    pub fn connect(_endpoint: &Path) -> io::Result<Stream> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "no shared-session transport on this platform",
        ))
    }
}

pub use transport::{Endpoint, Incoming, Stream};

/// What a client asks for when it attaches: the grant it was launched with and the map it
/// named, if any.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub write: bool,
    pub execute: bool,
    pub scene: Option<String>,
}

/// Attaches to the live host serving `canonical_root`, if there is one.
///
/// `Ok(None)` means no live host: no record, a record whose host is gone, or a platform with no
/// transport. The client then runs its own session, as before.
///
/// # Errors
/// A live host refused the client (its code, message and hint are kept), or the record or
/// handshake could not be read.
pub fn attach(
    canonical_root: &Path,
    request: &Request,
) -> Result<Option<(Stream, Welcome)>, SessionError> {
    match session_dir() {
        Ok(dir) => attach_in(&dir, canonical_root, request),
        Err(_) => Ok(None),
    }
}

/// [`attach`] with the session folder `dir`.
///
/// # Errors
/// As [`attach`].
pub fn attach_in(
    dir: &Path,
    canonical_root: &Path,
    request: &Request,
) -> Result<Option<(Stream, Welcome)>, SessionError> {
    let record_path = dir.join(format!("{}.json", key(canonical_root)));
    // Nothing is trusted from a folder another user could have written.
    if !transport::check_client(dir, &record_path, None)? {
        return Ok(None);
    }
    let bytes = match std::fs::read(&record_path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(SessionError::io(
                "session_record_unreadable",
                "Could not read the session record",
                &e,
                "Check the session folder's permissions, or stop the host and start it again.",
            ));
        }
    };
    let record: Record = serde_json::from_slice(&bytes).map_err(|e| {
        SessionError::new(
            "session_record_unreadable",
            format!("Unreadable session record {}: {e}", record_path.display()),
            "Stop the host and start it again; it rewrites the record.",
        )
    })?;
    if record.format != RECORD_FORMAT || record.version != RECORD_VERSION {
        return Err(SessionError::new(
            "session_record_version",
            format!(
                "The session record is {} version {}; this build reads {RECORD_FORMAT} version {RECORD_VERSION}",
                record.format, record.version
            ),
            "Attach with a `patina-mcp` of the same Patina build as the host.",
        ));
    }
    transport::check_client(dir, &record_path, Some(&record.endpoint))?;
    if record.root != canonical_root.to_string_lossy() {
        // Another root with the same digest prefix: not this project's host.
        return Ok(None);
    }
    let mut stream = match transport::connect(&record.endpoint) {
        Ok(s) => s,
        // The host is gone; the next host replaces its record.
        Err(_) => return Ok(None),
    };
    match client_handshake(&mut stream, &record.token, request) {
        Ok(welcome) => {
            transport::clear_timeout(&stream).map_err(|e| {
                SessionError::io(
                    "session_handshake_failed",
                    "Could not clear the handshake's time limit",
                    &e,
                    "Attach again.",
                )
            })?;
            Ok(Some((stream, welcome)))
        }
        Err(Unanswered::Gone) => Ok(None),
        Err(Unanswered::Refused(why)) => Err(why),
    }
}

/// Neither older client speaks the lease heartbeat. Refuse its hello before writing
/// a challenge, including for v2 which has exactly the same hello shape as v3.
#[cfg(all(test, any(unix, windows)))]
#[test]
fn another_handshake_version_is_named() {
    for hello in [
        serde_json::json!({"version":1,"token":"0".repeat(64),"write":false,"execute":false,"scene":null}),
        serde_json::json!({"version":2,"challenge":new_challenge().unwrap(),"write":false,"execute":false,"scene":null}),
    ] {
        let mut input = Vec::new();
        write_line(&mut input, &hello).unwrap();
        let mut stream = io::Cursor::new(input.clone());
        let err = host_handshake(&mut stream, &new_token().unwrap()).unwrap_err();
        assert_eq!(
            stream.into_inner(),
            input,
            "refuse before sending a challenge"
        );
        assert_eq!(err.code, "session_handshake_failed");
        assert!(
            err.message
                .contains(&format!("version {}", hello["version"])),
            "{err}"
        );
        assert!(err.message.contains("this host 3"), "{err}");
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::{io::BufRead, os::unix::fs::PermissionsExt, thread};

    /// Runs `f` with a fresh session folder (not yet created).
    fn with_dir<T>(f: impl FnOnce(&Path) -> T) -> T {
        let dir = tempfile::tempdir().unwrap();
        f(&dir.path().join("s"))
    }

    #[test]
    fn the_time_limit_lifts_after_the_peer_has_closed() {
        let (mut host, client) = std::os::unix::net::UnixStream::pair().unwrap();
        host.write_all(b"after\n").unwrap();
        drop(host);
        transport::clear_timeout(&client).unwrap();
        let mut rest = String::new();
        std::io::Read::read_to_string(&mut &client, &mut rest).unwrap();
        assert_eq!(rest, "after\n", "the buffered line, then end of file");
    }

    #[test]
    fn a_client_attaches_with_the_token_and_the_record_goes_with_the_host() {
        with_dir(|sessions| {
            let root = Path::new("/projects/meadow");
            assert!(
                attach_in(sessions, root, &Request::default())
                    .unwrap()
                    .is_none(),
                "no host yet"
            );
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let mode = std::fs::metadata(sessions).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "a folder only this user can read");
            let record = sessions.join(format!("{}.json", key(root)));
            let mode = std::fs::metadata(&record).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
            let served = thread::scope(|s| {
                let server = s.spawn(|| {
                    let mut incoming = host.accept().unwrap();
                    let hello = incoming.hello().unwrap();
                    assert_eq!(hello.version, 3, "both sides speak the heartbeat protocol");
                    assert!(hello.write && !hello.execute);
                    let mut stream = incoming
                        .welcome(&Welcome {
                            scene: "scenes/a.scene.json".into(),
                        })
                        .unwrap();
                    stream.write_all(b"after\n").unwrap();
                });
                let (stream, welcome) = attach_in(
                    sessions,
                    root,
                    &Request {
                        write: true,
                        ..Request::default()
                    },
                )
                .unwrap()
                .unwrap();
                server.join().unwrap();
                let mut line = String::new();
                io::BufReader::new(stream).read_line(&mut line).unwrap();
                (welcome, line)
            });
            assert_eq!(served.0.scene, "scenes/a.scene.json");
            assert_eq!(
                served.1, "after\n",
                "the protocol starts after the handshake"
            );
            assert!(
                matches!(Endpoint::bind_in(sessions, root), Err(e) if e.code == "session_already_hosted"),
                "one host per root"
            );
            drop(host);
            assert!(!record.exists(), "the record goes with the host");
            assert!(
                attach_in(sessions, root, &Request::default())
                    .unwrap()
                    .is_none()
            );
        });
    }

    #[test]
    fn a_wrong_token_is_refused_and_a_stale_record_is_replaced() {
        with_dir(|sessions| {
            let root = Path::new("/projects/other");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let socket = host.path().to_owned();
            thread::scope(|s| {
                let server = s.spawn(|| {
                    let mut incoming = host.accept().unwrap();
                    let err = incoming.hello().unwrap_err();
                    assert_eq!(err.code, "session_handshake_failed", "{err}");
                    incoming.refuse(&err);
                });
                // A client holding another token finds the host cannot prove its own, and
                // stops before proving anything.
                let mut stream = transport::connect(&socket).unwrap();
                let Err(Unanswered::Refused(err)) =
                    client_handshake(&mut stream, &"0".repeat(64), &Request::default())
                else {
                    panic!("refused");
                };
                assert_eq!(err.code, "session_host_unverified", "{err}");
                drop(stream);
                server.join().unwrap();
            });
            // A host that died without cleaning up: its record and socket file stay behind,
            // with nothing listening.
            let record = sessions.join(format!("{}.json", key(root)));
            let left = std::fs::read(&record).unwrap();
            drop(host);
            std::fs::write(&record, left).unwrap();
            std::fs::set_permissions(&record, std::fs::Permissions::from_mode(0o600)).unwrap();
            drop(std::os::unix::net::UnixListener::bind(&socket).unwrap());
            assert!(socket.exists());
            assert!(
                attach_in(sessions, root, &Request::default())
                    .unwrap()
                    .is_none(),
                "a host that is gone is not attached to"
            );
            let again = Endpoint::bind_in(sessions, root).unwrap();
            assert_eq!(again.path(), socket);
            assert!(record.exists());
        });
    }

    /// A host that accepts connections but never answers does not hang a client: the
    /// handshake times out with a structured error.
    #[test]
    fn a_host_that_never_answers_times_out() {
        with_dir(|sessions| {
            let root = Path::new("/projects/stuck");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let Err(err) = attach_in(sessions, root, &Request::default()) else {
                panic!("a refusal, not a hang");
            };
            assert_eq!(err.code, "session_handshake_failed", "{err}");
            drop(host);
        });
    }

    #[test]
    fn a_session_folder_other_users_can_read_is_refused() {
        with_dir(|sessions| {
            std::fs::create_dir_all(sessions).unwrap();
            std::fs::set_permissions(sessions, std::fs::Permissions::from_mode(0o755)).unwrap();
            let err = Endpoint::bind_in(sessions, Path::new("/projects/x"))
                .err()
                .unwrap();
            assert_eq!(err.code, "session_dir_unsafe", "{err}");
        });
    }

    /// A client trusts nothing another user could have written: a record in a folder others
    /// can read, a record others can read, or one naming another endpoint is refused.
    #[test]
    fn a_client_refuses_a_record_it_cannot_trust() {
        with_dir(|sessions| {
            let root = Path::new("/projects/trust");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let record = sessions.join(format!("{}.json", key(root)));
            let code = |sessions: &Path| {
                attach_in(sessions, root, &Request::default())
                    .err()
                    .map(|e| e.code)
            };
            std::fs::set_permissions(&record, std::fs::Permissions::from_mode(0o644)).unwrap();
            assert_eq!(code(sessions).as_deref(), Some("session_record_unsafe"));
            std::fs::set_permissions(&record, std::fs::Permissions::from_mode(0o600)).unwrap();
            let mut text: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&record).unwrap()).unwrap();
            text["endpoint"] = serde_json::json!("/tmp/elsewhere.sock");
            std::fs::write(&record, text.to_string()).unwrap();
            assert_eq!(code(sessions).as_deref(), Some("session_record_unsafe"));
            std::fs::set_permissions(sessions, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert_eq!(code(sessions).as_deref(), Some("session_dir_unsafe"));
            std::fs::set_permissions(sessions, std::fs::Permissions::from_mode(0o700)).unwrap();
            drop(host);
        });
    }

    /// Each side proves the token without sending it. A client that sends a wrong proof is
    /// refused, and the token never appears on the wire.
    #[test]
    fn both_sides_prove_the_token_without_sending_it() {
        let token = new_token().unwrap();
        let (mut a, mut b) = std::os::unix::net::UnixStream::pair().unwrap();
        let wire = thread::scope(|s| {
            let host = s.spawn(|| host_handshake(&mut b, &token));
            // Recorded by hand: the client's half, line by line.
            let hello = Hello {
                version: HANDSHAKE_VERSION,
                challenge: new_challenge().unwrap(),
                write: true,
                execute: false,
                scene: None,
            };
            let ours = verify_host(&mut a, &token, &hello)
                .ok()
                .expect("the host proves it");
            let good = proof(&token, "client", &hello.challenge, &ours);
            write_line(&mut a, &serde_json::json!({ "proof": good })).unwrap();
            let got = host.join().unwrap().unwrap();
            assert_eq!(got, hello);
            serde_json::to_string(&got).unwrap() + &good
        });
        assert!(
            !wire.contains(&token),
            "the token never crosses the connection"
        );

        let (mut a, mut b) = std::os::unix::net::UnixStream::pair().unwrap();
        thread::scope(|s| {
            let host = s.spawn(|| host_handshake(&mut b, &token));
            let hello = Hello {
                version: HANDSHAKE_VERSION,
                challenge: new_challenge().unwrap(),
                write: false,
                execute: false,
                scene: None,
            };
            let _ = verify_host(&mut a, &token, &hello).ok().unwrap();
            write_line(&mut a, &serde_json::json!({ "proof": "0".repeat(64) })).unwrap();
            let err = host.join().unwrap().unwrap_err();
            assert_eq!(err.code, "session_token_mismatch", "{err}");
        });
    }

    /// A process that took a dead host's endpoint cannot prove the token: the client refuses
    /// it before sending anything but its challenge.
    #[test]
    fn a_squatter_on_the_endpoint_is_refused() {
        with_dir(|sessions| {
            let root = Path::new("/projects/squat");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let record = sessions.join(format!("{}.json", key(root)));
            let left = std::fs::read(&record).unwrap();
            let socket = host.path().to_owned();
            drop(host);
            std::fs::write(&record, left).unwrap();
            std::fs::set_permissions(&record, std::fs::Permissions::from_mode(0o600)).unwrap();
            let squatter = std::os::unix::net::UnixListener::bind(&socket).unwrap();
            thread::scope(|s| {
                let fake = s.spawn(|| {
                    let (mut stream, _) = squatter.accept().unwrap();
                    let hello: serde_json::Value =
                        serde_json::from_slice(&read_line(&mut stream).unwrap()).unwrap();
                    assert!(hello.get("token").is_none(), "no token is sent");
                    write_line(
                        &mut stream,
                        &serde_json::json!({"challenge": "0".repeat(32), "proof": "0".repeat(64)}),
                    )
                    .unwrap();
                    // The client hangs up without proving anything.
                    assert!(read_line(&mut stream).is_err());
                });
                let err = attach_in(sessions, root, &Request::default()).expect_err("refused");
                assert_eq!(err.code, "session_host_unverified", "{err}");
                fake.join().unwrap();
            });
        });
    }

    /// An older host's version refusal must reach the client without a fallback.
    #[test]
    fn client_surfaces_a_v2_hosts_handshake_refusal() {
        let (mut a, mut b) = std::os::unix::net::UnixStream::pair().unwrap();
        let refusal = serde_json::json!({"ok":false,"code":"session_handshake_failed",
            "message":"The client speaks session handshake version 3, this host 2",
            "hint":"Use the same Patina build as the host."});
        write_line(&mut b, &refusal).unwrap();
        let Err(Unanswered::Refused(err)) =
            client_handshake(&mut a, &new_token().unwrap(), &Request::default())
        else {
            panic!("the client must report the refusal");
        };
        let hello: Hello = serde_json::from_slice(&read_line(&mut b).unwrap()).unwrap();
        assert_eq!(hello.version, 3);
        assert_eq!(err.code, "session_handshake_failed");
        assert_eq!(err.message, refusal["message"]);
        assert_eq!(err.hint, refusal["hint"]);
    }

    /// Closing the endpoint ends an accept that is waiting, refuses later ones, and withdraws
    /// the record, so a host that keeps running (Studio) can stop its accepting thread.
    #[test]
    fn closing_the_endpoint_ends_a_waiting_accept() {
        with_dir(|sessions| {
            let root = "/projects/meadow";
            let host = std::sync::Arc::new(Endpoint::bind_in(sessions, Path::new(root)).unwrap());
            let record = sessions.join(format!("{}.json", key(Path::new(root))));
            assert!(record.exists());
            let (done, ended) = std::sync::mpsc::channel();
            let accepting = {
                let host = std::sync::Arc::clone(&host);
                thread::spawn(move || {
                    let r = host.accept().map(|_| ());
                    let _ = done.send(());
                    r
                })
            };
            thread::sleep(std::time::Duration::from_millis(50));
            host.close();
            ended
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("the waiting accept ends");
            let err = accepting.join().unwrap().unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::ConnectionAborted);
            assert_eq!(
                host.accept().map(|_| ()).unwrap_err().kind(),
                io::ErrorKind::ConnectionAborted,
                "and every later one"
            );
            assert!(!record.exists(), "the record is withdrawn");
            assert!(
                attach_in(sessions, Path::new(root), &Request::default())
                    .unwrap()
                    .is_none(),
                "no client finds it"
            );
        });
    }

    #[test]
    fn keys_are_fixed_width_digests_of_the_root() {
        let k = key(Path::new("/projects/meadow"));
        assert_eq!(k.len(), 24);
        assert!(k.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(k, key(Path::new("/projects/meadow2")));
    }
}

/// The named-pipe transport's tests; CI's Windows job runs them.
#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;
    use std::{io::BufRead, thread};

    fn with_dir<T>(f: impl FnOnce(&Path) -> T) -> T {
        let dir = tempfile::tempdir().unwrap();
        f(&dir.path().join("s"))
    }

    fn serve_one(host: &Endpoint, scene: &str) {
        let mut incoming = host.accept().unwrap();
        incoming.hello().unwrap();
        let mut stream = incoming
            .welcome(&Welcome {
                scene: scene.into(),
            })
            .unwrap();
        stream.write_all(b"after\n").unwrap();
    }

    #[test]
    fn a_client_attaches_over_a_pipe_and_the_record_goes_with_the_host() {
        with_dir(|sessions| {
            let root = Path::new(r"C:\projects\meadow");
            assert!(
                attach_in(sessions, root, &Request::default())
                    .unwrap()
                    .is_none()
            );
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let name = host.path().to_string_lossy().into_owned();
            assert!(name.starts_with(r"\\.\pipe\patina-session-"), "{name}");
            let (welcome, line) = thread::scope(|s| {
                let server = s.spawn(|| serve_one(&host, "scenes/a.scene.json"));
                let (stream, welcome) = attach_in(sessions, root, &Request::default())
                    .unwrap()
                    .unwrap();
                server.join().unwrap();
                let mut line = String::new();
                io::BufReader::new(stream).read_line(&mut line).unwrap();
                (welcome, line)
            });
            assert_eq!(welcome.scene, "scenes/a.scene.json");
            assert_eq!(line, "after\n", "the protocol starts after the handshake");
            // A second host asks the first to prove the token, so the first must be accepting,
            // as a real host always is (each connection's handshake runs on its own thread).
            thread::scope(|s| {
                let answering = s.spawn(|| {
                    let mut probe = host.accept().unwrap();
                    let _ = probe.hello();
                });
                assert!(
                    matches!(Endpoint::bind_in(sessions, root), Err(e) if e.code == "session_already_hosted"),
                    "one host per root"
                );
                answering.join().unwrap();
            });
            let record = sessions.join(format!("{}.json", key(root)));
            drop(host);
            assert!(!record.exists(), "the record goes with the host");
            assert!(
                attach_in(sessions, root, &Request::default())
                    .unwrap()
                    .is_none()
            );
        });
    }

    /// Closing the endpoint ends an accept that is waiting, refuses later ones, and withdraws
    /// the record, so a host that keeps running (Studio) can stop its accepting thread.
    #[test]
    fn closing_the_endpoint_ends_a_waiting_accept() {
        with_dir(|sessions| {
            let root = r"C:\projects\meadow";
            let host = std::sync::Arc::new(Endpoint::bind_in(sessions, Path::new(root)).unwrap());
            let record = sessions.join(format!("{}.json", key(Path::new(root))));
            assert!(record.exists());
            let (done, ended) = std::sync::mpsc::channel();
            let accepting = {
                let host = std::sync::Arc::clone(&host);
                thread::spawn(move || {
                    let r = host.accept().map(|_| ());
                    let _ = done.send(());
                    r
                })
            };
            thread::sleep(std::time::Duration::from_millis(50));
            host.close();
            ended
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("the waiting accept ends");
            let err = accepting.join().unwrap().unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::ConnectionAborted);
            assert_eq!(
                host.accept().map(|_| ()).unwrap_err().kind(),
                io::ErrorKind::ConnectionAborted,
                "and every later one"
            );
            assert!(!record.exists(), "the record is withdrawn");
            assert!(
                attach_in(sessions, Path::new(root), &Request::default())
                    .unwrap()
                    .is_none(),
                "no client finds it"
            );
        });
    }

    /// Two clients that arrive together are both served: one waits on a listening instance
    /// while the other is accepted, and neither finds no pipe and takes the host for gone.
    #[test]
    fn clients_arriving_together_are_both_served() {
        with_dir(|sessions| {
            let root = Path::new(r"C:\projects\busy");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            thread::scope(|s| {
                let server = s.spawn(|| {
                    for _ in 0..4 {
                        serve_one(&host, "scenes/a.scene.json");
                    }
                });
                let clients: Vec<_> = (0..4)
                    .map(|_| {
                        s.spawn(|| {
                            let (stream, _) = attach_in(sessions, root, &Request::default())
                                .unwrap()
                                .expect("a live host is found");
                            let mut line = String::new();
                            io::BufReader::new(stream).read_line(&mut line).unwrap();
                            line
                        })
                    })
                    .collect();
                for c in clients {
                    assert_eq!(c.join().unwrap(), "after\n");
                }
                server.join().unwrap();
            });
        });
    }

    #[test]
    fn a_wrong_token_is_refused_and_a_stale_record_is_replaced() {
        with_dir(|sessions| {
            let root = Path::new(r"C:\projects\other");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let name = host.path().to_owned();
            thread::scope(|s| {
                let server = s.spawn(|| {
                    let mut incoming = host.accept().unwrap();
                    let err = incoming.hello().unwrap_err();
                    assert_eq!(err.code, "session_handshake_failed", "{err}");
                    incoming.refuse(&err);
                });
                let mut stream = transport::connect(&name).unwrap();
                let Err(Unanswered::Refused(err)) =
                    client_handshake(&mut stream, &"0".repeat(64), &Request::default())
                else {
                    panic!("refused");
                };
                assert_eq!(err.code, "session_host_unverified", "{err}");
                drop(stream);
                server.join().unwrap();
            });
            // A host that died without cleaning up: its record stays, naming a pipe that is
            // gone. (One that never existed, so no instance still closing can answer.)
            let record = sessions.join(format!("{}.json", key(root)));
            let mut left: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&record).unwrap()).unwrap();
            drop(host);
            left["endpoint"] = serde_json::json!(format!(
                r"\\.\pipe\patina-session-{}-{}",
                key(root),
                "0".repeat(32)
            ));
            std::fs::write(&record, left.to_string()).unwrap();
            assert!(
                attach_in(sessions, root, &Request::default())
                    .unwrap()
                    .is_none(),
                "a host that is gone is not attached to"
            );
            let again = Endpoint::bind_in(sessions, root).unwrap();
            assert_ne!(again.path(), name, "a fresh pipe name each time");
            assert!(record.exists());
        });
    }

    #[test]
    fn a_host_that_never_answers_times_out() {
        with_dir(|sessions| {
            let root = Path::new(r"C:\projects\stuck");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let Err(err) = attach_in(sessions, root, &Request::default()) else {
                panic!("a refusal, not a hang");
            };
            assert_eq!(err.code, "session_handshake_failed", "{err}");
            drop(host);
        });
    }

    /// A record naming a pipe that is not this project's is not trusted.
    #[test]
    fn a_record_naming_another_pipe_is_refused() {
        with_dir(|sessions| {
            let root = Path::new(r"C:\projects\trust");
            let host = Endpoint::bind_in(sessions, root).unwrap();
            let record = sessions.join(format!("{}.json", key(root)));
            let mut text: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&record).unwrap()).unwrap();
            text["endpoint"] = serde_json::json!(r"\\.\pipe\elsewhere");
            std::fs::write(&record, text.to_string()).unwrap();
            let err = attach_in(sessions, root, &Request::default()).err();
            assert_eq!(
                err.map(|e| e.code).as_deref(),
                Some("session_record_unsafe")
            );
            drop(host);
        });
    }
}
