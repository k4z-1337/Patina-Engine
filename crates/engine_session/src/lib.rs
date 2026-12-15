//! Rendezvous and local transport for Patina's shared live session (ADR-0014 Phase 1).
//!
//! One host per canonical project root serves several clients on this machine. The host binds
//! a local endpoint and writes a record, named by a digest of the root, into a per-user folder
//! only that user can read: the endpoint and a random per-session token. A client reads the
//! record, connects, and sends a one-line [`Hello`] carrying the token. The host answers with
//! one line, accepting or refusing, and then the connection carries the client's protocol.
//!
//! The token is a same-user guard, not authentication of people. Transport is a Unix domain
//! socket on Unix. It is never TCP or a loopback port, which any local process or a browser page
//! could reach. Windows named pipes are not built yet: hosting there is refused plainly, and
//! clients there never find a host.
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
/// The handshake version this build speaks.
pub const HANDSHAKE_VERSION: u32 = 1;
/// The longest handshake line either side reads, in bytes.
const MAX_HANDSHAKE: u64 = 4096;
#[cfg(unix)]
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
    pub token: String,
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

#[cfg(unix)]
fn same_token(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

#[cfg(unix)]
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

fn write_line(mut stream: impl Write, value: &impl Serialize) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    stream.write_all(&bytes)?;
    stream.flush()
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
    /// read, and its endpoint is this folder's own for this root. `Ok(false)`: no folder.
    pub fn check_client(dir: &Path, record: &Path, endpoint: &Path) -> Result<bool, SessionError> {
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
        if endpoint != own {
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
        /// Accepting failed.
        pub fn accept(&self) -> io::Result<Incoming> {
            let (stream, _) = self.listener.accept()?;
            Ok(Incoming {
                stream,
                token: self.token.clone(),
            })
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
        /// Reads the client's [`Hello`] (waiting at most five seconds) and checks its version
        /// and token.
        ///
        /// # Errors
        /// The hello is missing, malformed, of another version or carries the wrong token.
        pub fn hello(&mut self) -> Result<Hello, SessionError> {
            let bad = |message: String| {
                SessionError::new(
                    "session_handshake_failed",
                    message,
                    "Attach with a `patina-mcp --stdio` of the same Patina build as the host.",
                )
            };
            self.stream
                .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
                .map_err(|e| bad(e.to_string()))?;
            let line = read_line(&self.stream).map_err(|e| bad(e.to_string()))?;
            self.stream
                .set_read_timeout(None)
                .map_err(|e| bad(e.to_string()))?;
            let hello: Hello = serde_json::from_slice(&line)
                .map_err(|e| bad(format!("Unreadable session hello: {e}")))?;
            if hello.version != HANDSHAKE_VERSION {
                return Err(bad(format!(
                    "The client speaks session handshake version {}, this host {HANDSHAKE_VERSION}",
                    hello.version
                )));
            }
            if !same_token(&hello.token, &self.token) {
                return Err(SessionError::new(
                    "session_token_mismatch",
                    "The client's session token is not this host's",
                    "Attach again: the host may have restarted since the client read its record.",
                ));
            }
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
        stream.set_read_timeout(None)
    }
}

#[cfg(not(unix))]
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
        /// Refused: Windows named pipes are not built yet (ADR-0014 names Windows untested).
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
        _endpoint: &Path,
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
    if !transport::check_client(dir, &record_path, &record_path.with_extension("sock"))? {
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
    transport::check_client(dir, &record_path, &record.endpoint)?;
    if record.root != canonical_root.to_string_lossy() {
        // Another root with the same digest prefix: not this project's host.
        return Ok(None);
    }
    let mut stream = match transport::connect(&record.endpoint) {
        Ok(s) => s,
        // The host is gone; the next host replaces its record.
        Err(_) => return Ok(None),
    };
    let handshake = |e: io::Error| {
        SessionError::io(
            "session_handshake_failed",
            "The session host did not answer the handshake",
            &e,
            "The host may be stuck: stop it, or wait for it to finish, then attach again.",
        )
    };
    write_line(
        &mut stream,
        &Hello {
            version: HANDSHAKE_VERSION,
            token: record.token,
            write: request.write,
            execute: request.execute,
            scene: request.scene.clone(),
        },
    )
    .map_err(handshake)?;
    let answer: serde_json::Value =
        serde_json::from_slice(&read_line(&mut stream).map_err(handshake)?)
            .map_err(|e| handshake(io::Error::other(e)))?;
    if answer["ok"] == true {
        transport::clear_timeout(&stream).map_err(handshake)?;
        let scene = answer["scene"].as_str().unwrap_or_default().to_owned();
        return Ok(Some((stream, Welcome { scene })));
    }
    let text = |k: &str| answer[k].as_str().unwrap_or_default().to_owned();
    Err(SessionError {
        code: text("code"),
        message: text("message"),
        hint: text("hint"),
    })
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
                    assert_eq!(err.code, "session_token_mismatch");
                    incoming.refuse(&err);
                });
                let mut stream = transport::connect(&socket).unwrap();
                write_line(
                    &mut stream,
                    &Hello {
                        version: HANDSHAKE_VERSION,
                        token: "0".repeat(64),
                        write: false,
                        execute: false,
                        scene: None,
                    },
                )
                .unwrap();
                server.join().unwrap();
                let answer: serde_json::Value =
                    serde_json::from_slice(&read_line(&mut stream).unwrap()).unwrap();
                assert_eq!(answer["ok"], false);
                assert_eq!(answer["code"], "session_token_mismatch");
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

    #[test]
    fn keys_are_fixed_width_digests_of_the_root() {
        let k = key(Path::new("/projects/meadow"));
        assert_eq!(k.len(), 24);
        assert!(k.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(k, key(Path::new("/projects/meadow2")));
    }
}
