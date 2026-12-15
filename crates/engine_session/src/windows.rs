//! The Windows transport: a named pipe, `\\.\pipe\patina-session-<key>-<nonce>`, opened as the
//! first instance with remote clients rejected and the default security descriptor, as Peter
//! accepted for ADR-0014 (a). The nonce is random and fresh for each host, so the name cannot be
//! taken before the host makes it. It is not a secret: any local process can list pipe names.
//! The token in the record (under the user's own `%LOCALAPPDATA%`) is the same-user guard, and
//! it never crosses the pipe: host and client each prove they hold it (see the crate docs), so
//! a process that takes the name after a host dies is refused rather than trusted.
//!
//! tokio's named pipes are asynchronous; this module keeps the crate's blocking API by driving a
//! current-thread runtime on one background thread and running each read, write, connect and
//! accept through `Handle::block_on`, which waits on that driver. No `unsafe`.
//!
//! Untested on this machine: CI's Windows job runs these tests.
use super::*;
use std::{
    fs,
    future::Future,
    pin::pin,
    sync::{Arc, Mutex, OnceLock, PoisonError},
    task::Poll,
    time::Duration,
};
use tokio::{
    net::windows::named_pipe::{ClientOptions, NamedPipeClient, NamedPipeServer, ServerOptions},
    runtime::Handle,
    sync::watch,
};

/// `ERROR_PIPE_BUSY`: every instance is in use for a moment; try again.
const ERROR_PIPE_BUSY: i32 = 231;
/// `ERROR_BROKEN_PIPE`, `ERROR_NO_DATA` and `ERROR_PIPE_NOT_CONNECTED`: the other end closed.
const CLOSED: [i32; 3] = [109, 232, 233];
/// How many instances wait for clients at once. Two, so a client never finds none between
/// one connecting and the next being made, which would look like a host that is gone.
const LISTENING: usize = 2;
/// How long a client keeps retrying a busy pipe before giving up.
const BUSY_WAIT: Duration = Duration::from_secs(2);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The runtime every pipe in this process is driven by: started once, on its own thread.
fn runtime() -> io::Result<Handle> {
    static RUNTIME: OnceLock<Result<Handle, String>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_io()
                .enable_time()
                .build()
                .map_err(|e| e.to_string())?;
            let handle = rt.handle().clone();
            std::thread::Builder::new()
                .name("patina-session-pipes".into())
                .spawn(move || rt.block_on(std::future::pending::<()>()))
                .map_err(|e| e.to_string())?;
            Ok(handle)
        })
        .clone()
        .map_err(io::Error::other)
}

enum Pipe {
    Server(NamedPipeServer),
    Client(NamedPipeClient),
}

impl Pipe {
    async fn readable(&self) -> io::Result<()> {
        match self {
            Self::Server(p) => p.readable().await,
            Self::Client(p) => p.readable().await,
        }
    }
    fn try_read(&self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Server(p) => p.try_read(buf),
            Self::Client(p) => p.try_read(buf),
        }
    }
    async fn writable(&self) -> io::Result<()> {
        match self {
            Self::Server(p) => p.writable().await,
            Self::Client(p) => p.writable().await,
        }
    }
    fn try_write(&self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Server(p) => p.try_write(buf),
            Self::Client(p) => p.try_write(buf),
        }
    }
}

/// One end of a connection. Clones share the pipe, its read timeout and its closed state, as a
/// cloned Unix socket shares them.
pub struct Stream {
    pipe: Arc<Pipe>,
    timeout: Arc<Mutex<Option<Duration>>>,
    closed: Arc<watch::Sender<bool>>,
}

impl Stream {
    fn new(pipe: Pipe) -> Self {
        Self {
            pipe: Arc::new(pipe),
            timeout: Arc::default(),
            closed: Arc::new(watch::channel(false).0),
        }
    }

    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            pipe: Arc::clone(&self.pipe),
            timeout: Arc::clone(&self.timeout),
            closed: Arc::clone(&self.closed),
        })
    }

    /// Closes the connection both ways: a pipe has no half-close. Reads waiting on any clone
    /// end as at end of file, and writes fail. With `Shutdown::Both` the host's end also
    /// disconnects its client at once, which throws away what the client has not read yet.
    /// `Shutdown::Write` is the graceful end: the client still reads everything written before
    /// it, and sees the end once the last clone of this end is dropped.
    pub fn shutdown(&self, how: std::net::Shutdown) -> io::Result<()> {
        self.closed.send_replace(true);
        if how != std::net::Shutdown::Write
            && let Pipe::Server(p) = &*self.pipe
        {
            let _ = p.disconnect();
        }
        Ok(())
    }

    fn set_read_timeout(&self, timeout: Option<Duration>) {
        *lock(&self.timeout) = timeout;
    }

    /// Runs `op` until it is done, the connection is shut down (`on_close`), or `timeout` passes.
    fn wait<T>(
        &self,
        op: impl Future<Output = io::Result<T>>,
        on_close: impl FnOnce() -> io::Result<T>,
        timeout: Option<Duration>,
    ) -> io::Result<T> {
        if *self.closed.borrow() {
            return on_close();
        }
        let mut closed = self.closed.subscribe();
        let result = runtime()?.block_on(async move {
            let mut op = pin!(op);
            let mut shut = pin!(async move {
                let _ = closed.wait_for(|c| *c).await;
            });
            let mut late = pin!(async move {
                match timeout {
                    Some(t) => tokio::time::sleep(t).await,
                    None => std::future::pending::<()>().await,
                }
            });
            std::future::poll_fn(|cx| {
                if shut.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(None);
                }
                if let Poll::Ready(r) = op.as_mut().poll(cx) {
                    return Poll::Ready(Some(r));
                }
                if late.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(Some(Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "the other end did not answer in time",
                    ))));
                }
                Poll::Pending
            })
            .await
        });
        result.unwrap_or_else(on_close)
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let pipe = Arc::clone(&self.pipe);
        let timeout = *lock(&self.timeout);
        let read = async move {
            loop {
                pipe.readable().await?;
                match pipe.try_read(buf) {
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    r => return r,
                }
            }
        };
        match self.wait(read, || Ok(0), timeout) {
            // The other end closed: end of file, as a socket reads it.
            Err(e) if e.raw_os_error().is_some_and(|c| CLOSED.contains(&c)) => Ok(0),
            r => r,
        }
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let pipe = Arc::clone(&self.pipe);
        let write = async move {
            loop {
                pipe.writable().await?;
                match pipe.try_write(buf) {
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                    r => return r,
                }
            }
        };
        self.wait(write, || Err(io::ErrorKind::BrokenPipe.into()), None)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn server(name: &Path, first: bool) -> io::Result<NamedPipeServer> {
    let handle = runtime()?;
    let _entered = handle.enter();
    ServerOptions::new()
        .first_pipe_instance(first)
        .reject_remote_clients(true)
        .create(name)
}

/// Opens `name` as a client, retrying a busy pipe for a moment.
fn open(name: &Path) -> io::Result<NamedPipeClient> {
    let handle = runtime()?;
    let start = std::time::Instant::now();
    loop {
        let opened = {
            let _entered = handle.enter();
            ClientOptions::new().open(name)
        };
        match opened {
            Err(e) if e.raw_os_error() == Some(ERROR_PIPE_BUSY) && start.elapsed() < BUSY_WAIT => {
                std::thread::sleep(Duration::from_millis(20));
            }
            r => return r,
        }
    }
}

/// The pipe-name prefix every endpoint for a root with this key has.
fn prefix(key: &str) -> String {
    format!(r"\\.\pipe\patina-session-{key}-")
}

/// Checks what a client trusts before it connects: the session folder, if there is one, is a
/// real folder; the record is a regular file; and its endpoint, once read, is a pipe named for
/// this root. Access to the folder is the user profile's own (`%LOCALAPPDATA%`), not checked
/// here. `Ok(false)`: no folder.
pub fn check_client(
    dir: &Path,
    record: &Path,
    endpoint: Option<&Path>,
) -> Result<bool, SessionError> {
    if !check_dir(dir)? {
        return Ok(false);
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
        Ok(_) => {}
    }
    if let Some(endpoint) = endpoint {
        let key = record
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let name = endpoint.to_string_lossy();
        let nonce = name.strip_prefix(&prefix(&key)).unwrap_or_default();
        if nonce.is_empty() || !nonce.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(unsafe_record(format!(
                "{} names the endpoint {name}, not a Patina pipe for this project",
                record.display()
            )));
        }
    }
    Ok(true)
}

/// Whether the session folder exists (`Ok(false)`: no folder), refusing one that is not a
/// real folder.
fn check_dir(dir: &Path) -> Result<bool, SessionError> {
    let hint = "Set PATINA_SESSION_DIR to a folder only you can read.";
    match fs::symlink_metadata(dir) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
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
        Ok(_) => Ok(true),
    }
}

/// A host endpoint: its listening pipe instances and its published record. Dropping it
/// removes the record (only while it is still this host's); the pipe goes with its handles.
pub struct Endpoint {
    listening: Mutex<Vec<NamedPipeServer>>,
    name: PathBuf,
    token: String,
    record: PathBuf,
    closed: std::sync::atomic::AtomicBool,
}

impl Endpoint {
    /// Creates the endpoint for `canonical_root` and publishes its record. A record left by a
    /// host that is gone is replaced.
    ///
    /// # Errors
    /// A live host already serves the root, or creating the pipe or writing the record fails.
    pub fn bind(canonical_root: &Path) -> Result<Self, SessionError> {
        Self::bind_in(&session_dir()?, canonical_root)
    }

    /// [`Self::bind`] with the session folder `dir`.
    ///
    /// # Errors
    /// As [`Self::bind`].
    pub fn bind_in(dir: &Path, canonical_root: &Path) -> Result<Self, SessionError> {
        let failed = |what: &str, e: &io::Error| {
            SessionError::io(
                "session_bind_failed",
                what,
                e,
                "Check the session folder is writable, then start the host again.",
            )
        };
        if !check_dir(dir)? {
            fs::create_dir_all(dir)
                .map_err(|e| failed("Could not create the session folder", &e))?;
        }
        let key = key(canonical_root);
        let record = dir.join(format!("{key}.json"));
        let live = fs::read(&record)
            .ok()
            .and_then(|b| serde_json::from_slice::<Record>(&b).ok())
            .filter(|r| check_client(dir, &record, Some(&r.endpoint)).is_ok())
            .is_some_and(|r| is_live(&r.endpoint, &r.token));
        if live {
            return Err(SessionError::new(
                "session_already_hosted",
                format!(
                    "Another Patina host already serves {}",
                    canonical_root.display()
                ),
                "Attach to it with `patina-mcp --stdio`, or stop that host first.",
            ));
        }
        let token = new_token()?;
        let name = PathBuf::from(format!("{}{}", prefix(&key), new_challenge()?));
        let mut listening = Vec::with_capacity(LISTENING);
        for k in 0..LISTENING {
            listening.push(
                server(&name, k == 0)
                    .map_err(|e| failed("Could not create the session pipe", &e))?,
            );
        }
        let endpoint = Self {
            listening: Mutex::new(listening),
            name,
            token,
            record,
            closed: std::sync::atomic::AtomicBool::new(false),
        };
        endpoint
            .publish(canonical_root)
            .map_err(|e| failed("Could not publish the session record", &e))?;
        Ok(endpoint)
    }

    fn publish(&self, canonical_root: &Path) -> io::Result<()> {
        let record = Record {
            format: RECORD_FORMAT.to_owned(),
            version: RECORD_VERSION,
            root: canonical_root.to_string_lossy().into_owned(),
            endpoint: self.name.clone(),
            token: self.token.clone(),
        };
        let tmp = self
            .record
            .with_extension(format!("json.{}.tmp", std::process::id()));
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        write_line(&mut file, &record)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, &self.record).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
    }

    /// The published pipe name.
    pub fn path(&self) -> &Path {
        &self.name
    }

    /// Waits for the next client, on whichever listening instance it reached, and makes a new
    /// instance in its place. A client that left before it was served spends its instance,
    /// which is replaced, and the wait goes on.
    ///
    /// # Errors
    /// Waiting or making the next instance failed.
    pub fn accept(&self) -> io::Result<Incoming> {
        let handle = runtime()?;
        let mut listening = lock(&self.listening);
        loop {
            if self.is_closed() {
                return Err(closed());
            }
            let (at, connected) = {
                // Each connect lives until one finishes: a dropped one takes its waker with it,
                // and a client arriving later would wake nothing.
                let mut connects: Vec<_> =
                    listening.iter().map(|s| Box::pin(s.connect())).collect();
                handle.block_on(std::future::poll_fn(|cx| {
                    for (i, connect) in connects.iter_mut().enumerate() {
                        if let Poll::Ready(r) = connect.as_mut().poll(cx) {
                            return Poll::Ready((i, r));
                        }
                    }
                    Poll::Pending
                }))
            };
            if self.is_closed() {
                // The client that woke a closed endpoint, or one that came as it closed.
                return Err(closed());
            }
            let spent = std::mem::replace(&mut listening[at], server(&self.name, false)?);
            match connected {
                Ok(()) => {
                    return Ok(Incoming {
                        stream: Stream::new(Pipe::Server(spent)),
                        token: self.token.clone(),
                    });
                }
                Err(e) if e.raw_os_error().is_some_and(|c| CLOSED.contains(&c)) => {}
                Err(e) => return Err(e),
            }
        }
    }

    /// Stops serving: [`Self::accept`], waiting now or called later, returns an error, and the
    /// record is withdrawn. A host that stays running after its session ends (Studio) closes
    /// the endpoint so its accepting thread ends too.
    pub fn close(&self) {
        if !self.closed.swap(true, std::sync::atomic::Ordering::SeqCst) {
            // Wakes an accept waiting now; it sees the endpoint is closed.
            let _ = open(&self.name);
        }
        self.withdraw();
    }

    fn is_closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// Removes the record (only while it is still this host's), so no new client finds this
    /// host. Dropping the endpoint does the same.
    pub fn withdraw(&self) {
        let ours = fs::read(&self.record)
            .ok()
            .and_then(|b| serde_json::from_slice::<Record>(&b).ok())
            .is_some_and(|r| same_token(&r.token, &self.token));
        if ours {
            let _ = fs::remove_file(&self.record);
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
    stream: Stream,
    token: String,
}

impl Incoming {
    /// Reads the client's [`Hello`] (waiting at most five seconds for each line), checks its
    /// version, and proves and checks the token both ways.
    ///
    /// # Errors
    /// The hello is missing, malformed or of another version, or the client's proof of the
    /// token is wrong.
    pub fn hello(&mut self) -> Result<Hello, SessionError> {
        self.stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT));
        let hello = host_handshake(&mut self.stream, &self.token);
        self.stream.set_read_timeout(None);
        hello
    }

    /// Accepts the client: answers its hello, and returns the connection.
    ///
    /// # Errors
    /// Writing the answer failed.
    pub fn welcome(mut self, welcome: &Welcome) -> io::Result<Stream> {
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
pub fn connect(endpoint: &Path) -> io::Result<Stream> {
    let stream = Stream::new(Pipe::Client(open(endpoint)?));
    stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT));
    Ok(stream)
}

pub fn clear_timeout(stream: &Stream) -> io::Result<()> {
    stream.set_read_timeout(None);
    Ok(())
}
