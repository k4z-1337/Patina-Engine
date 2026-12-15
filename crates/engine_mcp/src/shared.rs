//! The shared live session (ADR-0014 Phase 1): one host serves several MCP clients on one map.
//!
//! `patina-mcp --host` opens the map once, holds the project's writer lock and publishes a
//! local endpoint through `engine_session`. A later `patina-mcp --stdio` on the same project
//! finds it and bridges its client there instead of opening a copy of its own. Every client then
//! edits the same document through the same history, under its own name and grant: one client
//! sees another's edits at once, a stale `expected_revision` is refused, and `undo` works across
//! clients.
//!
//! The host answers one request at a time, in arrival order, on the thread that owns the
//! session. Each connection's frames are read on a thread of its own and handed over.
use crate::{
    Permissions,
    project::Host,
    protocol::{self, Server},
};
use engine_scene::ComponentRegistry;
use engine_session::{
    END_OF_INPUT, Endpoint, Hello, Incoming, Request, SessionError, Stream, Welcome,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    io::{self, BufRead, BufReader, Read, Write},
    net::Shutdown,
    path::Path,
    sync::{Arc, Mutex, PoisonError, mpsc},
    thread,
};

/// The most events waiting for the host: a connection that sends faster than the host answers
/// waits to send more.
const EVENT_QUEUE: usize = 1024;
/// The most answers waiting for one client. A client that stops reading its answers for this
/// many is disconnected, so it cannot stall the session for everyone else.
const ANSWER_QUEUE: usize = 64;

enum Event {
    Open {
        id: u64,
        /// Writes this client's answers, on a thread of its own.
        writer: Stream,
        /// Ends the connection when the client stops reading.
        control: Stream,
        grant: Permissions,
    },
    Frame(u64, Vec<u8>),
    /// The client sent its last frame: once everything before is answered, its connection
    /// closes.
    End(u64),
    Closed(u64),
    Stop,
}

/// What every connection is checked against before it is welcomed.
struct Admission {
    scene: String,
    grant: Permissions,
}

impl Admission {
    fn admit(&self, hello: &Hello) -> Result<Permissions, SessionError> {
        if hello.write && !self.grant.write || hello.execute && !self.grant.execute {
            return Err(SessionError::new(
                "session_grant_refused",
                format!(
                    "The client was launched with {}, which this host was not",
                    if hello.write && !self.grant.write {
                        "--write"
                    } else {
                        "--execute"
                    }
                ),
                "Start the host with that flag too, or launch the client without it.",
            ));
        }
        if let Some(scene) = &hello.scene
            && normalize(scene) != self.scene
        {
            return Err(SessionError::new(
                "session_scene_mismatch",
                format!(
                    "This project's shared session holds {}, not {scene}",
                    self.scene
                ),
                "Launch the client without --scene, or with the map the host holds.",
            ));
        }
        Ok(Permissions {
            write: hello.write,
            execute: hello.execute,
        })
    }
}

/// A map path as the host compares it: `/`-separated, without empty or `.` segments.
fn normalize(scene: &str) -> String {
    scene
        .split(['/', '\\'])
        .filter(|s| !s.is_empty() && *s != ".")
        .collect::<Vec<_>>()
        .join("/")
}

/// Hosts the shared session for `project`'s map until `stop` ends (the host's stdin closes),
/// then withdraws the endpoint. The host holds the project's writer lock, so it needs a
/// writable grant; each client may narrow it.
///
/// # Errors
/// The grant is read-only, the project has no map to open, the map cannot be opened, the
/// writer lock is held, or the endpoint cannot be published.
pub fn host_session(
    project: &Path,
    scene: Option<&Path>,
    permissions: Permissions,
    registry: ComponentRegistry,
    stop: impl Read + Send + 'static,
) -> Result<(), Box<dyn Error>> {
    if !permissions.write {
        return Err(SessionError::new(
            "session_host_needs_write",
            "A shared session host needs --write: it holds the project's writer lock for every client",
            "Start the host with --write; clients launched without it stay read-only.",
        )
        .into());
    }
    let mut host = Host::open(project, scene, None, permissions, registry)?;
    let Some((root, scene)) = host.open_map() else {
        return Err(SessionError::new(
            "session_host_needs_map",
            "A shared session host serves a saved project's map, and this folder has none to open",
            "Create or upgrade the project with `patina-mcp --stdio` first, then host it.",
        )
        .into());
    };
    let endpoint = Arc::new(Endpoint::bind(&root)?);
    eprintln!(
        "patina-mcp: hosting {scene} in {} at {}",
        root.display(),
        endpoint.path().display()
    );
    let admission = Arc::new(Admission {
        scene,
        grant: permissions,
    });
    let (tx, rx) = mpsc::sync_channel(EVENT_QUEUE);
    {
        let tx = tx.clone();
        thread::spawn(move || {
            let mut stop = stop;
            let mut sink = [0u8; 256];
            while matches!(stop.read(&mut sink), Ok(n) if n > 0) {}
            let _ = tx.send(Event::Stop);
        });
    }
    {
        let endpoint = Arc::clone(&endpoint);
        thread::spawn(move || {
            let mut next = 0u64;
            while let Ok(incoming) = endpoint.accept() {
                // Connection IDs only name connections inside this process.
                next = next.wrapping_add(1);
                let (id, tx, admission) = (next, tx.clone(), Arc::clone(&admission));
                thread::spawn(move || connection(incoming, id, &tx, &admission));
            }
        });
    }
    let mut clients: BTreeMap<u64, Client> = BTreeMap::new();
    for event in rx {
        match event {
            Event::Open {
                id,
                writer,
                control,
                grant,
            } => {
                let (answers, queue) = mpsc::sync_channel::<Option<Value>>(ANSWER_QUEUE);
                thread::spawn(move || {
                    let mut writer = writer;
                    for answer in queue {
                        let Some(answer) = answer else {
                            // The client's end of input: everything before it is written.
                            let _ = writer.shutdown(Shutdown::Both);
                            break;
                        };
                        if write_line(&mut writer, &answer).is_err() {
                            break;
                        }
                    }
                });
                let server = Server::new(grant);
                clients.insert(
                    id,
                    Client {
                        server,
                        answers,
                        control,
                    },
                );
            }
            Event::Frame(id, frame) => {
                let Some(client) = clients.get_mut(&id) else {
                    continue;
                };
                let named = client.server.client().is_some();
                let response = protocol::respond(&mut client.server, &mut host, &frame);
                if !named {
                    unique_name(&mut clients, id);
                }
                if let Some(response) = response {
                    answer(&mut clients, id, Some(response));
                }
            }
            Event::End(id) => answer(&mut clients, id, None),
            Event::Closed(id) => {
                clients.remove(&id);
            }
            Event::Stop => break,
        }
    }
    endpoint.withdraw();
    Ok(())
}

/// Queues `answer` for client `id` (`None`: close once the answers before it are written). A
/// client whose queue is full has stopped reading and is disconnected.
fn answer(clients: &mut BTreeMap<u64, Client>, id: u64, answer: Option<Value>) {
    let Some(client) = clients.get_mut(&id) else {
        return;
    };
    match client.answers.try_send(answer) {
        Ok(()) => {}
        Err(mpsc::TrySendError::Full(_)) => {
            eprintln!("patina-mcp: a client stopped reading its answers; disconnecting it");
            let _ = client.control.shutdown(Shutdown::Both);
            clients.remove(&id);
        }
        Err(mpsc::TrySendError::Disconnected(_)) => {
            clients.remove(&id);
        }
    }
}

/// Keeps each connected client's actor its own: one that names itself as another connected
/// client did becomes `<name>#<connection>`, so a plain undo never takes back the other's
/// entries and a conflict's `by` tells them apart. `history_list`'s `you` says which it is.
fn unique_name(clients: &mut BTreeMap<u64, Client>, id: u64) {
    let Some(name) = clients
        .get(&id)
        .and_then(|c| c.server.client())
        .map(str::to_owned)
    else {
        return;
    };
    // Compared as actors, which keep only the name's first characters.
    let actor = engine_scene::actor::stdio;
    let taken = |n: &str| {
        let wanted = actor(n);
        clients
            .iter()
            .any(|(k, c)| *k != id && c.server.client().is_some_and(|o| actor(o) == wanted))
    };
    if taken(&name) {
        // The suffix goes inside the kept characters, so the actor carries it.
        let with = |suffix: &str| {
            let room =
                engine_scene::actor::MAX_CLIENT_NAME_CHARS.saturating_sub(suffix.chars().count());
            format!("{}{suffix}", name.chars().take(room).collect::<String>())
        };
        let mut unique = with(&format!("#{id}"));
        let mut n = 1u32;
        while taken(&unique) {
            n = n.saturating_add(1);
            unique = with(&format!("#{id}.{n}"));
        }
        if let Some(c) = clients.get_mut(&id) {
            c.server.rename(unique);
        }
    }
}

struct Client {
    server: Server,
    answers: mpsc::SyncSender<Option<Value>>,
    control: Stream,
}

/// Welcomes one client after checking its hello, then hands its frames to the host until it
/// disconnects.
fn connection(
    mut incoming: Incoming,
    id: u64,
    tx: &mpsc::SyncSender<Event>,
    admission: &Admission,
) {
    let grant = match incoming.hello().and_then(|h| admission.admit(&h)) {
        Ok(grant) => grant,
        Err(why) => return incoming.refuse(&why),
    };
    let welcome = Welcome {
        scene: admission.scene.clone(),
    };
    let Ok(stream) = incoming.welcome(&welcome) else {
        return;
    };
    let (Ok(writer), Ok(control)) = (stream.try_clone(), stream.try_clone()) else {
        return;
    };
    let open = Event::Open {
        id,
        writer,
        control,
        grant,
    };
    if tx.send(open).is_err() {
        return;
    }
    let mut reader = BufReader::new(stream);
    let mut frame = Vec::new();
    // An oversized frame ends the connection, as it ends a stdio session.
    while let Ok(true) = protocol::read_frame(&mut reader, &mut frame) {
        let event = if frame == END_OF_INPUT {
            Event::End(id)
        } else {
            Event::Frame(id, std::mem::take(&mut frame))
        };
        if tx.send(event).is_err() {
            return;
        }
    }
    let _ = tx.send(Event::Closed(id));
}

fn write_line(mut out: impl Write, value: &Value) -> io::Result<()> {
    let mut bytes = serde_json::to_vec(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    out.write_all(&bytes)?;
    out.flush()
}

/// Attaches to the live host serving `project`, if there is one, asking for `permissions` on
/// `scene` (if named). `Ok(None)` means no live host: the caller opens its own session.
///
/// A client that names a save archive never attaches: shared sessions do not carry archives
/// yet, so it opens its own session as before.
///
/// # Errors
/// A live host refused the client, or its record or handshake could not be read.
pub fn attach(
    project: &Path,
    scene: Option<&Path>,
    archive: bool,
    permissions: Permissions,
) -> Result<Option<Stream>, SessionError> {
    if archive {
        return Ok(None);
    }
    let Ok(root) = project.canonicalize() else {
        return Ok(None);
    };
    let request = Request {
        write: permissions.write,
        execute: permissions.execute,
        scene: scene.map(|s| normalize(&s.to_string_lossy())),
    };
    Ok(engine_session::attach(&root, &request)?.map(|(stream, _)| stream))
}

/// Carries one MCP client's stdio to the shared host over `stream` until the client closes its
/// input. If the host stops, every request still waiting, and every later one, is answered with
/// a `session_host_gone` error rather than left hanging.
///
/// # Errors
/// Reading the client's input or writing its output failed.
pub fn bridge(
    stream: Stream,
    mut input: impl BufRead,
    output: impl Write + Send + 'static,
) -> Result<(), Box<dyn Error>> {
    let output = Arc::new(Mutex::new(output));
    let waiting = Arc::new(Mutex::new(Waiting::default()));
    let mut to_host = stream.try_clone()?;
    let from_host = {
        let (output, waiting) = (Arc::clone(&output), Arc::clone(&waiting));
        thread::spawn(move || relay_answers(stream, &output, &waiting))
    };
    let mut frame = Vec::new();
    while protocol::read_frame(&mut input, &mut frame)? {
        // A last line without its newline is still a line, as a stdio session reads it.
        if frame.last() != Some(&b'\n') {
            frame.push(b'\n');
        }
        if frame == END_OF_INPUT {
            // Not JSON, so answered here as the host would answer it, never passed on.
            write_line(
                &mut *lock(&output),
                &protocol::error(&Value::Null, -32700, "Parse error"),
            )?;
            continue;
        }
        let id = answered_id(&frame);
        let key = id.as_ref().map(Value::to_string);
        let gone = {
            let mut w = lock(&waiting);
            if !w.gone
                && let Some(key) = &key
            {
                w.ids.insert(key.clone());
            }
            w.gone
        };
        if gone {
            if let Some(id) = &id {
                write_line(&mut *lock(&output), &host_gone(id))?;
            }
        } else if to_host.write_all(&frame).is_err() {
            let mut w = lock(&waiting);
            w.gone = true;
            // Answered here only if the relay has not answered it already.
            if let (Some(id), Some(key)) = (&id, &key)
                && w.ids.remove(key)
            {
                drop(w);
                write_line(&mut *lock(&output), &host_gone(id))?;
            }
        }
    }
    // The client is done. A Windows pipe has no half-close for the host to read as the end, so
    // the bridge says so: the host answers everything before, then closes the connection, and
    // the relay ends with the last answer.
    let _ = to_host.write_all(END_OF_INPUT);
    let _ = from_host.join();
    let _ = to_host.shutdown(Shutdown::Both);
    Ok(())
}

#[derive(Default)]
struct Waiting {
    /// Requests sent to the host and not yet answered, by their JSON-encoded ID.
    ids: BTreeSet<String>,
    gone: bool,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The ID the host will answer `frame` with: a request's own ID, when the request is one the
/// host answers by ID (`jsonrpc` 2.0, a method, and a string or integer ID). The host answers
/// any other frame with a null ID, or not at all, so it is not waited for.
fn answered_id(frame: &[u8]) -> Option<Value> {
    let request: Value = serde_json::from_slice(frame).ok()?;
    let id = request.get("id")?;
    (request.get("jsonrpc").and_then(Value::as_str) == Some("2.0")
        && request.get("method").is_some_and(Value::is_string)
        && (id.is_string() || id.is_i64() || id.is_u64()))
    .then(|| id.clone())
}

fn relay_answers(stream: Stream, output: &Mutex<impl Write>, waiting: &Mutex<Waiting>) {
    let mut reader = BufReader::new(stream);
    let mut frame = Vec::new();
    // The host's answers are not capped as requests are: a large script or entity is answered
    // whole, as a stdio session answers it.
    loop {
        frame.clear();
        match reader.read_until(b'\n', &mut frame) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if let Some(id) = serde_json::from_slice::<Value>(&frame)
            .ok()
            .and_then(|v| v.get("id").cloned())
        {
            lock(waiting).ids.remove(&id.to_string());
        }
        let mut out = lock(output);
        if out.write_all(&frame).and_then(|()| out.flush()).is_err() {
            lock(waiting).gone = true;
            return;
        }
    }
    // The host stopped: answer what it never will.
    let ids = {
        let mut w = lock(waiting);
        w.gone = true;
        std::mem::take(&mut w.ids)
    };
    let mut out = lock(output);
    for id in ids {
        if let Ok(id) = serde_json::from_str::<Value>(&id) {
            let _ = write_line(&mut *out, &host_gone(&id));
        }
    }
}

fn host_gone(id: &Value) -> Value {
    let (message, hint) = (
        "The shared session's host has stopped, or disconnected this client after it stopped reading its answers.",
        "Check the host is running (`patina-mcp --host`), then restart this MCP server to attach again.",
    );
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000,
        "message": format!("session_host_gone: {message}"),
        "data": {"code": "session_host_gone", "message": message, "path": "session", "hint": hint}}})
}
