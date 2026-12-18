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
//! session. Each connection's frames are read on a thread of its own and handed over through
//! the [`Hub`], which wakes the owner when work arrives.
use crate::{
    Permissions,
    project::Host,
    protocol::{self, Server},
    session::{Heartbeats, failure},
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
    sync::{
        Arc, Condvar, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

// Private bridge traffic, like END_OF_INPUT. Neither is a valid JSON request.
const HEARTBEAT: &[u8] = b"\0patina-session-heartbeat\n";
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(10);

/// The most events waiting for the host: a connection that sends faster than the host answers
/// waits to send more.
const EVENT_QUEUE: usize = 1024;
/// The most answers waiting for one client's writer.
const ANSWER_QUEUE: usize = 64;
/// The most frames one client may have with the host unanswered. Its forwarder waits for
/// credits from the writer. Its answers then always fit its queue (with room for
/// the end of input), so a burst of pipelined requests waits in the client's own socket instead
/// of overflowing the queue, and a client that stops reading stalls only itself.
const IN_FLIGHT: u32 = 63;
const _: () = assert!((IN_FLIGHT as usize) < ANSWER_QUEUE);

/// One connection's frames with the host and not yet answered ([`IN_FLIGHT`]).
#[derive(Default)]
pub(crate) struct Credits {
    /// Frames in flight, and whether the connection's writer has ended.
    state: Mutex<(u32, bool)>,
    freed: Condvar,
}

impl Credits {
    /// Waits for room for one more frame; `false` once the writer has ended.
    fn acquire(&self) -> bool {
        let mut state = lock(&self.state);
        while state.0 >= IN_FLIGHT && !state.1 {
            state = self
                .freed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if state.1 {
            return false;
        }
        state.0 += 1;
        true
    }

    /// A frame was answered (its answer written) or needs no answer.
    fn release(&self) {
        let mut state = lock(&self.state);
        state.0 = state.0.saturating_sub(1);
        self.freed.notify_one();
    }

    /// The writer ended: the connection stops waiting.
    fn close(&self) {
        lock(&self.state).1 = true;
        self.freed.notify_all();
    }
}

pub(crate) enum Event {
    Open {
        id: u64,
        /// Writes this client's answers, on a thread of its own.
        writer: Stream,
        /// Ends the connection when the client stops reading.
        control: Stream,
        grant: Permissions,
        credits: Arc<Credits>,
        receipts: Arc<Heartbeats>,
        attachment: Attachment,
    },
    Frame(u64, Vec<u8>, u64),
    /// One optional wake for all receipts already recorded by readers.
    Heartbeat,
    /// The client sent its last frame: once everything before is answered, its connection
    /// closes.
    End(u64),
    Closed(u64),
    Stop,
}

/// What every connection is checked against before it is welcomed.
pub(crate) struct Admission {
    state: Mutex<Hosted>,
    grant: Permissions,
}

struct Hosted {
    scene: String,
    generation: u64,
    attached: BTreeSet<u64>,
}

/// Reserve before writing Welcome. Transfer the reservation through the queue to the
/// owner, so failed handshakes, uninitialized clients and disconnects all count correctly.
pub(crate) struct Attachment {
    admission: Arc<Admission>,
    id: u64,
}

impl Drop for Attachment {
    fn drop(&mut self) {
        lock(&self.admission.state).attached.remove(&self.id);
    }
}

/// The document a frame was queued against. Only the owner can switch documents.
#[derive(Clone)]
pub(crate) struct Binding {
    admission: Arc<Admission>,
    generation: u64,
    caller: Option<u64>,
}

impl Binding {
    fn check(&self, hosted: &Hosted) -> Result<(), Value> {
        if hosted.generation != self.generation {
            let mut error = failure(
                "document_changed",
                "The host changed documents after this request was queued",
                &hosted.scene,
                "Read session_info and retry against the current document.",
            );
            error["expected"] = json!(self.generation.to_string());
            error["actual"] = json!(hosted.generation.to_string());
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn check_current(&self) -> Result<(), Value> {
        self.check(&lock(&self.admission.state))
    }

    /// The caller prepares the document before entering here. Commit only in memory
    /// while admission is locked and publish the new path before another hello can pass.
    pub(crate) fn switch<T>(
        &self,
        dry_run: bool,
        action: impl FnOnce() -> Result<(String, T), Value>,
    ) -> Result<T, Value> {
        let mut hosted = lock(&self.admission.state);
        self.check(&hosted)?;
        let exclusive = match self.caller {
            Some(id) => hosted.attached.len() == 1 && hosted.attached.contains(&id),
            None => hosted.attached.is_empty(),
        };
        if !exclusive {
            let mut error = failure(
                "document_busy",
                "Other clients are attached to the shared map",
                &hosted.scene,
                "Disconnect the other clients before opening another map.",
            );
            error["expected"] = json!("exclusive access");
            error["actual"] = json!("shared access");
            return Err(error);
        }
        let next = hosted.generation.checked_add(1).ok_or_else(|| {
            failure(
                "document_generation_exhausted",
                "No document generations remain",
                &hosted.scene,
                "Restart the shared host.",
            )
        })?;
        let (scene, result) = action()?;
        if !dry_run {
            hosted.scene = scene;
            hosted.generation = next;
        }
        Ok(result)
    }
}

impl Admission {
    pub(crate) fn new(scene: String, grant: Permissions) -> Self {
        Self {
            state: Mutex::new(Hosted {
                scene,
                generation: 0,
                attached: BTreeSet::new(),
            }),
            grant,
        }
    }

    fn admit(
        self: &Arc<Self>,
        id: u64,
        hello: &Hello,
    ) -> Result<(Permissions, Welcome, Attachment), SessionError> {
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
        let mut hosted = lock(&self.state);
        if let Some(scene) = &hello.scene
            && normalize(scene) != hosted.scene
        {
            return Err(SessionError::new(
                "session_scene_mismatch",
                format!(
                    "This project's shared session holds {}, not {scene}",
                    hosted.scene
                ),
                "Launch the client without --scene, or with the map the host holds.",
            ));
        }
        let grant = Permissions {
            write: hello.write,
            execute: hello.execute,
        };
        let welcome = Welcome {
            scene: hosted.scene.clone(),
        };
        hosted.attached.insert(id);
        Ok((
            grant,
            welcome,
            Attachment {
                admission: Arc::clone(self),
                id,
            },
        ))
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
    let endpoint = Endpoint::bind(&root)?;
    eprintln!(
        "patina-mcp: hosting {scene} in {} at {}",
        root.display(),
        endpoint.path().display()
    );
    let hub = Hub::start(
        endpoint,
        Admission::new(scene, permissions),
        Arc::new(|| {}),
    );
    {
        let stop_host = hub.stopper();
        thread::spawn(move || {
            let mut stop = stop;
            let mut sink = [0u8; 256];
            while matches!(stop.read(&mut sink), Ok(n) if n > 0) {}
            stop_host.stop();
        });
    }
    let mut hub = hub;
    while let Some(event) = hub.recv(&mut host) {
        if !hub.handle(event, &mut host) {
            break;
        }
    }
    hub.close();
    Ok(())
}

/// Wakes the thread that owns the session when work arrives for it. Called from connection
/// threads, at most once until the owner next finds the queue empty.
pub(crate) type Wake = Arc<dyn Fn() + Send + Sync>;

/// The shared session's connections, as the thread that owns the session sees them: it takes
/// their events in arrival order ([`Self::recv`], [`Self::try_recv`]) and answers each
/// ([`Self::handle`]) against the session it owns, then [`Self::close`]s.
pub(crate) struct Hub {
    started: Instant,
    calls_served: u64,
    endpoint: Arc<Endpoint>,
    events: mpsc::Receiver<Event>,
    to_host: ToHost,
    clients: BTreeMap<u64, Client>,
    accepting: Option<thread::JoinHandle<()>>,
    connections: Arc<Mutex<Connections>>,
    admission: Arc<Admission>,
}

/// Every welcomed connection still open, by ID, so closing the hub ends them all, including
/// any whose opening the owner has not handled yet.
#[derive(Default)]
struct Connections {
    closed: bool,
    live: BTreeMap<u64, Stream>,
}

impl Connections {
    /// Keeps `control` to end connection `id` when the hub closes. `false`: it has closed
    /// already, and the connection is ended now.
    fn register(connections: &Mutex<Self>, id: u64, control: Stream) -> bool {
        let mut c = lock(connections);
        if c.closed {
            drop(c);
            let _ = control.shutdown(Shutdown::Both);
            return false;
        }
        c.live.insert(id, control);
        true
    }

    fn close(connections: &Mutex<Self>) {
        let mut c = lock(connections);
        c.closed = true;
        let streams = std::mem::take(&mut c.live);
        drop(c);
        for control in streams.into_values() {
            let _ = control.shutdown(Shutdown::Both);
        }
    }
}

/// Hands events to the owner and wakes it, once until it next finds nothing waiting.
#[derive(Clone)]
struct ToHost {
    tx: mpsc::SyncSender<Event>,
    pending: Arc<AtomicBool>,
    heartbeat_pending: Arc<AtomicBool>,
    wake: Wake,
}

impl ToHost {
    fn send(&self, event: Event) -> Result<(), ()> {
        self.tx.send(event).map_err(drop)?;
        self.notify();
        Ok(())
    }

    // Every event checks expiry. One outstanding heartbeat wake is enough for
    // all readers, and a full queue already guarantees a check on dispatch.
    fn heartbeat(&self) {
        if self.heartbeat_pending.swap(true, Ordering::SeqCst) {
            return;
        }
        if self.tx.try_send(Event::Heartbeat).is_ok() {
            self.notify();
        } else {
            self.heartbeat_pending.store(false, Ordering::SeqCst);
        }
    }

    fn notify(&self) {
        if !self.pending.swap(true, Ordering::SeqCst) {
            (self.wake)();
        }
    }
}

/// Stops a [`Hub`]'s owner from another thread: its next [`Hub::recv`] gets the stop.
pub(crate) struct Stopper(ToHost);

impl Stopper {
    pub(crate) fn stop(&self) {
        let _ = self.0.send(Event::Stop);
    }
}

impl Hub {
    pub(crate) fn activity(&self) -> crate::embed::HostActivity {
        // Connection IDs are assigned in accept order. Walk the same clients
        // as session_info, including the host's renames for duplicate actors.
        let agents = self
            .clients
            .iter()
            .filter_map(|(&id, client)| Some(display_actor(id, client.server.client()?)))
            .collect();
        crate::embed::HostActivity {
            agents,
            calls_served: self.calls_served,
            uptime_ms: u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX),
        }
    }

    /// The actor must still own this connection. A client can reuse a name
    /// after a disconnect, even during the pump that produced the change.
    pub(crate) fn gesture_recipient(
        &self,
        actor: &str,
        revision: u64,
    ) -> Option<Arc<engine_scene::commands::GestureNotices>> {
        self.clients
            .values()
            .find(|c| {
                c.joined_at < revision
                    && c.server
                        .client()
                        .is_some_and(|name| engine_scene::actor::stdio(name) == actor)
            })
            .map(|c| c.notices.clone())
    }

    /// Serves `endpoint`: each client is checked against `admission`, and `wake` is called
    /// when events arrive for the owner.
    pub(crate) fn start(endpoint: Endpoint, admission: Admission, wake: Wake) -> Self {
        let started = Instant::now();
        let endpoint = Arc::new(endpoint);
        let (tx, events) = mpsc::sync_channel(EVENT_QUEUE);
        let to_host = ToHost {
            tx,
            pending: Arc::new(AtomicBool::new(false)),
            heartbeat_pending: Arc::default(),
            wake,
        };
        let admission = Arc::new(admission);
        let admitting = Arc::clone(&admission);
        let connections = Arc::new(Mutex::new(Connections::default()));
        let accepting = {
            let (endpoint, to_host) = (Arc::clone(&endpoint), to_host.clone());
            let connections = Arc::clone(&connections);
            thread::spawn(move || {
                let mut next = 0u64;
                while let Ok(incoming) = endpoint.accept() {
                    // Connection IDs only name connections inside this process.
                    let Some(id) = next.checked_add(1) else {
                        incoming.refuse(&SessionError::new(
                            "session_connections_exhausted",
                            "This host has exhausted its connection IDs",
                            "Restart the shared host.",
                        ));
                        continue;
                    };
                    next = id;
                    let to_host = to_host.clone();
                    let admission = Arc::clone(&admitting);
                    let connections = Arc::clone(&connections);
                    thread::spawn(move || {
                        connection(incoming, id, &to_host, &admission, &connections);
                    });
                }
            })
        };
        Self {
            started,
            calls_served: 0,
            endpoint,
            events,
            to_host,
            clients: BTreeMap::new(),
            accepting: Some(accepting),
            connections,
            admission,
        }
    }

    /// The hosted map is now `scene` (project-relative): clients that join from now on are
    /// checked against it and told it.
    pub(crate) fn hosted_map_moved(&self, scene: &str) {
        lock(&self.admission.state).scene = scene.to_owned();
    }

    pub(crate) fn studio_binding(&self) -> Binding {
        Binding {
            admission: Arc::clone(&self.admission),
            generation: lock(&self.admission.state).generation,
            caller: None,
        }
    }

    pub(crate) fn stopper(&self) -> Stopper {
        Stopper(self.to_host.clone())
    }

    /// Wake an idle command-line host to expire a lease even when no client sends a frame.
    fn recv(&mut self, host: &mut Host) -> Option<Event> {
        loop {
            match self.events.recv_timeout(Duration::from_secs(1)) {
                Ok(event) => return Some(event),
                Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Some(session) = host.session_mut() {
                        session.expire_lease();
                    }
                }
            }
        }
    }

    /// The next event if one is waiting. Finding none re-arms the wake, so the next event to
    /// arrive wakes the owner again.
    pub(crate) fn try_recv(&mut self) -> Option<Event> {
        if let Ok(event) = self.events.try_recv() {
            return Some(event);
        }
        self.to_host.pending.store(false, Ordering::SeqCst);
        // One that arrived before the wake was re-armed woke no one.
        self.events.try_recv().ok()
    }

    /// Answers `event` against `host`. `false`: the hub was told to stop.
    pub(crate) fn handle(&mut self, event: Event, host: &mut Host) -> bool {
        self.handle_with(event, host, None)
    }

    /// [`Self::handle`], with the map's host for requests answered between lends.
    pub(crate) fn handle_with(
        &mut self,
        event: Event,
        host: &mut Host,
        lender: Option<&mut dyn crate::embed::Lender>,
    ) -> bool {
        if let Some(session) = host.session_mut() {
            session.expire_lease();
        }
        let clients = &mut self.clients;
        match event {
            Event::Open {
                id,
                writer,
                control,
                grant,
                credits,
                receipts,
                attachment,
            } => {
                let (answers, queue) = mpsc::sync_channel::<Option<Value>>(ANSWER_QUEUE);
                let written = Arc::clone(&credits);
                let to_host = self.to_host.clone();
                thread::spawn(move || {
                    let mut writer = writer;
                    for answer in queue {
                        let Some(answer) = answer else {
                            // The client's end of input: everything before it is written, and
                            // read by the client before it sees the end. (A Windows pipe's
                            // disconnect would throw away what it has not read yet.)
                            let how = if cfg!(windows) {
                                Shutdown::Write
                            } else {
                                Shutdown::Both
                            };
                            let _ = writer.shutdown(how);
                            break;
                        };
                        if write_line(&mut writer, &answer).is_err() {
                            // The reader may be idle, with no more frames to prompt a check.
                            written.close();
                            let _ = writer.shutdown(Shutdown::Both);
                            let _ = to_host.send(Event::Closed(id));
                            return;
                        }
                        written.release();
                    }
                    written.close();
                });
                let server = Server::new(grant);
                clients.insert(
                    id,
                    Client {
                        joined_at: host.session_mut().map_or(0, |s| s.map_revision()),
                        notices: Arc::default(),
                        server,
                        answers,
                        control,
                        credits,
                        receipts,
                        _attachment: attachment,
                    },
                );
            }
            Event::Frame(id, frame, generation) => {
                // Who is connected now, for `session_info.session`: every client that has
                // named itself, in the order they connected.
                host.set_present(
                    clients
                        .values()
                        .filter_map(|c| {
                            Some(crate::session::Present {
                                actor: engine_scene::actor::stdio(c.server.client()?),
                                grant: c.server.grant(),
                                notices: Arc::downgrade(&c.notices),
                            })
                        })
                        .collect(),
                );
                let Some(client) = clients.get_mut(&id) else {
                    return true;
                };
                let named = client.server.client().is_some();
                let before = lock(&self.admission.state).generation;
                let response = {
                    struct Caller<'a>(&'a mut Host);
                    impl Drop for Caller<'_> {
                        fn drop(&mut self) {
                            if let Some(session) = self.0.session_mut() {
                                session.set_binding(None);
                                session.set_connection(None);
                            }
                        }
                    }
                    if let Some(session) = host.session_mut() {
                        session.set_connection(Some((id, &client.receipts)));
                        session.set_binding(Some(Binding {
                            admission: Arc::clone(&self.admission),
                            generation,
                            caller: Some(id),
                        }));
                    }
                    let caller = Caller(host);
                    protocol::respond_with(&mut client.server, caller.0, &frame, lender)
                };
                // Studio follows a move between lends in pump_with. The headless
                // host must also publish its new scene before returning success.
                if let Some(session) = host.session_mut()
                    && !session.is_lent()
                    && let Some(scene) = session.take_moved()
                {
                    lock(&self.admission.state).scene = scene;
                }
                if before != lock(&self.admission.state).generation {
                    // A successful switch has just this caller. Invalidate old gesture
                    // recipients even if the same map is opened again later.
                    client.notices = Arc::default();
                    client.joined_at = host.session_mut().map_or(0, |s| s.map_revision());
                }
                if !named {
                    unique_name(clients, id);
                }
                if let Some(response) = response {
                    if answered_call(&frame, &response) {
                        self.calls_served = self.calls_served.saturating_add(1);
                    }
                    answer(clients, host, id, response);
                } else if let Some(client) = clients.get(&id) {
                    // A notification: nothing will be written for it.
                    client.credits.release();
                }
            }
            Event::Heartbeat => self
                .to_host
                .heartbeat_pending
                .store(false, Ordering::SeqCst),
            Event::End(id) => {
                // Retire the connection immediately. Its writer drains earlier answers in
                // order before closing, including on Windows where disconnect discards them.
                disconnect(clients, host, id, true);
            }
            Event::Closed(id) => {
                disconnect(clients, host, id, false);
            }
            Event::Stop => {
                self.disconnect_all(host);
                return false;
            }
        }
        true
    }

    pub(crate) fn disconnect_all(&mut self, host: &mut Host) {
        if let Some(session) = host.session_mut() {
            for &id in self.clients.keys() {
                session.lease_disconnect(id);
            }
        }
    }

    /// Stops serving: no new client is accepted, the accepting thread ends, and every
    /// connected client is disconnected, so its bridge answers what is still waiting with
    /// `session_host_gone`. The endpoint's record is withdrawn.
    pub(crate) fn close(mut self) {
        self.endpoint.close();
        if let Some(accepting) = self.accepting.take() {
            let _ = accepting.join();
        }
        Connections::close(&self.connections);
        self.clients.clear();
    }
}

/// Use the bounded session actor, never the initialization payload. Paths,
/// control characters and key/value strings have no place in the status bar.
fn display_actor(id: u64, name: &str) -> String {
    // Reserve brackets for aliases, so a name can never mimic one.
    const MAX_LABEL_BYTES: u64 = 48;
    if u64::try_from(name.len()).is_ok_and(|n| n <= MAX_LABEL_BYTES)
        && !name.is_empty()
        && name.trim() == name
        && name
            .chars()
            .all(|c| c.is_alphanumeric() || " ._#-()".contains(c))
    {
        let lower = name.to_ascii_lowercase();
        if !["bearer ", "sk-", "ghp_", "github_pat_"]
            .into_iter()
            .any(|s| lower.starts_with(s))
        {
            return engine_scene::actor::stdio(name);
        }
    }
    format!("stdio:[agent {id}]")
}

fn answered_call(frame: &[u8], response: &Value) -> bool {
    // protocol::tool_result always includes isError for both outcomes. Only
    // protocol-level refusals (e.g. an unknown tool) need a second parse.
    response["result"]["isError"].is_boolean()
        || (response.get("error").is_some()
            && serde_json::from_slice::<Value>(frame).is_ok_and(|request| {
                let id = &request["id"];
                request["jsonrpc"] == "2.0"
                    && request["method"] == "tools/call"
                    && (id.is_string() || id.is_i64() || id.is_u64())
            }))
}

impl Drop for Hub {
    fn drop(&mut self) {
        if self.accepting.take().is_some() {
            self.endpoint.close();
            Connections::close(&self.connections);
        }
    }
}

/// Queues `answer` for client `id`. A client has at most [`IN_FLIGHT`] frames unanswered, so
/// its queue should never fill. Were it full, the
/// owner would rather disconnect the client than wait on it.
fn answer(clients: &mut BTreeMap<u64, Client>, host: &mut Host, id: u64, answer: Value) {
    let Some(client) = clients.get(&id) else {
        return;
    };
    match client.answers.try_send(Some(answer)) {
        Ok(()) => {}
        Err(mpsc::TrySendError::Full(_)) => {
            eprintln!("patina-mcp: a client's answer queue is full; disconnecting it");
            disconnect(clients, host, id, false);
        }
        Err(mpsc::TrySendError::Disconnected(_)) => {
            disconnect(clients, host, id, false);
        }
    }
}

fn disconnect(clients: &mut BTreeMap<u64, Client>, host: &mut Host, id: u64, drain: bool) {
    if let Some(client) = clients.remove(&id) {
        if let Some(session) = host.session_mut() {
            session.lease_disconnect(id);
        }
        if !drain || client.answers.try_send(None).is_err() {
            client.credits.close();
            let _ = client.control.shutdown(Shutdown::Both);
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
    joined_at: u64,
    notices: Arc<engine_scene::commands::GestureNotices>,
    server: Server,
    answers: mpsc::SyncSender<Option<Value>>,
    control: Stream,
    credits: Arc<Credits>,
    receipts: Arc<Heartbeats>,
    _attachment: Attachment,
}

/// Welcomes one client after checking its hello, then hands its frames to the host until it
/// disconnects.
fn connection(
    mut incoming: Incoming,
    id: u64,
    tx: &ToHost,
    admission: &Arc<Admission>,
    connections: &Mutex<Connections>,
) {
    let (grant, welcome, attachment) = match incoming.hello().and_then(|h| admission.admit(id, &h))
    {
        Ok(admitted) => admitted,
        Err(why) => return incoming.refuse(&why),
    };
    let Ok(stream) = incoming.welcome(&welcome) else {
        return;
    };
    let (Ok(writer), Ok(control), Ok(ending)) =
        (stream.try_clone(), stream.try_clone(), stream.try_clone())
    else {
        return;
    };
    if !Connections::register(connections, id, ending) {
        return;
    }
    // However the connection ends, the hub no longer needs to end it.
    let _registered = Registered(connections, id);
    let credits = Arc::new(Credits::default());
    let receipts = Arc::new(Heartbeats::default());
    let open = Event::Open {
        id,
        writer,
        control,
        grant,
        credits: Arc::clone(&credits),
        receipts: Arc::clone(&receipts),
        attachment,
    };
    if tx.send(open).is_err() {
        return;
    }
    // A rendezvous gives the reader one frame of lookahead without another
    // request queue. While the forwarder waits on that frame, the reader can
    // still stamp following beats. A second real frame backpressures the stream.
    thread::scope(|scope| {
        let (send, frames) = mpsc::sync_channel(0);
        scope.spawn(move || {
            for event in frames {
                if matches!(event, Event::Frame(..)) && !credits.acquire() {
                    break;
                }
                if tx.send(event).is_err() {
                    return;
                }
            }
            let _ = tx.send(Event::Closed(id));
        });
        let mut reader = BufReader::new(stream);
        let mut frame = Vec::new();
        // An oversized frame ends the connection, as it ends a stdio session.
        while let Ok(true) = protocol::read_frame(&mut reader, &mut frame) {
            if frame == HEARTBEAT {
                receipts.receive();
                tx.heartbeat();
                continue;
            }
            let event = if frame == END_OF_INPUT {
                Event::End(id)
            } else {
                // Capture the document before any wait, including the rendezvous.
                let generation = lock(&admission.state).generation;
                Event::Frame(id, std::mem::take(&mut frame), generation)
            };
            if send.send(event).is_err() {
                break;
            }
        }
    });
}

/// Takes a connection out of [`Connections`] when its thread ends.
struct Registered<'a>(&'a Mutex<Connections>, u64);

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        lock(self.0).live.remove(&self.1);
    }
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
    input: impl BufRead,
    output: impl Write + Send + 'static,
) -> Result<(), Box<dyn Error>> {
    bridge_with_interval(stream, input, output, HEARTBEAT_INTERVAL)
}

// Only this thread writes to the host. A busy client cannot starve the heartbeat,
// and a slow write never queues a backlog of missed beats.
fn send_frames(
    to_host: &mut impl Write,
    frames: mpsc::Receiver<Vec<u8>>,
    interval: Duration,
) -> io::Result<()> {
    let mut last = Instant::now();
    loop {
        match frames.recv_timeout(interval.saturating_sub(last.elapsed())) {
            Ok(frame) => {
                to_host.write_all(&frame)?;
                if frame == END_OF_INPUT {
                    return Ok(());
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(io::Error::other("bridge input stopped"));
            }
        }
        if last.elapsed() >= interval {
            to_host.write_all(HEARTBEAT)?;
            last = Instant::now();
        }
    }
}

fn bridge_with_interval(
    stream: Stream,
    mut input: impl BufRead,
    mut output: impl Write + Send + 'static,
    interval: Duration,
) -> Result<(), Box<dyn Error>> {
    let waiting = Arc::new(Mutex::new(Waiting::default()));
    let mut sending = stream.try_clone()?;
    let control = stream.try_clone()?;
    let (to_host, frames) = mpsc::sync_channel(1);
    let sender = thread::spawn(move || {
        if send_frames(&mut sending, frames, interval).is_err() {
            let _ = sending.shutdown(Shutdown::Both);
        }
    });
    // The relay and local refusals share one output writer. No state lock is
    // held over a possibly blocking pipe write in either direction.
    let (answers, replies) = mpsc::sync_channel::<Vec<u8>>(1);
    let writer = thread::spawn(move || {
        for bytes in replies {
            if let Err(error) = output.write_all(&bytes).and_then(|()| output.flush()) {
                let _ = control.shutdown(Shutdown::Both);
                return Err(error);
            }
        }
        Ok(())
    });
    let from_host = {
        let (answers, waiting) = (answers.clone(), Arc::clone(&waiting));
        thread::spawn(move || relay_answers(stream, &answers, &waiting))
    };
    let mut frame = Vec::new();
    while protocol::read_frame(&mut input, &mut frame)? {
        // A last line without its newline is still a line, as a stdio session reads it.
        if frame.last() != Some(&b'\n') {
            frame.push(b'\n');
        }
        if frame == END_OF_INPUT || frame == HEARTBEAT {
            // Not JSON, so answered here as the host would answer it, never passed on.
            local_answer(
                &answers,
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
                local_answer(&answers, &host_gone(id))?;
            }
        } else if to_host.send(std::mem::take(&mut frame)).is_err() {
            let mut w = lock(&waiting);
            w.gone = true;
            // Answered here only if the relay has not answered it already.
            if let (Some(id), Some(key)) = (&id, &key)
                && w.ids.remove(key)
            {
                drop(w);
                local_answer(&answers, &host_gone(id))?;
            }
        }
    }
    // The client is done. A Windows pipe has no half-close for the host to read as the end, so
    // the bridge says so: the host answers everything before, then closes the connection, and
    // the relay ends with the last answer.
    let _ = to_host.send(END_OF_INPUT.to_vec());
    let _ = sender.join();
    let _ = from_host.join();
    drop(answers);
    writer
        .join()
        .map_err(|_| io::Error::other("bridge output stopped"))??;
    Ok(())
}

fn local_answer(answers: &mpsc::SyncSender<Vec<u8>>, value: &Value) -> io::Result<()> {
    let mut bytes = Vec::new();
    write_line(&mut bytes, value)?;
    answers
        .send(bytes)
        .map_err(|_| io::Error::other("bridge output closed"))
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

fn relay_answers(stream: Stream, answers: &mpsc::SyncSender<Vec<u8>>, waiting: &Mutex<Waiting>) {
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
        if answers.send(std::mem::take(&mut frame)).is_err() {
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
    for id in ids {
        if let Ok(id) = serde_json::from_str::<Value>(&id) {
            let _ = local_answer(answers, &host_gone(&id));
        }
    }
}

fn host_gone(id: &Value) -> Value {
    let (message, hint) = (
        "The shared session's host has stopped, or disconnected this client after it stopped reading its answers.",
        "Check the host is running (`patina-mcp --host`, or Studio sharing the map: Command Palette, Share Map with Agents), then restart this MCP server to attach again.",
    );
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000,
        "message": format!("session_host_gone: {message}"),
        "data": {"code": "session_host_gone", "message": message, "path": "session", "hint": hint}}})
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::*;
    use engine_session::Request;
    use std::sync::atomic::AtomicU32;

    /// A hub on a fresh session folder for a project root, counting its wakes.
    fn hub(sessions: &Path, root: &Path) -> (Hub, Arc<AtomicU32>) {
        let wakes = Arc::new(AtomicU32::new(0));
        let counted = Arc::clone(&wakes);
        let hub = Hub::start(
            Endpoint::bind_in(sessions, root).unwrap(),
            Admission::new(
                "scenes/a.scene.json".into(),
                Permissions {
                    write: true,
                    execute: false,
                },
            ),
            Arc::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
            }),
        );
        (hub, wakes)
    }

    fn until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn lease_host(root: &Path) -> Host {
        std::fs::create_dir(root.join("scenes")).unwrap();
        let map = Path::new("scenes/a.scene.json");
        let doc = engine_scene::SceneDocument::new_template("A", 32);
        std::fs::write(root.join(map), doc.to_json_pretty().unwrap()).unwrap();
        let grant = Permissions {
            write: true,
            execute: false,
        };
        Host::open(
            root,
            Some(map),
            None,
            grant,
            ComponentRegistry::with_engine_defaults(),
        )
        .unwrap()
    }

    fn next_event(hub: &Hub) -> Event {
        hub.events
            .recv_timeout(Duration::from_secs(3))
            .expect("owner was not notified")
    }

    #[test]
    fn lease_idle_bridge_beats_are_private_and_stop_before_end() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        let (mut hub, _) = hub(&sessions, &root);
        let (stream, _) = engine_session::attach_in(&sessions, &root, &Request::default())
            .unwrap()
            .unwrap();
        let (input, mut client) = std::io::pipe().unwrap();
        let (mut replies, output) = std::io::pipe().unwrap();
        let bridge = thread::spawn(move || {
            bridge_with_interval(
                stream,
                BufReader::new(input),
                output,
                Duration::from_millis(50),
            )
            .unwrap();
        });
        hub.handle(next_event(&hub), &mut host);
        let beat = next_event(&hub);
        assert!(matches!(beat, Event::Heartbeat));
        assert_eq!(hub.clients.len(), 1);
        hub.handle(beat, &mut host);
        // Neither private frame can be injected by the stdio caller.
        client.write_all(HEARTBEAT).unwrap();
        client.write_all(END_OF_INPUT).unwrap();
        client
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n")
            .unwrap();
        drop(client);
        let mut requests = 0;
        loop {
            let event = next_event(&hub);
            let end = matches!(event, Event::End(_));
            if matches!(event, Event::Frame(..)) {
                requests += 1;
            }
            hub.handle(event, &mut host);
            if end {
                break;
            }
        }
        assert_eq!(requests, 1);
        assert!(matches!(next_event(&hub), Event::Closed(_)));
        until("bridge exit", || bridge.is_finished());
        bridge.join().unwrap();
        let mut bytes = String::new();
        replies.read_to_string(&mut bytes).unwrap();
        let answers: Vec<Value> = bytes
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(answers.len(), 3);
        assert_eq!(answers[0]["error"]["code"], -32700);
        assert_eq!(answers[1]["error"]["code"], -32700);
        assert_eq!(answers[2]["id"], 7);
        hub.close();
    }

    fn initialize_on_stream(sessions: &Path, root: &Path) -> Stream {
        let request = Request {
            write: true,
            ..Request::default()
        };
        let (mut stream, _) = engine_session::attach_in(sessions, root, &request)
            .unwrap()
            .unwrap();
        let init = json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{
            "protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"alice","version":"1"}}});
        write_line(&mut stream, &init).unwrap();
        write_line(
            &mut stream,
            &json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        )
        .unwrap();
        stream
    }

    #[test]
    fn activity_uses_live_actors_and_counts_only_answered_calls() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        let (mut hub, _) = hub(&sessions, &root);
        let mut first = initialize_on_stream(&sessions, &root);
        hub.handle(next_event(&hub), &mut host);
        assert!(hub.activity().agents.is_empty(), "unnamed connection");
        for _ in 0..2 {
            hub.handle(next_event(&hub), &mut host);
        }
        let _second = initialize_on_stream(&sessions, &root);
        for _ in 0..3 {
            hub.handle(next_event(&hub), &mut host);
        }
        let (mut private, _) = engine_session::attach_in(&sessions, &root, &Request::default())
            .unwrap()
            .unwrap();
        write_line(
            &mut private,
            &json!({
                "jsonrpc":"2.0","id":0,"method":"initialize","params":{
                    "protocolVersion":"2025-11-25","capabilities":{},
                    "clientInfo":{"name":"/private/agent","version":"private metadata"}
                }
            }),
        )
        .unwrap();
        for _ in 0..2 {
            hub.handle(next_event(&hub), &mut host);
        }
        let initial = hub.activity();
        assert_eq!(
            initial.agents,
            ["stdio:alice", "stdio:alice#2", "stdio:[agent 3]"]
        );
        assert_eq!(initial.calls_served, 0);

        for (request, expected) in [
            (json!({"jsonrpc":"2.0","id":1,"method":"ping"}), 0),
            (
                json!({"jsonrpc":"2.0","id":2,"method":"tools/list","params":{"cursor":false}}),
                0,
            ),
            (
                json!({"jsonrpc":"2.0","method":"tools/call","params":{"name":"session_info"}}),
                0,
            ),
            (json!({"jsonrpc":"2.0","id":null,"method":"tools/call"}), 0),
            (
                json!({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"session_info"}}),
                1,
            ),
            (
                json!({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"game_frame"}}),
                2,
            ),
            (
                json!({"jsonrpc":"2.0","id":"a","method":"tools/call","params":{"name":"unknown"}}),
                3,
            ),
        ] {
            write_line(&mut first, &request).unwrap();
            hub.handle(next_event(&hub), &mut host);
            assert_eq!(hub.activity().calls_served, expected, "{request}");
        }
        first.write_all(END_OF_INPUT).unwrap();
        hub.handle(next_event(&hub), &mut host);
        let after = hub.activity();
        assert_eq!(after.agents, ["stdio:alice#2", "stdio:[agent 3]"]);
        assert_eq!(after.calls_served, 3);
        assert!(after.uptime_ms >= initial.uptime_ms);
        let replies: Vec<Value> = BufReader::new(first)
            .lines()
            .take(7)
            .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
            .collect();
        assert_eq!(replies[4]["result"]["isError"], false);
        assert_eq!(replies[5]["result"]["isError"], true);
        assert_eq!(replies[6]["error"]["code"], -32602);
        hub.close();
    }

    #[test]
    fn activity_labels_are_bounded_and_aliases_are_reserved() {
        assert_eq!(display_actor(9, "Agent A #2"), "stdio:Agent A #2");
        for name in [
            "",
            "bad\nname",
            "/home/path",
            r"C:\path",
            "token=private",
            "Bearer private",
            "sk-example",
            "[agent 1]",
            &"é".repeat(25),
        ] {
            assert_eq!(display_actor(9, name), "stdio:[agent 9]");
        }
    }

    fn acquire_on_stream(sessions: &Path, root: &Path) -> Stream {
        let mut stream = initialize_on_stream(sessions, root);
        write_line(
            &mut stream,
            &json!({"jsonrpc":"2.0","id":7,"method":"tools/call",
            "params":{"name":"session_lease","arguments":{"op":"acquire","dry_run":false}}}),
        )
        .unwrap();
        stream
    }

    #[test]
    fn document_open_and_an_explicit_join_cannot_both_take_the_old_map() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let (hub, _) = hub(&sessions, &root);
        let binding = hub.studio_binding();
        // Race the old target's explicit hello against publication. Keep the
        // stream alive on success, even if the owner has not seen Event::Open.
        let (joined, switched) = {
            let gate = std::sync::Barrier::new(2);
            thread::scope(|race| {
                let join = race.spawn(|| {
                    gate.wait();
                    engine_session::attach_in(
                        &sessions,
                        &root,
                        &Request {
                            scene: Some("scenes/a.scene.json".into()),
                            ..Request::default()
                        },
                    )
                });
                gate.wait();
                let switch = binding.switch(false, || Ok(("scenes/b.scene.json".into(), ())));
                (join.join().unwrap(), switch)
            })
        };
        match joined {
            Ok(Some((_stream, welcome))) => {
                assert_eq!(welcome.scene, "scenes/a.scene.json");
                assert_eq!(switched.unwrap_err()["code"], "document_busy");
            }
            Err(error) => {
                assert_eq!(error.code, "session_scene_mismatch");
                switched.unwrap();
            }
            Ok(None) => panic!("host disappeared during admission"),
        }
        hub.close();
    }

    #[test]
    fn document_open_reserves_welcomed_clients_until_the_owner_retires_them() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        let (mut hub, _) = hub(&sessions, &root);
        let studio = hub.studio_binding();
        let (mut stream, welcome) =
            engine_session::attach_in(&sessions, &root, &Request::default())
                .unwrap()
                .unwrap();
        assert_eq!(welcome.scene, "scenes/a.scene.json");
        // The reader has greeted the client. The owner hasn't seen any events yet.
        let open = next_event(&hub);
        assert!(matches!(open, Event::Open { .. }));
        let change = || Ok(("scenes/b.scene.json".to_owned(), ()));
        assert_eq!(
            studio.switch(false, change).unwrap_err()["code"],
            "document_busy"
        );
        hub.handle(open, &mut host);
        stream.write_all(END_OF_INPUT).unwrap();
        let end = next_event(&hub);
        assert!(matches!(end, Event::End(_)));
        assert_eq!(
            studio.switch(false, change).unwrap_err()["code"],
            "document_busy"
        );
        hub.handle(end, &mut host);
        studio.switch(true, change).unwrap();
        studio.check_current().unwrap();
        studio.switch(false, change).unwrap();
        assert_eq!(
            studio.check_current().unwrap_err()["code"],
            "document_changed"
        );
        let (_, welcome) = engine_session::attach_in(&sessions, &root, &Request::default())
            .unwrap()
            .unwrap();
        assert_eq!(welcome.scene, "scenes/b.scene.json");
        hub.close();
    }

    #[test]
    fn document_open_rejects_queued_tools_and_retires_gesture_recipients() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        std::fs::copy(
            root.join("scenes/a.scene.json"),
            root.join("scenes/b.scene.json"),
        )
        .unwrap();
        let (mut hub, _) = hub(&sessions, &root);
        let mut stream = BufReader::new(initialize_on_stream(&sessions, &root));
        let reply = |stream: &mut BufReader<Stream>, id: u32| {
            let mut line = String::new();
            stream.read_line(&mut line).unwrap();
            let response: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(response["id"], id);
            response["result"].clone()
        };
        for _ in 0..3 {
            hub.handle(next_event(&hub), &mut host);
        }
        reply(&mut stream, 0);
        let old = Arc::downgrade(&hub.clients.values().next().unwrap().notices);
        let send = |stream: &mut BufReader<Stream>, id: u32, name: &str, arguments: Value| {
            write_line(
                stream.get_mut(),
                &json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
                "params":{"name":name,"arguments":arguments}}),
            )
            .unwrap();
        };
        send(
            &mut stream,
            1,
            "project_file_edit",
            json!({"op":"open","path":"scenes/b.scene.json",
            "expected_revision":"0","dry_run":false}),
        );
        let acquire = json!({"op":"acquire","dry_run":false});
        send(&mut stream, 2, "session_lease", acquire.clone());
        send(&mut stream, 3, "project_upgrade", json!({}));
        send(&mut stream, 4, "viewport", json!({}));
        send(
            &mut stream,
            5,
            "viewport",
            json!({"expected_revision":"0","expected_view_revision":"0","dry_run":false,
                "ops":[{"op":"viewport.set_projection","projection":"isometric_2_to_1"}]}),
        );
        // All five frames must already have been read before the switch.
        let events: [_; 5] = std::array::from_fn(|_| next_event(&hub));
        for event in events {
            hub.handle(event, &mut host);
        }
        let opened = reply(&mut stream, 1);
        assert_eq!(
            opened["structuredContent"]["scene"], "scenes/b.scene.json",
            "{opened}"
        );
        assert!(old.upgrade().is_none());
        for id in 2..=5 {
            let rejected = reply(&mut stream, id);
            assert_eq!(rejected["isError"], true);
            assert_eq!(
                rejected["structuredContent"]["code"], "document_changed",
                "{rejected}"
            );
        }
        assert!(host.session_mut().unwrap().lease_info().is_null());
        send(&mut stream, 6, "viewport", json!({}));
        hub.handle(next_event(&hub), &mut host);
        let view = reply(&mut stream, 6);
        assert_eq!(
            view["structuredContent"]["projection"], "orthogonal",
            "{view}"
        );
        assert_eq!(view["structuredContent"]["view_revision"], "0");
        assert_eq!(
            view["structuredContent"]["revision"],
            opened["structuredContent"]["revision"]
        );
        send(&mut stream, 7, "session_lease", acquire);
        hub.handle(next_event(&hub), &mut host);
        assert_eq!(
            reply(&mut stream, 7)["structuredContent"]["lease"]["path"],
            "scenes/b.scene.json"
        );
        hub.close();
    }

    #[test]
    fn lease_heartbeats_with_full_event_queue() {
        lease_under_pressure(true);
    }

    #[test]
    fn lease_heartbeats_with_exhausted_credits() {
        lease_under_pressure(false);
    }

    fn lease_under_pressure(full_queue: bool) {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        let (mut hub, _) = hub(&sessions, &root);
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        host.session_mut().unwrap().set_lease_time(start);
        let mut stream = acquire_on_stream(&sessions, &root);
        for _ in 0..4 {
            hub.handle(next_event(&hub), &mut host);
        }
        let client = hub.clients.values().next().unwrap();
        let receipts = Arc::clone(&client.receipts);
        until("initial answers written", || {
            lock(&client.credits.state).0 == 0
        });
        let session = host.session_mut().unwrap();
        let lease = session.lease_info();
        assert_eq!(lease["holder"], "stdio:alice");
        let ping = |id: u32| json!({"jsonrpc":"2.0","id":id,"method":"ping"});
        let mut requests = Vec::new();
        if full_queue {
            // Model an owner busy with other connections. Even a second wake must fit
            // the existing deadline without taking space from the real backlog.
            for _ in 0..EVENT_QUEUE {
                hub.to_host.tx.try_send(Event::Closed(u64::MAX)).unwrap();
            }
        } else {
            // Take every request off the queue but answer none. The next real
            // request has to wait for the writer to release a credit.
            for id in 0..IN_FLIGHT {
                write_line(&mut stream, &ping(id + 10)).unwrap();
                requests.push(next_event(&hub));
            }
            assert_eq!(lock(&client.credits.state).0, IN_FLIGHT);
        }
        for t in [10, 20, 40, 60] {
            session.set_lease_time(at(t));
            if t == 10 && !full_queue || t == 40 && full_queue {
                write_line(&mut stream, &ping(IN_FLIGHT + 10)).unwrap();
            }
            stream.write_all(HEARTBEAT).unwrap();
            let end = Instant::now() + Duration::from_secs(3);
            while receipts.remaining() != Duration::from_secs(30) {
                assert!(Instant::now() < end, "missed heartbeat at {t}s");
                thread::sleep(Duration::from_millis(2));
            }
        }
        session.set_lease_time(at(80));
        assert_eq!(session.lease_info()["lease_id"], lease["lease_id"]);
        assert_eq!(session.lease_info()["expires_in_ms"], 10_000);
        // A beat exactly at the deadline must not renew it, even before
        // owner dispatch resumes. The following ping fences that receipt.
        session.set_lease_time(at(90));
        stream.write_all(HEARTBEAT).unwrap();
        write_line(&mut stream, &ping(IN_FLIGHT + 11)).unwrap();
        stream.write_all(END_OF_INPUT).unwrap();
        if full_queue {
            for _ in 0..EVENT_QUEUE {
                assert!(matches!(next_event(&hub), Event::Closed(u64::MAX)));
            }
        }
        let first = if full_queue { IN_FLIGHT + 10 } else { 10 };
        let mut ids = Vec::new();
        let mut requests = requests.into_iter();
        loop {
            let event = requests.next().unwrap_or_else(|| next_event(&hub));
            if let Event::Frame(_, bytes, _) = &event {
                ids.push(
                    serde_json::from_slice::<Value>(bytes).unwrap()["id"]
                        .as_u64()
                        .unwrap(),
                );
            }
            let end = matches!(event, Event::End(_));
            hub.handle(event, &mut host);
            if end {
                break;
            }
        }
        assert_eq!(
            ids,
            (first..=IN_FLIGHT + 11).map(u64::from).collect::<Vec<_>>()
        );
        assert!(
            receipts.remaining().is_zero(),
            "late beat revived the original deadline"
        );
        let session = host.session_mut().unwrap();
        assert!(session.lease_info().is_null());
        let audit = session.take_audit();
        assert_eq!(audit.len(), 2, "{audit:?}");
        assert_eq!(audit[1]["command"], "session.lease.expired");
        assert_eq!(audit[1]["lease_id"], lease["lease_id"]);
        hub.close();
    }

    #[test]
    fn lease_reader_renews_through_host_backlog_then_expires_in_studio_and_audit() {
        use engine_scene::{PrefabRegistry, RecoverMapCommand, SceneDocument, UndoStack};
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        let (mut hub, _) = hub(&sessions, &root);
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        host.session_mut().unwrap().set_lease_time(start);
        let mut stream = acquire_on_stream(&sessions, &root);
        for _ in 0..4 {
            hub.handle(next_event(&hub), &mut host);
        }
        let session = host.session_mut().unwrap();
        let lease = session.lease_info();
        assert_eq!(lease["holder"], "stdio:alice");
        assert_eq!(lease["expires_in_ms"], 30_000);
        let mut history = UndoStack::new();
        session.sync_lease(&mut history);
        let mut doc = SceneDocument::new_template("A", 32);
        let mut commit = || {
            history.execute(
                &mut doc,
                &ComponentRegistry::with_engine_defaults(),
                &PrefabRegistry::new(),
                RecoverMapCommand::new(SceneDocument::new_template("B", 32)),
            )
        };

        // Leave even the ping in front of the heartbeats unanswered until the
        // owner returns. Wait for receipt on the real local transport at each tick.
        write_line(
            &mut stream,
            &json!({"jsonrpc":"2.0","id":8,"method":"ping"}),
        )
        .unwrap();
        let ping = next_event(&hub);
        assert!(matches!(ping, Event::Frame(..)));
        let receipts = &hub.clients.values().next().unwrap().receipts;
        for t in [20, 40, 60] {
            session.set_lease_time(at(t));
            stream.write_all(HEARTBEAT).unwrap();
            until("heartbeat receipt", || {
                receipts.remaining() == Duration::from_secs(30)
            });
        }
        let beat = next_event(&hub);
        assert!(matches!(beat, Event::Heartbeat));
        assert!(
            hub.try_recv().is_none(),
            "only one heartbeat wake may queue"
        );
        session.set_lease_time(at(80));
        assert!(commit().unwrap_err().to_string().contains("stdio:alice"));
        hub.handle(ping, &mut host);
        hub.handle(beat, &mut host);
        let session = host.session_mut().unwrap();
        let renewed = session.lease_info();
        assert_eq!(renewed["lease_id"], lease["lease_id"]);
        assert_eq!(renewed["expires_in_ms"], 10_000);
        session.set_lease_time(at(90) - Duration::from_nanos(1));
        assert!(commit().is_err());
        assert_eq!(session.lease_info()["expires_in_ms"], 1);
        session.set_lease_time(at(90));
        // No new lend or owner-side expiry yet. The guard itself must let go.
        commit().unwrap();
        assert_eq!(doc.name, "B");
        stream.write_all(HEARTBEAT).unwrap();
        hub.handle(next_event(&hub), &mut host);
        let session = host.session_mut().unwrap();
        let audit = session.take_audit();
        assert_eq!(audit.len(), 2, "{audit:?}");
        assert_eq!(audit[0]["command"], "session.lease.acquire");
        assert_eq!(audit[1]["command"], "session.lease.expired");
        assert_eq!(audit[1]["actor"], "stdio:alice");
        assert_eq!(audit[1]["lease_id"], lease["lease_id"]);
        assert_eq!(audit[1]["path"], lease["path"]);
        assert!(session.lease_info().is_null());
        assert!(session.take_audit().is_empty());
        hub.close();
    }

    #[test]
    fn lease_connection_ends_before_orderly_reply_drain() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        let (mut hub, _) = hub(&sessions, &root);
        let mut stream = acquire_on_stream(&sessions, &root);
        stream.write_all(END_OF_INPUT).unwrap();
        for _ in 0..4 {
            hub.handle(next_event(&hub), &mut host);
        }
        let lease = host.session_mut().unwrap().lease_info();
        assert_eq!(lease["holder"], "stdio:alice");
        assert_eq!(lease["mine"], false, "dispatch restored caller identity");
        hub.handle(next_event(&hub), &mut host);
        assert!(
            hub.clients.is_empty(),
            "End must retire the connection at once"
        );
        assert!(host.session_mut().unwrap().lease_info().is_null());
        let mut lines = BufReader::new(stream).lines();
        for id in [0, 7] {
            let answer: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
            assert_eq!(answer["id"], id);
        }
        hub.close();
    }

    #[test]
    fn lease_broken_writer_notifies_owner_while_the_reader_is_idle() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let mut host = lease_host(&root);
        let (mut hub, _) = hub(&sessions, &root);
        let request = Request {
            write: true,
            ..Request::default()
        };
        let (mut client, _) = engine_session::attach_in(&sessions, &root, &request)
            .unwrap()
            .unwrap();
        let mut open = next_event(&hub);
        let Event::Open { writer, id, .. } = &mut open else {
            panic!("expected Open")
        };
        let id = *id;
        // A separate, closed answer stream leaves the real request reader blocked on
        // the next frame even on Windows, where shutting down one end closes both.
        let other = dir.path().join("other");
        let (sink, _) = self::hub(&other, &root);
        let (broken, _) = engine_session::attach_in(&other, &root, &Request::default())
            .unwrap()
            .unwrap();
        broken.shutdown(Shutdown::Write).unwrap();
        *writer = broken;
        hub.handle(open, &mut host);
        host.set_actor("alice");
        let session = host.session_mut().unwrap();
        session.set_connection(Some((id, &hub.clients[&id].receipts)));
        session
            .lease_command(json!({"op":"acquire","dry_run":false}))
            .unwrap();
        session.set_connection(None);
        assert!(!session.lease_info().is_null());
        client
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n")
            .unwrap();
        hub.handle(next_event(&hub), &mut host);
        hub.handle(next_event(&hub), &mut host);
        assert!(hub.clients.is_empty(), "failed writer kept its connection");
        assert!(host.session_mut().unwrap().lease_info().is_null());
        hub.close();
        sink.close();
    }

    /// A burst of frames wakes the owner once, not once a frame; they arrive in the order the
    /// client sent them; and once the owner finds the queue empty, the next frame wakes it
    /// again.
    #[test]
    fn a_burst_of_frames_wakes_the_owner_once_and_keeps_its_order() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let (mut hub, wakes) = hub(&sessions, &root);
        let (mut stream, _) = engine_session::attach_in(&sessions, &root, &Request::default())
            .unwrap()
            .unwrap();
        let frames: Vec<String> = (0..20).map(|i| format!("{{\"n\":{i}}}\n")).collect();
        stream.write_all(frames.concat().as_bytes()).unwrap();
        until("a wake", || wakes.load(Ordering::SeqCst) > 0);
        thread::sleep(Duration::from_millis(300));
        let mut got = Vec::new();
        let mut opened = false;
        while let Some(event) = hub.try_recv() {
            match event {
                Event::Open { .. } => opened = true,
                Event::Frame(_, f, _) => got.push(String::from_utf8(f).unwrap()),
                _ => {}
            }
        }
        assert!(opened);
        assert_eq!(got, frames, "every frame, in order");
        assert_eq!(wakes.load(Ordering::SeqCst), 1, "one wake for the burst");

        stream.write_all(b"{\"n\":20}\n").unwrap();
        until("the next wake", || wakes.load(Ordering::SeqCst) == 2);
        assert!(matches!(hub.try_recv(), Some(Event::Frame(..))));
        hub.close();
    }

    /// A client that pipelines many requests with large answers and does not read them for a
    /// while is not disconnected: its connection waits while it has its share unanswered, and
    /// once it reads, every answer arrives, in order. (Before, its answer queue filled while
    /// its writer waited on the socket, and the client was cut off.)
    #[test]
    fn a_client_that_reads_its_answers_late_gets_every_one() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("scenes")).unwrap();
        let doc = engine_scene::SceneDocument::new_template("A", 32);
        std::fs::write(
            dir.path().join("scenes/a.scene.json"),
            doc.to_json_pretty().unwrap(),
        )
        .unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let (mut hub, _) = hub(&sessions, &root);
        let session = crate::session::Session::lent(
            &root,
            Path::new("scenes/a.scene.json"),
            Permissions {
                write: true,
                execute: false,
            },
        )
        .unwrap();
        let mut host = Host::lent(
            session,
            Permissions {
                write: true,
                execute: false,
            },
        );
        let (stream, _) = engine_session::attach_in(&sessions, &root, &Request::default())
            .unwrap()
            .unwrap();
        // Each `tools/list` answer is tens of KiB: 100 of them fill any socket buffer.
        const SENT: u64 = 100;
        let mut sending = stream.try_clone().unwrap();
        let sender = thread::spawn(move || {
            let init = r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"late","version":"1"}}}"#;
            let mut frames = format!(
                "{init}\n{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}}\n"
            );
            for id in 1..=SENT {
                frames.push_str(&format!(
                    "{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"tools/list\"}}\n"
                ));
            }
            sending.write_all(frames.as_bytes()).unwrap();
        });
        // The client reads nothing for a while, then everything.
        let reading = thread::spawn(move || {
            thread::sleep(Duration::from_millis(800));
            let mut reader = BufReader::new(stream);
            (0..=SENT)
                .map(|_| {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    serde_json::from_str::<Value>(&line).unwrap()
                })
                .collect::<Vec<Value>>()
        });
        let deadline = Instant::now() + Duration::from_secs(30);
        while !reading.is_finished() {
            assert!(Instant::now() < deadline, "the answers never all arrived");
            while let Some(event) = hub.try_recv() {
                hub.handle(event, &mut host);
            }
            thread::sleep(Duration::from_millis(1));
        }
        let answers = reading.join().unwrap();
        for answer in &answers {
            assert!(answer.get("error").is_none(), "{answer}");
        }
        let ids: Vec<u64> = answers.iter().map(|a| a["id"].as_u64().unwrap()).collect();
        assert_eq!(
            ids,
            (0..=SENT).collect::<Vec<_>>(),
            "every answer, in order"
        );
        sender.join().unwrap();
        hub.close();
    }

    /// Closing the hub while it keeps running (as Studio does when it stops sharing) ends its
    /// accepting thread, withdraws the record, and disconnects every client: a request the
    /// host never answered is answered `session_host_gone` by the client's bridge.
    #[test]
    fn closing_the_hub_answers_a_waiting_request_with_host_gone() {
        let dir = tempfile::tempdir().unwrap();
        let (sessions, root) = (dir.path().join("s"), dir.path().canonicalize().unwrap());
        let (mut hub, wakes) = hub(&sessions, &root);
        let (stream, _) = engine_session::attach_in(&sessions, &root, &Request::default())
            .unwrap()
            .unwrap();
        let (input, mut client) = std::io::pipe().unwrap();
        let output = Arc::new(Mutex::new(Vec::new()));
        let bridged = {
            let output = Arc::clone(&output);
            struct Out(Arc<Mutex<Vec<u8>>>);
            impl Write for Out {
                fn write(&mut self, b: &[u8]) -> io::Result<usize> {
                    lock(&self.0).extend_from_slice(b);
                    Ok(b.len())
                }
                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }
            thread::spawn(move || bridge(stream, BufReader::new(input), Out(output)).is_ok())
        };
        client
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n")
            .unwrap();
        // The host takes the request and never answers it.
        until("the request", || wakes.load(Ordering::SeqCst) > 0);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match hub.try_recv() {
                Some(Event::Frame(..)) => break,
                Some(_) => {}
                None => {
                    assert!(Instant::now() < deadline, "the request never came");
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
        let record = sessions.join(format!("{}.json", engine_session::key(&root)));
        assert!(record.exists());
        hub.close();
        assert!(!record.exists(), "the record is withdrawn");
        until("the bridge's answer", || {
            String::from_utf8_lossy(&lock(&output)).contains("session_host_gone")
        });
        let answer: Value = serde_json::from_slice(&lock(&output)).unwrap();
        assert_eq!(answer["id"], 7);
        assert_eq!(answer["error"]["data"]["code"], "session_host_gone");
        drop(client);
        assert!(bridged.join().unwrap(), "the bridge ends with its input");
    }
}
