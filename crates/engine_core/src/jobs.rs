//! Bounded multithreaded job runtime (`T-23`), cooperative cancellation tokens, explicit
//! main-thread handoff queue (`MainThreadQueue`), and deterministic speculative handler commits
//! (`SCRIPTING_DESIGN.md` "Parallel execution with deterministic commits").
//!
//! ## Platform & Browser Architecture
//! - **Native Desktop (`Windows`, `Linux`, `macOS`):** Spawns a bounded pool of named OS worker
//!   threads (`patina-worker-0..K`) backed by a fixed-capacity ring queue (`queue_capacity`) with
//!   condition-variable wakeup (zero spin-waiting) and clean `Drop` join teardown.
//! - **Single-Worker Reference (`JobPool::single_worker_reference`):** Golden 1-worker reference
//!   oracle defining canonical serial behaviour.
//! - **WebAssembly (`wasm32-unknown-unknown`):** Uses `WorkerBackendKind::WasmSingleThreadFallback`
//!   by default so any static host runs out of the box without special HTTP headers. Optional
//!   browser multi-worker acceleration (`WebWorker` + `SharedArrayBuffer` + `wasm32` atomics)
//!   requires Cross-Origin Isolation (`Cross-Origin-Opener-Policy: same-origin` and
//!   `Cross-Origin-Embedder-Policy: require-corp`) and is reported separately via
//!   [`WasmThreadingCapability`] rather than silently assumed.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(not(target_family = "wasm"))]
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(not(target_family = "wasm"))]
use std::thread::{self, JoinHandle, ThreadId};

use hecs::World;

use crate::resources::Resources;

/// Execution backend powering a [`JobPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerBackendKind {
    /// Multi-core OS worker thread pool (`Windows`, `Linux`, `macOS`).
    NativeThreadPool {
        /// Number of dedicated worker threads (`>= 1`).
        worker_count: usize,
        /// Maximum queued jobs before `try_spawn` applies back-pressure (`QueueFull`).
        queue_capacity: usize,
    },
    /// Deterministic 1-worker reference mode (`SCRIPTING_DESIGN.md` reference oracle).
    SingleWorkerReference {
        /// Maximum queued jobs.
        queue_capacity: usize,
    },
    /// Browser fallback when `SharedArrayBuffer` / COOP+COEP cross-origin isolation is unavailable.
    WasmSingleThreadFallback,
}

/// Describes optional browser shared-memory worker requirements separately from the default fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WasmThreadingCapability {
    /// Whether the active runtime is executing on `wasm32`.
    pub is_wasm: bool,
    /// Whether `SharedArrayBuffer` + `WebWorker` atomics are active in this build.
    pub shared_memory_workers_active: bool,
    /// Required HTTP response headers to enable multi-worker `SharedArrayBuffer` in browsers.
    pub required_isolation_headers: &'static [(&'static str, &'static str)],
}

impl WasmThreadingCapability {
    /// Queries the current target's browser threading posture.
    pub const fn current() -> Self {
        Self {
            is_wasm: cfg!(target_family = "wasm"),
            shared_memory_workers_active: false,
            required_isolation_headers: &[
                ("Cross-Origin-Opener-Policy", "same-origin"),
                ("Cross-Origin-Embedder-Policy", "require-corp"),
            ],
        }
    }
}

/// Errors returned by [`JobPool`] submission or completion handles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobError {
    /// Job was cancelled via [`JobCancelToken`] before or during execution (e.g. preview teardown).
    Cancelled,
    /// Bounded job queue reached `queue_capacity` (`try_spawn` back-pressure).
    QueueFull {
        /// Configured queue bound.
        capacity: usize,
    },
    /// Pool is shutting down and no longer accepts new jobs.
    ShuttingDown,
    /// Worker task failed with an application error message.
    TaskFailed(String),
}

impl std::fmt::Display for JobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => write!(f, "job cancelled"),
            Self::QueueFull { capacity } => {
                write!(f, "job pool queue full (capacity {capacity})")
            }
            Self::ShuttingDown => write!(f, "job pool shutting down"),
            Self::TaskFailed(msg) => write!(f, "job failed: {msg}"),
        }
    }
}

impl std::error::Error for JobError {}

// ---------------- Hierarchical Cancellation Token ----------------

/// Cooperative cancellation token attached to worlds, `PreviewSession`s, or job batches.
///
/// Cancelling a parent token immediately marks all child tokens created via [`Self::child_token`]
/// as cancelled!
#[derive(Debug, Clone, Default)]
pub struct JobCancelToken {
    flag: Arc<AtomicBool>,
    parent: Option<Arc<JobCancelToken>>,
    children: Arc<Mutex<Vec<Arc<AtomicBool>>>>,
}

impl JobCancelToken {
    /// Creates an uncancelled root token.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a child token that is cancelled either directly OR whenever `self` is cancelled.
    pub fn child_token(&self) -> Self {
        let child_flag = Arc::new(AtomicBool::new(self.is_cancelled()));
        if let Ok(mut list) = self.children.lock() {
            list.push(Arc::clone(&child_flag));
        }
        Self {
            flag: child_flag,
            parent: Some(Arc::new(self.clone())),
            children: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// Signals cancellation to this token and all derived child tokens.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        if let Ok(list) = self.children.lock() {
            for child in list.iter() {
                child.store(true, Ordering::SeqCst);
            }
        }
    }

    /// Returns `true` if this token (or an ancestor token) has been cancelled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        if self.flag.load(Ordering::Acquire) {
            return true;
        }
        if let Some(p) = &self.parent
            && p.is_cancelled()
        {
            self.flag.store(true, Ordering::Release);
            return true;
        }
        false
    }
}

// ---------------- Explicit Main-Thread Handoff Queue ----------------

type MainThreadTaskFn = Box<dyn FnOnce(&mut World, &mut Resources) + Send + 'static>;

struct SequencedMainTask {
    seq: u64,
    cancel: JobCancelToken,
    task: MainThreadTaskFn,
}

/// Thread-safe handoff queue allowing background worker jobs to stage window, GPU, or `World`
/// activation callbacks onto the main thread in deterministic submission order.
#[derive(Clone, Default)]
pub struct MainThreadQueue {
    next_seq: Arc<AtomicU64>,
    pending: Arc<Mutex<VecDeque<SequencedMainTask>>>,
}

impl std::fmt::Debug for MainThreadQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.pending.lock().map(|q| q.len()).unwrap_or(0);
        f.debug_struct("MainThreadQueue")
            .field("pending_tasks", &count)
            .finish()
    }
}

impl MainThreadQueue {
    /// Creates an empty main-thread handoff queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueues a main-thread callback from any worker thread, returning its monotonic sequence number.
    pub fn enqueue<F>(&self, cancel: JobCancelToken, task: F) -> u64
    where
        F: FnOnce(&mut World, &mut Resources) + Send + 'static,
    {
        let seq = self.next_seq.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut q) = self.pending.lock() {
            q.push_back(SequencedMainTask {
                seq,
                cancel,
                task: Box::new(task),
            });
        }
        seq
    }

    /// Number of queued callbacks waiting for the main thread.
    pub fn pending_len(&self) -> usize {
        self.pending.lock().map(|q| q.len()).unwrap_or(0)
    }

    /// Drains up to `max_tasks` (`usize::MAX` for all) on the main thread in strict sequence order,
    /// automatically skipping any task whose [`JobCancelToken`] was cancelled on teardown!
    pub fn drain_on_main_thread(
        &self,
        world: &mut World,
        resources: &mut Resources,
        max_tasks: usize,
    ) -> usize {
        let mut batch = Vec::new();
        if let Ok(mut q) = self.pending.lock() {
            let take_n = q.len().min(max_tasks);
            for _ in 0..take_n {
                if let Some(item) = q.pop_front() {
                    batch.push(item);
                }
            }
        }
        batch.sort_by_key(|t| t.seq);
        let mut executed = 0;
        for item in batch {
            if !item.cancel.is_cancelled() {
                (item.task)(world, resources);
                executed += 1;
            }
        }
        executed
    }
}

// ---------------- JobHandle & Bounded JobPool ----------------

struct SharedResultSlot<T> {
    state: Mutex<Option<Result<T, JobError>>>,
    #[cfg(not(target_family = "wasm"))]
    cvar: Condvar,
}

/// Handle to an asynchronous job submitted to [`JobPool`].
pub struct JobHandle<T> {
    slot: Arc<SharedResultSlot<T>>,
}

impl<T> JobHandle<T> {
    /// Non-blocking poll returning `Some(result)` once finished, or `None` while still running.
    pub fn try_take(&self) -> Option<Result<T, JobError>> {
        self.slot.state.lock().ok()?.take()
    }

    /// Blocks the calling thread until the job completes or is cancelled.
    pub fn wait(self) -> Result<T, JobError> {
        #[cfg(not(target_family = "wasm"))]
        {
            let mut guard = self
                .slot
                .state
                .lock()
                .map_err(|_| JobError::TaskFailed("mutex poisoned".into()))?;
            while guard.is_none() {
                guard = self
                    .slot
                    .cvar
                    .wait(guard)
                    .map_err(|_| JobError::TaskFailed("condvar poisoned".into()))?;
            }
            guard.take().unwrap_or(Err(JobError::Cancelled))
        }
        #[cfg(target_family = "wasm")]
        {
            self.slot
                .state
                .lock()
                .ok()
                .and_then(|mut g| g.take())
                .unwrap_or(Err(JobError::Cancelled))
        }
    }
}

/// The text of a panic payload (`panic!` with a literal or a formatted message).
#[cfg(not(target_family = "wasm"))]
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-text panic payload")
}

#[cfg(not(target_family = "wasm"))]
struct QueuedJob {
    cancel: JobCancelToken,
    run: Box<dyn FnOnce() + Send + 'static>,
    on_cancel: Box<dyn FnOnce() + Send + 'static>,
}

#[cfg(not(target_family = "wasm"))]
struct NativePoolShared {
    state: Mutex<NativeQueueState>,
    not_empty: Condvar,
    not_full: Condvar,
    capacity: usize,
    observed_threads: Mutex<Vec<ThreadId>>,
}

#[cfg(not(target_family = "wasm"))]
struct NativeQueueState {
    queue: VecDeque<QueuedJob>,
    shutting_down: bool,
}

#[cfg(not(target_family = "wasm"))]
struct NativePoolInner {
    shared: Arc<NativePoolShared>,
    workers: Vec<JoinHandle<()>>,
}

#[cfg(not(target_family = "wasm"))]
impl Drop for NativePoolInner {
    fn drop(&mut self) {
        if let Ok(mut st) = self.shared.state.lock() {
            st.shutting_down = true;
            while let Some(job) = st.queue.pop_front() {
                (job.on_cancel)();
            }
        }
        self.shared.not_empty.notify_all();
        self.shared.not_full.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Bounded engine worker pool supporting native multi-threading, 1-worker reference execution,
/// and automatic `wasm32` single-thread fallback.
#[derive(Clone)]
pub struct JobPool {
    backend: WorkerBackendKind,
    #[cfg(not(target_family = "wasm"))]
    inner: Option<Arc<NativePoolInner>>,
}

impl std::fmt::Debug for JobPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JobPool")
            .field("backend", &self.backend)
            .finish()
    }
}

impl Default for JobPool {
    fn default() -> Self {
        Self::new_default()
    }
}

impl JobPool {
    /// Default bounded queue capacity (`4096` jobs).
    pub const DEFAULT_QUEUE_CAPACITY: usize = 4096;

    /// Creates a `JobPool` sized to hardware parallelism on desktop (`1..=16` workers) or
    /// `WasmSingleThreadFallback` on `wasm32`.
    pub fn new_default() -> Self {
        #[cfg(not(target_family = "wasm"))]
        {
            let hw = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 16);
            Self::with_workers(hw, Self::DEFAULT_QUEUE_CAPACITY)
        }
        #[cfg(target_family = "wasm")]
        {
            Self {
                backend: WorkerBackendKind::WasmSingleThreadFallback,
            }
        }
    }

    /// Creates the canonical 1-worker reference pool (`SCRIPTING_DESIGN.md` serial reference oracle).
    pub fn single_worker_reference() -> Self {
        #[cfg(not(target_family = "wasm"))]
        {
            let mut pool = Self::with_workers(1, Self::DEFAULT_QUEUE_CAPACITY);
            pool.backend = WorkerBackendKind::SingleWorkerReference {
                queue_capacity: Self::DEFAULT_QUEUE_CAPACITY,
            };
            pool
        }
        #[cfg(target_family = "wasm")]
        {
            Self {
                backend: WorkerBackendKind::WasmSingleThreadFallback,
            }
        }
    }

    /// Creates a bounded worker pool with an explicit `worker_count` and `queue_capacity`.
    pub fn with_workers(worker_count: usize, queue_capacity: usize) -> Self {
        let workers_n = worker_count.clamp(1, 64);
        let cap = queue_capacity.max(1);

        #[cfg(not(target_family = "wasm"))]
        {
            let shared = Arc::new(NativePoolShared {
                state: Mutex::new(NativeQueueState {
                    queue: VecDeque::with_capacity(cap.min(1024)),
                    shutting_down: false,
                }),
                not_empty: Condvar::new(),
                not_full: Condvar::new(),
                capacity: cap,
                observed_threads: Mutex::new(Vec::with_capacity(workers_n)),
            });

            let mut handles = Vec::with_capacity(workers_n);
            for idx in 0..workers_n {
                let shared_cl = Arc::clone(&shared);
                let h = thread::Builder::new()
                    .name(format!("patina-worker-{idx}"))
                    .spawn(move || worker_loop(shared_cl))
                    .expect("Failed to spawn patina-worker thread");
                handles.push(h);
            }

            Self {
                backend: WorkerBackendKind::NativeThreadPool {
                    worker_count: workers_n,
                    queue_capacity: cap,
                },
                inner: Some(Arc::new(NativePoolInner {
                    shared,
                    workers: handles,
                })),
            }
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = (workers_n, cap);
            Self {
                backend: WorkerBackendKind::WasmSingleThreadFallback,
            }
        }
    }

    /// Active execution backend metadata.
    pub const fn backend(&self) -> WorkerBackendKind {
        self.backend
    }

    /// Configured worker thread count (`1` on single-worker reference or `wasm32` fallback).
    pub const fn worker_count(&self) -> usize {
        match self.backend {
            WorkerBackendKind::NativeThreadPool { worker_count, .. } => worker_count,
            WorkerBackendKind::SingleWorkerReference { .. }
            | WorkerBackendKind::WasmSingleThreadFallback => 1,
        }
    }

    /// Number of distinct OS worker threads that have executed jobs on this pool (telemetry/test proof).
    pub fn active_worker_thread_ids_count(&self) -> usize {
        #[cfg(not(target_family = "wasm"))]
        {
            self.inner
                .as_ref()
                .and_then(|p| p.shared.observed_threads.lock().ok().map(|v| v.len()))
                .unwrap_or(1)
        }
        #[cfg(target_family = "wasm")]
        {
            1
        }
    }

    /// Submits a cancellable job without blocking if the queue is full (returns `Err(JobError::QueueFull)`).
    pub fn try_spawn<T, F>(&self, cancel: JobCancelToken, task: F) -> Result<JobHandle<T>, JobError>
    where
        T: Send + 'static,
        F: FnOnce(&JobCancelToken) -> Result<T, String> + Send + 'static,
    {
        self.submit_internal(cancel, task, false)
    }

    /// Submits a cancellable job, applying bounded back-pressure (waiting for a free slot) when the queue is full.
    pub fn spawn<T, F>(&self, cancel: JobCancelToken, task: F) -> Result<JobHandle<T>, JobError>
    where
        T: Send + 'static,
        F: FnOnce(&JobCancelToken) -> Result<T, String> + Send + 'static,
    {
        self.submit_internal(cancel, task, true)
    }

    fn submit_internal<T, F>(
        &self,
        cancel: JobCancelToken,
        task: F,
        wait_if_full: bool,
    ) -> Result<JobHandle<T>, JobError>
    where
        T: Send + 'static,
        F: FnOnce(&JobCancelToken) -> Result<T, String> + Send + 'static,
    {
        if cancel.is_cancelled() {
            return Err(JobError::Cancelled);
        }

        let slot = Arc::new(SharedResultSlot {
            state: Mutex::new(None),
            #[cfg(not(target_family = "wasm"))]
            cvar: Condvar::new(),
        });

        #[cfg(not(target_family = "wasm"))]
        if let Some(inner) = &self.inner {
            let slot_run = Arc::clone(&slot);
            let slot_cancel = Arc::clone(&slot);
            let cancel_for_run = cancel.clone();

            let job = QueuedJob {
                cancel,
                run: Box::new(move || {
                    let outcome = if cancel_for_run.is_cancelled() {
                        Err(JobError::Cancelled)
                    } else {
                        // A panicking task fails its job: its handle must still be answered (a
                        // waiter would otherwise block forever) and the worker must survive.
                        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            task(&cancel_for_run)
                        }));
                        match ran {
                            Ok(Ok(val)) if cancel_for_run.is_cancelled() => {
                                let _ = val;
                                Err(JobError::Cancelled)
                            }
                            Ok(Ok(val)) => Ok(val),
                            Ok(Err(msg)) => Err(JobError::TaskFailed(msg)),
                            Err(payload) => Err(JobError::TaskFailed(format!(
                                "job panicked: {}",
                                panic_message(payload.as_ref())
                            ))),
                        }
                    };
                    if let Ok(mut g) = slot_run.state.lock() {
                        *g = Some(outcome);
                    }
                    slot_run.cvar.notify_all();
                }),
                on_cancel: Box::new(move || {
                    if let Ok(mut g) = slot_cancel.state.lock() {
                        *g = Some(Err(JobError::Cancelled));
                    }
                    slot_cancel.cvar.notify_all();
                }),
            };

            let mut st = inner
                .shared
                .state
                .lock()
                .map_err(|_| JobError::ShuttingDown)?;
            while st.queue.len() >= inner.shared.capacity && !st.shutting_down {
                if !wait_if_full {
                    return Err(JobError::QueueFull {
                        capacity: inner.shared.capacity,
                    });
                }
                st = inner
                    .shared
                    .not_full
                    .wait(st)
                    .map_err(|_| JobError::ShuttingDown)?;
            }
            if st.shutting_down {
                return Err(JobError::ShuttingDown);
            }
            st.queue.push_back(job);
            inner.shared.not_empty.notify_one();
            return Ok(JobHandle { slot });
        }

        // Inline execution on wasm32 fallback
        let _ = wait_if_full;
        let outcome = match task(&cancel) {
            Ok(v) if cancel.is_cancelled() => {
                let _ = v;
                Err(JobError::Cancelled)
            }
            Ok(v) => Ok(v),
            Err(msg) => Err(JobError::TaskFailed(msg)),
        };
        if let Ok(mut g) = slot.state.lock() {
            *g = Some(outcome);
        }
        Ok(JobHandle { slot })
    }

    /// Executes `f(index, &item, &cancel)` across all `items` in parallel on the worker pool and
    /// returns `Vec<O>` in **exact deterministic input order `0..items.len()`** regardless of
    /// thread scheduling (`T-23`).
    pub fn par_map_ordered<I, O, F>(
        &self,
        items: &[I],
        cancel: &JobCancelToken,
        f: F,
    ) -> Result<Vec<O>, JobError>
    where
        I: Clone + Send + Sync + 'static,
        O: Send + 'static,
        F: Fn(usize, &I, &JobCancelToken) -> Result<O, String> + Send + Sync + 'static,
    {
        if cancel.is_cancelled() {
            return Err(JobError::Cancelled);
        }
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let workers = self.worker_count().max(1);
        if workers == 1 || items.len() == 1 {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(JobError::Cancelled);
                }
                let val = f(idx, item, cancel).map_err(JobError::TaskFailed)?;
                out.push(val);
            }
            return Ok(out);
        }

        let shared_items: Arc<[I]> = items.to_vec().into();
        let shared_fn = Arc::new(f);
        let chunk_count = (workers * 4).min(items.len()).max(1);
        let chunk_size = items.len().div_ceil(chunk_count);

        let mut handles = Vec::with_capacity(chunk_count);
        for chunk_idx in 0..chunk_count {
            let start = chunk_idx * chunk_size;
            if start >= items.len() {
                break;
            }
            let end = (start + chunk_size).min(items.len());
            let items_cl = Arc::clone(&shared_items);
            let fn_cl = Arc::clone(&shared_fn);
            let batch_cancel = cancel.child_token();

            let handle = self.spawn(batch_cancel, move |tok| {
                let mut part = Vec::with_capacity(end - start);
                for idx in start..end {
                    if tok.is_cancelled() {
                        return Err("cancelled".to_owned());
                    }
                    let val = fn_cl(idx, &items_cl[idx], tok)?;
                    part.push((idx, val));
                }
                Ok(part)
            })?;
            handles.push(handle);
        }

        let mut indexed_results: Vec<(usize, O)> = Vec::with_capacity(items.len());
        let mut first_err: Option<JobError> = None;
        for h in handles {
            match h.wait() {
                Ok(part) => indexed_results.extend(part),
                Err(e) => {
                    cancel.cancel();
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }

        indexed_results.sort_by_key(|(idx, _)| *idx);
        Ok(indexed_results.into_iter().map(|(_, v)| v).collect())
    }
}

#[cfg(not(target_family = "wasm"))]
fn worker_loop(shared: Arc<NativePoolShared>) {
    let tid = thread::current().id();
    if let Ok(mut seen) = shared.observed_threads.lock()
        && !seen.contains(&tid)
    {
        seen.push(tid);
    }

    loop {
        let job_opt = {
            let mut st = match shared.state.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            while st.queue.is_empty() && !st.shutting_down {
                st = match shared.not_empty.wait(st) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if st.shutting_down && st.queue.is_empty() {
                return;
            }
            let popped = st.queue.pop_front();
            shared.not_full.notify_one();
            popped
        };

        if let Some(job) = job_opt {
            if job.cancel.is_cancelled() {
                (job.on_cancel)();
            } else {
                (job.run)();
            }
        }
    }
}

// ---------------- Deterministic Speculative Handler Scheduler (SCRIPTING_DESIGN.md) ----------------

/// Declared read/write footprint of an authoritative handler or simulation job (`SCRIPTING_DESIGN.md` p. 158).
#[derive(Debug, Clone, Default)]
pub struct AccessFootprint {
    /// Stable state keys read by this handler.
    pub reads: BTreeSet<u64>,
    /// Stable state keys written by this handler.
    pub writes: BTreeSet<u64>,
    /// When `true`, unknown/global side effects force execution on the serial commit lane.
    pub serial_only: bool,
}

/// Staged writes and emitted cues produced by evaluating one deterministic handler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedBatch<E> {
    /// Updated `key -> value` pairs to commit atomically.
    pub writes: BTreeMap<u64, i64>,
    /// Ordered gameplay cues / events emitted by this handler.
    pub effects: Vec<E>,
}

/// Versioned authoritative key-value state map supporting speculative parallel reads and ordered serial commits.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct VersionedState {
    /// Maps `state_key -> (version, value)`.
    entries: BTreeMap<u64, (u64, i64)>,
}

impl VersionedState {
    /// Creates an empty versioned state map.
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Inserts an initial `(key, value)` at version `1`.
    pub fn insert(&mut self, key: u64, value: i64) {
        self.entries.insert(key, (1, value));
    }

    /// Reads the current value of `key` (`0` if absent).
    pub fn get(&self, key: u64) -> i64 {
        self.entries.get(&key).map(|&(_, v)| v).unwrap_or(0)
    }

    /// Reads `(version, value)` of `key`.
    pub fn get_versioned(&self, key: u64) -> (u64, i64) {
        self.entries.get(&key).copied().unwrap_or((0, 0))
    }

    /// Applies `writes`, incrementing the version of every modified key.
    pub fn apply_writes(&mut self, writes: &BTreeMap<u64, i64>) {
        for (&k, &v) in writes {
            let next_ver = self.entries.get(&k).map(|&(ver, _)| ver + 1).unwrap_or(1);
            self.entries.insert(k, (next_ver, v));
        }
    }
}

/// Telemetry returned by [`execute_deterministic_handlers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeterministicBatchReport<E> {
    /// Ordered effects committed across all handlers in canonical queue order `0..N`.
    pub committed_effects: Vec<(usize, E)>,
    /// Number of handlers evaluated speculatively on the worker pool.
    pub speculative_evaluations: usize,
    /// Number of speculative results invalidated by an earlier conflicting write and re-run serially.
    pub conflict_replays: usize,
}

type SpeculativeEntry<E> = Option<(BTreeMap<u64, u64>, StagedBatch<E>)>;

/// Evaluates a batch in canonical handler order. One worker evaluates each handler once against
/// the preceding writes. Multiple workers may speculate using the host's declared read sets.
///
/// Evaluation must stage all effects in the returned batch. Successful completion publishes state
/// and returns its ordered effects together. Cancellation observed before publication discards both.
pub fn execute_deterministic_handlers<H, E, EvalFn>(
    pool: &JobPool,
    state: &mut VersionedState,
    handlers: &[H],
    cancel: &JobCancelToken,
    footprint_of: impl Fn(&H) -> AccessFootprint + Send + Sync + 'static,
    evaluate: EvalFn,
) -> Result<DeterministicBatchReport<E>, JobError>
where
    H: Clone + Send + Sync + 'static,
    E: Clone + Send + Sync + 'static,
    EvalFn: Fn(usize, &H, &VersionedState) -> StagedBatch<E> + Send + Sync + 'static,
{
    if cancel.is_cancelled() {
        return Err(JobError::Cancelled);
    }
    if handlers.is_empty() {
        return Ok(DeterministicBatchReport {
            committed_effects: Vec::new(),
            speculative_evaluations: 0,
            conflict_replays: 0,
        });
    }

    let snapshot = Arc::new(state.clone());
    let eval_arc = Arc::new(evaluate);
    let speculative: Vec<SpeculativeEntry<E>> = if pool.worker_count() == 1 {
        vec![None; handlers.len()]
    } else {
        let eval_for_pool = Arc::clone(&eval_arc);
        let snap_for_pool = Arc::clone(&snapshot);
        let results = pool.par_map_ordered(handlers, cancel, move |seq_idx, h, _| {
            let fp = footprint_of(h);
            if fp.serial_only {
                return Ok(None);
            }
            let mut read_versions = BTreeMap::new();
            for &rk in &fp.reads {
                let (ver, _) = snap_for_pool.get_versioned(rk);
                read_versions.insert(rk, ver);
            }
            let batch = eval_for_pool(seq_idx, h, &snap_for_pool);
            Ok(Some((read_versions, batch)))
        });
        if cancel.is_cancelled() {
            return Err(JobError::Cancelled);
        }
        results?
    };

    // Reuse the snapshot storage for private ordered writes until the whole batch succeeds.
    let mut working = Arc::unwrap_or_clone(snapshot);
    let mut committed_effects = Vec::new();
    let mut speculative_evaluations = 0;
    let mut conflict_replays = 0;

    for (seq_idx, (h, spec_opt)) in handlers.iter().zip(speculative).enumerate() {
        if cancel.is_cancelled() {
            return Err(JobError::Cancelled);
        }
        let final_batch = match spec_opt {
            Some((read_versions, staged)) => {
                speculative_evaluations += 1;
                let conflict = read_versions
                    .iter()
                    .any(|(&rk, &snap_ver)| working.get_versioned(rk).0 != snap_ver);
                if conflict {
                    conflict_replays += 1;
                    eval_arc(seq_idx, h, &working)
                } else {
                    staged
                }
            }
            None => eval_arc(seq_idx, h, &working),
        };

        working.apply_writes(&final_batch.writes);
        for eff in final_batch.effects {
            committed_effects.push((seq_idx, eff));
        }
    }

    if cancel.is_cancelled() {
        return Err(JobError::Cancelled);
    }
    *state = working;
    Ok(DeterministicBatchReport {
        committed_effects,
        speculative_evaluations,
        conflict_replays,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(target_family = "wasm"))]
    use std::time::Duration;

    #[test]
    fn single_worker_reference_evaluates_once_against_each_preceding_commit() {
        let pool = JobPool::single_worker_reference();
        let mut state = VersionedState::new();
        state.insert(7, 4);
        let observed = Arc::new(Mutex::new(Vec::new()));
        let recorder = Arc::clone(&observed);
        let report = execute_deterministic_handlers(
            &pool,
            &mut state,
            &[2, 1, 5],
            &JobCancelToken::new(),
            |_| AccessFootprint {
                reads: BTreeSet::from([7]),
                writes: BTreeSet::from([7]),
                serial_only: false,
            },
            move |seq, delta, current| {
                let before = current.get(7);
                recorder.lock().unwrap().push((seq, before));
                StagedBatch {
                    writes: BTreeMap::from([(7, before + delta)]),
                    effects: vec![before + delta],
                }
            },
        )
        .unwrap();
        assert_eq!(*observed.lock().unwrap(), [(0, 4), (1, 6), (2, 7)]);
        assert_eq!(state.get_versioned(7), (4, 12));
        assert_eq!(report.committed_effects, [(0, 6), (1, 7), (2, 12)]);
        assert_eq!(report.speculative_evaluations, 0);
        assert_eq!(report.conflict_replays, 0);
    }

    #[test]
    fn cancellation_inside_a_handler_preserves_the_entire_pre_batch_state() {
        for pool in [
            JobPool::single_worker_reference(),
            JobPool::with_workers(2, 4),
            JobPool::with_workers(4, 4),
        ] {
            for stop_at in [1, 2] {
                let mut state = VersionedState::new();
                state.insert(7, 10);
                let before = state.clone();
                let cancel = JobCancelToken::new();
                let trigger = cancel.clone();
                let result = execute_deterministic_handlers(
                    &pool,
                    &mut state,
                    &[0, 1, 2],
                    &cancel,
                    |_| AccessFootprint {
                        serial_only: true,
                        ..Default::default()
                    },
                    move |seq, _, current| {
                        if seq == stop_at {
                            trigger.cancel();
                        }
                        let next = current.get(7) + 1;
                        StagedBatch {
                            writes: BTreeMap::from([(7, next)]),
                            effects: vec![next],
                        }
                    },
                );
                assert_eq!(result, Err(JobError::Cancelled), "cancel at {stop_at}");
                assert_eq!(state, before, "cancel at {stop_at}");
            }
        }
    }

    #[test]
    fn bounded_queue_enforces_capacity_and_cancellation_skips_teardown_jobs() {
        let pool = JobPool::with_workers(2, 4);
        let root_cancel = JobCancelToken::new();
        let child_cancel = root_cancel.child_token();
        assert!(!child_cancel.is_cancelled());

        root_cancel.cancel();
        assert!(child_cancel.is_cancelled());
        assert_eq!(
            pool.try_spawn(child_cancel, |_| Ok(1u32)).err(),
            Some(JobError::Cancelled)
        );

        // Verify queue back-pressure when workers are busy holding a barrier!
        #[cfg(not(target_family = "wasm"))]
        {
            let small_pool = JobPool::with_workers(1, 2);
            let gate = Arc::new((Mutex::new(false), Condvar::new()));
            let gate_w = Arc::clone(&gate);

            let blocker = small_pool
                .spawn(JobCancelToken::new(), move |_| {
                    let (lk, cv) = &*gate_w;
                    let mut open = lk.lock().unwrap();
                    while !*open {
                        open = cv.wait(open).unwrap();
                    }
                    Ok(10u32)
                })
                .unwrap();

            // Give the single worker 15ms to pop `blocker` so the queue of capacity 2 is empty while worker is busy.
            std::thread::sleep(Duration::from_millis(15));

            let teardown_tok = JobCancelToken::new();
            let q1 = small_pool
                .try_spawn(teardown_tok.clone(), |_| Ok(20u32))
                .unwrap();
            let q2 = small_pool
                .try_spawn(teardown_tok.clone(), |_| Ok(30u32))
                .unwrap();
            // 3rd queued job exceeds capacity=2 -> QueueFull!
            let q3 = small_pool.try_spawn(JobCancelToken::new(), |_| Ok(40u32));
            assert_eq!(q3.err(), Some(JobError::QueueFull { capacity: 2 }));

            // Cancel `teardown_tok` BEFORE releasing `blocker` -> q1 & q2 cancel cleanly without running!
            teardown_tok.cancel();
            {
                let (lk, cv) = &*gate;
                *lk.lock().unwrap() = true;
                cv.notify_all();
            }
            assert_eq!(blocker.wait(), Ok(10));
            assert_eq!(q1.wait(), Err(JobError::Cancelled));
            assert_eq!(q2.wait(), Err(JobError::Cancelled));
        }
    }

    #[test]
    fn main_thread_queue_drains_in_sequence_order_and_skips_cancelled() {
        let mut world = World::new();
        let mut res = Resources::new();
        res.insert(Vec::<u32>::new());

        let mq = MainThreadQueue::new();
        let live_tok = JobCancelToken::new();
        let dead_tok = JobCancelToken::new();

        mq.enqueue(live_tok.clone(), |_w, r| {
            r.get_mut::<Vec<u32>>().unwrap().push(1)
        });
        mq.enqueue(dead_tok.clone(), |_w, r| {
            r.get_mut::<Vec<u32>>().unwrap().push(999)
        });
        mq.enqueue(live_tok, |_w, r| r.get_mut::<Vec<u32>>().unwrap().push(2));
        dead_tok.cancel();

        let ran = mq.drain_on_main_thread(&mut world, &mut res, usize::MAX);
        assert_eq!(ran, 2);
        assert_eq!(res.get::<Vec<u32>>().unwrap().as_slice(), &[1, 2]);
    }

    #[test]
    fn speculative_handlers_match_single_worker_reference_across_1_2_and_4_workers() {
        #[derive(Clone)]
        enum DemoOp {
            /// Two players toggling/claiming the same shared door (`key = 100`)!
            ToggleSharedDoor { actor_id: i64, door_key: u64 },
            /// Independent NPC patrol tick (`key = 1000 + id`).
            StepIndependentNpc { npc_key: u64, delta: i64 },
        }

        let mut ops = Vec::new();
        for i in 0..64 {
            if i % 8 == 0 {
                ops.push(DemoOp::ToggleSharedDoor {
                    actor_id: (i + 1) as i64,
                    door_key: 100,
                });
            } else {
                ops.push(DemoOp::StepIndependentNpc {
                    npc_key: 1000 + i as u64,
                    delta: (i as i64 * 3) + 1,
                });
            }
        }

        let run_with_pool = |pool: &JobPool| -> (VersionedState, DeterministicBatchReport<String>) {
            let mut state = VersionedState::new();
            state.insert(100, 0); // door starts closed (0)
            for i in 0..64 {
                state.insert(1000 + i, 10);
            }
            let report = execute_deterministic_handlers(
                pool,
                &mut state,
                &ops,
                &JobCancelToken::new(),
                |op| match *op {
                    DemoOp::ToggleSharedDoor { door_key, .. } => AccessFootprint {
                        reads: BTreeSet::from([door_key]),
                        writes: BTreeSet::from([door_key]),
                        serial_only: false,
                    },
                    DemoOp::StepIndependentNpc { npc_key, .. } => AccessFootprint {
                        reads: BTreeSet::from([npc_key]),
                        writes: BTreeSet::from([npc_key]),
                        serial_only: false,
                    },
                },
                |_seq, op, st| match *op {
                    DemoOp::ToggleSharedDoor { actor_id, door_key } => {
                        let cur = st.get(door_key);
                        let next = if cur == 0 { actor_id } else { 0 };
                        let mut writes = BTreeMap::new();
                        writes.insert(door_key, next);
                        StagedBatch {
                            writes,
                            effects: vec![format!("door:{cur}->{next}@actor{actor_id}")],
                        }
                    }
                    DemoOp::StepIndependentNpc { npc_key, delta } => {
                        let next = st.get(npc_key) + delta;
                        let mut writes = BTreeMap::new();
                        writes.insert(npc_key, next);
                        StagedBatch {
                            writes,
                            effects: vec![format!("npc:{npc_key}={next}")],
                        }
                    }
                },
            )
            .unwrap();
            (state, report)
        };

        let ref_pool = JobPool::single_worker_reference();
        let pool_2 = JobPool::with_workers(2, 256);
        let pool_4 = JobPool::with_workers(4, 256);

        let (ref_state, ref_rep) = run_with_pool(&ref_pool);
        let (st_2, rep_2) = run_with_pool(&pool_2);
        let (st_4, rep_4) = run_with_pool(&pool_4);

        assert_eq!(st_2, ref_state);
        assert_eq!(st_4, ref_state);
        assert_eq!(rep_2.committed_effects, ref_rep.committed_effects);
        assert_eq!(rep_4.committed_effects, ref_rep.committed_effects);
        // Eight door operations cause seven conflict replays only on a speculative backend.
        let expected_replays = if pool_4.worker_count() > 1 { 7 } else { 0 };
        assert_eq!(rep_4.conflict_replays, expected_replays);
        assert_eq!(ref_rep.conflict_replays, 0);
        assert_eq!(ref_rep.speculative_evaluations, 0);
    }

    /// A job that panics on a worker fails its handle with the panic's message, and the worker
    /// survives to run the next job. Its handle used to be left unanswered, so `wait` blocked
    /// forever, and the worker thread died with it.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_panicking_job_fails_its_handle_and_the_worker_survives() {
        let pool = JobPool::with_workers(1, 4);
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let failed = pool
                .spawn(JobCancelToken::new(), |_| -> Result<u32, String> {
                    panic!("host bug {}", 7)
                })
                .unwrap()
                .wait();
            let next = pool
                .spawn(JobCancelToken::new(), |_| Ok::<u32, String>(5))
                .unwrap()
                .wait();
            let _ = tx.send((failed, next));
        });
        let (failed, next) = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("waiting on a panicked job hung");
        waiter.join().unwrap();
        assert_eq!(
            failed,
            Err(JobError::TaskFailed("job panicked: host bug 7".to_owned()))
        );
        assert_eq!(next, Ok(5));
    }
}
