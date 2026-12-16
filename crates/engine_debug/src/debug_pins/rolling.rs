//! ADR-0011 S2. GPU readbacks complete in submission order without waiting for the GPU.
//! Slow codecs skip incoming frames. The helper reconstructs wall time from 30 Hz frame IDs.
use super::DebugPinsConfig;
use engine_core::{App, DebugPause, Resources};
use engine_render::{ExternalTarget, Renderer, wgpu};
use glam::UVec2;
use std::{
    collections::VecDeque,
    fs,
    io::{self, BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    time::Instant,
};

/// Override the patina-debug-capture executable when installing DebugPinsPlugin.
#[derive(Clone, Debug)]
pub struct RollingCaptureConfig {
    pub helper: PathBuf,
}
enum State {
    Recording,
    Pending(u64),
    Ready(u64, Option<PathBuf>),
    Failed(String),
}
#[derive(Clone)]
pub(crate) struct FrozenClip(Arc<Mutex<State>>);
impl FrozenClip {
    pub fn pending(&self, epoch: u64) -> bool {
        matches!(*self.0.lock().unwrap(),State::Pending(e) if e==epoch)
    }
    pub fn path(&self, epoch: u64) -> Option<PathBuf> {
        match &*self.0.lock().unwrap() {
            State::Ready(e, p) if *e == epoch => p.clone(),
            _ => None,
        }
    }
    fn fail(&self, reason: String) {
        log::warn!("Rolling capture: {reason}");
        *self.0.lock().unwrap() = State::Failed(reason);
    }
}
/// Visible diagnostics for a missing codec or an interrupted encoder.
pub fn capture_error(res: &Resources) -> Option<String> {
    let clip = res.get::<FrozenClip>()?;
    let state = clip.0.lock().unwrap();
    if let State::Failed(e) = &*state {
        Some(e.clone())
    } else {
        None
    }
}
enum Work {
    Frame(u64, Vec<u8>),
    Freeze { tick: u64, epoch: u64 },
}
struct Writer {
    tx: Sender<Work>,
    busy: Arc<AtomicBool>,
}
static NEXT: AtomicU64 = AtomicU64::new(0);
impl Writer {
    fn start(helper: &Path, session: &Path, size: UVec2, clip: FrozenClip) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        let busy = Arc::new(AtomicBool::new(false));
        let thread_busy = busy.clone();
        let helper = helper.to_owned();
        let session = session.to_owned();
        std::thread::Builder::new()
            .name("patina-video-pipe".into())
            .spawn(move || {
                let run = || -> io::Result<()> {
                    fs::create_dir_all(&session)?;
                    let dir = loop {
                        let path = session.join(format!(
                            ".capture-{}-{}",
                            std::process::id(),
                            NEXT.fetch_add(1, Ordering::Relaxed)
                        ));
                        match fs::create_dir(&path) {
                            Ok(()) => break path,
                            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                            Err(e) => return Err(e),
                        }
                    };
                    let result = pipe_loop(&helper, &dir, size, rx, &clip, &thread_busy);
                    let _ = fs::remove_dir_all(dir);
                    result
                };
                if let Err(e) = run() {
                    clip.fail(e.to_string());
                }
            })?;
        Ok(Self { tx, busy })
    }
}
fn pipe_loop(
    exe: &Path,
    dir: &Path,
    size: UVec2,
    rx: Receiver<Work>,
    clip: &FrozenClip,
    busy: &AtomicBool,
) -> io::Result<()> {
    let mut child = Command::new(exe)
        .arg(size.x.to_string())
        .arg(size.y.to_string())
        .arg(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut writer = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut last_video: Option<PathBuf> = None;
    let result = (|| -> io::Result<()> {
        for msg in rx {
            match msg {
                Work::Frame(tick, data) => {
                    writer.write_all(b"F")?;
                    writer.write_all(&tick.to_le_bytes())?;
                    writer.write_all(&data)?;
                    busy.store(false, Ordering::Release);
                }
                Work::Freeze { tick, epoch } => {
                    writer.write_all(b"P")?;
                    writer.write_all(&tick.to_le_bytes())?;
                    writer.write_all(&epoch.to_le_bytes())?;
                    writer.flush()?;
                    let mut ack = String::new();
                    reader.read_line(&mut ack)?;
                    let path = if ack.trim_end() == format!("READY {epoch}") {
                        Some(dir.join(format!("frozen-{epoch}.mp4")))
                    } else if ack.trim_end() == format!("EMPTY {epoch}") {
                        None
                    } else {
                        return Err(io::Error::other("capture helper did not finalize the clip"));
                    };
                    if let Some(old) = last_video.take() {
                        let _ = fs::remove_file(old);
                    }
                    last_video.clone_from(&path);
                    let mut state = clip.0.lock().unwrap();
                    if matches!(*state,State::Pending(e) if e==epoch) {
                        *state = State::Ready(epoch, path);
                    }
                }
            }
        }
        Ok(())
    })();
    drop(writer);
    if result.is_err() {
        let _ = child.kill();
    }
    let _ = child.wait();
    result
}

struct Slot {
    buffer: wgpu::Buffer,
    ready: Option<Receiver<Result<(), wgpu::BufferAsyncError>>>,
    tick: u64,
}
struct Tap {
    tex: wgpu::Texture,
    target: ExternalTarget,
    slots: [Slot; 3],
    submitted: VecDeque<usize>,
    stride: u32,
    writer: Writer,
    origin: Instant,
    last_tick: Option<u64>,
    frozen: Option<u64>,
    pause_cutoff: Option<u64>,
    clip: FrozenClip,
}
impl Tap {
    fn new(renderer: &Renderer, size: UVec2, writer: Writer, clip: FrozenClip) -> Self {
        let d = &renderer.gpu().device;
        let stride = (size.x * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("rolling video"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = ExternalTarget {
            view: tex.create_view(&Default::default()),
            size,
            format: tex.format(),
        };
        let slots = std::array::from_fn(|_| Slot {
            buffer: d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rolling video readback"),
                size: u64::from(stride) * u64::from(size.y),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            ready: None,
            tick: 0,
        });
        Self {
            tex,
            target,
            slots,
            submitted: VecDeque::new(),
            stride,
            writer,
            origin: Instant::now(),
            last_tick: None,
            frozen: None,
            pause_cutoff: None,
            clip,
        }
    }
    fn drain(&mut self, renderer: &Renderer, paused: bool) {
        let _ = renderer.gpu().device.poll(wgpu::PollType::Poll);
        while let Some(&index) = self.submitted.front() {
            if paused && self.writer.busy.load(Ordering::Acquire) {
                break;
            }
            let slot = &mut self.slots[index];
            match slot.ready.as_ref().unwrap().try_recv() {
                Err(mpsc::TryRecvError::Empty) => break,
                Ok(Ok(())) => {
                    if !self.writer.busy.swap(true, Ordering::AcqRel) {
                        if let Ok(view) = slot.buffer.get_mapped_range(..) {
                            let mut raw = Vec::with_capacity(
                                self.target.size.x as usize * self.target.size.y as usize * 4,
                            );
                            for row in view.chunks(self.stride as usize) {
                                raw.extend_from_slice(&row[..self.target.size.x as usize * 4]);
                            }
                            let _ = self.writer.tx.send(Work::Frame(slot.tick, raw));
                        } else {
                            self.writer.busy.store(false, Ordering::Release);
                        }
                    }
                    slot.buffer.unmap();
                }
                _ => {}
            }
            self.submitted.pop_front();
            slot.ready = None;
        }
    }
    fn update(
        &mut self,
        renderer: &mut Renderer,
        render_world: &Resources,
        res: &Resources,
        paused: Option<u64>,
    ) {
        if matches!(*self.clip.0.lock().unwrap(), State::Failed(_)) {
            return;
        }
        let tick = (self.origin.elapsed().as_nanos() * 30 / 1_000_000_000) as u64;
        self.drain(renderer, paused.is_some());
        if let Some(epoch) = paused {
            if self.frozen != Some(epoch) {
                *self.clip.0.lock().unwrap() = State::Pending(epoch);
                // Mapping results from before F9 are allowed to finish. No paused frame is submitted.
                let frozen_tick = *self.pause_cutoff.get_or_insert(tick);
                if self.submitted.is_empty() {
                    if self
                        .writer
                        .tx
                        .send(Work::Freeze {
                            tick: frozen_tick + 1,
                            epoch,
                        })
                        .is_err()
                    {
                        self.clip.fail("capture helper stopped".into());
                    }
                    self.frozen = Some(epoch);
                }
            }
            return;
        }
        self.pause_cutoff = None;
        if self.frozen.take().is_some() {
            *self.clip.0.lock().unwrap() = State::Recording;
        }
        if self.last_tick == Some(tick) {
            return;
        }
        self.last_tick = Some(tick);
        let Some(index) = self.slots.iter().position(|s| s.ready.is_none()) else {
            return;
        };
        renderer.render_to_external(render_world, res, &self.target);
        let gpu = renderer.gpu();
        let slot = &mut self.slots[index];
        let mut cmds = gpu.device.create_command_encoder(&Default::default());
        cmds.copy_texture_to_buffer(
            self.tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &slot.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.stride),
                    rows_per_image: None,
                },
            },
            self.tex.size(),
        );
        gpu.queue.submit([cmds.finish()]);
        let (tx, rx) = mpsc::channel();
        slot.buffer.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        slot.ready = Some(rx);
        slot.tick = tick;
        self.submitted.push_back(index);
    }
}

fn capture_helper(dir: &Path) -> Option<PathBuf> {
    let name = format!("patina-debug-capture{}", std::env::consts::EXE_SUFFIX);
    // A macOS app keeps its signed worker beside the executable, as do Cargo builds.
    [dir.join(&name), dir.join("tools").join(&name)]
        .into_iter()
        .find(|path| path.is_file())
}

#[test]
fn capture_lookup_checks_the_bundle_and_prefers_the_in_app_worker() {
    let root = std::env::temp_dir().join(super::generate_comment_id(0));
    fs::create_dir(&root).unwrap();
    fs::create_dir(root.join("tools")).unwrap();
    let name = format!("patina-debug-capture{}", std::env::consts::EXE_SUFFIX);
    let worker = root.join("tools").join(&name);
    assert_eq!(capture_helper(&root), None);
    fs::write(&worker, []).unwrap();
    assert_eq!(capture_helper(&root), Some(worker));
    fs::write(root.join(&name), []).unwrap();
    assert_eq!(capture_helper(&root), Some(root.join(name)));
    fs::remove_dir_all(root).unwrap();
}

pub(super) fn install(app: &mut App, cfg: &DebugPinsConfig) {
    let helper = app
        .resources
        .get::<RollingCaptureConfig>()
        .map(|c| c.helper.clone())
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            capture_helper(exe.parent()?)
        });
    let Some(helper) = helper else {
        return;
    };
    let clip = FrozenClip(Arc::new(Mutex::new(State::Recording)));
    app.insert_resource(clip.clone());
    let session = cfg.session_dir();
    let mut tap: Option<Tap> = None;
    app.add_render_system(move |world, res, render_res| {
        let Some(renderer) = render_res.get_mut::<Renderer>() else {
            return;
        };
        let paused = res
            .get::<DebugPause>()
            .filter(|d| d.is_paused())
            .map(|d| d.pause_epoch());
        if tap.is_none() && paused.is_none() {
            if matches!(*clip.0.lock().unwrap(), State::Failed(_)) {
                return;
            }
            let size = renderer.scene_target().logical_size() * 2;
            if size.max_element() > 8192 {
                clip.fail("2× logical capture exceeds encoder dimensions".into());
                return;
            }
            match Writer::start(&helper, &session, size, clip.clone()) {
                Ok(w) => tap = Some(Tap::new(renderer, size, w, clip.clone())),
                Err(e) => {
                    clip.fail(e.to_string());
                    return;
                }
            }
        }
        if let Some(tap) = &mut tap {
            tap.update(renderer, world, res, paused);
        }
    });
}
