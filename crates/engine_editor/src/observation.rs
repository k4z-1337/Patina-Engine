//! Read the game exactly where Play stands. Studio's live lender and the
//! headless journey share the camera, renderer, readback, state and PNG path.
mod state;

use crate::{
    StudioState,
    renderer3d_gpu::StudioRenderer3d,
    runner::{offscreen_device_with_instance, read_game_frame},
    viewport_gpu::{StudioAtlasData, WgpuViewportRenderer},
};
use engine_debug::RgbaImage;
use engine_mcp::embed::{
    GAME_FRAME_SIZE, GameFrame, GameFrameRequest, HostGpu, MAX_GAME_FRAME_SAMPLES, play_3d_refused,
};
use engine_mcp::renderer3d::GameScene3d;
use engine_scene::{
    Refused3d, ResolvedPlayScene3d, document::Space, viewport::gizmo3d::document_space,
};
use serde_json::{Value, json};

/// The moment a frame is of. A 3D map in Edit is resolved for the frame as Play starts it, so
/// both doors draw one picture and refuse one map alike.
#[derive(Clone, Copy)]
pub(crate) struct Moment<'a> {
    pub(crate) studio: &'a StudioState,
    edit_3d: Option<&'a ResolvedPlayScene3d>,
}

impl<'a> Moment<'a> {
    /// What Play shows now.
    pub(crate) const fn live(studio: &'a StudioState) -> Self {
        Self {
            studio,
            edit_3d: None,
        }
    }

    /// The 3D game to draw, if the map is 3D, and whether it is the one Play shows.
    pub(crate) fn game_3d(self) -> Option<(GameScene3d<'a>, bool)> {
        if let Some(edit) = self.edit_3d {
            let world = edit.preview.world();
            let models = &edit.models;
            return Some((GameScene3d { world, models }, false));
        }
        let pie = self.studio.pie.as_ref()?;
        let models = pie.run_3d()?.models();
        let world = pie.session.world();
        Some((GameScene3d { world, models }, true))
    }

    fn of<T>(
        studio: &StudioState,
        read: impl FnOnce(Moment<'_>) -> Result<T, Value>,
    ) -> Result<T, Value> {
        let edit = (studio.pie.is_none() && document_space(&studio.doc) == Space::ThreeD)
            .then(|| studio.prepare_play_3d())
            .transpose()
            .map_err(play_3d_refused)?;
        read(Moment {
            studio,
            edit_3d: edit.as_ref(),
        })
    }
}

/// Why a game frame was not drawn: the map's own refusal, or the host's reason.
#[derive(Debug)]
pub(crate) enum FrameError {
    Game(Refused3d),
    Host(String),
}

impl std::fmt::Display for FrameError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Game(refused) => refused.fmt(f),
            Self::Host(reason) => f.write_str(reason),
        }
    }
}

impl From<Refused3d> for FrameError {
    fn from(refused: Refused3d) -> Self {
        Self::Game(refused)
    }
}

impl From<String> for FrameError {
    fn from(reason: String) -> Self {
        Self::Host(reason)
    }
}

impl FrameError {
    fn wire(self) -> Value {
        match self {
            Self::Game(refused) => engine_mcp::embed::play_3d_reply(&refused),
            Self::Host(reason) => failed(reason),
        }
    }
}

type Render<'a> = dyn FnMut(Moment<'_>) -> Result<RgbaImage, FrameError> + 'a;

fn failed(reason: impl ToString) -> Value {
    json!({
        "code":"game_frame_failed", "path":"game_frame", "mutated":false,
        "message":"Studio could not capture the game.",
        "expected":"a 640x360 frame from Studio's renderer", "got":reason.to_string(),
        "hint":"Check Studio's GPU and the scene, then retry the capture."
    })
}

fn guard<T>(work: impl FnOnce() -> Result<T, Value>) -> Result<T, Value> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(failed("Studio's renderer stopped during capture")))
}

/// The clean 640 × 360 game frame of the moment `studio` shows, as a pin keeps it: a failed
/// or panicking render is `game_frame_failed`.
pub(crate) fn still(studio: &StudioState, render: &mut Render<'_>) -> Result<RgbaImage, Value> {
    guard(|| Moment::of(studio, |moment| render(moment).map_err(FrameError::wire)))
}

/// A paused borrow of the shared map. Keep all fallible work inside the
/// guard so a failed read also gives the host its parked map back.
pub(crate) fn live(
    studio: &StudioState,
    request: GameFrameRequest,
    render: &mut Render<'_>,
) -> Result<GameFrame, Value> {
    guard(|| {
        let mut strip = Strip::new(request)?;
        strip.push(studio, None, render)?;
        strip.finish()
    })
}

/// One device and Studio viewport for one bounded, offscreen journey.
/// The caller advances the world and calls [Self::sample] after all intents
/// for a named checkpoint. Neither the GPU nor frame timing feeds Play.
pub struct HeadlessCapture {
    renderer: WgpuViewportRenderer,
    /// Made for the first 3D frame, on the same device.
    renderer_3d: Option<StudioRenderer3d>,
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    gpu: HostGpu,
    strip: Strip,
}

impl HeadlessCapture {
    /// Crop coordinates are [x, y, width, height] in the 640 × 360 presentation.
    pub fn new(crop: Option<[u32; 4]>, entity: Option<u64>) -> Result<Self, Value> {
        let request = GameFrameRequest::checked(crop, true, entity)?;
        let strip = Strip::new(request)?;
        guard(|| {
            let (instance, adapter, device, queue) = offscreen_device_with_instance().map_err(|reason| {
                json!({
                    "code":"game_frame_unavailable", "path":"capture", "mutated":false,
                    "message":"Studio could not open an offscreen GPU.",
                    "expected":"an adapter supporting Studio's game frame", "got":reason,
                    "hint":"Provide a supported hardware or software graphics adapter and retry."
                })
            })?;
            let info = adapter.get_info();
            let gpu = HostGpu {
                backend: info.backend.to_str().to_owned(),
                adapter: info.name,
            };
            let renderer = WgpuViewportRenderer::new(&device, &queue, &StudioAtlasData::build());
            Ok(Self {
                renderer,
                renderer_3d: None,
                instance,
                adapter,
                device,
                queue,
                gpu,
                strip,
            })
        })
    }

    /// Step is monotonic through reloads. Tick belongs to this world and may
    /// rewind. The digest is the same one the journey recorded at this step.
    pub fn sample(
        &mut self,
        studio: &StudioState,
        checkpoint: &str,
        step: u64,
        tick: u64,
        state_digest: &str,
    ) -> Result<(), Value> {
        let point = Checkpoint {
            name: checkpoint,
            step,
            tick,
            state_digest,
        };
        guard(|| {
            let (device, queue) = (&self.device, &self.queue);
            self.strip.push(studio, Some(point), &mut |moment| {
                if moment.game_3d().is_some() && self.renderer_3d.is_none() {
                    let [width, height] = GAME_FRAME_SIZE;
                    self.renderer_3d = Some(StudioRenderer3d::new(
                        self.instance.clone(),
                        self.adapter.clone(),
                        device.clone(),
                        queue.clone(),
                        None,
                        width,
                        height,
                    ));
                }
                let renderer_3d = self.renderer_3d.as_mut();
                read_game_frame(moment, &mut self.renderer, renderer_3d, device, queue)
            })
        })
    }

    /// The image is a horizontal strip. Each frame describes its own output
    /// rectangle and the source rectangle in the full game presentation.
    pub fn finish(self) -> Result<Value, Value> {
        guard(|| self.strip.finish()?.into_content(&self.gpu, None))
    }
}

struct Checkpoint<'a> {
    name: &'a str,
    step: u64,
    tick: u64,
    state_digest: &'a str,
}

struct Strip {
    request: GameFrameRequest,
    frames: Vec<Value>,
    samples: Vec<RgbaImage>,
}

impl Strip {
    fn new(request: GameFrameRequest) -> Result<Self, Value> {
        // A native lender can be called directly, outside MCP's parser.
        GameFrameRequest::checked(Some(request.crop), request.state, request.entity)?;
        Ok(Self {
            request,
            frames: Vec::new(),
            samples: Vec::new(),
        })
    }

    fn push(
        &mut self,
        studio: &StudioState,
        at: Option<Checkpoint<'_>>,
        render: &mut Render<'_>,
    ) -> Result<(), Value> {
        let index = u32::try_from(self.samples.len()).map_err(failed)?;
        if index >= MAX_GAME_FRAME_SAMPLES {
            return Err(json!({
                "code":"game_frame_too_many", "path":"capture.checkpoints", "mutated":false,
                "message":"Too many game frames requested.",
                "expected":format!("at most {MAX_GAME_FRAME_SAMPLES} frames"), "got":index + 1,
                "hint":"Split the checkpoints over multiple runs of this journey."
            }));
        }
        let (metadata, image) = Moment::of(studio, |moment| {
            let metadata = self
                .request
                .state
                .then(|| state::snapshot(moment, self.request, at, index))
                .transpose()?;
            Ok((metadata, render(moment).map_err(FrameError::wire)?))
        })?;
        if [image.width, image.height] != GAME_FRAME_SIZE {
            return Err(failed("renderer returned an unexpected image size"));
        }
        self.samples.push(image);
        self.frames.extend(metadata);
        Ok(())
    }

    fn finish(self) -> Result<GameFrame, Value> {
        if self.samples.is_empty() {
            return Err(failed("no checkpoint was sampled"));
        }
        let [x, y, w, h] = self.request.crop;
        let count = u32::try_from(self.samples.len()).map_err(failed)?;
        // At most four checked 640x360 crops, 3,686,400 raw bytes total.
        let width = w
            .checked_mul(count)
            .ok_or_else(|| failed("strip width overflow"))?;
        let bytes = |pixels: u32| usize::try_from(u64::from(pixels) * 4).map_err(failed);
        let stride = bytes(GAME_FRAME_SIZE[0])?;
        let start = bytes(x)?;
        let end = bytes(x.checked_add(w).ok_or_else(|| failed("crop overflow"))?)?;
        let mut data = Vec::with_capacity(bytes(
            width
                .checked_mul(h)
                .ok_or_else(|| failed("strip area overflow"))?,
        )?);
        for row in y..y.checked_add(h).ok_or_else(|| failed("crop overflow"))? {
            let base = usize::try_from(row).map_err(failed)? * stride;
            for frame in &self.samples {
                let pixels = frame
                    .rgba8
                    .get(base + start..base + end)
                    .ok_or_else(|| failed("incomplete game frame"))?;
                data.extend_from_slice(pixels);
            }
        }
        let png = RgbaImage::from_raw(width, h, data)
            .and_then(|image| image.encode_png())
            .map_err(failed)?;
        Ok(GameFrame {
            size: [width, h],
            frames: self.frames,
            png,
        })
    }
}
