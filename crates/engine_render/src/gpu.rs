//! `wgpu` instance / adapter / device setup and the presentation surface.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use engine_platform::WinitWindow;
use glam::UVec2;

/// Renderer preferences, stored in `RenderResources` by `RenderPlugin`.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderSettings {
    /// Adapter power preference (default `HighPerformance`).
    pub power_preference: wgpu::PowerPreference,
    /// Prefer an `*Srgb` swapchain format. The composite then converts with `srgb_to_linear`
    /// so the hardware encode writes the exact artist bytes (ADR-0002 §2). Default `false`:
    /// a plain `Unorm` swapchain is used when available, which is exact by construction.
    pub prefer_srgb_surface: bool,
    /// Overrides `WindowResource::vsync` when `Some`.
    pub vsync: Option<bool>,
    /// Create a surface on the platform window (default `true`). Set `false` when embedding
    /// (for example in an editor): the device is created headless and frames are rendered
    /// only into a `RenderTarget::External` texture.
    pub present_to_window: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            prefer_srgb_surface: false,
            vsync: None,
            present_to_window: true,
        }
    }
}

/// Why GPU initialisation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderInitError {
    /// The window surface could not be created.
    CreateSurface(String),
    /// No adapter matched (no WebGPU, WebGL2 or native GPU available).
    NoAdapter(String),
    /// The adapter refused the device request.
    RequestDevice(String),
    /// The adapter cannot present to the surface.
    SurfaceUnsupported,
    /// A browser GL context cannot be restored by requesting another WebGPU device.
    WebGlContextLost,
    /// The application owns the overlay's GPU objects.
    OverlayNeedsRebuild,
    /// A registered post shader failed validation on the replacement device.
    RestoreShader(String),
}

impl fmt::Display for RenderInitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CreateSurface(e) => write!(f, "failed to create the window surface: {e}"),
            Self::NoAdapter(e) => write!(f, "no suitable GPU adapter: {e}"),
            Self::RequestDevice(e) => write!(f, "GPU device request failed: {e}"),
            Self::WebGlContextLost => {
                write!(f, "WebGL2 context lost: reload the canvas and renderer")
            }
            Self::OverlayNeedsRebuild => write!(
                f,
                "remove the overlay before recovery and recreate it on the new device"
            ),
            Self::RestoreShader(e) => write!(f, "cannot restore post shader: {e}"),
            Self::SurfaceUnsupported => write!(f, "the adapter cannot present to this surface"),
        }
    }
}

impl std::error::Error for RenderInitError {}

/// Instance, adapter, device and queue shared by every render pass.
#[derive(Debug)]
pub struct GpuContext {
    /// `wgpu` instance (kept to recreate a lost surface).
    pub instance: wgpu::Instance,
    /// Selected adapter.
    pub adapter: wgpu::Adapter,
    /// Logical device.
    pub device: wgpu::Device,
    /// Submission queue.
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Creates a context without a surface (offscreen rendering, GPU tests).
    ///
    /// Native: default backends (overridable with `WGPU_BACKEND`). Web: WebGPU if an adapter
    /// is really available, otherwise WebGL2.
    pub async fn new_headless(settings: &RenderSettings) -> Result<Self, RenderInitError> {
        let instance = create_instance(None).await;
        Self::request(instance, None, settings).await
    }

    async fn request(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'static>>,
        settings: &RenderSettings,
    ) -> Result<Self, RenderInitError> {
        let mut adapter = request_adapter(&instance, surface, settings).await?;
        let arrays = sprite_arrays_supported(
            adapter.get_info().backend,
            adapter.features(),
            &adapter.limits(),
        );
        let (device, queue) = match request_device(&adapter, arrays).await {
            Err(error) if arrays => {
                log::warn!(
                    "engine_render: optional sprite arrays unavailable ({error}), retrying bounded"
                );
                adapter = request_adapter(&instance, surface, settings).await?;
                request_device(&adapter, false).await?
            }
            result => result?,
        };
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// Blocking [`new_headless`](Self::new_headless) for native tools and GPU tests.
    #[cfg(not(target_family = "wasm"))]
    pub fn new_headless_blocking(settings: &RenderSettings) -> Result<Self, RenderInitError> {
        pollster::block_on(Self::new_headless(settings))
    }

    /// Creates a context and a configured surface for `window` (`size` in physical pixels).
    pub async fn new_for_window(
        window: Arc<WinitWindow>,
        size: UVec2,
        vsync: bool,
        settings: &RenderSettings,
    ) -> Result<(Self, SurfaceState), RenderInitError> {
        // The instance (and therefore WebGPU-vs-WebGL2) is decided BEFORE the canvas surface is
        // created: once a canvas hands out a "webgpu" context it can no longer give a "webgl2"
        // one, so the fallback must not depend on a failed surface or adapter request.
        let instance = create_instance(Some(&window)).await;
        let surface = instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| RenderInitError::CreateSurface(e.to_string()))?;
        let gpu = Self::request(instance, Some(&surface), settings).await?;
        let state = SurfaceState::new(&gpu, window, surface, size, vsync, settings)?;
        Ok((gpu, state))
    }

    /// The renderer owns the device's loss callback. The callback may run on
    /// a driver thread, so leave all rebuilding to the next frame boundary.
    pub(crate) fn watch_loss(&self) -> Arc<AtomicBool> {
        let lost = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&lost);
        self.device
            .set_device_lost_callback(move |reason, message| {
                flag.store(true, Ordering::Release);
                log::warn!("engine_render: device lost ({reason:?}): {message}");
            });
        lost
    }

    /// Request a fresh adapter, device and queue on the original instance.
    /// This keeps a browser canvas on its original backend. External resources
    /// must be rebuilt on the returned device. See [`crate::Renderer::recreate_device`].
    pub async fn recreate_device(
        &self,
        surface: Option<&SurfaceState>,
        settings: &RenderSettings,
    ) -> Result<Self, RenderInitError> {
        #[cfg(target_family = "wasm")]
        if self.backend() == wgpu::Backend::Gl {
            return Err(RenderInitError::WebGlContextLost);
        }
        Self::request(self.instance.clone(), surface.map(|s| &s.surface), settings).await
    }

    /// True only for devices that granted the whole native sprite table.
    pub fn supports_sprite_arrays(&self) -> bool {
        sprite_arrays_supported(
            self.backend(),
            self.device.features(),
            &self.device.limits(),
        )
    }

    /// Backend in use (`Dx12`, `Vulkan`, `Metal`, `Gl`, `BrowserWebGpu`).
    pub fn backend(&self) -> wgpu::Backend {
        self.adapter.get_info().backend
    }

    /// Largest 2D texture edge the device accepts.
    pub fn max_texture_dimension(&self) -> u32 {
        self.device.limits().max_texture_dimension_2d
    }
}

/// Creates the `wgpu` instance.
///
/// On `wasm32` the descriptor enables `BROWSER_WEBGPU | GL` and goes through
/// `wgpu::util::new_instance_with_webgpu_detection`: some browsers expose `navigator.gpu` but
/// `requestAdapter()` resolves to `null`; with a plain `Instance::new` the instance would be
/// WebGPU-only and adapter selection would fail instead of falling back. The detection asks for
/// a real WebGPU adapter first and drops `BROWSER_WEBGPU` (leaving WebGL2) when there is none.
async fn create_instance(window: Option<&Arc<WinitWindow>>) -> wgpu::Instance {
    #[cfg(target_family = "wasm")]
    let desc = {
        let _ = window;
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::BROWSER_WEBGPU | wgpu::Backends::GL;
        desc
    };
    #[cfg(not(target_family = "wasm"))]
    let desc = {
        // Default backends (`WGPU_BACKEND` may override). The display handle lets GL/Wayland
        // present; Vulkan, Metal and DX12 ignore it.
        let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        match window {
            Some(window) => desc.with_display_handle(Box::new(Arc::clone(window))),
            None => desc,
        }
    };
    wgpu::util::new_instance_with_webgpu_detection(desc).await
}

async fn request_adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'static>>,
    settings: &RenderSettings,
) -> Result<wgpu::Adapter, RenderInitError> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: settings.power_preference,
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        })
        .await
        .map_err(|e| RenderInitError::NoAdapter(e.to_string()))?;
    let info = adapter.get_info();
    log::info!(
        "engine_render adapter: {} ({:?}, {:?})",
        info.name,
        info.backend,
        info.device_type
    );
    Ok(adapter)
}

/// Negotiate with the selected adapter after browser WebGPU detection and fallback.
fn required_limits(backend: wgpu::Backend, available: wgpu::Limits) -> wgpu::Limits {
    match backend {
        wgpu::Backend::BrowserWebGpu => available,
        wgpu::Backend::Gl => wgpu::Limits::downlevel_webgl2_defaults().using_resolution(available),
        _ => wgpu::Limits::downlevel_defaults().using_resolution(available),
    }
}

/// A batching threshold, never an image limit. Larger sets use texture runs.
pub(crate) const SPRITE_ARRAY_SIZE: u16 = 256;

fn array_features() -> wgpu::Features {
    wgpu::Features::TEXTURE_BINDING_ARRAY
        | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING
}

fn sprite_arrays_supported(
    backend: wgpu::Backend,
    features: wgpu::Features,
    limits: &wgpu::Limits,
) -> bool {
    !cfg!(target_family = "wasm")
        && matches!(
            backend,
            wgpu::Backend::Vulkan | wgpu::Backend::Dx12 | wgpu::Backend::Metal
        )
        && features.contains(array_features())
        && limits.max_binding_array_elements_per_shader_stage >= u32::from(SPRITE_ARRAY_SIZE)
}

async fn request_device(
    adapter: &wgpu::Adapter,
    arrays: bool,
) -> Result<(wgpu::Device, wgpu::Queue), RenderInitError> {
    let backend = adapter.get_info().backend;
    let mut limits = required_limits(backend, adapter.limits());
    let mut features = wgpu::Features::empty();
    if cfg!(feature = "profiling") && backend != wgpu::Backend::Gl {
        features |= adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
    }
    if arrays {
        features |= array_features();
        limits.max_binding_array_elements_per_shader_stage = u32::from(SPRITE_ARRAY_SIZE);
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("engine_render_device"),
            required_features: features,
            required_limits: limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|e| RenderInitError::RequestDevice(e.to_string()))?;

    // Release builds log GPU validation errors instead of panicking (debug builds keep the
    // default panic so mistakes surface immediately).
    if !cfg!(debug_assertions) {
        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
            log::error!("engine_render GPU error: {e}");
        }));
    }
    Ok((device, queue))
}

/// Picks the swapchain format: an 8-bit `Bgra8`/`Rgba8` format whose sRGB-ness matches
/// `prefer_srgb` if offered, else the other 8-bit variant, else the first supported format.
pub fn choose_surface_format(
    formats: &[wgpu::TextureFormat],
    prefer_srgb: bool,
) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as F;
    let linear = [F::Bgra8Unorm, F::Rgba8Unorm];
    let srgb = [F::Bgra8UnormSrgb, F::Rgba8UnormSrgb];
    let (first, second) = if prefer_srgb {
        (srgb, linear)
    } else {
        (linear, srgb)
    };
    first
        .iter()
        .chain(second.iter())
        .copied()
        .find(|f| formats.contains(f))
        .or_else(|| formats.first().copied())
}

/// The window surface plus its configuration. Handles resize and surface loss.
#[derive(Debug)]
pub struct SurfaceState {
    window: Arc<WinitWindow>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    needs_reconfigure: bool,
}

impl SurfaceState {
    fn new(
        gpu: &GpuContext,
        window: Arc<WinitWindow>,
        surface: wgpu::Surface<'static>,
        size: UVec2,
        vsync: bool,
        settings: &RenderSettings,
    ) -> Result<Self, RenderInitError> {
        let max = gpu.max_texture_dimension().max(1);
        let size = size.clamp(UVec2::ONE, UVec2::splat(max));
        let mut config = surface
            .get_default_config(&gpu.adapter, size.x, size.y)
            .ok_or(RenderInitError::SurfaceUnsupported)?;
        let caps = surface.get_capabilities(&gpu.adapter);
        if let Some(format) = choose_surface_format(&caps.formats, settings.prefer_srgb_surface) {
            config.format = format;
        }
        config.present_mode = if vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            config.alpha_mode = wgpu::CompositeAlphaMode::Opaque;
        }
        surface.configure(&gpu.device, &config);
        log::info!(
            "engine_render surface: {:?} {}x{} ({:?})",
            config.format,
            config.width,
            config.height,
            config.present_mode
        );
        Ok(Self {
            window,
            surface,
            config,
            needs_reconfigure: false,
        })
    }

    /// Reuse the existing window/canvas, checking the replacement adapter
    /// before configuring it. Never present with a stale format or alpha mode.
    pub(crate) fn rebind(&mut self, gpu: &GpuContext) -> Result<(), RenderInitError> {
        let caps = self.surface.get_capabilities(&gpu.adapter);
        if !caps.formats.contains(&self.config.format)
            || !caps.alpha_modes.contains(&self.config.alpha_mode)
            || self.size().max_element() > gpu.max_texture_dimension()
        {
            return Err(RenderInitError::SurfaceUnsupported);
        }
        self.surface.configure(&gpu.device, &self.config);
        self.needs_reconfigure = false;
        Ok(())
    }

    /// Swapchain format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Whether the swapchain format is sRGB (the composite must pre-linearise).
    pub fn is_srgb(&self) -> bool {
        self.config.format.is_srgb()
    }

    /// Configured size in physical pixels.
    pub fn size(&self) -> UVec2 {
        UVec2::new(self.config.width, self.config.height)
    }

    /// Reconfigures for a new physical size (clamped to `1..=max_texture_dimension`).
    /// Returns `true` when the configuration changed.
    pub fn resize(&mut self, gpu: &GpuContext, size: UVec2) -> bool {
        let max = gpu.max_texture_dimension().max(1);
        let size = size.clamp(UVec2::ONE, UVec2::splat(max));
        if size == self.size() && !self.needs_reconfigure {
            return false;
        }
        self.config.width = size.x;
        self.config.height = size.y;
        self.surface.configure(&gpu.device, &self.config);
        self.needs_reconfigure = false;
        true
    }

    /// Acquires the next swapchain texture, or `None` when this frame must be skipped.
    ///
    /// `Outdated` reconfigures, `Lost` recreates the surface from the window, `Suboptimal`
    /// is presented and reconfigured on the next frame, `Timeout` / `Occluded` skip.
    pub fn acquire(&mut self, gpu: &GpuContext) -> Option<wgpu::SurfaceTexture> {
        if self.needs_reconfigure {
            self.surface.configure(&gpu.device, &self.config);
            self.needs_reconfigure = false;
        }
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => Some(frame),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                self.needs_reconfigure = true;
                Some(frame)
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&gpu.device, &self.config);
                None
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                self.recreate(gpu);
                None
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => None,
            other => {
                log::warn!("engine_render: surface acquire skipped ({other:?})");
                None
            }
        }
    }

    fn recreate(&mut self, gpu: &GpuContext) {
        match gpu.instance.create_surface(Arc::clone(&self.window)) {
            Ok(surface) => {
                log::warn!("engine_render: surface lost, recreated");
                surface.configure(&gpu.device, &self.config);
                self.surface = surface;
            }
            Err(e) => log::error!("engine_render: surface lost and recreation failed: {e}"),
        }
    }
}

/// Render-target support on the actual device used to create the renderer.
#[cfg(feature = "mesh3d")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Msaa4Support {
    /// Four samples with hardware resolve to a single-sampled RGBA8 texture.
    pub color_resolve: bool,
    /// Four samples on the render-only Depth24Plus attachment.
    pub depth: bool,
}

/// Use exactly the format feature set wgpu validates on this device. The adapter
/// can support more than an embedded device such as Studio's requested.
#[cfg(feature = "mesh3d")]
pub fn msaa4_support(adapter: &wgpu::Adapter, device: &wgpu::Device) -> Msaa4Support {
    let features = device.features();
    let use_adapter = features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
        || !adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::WEBGPU_TEXTURE_FORMAT_SUPPORT);
    let format = |f: wgpu::TextureFormat| {
        if use_adapter {
            adapter.get_texture_format_features(f)
        } else {
            f.guaranteed_format_features(features)
        }
    };
    Msaa4Support::from_formats(
        format(crate::post::PostTarget::FORMAT),
        format(crate::mesh3d::NATIVE_DEPTH_FORMAT),
    )
}

#[cfg(feature = "mesh3d")]
impl Msaa4Support {
    pub(crate) fn from_formats(
        color: wgpu::TextureFormatFeatures,
        depth: wgpu::TextureFormatFeatures,
    ) -> Self {
        use wgpu::{TextureFormatFeatureFlags as Flags, TextureUsages as Usage};
        let multisample = |f: wgpu::TextureFormatFeatures| {
            f.allowed_usages.contains(Usage::RENDER_ATTACHMENT)
                && f.flags.contains(Flags::MULTISAMPLE_X4)
        };
        Self {
            color_resolve: multisample(color) && color.flags.contains(Flags::MULTISAMPLE_RESOLVE),
            depth: multisample(depth),
        }
    }

    /// First missing capability, in the same order for every client.
    pub fn fallback_reason(self) -> Option<&'static str> {
        if !self.color_resolve {
            Some("msaa4_color_unsupported")
        } else if !self.depth {
            Some("msaa4_depth_unsupported")
        } else {
            None
        }
    }
}

/// Nominal bytes of a single-mip texture, without driver padding.
#[cfg(feature = "mesh3d")]
pub(crate) fn texture_bytes(texture: &wgpu::Texture) -> u64 {
    texture
        .format()
        .theoretical_memory_footprint(texture.size())
        * u64::from(texture.sample_count())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::TextureFormat as F;

    #[test]
    fn webgpu_negotiates_adapter_limits_and_webgl_keeps_the_fallback_floor() {
        let available = wgpu::Limits {
            max_storage_buffers_per_shader_stage: 12,
            max_compute_workgroup_size_x: 512,
            max_texture_dimension_2d: 8192,
            ..wgpu::Limits::default()
        };
        assert_eq!(
            required_limits(wgpu::Backend::BrowserWebGpu, available.clone()),
            available
        );
        let gl = required_limits(wgpu::Backend::Gl, available);
        assert_eq!(gl.max_compute_workgroup_size_x, 0);
        assert_eq!(gl.max_storage_buffers_per_shader_stage, 0);
        assert_eq!(gl.max_texture_dimension_2d, 8192);
    }

    #[test]
    fn sprite_arrays_require_native_non_uniform_indexing_and_a_full_table() {
        use wgpu::Backend::{BrowserWebGpu, Gl, Vulkan};
        let mut limits = wgpu::Limits::default();
        let features = array_features();
        assert!(!sprite_arrays_supported(Vulkan, features, &limits));
        limits.max_binding_array_elements_per_shader_stage = u32::from(SPRITE_ARRAY_SIZE);
        assert!(!sprite_arrays_supported(Gl, features, &limits));
        assert!(!sprite_arrays_supported(BrowserWebGpu, features, &limits));
        assert!(!sprite_arrays_supported(
            Vulkan,
            wgpu::Features::TEXTURE_BINDING_ARRAY,
            &limits
        ));
        assert_eq!(
            sprite_arrays_supported(Vulkan, features, &limits),
            !cfg!(target_family = "wasm")
        );
    }

    #[test]
    fn surface_format_prefers_matching_8bit_variant() {
        let native = [F::Bgra8UnormSrgb, F::Bgra8Unorm, F::Rgba16Float];
        assert_eq!(choose_surface_format(&native, false), Some(F::Bgra8Unorm));
        assert_eq!(
            choose_surface_format(&native, true),
            Some(F::Bgra8UnormSrgb)
        );
        let webgl = [F::Rgba8UnormSrgb, F::Rgba8Unorm];
        assert_eq!(choose_surface_format(&webgl, false), Some(F::Rgba8Unorm));
        let only_srgb = [F::Rgba8UnormSrgb];
        assert_eq!(
            choose_surface_format(&only_srgb, false),
            Some(F::Rgba8UnormSrgb)
        );
        assert_eq!(
            choose_surface_format(&[F::Rgb10a2Unorm], false),
            Some(F::Rgb10a2Unorm)
        );
        assert_eq!(choose_surface_format(&[], false), None);
    }
}
