//! Route B. Only the final, single-sampled colour image is ever sampled. Native
//! depth and multisampled colour are transient render attachments (ADR-0010 §4.3).

use engine_assets::AssetServer;
use engine_core::Color;
use engine_mesh::RenderResolution3d;
use glam::UVec2;

use super::{
    ExtractedScene3d, GpuContext, Mesh3dFrameStats, Mesh3dState,
    screen::{Draw, ScreenPass},
};
use crate::{math::ViewportLayout, post::PostTarget};

use super::NATIVE_DEPTH_FORMAT;
use crate::gpu::Msaa4Support;

/// The native route cannot be drawn. The external target has not been touched.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NativeTargetError {
    /// Stable diagnostic such as `native_target_too_large`.
    pub code: &'static str,
    /// Physical output dimensions, before applying the scale.
    pub output: UVec2,
    /// The requested camera settings are retained, even on failure.
    pub resolution: RenderResolution3d,
    /// The device limit used for both the output and scaled intermediate.
    pub max_edge: u32,
    /// How the caller can retry the frame.
    pub hint: &'static str,
}

impl std::fmt::Display for NativeTargetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} at camera.resolution: {:?}, output {:?}, maximum edge {}. {}",
            self.code, self.resolution, self.output, self.max_edge, self.hint
        )
    }
}
impl std::error::Error for NativeTargetError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TargetKey {
    size: UVec2,
    samples: u32,
    scaled: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Plan {
    output: UVec2,
    destination: [u32; 4],
    source: [u32; 4],
    target: TargetKey,
    requested_scale: f32,
    requested_samples: u32,
    support: Msaa4Support,
}

impl Plan {
    /// Validate before any render-target allocation. A smaller window may make a
    /// previously refused scale usable again. Never alter the camera to achieve it.
    pub(crate) fn new(
        layout: &ViewportLayout,
        resolution: RenderResolution3d,
        max_edge: u32,
        support: Msaa4Support,
    ) -> Result<Self, NativeTargetError> {
        let output = layout.surface_size;
        let refuse = |code, hint| NativeTargetError {
            code,
            output,
            resolution,
            max_edge,
            hint,
        };
        let RenderResolution3d::Native { scale_factor, .. } = resolution else {
            return Err(refuse(
                "native_camera_required",
                "Choose a native-resolution camera.",
            ));
        };
        if !(0.25..=2.0).contains(&scale_factor) {
            return Err(refuse(
                "native_scale_invalid",
                "Set scale_factor to a finite number in [0.25, 2].",
            ));
        }
        let msaa_samples = resolution
            .checked_msaa_samples()
            .ok_or_else(|| refuse("msaa_samples_invalid", "Set msaa_samples to 1 or 4."))?;
        if output.min_element() == 0 || output.max_element() > max_edge {
            return Err(refuse(
                "native_output_invalid",
                "Use nonzero output dimensions within the device limit.",
            ));
        }
        let edge = |n: u32| {
            let px = (f64::from(n) * f64::from(scale_factor)).round().max(1.0);
            if px > f64::from(max_edge) {
                return Err(refuse(
                    "native_target_too_large",
                    "Reduce the output size or camera scale_factor.",
                ));
            }
            // The finite, rounded whole pixel count lies in 1..=max_edge (u32).
            Ok(px as u32)
        };
        let size = UVec2::new(edge(output.x)?, edge(output.y)?);
        let samples = if support.fallback_reason().is_some() {
            1
        } else {
            msaa_samples
        };
        let destination = layout.visible_scissor().unwrap_or_default();
        let source = scaled_aperture(destination, output, size).ok_or_else(|| {
            refuse(
                "native_aperture_invalid",
                "Recompute the camera viewport within the current output.",
            )
        })?;
        Ok(Self {
            output,
            destination,
            source,
            target: TargetKey {
                size,
                samples,
                scaled: size != output,
            },
            requested_scale: scale_factor,
            requested_samples: msaa_samples,
            support,
        })
    }
}

/// Round the two aperture edges, not its origin and extent independently. A single
/// visible physical pixel always has at least one texel to sample at quarter scale.
fn scaled_aperture(rect: [u32; 4], output: UVec2, size: UVec2) -> Option<[u32; 4]> {
    let [x, y, w, h] = rect;
    if w == 0 || h == 0 {
        return Some([0; 4]);
    }
    let axis = |start: u32, length: u32, original: u32, scaled: u32| {
        let edge = |v: u32| {
            let numerator = u64::from(v)
                .checked_mul(u64::from(scaled))?
                .checked_add(u64::from(original / 2))?;
            u32::try_from(numerator.checked_div(u64::from(original))?).ok()
        };
        let lo = edge(start)?.min(scaled.checked_sub(1)?);
        let hi = edge(start.checked_add(length)?)?.clamp(lo + 1, scaled);
        Some((lo, hi - lo))
    };
    let (left, width) = axis(x, w, output.x, size.x)?;
    let (top, height) = axis(y, h, output.y, size.y)?;
    Some([left, top, width, height])
}

struct Targets {
    key: TargetKey,
    depth: wgpu::TextureView,
    msaa: Option<wgpu::TextureView>,
    scaled: Option<(wgpu::TextureView, wgpu::BindGroup)>,
}

fn attachment(
    size: UVec2,
    samples: u32,
    format: wgpu::TextureFormat,
    label: &'static str,
) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format,
        // Texture binding on an MSAA attachment can panic in glow on WebGL2.
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    }
}

impl Targets {
    fn new(device: &wgpu::Device, key: TargetKey, resample: Option<&ScreenPass>) -> Self {
        let texture = |desc: wgpu::TextureDescriptor<'_>| {
            device
                .create_texture(&desc)
                .create_view(&Default::default())
        };
        let depth = texture(attachment(
            key.size,
            key.samples,
            NATIVE_DEPTH_FORMAT,
            "mesh3d_native_depth",
        ));
        let msaa = (key.samples > 1).then(|| {
            texture(attachment(
                key.size,
                key.samples,
                PostTarget::FORMAT,
                "mesh3d_native_msaa",
            ))
        });
        let scaled = resample.map(|pass| {
            // This view is always single-sampled. At 4x it receives the colour resolve.
            let mut desc = attachment(key.size, 1, PostTarget::FORMAT, "mesh3d_native_scaled");
            desc.usage |= wgpu::TextureUsages::TEXTURE_BINDING;
            let view = texture(desc);
            let group = pass.bind(device, Some(&view));
            (view, group)
        });
        Self {
            key,
            depth,
            msaa,
            scaled,
        }
    }
}

#[derive(Clone, Copy)]
struct Frame {
    plan: Plan,
    bars: Color,
    background: bool,
}

#[derive(Default)]
pub(super) struct NativeState {
    targets: Option<Targets>,
    frame: Option<Frame>,
    backgrounds: [Option<(ScreenPass, wgpu::BindGroup)>; 2],
    resample: Option<ScreenPass>,
}

impl NativeState {
    pub(super) fn target_bytes(&self) -> u64 {
        self.targets.as_ref().map_or(0, |t| {
            [
                Some(&t.depth),
                t.msaa.as_ref(),
                t.scaled.as_ref().map(|(view, _)| view),
            ]
            .into_iter()
            .flatten()
            .map(|view| crate::gpu::texture_bytes(view.texture()))
            .sum()
        })
    }

    pub(super) fn release_targets(&mut self) {
        self.targets = None;
        self.frame = None;
    }

    pub(super) fn prepare(
        &mut self,
        gpu: &GpuContext,
        plan: Plan,
        viewport_clear: Color,
        camera_clear: Color,
    ) -> Mesh3dFrameStats {
        let key = plan.target;
        let rebuilt = self.targets.as_ref().is_none_or(|t| t.key != key);
        if rebuilt {
            // Drop our references to the previous colour/depth set before
            // allocating its replacement. In-flight frames can still hold
            // resources until the backend completes their work.
            self.release_targets();
        }
        let resample = if key.scaled {
            let pass = self
                .resample
                .get_or_insert_with(|| ScreenPass::new(&gpu.device, Draw::Resample));
            // A viewport is bounded by the device texture dimension, within f32's exact
            // integer range on every supported graphics backend.
            pass.prepare(&gpu.queue, plan.source.map(|px| px as f32));
            Some(&*pass)
        } else {
            None
        };
        if rebuilt {
            self.targets = Some(Targets::new(&gpu.device, key, resample));
        }
        let bars = Color::rgb(viewport_clear.r, viewport_clear.g, viewport_clear.b);
        let has_bars = plan.destination != [0, 0, plan.output.x, plan.output.y];
        let visible = plan.destination[2] != 0;
        let background = visible && !key.scaled && has_bars && camera_clear != bars;
        if background {
            let (pass, _) =
                self.backgrounds[usize::from(key.samples == 4)].get_or_insert_with(|| {
                    let pass = ScreenPass::new(
                        &gpu.device,
                        Draw::Background {
                            samples: key.samples,
                        },
                    );
                    let group = pass.bind(&gpu.device, None);
                    (pass, group)
                });
            let Color { r, g, b, a } = camera_clear;
            pass.prepare(&gpu.queue, [r, g, b, a]);
        }
        self.frame = Some(Frame {
            plan,
            bars,
            background,
        });
        Mesh3dFrameStats {
            native_size: key.size,
            msaa_samples: key.samples,
            native_targets_rebuilt: rebuilt,
            native_resampled: visible && key.scaled,
            requested_scale: plan.requested_scale,
            requested_samples: plan.requested_samples,
            msaa4_support: plan.support,
            msaa_fallback: (key.samples != plan.requested_samples)
                .then(|| plan.support.fallback_reason())
                .flatten(),
            native_aux_draws: u32::from(visible && (key.scaled || background)),
            ..Default::default()
        }
    }
}

fn set_aperture(pass: &mut wgpu::RenderPass<'_>, rect: [u32; 4]) {
    // All four values are physical pixels within the validated attachment size.
    let [x, y, w, h] = rect.map(|px| px as f32);
    pass.set_viewport(x, y, w, h, 0.0, 1.0);
    pass.set_scissor_rect(rect[0], rect[1], rect[2], rect[3]);
}

fn colour_attachment<'a>(
    resolved: &'a wgpu::TextureView,
    msaa: Option<&'a wgpu::TextureView>,
    clear: Color,
) -> wgpu::RenderPassColorAttachment<'a> {
    wgpu::RenderPassColorAttachment {
        view: msaa.unwrap_or(resolved),
        depth_slice: None,
        resolve_target: msaa.map(|_| resolved),
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color {
                r: f64::from(clear.r),
                g: f64::from(clear.g),
                b: f64::from(clear.b),
                a: f64::from(clear.a),
            }),
            store: if msaa.is_some() {
                wgpu::StoreOp::Discard
            } else {
                wgpu::StoreOp::Store
            },
        },
    }
}

impl Mesh3dState {
    /// Prepare the already validated camera plan for this frame.
    pub(crate) fn prepare_native(
        &mut self,
        gpu: &GpuContext,
        extracted: &ExtractedScene3d,
        plan: Plan,
        viewport_clear: Color,
        assets: &AssetServer,
    ) -> Mesh3dFrameStats {
        let [_, _, w, h] = plan.destination;
        self.prepare_frame(
            gpu,
            extracted,
            UVec2::new(w, h),
            viewport_clear,
            assets,
            Some(plan),
        )
    }

    /// Render single-sampled shadows, then opaque, sky and blended draws for Route B.
    /// At 1:1 resolution the colour attachment or its resolve target is `target`
    /// itself. Other scales add a single filtered draw into `target`.
    pub fn encode_native(&self, encoder: &mut wgpu::CommandEncoder, target: &PostTarget) -> u32 {
        let (Some(frame), Some(targets)) = (self.native.frame, &self.native.targets) else {
            return 0;
        };
        let plan = frame.plan;
        let mut draws = 0;
        let visible = plan.destination[2] > 0 && target.size() == plan.output;
        if target.size() != plan.output {
            log::error!(
                "mesh3d.native_target: expected {:?}, got {:?}. Prepare again after resizing the post target.",
                plan.output,
                target.size()
            );
        }
        if visible {
            draws += self.encode_shadows(encoder);
            let resolved = targets
                .scaled
                .as_ref()
                .map_or(target.view(), |(view, _)| view);
            // Direct rendering clears the entire output (including every bar) on every
            // frame. A different camera colour is drawn only inside the aperture.
            let clear = if frame.background {
                frame.bars
            } else {
                self.clear_color
            };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("opaque_3d_native_pass"),
                color_attachments: &[Some(colour_attachment(
                    resolved,
                    targets.msaa.as_ref(),
                    clear,
                ))],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            set_aperture(&mut pass, plan.source);
            if frame.background
                && let Some((fill, binding)) =
                    &self.native.backgrounds[usize::from(plan.target.samples == 4)]
            {
                fill.draw(&mut pass, binding);
                draws += 1;
            }
            draws += self.encode_world(&mut pass);
            // The GLES backend resolves MSAA via a framebuffer blit at pass end.
            // Its last draw scissor also clips that blit. Resolve the cleared bars
            // along with the aperture so a resized WebGL2 target cannot show stale pixels.
            if targets.msaa.is_some()
                && plan.source != [0, 0, plan.target.size.x, plan.target.size.y]
            {
                pass.set_scissor_rect(0, 0, plan.target.size.x, plan.target.size.y);
            }
        }
        if !visible || targets.scaled.is_some() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mesh3d_native_output"),
                color_attachments: &[Some(colour_attachment(target.view(), None, frame.bars))],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if visible
                && let (Some(resample), Some((_, group))) = (&self.native.resample, &targets.scaled)
            {
                set_aperture(&mut pass, plan.destination);
                resample.draw(&mut pass, group);
                draws += 1;
            }
        }
        draws
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::IVec2;

    const SUPPORT: Msaa4Support = Msaa4Support {
        color_resolve: true,
        depth: true,
    };

    fn layout() -> ViewportLayout {
        ViewportLayout {
            surface_size: UVec2::new(1001, 801),
            logical_size: UVec2::new(320, 180),
            scale: 3,
            scene_density: 1,
            dst_origin: IVec2::new(20, 130),
            dst_size: UVec2::new(960, 540),
        }
    }

    fn native(scale_factor: f32, msaa_samples: u32) -> RenderResolution3d {
        RenderResolution3d::Native {
            scale_factor,
            msaa_samples,
        }
    }

    #[test]
    fn native_camera_scale_and_samples_are_resolved_independently_each_frame() {
        let view = layout();
        for (request, size, samples) in [
            (native(1.0, 1), view.surface_size, 1),
            (native(0.5, 4), UVec2::new(501, 401), 4),
            (native(2.0, 4), view.surface_size * 2, 4),
        ] {
            let plan = Plan::new(&view, request, 4096, SUPPORT).unwrap();
            assert_eq!(plan.target.size, size);
            assert_eq!(plan.target.samples, samples);
            assert_eq!(plan.target.scaled, size != view.surface_size);
            assert_eq!(plan.destination, [20, 130, 960, 540]);
        }
        for (color_resolve, depth, reason) in [
            (false, true, "msaa4_color_unsupported"),
            (true, false, "msaa4_depth_unsupported"),
            (false, false, "msaa4_color_unsupported"),
        ] {
            let support = Msaa4Support {
                color_resolve,
                depth,
            };
            let plan = Plan::new(&view, native(0.5, 4), 4096, support).unwrap();
            assert_eq!(plan.target.samples, 1);
            assert_eq!(plan.requested_samples, 4);
            assert_eq!(plan.support.fallback_reason(), Some(reason));
            assert_eq!(plan.target.size, UVec2::new(501, 401));
            // Fallback applies only to a valid four-sample request.
            let single = Plan::new(&view, native(0.5, 1), 4096, support).unwrap();
            assert_eq!((single.requested_samples, single.target.samples), (1, 1));
            let invalid = native(0.5, 8);
            let err = Plan::new(&view, invalid, 4096, support).unwrap_err();
            assert_eq!(err.code, "msaa_samples_invalid");
            assert_eq!(err.resolution, invalid);
        }
    }

    #[test]
    fn native_target_refuses_invalid_inputs_before_allocating_or_converting() {
        let mut view = layout();
        for (request, code) in [
            (
                RenderResolution3d::PixelArtSceneTarget,
                "native_camera_required",
            ),
            (native(0.0, 1), "native_scale_invalid"),
            (native(2.01, 1), "native_scale_invalid"),
            (native(f32::NAN, 1), "native_scale_invalid"),
            (native(f32::INFINITY, 1), "native_scale_invalid"),
            (native(0.0, 2), "native_scale_invalid"),
            (native(1.0, 0), "msaa_samples_invalid"),
            (native(1.0, 2), "msaa_samples_invalid"),
            (native(1.0, 8), "msaa_samples_invalid"),
            (native(1.0, u32::MAX), "msaa_samples_invalid"),
            (native(2.0, 4), "native_target_too_large"),
        ] {
            let err = Plan::new(&view, request, 1024, SUPPORT).unwrap_err();
            assert_eq!(err.code, code);
            assert_eq!(err.output, view.surface_size);
        }
        view.surface_size.y = 0;
        assert_eq!(
            Plan::new(&view, native(1.0, 4), 4096, SUPPORT)
                .unwrap_err()
                .code,
            "native_output_invalid"
        );
        view.surface_size = UVec2::splat(u32::MAX);
        assert_eq!(
            Plan::new(&view, native(0.25, 1), 4096, SUPPORT)
                .unwrap_err()
                .code,
            "native_output_invalid"
        );
        assert_eq!(
            Plan::new(&view, native(2.0, 1), u32::MAX, SUPPORT)
                .unwrap_err()
                .code,
            "native_target_too_large"
        );
    }

    #[test]
    fn native_scaled_aperture_uses_rounded_clipped_edges_and_preserves_one_pixel() {
        let mut view = layout();
        let plan = Plan::new(&view, native(0.5, 4), 4096, SUPPORT).unwrap();
        assert_eq!(plan.source, [10, 65, 480, 270]);
        view.dst_origin = IVec2::new(-32, -32);
        view.dst_size = UVec2::splat(2048);
        let crop = Plan::new(&view, native(0.5, 4), 4096, SUPPORT).unwrap();
        assert_eq!(crop.source, [0, 0, 501, 401]);
        assert_eq!(crop.destination, [0, 0, 1001, 801]);
        view.dst_origin = IVec2::new(1000, 800);
        let last = Plan::new(&view, native(0.25, 1), 4096, SUPPORT).unwrap();
        assert_eq!(last.source, [249, 199, 1, 1]);
        view.dst_origin = IVec2::new(1001, 801);
        assert_eq!(
            Plan::new(&view, native(2.0, 1), 4096, SUPPORT)
                .unwrap()
                .source,
            [0; 4]
        );
        let max = UVec2::splat(u32::MAX);
        assert_eq!(
            scaled_aperture([0, 0, max.x, max.y], max, max),
            Some([0, 0, max.x, max.y])
        );
        assert_eq!(scaled_aperture([max.x, max.y, 1, 1], max, max), None);
    }

    #[test]
    fn native_msaa_requires_both_formats_and_a_colour_resolve() {
        use wgpu::{TextureFormatFeatureFlags as Flags, TextureUsages as Usage};
        let format = |flags| wgpu::TextureFormatFeatures {
            allowed_usages: Usage::RENDER_ATTACHMENT | Usage::TEXTURE_BINDING,
            flags,
        };
        let colour = Flags::MULTISAMPLE_X4 | Flags::MULTISAMPLE_RESOLVE | Flags::FILTERABLE;
        let depth = Flags::MULTISAMPLE_X4;
        assert_eq!(
            Msaa4Support::from_formats(format(colour), format(depth)),
            SUPPORT
        );
        for (rgba, z) in [
            (colour - Flags::MULTISAMPLE_X4, depth),
            (colour - Flags::MULTISAMPLE_RESOLVE, depth),
            (colour, Flags::empty()),
        ] {
            assert!(
                Msaa4Support::from_formats(format(rgba), format(z))
                    .fallback_reason()
                    .is_some()
            );
        }
        let sampled_only = |flags| wgpu::TextureFormatFeatures {
            allowed_usages: Usage::TEXTURE_BINDING,
            flags,
        };
        assert!(!Msaa4Support::from_formats(sampled_only(colour), format(depth)).color_resolve);
        assert!(!Msaa4Support::from_formats(format(colour), sampled_only(depth)).depth);
        for fmt in [NATIVE_DEPTH_FORMAT, PostTarget::FORMAT] {
            let desc = attachment(UVec2::new(1920, 1080), 4, fmt, "test");
            assert_eq!(desc.sample_count, 4);
            assert_eq!(desc.usage, Usage::RENDER_ATTACHMENT);
        }
    }
}
