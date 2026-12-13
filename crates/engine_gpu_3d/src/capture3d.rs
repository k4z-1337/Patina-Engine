//! Offscreen 3D clean game capture (`ADR-0011` §3.4 `S1`–`S2`) and `+100 km`-exact `f64`
//! GPU depth + object-ID pixel pin unprojection (`ADR-0011` §3.4 `S4`, `AGENTS.md` Hard Rule #4
//! Read Parity; `#![forbid(unsafe_code)]`, pointer-width clean).

#[cfg(not(target_family = "wasm"))]
use engine_gpu::CapturedImageRgba8;
use engine_gpu::{
    CaptureFrameTag, CaptureRing, ClearColor, GpuDevice, GpuError, TextureDesc, TextureFormat,
    TextureHandle, TextureUsage,
};
use serde::{Deserialize, Serialize};

pub use crate::bridge25d::HybridPin2p5d;
use crate::camera3d::{Camera3d, ProjectionMode3d};
use crate::debris3d::{
    DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d, DebrisMaterialEntry3d,
};
use crate::renderer3d::{
    DebugView3d, ExternalTarget3d, Frame3dStats, Renderer3d, Scene3d, TargetLoadOp3d,
};
use crate::selection3d::{GpuObjectPick3d, decode_object_id_rgba8};

/// `ADR-0011` §3.4 `S1` capture policy for [`Renderer3d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureMode3d {
    /// `ADR-0011` `S1` default: captures the full tonemapped game frame (`Forward+`, `Bloom`,
    /// `Tonemap`, `LUT`, `DoF`, `FXAA`) while suppressing Studio selection silhouette outlines
    /// (`Scene3d::selection.enabled = false`), `DebugLines3d` gizmos/wireframes, and diagnostic
    /// `DebugView3d` modes (`DebugView3d::Lit` enforced) without mutating the caller's `&Scene3d`.
    #[default]
    CleanTonemapped,
    /// Captures the frame verbatim including active `SelectionOutline3dSettings`, `DebugLines3d`
    /// gizmos/wireframes, and any diagnostic `DebugView3d` mode.
    WithDebugAndSelection,
}

/// Decoded 3D viewport pixel pin sample (`ADR-0011` §3.4 `S4`, `+100 km`-exact `f64`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PinSample3d {
    /// Sampled viewport pixel `[x, y]` (`(0, 0)` = top-left).
    pub pixel_px: [u32; 2],
    /// `true` when geometry wrote depth at `[x, y]`; `false` when `[x, y]` hit sky/background.
    pub hit_geometry: bool,
    /// Decoded object, instanced-batch instance, or destruction debris chunk at `[x, y]`.
    pub picked_object: Option<GpuObjectPick3d>,
    /// WebGPU `[0.0, 1.0]` NDC depth (`1.0` on sky/background).
    pub ndc_depth: f64,
    /// `+100 km`-exact `f64` world-space coordinate `[x_m, y_m, z_m]` unprojected from
    /// `(x + 0.5, y + 0.5, ndc_depth)` (on sky/background, lies on the far clip plane).
    pub world_pos_m: [f64; 3],
}

/// Packs a `[0.0, 1.0]` WebGPU NDC depth + `hit_geometry` flag into the 24-bit fixed-point
/// `Rgba8Unorm` layout written by `fs_object_id_and_depth` (`[b0, b1, b2, if hit { 255 } else { 0 }]`).
#[must_use]
pub fn encode_depth_u24_rgba8(ndc_depth: f64, hit_geometry: bool) -> [u8; 4] {
    if !hit_geometry {
        return [255, 255, 255, 0];
    }
    let clean = if ndc_depth.is_finite() {
        ndc_depth.clamp(0.0, 1.0)
    } else {
        1.0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let u24 = (clean * 16_777_215.0 + 0.5)
        .floor()
        .clamp(0.0, 16_777_215.0) as u32;
    [
        u8::try_from(u24 & 0xff).unwrap_or(255),
        u8::try_from((u24 >> 8) & 0xff).unwrap_or(255),
        u8::try_from((u24 >> 16) & 0xff).unwrap_or(255),
        255,
    ]
}

/// Unpacks a 24-bit fixed-point `Rgba8Unorm` texel written by `fs_object_id_and_depth` into
/// `(ndc_depth_in_0_1, hit_geometry)` (`5.96e-8` depth resolution).
#[must_use]
pub fn decode_depth_u24_rgba8(px: [u8; 4]) -> (f64, bool) {
    if px[3] < 128 {
        return (1.0, false);
    }
    let u24 = u32::from(px[0]) | (u32::from(px[1]) << 8) | (u32::from(px[2]) << 16);
    (f64::from(u24) / 16_777_215.0, true)
}

/// Pure-CPU `+100 km`-exact `f64` 3D pixel unprojection (`ADR-0011` §3.4 `S4`), inverting the exact
/// camera-relative `view_proj` matrix in double precision (`glam::DMat4`) across
/// [`ProjectionMode3d::Perspective`], [`ProjectionMode3d::Orthographic`], and
/// [`ProjectionMode3d::Oblique2p5d`] before adding `camera.position_world`.
#[must_use]
pub fn unproject_pixel_depth_3d(
    pixel_xy: [f64; 2],
    viewport_size_px: [u32; 2],
    ndc_depth: f64,
    camera: &Camera3d,
    projection: ProjectionMode3d,
) -> Option<[f64; 3]> {
    let [vw, vh] = viewport_size_px;
    if vw == 0
        || vh == 0
        || !pixel_xy[0].is_finite()
        || !pixel_xy[1].is_finite()
        || !ndc_depth.is_finite()
        || !camera.position_world.iter().all(|v| v.is_finite())
    {
        return None;
    }

    let x_ndc = (pixel_xy[0] / f64::from(vw)) * 2.0 - 1.0;
    let y_ndc = 1.0 - (pixel_xy[1] / f64::from(vh)) * 2.0;
    let z_ndc = ndc_depth.clamp(0.0, 1.0);

    let aspect_f64 = f64::from(vw) / f64::from(vh.max(1));
    let vp_d = camera.view_proj_camera_relative_f64(aspect_f64, projection);
    let det = vp_d.determinant();
    if !det.is_finite() || det.abs() <= 1.0e-18 {
        return None;
    }
    let inv_vp = vp_d.inverse();
    let clip = glam::DVec4::new(x_ndc, y_ndc, z_ndc, 1.0);
    let rel_h = inv_vp * clip;
    if !rel_h.w.is_finite() || rel_h.w.abs() <= 1.0e-15 {
        return None;
    }
    let inv_w = 1.0 / rel_h.w;
    let world = [
        camera.position_world[0] + rel_h.x * inv_w,
        camera.position_world[1] + rel_h.y * inv_w,
        camera.position_world[2] + rel_h.z * inv_w,
    ];
    world.iter().all(|v| v.is_finite()).then_some(world)
}

/// Decodes a pair of `1×1` `Rgba8Unorm` pixels `(id_rgba8, depth_rgba8)` read from
/// [`Renderer3d::render_object_id_and_depth_buffers`] into a [`PinSample3d`] (usable on both native
/// and `wasm32` [`CaptureRing`] callbacks).
#[must_use]
pub fn decode_pin_sample_rgba8_3d(
    pixel_px: [u32; 2],
    viewport_size_px: [u32; 2],
    id_rgba8: [u8; 4],
    depth_rgba8: [u8; 4],
    camera: &Camera3d,
    projection: ProjectionMode3d,
) -> Option<PinSample3d> {
    if pixel_px[0] >= viewport_size_px[0] || pixel_px[1] >= viewport_size_px[1] {
        return None;
    }
    let picked_object = decode_object_id_rgba8(id_rgba8);
    let (ndc_depth, hit_geometry) = decode_depth_u24_rgba8(depth_rgba8);
    let pixel_center = [f64::from(pixel_px[0]) + 0.5, f64::from(pixel_px[1]) + 0.5];
    let world_pos_m = unproject_pixel_depth_3d(
        pixel_center,
        viewport_size_px,
        ndc_depth,
        camera,
        projection,
    )?;
    Some(PinSample3d {
        pixel_px,
        hit_geometry,
        picked_object,
        ndc_depth,
        world_pos_m,
    })
}

fn prepare_scene_for_capture_3d(scene: &Scene3d, mode: CaptureMode3d) -> Option<Scene3d> {
    match mode {
        CaptureMode3d::WithDebugAndSelection => None,
        CaptureMode3d::CleanTonemapped => {
            if !scene.selection.enabled
                && scene.debug_lines.is_empty()
                && scene.debug_view == DebugView3d::Lit
            {
                None
            } else {
                let mut clean = scene.clone();
                clean.selection.enabled = false;
                clean.debug_lines.clear();
                clean.debug_view = DebugView3d::Lit;
                Some(clean)
            }
        }
    }
}

impl Renderer3d {
    /// Creates an offscreen `RENDER_ATTACHMENT | SAMPLED | COPY_SRC` 8-bit capture texture suitable
    /// for [`Self::capture_frame_rgba8`] or rolling [`Self::encode_and_enqueue_capture`].
    pub fn create_capture_target(
        gpu: &mut GpuDevice,
        size_px: [u32; 2],
        srgb: bool,
    ) -> Result<TextureHandle, GpuError> {
        if size_px[0] == 0 || size_px[1] == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "capture_target.size_px",
                detail: format!(
                    "3D capture target dimensions {}x{} must be non-zero",
                    size_px[0], size_px[1]
                ),
            });
        }
        gpu.create_texture(&TextureDesc {
            label: "renderer_3d_offscreen_capture_target".to_owned(),
            width: size_px[0],
            height: size_px[1],
            format: if srgb {
                TextureFormat::Rgba8UnormSrgb
            } else {
                TextureFormat::Rgba8Unorm
            },
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
    }

    /// Encodes `scene` into `output_target` under `mode` (`ADR-0011` `S1` clean-capture policy) and
    /// enqueues a non-blocking capture into `ring` (`ADR-0011` `S2`, native and `wasm32`) in a
    /// single GPU submission.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_and_enqueue_capture(
        &mut self,
        gpu: &mut GpuDevice,
        ring: &mut CaptureRing,
        output_target: TextureHandle,
        scene: &Scene3d,
        mode: CaptureMode3d,
        frame_index: u64,
        sim_tick: u64,
    ) -> Result<(Frame3dStats, bool), GpuError> {
        let format = gpu.texture_format(output_target)?;
        let (w, h) = gpu.texture_dimensions(output_target)?;
        let sanitized = prepare_scene_for_capture_3d(scene, mode);
        let active_scene = sanitized.as_ref().unwrap_or(scene);
        let mut enc = gpu.create_encoder("renderer_3d_capture_encoder");
        let stats = self.encode_to_target(
            gpu,
            &mut enc,
            active_scene,
            ExternalTarget3d {
                texture: output_target,
                format,
                target_size_px: [w, h],
                viewport_rect_px: [0, 0, w, h],
                load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
            },
        )?;
        let enqueued = ring.enqueue_capture(
            gpu,
            &mut enc,
            output_target,
            0,
            CaptureFrameTag {
                frame_index,
                sim_tick,
                origin: [0, 0],
                size: [w, h],
            },
        )?;
        gpu.try_submit(enc)?;
        Ok((stats, enqueued))
    }

    /// Encodes `scene` together with optional 3D destruction debris into `output_target` under `mode`
    /// (`ADR-0011` `S1`) and enqueues a non-blocking capture into `ring` (`ADR-0011` `S2`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_and_enqueue_capture_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        ring: &mut CaptureRing,
        output_target: TextureHandle,
        scene: &Scene3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
        mode: CaptureMode3d,
        frame_index: u64,
        sim_tick: u64,
    ) -> Result<(Frame3dStats, bool), GpuError> {
        let format = gpu.texture_format(output_target)?;
        let (w, h) = gpu.texture_dimensions(output_target)?;
        let sanitized = prepare_scene_for_capture_3d(scene, mode);
        let active_scene = sanitized.as_ref().unwrap_or(scene);
        let mut enc = gpu.create_encoder("renderer_3d_capture_debris_encoder");
        let stats = self.encode_to_target_with_debris(
            gpu,
            &mut enc,
            active_scene,
            ExternalTarget3d {
                texture: output_target,
                format,
                target_size_px: [w, h],
                viewport_rect_px: [0, 0, w, h],
                load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
            },
            pool,
            materials,
            chunks,
            budget,
        )?;
        let enqueued = ring.enqueue_capture(
            gpu,
            &mut enc,
            output_target,
            0,
            CaptureFrameTag {
                frame_index,
                sim_tick,
                origin: [0, 0],
                size: [w, h],
            },
        )?;
        gpu.try_submit(enc)?;
        Ok((stats, enqueued))
    }

    /// Renders `scene` into `output_target` under `mode` (`ADR-0011` `S1` clean-capture policy) and
    /// reads back a canonical `RGBA8` [`CapturedImageRgba8`] synchronously (native headless/MCP/CLI/tests).
    #[cfg(not(target_family = "wasm"))]
    pub fn capture_frame_rgba8(
        &mut self,
        gpu: &mut GpuDevice,
        output_target: TextureHandle,
        scene: &Scene3d,
        mode: CaptureMode3d,
    ) -> Result<(Frame3dStats, CapturedImageRgba8), GpuError> {
        let format = gpu.texture_format(output_target)?;
        let (w, h) = gpu.texture_dimensions(output_target)?;
        let sanitized = prepare_scene_for_capture_3d(scene, mode);
        let active_scene = sanitized.as_ref().unwrap_or(scene);
        let mut enc = gpu.create_encoder("renderer_3d_capture_sync_encoder");
        let stats = self.encode_to_target(
            gpu,
            &mut enc,
            active_scene,
            ExternalTarget3d {
                texture: output_target,
                format,
                target_size_px: [w, h],
                viewport_rect_px: [0, 0, w, h],
                load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
            },
        )?;
        gpu.try_submit(enc)?;
        let image = gpu.readback_rgba8_canonical(output_target, 0)?;
        Ok((stats, image))
    }

    /// Renders `scene` together with optional 3D destruction debris into `output_target` under `mode`
    /// (`ADR-0011` `S1`) and reads back a canonical `RGBA8` [`CapturedImageRgba8`] synchronously
    /// (native only).
    #[cfg(not(target_family = "wasm"))]
    #[allow(clippy::too_many_arguments)]
    pub fn capture_frame_rgba8_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        output_target: TextureHandle,
        scene: &Scene3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
        mode: CaptureMode3d,
    ) -> Result<(Frame3dStats, CapturedImageRgba8), GpuError> {
        let format = gpu.texture_format(output_target)?;
        let (w, h) = gpu.texture_dimensions(output_target)?;
        let sanitized = prepare_scene_for_capture_3d(scene, mode);
        let active_scene = sanitized.as_ref().unwrap_or(scene);
        let mut enc = gpu.create_encoder("renderer_3d_capture_debris_sync_encoder");
        let stats = self.encode_to_target_with_debris(
            gpu,
            &mut enc,
            active_scene,
            ExternalTarget3d {
                texture: output_target,
                format,
                target_size_px: [w, h],
                viewport_rect_px: [0, 0, w, h],
                load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
            },
            pool,
            materials,
            chunks,
            budget,
        )?;
        gpu.try_submit(enc)?;
        let image = gpu.readback_rgba8_canonical(output_target, 0)?;
        Ok((stats, image))
    }

    /// Samples the exact 3D object/instance ID, 24-bit NDC depth, and `+100 km`-exact `f64` world
    /// coordinate at viewport pixel `(x, y)` using a `1×1`-scissored MRT pass + `256 B` sub-rectangle
    /// readbacks (`ADR-0011` §3.4 `S4`, native only; returns `Ok(None)` when `(x, y)` is out of bounds).
    #[cfg(not(target_family = "wasm"))]
    pub fn sample_pin_at_pixel(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        x: u32,
        y: u32,
    ) -> Result<Option<PinSample3d>, GpuError> {
        let [vw, vh] = self.viewport_size_px();
        if x >= vw || y >= vh {
            return Ok(None);
        }
        let (id_tex, depth_tex) =
            self.render_object_id_and_depth_scissored(gpu, scene, None, Some([x, y]))?;
        let id_img = gpu.readback_rgba8_canonical_region(id_tex, 0, [x, y], [1, 1])?;
        let depth_img = gpu.readback_rgba8_canonical_region(depth_tex, 0, [x, y], [1, 1])?;
        let id_px = id_img.pixel_rgba8(0, 0).unwrap_or([0, 0, 0, 0]);
        let depth_px = depth_img.pixel_rgba8(0, 0).unwrap_or([255, 255, 255, 0]);
        Ok(decode_pin_sample_rgba8_3d(
            [x, y],
            [vw, vh],
            id_px,
            depth_px,
            &scene.camera,
            scene.projection,
        ))
    }

    /// Samples the exact 3D object/instance/debris ID, 24-bit NDC depth, and `+100 km`-exact `f64`
    /// world coordinate at viewport pixel `(x, y)` including optional 3D destruction debris
    /// (`ADR-0011` §3.4 `S4`, native only; returns `Ok(None)` when `(x, y)` is out of bounds).
    #[cfg(not(target_family = "wasm"))]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_pin_at_pixel_with_debris(
        &mut self,
        gpu: &mut GpuDevice,
        scene: &Scene3d,
        pool: &mut DebrisBatchPool3d,
        materials: &[DebrisMaterialEntry3d],
        chunks: &[DebrisChunkInput3d],
        budget: &DebrisBudget3d,
        x: u32,
        y: u32,
    ) -> Result<Option<PinSample3d>, GpuError> {
        let [vw, vh] = self.viewport_size_px();
        if x >= vw || y >= vh {
            return Ok(None);
        }
        let (id_tex, depth_tex) = self.render_object_id_and_depth_scissored(
            gpu,
            scene,
            Some((pool, materials, chunks, budget)),
            Some([x, y]),
        )?;
        let id_img = gpu.readback_rgba8_canonical_region(id_tex, 0, [x, y], [1, 1])?;
        let depth_img = gpu.readback_rgba8_canonical_region(depth_tex, 0, [x, y], [1, 1])?;
        let id_px = id_img.pixel_rgba8(0, 0).unwrap_or([0, 0, 0, 0]);
        let depth_px = depth_img.pixel_rgba8(0, 0).unwrap_or([255, 255, 255, 0]);
        Ok(decode_pin_sample_rgba8_3d(
            [x, y],
            [vw, vh],
            id_px,
            depth_px,
            &scene.camera,
            scene.projection,
        ))
    }
}

/// Projects a `+100 km`-safe `f64` 3D world point `[x_m, y_m, z_m]` to
/// `([pixel_x, pixel_y], ndc_depth_0_1)` across [`ProjectionMode3d::Perspective`],
/// [`ProjectionMode3d::Orthographic`], and [`ProjectionMode3d::Oblique2p5d`] (exact forward
/// algebraic inverse of [`unproject_pixel_depth_3d`]; returns `None` when behind `w <= 0` or outside
/// `[0.0, 1.0]` NDC depth).
#[must_use]
pub fn project_world_to_pixel_3d(
    world_pos_m: [f64; 3],
    viewport_size_px: [u32; 2],
    camera: &Camera3d,
    projection: ProjectionMode3d,
) -> Option<([f64; 2], f64)> {
    let [vw, vh] = viewport_size_px;
    if vw == 0
        || vh == 0
        || !world_pos_m.iter().all(|v| v.is_finite())
        || !camera.position_world.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let rel = glam::DVec4::new(
        world_pos_m[0] - camera.position_world[0],
        world_pos_m[1] - camera.position_world[1],
        world_pos_m[2] - camera.position_world[2],
        1.0,
    );
    if !rel.is_finite() {
        return None;
    }
    let vp_d = camera.view_proj_camera_relative_f64(f64::from(vw) / f64::from(vh), projection);
    let clip = vp_d * rel;
    if !clip.w.is_finite() || clip.w <= 1.0e-15 {
        return None;
    }
    let inv_w = 1.0 / clip.w;
    let ndc_x = clip.x * inv_w;
    let ndc_y = clip.y * inv_w;
    let ndc_z = clip.z * inv_w;
    if !ndc_x.is_finite()
        || !ndc_y.is_finite()
        || !ndc_z.is_finite()
        || !(0.0..=1.0).contains(&ndc_z)
    {
        return None;
    }
    let px_x = (ndc_x + 1.0) * 0.5 * f64::from(vw);
    let px_y = (1.0 - ndc_y) * 0.5 * f64::from(vh);
    (px_x.is_finite() && px_y.is_finite()).then_some(([px_x, px_y], ndc_z))
}

fn clip_homogeneous_poly_plane(
    poly: &[glam::DVec4],
    eval: impl Fn(glam::DVec4) -> f64,
) -> Vec<glam::DVec4> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = poly[poly.len() - 1];
    let mut prev_d = eval(prev);
    for &curr in poly {
        let curr_d = eval(curr);
        let prev_in = prev_d >= 0.0;
        let curr_in = curr_d >= 0.0;
        if prev_in != curr_in {
            let denom = prev_d - curr_d;
            if denom.is_finite() && denom.abs() > 1.0e-18 {
                let t = (prev_d / denom).clamp(0.0, 1.0);
                out.push(prev + (curr - prev) * t);
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_d = curr_d;
    }
    out
}

/// Projects a `+100 km`-safe `f64` 3D world-space AABB (`min_world_m..=max_world_m`) into a
/// viewport-clamped `[min_px_x, min_px_y, max_px_x, max_px_y]` bounding rectangle by
/// Sutherland–Hodgman clipping all 6 AABB faces against the 6 homogeneous WebGPU `[0, 1]`-Z
/// frustum half-spaces in camera-relative `f64` (preserving near-plane-straddling and screen-filling
/// geometry without `w <= 0` inversion; returns `None` when completely outside the frustum).
#[must_use]
pub fn project_world_aabb_to_viewport_3d(
    min_world_m: [f64; 3],
    max_world_m: [f64; 3],
    viewport_size_px: [u32; 2],
    camera: &Camera3d,
    projection: ProjectionMode3d,
) -> Option<[f64; 4]> {
    let [vw, vh] = viewport_size_px;
    if vw == 0
        || vh == 0
        || !min_world_m.iter().all(|v| v.is_finite())
        || !max_world_m.iter().all(|v| v.is_finite())
        || !camera.position_world.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let lo = [
        min_world_m[0].min(max_world_m[0]) - camera.position_world[0],
        min_world_m[1].min(max_world_m[1]) - camera.position_world[1],
        min_world_m[2].min(max_world_m[2]) - camera.position_world[2],
    ];
    let hi = [
        min_world_m[0].max(max_world_m[0]) - camera.position_world[0],
        min_world_m[1].max(max_world_m[1]) - camera.position_world[1],
        min_world_m[2].max(max_world_m[2]) - camera.position_world[2],
    ];
    if !lo.iter().all(|v| v.is_finite()) || !hi.iter().all(|v| v.is_finite()) {
        return None;
    }

    let vp_d = camera.view_proj_camera_relative_f64(f64::from(vw) / f64::from(vh), projection);
    let corners = [
        vp_d * glam::DVec4::new(lo[0], lo[1], lo[2], 1.0),
        vp_d * glam::DVec4::new(hi[0], lo[1], lo[2], 1.0),
        vp_d * glam::DVec4::new(hi[0], hi[1], lo[2], 1.0),
        vp_d * glam::DVec4::new(lo[0], hi[1], lo[2], 1.0),
        vp_d * glam::DVec4::new(lo[0], lo[1], hi[2], 1.0),
        vp_d * glam::DVec4::new(hi[0], lo[1], hi[2], 1.0),
        vp_d * glam::DVec4::new(hi[0], hi[1], hi[2], 1.0),
        vp_d * glam::DVec4::new(lo[0], hi[1], hi[2], 1.0),
    ];
    const FACES: [[usize; 4]; 6] = [
        [0, 1, 2, 3], // -Z
        [5, 4, 7, 6], // +Z
        [4, 0, 3, 7], // -X
        [1, 5, 6, 2], // +X
        [4, 5, 1, 0], // -Y
        [3, 2, 6, 7], // +Y
    ];

    let vw_f = f64::from(vw);
    let vh_f = f64::from(vh);
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut any_point = false;

    for face in &FACES {
        let mut poly = vec![
            corners[face[0]],
            corners[face[1]],
            corners[face[2]],
            corners[face[3]],
        ];
        poly = clip_homogeneous_poly_plane(&poly, |c| c.w - 1.0e-9);
        poly = clip_homogeneous_poly_plane(&poly, |c| c.z);
        poly = clip_homogeneous_poly_plane(&poly, |c| c.w - c.z);
        poly = clip_homogeneous_poly_plane(&poly, |c| c.w + c.x);
        poly = clip_homogeneous_poly_plane(&poly, |c| c.w - c.x);
        poly = clip_homogeneous_poly_plane(&poly, |c| c.w + c.y);
        poly = clip_homogeneous_poly_plane(&poly, |c| c.w - c.y);
        for c in poly {
            if c.w.is_finite() && c.w > 1.0e-12 {
                let inv_w = 1.0 / c.w;
                let ndc_x = (c.x * inv_w).clamp(-1.0, 1.0);
                let ndc_y = (c.y * inv_w).clamp(-1.0, 1.0);
                let px_x = ((ndc_x + 1.0) * 0.5 * vw_f).clamp(0.0, vw_f);
                let px_y = ((1.0 - ndc_y) * 0.5 * vh_f).clamp(0.0, vh_f);
                if px_x.is_finite() && px_y.is_finite() {
                    min_x = min_x.min(px_x);
                    min_y = min_y.min(px_y);
                    max_x = max_x.max(px_x);
                    max_y = max_y.max(px_y);
                    any_point = true;
                }
            }
        }
    }

    (any_point && max_x >= min_x && max_y >= min_y).then_some([min_x, min_y, max_x, max_y])
}
