//! Offscreen 2D/2.5D clean game capture (`ADR-0011` §3.4 `S1`–`S2`) and `+100 km`-exact `f64`
//! window-pin unprojection (`ADR-0011` §3.4 `S4`, `AGENTS.md` Hard Rule #4 Read Parity;
//! `#![forbid(unsafe_code)]`, pointer-width clean).

#[cfg(not(target_family = "wasm"))]
use engine_gpu::CapturedImageRgba8;
use engine_gpu::{
    CaptureFrameTag, CaptureRing, CullMode, GpuDevice, GpuError, TextureDesc, TextureFormat,
    TextureHandle, TextureUsage,
};
use serde::{Deserialize, Serialize};

use crate::composite::{ViewportLayout2d, intersect_scissor_2d, sub_pixel_shift_2d};
use crate::light_proxy2d::{CAMERA_RAY_DIR_2D, LightProxy2d, part_interval_2d};
use crate::look_passes2d::{
    LookFrame2d, LookFrameMaterials2d, LookFramePhases2d, LookFrameStats2d, LookPasses2d,
};
use crate::oblique::ObliqueMeshInput2d;
use crate::ui_pass::{
    ExtractedUi2d, MAX_UI_QUADS_PER_FRAME_2D, UiTarget2d, clip_ui_quad_2d, ui_source_pixel_2d,
};

/// `ADR-0011` §3.4 `S1` capture target & debug-overlay policy for [`LookPasses2d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureMode2d {
    /// Captures the interior `(W*D) × (H*D)` pixel-art `SceneTarget` (excluding the 1-texel
    /// sub-pixel border margin, letterbox bars, native post-stack, `Ui`, and `DebugOverlay`).
    CleanScene,
    /// `ADR-0011` `S1` default: captures the full `output_target` (`World2d` + Look + `Composite` +
    /// `POST_STACK` + `Ui`) while forcing `include_debug_overlay = false` so Studio gizmos and
    /// debug overlays never pollute game captures.
    #[default]
    CleanCompositeWithUi,
    /// Captures only the visible game aperture on `output_target` (stripping letterbox bars and
    /// `zoom_steps` overflow bands via sub-rectangle GPU copy) with `include_debug_overlay = false`.
    VisibleApertureClean,
    /// Captures the full `output_target` including `RenderPhase2d::DebugOverlay` (`include_debug_overlay = true`).
    WithDebugOverlay,
}

/// Coordinate space hit by [`unproject_window_pin_2d`] (`ADR-0011` §3.4 `S4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinSpace2d {
    /// Hit inside the active `World2d` game aperture (not covered by an opaque/visible UI quad).
    World2d,
    /// Hit on elevated 2.5D `(X, Y, H)` [`ObliqueMeshInput2d`] or [`LightProxy2d`] geometry (`ADR-0011` §3.4.3).
    World25dOblique,
    /// Hit on a visible retained [`crate::UiQuad2d`] in `RenderPhase2d::Ui`.
    Ui,
}

/// Provenance of the height coordinate `H` used when lifting a 2D world-plane pin `(x, y)` to
/// `(X, Y, H) = (x, y + H, H)` (`ADR-0011` §3.4 `S4`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HAssumptionSource2d {
    /// Default ground-plane intersection `H = 0.0` explicitly tagged per `ADR-0011` §3.4 `S4`.
    #[default]
    GroundZero,
    /// Explicit finite `H` supplied by the caller / pin describer (e.g. picked entity's elevation).
    PinDescriber,
    /// Exact `45°` oblique ray intersection against an elevated [`ObliqueMeshInput2d`] or [`LightProxy2d`].
    ObliqueGeometryHit,
}

/// Structured 2D/2.5D pin unprojection result (`ADR-0011` §3.4 `S4`, `+100 km`-exact `f64`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolvedPin2d {
    /// Hit space (`World2d` or `Ui`).
    pub space: PinSpace2d,
    /// Input physical surface pixel coordinate `[x, y]`.
    pub window_px: [f64; 2],
    /// Logical UI canvas pixel `[ux, uy]` when `space == PinSpace2d::Ui` (or `[0.0, 0.0]` otherwise).
    pub ui_px: [f64; 2],
    /// Front-most hit [`ExtractedUi2d::quads`] index when `space == PinSpace2d::Ui`.
    pub ui_quad_index: Option<u32>,
    /// Continuous `(W*D + 2) × (H*D + 2)` `SceneTarget` texel coordinate `[tx, ty]` when `space == PinSpace2d::World2d`.
    pub scene_target_px: [f64; 2],
    /// `+100 km`-exact `f64` 2D world-plane coordinate `[x, y]` (`X = x`, `Y - H = y`).
    pub plane_px: [f64; 2],
    /// `+100 km`-exact `f64` 2.5D lighting-space coordinate `[X, Y, H] = [plane_x, plane_y + H, H]`.
    pub world_xyh: [f64; 3],
    /// Explicit height assumption provenance (`GroundZero` vs `PinDescriber`).
    pub h_source: HAssumptionSource2d,
}

fn visible_aperture_region_2d(layout: &ViewportLayout2d) -> Option<([u32; 2], [u32; 2])> {
    let [sw, sh] = layout.surface_size_px;
    if sw == 0 || sh == 0 {
        return None;
    }
    let ox = i64::from(layout.dst_origin_px[0]);
    let oy = i64::from(layout.dst_origin_px[1]);
    let dw = i64::from(layout.dst_size_px[0]);
    let dh = i64::from(layout.dst_size_px[1]);
    let x0 = ox.clamp(0, i64::from(sw));
    let y0 = oy.clamp(0, i64::from(sh));
    let x1 = ox.saturating_add(dw).clamp(0, i64::from(sw));
    let y1 = oy.saturating_add(dh).clamp(0, i64::from(sh));
    let w = u32::try_from(x1.saturating_sub(x0)).unwrap_or(0);
    let h = u32::try_from(y1.saturating_sub(y0)).unwrap_or(0);
    if w == 0 || h == 0 {
        return None;
    }
    let dst_rect = [
        u32::try_from(x0).unwrap_or(0),
        u32::try_from(y0).unwrap_or(0),
        w,
        h,
    ];
    let rect = match layout.scissor_rect_px {
        Some(sc) => intersect_scissor_2d(dst_rect, sc, [sw, sh])?,
        None => dst_rect,
    };
    Some(([rect[0], rect[1]], [rect[2], rect[3]]))
}

fn resolve_capture_source_2d(
    frame: &LookFrame2d<'_>,
    mode: CaptureMode2d,
) -> Result<(TextureHandle, [u32; 2], [u32; 2], bool), GpuError> {
    match mode {
        CaptureMode2d::CleanScene => {
            let [sw, sh] = frame.scene_target_size;
            if sw == 0 || sh == 0 {
                return Err(GpuError::InvalidDescriptor {
                    field: "LookFrame2d.scene_target_size",
                    detail: format!("scene_target_size {sw}x{sh} must be non-zero"),
                });
            }
            let (origin, size) = if sw >= 3 && sh >= 3 {
                ([1, 1], [sw - 2, sh - 2])
            } else {
                ([0, 0], [sw, sh])
            };
            Ok((frame.scene_target, origin, size, false))
        }
        CaptureMode2d::CleanCompositeWithUi => Ok((
            frame.output_target,
            [0, 0],
            frame.layout.surface_size_px,
            false,
        )),
        CaptureMode2d::VisibleApertureClean => {
            let (origin, size) = visible_aperture_region_2d(frame.layout).ok_or_else(|| {
                GpuError::InvalidDescriptor {
                    field: "ViewportLayout2d.aperture",
                    detail: "visible 2D viewport aperture is empty on output surface".to_owned(),
                }
            })?;
            Ok((frame.output_target, origin, size, false))
        }
        CaptureMode2d::WithDebugOverlay => Ok((
            frame.output_target,
            [0, 0],
            frame.layout.surface_size_px,
            true,
        )),
    }
}

impl LookPasses2d {
    /// Creates an offscreen `RENDER_ATTACHMENT | SAMPLED | COPY_SRC` 8-bit output texture suitable
    /// for headless [`Self::capture_frame_rgba8`] or rolling [`Self::encode_and_enqueue_capture`].
    pub fn create_offscreen_output_target(
        gpu: &mut GpuDevice,
        size: [u32; 2],
        srgb: bool,
    ) -> Result<TextureHandle, GpuError> {
        if size[0] == 0 || size[1] == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "output_target.size",
                detail: format!(
                    "offscreen 2D capture target {}x{} must be non-zero",
                    size[0], size[1]
                ),
            });
        }
        gpu.create_texture(&TextureDesc {
            label: "look_passes_2d_offscreen_capture_output".to_owned(),
            width: size[0],
            height: size[1],
            format: if srgb {
                TextureFormat::Rgba8UnormSrgb
            } else {
                TextureFormat::Rgba8Unorm
            },
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })
    }

    /// Encodes the full 2D/2.5D frame applying `mode`'s `ADR-0011` `S1` clean-capture gate and
    /// enqueues a non-blocking sub-rectangle copy into `ring` (`ADR-0011` `S2`, native and `wasm32`)
    /// in a single GPU submission.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_and_enqueue_capture(
        &mut self,
        gpu: &mut GpuDevice,
        ring: &mut CaptureRing,
        frame: &LookFrame2d<'_>,
        materials: Option<&mut LookFrameMaterials2d<'_>>,
        mut phases: Option<&mut LookFramePhases2d<'_>>,
        mode: CaptureMode2d,
        frame_index: u64,
        sim_tick: u64,
    ) -> Result<(LookFrameStats2d, bool), GpuError> {
        let (src_tex, origin, size, include_overlay) = resolve_capture_source_2d(frame, mode)?;
        let saved_flag = phases.as_ref().map(|p| p.include_debug_overlay);
        if let Some(p) = phases.as_deref_mut() {
            p.include_debug_overlay = include_overlay;
        }
        let mut enc = gpu.create_encoder("look_passes_2d_capture_encoder");
        let encode_res =
            self.encode_frame_with_phases(gpu, &mut enc, frame, materials, phases.as_deref_mut());
        if let (Some(p), Some(prev)) = (phases, saved_flag) {
            p.include_debug_overlay = prev;
        }
        let stats = encode_res?;
        let enqueued = ring.enqueue_capture(
            gpu,
            &mut enc,
            src_tex,
            0,
            CaptureFrameTag {
                frame_index,
                sim_tick,
                origin,
                size,
            },
        )?;
        gpu.try_submit(enc)?;
        Ok((stats, enqueued))
    }

    /// Renders a 2D/2.5D frame under `mode` (`ADR-0011` `S1` clean-capture policy) and reads back
    /// the canonical `RGBA8` [`CapturedImageRgba8`] synchronously (native headless/MCP/CLI/tests).
    #[cfg(not(target_family = "wasm"))]
    pub fn capture_frame_rgba8(
        &mut self,
        gpu: &mut GpuDevice,
        frame: &LookFrame2d<'_>,
        materials: Option<&mut LookFrameMaterials2d<'_>>,
        mut phases: Option<&mut LookFramePhases2d<'_>>,
        mode: CaptureMode2d,
    ) -> Result<(LookFrameStats2d, CapturedImageRgba8), GpuError> {
        let (src_tex, origin, size, include_overlay) = resolve_capture_source_2d(frame, mode)?;
        let saved_flag = phases.as_ref().map(|p| p.include_debug_overlay);
        if let Some(p) = phases.as_deref_mut() {
            p.include_debug_overlay = include_overlay;
        }
        let render_res =
            self.render_frame_with_phases(gpu, frame, materials, phases.as_deref_mut());
        if let (Some(p), Some(prev)) = (phases, saved_flag) {
            p.include_debug_overlay = prev;
        }
        let stats = render_res?;
        let image = gpu.readback_rgba8_canonical_region(src_tex, 0, origin, size)?;
        Ok((stats, image))
    }
}

/// Unprojects a physical output-window coordinate `window_px` (`[x, y]`, top-left `(0, 0)`) into
/// either a front-most [`PinSpace2d::Ui`] quad hit or a `+100 km`-exact `f64` [`PinSpace2d::World2d`]
/// `(X, Y, H)` coordinate (`ADR-0011` §3.4 `S4`).
///
/// Returns `None` when `window_px` is non-finite, outside `layout.surface_size_px`, or lands on a
/// letterbox bar / `zoom_steps` overflow band not covered by a visible UI quad.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn unproject_window_pin_2d(
    window_px: [f64; 2],
    layout: &ViewportLayout2d,
    target_origin_texels: [i64; 2],
    sub_texel_frac: [f32; 2],
    art_zoom: u32,
    assumed_h_px: Option<f64>,
    ui: Option<(&UiTarget2d, &ExtractedUi2d)>,
) -> Option<ResolvedPin2d> {
    if !window_px[0].is_finite() || !window_px[1].is_finite() {
        return None;
    }
    let [surf_w, surf_h] = layout.surface_size_px;
    if surf_w == 0
        || surf_h == 0
        || window_px[0] < 0.0
        || window_px[1] < 0.0
        || window_px[0] >= f64::from(surf_w)
        || window_px[1] >= f64::from(surf_h)
    {
        return None;
    }

    // 1. Check retained `RenderPhase2d::Ui` quads front-to-back (reverse painter's order) at the
    //    exact integer-scaled `ui_canvas` texel center `(ux_i + 0.5, uy_i + 0.5)` matching
    //    `UiLayer2dPass` (`clip_ui_quad_2d` + `MAX_UI_QUADS_PER_FRAME_2D`) and `UI_COMPOSITE_2D_WGSL`.
    if let Some((ui_target, extracted_ui)) = ui
        && !extracted_ui.is_empty()
    {
        #[allow(clippy::cast_possible_truncation)]
        let surf_ipx = [
            window_px[0].floor().clamp(0.0, f64::from(i32::MAX)) as i32,
            window_px[1].floor().clamp(0.0, f64::from(i32::MAX)) as i32,
        ];
        if let Some([ux_i, uy_i]) = ui_source_pixel_2d(ui_target, surf_ipx) {
            let ux_center = f64::from(ux_i) + 0.5;
            let uy_center = f64::from(uy_i) + 0.5;
            let ui_cap = usize::try_from(MAX_UI_QUADS_PER_FRAME_2D).unwrap_or(65_536);
            let dummy_white = TextureHandle::invalid();
            for (idx, q) in extracted_ui.quads.iter().take(ui_cap).enumerate().rev() {
                let Some((_, inst)) = clip_ui_quad_2d(q, ui_target.logical_size_px, dummy_white)
                else {
                    continue;
                };
                let cx0 = f64::from(inst.dst_rect[0]);
                let cy0 = f64::from(inst.dst_rect[1]);
                let cx1 = cx0 + f64::from(inst.dst_rect[2]);
                let cy1 = cy0 + f64::from(inst.dst_rect[3]);
                if ux_center >= cx0 && uy_center >= cy0 && ux_center < cx1 && uy_center < cy1 {
                    let ui_scale_f = f64::from(ui_target.scale.max(1));
                    return Some(ResolvedPin2d {
                        space: PinSpace2d::Ui,
                        window_px,
                        ui_px: [window_px[0] / ui_scale_f, window_px[1] / ui_scale_f],
                        ui_quad_index: u32::try_from(idx).ok(),
                        scene_target_px: [0.0, 0.0],
                        plane_px: [0.0, 0.0],
                        world_xyh: [0.0, 0.0, 0.0],
                        h_source: HAssumptionSource2d::GroundZero,
                    });
                }
            }
        }
    }

    // 2. Validate visible `World2d` aperture (rejecting letterbox bars and zoom-overflow bands).
    if let Some([sx, sy, sw, sh]) = layout.scissor_rect_px {
        if sw == 0 || sh == 0 {
            return None;
        }
        let sx0 = f64::from(sx);
        let sy0 = f64::from(sy);
        let sx1 = sx0 + f64::from(sw);
        let sy1 = sy0 + f64::from(sh);
        if window_px[0] < sx0 || window_px[1] < sy0 || window_px[0] >= sx1 || window_px[1] >= sy1 {
            return None;
        }
    }

    let dx = window_px[0] - f64::from(layout.dst_origin_px[0]);
    let dy = window_px[1] - f64::from(layout.dst_origin_px[1]);
    let dw = f64::from(layout.dst_size_px[0]);
    let dh = f64::from(layout.dst_size_px[1]);
    if dx < 0.0 || dy < 0.0 || dx >= dw || dy >= dh || dw <= 0.0 || dh <= 0.0 {
        return None;
    }

    let clean_fx = if sub_texel_frac[0].is_finite() {
        f64::from(sub_texel_frac[0].clamp(0.0, 1.0))
    } else {
        0.0
    };
    let clean_fy = if sub_texel_frac[1].is_finite() {
        f64::from(sub_texel_frac[1].clamp(0.0, 1.0))
    } else {
        0.0
    };

    let scene_target_px = if let Some(ts) = layout.texel_upscale() {
        let shift = sub_pixel_shift_2d(sub_texel_frac, ts);
        let ts_f64 = f64::from(ts.max(1));
        [
            (dx + f64::from(shift[0])) / ts_f64 + 1.0,
            (dy + f64::from(shift[1])) / ts_f64 + 1.0,
        ]
    } else {
        let [sw, sh] = layout.scene_size_px();
        let raw_sx = (dw / f64::from(sw.max(1))).max(1.0e-4);
        let raw_sy = (dh / f64::from(sh.max(1))).max(1.0e-4);
        [dx / raw_sx + clean_fx + 1.0, dy / raw_sy + clean_fy + 1.0]
    };

    // 3. `+100 km`-exact `i64`/`f64` Euclidean quotient + remainder unprojection (`Lit2dPass` inverse).
    let az = art_zoom.max(1);
    let density = layout.scene_density.max(1);
    let scene_zoom_u64 = u64::from(az).saturating_mul(u64::from(density)).max(1);
    let scene_zoom_i64 = i64::try_from(scene_zoom_u64).unwrap_or(i64::MAX).max(1);
    #[allow(clippy::cast_precision_loss)]
    let scene_zoom_f64 = scene_zoom_u64 as f64;

    let w0_x = target_origin_texels[0].div_euclid(scene_zoom_i64);
    let w0_y = target_origin_texels[1].div_euclid(scene_zoom_i64);
    let rem_x = target_origin_texels[0].rem_euclid(scene_zoom_i64);
    let rem_y = target_origin_texels[1].rem_euclid(scene_zoom_i64);

    #[allow(clippy::cast_precision_loss)]
    let plane_px = [
        (w0_x as f64) + (scene_target_px[0] + (rem_x as f64)) / scene_zoom_f64,
        (w0_y as f64) + (scene_target_px[1] + (rem_y as f64)) / scene_zoom_f64,
    ];

    let (h, h_source) = match assumed_h_px {
        Some(raw_h) if raw_h.is_finite() => (raw_h, HAssumptionSource2d::PinDescriber),
        _ => (0.0, HAssumptionSource2d::GroundZero),
    };
    let world_xyh = [plane_px[0], plane_px[1] + h, h];

    Some(ResolvedPin2d {
        space: PinSpace2d::World2d,
        window_px,
        ui_px: [0.0, 0.0],
        ui_quad_index: None,
        scene_target_px,
        plane_px,
        world_xyh,
        h_source,
    })
}

/// `ADR-0011` §3.4.3 `S4` `+100 km`-exact `f64` 2.5D oblique pin resolver:
///
/// Unprojects `window_px` onto the 2D ground plane (honoring `PinSpace2d::Ui` front-most HUD priority)
/// AND raycasts active [`ObliqueMeshInput2d`] triangles plus `(exact_origin_xy_px, base_h_px, &LightProxy2d)`
/// sprite volumes along the exact `45°` oblique camera ray [`CAMERA_RAY_DIR_2D`], returning the
/// front-most elevated `[X, Y, H]` hit (`PinSpace2d::World25dOblique`, `HAssumptionSource2d::ObliqueGeometryHit`),
/// or falling back cleanly to [`unproject_window_pin_2d`] when no elevated geometry is hit.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn unproject_window_pin_oblique_2d(
    window_px: [f64; 2],
    layout: &ViewportLayout2d,
    target_origin_texels: [i64; 2],
    sub_texel_frac: [f32; 2],
    art_zoom: u32,
    ui: Option<(&UiTarget2d, &ExtractedUi2d)>,
    oblique_meshes: &[ObliqueMeshInput2d],
    proxy_casters: &[([f64; 2], f64, &LightProxy2d)],
    fallback_h_override_px: Option<f64>,
) -> Option<ResolvedPin2d> {
    let mut resolved = unproject_window_pin_2d(
        window_px,
        layout,
        target_origin_texels,
        sub_texel_frac,
        art_zoom,
        fallback_h_override_px,
        ui,
    )?;
    if resolved.space == PinSpace2d::Ui {
        return Some(resolved);
    }

    let [px, py] = resolved.plane_px;
    let mut best_h: Option<f64> = None;

    for mesh in oblique_meshes {
        if !mesh.translation_world[0].is_finite()
            || !mesh.translation_world[1].is_finite()
            || !mesh.rotation_rad.is_finite()
            || !mesh.scale[0].is_finite()
            || !mesh.scale[1].is_finite()
            || !mesh.base_height.is_finite()
            || !mesh.height_scale.is_finite()
        {
            continue;
        }
        let tx_rel = mesh.translation_world[0] - px;
        let ty_rel = mesh.translation_world[1] - py;
        let (sin_r, cos_r) = f64::from(mesh.rotation_rad).sin_cos();
        let sx_m = f64::from(mesh.scale[0]);
        let sy_m = f64::from(mesh.scale[1]);
        let bh_m = f64::from(mesh.base_height);
        let hs_m = f64::from(mesh.height_scale);
        let verts = mesh.geometry.vertices();

        let project_rel = |local: [f32; 3]| -> Option<([f64; 2], f64)> {
            let lx = f64::from(local[0]) * sx_m;
            let ly = f64::from(local[1]) * sy_m;
            let rx = tx_rel + (lx * cos_r - ly * sin_r);
            let ry = ty_rel + (lx * sin_r + ly * cos_r);
            let wh = bh_m + f64::from(local[2]) * hs_m;
            (rx.is_finite() && ry.is_finite() && wh.is_finite()).then_some(([rx, ry - wh], wh))
        };

        for tri in mesh.geometry.indices().as_chunks::<3>().0 {
            let (Some(v0), Some(v1), Some(v2)) = (
                usize::try_from(tri[0]).ok().and_then(|i| verts.get(i)),
                usize::try_from(tri[1]).ok().and_then(|i| verts.get(i)),
                usize::try_from(tri[2]).ok().and_then(|i| verts.get(i)),
            ) else {
                continue;
            };
            let (Some((uv0, h0)), Some((uv1, h1)), Some((uv2, h2))) = (
                project_rel(v0.position),
                project_rel(v1.position),
                project_rel(v2.position),
            ) else {
                continue;
            };
            let det = (uv1[0] - uv0[0]) * (uv2[1] - uv0[1]) - (uv1[1] - uv0[1]) * (uv2[0] - uv0[0]);
            if !det.is_finite() || det.abs() <= 1.0e-12 {
                continue;
            }
            match mesh.cull_mode {
                CullMode::Back if det >= 0.0 => continue,
                CullMode::Front if det <= 0.0 => continue,
                _ => {}
            }
            let inv_det = 1.0 / det;
            let w0 = (uv1[0] * uv2[1] - uv1[1] * uv2[0]) * inv_det;
            let w1 = (uv2[0] * uv0[1] - uv2[1] * uv0[0]) * inv_det;
            let w2 = 1.0 - w0 - w1;
            if w0 >= -1.0e-7 && w1 >= -1.0e-7 && w2 >= -1.0e-7 {
                let h_hit = w0 * h0 + w1 * h1 + w2 * h2;
                if h_hit.is_finite() && best_h.is_none_or(|prev| h_hit > prev) {
                    best_h = Some(h_hit);
                }
            }
        }
    }

    for &(origin_xy, base_h, proxy) in proxy_casters {
        if !origin_xy[0].is_finite() || !origin_xy[1].is_finite() || !base_h.is_finite() {
            continue;
        }
        let dx = px - origin_xy[0];
        let dy_base = (py + base_h) - origin_xy[1];
        if !dx.is_finite() || !dy_base.is_finite() || dx.abs() > 1.0e6 || dy_base.abs() > 1.0e6 {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let o_local = [dx as f32, dy_base as f32, 0.0];
        for part in proxy.parts.iter() {
            let iv = part_interval_2d(&part.shape, o_local, CAMERA_RAY_DIR_2D);
            if iv.hit && iv.t1.is_finite() {
                // `CAMERA_RAY_DIR_2D = [0.0, 1.0, 1.0]` is unnormalized (`d_h == 1.0`),
                // so `iv.t1` is already directly in world height pixels `H`.
                let h_hit = base_h + f64::from(iv.t1);
                if h_hit.is_finite() && best_h.is_none_or(|prev| h_hit > prev) {
                    best_h = Some(h_hit);
                }
            }
        }
    }

    if let Some(h_hit) = best_h {
        resolved.space = PinSpace2d::World25dOblique;
        resolved.h_source = HAssumptionSource2d::ObliqueGeometryHit;
        resolved.world_xyh = [px, py + h_hit, h_hit];
    }
    Some(resolved)
}

/// Projects a `+100 km`-safe `f64` 2D/2.5D `(X, Y, H)` world coordinate into physical output-window
/// pixels `[wx, wy]` (exact forward algebraic inverse of [`unproject_window_pin_2d`], feeding
/// [`engine_gpu::CaptureAnnotationSpec`]).
#[must_use]
pub fn project_world_xyh_to_window_2d(
    world_xyh: [f64; 3],
    layout: &ViewportLayout2d,
    target_origin_texels: [i64; 2],
    sub_texel_frac: [f32; 2],
    art_zoom: u32,
) -> Option<[f64; 2]> {
    let [surf_w, surf_h] = layout.surface_size_px;
    let dw = f64::from(layout.dst_size_px[0]);
    let dh = f64::from(layout.dst_size_px[1]);
    if surf_w == 0
        || surf_h == 0
        || dw <= 0.0
        || dh <= 0.0
        || !world_xyh.iter().all(|v| v.is_finite())
    {
        return None;
    }

    let plane_x = world_xyh[0];
    let plane_y = world_xyh[1] - world_xyh[2];
    if !plane_x.is_finite() || !plane_y.is_finite() {
        return None;
    }

    let az = art_zoom.max(1);
    let density = layout.scene_density.max(1);
    let scene_zoom_u64 = u64::from(az).saturating_mul(u64::from(density)).max(1);
    let scene_zoom_i64 = i64::try_from(scene_zoom_u64).unwrap_or(i64::MAX).max(1);
    #[allow(clippy::cast_precision_loss)]
    let scene_zoom_f64 = scene_zoom_u64 as f64;

    let w0_x = target_origin_texels[0].div_euclid(scene_zoom_i64);
    let w0_y = target_origin_texels[1].div_euclid(scene_zoom_i64);
    let rem_x = target_origin_texels[0].rem_euclid(scene_zoom_i64);
    let rem_y = target_origin_texels[1].rem_euclid(scene_zoom_i64);

    // Subtract `w0` in `f64` BEFORE scaling by `scene_zoom_f64` so `+100 km` (`1.0e8 px`) retains
    // full 53-bit IEEE-754 sub-pixel precision (`< 1e-11 px` round-trip error).
    #[allow(clippy::cast_precision_loss)]
    let scene_target_px = [
        (plane_x - (w0_x as f64)) * scene_zoom_f64 - (rem_x as f64),
        (plane_y - (w0_y as f64)) * scene_zoom_f64 - (rem_y as f64),
    ];

    let clean_fx = if sub_texel_frac[0].is_finite() {
        f64::from(sub_texel_frac[0].clamp(0.0, 1.0))
    } else {
        0.0
    };
    let clean_fy = if sub_texel_frac[1].is_finite() {
        f64::from(sub_texel_frac[1].clamp(0.0, 1.0))
    } else {
        0.0
    };

    let [dx, dy] = if let Some(ts) = layout.texel_upscale() {
        let shift = sub_pixel_shift_2d(sub_texel_frac, ts);
        let ts_f64 = f64::from(ts.max(1));
        [
            (scene_target_px[0] - 1.0) * ts_f64 - f64::from(shift[0]),
            (scene_target_px[1] - 1.0) * ts_f64 - f64::from(shift[1]),
        ]
    } else {
        let [sw, sh] = layout.scene_size_px();
        let raw_sx = (dw / f64::from(sw.max(1))).max(1.0e-4);
        let raw_sy = (dh / f64::from(sh.max(1))).max(1.0e-4);
        [
            (scene_target_px[0] - 1.0 - clean_fx) * raw_sx,
            (scene_target_px[1] - 1.0 - clean_fy) * raw_sy,
        ]
    };

    let wx = f64::from(layout.dst_origin_px[0]) + dx;
    let wy = f64::from(layout.dst_origin_px[1]) + dy;
    (wx.is_finite() && wy.is_finite()).then_some([wx, wy])
}

/// Projects a `+100 km`-safe `f64` 2D/2.5D `(X, Y, H)` entity bounding box (`min_xy..=max_xy`,
/// `h_range_px = [h_min, h_max]`) into a visible aperture-clipped physical window AABB
/// `[min_wx, min_wy, max_wx, max_wy]` (`None` when completely outside the visible game aperture).
#[must_use]
pub fn project_world_aabb_to_window_2d(
    min_xy: [f64; 2],
    max_xy: [f64; 2],
    h_range_px: [f64; 2],
    layout: &ViewportLayout2d,
    target_origin_texels: [i64; 2],
    sub_texel_frac: [f32; 2],
    art_zoom: u32,
) -> Option<[f64; 4]> {
    if !min_xy.iter().all(|v| v.is_finite())
        || !max_xy.iter().all(|v| v.is_finite())
        || !h_range_px.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let (x_lo, x_hi) = (min_xy[0].min(max_xy[0]), min_xy[0].max(max_xy[0]));
    let (y_lo, y_hi) = (min_xy[1].min(max_xy[1]), min_xy[1].max(max_xy[1]));
    let (h_lo, h_hi) = (
        h_range_px[0].min(h_range_px[1]),
        h_range_px[0].max(h_range_px[1]),
    );

    // Since `plane_y = Y - H`, minimum screen Y occurs at `(y_lo, h_hi)` and maximum screen Y at `(y_hi, h_lo)`.
    let p_min = project_world_xyh_to_window_2d(
        [x_lo, y_lo, h_hi],
        layout,
        target_origin_texels,
        sub_texel_frac,
        art_zoom,
    )?;
    let p_max = project_world_xyh_to_window_2d(
        [x_hi, y_hi, h_lo],
        layout,
        target_origin_texels,
        sub_texel_frac,
        art_zoom,
    )?;

    let (ap_origin, ap_size) = visible_aperture_region_2d(layout)?;
    let ap_x0 = f64::from(ap_origin[0]);
    let ap_y0 = f64::from(ap_origin[1]);
    let ap_x1 = ap_x0 + f64::from(ap_size[0]);
    let ap_y1 = ap_y0 + f64::from(ap_size[1]);

    let wx0 = p_min[0].min(p_max[0]).max(ap_x0);
    let wy0 = p_min[1].min(p_max[1]).max(ap_y0);
    let wx1 = p_min[0].max(p_max[0]).min(ap_x1);
    let wy1 = p_min[1].max(p_max[1]).min(ap_y1);
    (wx1 > wx0 && wy1 > wy0).then_some([wx0, wy0, wx1, wy1])
}
