//! GPU-free pixel-perfect 2D camera policy, texel snapping, and `ADR-0009` `1/256`-subpixel
//! deterministic [`engine_camera::CameraRig`] integration.

use bytemuck::{Pod, Zeroable};
pub use engine_camera;
pub use engine_camera::{
    BoundsConfig, BoundsExtents, BoundsTransition, CameraCommand, CameraMotionPrefs, CameraPose,
    CameraRig, CameraRigConfig, CameraTarget, CameraTrace, EaseCurve, Engage, FocusMode,
    FollowConfig, FollowMode, KickEvent, KickPreset, LookaheadConfig, MAX_KICK_LEN,
    MAX_PENDING_COMMANDS, MAX_SHAKE_SOURCES, MAX_SHOTS, MAX_STARTS_PER_S_CAP, MIN_KICK_HOLD_TICKS,
    MIN_RUMBLE_STEP_TICKS, MovingQuantize, QuantizeConfig, RecordedRig, ReplayEvent, ReplayHeader,
    ReplayLog, RigInput, RigInputRecord, RigSnapshot, RigStats, RumbleEvent, RumblePreset,
    SUBPIXEL_GRID, ShakeConfig, ShakeLevel, Shot, ShotFocus, ShotHold, ShotId, ShotMove,
    ShotReduced, StampedCommand, StopPolicy, TraceRecord, ViewCrop, ViewInfo, ZoomConfig, ZoomMode,
    ZoomRequest, ZoomResolution, ZoomScales, ZoomStop, allowed_zoom_scales,
    replay as replay_camera_rig, resolve_zoom, zoom_step_count, zoomed_scale,
};
use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::renderer::Sprite2d;
use crate::sort_key::Layer2d;
use crate::world_space::{DEPTH_RANGE_2D, OBLIQUE_HEIGHT_RANGE_2D};

/// Pixel-perfect 2D orthographic camera operating in world pixels (origin top-left, `+Y` down).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera2d {
    /// Camera center in world pixel coordinates.
    pub center: [f32; 2],
    /// Logical render target dimensions in pixels `(width, height)`.
    pub viewport_px: [u32; 2],
    /// Snap camera origin to integer texels to eliminate pixel shimmer.
    pub snap_to_texels: bool,
}

impl Default for Camera2d {
    fn default() -> Self {
        Self {
            center: [80.0, 45.0],
            viewport_px: [160, 90],
            snap_to_texels: true,
        }
    }
}

impl Camera2d {
    /// Builds a [`Camera2d`] directly from an `ADR-0009` [`CameraPose`] (`center + shake * shake_quantum`
    /// quantized on the `1/256` subpixel / rest grid) for `viewport_px`.
    #[must_use]
    pub fn from_pose(pose: &CameraPose, viewport_px: [u32; 2], snap_to_texels: bool) -> Self {
        let p = pose.position();
        let cx = if p.x.is_finite() {
            p.x.clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        let cy = if p.y.is_finite() {
            p.y.clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        Self {
            center: [cx, cy],
            viewport_px: [viewport_px[0].max(1), viewport_px[1].max(1)],
            snap_to_texels,
        }
    }
}

/// Deterministic fixed-width `u64` FNV-1a digest of an `ADR-0009` [`CameraPose`] (canonicalizing
/// `-0.0` and `NaN` for cross-width `x86_64` vs `wasm32` replay proofs).
#[must_use]
pub fn camera_pose_digest_u64(pose: &CameraPose) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let mix_f32 = |h: &mut u64, v: f32| {
        let bits = if v == 0.0 {
            0.0_f32.to_bits()
        } else if v.is_nan() {
            0x7fc0_0000_u32
        } else {
            v.to_bits()
        };
        mix(h, &bits.to_le_bytes());
    };
    for v in [
        pose.focus.x,
        pose.focus.y,
        pose.focus.z,
        pose.look_at.x,
        pose.look_at.y,
        pose.look_at.z,
        pose.center.x,
        pose.center.y,
        pose.shake_quantum,
        pose.lead.x,
        pose.lead.y,
    ] {
        mix_f32(&mut h, v);
    }
    mix(&mut h, &pose.shake.x.to_le_bytes());
    mix(&mut h, &pose.shake.y.to_le_bytes());
    mix(&mut h, &pose.zoom_steps.to_le_bytes());
    match pose.shot {
        Some(ShotId(id)) => {
            mix(&mut h, &[1]);
            mix(&mut h, &id.to_le_bytes());
        }
        None => mix(&mut h, &[0]),
    }
    h
}

/// Deterministic fixed-width `u64` FNV-1a digest over all [`TraceRecord`] entries in an
/// `ADR-0009` [`CameraTrace`].
#[must_use]
pub fn camera_trace_digest_u64(trace: &CameraTrace) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    let count = u64::try_from(trace.len()).unwrap_or(0);
    mix(&mut h, &count.to_le_bytes());
    for r in trace.records() {
        mix(&mut h, &r.tick.to_le_bytes());
        mix(&mut h, &r.center_256.x.to_le_bytes());
        mix(&mut h, &r.center_256.y.to_le_bytes());
        mix(&mut h, &r.shake.x.to_le_bytes());
        mix(&mut h, &r.shake.y.to_le_bytes());
        mix(&mut h, &r.zoom_steps.to_le_bytes());
        match r.shot {
            Some(id) => {
                mix(&mut h, &[1]);
                mix(&mut h, &id.to_le_bytes());
            }
            None => mix(&mut h, &[0]),
        }
    }
    h
}

/// Resolved camera projection parameters for one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedCamera2d {
    /// Effective top-left world coordinate after optional texel snapping.
    pub origin: [f32; 2],
    /// Sub-texel remainder in `[0, 1)` when `snap_to_texels` is enabled (`[0, 0]` otherwise).
    pub sub_texel_frac: [f32; 2],
    /// Viewport size in pixels as floats.
    pub size: [f32; 2],
}

/// GPU uniform layout for `Camera2d` (`16` bytes, std140-aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Camera2dUniform {
    /// `(origin_x, origin_y, inv_width, inv_height)`.
    pub origin_inv_size: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Camera2dUniform>() == 16);
};

/// Multiplies a column-major `4×4` matrix `m` by `v = [x, y, z, w]`.
#[inline]
#[must_use]
pub const fn mul_mat4_vec4_2d(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
}

impl Camera2dUniform {
    /// Column-major orthographic `view_proj` mapping 2D world pixels (`+Y` down, `z` in
    /// `[-DEPTH_RANGE_2D, DEPTH_RANGE_2D]`) into NDC (`x, y ∈ [-1, 1]`, `depth ∈ [0, 1]`).
    #[must_use]
    pub fn view_proj_2d(self) -> [[f32; 4]; 4] {
        let ox = f64::from(self.origin_inv_size[0]);
        let oy = f64::from(self.origin_inv_size[1]);
        let inv_w = f64::from(self.origin_inv_size[2]);
        let inv_h = f64::from(self.origin_inv_size[3]);
        let sx = 2.0 * inv_w;
        let sy = -2.0 * inv_h;
        let tx = -2.0 * ox * inv_w - 1.0;
        let ty = 2.0 * oy * inv_h + 1.0;
        let sz = -0.5 / f64::from(DEPTH_RANGE_2D);
        #[allow(clippy::cast_possible_truncation)]
        [
            [sx as f32, 0.0, 0.0, 0.0],
            [0.0, sy as f32, 0.0, 0.0],
            [0.0, 0.0, sz as f32, 0.0],
            [tx as f32, ty as f32, 0.5, 1.0],
        ]
    }

    /// `(near, span)` mapping `depth_key = Y + H` onto `[0, 1]` for [`Self::view_proj_oblique`].
    #[must_use]
    pub fn oblique_depth_params(self) -> (f64, f64) {
        let oy = f64::from(self.origin_inv_size[1]);
        let inv_h = f64::from(self.origin_inv_size[3]);
        let view_h = if inv_h.is_finite() && inv_h > 0.0 {
            1.0 / inv_h
        } else {
            1.0
        };
        let top = if oy.is_finite() {
            oy.clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        let bottom = top + view_h;
        let reach = 2.0 * f64::from(OBLIQUE_HEIGHT_RANGE_2D);
        let near = bottom + reach;
        let span = (bottom - top) + 2.0 * reach;
        (near, span)
    }

    /// Column-major oblique 2.5D projection matrix (`ADR-0008`, `engine_render::SceneView::view_proj_oblique`
    /// parity) mapping `(X, Y, H, 1)` so `clip.xy` matches `to_plane_2d([X, Y, H]) = (X, Y - H)`
    /// and `clip.z` maps `depth_key_2d([X, Y, H]) = Y + H` onto `[0, 1]` (larger `Y + H` = smaller depth).
    #[must_use]
    pub fn view_proj_oblique(self) -> [[f32; 4]; 4] {
        let mut m = self.view_proj_2d();
        let (near, span) = self.oblique_depth_params();
        #[allow(clippy::cast_possible_truncation)]
        let dz = (-1.0 / span) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let wz = (near / span) as f32;
        m[1][2] = dz;
        m[2] = [0.0, -m[1][1], dz, 0.0];
        m[3][2] = wz;
        m
    }

    /// Normalized `[0, 1]` depth assigned by [`Self::view_proj_oblique`] to `depth_key = Y + H`,
    /// evaluated in `f64` (`(near - depth_key) / span`).
    #[must_use]
    pub fn oblique_depth(self, depth_key: f32) -> f32 {
        let (near, span) = self.oblique_depth_params();
        #[allow(clippy::cast_possible_truncation)]
        {
            ((near - f64::from(depth_key)) / span) as f32
        }
    }

    /// `(dz, wz_rel)` camera-relative depth coefficients centered at `origin_y = self.origin_inv_size[1]`
    /// so `+100,000 km` worlds never lose `f32` mantissa precision when evaluating
    /// `((plane_y - origin_y) + 2.0 * h) * dz + wz_rel`.
    #[must_use]
    pub fn oblique_depth_camera_relative(self) -> [f32; 2] {
        let (near, span) = self.oblique_depth_params();
        let oy = f64::from(self.origin_inv_size[1]);
        #[allow(clippy::cast_possible_truncation)]
        [(-1.0 / span) as f32, ((near - oy) / span) as f32]
    }

    /// Camera-relative `4×4` oblique 2.5D projection matrix for `xyh_rel = [X - origin_x, Y - origin_y, H]`
    /// computed in `f64`, eliminating catastrophic `f32` cancellation at `+100,000 km` world coordinates.
    #[must_use]
    pub fn view_proj_oblique_camera_relative(self) -> [[f32; 4]; 4] {
        let inv_w = f64::from(self.origin_inv_size[2]);
        let inv_h = f64::from(self.origin_inv_size[3]);
        let sx = 2.0 * inv_w;
        let sy = -2.0 * inv_h;
        let [dz, wz_rel] = self.oblique_depth_camera_relative();
        #[allow(clippy::cast_possible_truncation)]
        let (sxf, syf) = (sx as f32, sy as f32);
        [
            [sxf, 0.0, 0.0, 0.0],
            [0.0, syf, dz, 0.0],
            [0.0, -syf, dz, 0.0],
            [-1.0, 1.0, wz_rel, 1.0],
        ]
    }
}

impl Camera2d {
    /// Resolves world-space top-left origin and sub-texel remainder cleanly without a GPU.
    #[must_use]
    pub fn resolve(&self) -> ResolvedCamera2d {
        let w = self.viewport_px[0].max(1);
        let h = self.viewport_px[1].max(1);
        #[allow(clippy::cast_precision_loss)]
        let size = [w as f32, h as f32];
        let cx = if self.center[0].is_finite() {
            f64::from(self.center[0]).clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        let cy = if self.center[1].is_finite() {
            f64::from(self.center[1]).clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        let raw_x = cx - f64::from(w) * 0.5;
        let raw_y = cy - f64::from(h) * 0.5;

        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };

        if self.snap_to_texels {
            let mut snapped_x = raw_x.floor();
            let mut frac_x = raw_x - snapped_x;
            if frac_x >= 1.0 {
                snapped_x += 1.0;
                frac_x = 0.0;
            }
            let mut snapped_y = raw_y.floor();
            let mut frac_y = raw_y - snapped_y;
            if frac_y >= 1.0 {
                snapped_y += 1.0;
                frac_y = 0.0;
            }
            #[allow(clippy::cast_possible_truncation)]
            let sub_texel_frac = [
                (frac_x as f32).clamp(0.0, 1.0),
                (frac_y as f32).clamp(0.0, 1.0),
            ];
            ResolvedCamera2d {
                origin: [clamp_f32(snapped_x), clamp_f32(snapped_y)],
                sub_texel_frac,
                size,
            }
        } else {
            ResolvedCamera2d {
                origin: [clamp_f32(raw_x), clamp_f32(raw_y)],
                sub_texel_frac: [0.0, 0.0],
                size,
            }
        }
    }

    /// Packs the camera into a 16-byte GPU uniform.
    #[must_use]
    pub fn to_uniform(&self) -> Camera2dUniform {
        let r = self.resolve();
        Camera2dUniform {
            origin_inv_size: [r.origin[0], r.origin[1], 1.0 / r.size[0], 1.0 / r.size[1]],
        }
    }

    /// Column-major flat 2D orthographic `view_proj` for this camera.
    #[must_use]
    pub fn view_proj_2d(&self) -> [[f32; 4]; 4] {
        self.to_uniform().view_proj_2d()
    }

    /// Column-major oblique 2.5D `(X, Y, H)` `view_proj_oblique` for this camera (`ADR-0008`).
    #[must_use]
    pub fn view_proj_oblique(&self) -> [[f32; 4]; 4] {
        self.to_uniform().view_proj_oblique()
    }

    /// Normalized `[0, 1]` oblique depth for `depth_key = Y + H` (`ADR-0008`).
    #[must_use]
    pub fn oblique_depth(&self, depth_key: f32) -> f32 {
        self.to_uniform().oblique_depth(depth_key)
    }

    /// Packs the camera for a `(W + 2) × (H + 2)` sub-texel margin scene target (`1`-texel margin
    /// on all four sides around `self.viewport_px = [W, H]`), shifting the snapped world origin by
    /// `-1` texel and returning `(Camera2dUniform, sub_texel_frac)` with `sub_texel_frac` strictly
    /// in `[0.0, 1.0)^2`.
    #[must_use]
    pub fn to_uniform_sub_texel_margin(&self) -> (Camera2dUniform, [f32; 2]) {
        self.to_uniform_sub_texel_margin_with_density(1)
    }

    /// Packs the camera for a `(W * D + 2) × (H * D + 2)` sub-texel margin scene target at internal
    /// `scene_density = D >= 1` (`1`-texel margin on all four sides around `W * D × H * D`),
    /// snapping in scene-target texel units and returning `(Camera2dUniform, sub_texel_frac)` with
    /// `sub_texel_frac` strictly in `[0.0, 1.0)^2` (`engine_render::SceneView` parity).
    #[must_use]
    pub fn to_uniform_sub_texel_margin_with_density(
        &self,
        scene_density: u32,
    ) -> (Camera2dUniform, [f32; 2]) {
        let d = scene_density.max(1);
        let w = self.viewport_px[0].max(1);
        let h = self.viewport_px[1].max(1);
        let sw = u64::from(w).saturating_mul(u64::from(d));
        let sh = u64::from(h).saturating_mul(u64::from(d));
        let d_f64 = f64::from(d);
        let logical_w = f64::from(w);
        let logical_h = f64::from(h);
        #[allow(clippy::cast_precision_loss)]
        let target_w = sw.saturating_add(2) as f64;
        #[allow(clippy::cast_precision_loss)]
        let target_h = sh.saturating_add(2) as f64;
        let cx = if self.center[0].is_finite() {
            f64::from(self.center[0].clamp(-1.0e30, 1.0e30))
        } else {
            0.0
        };
        let cy = if self.center[1].is_finite() {
            f64::from(self.center[1].clamp(-1.0e30, 1.0e30))
        } else {
            0.0
        };
        let raw_x = (cx - logical_w * 0.5) * d_f64;
        let raw_y = (cy - logical_h * 0.5) * d_f64;

        let split_axis = |raw: f64| -> (f64, f32) {
            let mut origin = raw.floor();
            #[allow(clippy::cast_possible_truncation)]
            let mut frac = (raw - origin).clamp(0.0, 1.0) as f32;
            if frac >= 1.0 {
                origin += 1.0;
                frac = 0.0;
            }
            (origin, frac.max(0.0))
        };

        let (origin, sub_texel_frac) = if self.snap_to_texels {
            let (ox, fx) = split_axis(raw_x);
            let (oy, fy) = split_axis(raw_y);
            ([ox, oy], [fx, fy])
        } else {
            ([raw_x, raw_y], [0.0, 0.0])
        };

        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };

        (
            Camera2dUniform {
                origin_inv_size: [
                    clamp_f32((origin[0] - 1.0) / d_f64),
                    clamp_f32((origin[1] - 1.0) / d_f64),
                    clamp_f32(d_f64 / target_w),
                    clamp_f32(d_f64 / target_h),
                ],
            },
            sub_texel_frac,
        )
    }

    /// Packs the camera into a 16-byte GPU uniform with a zoom factor (`> 1.0` zooms in, `< 1.0`
    /// zooms out, clamped to `0.1..=16.0`), keeping `self.center` anchored at screen center.
    #[must_use]
    pub fn to_uniform_zoomed(&self, zoom: f32) -> Camera2dUniform {
        let z = if zoom.is_finite() {
            zoom.clamp(0.1, 16.0)
        } else {
            1.0
        };
        let zd = f64::from(z);
        let r = self.resolve();
        let eff_w_d = f64::from(r.size[0]) / zd;
        let eff_h_d = f64::from(r.size[1]) / zd;
        let cx_d = if self.center[0].is_finite() {
            f64::from(self.center[0].clamp(-1.0e30, 1.0e30))
        } else {
            0.0
        };
        let cy_d = if self.center[1].is_finite() {
            f64::from(self.center[1].clamp(-1.0e30, 1.0e30))
        } else {
            0.0
        };
        let raw_x_d = cx_d - eff_w_d * 0.5;
        let raw_y_d = cy_d - eff_h_d * 0.5;
        let (ox_d, oy_d) = if self.snap_to_texels {
            ((raw_x_d * zd).floor() / zd, (raw_y_d * zd).floor() / zd)
        } else {
            (raw_x_d, raw_y_d)
        };
        #[allow(clippy::cast_possible_truncation)]
        Camera2dUniform {
            origin_inv_size: [
                ox_d as f32,
                oy_d as f32,
                (1.0 / eff_w_d) as f32,
                (1.0 / eff_h_d) as f32,
            ],
        }
    }

    /// Returns the visible world-space bounding rectangle `[min_x, min_y, max_x, max_y]`.
    #[must_use]
    pub fn visible_world_rect(&self) -> [f32; 4] {
        let r = self.resolve();
        [
            r.origin[0],
            r.origin[1],
            r.origin[0] + r.size[0],
            r.origin[1] + r.size[1],
        ]
    }

    /// Unprojects a screen/canvas coordinate `screen_px` (origin top-left, `+Y` down) within a
    /// display surface of `screen_size_px` into exact world-pixel coordinates matching the GPU shader.
    #[must_use]
    pub fn screen_to_world(&self, screen_px: [f32; 2], screen_size_px: [u32; 2]) -> [f32; 2] {
        let r = self.resolve();
        let sw = f64::from(screen_size_px[0].max(1));
        let sh = f64::from(screen_size_px[1].max(1));
        let sx = if screen_px[0].is_finite() {
            f64::from(screen_px[0])
        } else {
            0.0
        };
        let sy = if screen_px[1].is_finite() {
            f64::from(screen_px[1])
        } else {
            0.0
        };
        let u = sx / sw;
        let v = sy / sh;
        let wx = f64::from(r.origin[0]) + u * f64::from(r.size[0]);
        let wy = f64::from(r.origin[1]) + v * f64::from(r.size[1]);
        #[allow(clippy::cast_possible_truncation)]
        [
            wx.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
            wy.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
        ]
    }

    /// Projects a world-pixel coordinate into screen/canvas pixel coordinates `(x, y)` for a
    /// display surface of `screen_size_px`.
    #[must_use]
    pub fn world_to_screen(&self, world_px: [f32; 2], screen_size_px: [u32; 2]) -> [f32; 2] {
        let r = self.resolve();
        let sw = f64::from(screen_size_px[0].max(1));
        let sh = f64::from(screen_size_px[1].max(1));
        let wx = if world_px[0].is_finite() {
            f64::from(world_px[0])
        } else {
            f64::from(r.origin[0])
        };
        let wy = if world_px[1].is_finite() {
            f64::from(world_px[1])
        } else {
            f64::from(r.origin[1])
        };
        let u = (wx - f64::from(r.origin[0])) / f64::from(r.size[0].max(1.0));
        let v = (wy - f64::from(r.origin[1])) / f64::from(r.size[1].max(1.0));
        #[allow(clippy::cast_possible_truncation)]
        [
            (u * sw).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
            (v * sh).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
        ]
    }

    /// Converts an integer logical framebuffer pixel coordinate `(x, y)` (sampling at pixel center
    /// `(x + 0.5, y + 0.5)`) into the exact world-pixel position evaluated by the GPU fragment shader.
    #[must_use]
    pub fn pixel_to_world(&self, pixel_xy: [u32; 2]) -> [f32; 2] {
        let r = self.resolve();
        #[allow(clippy::cast_precision_loss)]
        let px = pixel_xy[0] as f32 + 0.5;
        #[allow(clippy::cast_precision_loss)]
        let py = pixel_xy[1] as f32 + 0.5;
        [r.origin[0] + px, r.origin[1] + py]
    }
}

/// Deterministic fixed-tick 2D camera controller with deadzone target follow, world-bounds
/// clamping, zoom, and quadratic trauma screen shake.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Camera2dRig {
    /// Current logical camera center before screen shake.
    pub center: [f32; 2],
    /// Logical render target dimensions in pixels `(width, height)`.
    pub viewport_px: [u32; 2],
    /// Camera zoom factor (`1.0` = 1:1 native pixels, `> 1.0` zooms in).
    pub zoom: f32,
    /// Snap camera origin to integer texels.
    pub snap_to_texels: bool,
    /// Half-extents `(half_w, half_h)` of the follow deadzone around `center` in world pixels.
    pub deadzone_half_px: [f32; 2],
    /// Exponential follow stiffness in `1/sec` (`<= 0.0` snaps immediately onto the deadzone edge).
    pub follow_stiffness: f32,
    /// Optional world-space clamping rectangle `[min_x, min_y, max_x, max_y]`.
    pub world_bounds: Option<[f32; 4]>,
    /// Current trauma level in `[0.0, 1.0]`; shake amplitude scales quadratically (`trauma^2`).
    pub trauma: f32,
    /// Linear trauma decay rate in `1/sec` (default `1.8`).
    pub trauma_decay_per_sec: f32,
    /// Maximum peak screen-shake displacement in world pixels at `trauma == 1.0`.
    pub max_shake_offset_px: f32,
    /// Fixed-tick simulation counter (used for deterministic cross-width shake noise).
    pub tick: u64,
    /// Deterministic noise seed.
    pub seed: u64,
}

impl Default for Camera2dRig {
    fn default() -> Self {
        Self {
            center: [80.0, 45.0],
            viewport_px: [160, 90],
            zoom: 1.0,
            snap_to_texels: true,
            deadzone_half_px: [0.0, 0.0],
            follow_stiffness: 8.0,
            world_bounds: None,
            trauma: 0.0,
            trauma_decay_per_sec: 1.8,
            max_shake_offset_px: 6.0,
            tick: 0,
            seed: 0x517c_c1b7_2722_0a95,
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_signed_unit(seed: u64, sample: u64) -> f32 {
    let h = splitmix64(seed ^ sample.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    // Map top 24 bits cleanly to [-1.0, +1.0].
    let u24 = u32::try_from(h >> 40).unwrap_or(0);
    #[allow(clippy::cast_precision_loss)]
    let unit = (u24 as f32) / 16_777_215.0;
    unit * 2.0 - 1.0
}

impl Camera2dRig {
    /// Adds trauma in `[0.0, 1.0]`, clamping at `1.0`.
    pub fn add_trauma(&mut self, amount: f32) {
        let base = if self.trauma.is_finite() {
            self.trauma.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let add = if amount.is_finite() {
            amount.max(0.0)
        } else {
            0.0
        };
        self.trauma = (base + add).clamp(0.0, 1.0);
    }

    /// Advances the rig by one deterministic fixed tick toward `target_px`, enforcing deadzone,
    /// exponential smoothing, world-bounds clamping, and trauma decay.
    pub fn step_follow(&mut self, target_px: [f32; 2], dt_sec: f32) {
        let dt = if dt_sec.is_finite() {
            dt_sec.max(0.0)
        } else {
            0.0
        };
        self.tick = self.tick.wrapping_add(1);
        if !self.zoom.is_finite() {
            self.zoom = 1.0;
        } else {
            self.zoom = self.zoom.clamp(0.1, 16.0);
        }
        for c in &mut self.center {
            if !c.is_finite() {
                *c = 0.0;
            }
        }

        let dz_x = if self.deadzone_half_px[0].is_finite() {
            f64::from(self.deadzone_half_px[0].max(0.0))
        } else {
            0.0
        };
        let dz_y = if self.deadzone_half_px[1].is_finite() {
            f64::from(self.deadzone_half_px[1].max(0.0))
        } else {
            0.0
        };
        let mut cx = if self.center[0].is_finite() {
            f64::from(self.center[0])
        } else {
            0.0
        };
        let mut cy = if self.center[1].is_finite() {
            f64::from(self.center[1])
        } else {
            0.0
        };
        let mut desired_x = cx;
        let mut desired_y = cy;
        if target_px[0].is_finite() {
            let tx = f64::from(target_px[0]);
            let dx = tx - cx;
            if dx > dz_x {
                desired_x = tx - dz_x;
            } else if dx < -dz_x {
                desired_x = tx + dz_x;
            }
        }
        if target_px[1].is_finite() {
            let ty = f64::from(target_px[1]);
            let dy = ty - cy;
            if dy > dz_y {
                desired_y = ty - dz_y;
            } else if dy < -dz_y {
                desired_y = ty + dz_y;
            }
        }

        let alpha = if !self.follow_stiffness.is_finite() {
            if self.follow_stiffness > 0.0 {
                if dt > 0.0 { 1.0 } else { 0.0 }
            } else {
                1.0
            }
        } else if self.follow_stiffness <= 0.0 {
            1.0
        } else if dt <= 0.0 {
            0.0
        } else {
            1.0 - (-f64::from(self.follow_stiffness) * f64::from(dt)).exp()
        };
        if alpha > 0.0 {
            cx += (desired_x - cx) * alpha;
            cy += (desired_y - cy) * alpha;
        }

        if let Some([min_x, min_y, max_x, max_y]) = self.world_bounds
            && min_x.is_finite()
            && min_y.is_finite()
            && max_x.is_finite()
            && max_y.is_finite()
        {
            let z = if self.zoom.is_finite() {
                f64::from(self.zoom.clamp(0.1, 16.0))
            } else {
                1.0
            };
            let half_w = (f64::from(self.viewport_px[0].max(1)) * 0.5) / z;
            let half_h = (f64::from(self.viewport_px[1].max(1)) * 0.5) / z;
            let min_xf = f64::from(min_x);
            let max_xf = f64::from(max_x);
            let lo_x = min_xf + half_w;
            let hi_x = max_xf - half_w;
            cx = if lo_x <= hi_x {
                cx.clamp(lo_x, hi_x)
            } else {
                (min_xf + max_xf) * 0.5
            };
            let min_yf = f64::from(min_y);
            let max_yf = f64::from(max_y);
            let lo_y = min_yf + half_h;
            let hi_y = max_yf - half_h;
            cy = if lo_y <= hi_y {
                cy.clamp(lo_y, hi_y)
            } else {
                (min_yf + max_yf) * 0.5
            };
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            self.center[0] = cx.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
            self.center[1] = cy.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
        }

        let cur_trauma = if self.trauma.is_finite() {
            self.trauma.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let decay = if !self.trauma_decay_per_sec.is_finite() {
            if self.trauma_decay_per_sec > 0.0 && dt > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            self.trauma_decay_per_sec.max(0.0) * dt
        };
        self.trauma = (cur_trauma - decay).clamp(0.0, 1.0);
    }

    /// Computes the current deterministic quadratic trauma screen-shake displacement in world pixels.
    #[must_use]
    pub fn shake_offset_px(&self) -> [f32; 2] {
        let tr = if self.trauma.is_finite() {
            self.trauma.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let shake = tr * tr;
        if shake <= 1e-5 {
            return [0.0, 0.0];
        }
        let max_off = if self.max_shake_offset_px.is_finite() {
            self.max_shake_offset_px.max(0.0)
        } else {
            0.0
        };
        let amp = shake * max_off;
        let nx = hash_signed_unit(self.seed, self.tick.wrapping_mul(2));
        let ny = hash_signed_unit(self.seed, self.tick.wrapping_mul(2).wrapping_add(1));
        [nx * amp, ny * amp]
    }

    /// Resolves the current frame [`Camera2d`] including trauma screen-shake offset.
    #[must_use]
    pub fn camera(&self) -> Camera2d {
        let shake = self.shake_offset_px();
        let cx = if self.center[0].is_finite() {
            self.center[0].clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        let cy = if self.center[1].is_finite() {
            self.center[1].clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        Camera2d {
            center: [cx + shake[0], cy + shake[1]],
            viewport_px: self.viewport_px,
            snap_to_texels: self.snap_to_texels,
        }
    }

    /// Packs the rig's current camera (with zoom + trauma shake) into a 16-byte GPU uniform.
    #[must_use]
    pub fn to_uniform(&self) -> Camera2dUniform {
        self.camera().to_uniform_zoomed(self.zoom)
    }

    /// Deterministic fixed-width 64-bit state digest for cross-width replay checks.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let canon_bits = |v: f32| -> u32 {
            if v.is_nan() {
                0x7fc0_0000
            } else if v == 0.0 {
                0u32
            } else {
                v.to_bits()
            }
        };
        mix(&canon_bits(self.center[0]).to_le_bytes());
        mix(&canon_bits(self.center[1]).to_le_bytes());
        mix(&self.viewport_px[0].to_le_bytes());
        mix(&self.viewport_px[1].to_le_bytes());
        mix(&canon_bits(self.zoom).to_le_bytes());
        mix(&[u8::from(self.snap_to_texels)]);
        mix(&canon_bits(self.deadzone_half_px[0]).to_le_bytes());
        mix(&canon_bits(self.deadzone_half_px[1]).to_le_bytes());
        mix(&canon_bits(self.follow_stiffness).to_le_bytes());
        match self.world_bounds {
            Some(b) => {
                mix(&[1u8]);
                for c in b {
                    mix(&canon_bits(c).to_le_bytes());
                }
            }
            None => mix(&[0u8]),
        }
        mix(&canon_bits(self.trauma).to_le_bytes());
        mix(&canon_bits(self.trauma_decay_per_sec).to_le_bytes());
        mix(&canon_bits(self.max_shake_offset_px).to_le_bytes());
        mix(&self.tick.to_le_bytes());
        mix(&self.seed.to_le_bytes());
        h
    }
}

/// Infinite-wrapping pixel-snapped 2D parallax background layer emitting only on-screen tiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParallaxLayer2d {
    /// Background tile texture handle registered in [`crate::Renderer2d`].
    pub texture: TextureSlotHandle,
    /// Size of one repeating background tile in world pixels `(width, height)`.
    pub tile_size_px: [f32; 2],
    /// Parallax scroll multiplier relative to camera motion (`[0.0, 0.0]` = sky-locked, `[1.0, 1.0]` = world-locked).
    pub scroll_factor: [f32; 2],
    /// Base world-space anchor offset in pixels.
    pub offset_px: [f32; 2],
    /// Whether to wrap horizontally across the visible viewport.
    pub repeat_x: bool,
    /// Whether to wrap vertically across the visible viewport.
    pub repeat_y: bool,
    /// Linear RGBA tint multiplier.
    pub tint: [f32; 4],
    /// Target render layer (typically `Layer2d::GROUND`).
    pub layer: Layer2d,
    /// Painter sort Y coordinate.
    pub sort_y: f32,
}

impl ParallaxLayer2d {
    /// Emits only the wrapped background tiles intersecting `camera.visible_world_rect()`.
    pub fn emit_sprites(
        &self,
        camera: &Camera2d,
        stable_id_base: u64,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        let tw = self.tile_size_px[0];
        let th = self.tile_size_px[1];
        if !tw.is_finite() || !th.is_finite() || tw <= 0.5 || th <= 0.5 {
            return 0;
        }
        let r = camera.resolve();
        let vis_min_x = r.origin[0];
        let vis_min_y = r.origin[1];
        let vis_max_x = r.origin[0] + r.size[0];
        let vis_max_y = r.origin[1] + r.size[1];
        if !vis_min_x.is_finite()
            || !vis_min_y.is_finite()
            || !vis_max_x.is_finite()
            || !vis_max_y.is_finite()
        {
            return 0;
        }

        // A parallax layer with factor `f` moves by `(1 - f) * camera_origin` in world space!
        let mut base_x = self.offset_px[0] + r.origin[0] * (1.0 - self.scroll_factor[0]);
        let mut base_y = self.offset_px[1] + r.origin[1] * (1.0 - self.scroll_factor[1]);
        if !base_x.is_finite() || !base_y.is_finite() {
            return 0;
        }
        if camera.snap_to_texels {
            base_x = base_x.floor();
            base_y = base_y.floor();
        }

        let (eff_base_x, x_start, x_end) = if self.repeat_x {
            let rem_x = (f64::from(vis_min_x) - f64::from(base_x)).rem_euclid(f64::from(tw));
            // Bounded to finite world coordinates within one tile period of `vis_min_x`.
            #[allow(clippy::cast_possible_truncation)]
            let wrapped_x = (f64::from(vis_min_x) - rem_x) as f32;
            let k1_f = ((vis_max_x - wrapped_x) / tw).ceil().clamp(1.0, 256.0);
            // Bounded to 1.0..=256.0 before cast.
            #[allow(clippy::cast_possible_truncation)]
            let k1 = k1_f as i32;
            (wrapped_x, 0, k1)
        } else {
            (base_x, 0, 1)
        };
        let (eff_base_y, y_start, y_end) = if self.repeat_y {
            let rem_y = (f64::from(vis_min_y) - f64::from(base_y)).rem_euclid(f64::from(th));
            // Bounded to finite world coordinates within one tile period of `vis_min_y`.
            #[allow(clippy::cast_possible_truncation)]
            let wrapped_y = (f64::from(vis_min_y) - rem_y) as f32;
            let k1_f = ((vis_max_y - wrapped_y) / th).ceil().clamp(1.0, 256.0);
            // Bounded to 1.0..=256.0 before cast.
            #[allow(clippy::cast_possible_truncation)]
            let k1 = k1_f as i32;
            (wrapped_y, 0, k1)
        } else {
            (base_y, 0, 1)
        };

        let mut emitted: u32 = 0;
        for ky in y_start..y_end {
            #[allow(clippy::cast_precision_loss)]
            let py = eff_base_y + (ky as f32) * th;
            if py + th <= vis_min_y || py >= vis_max_y {
                continue;
            }
            for kx in x_start..x_end {
                if emitted >= 256 {
                    return emitted;
                }
                #[allow(clippy::cast_precision_loss)]
                let px = eff_base_x + (kx as f32) * tw;
                if px + tw <= vis_min_x || px >= vis_max_x {
                    continue;
                }
                let mut s = Sprite2d::new(self.texture, [px, py], [tw, th]);
                s.tint = self.tint;
                s.layer = self.layer;
                s.blend = BlendMode::AlphaBlend;
                s.sort_y = self.sort_y;
                s.stable_id = stable_id_base.saturating_add(u64::from(emitted));
                out.push(s);
                emitted += 1;
            }
        }
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_perfect_camera_snaps_origin_and_extracts_fractional_remainder() {
        let cam = Camera2d {
            center: [80.25, 45.75],
            viewport_px: [160, 90],
            snap_to_texels: true,
        };
        let resolved = cam.resolve();
        assert_eq!(resolved.origin, [0.0, 0.0]);
        assert!((resolved.sub_texel_frac[0] - 0.25).abs() < 1e-6);
        assert!((resolved.sub_texel_frac[1] - 0.75).abs() < 1e-6);

        let unsnapped = Camera2d {
            snap_to_texels: false,
            ..cam
        }
        .resolve();
        assert_eq!(unsnapped.origin, [0.25, 0.75]);
        assert_eq!(unsnapped.sub_texel_frac, [0.0, 0.0]);
    }

    #[test]
    fn screen_world_projection_round_trips_on_native_and_scaled_canvas() {
        let cam = Camera2d {
            center: [210.4, -34.6],
            viewport_px: [160, 90],
            snap_to_texels: true,
        };
        let rect = cam.visible_world_rect();
        assert_eq!(rect, [130.0, -80.0, 290.0, 10.0]);

        // 4x upscaled display canvas (640x360) maps center (320, 180) cleanly to snapped center (210, -35).
        let world_mid = cam.screen_to_world([320.0, 180.0], [640, 360]);
        assert!((world_mid[0] - 210.0).abs() < 1e-5);
        assert!((world_mid[1] - (-35.0)).abs() < 1e-5);

        let back = cam.world_to_screen(world_mid, [640, 360]);
        assert!((back[0] - 320.0).abs() < 1e-4);
        assert!((back[1] - 180.0).abs() < 1e-4);

        let px_center = cam.pixel_to_world([0, 0]);
        assert!((px_center[0] - 130.5).abs() < 1e-6);
        assert!((px_center[1] - (-79.5)).abs() < 1e-6);
    }

    #[test]
    fn camera_rig_deadzone_bounds_trauma_shake_zoom_and_parallax_are_deterministic() {
        let mut rig = Camera2dRig {
            center: [100.0, 60.0],
            viewport_px: [160, 90],
            zoom: 2.0,
            deadzone_half_px: [12.0, 8.0],
            follow_stiffness: 10.0,
            world_bounds: Some([0.0, 0.0, 320.0, 180.0]),
            max_shake_offset_px: 8.0,
            ..Camera2dRig::default()
        };
        // Target inside deadzone does not move camera center!
        rig.step_follow([108.0, 64.0], 1.0 / 60.0);
        assert!((rig.center[0] - 100.0).abs() < 1e-5);
        assert!((rig.center[1] - 60.0).abs() < 1e-5);

        // Moving target far beyond right world bound clamps center to `max_x - (160/2)/zoom = 280`!
        for _ in 0..120 {
            rig.step_follow([500.0, 400.0], 1.0 / 60.0);
        }
        assert!(
            (rig.center[0] - 280.0).abs() < 0.05 && (rig.center[1] - 157.5).abs() < 0.05,
            "world bounds clamp failed: {:?}",
            rig.center
        );

        // Quadratic trauma shake produces non-zero deterministic displacement and decays to zero!
        rig.add_trauma(1.0);
        let shake_hi = rig.shake_offset_px();
        assert!(shake_hi[0].abs() > 0.01 || shake_hi[1].abs() > 0.01);
        let digest_a = rig.state_digest_u64();
        for _ in 0..60 {
            rig.step_follow([280.0, 157.5], 1.0 / 60.0);
        }
        assert_eq!(rig.trauma, 0.0);
        assert_eq!(rig.shake_offset_px(), [0.0, 0.0]);
        assert_ne!(digest_a, 0);

        // Zoomed uniform halves visible world span at 2x zoom!
        let u2 = rig.to_uniform();
        assert!((u2.origin_inv_size[2] - (1.0 / 80.0)).abs() < 1e-5);
        assert!((u2.origin_inv_size[3] - (1.0 / 45.0)).abs() < 1e-5);

        // Parallax horizontal layer emits exact minimal tiles spanning the 160px viewport!
        let cam = Camera2d {
            center: [240.0, 45.0],
            viewport_px: [160, 90],
            snap_to_texels: true,
        };
        let layer = ParallaxLayer2d {
            texture: TextureSlotHandle::invalid(),
            tile_size_px: [64.0, 90.0],
            scroll_factor: [0.25, 0.0],
            offset_px: [0.0, 0.0],
            repeat_x: true,
            repeat_y: false,
            tint: [1.0; 4],
            layer: Layer2d::GROUND,
            sort_y: -100.0,
        };
        let mut tiles = Vec::new();
        let count = layer.emit_sprites(&cam, 1000, &mut tiles);
        assert!(
            (3..=4).contains(&count),
            "expected 3..=4 wrapped 64px tiles across 160px viewport, got {count}"
        );
        // First tile covers left edge vis_min_x=160 and last tile covers right edge vis_max_x=320!
        assert!(tiles.first().unwrap().pos_px[0] <= 160.0);
        let last = tiles.last().unwrap();
        assert!(last.pos_px[0] + last.size_px[0] >= 320.0);
    }

    #[test]
    fn sub_texel_margin_uniform_shifts_origin_by_one_and_clamps_tiny_negative_remainder() {
        let cam = Camera2d {
            center: [80.375, 45.75],
            viewport_px: [160, 90],
            snap_to_texels: true,
        };
        let (u, frac) = cam.to_uniform_sub_texel_margin();
        assert_eq!(u.origin_inv_size[0], -1.0);
        assert_eq!(u.origin_inv_size[1], -1.0);
        assert!((u.origin_inv_size[2] - (1.0 / 162.0)).abs() < 1e-6);
        assert!((u.origin_inv_size[3] - (1.0 / 92.0)).abs() < 1e-6);
        assert!((frac[0] - 0.375).abs() < 1e-5);
        assert!((frac[1] - 0.75).abs() < 1e-5);

        let tiny_neg = Camera2d {
            center: [80.0 - 1e-9, 45.0 - 1e-9],
            viewport_px: [160, 90],
            snap_to_texels: true,
        };
        let (_u_neg, frac_neg) = tiny_neg.to_uniform_sub_texel_margin();
        assert!(frac_neg[0] >= 0.0 && frac_neg[0] < 1.0);
        assert!(frac_neg[1] >= 0.0 && frac_neg[1] < 1.0);

        // Density 1 is bit-identical to `to_uniform_sub_texel_margin()`.
        assert_eq!(cam.to_uniform_sub_texel_margin_with_density(1), (u, frac));
        // Density 2 on 64x36 logical at center (32.25, 18.375) -> scene target 130x74,
        // texel origin (0, 0) -> world margin origin (-0.5, -0.5), sub_texel_frac = (0.5, 0.75).
        let cam_d2 = Camera2d {
            center: [32.25, 18.375],
            viewport_px: [64, 36],
            snap_to_texels: true,
        };
        let (u_d2, frac_d2) = cam_d2.to_uniform_sub_texel_margin_with_density(2);
        assert_eq!(u_d2.origin_inv_size[0], -0.5);
        assert_eq!(u_d2.origin_inv_size[1], -0.5);
        assert!((u_d2.origin_inv_size[2] - (2.0 / 130.0)).abs() < 1e-6);
        assert!((u_d2.origin_inv_size[3] - (2.0 / 74.0)).abs() < 1e-6);
        assert!((frac_d2[0] - 0.5).abs() < 1e-6);
        assert!((frac_d2[1] - 0.75).abs() < 1e-6);
    }
}
