//! Camera-relative `f64` GPU wind-animated instanced 3D foliage & grass meadows.
//!
//! Renders up to [`MAX_FOLIAGE_INSTANCES_3D`] multi-blade curved grass tufts in **1 hardware-instanced
//! draw call** directly inside the shared Forward+ HDR MSAA pass (automatically receiving MSAA 4×/1×
//! anti-aliasing, depth testing against opaque geometry, 4-cascade CSM directional shadows, Order-2
//! SH diffuse IBL, warm solar subsurface translucency, atmospheric distance+height fog, and optional
//! stylized cel shading).
//!
//! - **Zero overhead when unused:** lazy `Foliage3dResources` allocates zero GPU buffers, shaders,
//!   or pipelines when [`crate::Scene3d::foliage_fields`] is empty.
//! - **Interactive trample bending:** setting [`FoliageField3d::trample_world`] smoothly parts and
//!   presses grass blades radially outward on GPU around a player, vehicle, or blast radius with
//!   zero CPU vertex re-upload.
//! - **`+100 km` bit-identical:** wind wave phases are wrapped modulo `TAU` in `f64` relative to
//!   [`FoliageField3d::origin_world`] and trample coordinates are translated camera-relative in `f64`.
//! - **Cross-tier portable:** [`FOLIAGE_3D_WGSL`] validates as `ShaderTier::WebGl2Compat` (GLSL ES
//!   3.00 clean, 6 vertex+instance attributes, 5 varyings, uniform CSM shadow control flow).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::camera3d::{Camera3d, f64_to_f32_camera_rel};
use crate::terrain::Heightfield3d;

/// Maximum hardware-instanced foliage tufts drawn per [`FoliageField3d`] submission (`192 KiB` VBO).
pub const MAX_FOLIAGE_INSTANCES_3D: u32 = 4_096;

/// One local vertex of a procedural curved 3D grass tuft (`32` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FoliageVertex3d {
    /// Local position `(x, y, z)` with grounded root at `y = 0.0` and tip near `y = 1.0`.
    pub position: [f32; 3],
    /// Normalized blade height `0.0` (pinned root) .. `1.0` (flexible tip).
    pub tip_factor: f32,
    /// Local arched blade normal.
    pub normal: [f32; 3],
    /// Explicit alignment padding.
    pub _pad: f32,
}

/// Per-instance GPU foliage record (`48` bytes = `3 × vec4<f32>`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FoliageInstanceGpu3d {
    /// `[rel_x, rel_y, rel_z, uniform_scale]`.
    pub rel_pos_scale: [f32; 4],
    /// `[cos_yaw, sin_yaw, height_scale, wrapped_wind_phase_rad]`.
    pub rot_height_phase: [f32; 4],
    /// `[tint_r, tint_g, tint_b, stiffness]`.
    pub tint_stiffness: [f32; 4],
}

/// Foliage field uniform block (`112` bytes = `7 × vec4<f32>`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FoliageUniform3d {
    /// `[wind_dx, wind_dz, wind_strength, time_secs * wind_speed]`.
    pub wind_dir_strength_time: [f32; 4],
    /// `[wind_frequency, gust_strength, stylized_cel (0/1), subsurface_strength]`.
    pub wind_freq_gust_cel_sub: [f32; 4],
    /// `[trample_rel_x, trample_rel_y, trample_rel_z, trample_radius]`.
    pub trample_rel_radius: [f32; 4],
    /// `[trample_strength, hdr_encode_scale, shadows_enabled (0/1), cam_y_minus_fog_base]`.
    pub trample_hdr_shadow_fog: [f32; 4],
    /// `[root_r, root_g, root_b, root_ao]`.
    pub root_color_ao: [f32; 4],
    /// `[tip_r, tip_g, tip_b, 0.0]`.
    pub tip_color_pad: [f32; 4],
    /// `[max_draw_distance, fade_start_distance, 0.0, 0.0]`.
    pub dist_fade_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<FoliageVertex3d>() == 32);
    assert!(std::mem::size_of::<FoliageInstanceGpu3d>() == 48);
    assert!(std::mem::size_of::<FoliageUniform3d>() == 112);
};

/// One authored or terrain-scattered 3D foliage tuft instance in `f64` world coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FoliageInstance3d {
    /// World-space `f64` root position `(x, y, z)`.
    pub position_world: [f64; 3],
    /// Horizontal Y-axis rotation in radians.
    pub yaw_radians: f32,
    /// Horizontal width & overall scale multiplier (`1.0` ≈ `0.45 m` wide tuft).
    pub scale: f32,
    /// Additional vertical height multiplier (`1.0` ≈ `0.75 m` tall tuft).
    pub height_scale: f32,
    /// Per-tuft linear RGB color variation multiplier.
    pub tint: [f32; 3],
    /// Blade bending stiffness (`0.6..=2.0`, higher = stiffer against wind).
    pub stiffness: f32,
}

impl Default for FoliageInstance3d {
    fn default() -> Self {
        Self {
            position_world: [0.0, 0.0, 0.0],
            yaw_radians: 0.0,
            scale: 1.0,
            height_scale: 1.0,
            tint: [1.0, 1.0, 1.0],
            stiffness: 1.0,
        }
    }
}

/// Deterministic scatter settings for [`FoliageField3d::scatter_on_heightfield`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FoliageScatterConfig3d {
    /// Target number of candidate tuft placements (`1..=MAX_FOLIAGE_INSTANCES_3D`).
    pub count: u32,
    /// Deterministic `u64` Xorshift64* PRNG seed.
    pub seed: u64,
    /// Minimum `f64` world elevation allowed (relative to terrain `origin_world[1]` + height).
    pub min_height_world: f64,
    /// Maximum `f64` world elevation allowed.
    pub max_height_world: f64,
    /// Maximum allowed terrain slope (`0.0` = perfectly flat, `1.0` = vertical cliff).
    pub max_slope: f32,
    /// Random `[min, max]` uniform scale range.
    pub scale_range: [f32; 2],
    /// Random `[min, max]` height scale range.
    pub height_scale_range: [f32; 2],
    /// Small downward root embed depth (`m`) to keep tuft roots sealed on sloped triangles.
    pub base_embed_y: f64,
}

impl Default for FoliageScatterConfig3d {
    fn default() -> Self {
        Self {
            count: 512,
            seed: 0x51a7_9e37_79b9_7f4a,
            min_height_world: f64::NEG_INFINITY,
            max_height_world: f64::INFINITY,
            max_slope: 0.48,
            scale_range: [0.85, 1.35],
            height_scale_range: [0.80, 1.30],
            base_embed_y: 0.04,
        }
    }
}

/// A camera-relative `f64` wind-animated 3D foliage/grass field submitted on [`crate::Scene3d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoliageField3d {
    /// `f64` world reference origin used to wrap travelling wind phase identically at `+100 km`.
    pub origin_world: [f64; 3],
    /// Horizontal XZ wind travel direction (normalized automatically).
    pub wind_direction_xz: [f32; 2],
    /// Peak blade tip displacement in meters under wind sway.
    pub wind_strength: f32,
    /// Wind wave travel speed in radians per second.
    pub wind_speed: f32,
    /// Wind wave spatial frequency in radians per meter.
    pub wind_frequency: f32,
    /// Secondary high-frequency gust harmonic weight (`0.0..=1.0`).
    pub gust_strength: f32,
    /// Deterministic animation clock in seconds.
    pub time_secs: f32,
    /// Linear RGB grass root color.
    pub root_color: [f32; 3],
    /// Linear RGB sunlit grass tip color.
    pub tip_color: [f32; 3],
    /// Ambient occlusion multiplier at the blade root (`0.0..=1.0`).
    pub root_ao: f32,
    /// Warm backlit solar subsurface translucency strength (`0.0..=2.0`).
    pub subsurface_strength: f32,
    /// Enable crisp 2-band stylized cel shading on foliage blades.
    pub stylized_cel: bool,
    /// Optional interactive world-space `f64` player/object trample center bending blades away.
    pub trample_world: Option<[f64; 3]>,
    /// World-space radius in meters of the interactive trample bend zone.
    pub trample_radius: f32,
    /// Strength of interactive trample bend (`0.0..=2.0`).
    pub trample_strength: f32,
    /// Maximum view distance from camera before tufts are culled (`0.0` = unlimited).
    pub max_draw_distance: f32,
    /// Scattered or hand-placed foliage tuft instances.
    pub instances: Vec<FoliageInstance3d>,
}

impl Default for FoliageField3d {
    fn default() -> Self {
        Self::meadow([0.0, 0.0, 0.0])
    }
}

const WIND_HARMONIC_PERIOD_RAD: f64 = 100.0 * std::f64::consts::TAU;

impl FoliageField3d {
    /// Creates a lush sunlit emerald meadow foliage field anchored at `origin_world`.
    #[must_use]
    pub fn meadow(origin_world: [f64; 3]) -> Self {
        Self {
            origin_world,
            wind_direction_xz: [0.86, 0.51],
            wind_strength: 0.32,
            wind_speed: 2.4,
            wind_frequency: 0.65,
            gust_strength: 0.45,
            time_secs: 0.0,
            root_color: [0.06, 0.24, 0.07],
            tip_color: [0.22, 0.64, 0.16],
            root_ao: 0.42,
            subsurface_strength: 0.65,
            stylized_cel: false,
            trample_world: None,
            trample_radius: 1.8,
            trample_strength: 1.15,
            max_draw_distance: 85.0,
            instances: Vec::new(),
        }
    }

    /// Deterministically scatters slope- and altitude-filtered grass tufts across a [`Heightfield3d`].
    #[must_use]
    pub fn scatter_on_heightfield(terrain: &Heightfield3d, cfg: &FoliageScatterConfig3d) -> Self {
        let origin = terrain.origin_world();
        let [ext_x, ext_z] = terrain.world_extents();
        let mut field = Self::meadow(origin);
        let cap = usize::try_from(cfg.count.min(MAX_FOLIAGE_INSTANCES_3D)).unwrap_or(0);
        if cap == 0 || ext_x <= 0.0 || ext_z <= 0.0 {
            return field;
        }
        field.instances.reserve(cap);
        let mut rng = if cfg.seed == 0 { 1 } else { cfg.seed };
        let next_f64 = |state: &mut u64| -> f64 {
            let mut x = *state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *state = x;
            let prod = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let top53 = prod >> 11;
            #[allow(clippy::cast_precision_loss)]
            let v = (top53 as f64) * (1.0 / 9_007_199_254_740_992.0);
            v
        };
        let next_f32 = |state: &mut u64| -> f32 {
            let mut x = *state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *state = x;
            let prod = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let top24 = u32::try_from(prod >> 40).unwrap_or(0);
            #[allow(clippy::cast_precision_loss)]
            let v = (top24 as f32) * (1.0 / 16_777_216.0);
            v
        };

        let clean_scale = |v: f32, fb: f32| -> f32 {
            if v.is_finite() {
                v.clamp(0.1, 32.0)
            } else {
                fb
            }
        };
        let s_min = clean_scale(cfg.scale_range[0], 0.85);
        let s_max = clean_scale(cfg.scale_range[1], 1.35).max(s_min);
        let h_min = clean_scale(cfg.height_scale_range[0], 0.80);
        let h_max = clean_scale(cfg.height_scale_range[1], 1.45).max(h_min);
        let clean_embed = if cfg.base_embed_y.is_finite() {
            cfg.base_embed_y.clamp(-16.0, 16.0)
        } else {
            0.03
        };
        let clean_max_slope = if cfg.max_slope.is_finite() {
            cfg.max_slope.clamp(0.0, 1.0)
        } else {
            0.48
        };
        let clean_min_h = if cfg.min_height_world.is_nan() {
            f64::NEG_INFINITY
        } else {
            cfg.min_height_world
        };
        let clean_max_h = if cfg.max_height_world.is_nan() {
            f64::INFINITY
        } else {
            cfg.max_height_world
        };
        let max_attempts = cap.saturating_mul(6).max(cap);

        for _ in 0..max_attempts {
            if field.instances.len() >= cap {
                break;
            }
            let ux = next_f64(&mut rng);
            let uz = next_f64(&mut rng);
            let lx = ux * ext_x;
            let lz = uz * ext_z;
            let Some(wy) = terrain.sample_height_local(lx, lz) else {
                continue;
            };
            if wy < clean_min_h || wy > clean_max_h {
                continue;
            };
            let slope = terrain.slope_at_local(lx, lz).unwrap_or(1.0);
            if slope > clean_max_slope {
                continue;
            }
            let wx = origin[0] + lx;
            let wz = origin[2] + lz;
            let yaw = next_f32(&mut rng) * std::f32::consts::TAU;
            let scale = s_min + (s_max - s_min) * next_f32(&mut rng);
            let height_scale = h_min + (h_max - h_min) * next_f32(&mut rng);
            let shade = 0.84 + 0.30 * next_f32(&mut rng);
            let warm = 0.92 + 0.16 * next_f32(&mut rng);
            let stiffness = 0.80 + 0.45 * next_f32(&mut rng);
            field.instances.push(FoliageInstance3d {
                position_world: [wx, wy - clean_embed, wz],
                yaw_radians: yaw,
                scale,
                height_scale,
                tint: [shade * warm, shade, shade * 0.94],
                stiffness,
            });
        }
        field
    }

    /// Normalized XZ wind direction vector (`f64`-normalized so `[1e20, 0.0]` and `[0.0, 1e-20]` never overflow or underflow).
    #[must_use]
    pub fn normalized_wind_xz(&self) -> [f32; 2] {
        let x = self.wind_direction_xz[0];
        let z = self.wind_direction_xz[1];
        if !x.is_finite() || !z.is_finite() {
            return [1.0, 0.0];
        }
        let max_abs = x.abs().max(z.abs());
        if max_abs <= 0.0 {
            return [1.0, 0.0];
        }
        let sx = f64::from(x) / f64::from(max_abs);
        let sz = f64::from(z) / f64::from(max_abs);
        let len = sx.hypot(sz);
        if len.is_finite() && len > 0.0 {
            #[allow(clippy::cast_possible_truncation)]
            [(sx / len) as f32, (sz / len) as f32]
        } else {
            [1.0, 0.0]
        }
    }

    /// Packs the camera-relative GPU uniform (`112` bytes) for [`FOLIAGE_3D_WGSL`].
    #[must_use]
    pub fn to_uniform(
        &self,
        camera: &Camera3d,
        hdr_encode_scale: f32,
        shadows_enabled: bool,
        fog_height_base_world: f64,
    ) -> FoliageUniform3d {
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        let [wdx, wdz] = self.normalized_wind_xz();
        let (trample_rel, trample_rad) = if let Some(tp) = self.trample_world
            && tp.iter().all(|v| v.is_finite())
        {
            let rel = camera.relative_position(tp);
            (
                [rel.x, rel.y, rel.z],
                clean(self.trample_radius, 0.0, 1_000.0, 0.0),
            )
        } else {
            ([0.0, -10_000.0, 0.0], 0.0)
        };
        let cam_y = if camera.position_world[1].is_finite() {
            camera.position_world[1]
        } else {
            0.0
        };
        let fog_base = if fog_height_base_world.is_finite() {
            fog_height_base_world
        } else {
            0.0
        };
        let cam_y_minus_fog = f64_to_f32_camera_rel(cam_y - fog_base);
        let max_d = if self.max_draw_distance == 0.0 {
            100_000.0
        } else if self.max_draw_distance.is_finite() && self.max_draw_distance > 0.0 {
            self.max_draw_distance.min(100_000.0)
        } else {
            10_000.0
        };
        let clean_time = if self.time_secs.is_finite() {
            f64::from(self.time_secs)
        } else {
            0.0
        };
        let clean_speed = f64::from(clean(self.wind_speed, -64.0, 64.0, 2.4));
        #[allow(clippy::cast_possible_truncation)]
        let wind_phase_time =
            (clean_time * clean_speed).rem_euclid(WIND_HARMONIC_PERIOD_RAD) as f32;
        FoliageUniform3d {
            wind_dir_strength_time: [
                wdx,
                wdz,
                clean(self.wind_strength, 0.0, 16.0, 0.32),
                wind_phase_time,
            ],
            wind_freq_gust_cel_sub: [
                clean(self.wind_frequency, 0.01, 64.0, 0.65),
                clean(self.gust_strength, 0.0, 1.5, 0.45),
                if self.stylized_cel { 1.0 } else { 0.0 },
                clean(self.subsurface_strength, 0.0, 3.0, 0.65),
            ],
            trample_rel_radius: [trample_rel[0], trample_rel[1], trample_rel[2], trample_rad],
            trample_hdr_shadow_fog: [
                clean(self.trample_strength, 0.0, 3.0, 1.15),
                clean(hdr_encode_scale, 1e-4, 64.0, 1.0),
                if shadows_enabled { 1.0 } else { 0.0 },
                cam_y_minus_fog,
            ],
            root_color_ao: [
                clean(self.root_color[0], 0.0, 16.0, 0.06),
                clean(self.root_color[1], 0.0, 16.0, 0.24),
                clean(self.root_color[2], 0.0, 16.0, 0.07),
                clean(self.root_ao, 0.0, 1.0, 0.42),
            ],
            tip_color_pad: [
                clean(self.tip_color[0], 0.0, 16.0, 0.22),
                clean(self.tip_color[1], 0.0, 16.0, 0.64),
                clean(self.tip_color[2], 0.0, 16.0, 0.16),
                0.0,
            ],
            dist_fade_pad: [max_d, max_d * 0.82, 0.0, 0.0],
        }
    }

    /// Packs a single [`FoliageInstance3d`] into its 48-byte camera-relative GPU record with
    /// `+100 km`-invariant `f64`-wrapped wind phase.
    #[must_use]
    pub fn pack_instance_gpu(
        &self,
        inst: &FoliageInstance3d,
        camera: &Camera3d,
    ) -> FoliageInstanceGpu3d {
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        let safe_pos = [
            if inst.position_world[0].is_finite() {
                inst.position_world[0]
            } else {
                0.0
            },
            if inst.position_world[1].is_finite() {
                inst.position_world[1]
            } else {
                0.0
            },
            if inst.position_world[2].is_finite() {
                inst.position_world[2]
            } else {
                0.0
            },
        ];
        let safe_orig = [
            if self.origin_world[0].is_finite() {
                self.origin_world[0]
            } else {
                0.0
            },
            if self.origin_world[2].is_finite() {
                self.origin_world[2]
            } else {
                0.0
            },
        ];
        let rel: Vec3 = camera.relative_position(safe_pos);
        let [wdx, wdz] = self.normalized_wind_xz();
        let dx_f64 = safe_pos[0] - safe_orig[0];
        let dz_f64 = safe_pos[2] - safe_orig[1];
        let proj = dx_f64 * f64::from(wdx) + dz_f64 * f64::from(wdz);
        let freq = f64::from(clean(self.wind_frequency, 0.01, 64.0, 0.65));
        let phase_f64 = if proj.is_finite() {
            (proj * freq).rem_euclid(WIND_HARMONIC_PERIOD_RAD)
        } else {
            0.0
        };
        let wrapped_phase = f64_to_f32_camera_rel(phase_f64);
        #[allow(clippy::cast_possible_truncation)]
        let yaw = if inst.yaw_radians.is_finite() {
            f64::from(inst.yaw_radians).rem_euclid(std::f64::consts::TAU) as f32
        } else {
            0.0
        };
        let (sin_y, cos_y) = yaw.sin_cos();

        FoliageInstanceGpu3d {
            rel_pos_scale: [rel.x, rel.y, rel.z, clean(inst.scale, 0.05, 64.0, 1.0)],
            rot_height_phase: [
                cos_y,
                sin_y,
                clean(inst.height_scale, 0.05, 64.0, 1.0),
                wrapped_phase,
            ],
            tint_stiffness: [
                clean(inst.tint[0], 0.0, 16.0, 1.0),
                clean(inst.tint[1], 0.0, 16.0, 1.0),
                clean(inst.tint[2], 0.0, 16.0, 1.0),
                clean(inst.stiffness, 0.25, 16.0, 1.0),
            ],
        }
    }

    /// CPU mirror of the GPU wind + trample tip displacement for a tuft at normalized height `tip_t`.
    #[must_use]
    pub fn evaluate_wind_offset_cpu(&self, inst: &FoliageInstance3d, tip_t: f32) -> [f32; 3] {
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        let t = clean(tip_t, 0.0, 1.0, 0.0);
        let [wdx, wdz] = self.normalized_wind_xz();
        let px = if inst.position_world[0].is_finite() {
            inst.position_world[0]
        } else {
            0.0
        };
        let pz = if inst.position_world[2].is_finite() {
            inst.position_world[2]
        } else {
            0.0
        };
        let ox0 = if self.origin_world[0].is_finite() {
            self.origin_world[0]
        } else {
            0.0
        };
        let oz0 = if self.origin_world[2].is_finite() {
            self.origin_world[2]
        } else {
            0.0
        };
        let dx_f64 = px - ox0;
        let dz_f64 = pz - oz0;
        let freq = f64::from(clean(self.wind_frequency, 0.01, 64.0, 0.65));
        let proj = dx_f64 * f64::from(wdx) + dz_f64 * f64::from(wdz);
        let phase_f64 = if proj.is_finite() {
            (proj * freq).rem_euclid(WIND_HARMONIC_PERIOD_RAD)
        } else {
            0.0
        };
        let phase = f64_to_f32_camera_rel(phase_f64);
        let clean_time = if self.time_secs.is_finite() {
            f64::from(self.time_secs)
        } else {
            0.0
        };
        let clean_speed = f64::from(clean(self.wind_speed, -64.0, 64.0, 2.4));
        #[allow(clippy::cast_possible_truncation)]
        let tw = (clean_time * clean_speed).rem_euclid(WIND_HARMONIC_PERIOD_RAD) as f32;
        let gust = clean(self.gust_strength, 0.0, 1.5, 0.45);
        let wave = (phase - tw).sin() + gust * (phase * 2.13 - tw * 1.73).sin() * 0.45;
        let bend_w = (t * t) / clean(inst.stiffness, 0.25, 16.0, 1.0);
        let disp = wave * clean(self.wind_strength, 0.0, 16.0, 0.32) * bend_w;
        let mut ox = wdx * disp;
        let mut oz = wdz * disp;
        let mut oy = -disp.abs() * 0.24;

        let trample_r = clean(self.trample_radius, 0.0, 1_000.0, 0.0);
        if let Some(tp) = self.trample_world
            && tp.iter().all(|v| v.is_finite())
            && trample_r > 0.01
        {
            let py = if inst.position_world[1].is_finite() {
                inst.position_world[1]
            } else {
                0.0
            };
            let rx = f64_to_f32_camera_rel(px - tp[0]);
            let ry = f64_to_f32_camera_rel(py - tp[1]);
            let rz = f64_to_f32_camera_rel(pz - tp[2]);
            let d = (rx * rx + ry * ry + rz * rz).sqrt();
            let d_xz = (rx * rx + rz * rz).sqrt();
            if d < trample_r {
                let fall = 1.0 - d / trample_r;
                let push = fall * fall * clean(self.trample_strength, 0.0, 3.0, 1.15) * t;
                let (nx, nz) = if d_xz > 1e-4 {
                    (rx / d_xz, rz / d_xz)
                } else {
                    (1.0, 0.0)
                };
                let clean_s = clean(inst.scale, 0.05, 64.0, 1.0);
                let clean_hs = clean(inst.height_scale, 0.05, 64.0, 1.0);
                let base_y = t * clean_s * clean_hs;
                let y_after = (base_y + oy) * (1.0 - push * 0.72).max(0.14);
                ox += nx * push * 0.85 * clean_s;
                oz += nz * push * 0.85 * clean_s;
                oy = y_after - base_y;
            }
        }
        [ox, oy, oz]
    }

    /// Deterministic cross-width `u64` FNV-1a state digest of all field parameters and instances.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let mix_f32 = |state: &mut u64, v: f32| {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000_u32
            } else {
                v.to_bits()
            };
            mix(state, &bits.to_le_bytes());
        };
        let mix_f64 = |state: &mut u64, v: f64| {
            let bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else if v.is_nan() {
                0x7ff8_0000_0000_0000_u64
            } else {
                v.to_bits()
            };
            mix(state, &bits.to_le_bytes());
        };
        let mix_rel_f64 = |state: &mut u64, d: f64| {
            if d.is_finite() && d.abs() <= 1.0e18 {
                let cell_f = (d / 1024.0).round_ties_even();
                #[allow(clippy::cast_possible_truncation)]
                let cell = cell_f as i64;
                #[allow(clippy::cast_possible_truncation)]
                let rem = (d - cell_f * 1024.0) as f32;
                mix(state, &[1]);
                mix(state, &cell.to_le_bytes());
                mix_f32(state, rem);
            } else {
                mix(state, &[0]);
                mix_f64(state, d);
            }
        };
        let count_u64 = u64::try_from(self.instances.len()).unwrap_or(0);
        mix(&mut h, &count_u64.to_le_bytes());
        for v in [
            self.wind_direction_xz[0],
            self.wind_direction_xz[1],
            self.wind_strength,
            self.wind_speed,
            self.wind_frequency,
            self.gust_strength,
            self.time_secs,
            self.root_color[0],
            self.root_color[1],
            self.root_color[2],
            self.tip_color[0],
            self.tip_color[1],
            self.tip_color[2],
            self.root_ao,
            self.subsurface_strength,
            self.trample_radius,
            self.trample_strength,
            self.max_draw_distance,
        ] {
            mix_f32(&mut h, v);
        }
        mix(&mut h, &[u8::from(self.stylized_cel)]);
        match self.trample_world {
            Some(tp) => {
                mix(&mut h, &[1]);
                for (&t, &o) in tp.iter().zip(self.origin_world.iter()) {
                    mix_rel_f64(&mut h, t - o);
                }
            }
            None => mix(&mut h, &[0]),
        }
        for inst in &self.instances {
            for (&p, &o) in inst.position_world.iter().zip(self.origin_world.iter()) {
                mix_rel_f64(&mut h, p - o);
            }
            mix_f32(&mut h, inst.yaw_radians);
            mix_f32(&mut h, inst.scale);
            mix_f32(&mut h, inst.height_scale);
            for c in inst.tint {
                mix_f32(&mut h, c);
            }
            mix_f32(&mut h, inst.stiffness);
        }
        h
    }
}

/// Generates a lush 3-blade crossed curved 3D grass tuft mesh (21 vertices, 45 indices).
///
/// Each blade sits at 0°, 60°, 120° around the center root with 3 vertical tapered segments and
/// a pointed tip so tufts read richly from side, 3/4, and overhead camera angles.
#[must_use]
pub fn generate_grass_tuft_mesh_3d() -> (Vec<FoliageVertex3d>, Vec<u32>) {
    let mut verts = Vec::with_capacity(21);
    let mut indices = Vec::with_capacity(45);

    let blade_angles = [
        0.0_f32,
        std::f32::consts::FRAC_PI_3,
        2.0 * std::f32::consts::FRAC_PI_3,
    ];
    let blade_offsets = [[0.0_f32, 0.0_f32], [0.06, -0.04], [-0.05, 0.05]];
    let levels = [
        (0.00_f32, 0.14_f32, 0.00_f32),
        (0.35_f32, 0.11_f32, 0.04_f32),
        (0.70_f32, 0.06_f32, 0.12_f32),
    ];

    for (b_idx, (&ang, &[ox, oz])) in blade_angles.iter().zip(blade_offsets.iter()).enumerate() {
        let base_v = u32::try_from(verts.len()).unwrap_or(0);
        let (sa, ca) = ang.sin_cos();
        let right = Vec3::new(ca, 0.0, sa);
        let lean = Vec3::new(-sa, 0.0, ca);
        let arch_sign = if (b_idx & 1) == 0 { 1.0_f32 } else { -1.0_f32 };
        let lean_dir = lean * arch_sign;

        for &(h, half_w, curve) in &levels {
            let n = Vec3::new(lean_dir.x * 0.45, 0.89, lean_dir.z * 0.45).normalize();
            let center = Vec3::new(ox, h, oz) + lean_dir * curve;
            let p_l = center - right * half_w;
            let p_r = center + right * half_w;
            verts.push(FoliageVertex3d {
                position: p_l.to_array(),
                tip_factor: h,
                normal: n.to_array(),
                _pad: 0.0,
            });
            verts.push(FoliageVertex3d {
                position: p_r.to_array(),
                tip_factor: h,
                normal: n.to_array(),
                _pad: 0.0,
            });
        }
        // Pointed blade tip vertex (tip_factor = 1.0).
        let tip_pos = Vec3::new(ox, 1.0, oz) + lean_dir * 0.22;
        let tip_n = Vec3::new(lean_dir.x * 0.35, 0.94, lean_dir.z * 0.35).normalize();
        verts.push(FoliageVertex3d {
            position: tip_pos.to_array(),
            tip_factor: 1.0,
            normal: tip_n.to_array(),
            _pad: 0.0,
        });

        // Two quads (bottom + mid) + pointed tip triangle = 5 triangles (15 indices) per blade.
        indices.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 3,
            base_v,
            base_v + 3,
            base_v + 2,
            base_v + 2,
            base_v + 3,
            base_v + 5,
            base_v + 2,
            base_v + 5,
            base_v + 4,
            base_v + 4,
            base_v + 5,
            base_v + 6,
        ]);
    }

    (verts, indices)
}

/// Instanced GPU wind-animated 3D foliage shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
///
/// Renders directly inside the Forward+ HDR MSAA pass with travelling GPU wind waves, interactive
/// player trample bending, 4-cascade CSM shadow reception, SH diffuse IBL, warm solar subsurface
/// translucency, optional cel shading, and camera-relative distance+height fog.
pub const FOLIAGE_3D_WGSL: &str = r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

struct FoliageUniform3d {
    wind_dir_strength_time: vec4<f32>,
    wind_freq_gust_cel_sub: vec4<f32>,
    trample_rel_radius: vec4<f32>,
    trample_hdr_shadow_fog: vec4<f32>,
    root_color_ao: vec4<f32>,
    tip_color_pad: vec4<f32>,
    dist_fade_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var<uniform> fol: FoliageUniform3d;
@group(0) @binding(2) var shadow_map: texture_depth_2d;
@group(0) @binding(3) var shadow_sampler: sampler_comparison;

struct FolVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_world: vec3<f32>,
    @location(1) view_pos: vec3<f32>,
    @location(2) world_normal: vec3<f32>,
    @location(3) tint_tip: vec4<f32>,
};

@vertex
fn vs_foliage(
    @location(0) local_pos_tip: vec4<f32>,
    @location(1) local_normal: vec3<f32>,
    @location(3) inst_rel_pos_scale: vec4<f32>,
    @location(4) inst_rot_h_phase: vec4<f32>,
    @location(5) inst_tint_stiff: vec4<f32>,
) -> FolVsOut {
    let local_pos = local_pos_tip.xyz;
    let tip_factor = local_pos_tip.w;
    let base_rel = inst_rel_pos_scale.xyz;
    let u_scale = inst_rel_pos_scale.w;
    let cos_y = inst_rot_h_phase.x;
    let sin_y = inst_rot_h_phase.y;
    let h_scale = inst_rot_h_phase.z;
    let phase = inst_rot_h_phase.w;
    let stiff = max(inst_tint_stiff.w, 0.25);

    // Rotate local tuft geometry around Y and apply uniform width + vertical height scale.
    let rx = local_pos.x * cos_y + local_pos.z * sin_y;
    let rz = -local_pos.x * sin_y + local_pos.z * cos_y;
    var p_local = vec3<f32>(rx * u_scale, local_pos.y * u_scale * h_scale, rz * u_scale);

    let nx = local_normal.x * cos_y + local_normal.z * sin_y;
    let nz = -local_normal.x * sin_y + local_normal.z * cos_y;
    var n_world = normalize(vec3<f32>(nx, local_normal.y, nz));

    // Quadratic wind bend keeps roots strictly pinned (tip_factor == 0 -> bend == 0).
    let t = clamp(tip_factor, 0.0, 1.0);
    let tw = fol.wind_dir_strength_time.w;
    let gust = fol.wind_freq_gust_cel_sub.y;
    let wave = sin(phase - tw) + gust * sin(phase * 2.13 - tw * 1.73) * 0.45;
    let bend_w = (t * t) / stiff;
    let wind_disp = wave * fol.wind_dir_strength_time.z * bend_w;
    let wind_dir = fol.wind_dir_strength_time.xy;

    p_local.x = p_local.x + wind_dir.x * wind_disp;
    p_local.z = p_local.z + wind_dir.y * wind_disp;
    p_local.y = p_local.y - abs(wind_disp) * 0.24;

    // Interactive spherical player/object trample bending (3D spherical distance + XZ radial push).
    let tr_rad = fol.trample_rel_radius.w;
    if (tr_rad > 0.01) {
        let delta_3d = base_rel - fol.trample_rel_radius.xyz;
        let dist = length(delta_3d);
        let delta_xz = delta_3d.xz;
        let dist_xz = length(delta_xz);
        if (dist < tr_rad) {
            let fall = 1.0 - dist / tr_rad;
            let push = fall * fall * fol.trample_hdr_shadow_fog.x * t;
            let push_dir = select(vec2<f32>(1.0, 0.0), delta_xz / max(dist_xz, 1e-4), dist_xz > 1e-4);
            p_local.x = p_local.x + push_dir.x * push * 0.85 * u_scale;
            p_local.z = p_local.z + push_dir.y * push * 0.85 * u_scale;
            p_local.y = p_local.y * max(1.0 - push * 0.72, 0.14);
            n_world = normalize(n_world + vec3<f32>(push_dir.x, 0.3, push_dir.y) * push);
        }
    }

    let rel_world = base_rel + p_local;
    let view_pos = (frame.view * vec4<f32>(rel_world, 1.0)).xyz;
    let clip_pos = frame.view_proj * vec4<f32>(rel_world, 1.0);

    var out: FolVsOut;
    out.clip_pos = clip_pos;
    out.rel_world = rel_world;
    out.view_pos = view_pos;
    out.world_normal = n_world;
    out.tint_tip = vec4<f32>(inst_tint_stiff.xyz, t);
    return out;
}

fn fol_sample_tile(
    light_clip: vec4<f32>,
    tile_offset: vec2<f32>,
    bias: f32,
    texel_half: f32,
) -> vec2<f32> {
    let proj = light_clip.xyz / max(abs(light_clip.w), 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    let in_bounds = uv.x >= 0.004 && uv.x <= 0.996 && uv.y >= 0.004 && uv.y <= 0.996 && depth >= 0.0 && depth <= 1.0;
    let pad = 2.0 * texel_half;
    let au = clamp(tile_offset.x + uv.x * 0.5, tile_offset.x + pad, tile_offset.x + 0.5 - pad);
    let av = clamp(tile_offset.y + uv.y * 0.5, tile_offset.y + pad, tile_offset.y + 0.5 - pad);
    let ref_d = clamp(depth - bias, 0.0, 1.0);
    let lit = textureSampleCompare(shadow_map, shadow_sampler, vec2<f32>(au, av), ref_d);
    return vec2<f32>(select(1.0, lit, in_bounds), select(0.0, 1.0, in_bounds));
}

fn fol_sample_csm(rel_world: vec3<f32>, view_d: f32) -> f32 {
    let texel_half = frame.viewport_cluster.w * 0.5;
    let p4 = vec4<f32>(rel_world, 1.0);
    let c0 = fol_sample_tile(frame.light_view_projs[0] * p4, vec2<f32>(0.0, 0.0), 0.0025, texel_half);
    let c1 = fol_sample_tile(frame.light_view_projs[1] * p4, vec2<f32>(0.5, 0.0), 0.0035, texel_half);
    let c2 = fol_sample_tile(frame.light_view_projs[2] * p4, vec2<f32>(0.0, 0.5), 0.0048, texel_half);
    let c3 = fol_sample_tile(frame.light_view_projs[3] * p4, vec2<f32>(0.5, 0.5), 0.0062, texel_half);

    let s0 = max(frame.csm_params.x, 0.5);
    let s1 = max(frame.csm_params.y, s0 + 0.5);
    let s2 = max(frame.csm_params.z, s1 + 0.5);
    let max_d = max(frame.csm_params.w, s2 + 0.5);

    var lit = 1.0;
    lit = select(lit, c3.x, view_d < max_d && c3.y > 0.5);
    lit = select(lit, c2.x, view_d < s2 && c2.y > 0.5);
    lit = select(lit, c1.x, view_d < s1 && c1.y > 0.5);
    lit = select(lit, c0.x, view_d < s0 && c0.y > 0.5);
    let fade = smoothstep(max_d * 0.88, max_d, view_d);
    let raw_shadow = mix(lit, 1.0, fade);
    return mix(1.0, raw_shadow, frame.sun_color_shadow.w * fol.trample_hdr_shadow_fog.z);
}

fn fol_eval_sh_l2(n: vec3<f32>) -> vec3<f32> {
    let c = frame.sh_irradiance;
    var r = c[0].xyz * 0.282095;
    r = r + c[1].xyz * (0.488603 * n.y);
    r = r + c[2].xyz * (0.488603 * n.z);
    r = r + c[3].xyz * (0.488603 * n.x);
    r = r + c[4].xyz * (1.092548 * n.x * n.y);
    r = r + c[5].xyz * (1.092548 * n.y * n.z);
    r = r + c[6].xyz * (0.315392 * (3.0 * n.z * n.z - 1.0));
    r = r + c[7].xyz * (1.092548 * n.x * n.z);
    r = r + c[8].xyz * (0.546274 * (n.x * n.x - n.y * n.y));
    return max(r, vec3<f32>(0.0));
}

@fragment
fn fs_foliage(in: FolVsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let tip_t = clamp(in.tint_tip.w, 0.0, 1.0);
    let base_n = normalize(in.world_normal);
    let n = select(-base_n, base_n, is_front);
    let sun_dir = normalize(frame.sun_dir_intensity.xyz);
    var view_dir: vec3<f32>;
    if (frame.debug_params.y < 0.5) {
        view_dir = normalize(-in.rel_world);
    } else if (frame.debug_params.y < 1.5) {
        view_dir = normalize(vec3<f32>(frame.view[0].z, frame.view[1].z, frame.view[2].z));
    } else {
        view_dir = normalize(vec3<f32>(frame.debug_params.z, 1.0, frame.debug_params.w));
    }
    let view_d = max(-in.view_pos.z, 0.0);

    let shadow = fol_sample_csm(in.rel_world, view_d);

    let grad_col = mix(fol.root_color_ao.xyz, fol.tip_color_pad.xyz, tip_t);
    let ao = mix(fol.root_color_ao.w, 1.0, tip_t);
    let albedo = grad_col * in.tint_tip.xyz;

    // Soft wrap diffuse lighting (or crisp 2-band stylized cel).
    let raw_ndotl = clamp(dot(n, sun_dir) * 0.65 + 0.35, 0.0, 1.0);
    let cel_ndotl = mix(0.28, 1.0, smoothstep(0.42, 0.48, raw_ndotl * shadow));
    let diff_term = select(raw_ndotl * shadow, cel_ndotl, fol.wind_freq_gust_cel_sub.z > 0.5);

    let sun_rgb = frame.sun_color_shadow.xyz * frame.sun_dir_intensity.w;
    let direct = albedo * sun_rgb * (diff_term * 0.68);

    // Warm backlit solar subsurface translucency glowing through thin grass tips.
    let back_dot = pow(max(dot(-view_dir, sun_dir), 0.0), 3.0);
    let sss = albedo * sun_rgb * (back_dot * fol.wind_freq_gust_cel_sub.w * tip_t * shadow * 0.75);

    // Order-2 Spherical Harmonics ambient sky/ground bounce modulated by root AO.
    let ambient = albedo * fol_eval_sh_l2(n) * (ao * 0.75);

    var lit_rgb = direct + sss + ambient;

    // Camera-relative analytical exponential height-fog line integral matching Forward+ (`ADR-0010` M6).
    let fog_density = frame.fog_color_density.w;
    if (fog_density > 0.0) {
        let dist = length(in.rel_world);
        let fog_start = max(frame.fog_params.x, 0.0);
        let eff_dist = max(dist - fog_start, 0.0);
        if (eff_dist > 0.0) {
            let ray_dir = select(vec3<f32>(0.0, 0.0, -1.0), in.rel_world / dist, dist > 1e-6);
            let k_h = max(frame.fog_params.z, 0.0);
            let y0 = fog_start * ray_dir.y - frame.fog_params.y;
            let y1 = in.rel_world.y - frame.fog_params.y;
            let a0 = k_h * y0;
            let a1 = k_h * y1;
            let a_min = clamp(min(a0, a1), -40.0, 80.0);
            let abs_u = abs(a1 - a0);
            let taylor = 1.0 - abs_u * (0.5 - abs_u * (0.16666667 - abs_u * 0.041666668));
            let closed = (1.0 - exp(-min(abs_u, 80.0))) / max(abs_u, 1e-5);
            let expm1_term = select(closed, taylor, abs_u <= 0.05);
            let tau = clamp(fog_density * eff_dist * exp(-a_min) * expm1_term, 0.0, 80.0);
            let fog_f = clamp(1.0 - exp(-tau), 0.0, clamp(frame.fog_params.w, 0.0, 1.0));
            let fog_sun = pow(max(dot(ray_dir, sun_dir), 0.0), 8.0) * max(frame.fog_sun_scatter.w, 0.0);
            let fog_col = frame.fog_color_density.xyz + frame.fog_sun_scatter.xyz * fog_sun;
            lit_rgb = mix(lit_rgb, fog_col, fog_f);
        }
    }

    return vec4<f32>(lit_rgb * fol.trample_hdr_shadow_fog.y, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foliage_scatter_respects_slope_altitude_and_100km_wind_phase_invariance() {
        let terrain0 =
            Heightfield3d::generate_procedural_hills(17, 17, 1.0, [0.0, 0.0, 0.0], 3.5, 42);
        let terrain_far = Heightfield3d::generate_procedural_hills(
            17,
            17,
            1.0,
            [100_000.0, -5_000.0, 100_000.0],
            3.5,
            42,
        );

        let cfg0 = FoliageScatterConfig3d {
            count: 200,
            seed: 99,
            min_height_world: 0.2,
            max_height_world: 3.0,
            max_slope: 0.40,
            ..FoliageScatterConfig3d::default()
        };
        let mut cfg_far = cfg0;
        cfg_far.min_height_world -= 5_000.0;
        cfg_far.max_height_world -= 5_000.0;

        let f0 = FoliageField3d::scatter_on_heightfield(&terrain0, &cfg0);
        let f_far = FoliageField3d::scatter_on_heightfield(&terrain_far, &cfg_far);
        assert!(
            f0.instances.len() >= 50,
            "must scatter tufts on gentle slopes"
        );
        assert_eq!(f0.instances.len(), f_far.instances.len());
        assert_eq!(f0.state_digest_u64(), f_far.state_digest_u64());

        // Verify every scattered instance obeys slope & altitude constraints.
        for inst in &f0.instances {
            let h = terrain0
                .sample_height_world(inst.position_world[0], inst.position_world[2])
                .unwrap();
            let s = terrain0
                .slope_at_world(inst.position_world[0], inst.position_world[2])
                .unwrap();
            assert!(h >= cfg0.min_height_world && h <= cfg0.max_height_world);
            assert!(s <= cfg0.max_slope);
        }

        // Verify GPU packed uniform & instance bytes are 100% bit-identical at +100 km!
        let cam0 = Camera3d::default();
        let cam_far = Camera3d {
            position_world: [
                cam0.position_world[0] + 100_000.0,
                cam0.position_world[1] - 5_000.0,
                cam0.position_world[2] + 100_000.0,
            ],
            target_world: [
                cam0.target_world[0] + 100_000.0,
                cam0.target_world[1] - 5_000.0,
                cam0.target_world[2] + 100_000.0,
            ],
            ..cam0
        };
        let u0 = f0.to_uniform(&cam0, 1.0, true, 0.0);
        let u_far = f_far.to_uniform(&cam_far, 1.0, true, -5_000.0);
        assert_eq!(bytemuck::bytes_of(&u0), bytemuck::bytes_of(&u_far));

        let g0 = f0.pack_instance_gpu(&f0.instances[0], &cam0);
        let g_far = f_far.pack_instance_gpu(&f_far.instances[0], &cam_far);
        assert_eq!(bytemuck::bytes_of(&g0), bytemuck::bytes_of(&g_far));

        // Verify root pinned at tip_t=0 and trample bends blade radially outward at tip_t=1.
        let mut trampled = f0.clone();
        trampled.wind_strength = 0.0;
        let sample = trampled.instances[0];
        assert_eq!(
            trampled.evaluate_wind_offset_cpu(&sample, 0.0),
            [0.0, 0.0, 0.0]
        );
        trampled.trample_world = Some([
            sample.position_world[0] - 0.4,
            sample.position_world[1],
            sample.position_world[2],
        ]);
        let disp = trampled.evaluate_wind_offset_cpu(&sample, 1.0);
        assert!(
            disp[0] > 0.3 && disp[1] < -0.2,
            "trample must push blade +X and downward: {disp:?}"
        );

        let (v, idx) = generate_grass_tuft_mesh_3d();
        assert_eq!(v.len(), 21);
        assert_eq!(idx.len(), 45);
    }
}
