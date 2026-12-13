//! Camera-relative `f64` 3D animated Gerstner water surface with depth-based Beer-Lambert
//! absorption, automatic 3D coastline contact foam, Schlick Fresnel octahedral IBL reflection,
//! and CPU wave-height/normal evaluation for buoyant physics.
//!
//! - **Zero `wgpu` dependency, `#![forbid(unsafe_code)]`, `ShaderTier::WebGl2Compat` (GLSL ES 3.00
//!   clean):** works identically across Mesa Vulkan (`Tier3`), Chromium WebGPU (`Tier2`), Mesa GL,
//!   and Chromium WebGL2 (`Tier0`), under both MSAA 4x and MSAA 1x.
//! - **100% `+100 km` bit-identical:** water center is authored in `f64`, translated relative to
//!   [`Camera3d::position_world`], and Gerstner wave phases evaluate in plane-local meters so giant
//!   world offsets never suffer `f32` phase quantization.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::camera3d::{Camera3d, ProjectionMode3d};

/// Default grid subdivisions per axis for the GPU Gerstner water surface (`48 x 48` quads).
pub const WATER_3D_GRID_SEGMENTS: u32 = 48;

/// Maximum water planes drawn per frame.
pub const MAX_WATER_PLANES_3D: u32 = 8;

/// One directional Gerstner wave component contributing to 3D water displacement and normals.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaterWave3d {
    /// Horizontal travel direction `[dx, dz]` (normalized automatically).
    pub direction_xz: [f32; 2],
    /// Vertical wave crest amplitude in meters (`0.0` disables this wave).
    pub amplitude_m: f32,
    /// Wavelength in meters (`>= 0.25`).
    pub wavelength_m: f32,
    /// Gerstner horizontal trochoid steepness (`0.0..=0.45`, clamped to prevent self-folding loops).
    pub steepness: f32,
    /// Phase speed multiplier (`1.0` = deep-water gravity dispersion `sqrt(9.81 * k)`).
    pub speed_scale: f32,
    /// Initial phase offset in radians.
    pub phase_offset: f32,
}

impl WaterWave3d {
    /// Normalized 2D wave travel direction `(dx, dz)` (safe against non-finite or `f32`-overflowing inputs).
    #[must_use]
    pub fn normalized_dir(&self) -> [f32; 2] {
        let [x, z] = self.direction_xz;
        if !x.is_finite() || !z.is_finite() {
            return [1.0, 0.0];
        }
        let (xd, zd) = (f64::from(x), f64::from(z));
        let max_abs = xd.abs().max(zd.abs());
        if max_abs <= 0.0 {
            return [1.0, 0.0];
        }
        let (sx, sz) = (xd / max_abs, zd / max_abs);
        let len = sx.hypot(sz);
        if len.is_finite() && len > 0.0 {
            #[allow(clippy::cast_possible_truncation)]
            [(sx / len) as f32, (sz / len) as f32]
        } else {
            [1.0, 0.0]
        }
    }

    /// Wave number `k = 2*pi / wavelength` (sanitizing non-finite or sub-minimum wavelengths).
    #[must_use]
    pub fn wave_number(&self) -> f32 {
        let wl = if self.wavelength_m.is_finite() {
            self.wavelength_m.clamp(0.25, 10_000.0)
        } else {
            4.0
        };
        std::f32::consts::TAU / wl
    }

    /// Angular frequency `omega = sqrt(9.81 * k) * speed_scale` (sanitizing non-finite speeds).
    #[must_use]
    pub fn angular_speed(&self) -> f32 {
        let spd = if self.speed_scale.is_finite() {
            self.speed_scale.clamp(0.0, 64.0)
        } else {
            1.0
        };
        (9.81_f32 * self.wave_number()).sqrt() * spd
    }
}

/// Authored 3D Gerstner ocean/lake/river water plane in double-precision world coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaterPlane3d {
    /// Center of the water plane in `f64` world coordinates (`y` = calm sea level).
    pub center_world: [f64; 3],
    /// Half-extents `(half_x, half_z)` in meters.
    pub half_extents_xz: [f32; 2],
    /// Deterministic simulation time in seconds driving wave motion and foam animation.
    pub time_sec: f32,
    /// Shallow turquoise water linear RGB + minimum shoreline opacity (`0.0..=1.0`).
    pub shallow_rgba: [f32; 4],
    /// Deep ocean navy linear RGB + deep water opacity (`0.0..=1.0`).
    pub deep_rgba: [f32; 4],
    /// Shoreline contact foam linear RGB.
    pub foam_rgb: [f32; 3],
    /// Water depth threshold (in linear view meters) below which contact shoreline foam appears.
    pub foam_depth_m: f32,
    /// Beer-Lambert optical absorption rate (`1/m`, controls shallow -> deep color transition).
    pub absorption_rate: f32,
    /// Sun specular highlight exponent (default `96.0`).
    pub specular_power: f32,
    /// Sun specular HDR glint multiplier (default `2.6`, feeds HDR Bloom).
    pub specular_intensity: f32,
    /// Octahedral environment IBL Fresnel reflection strength (`0.0..=1.5`, default `1.0`).
    pub ibl_reflection_strength: f32,
    /// Effective surface roughness (`0.02..=0.5`, selects specular IBL mip level).
    pub roughness: f32,
    /// When `true`, quantizes wave shading and foam into crisp stylized Cel bands.
    pub stylized_cel: bool,
    /// Four directional Gerstner wave layers.
    pub waves: [WaterWave3d; 4],
}

impl Default for WaterPlane3d {
    fn default() -> Self {
        Self {
            center_world: [0.0, 0.0, 0.0],
            half_extents_xz: [12.0, 12.0],
            time_sec: 0.0,
            shallow_rgba: [0.06, 0.56, 0.58, 0.52],
            deep_rgba: [0.015, 0.09, 0.22, 0.94],
            foam_rgb: [0.92, 0.97, 1.0],
            foam_depth_m: 1.15,
            absorption_rate: 0.55,
            specular_power: 96.0,
            specular_intensity: 2.6,
            ibl_reflection_strength: 1.0,
            roughness: 0.08,
            stylized_cel: false,
            waves: [
                WaterWave3d {
                    direction_xz: [0.85, 0.52],
                    amplitude_m: 0.14,
                    wavelength_m: 5.2,
                    steepness: 0.28,
                    speed_scale: 1.0,
                    phase_offset: 0.0,
                },
                WaterWave3d {
                    direction_xz: [-0.42, 0.91],
                    amplitude_m: 0.09,
                    wavelength_m: 3.1,
                    steepness: 0.24,
                    speed_scale: 1.1,
                    phase_offset: 1.3,
                },
                WaterWave3d {
                    direction_xz: [0.96, -0.28],
                    amplitude_m: 0.05,
                    wavelength_m: 1.9,
                    steepness: 0.18,
                    speed_scale: 1.25,
                    phase_offset: 2.7,
                },
                WaterWave3d {
                    direction_xz: [-0.74, -0.67],
                    amplitude_m: 0.03,
                    wavelength_m: 1.15,
                    steepness: 0.15,
                    speed_scale: 1.35,
                    phase_offset: 4.1,
                },
            ],
        }
    }
}

impl WaterPlane3d {
    /// Evaluates the exact Gerstner displaced surface height (`f64` world Y) and unit analytical
    /// surface normal at `(world_x, world_z)` — bit-consistent with [`WATER_3D_WGSL`] for buoyant
    /// physics, floating boats, and swimming characters (invariant at `+100 km`).
    #[must_use]
    pub fn sample_height_and_normal_world(&self, world_x: f64, world_z: f64) -> (f64, [f32; 3]) {
        let cx = if self.center_world[0].is_finite() {
            self.center_world[0]
        } else {
            0.0
        };
        let cy = if self.center_world[1].is_finite() {
            self.center_world[1]
        } else {
            0.0
        };
        let cz = if self.center_world[2].is_finite() {
            self.center_world[2]
        } else {
            0.0
        };
        let wx = if world_x.is_finite() { world_x } else { cx };
        let wz = if world_z.is_finite() { world_z } else { cz };
        let lx = wx - cx;
        let lz = wz - cz;
        let (disp, normal) = self.evaluate_gerstner_local_f64(lx, lz);
        (cy + f64::from(disp.y), normal.to_array())
    }

    /// Evaluates the exact 4-wave Gerstner displacement vector and analytical unit normal at
    /// plane-local coordinates `(local_x, local_z)` in meters.
    #[must_use]
    pub fn evaluate_gerstner_local(&self, local_x: f32, local_z: f32) -> (Vec3, Vec3) {
        let lx = if local_x.is_finite() {
            f64::from(local_x.clamp(-1.0e6, 1.0e6))
        } else {
            0.0
        };
        let lz = if local_z.is_finite() {
            f64::from(local_z.clamp(-1.0e6, 1.0e6))
        } else {
            0.0
        };
        self.evaluate_gerstner_local_f64(lx, lz)
    }

    fn evaluate_gerstner_local_f64(&self, local_x: f64, local_z: f64) -> (Vec3, Vec3) {
        let lx = if local_x.is_finite() { local_x } else { 0.0 };
        let lz = if local_z.is_finite() { local_z } else { 0.0 };
        let clean_time_f64 = if self.time_sec.is_finite() {
            f64::from(self.time_sec)
        } else {
            0.0
        };
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        let mut dz = 0.0f32;

        // Tangent along +X and Bitangent along +Z
        let mut tx = 1.0f32;
        let mut ty = 0.0f32;
        let mut tz = 0.0f32;

        let mut bx = 0.0f32;
        let mut by = 0.0f32;
        let mut bz = 1.0f32;

        // Enforce the Gerstner Jacobian non-folding bound `sum_i (q_i * k_i * A_i) <= 0.92 < 1.0`
        // so steep waves never invert surface tangents into upside-down normals.
        let total_qwa: f64 = self
            .waves
            .iter()
            .map(|w| {
                let amp = if w.amplitude_m.is_finite() {
                    w.amplitude_m.clamp(0.0, 64.0)
                } else {
                    0.0
                };
                if amp <= 1e-6 {
                    return 0.0;
                }
                let q = if w.steepness.is_finite() {
                    w.steepness.clamp(0.0, 0.45)
                } else {
                    0.0
                };
                f64::from(q) * f64::from(w.wave_number()) * f64::from(amp)
            })
            .sum();
        #[allow(clippy::cast_possible_truncation)]
        let q_scale = if total_qwa > 0.92 {
            (0.92 / total_qwa) as f32
        } else {
            1.0
        };

        for w in &self.waves {
            let amp = if w.amplitude_m.is_finite() {
                w.amplitude_m.clamp(0.0, 64.0)
            } else {
                0.0
            };
            if amp <= 1e-6 {
                continue;
            }
            let dir = w.normalized_dir();
            let k = w.wave_number();
            let omega = w.angular_speed();
            let q = if w.steepness.is_finite() {
                w.steepness.clamp(0.0, 0.45) * q_scale
            } else {
                0.0
            };
            let ph_off = if w.phase_offset.is_finite() {
                f64::from(w.phase_offset).rem_euclid(std::f64::consts::TAU)
            } else {
                0.0
            };
            let k_d = f64::from(k);
            let wl_d = (std::f64::consts::TAU / k_d).max(0.25);
            let lx_mod = lx.rem_euclid(wl_d * 1024.0);
            let lz_mod = lz.rem_euclid(wl_d * 1024.0);
            let spatial = (k_d
                * (f64::from(dir[0]) * (if lx.abs() > 1.0e200 { lx_mod } else { lx })
                    + f64::from(dir[1]) * (if lz.abs() > 1.0e200 { lz_mod } else { lz })))
            .rem_euclid(std::f64::consts::TAU);
            let temporal =
                (-f64::from(omega) * clean_time_f64 + ph_off).rem_euclid(std::f64::consts::TAU);
            let phase = (spatial + temporal).rem_euclid(std::f64::consts::TAU);
            #[allow(clippy::cast_possible_truncation)]
            let (s, c) = (phase as f32).sin_cos();

            // Horizontal trochoid displacement is scaled by q / k (bounded by q * amp).
            let h_disp = q * amp;
            dx += dir[0] * h_disp * c;
            dy += amp * s;
            dz += dir[1] * h_disp * c;

            let wa = k * amp;
            let qwa = q * wa;
            tx -= dir[0] * dir[0] * qwa * s;
            ty += dir[0] * wa * c;
            tz -= dir[0] * dir[1] * qwa * s;

            bx -= dir[0] * dir[1] * qwa * s;
            by += dir[1] * wa * c;
            bz -= dir[1] * dir[1] * qwa * s;
        }

        let t_vec = Vec3::new(tx, ty, tz);
        let b_vec = Vec3::new(bx, by, bz);
        // Right-handed Y-up: cross(+Z bitangent, +X tangent) = +Y upward normal!
        let cross = b_vec.cross(t_vec);
        let normal = if cross.is_finite() {
            cross.normalize_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        (Vec3::new(dx, dy, dz), normal)
    }

    /// Packs this water plane into its 240-byte GPU uniform [`Water3dUniform`] assuming
    /// [`ProjectionMode3d::Perspective`].
    #[must_use]
    pub fn to_uniform(
        &self,
        camera: &Camera3d,
        width: u32,
        height: u32,
        far: f32,
        hdr_encode_scale: f32,
    ) -> Water3dUniform {
        self.to_uniform_with_projection(
            camera,
            ProjectionMode3d::Perspective,
            width,
            height,
            far,
            hdr_encode_scale,
        )
    }

    /// Packs this water plane into its 240-byte GPU uniform [`Water3dUniform`] across
    /// [`ProjectionMode3d::Perspective`], [`ProjectionMode3d::Orthographic`], and
    /// [`ProjectionMode3d::Oblique2p5d`].
    #[must_use]
    pub fn to_uniform_with_projection(
        &self,
        camera: &Camera3d,
        projection: ProjectionMode3d,
        width: u32,
        height: u32,
        far: f32,
        hdr_encode_scale: f32,
    ) -> Water3dUniform {
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        let safe_center = [
            if self.center_world[0].is_finite() {
                self.center_world[0]
            } else {
                0.0
            },
            if self.center_world[1].is_finite() {
                self.center_world[1]
            } else {
                0.0
            },
            if self.center_world[2].is_finite() {
                self.center_world[2]
            } else {
                0.0
            },
        ];
        let rel = camera.relative_position(safe_center);
        #[allow(clippy::cast_possible_truncation)]
        let wf = (f64::from(width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let hf = (f64::from(height.max(1)) as f32).max(1.0);
        let depth_scale = match projection {
            ProjectionMode3d::Oblique2p5d {
                vertical_size,
                height_range_meters,
            } => {
                let (v_size, h_range) =
                    ProjectionMode3d::sanitized_oblique_params(vertical_size, height_range_meters);
                ((v_size + 4.0 * h_range) * std::f32::consts::FRAC_1_SQRT_2).clamp(1.0, 1_000_000.0)
            }
            ProjectionMode3d::Perspective | ProjectionMode3d::Orthographic { .. } => {
                clean(far, 1.0, 1_000_000.0, 80.0)
            }
        };
        let clean_time_f64 = if self.time_sec.is_finite() {
            f64::from(self.time_sec)
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation)]
        let foam_time = clean_time_f64.rem_euclid(std::f64::consts::TAU * 256.0) as f32;
        let total_qwa: f64 = self
            .waves
            .iter()
            .map(|w| {
                let amp = clean(w.amplitude_m, 0.0, 64.0, 0.0);
                if amp <= 1e-6 {
                    return 0.0;
                }
                let q = clean(w.steepness, 0.0, 0.45, 0.0);
                f64::from(q) * f64::from(w.wave_number()) * f64::from(amp)
            })
            .sum();
        #[allow(clippy::cast_possible_truncation)]
        let q_scale = if total_qwa > 0.92 {
            (0.92 / total_qwa) as f32
        } else {
            1.0
        };
        let mut wave_geom = [[0.0f32; 4]; 4];
        let mut wave_kin = [[0.0f32; 4]; 4];
        for (i, w) in self.waves.iter().enumerate() {
            let d = w.normalized_dir();
            let amp = clean(w.amplitude_m, 0.0, 64.0, 0.0);
            let omega = w.angular_speed();
            let ph_off_f64 = if w.phase_offset.is_finite() {
                f64::from(w.phase_offset).rem_euclid(std::f64::consts::TAU)
            } else {
                0.0
            };
            #[allow(clippy::cast_possible_truncation)]
            let prewrapped_phase = (ph_off_f64 - f64::from(omega) * clean_time_f64)
                .rem_euclid(std::f64::consts::TAU) as f32;
            wave_geom[i] = [d[0], d[1], amp, w.wave_number()];
            // Pre-fold `-omega * t` in `f64` into `wave_kin[i][2]` and zero `wave_kin[i][1]` so
            // `WATER_3D_WGSL` never multiplies large `omega * t` in `f32`!
            wave_kin[i] = [
                clean(w.steepness, 0.0, 0.45, 0.0) * q_scale,
                0.0,
                prewrapped_phase,
                0.0,
            ];
        }
        Water3dUniform {
            origin_hx: [
                rel.x,
                rel.y,
                rel.z,
                clean(self.half_extents_xz[0], 0.25, 100_000.0, 12.0),
            ],
            size_time_scale: [
                clean(self.half_extents_xz[1], 0.25, 100_000.0, 12.0),
                foam_time,
                clean(hdr_encode_scale, 1e-4, 64.0, 1.0),
                if self.stylized_cel { 1.0 } else { 0.0 },
            ],
            screen_far_foam: [
                1.0 / wf,
                1.0 / hf,
                depth_scale,
                clean(self.foam_depth_m, 0.0, 64.0, 1.15),
            ],
            shallow_rgba: [
                clean(self.shallow_rgba[0], 0.0, 16.0, 0.06),
                clean(self.shallow_rgba[1], 0.0, 16.0, 0.56),
                clean(self.shallow_rgba[2], 0.0, 16.0, 0.58),
                clean(self.shallow_rgba[3], 0.0, 1.0, 0.52),
            ],
            deep_rgba: [
                clean(self.deep_rgba[0], 0.0, 16.0, 0.015),
                clean(self.deep_rgba[1], 0.0, 16.0, 0.09),
                clean(self.deep_rgba[2], 0.0, 16.0, 0.22),
                clean(self.deep_rgba[3], 0.0, 1.0, 0.94),
            ],
            foam_absorb: [
                clean(self.foam_rgb[0], 0.0, 16.0, 0.92),
                clean(self.foam_rgb[1], 0.0, 16.0, 0.97),
                clean(self.foam_rgb[2], 0.0, 16.0, 1.0),
                clean(self.absorption_rate, 0.01, 64.0, 0.55),
            ],
            optical_params: [
                clean(self.specular_power, 4.0, 512.0, 96.0),
                clean(self.specular_intensity, 0.0, 64.0, 2.6),
                clean(self.ibl_reflection_strength, 0.0, 2.0, 1.0),
                clean(self.roughness, 0.02, 0.8, 0.08),
            ],
            wave_geom,
            wave_kin,
        }
    }

    /// Deterministic pointer-width-independent 64-bit FNV-1a digest of this water plane.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let mix_f64 = |h: &mut u64, v: f64| {
            let bits = if v == 0.0 {
                0.0_f64.to_bits()
            } else if v.is_nan() {
                0x7ff8_0000_0000_0000_u64
            } else {
                v.to_bits()
            };
            mix(h, &bits.to_le_bytes());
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
        for c in self.center_world {
            mix_f64(&mut h, c);
        }
        for v in [
            self.half_extents_xz[0],
            self.half_extents_xz[1],
            self.time_sec,
            self.shallow_rgba[0],
            self.shallow_rgba[1],
            self.shallow_rgba[2],
            self.shallow_rgba[3],
            self.deep_rgba[0],
            self.deep_rgba[1],
            self.deep_rgba[2],
            self.deep_rgba[3],
            self.foam_rgb[0],
            self.foam_rgb[1],
            self.foam_rgb[2],
            self.foam_depth_m,
            self.absorption_rate,
            self.specular_power,
            self.specular_intensity,
            self.ibl_reflection_strength,
            self.roughness,
        ] {
            mix_f32(&mut h, v);
        }
        mix(&mut h, &[u8::from(self.stylized_cel)]);
        for w in &self.waves {
            for v in [
                w.direction_xz[0],
                w.direction_xz[1],
                w.amplitude_m,
                w.wavelength_m,
                w.steepness,
                w.speed_scale,
                w.phase_offset,
            ] {
                mix_f32(&mut h, v);
            }
        }
        h
    }
}

/// GPU uniform describing one animated 3D Gerstner water plane (`240` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Water3dUniform {
    /// `[center_rel_x, center_rel_y, center_rel_z, half_size_x]`.
    pub origin_hx: [f32; 4],
    /// `[half_size_z, time_sec, hdr_encode_scale, stylized_cel]`.
    pub size_time_scale: [f32; 4],
    /// `[1.0 / width, 1.0 / height, far_plane, foam_depth_m]`.
    pub screen_far_foam: [f32; 4],
    /// Shallow turquoise linear RGB + shallow opacity.
    pub shallow_rgba: [f32; 4],
    /// Deep water linear RGB + deep opacity.
    pub deep_rgba: [f32; 4],
    /// Foam linear RGB + Beer-Lambert optical absorption rate (`1/m`).
    pub foam_absorb: [f32; 4],
    /// `[spec_power, spec_intensity, ibl_reflect_strength, roughness]`.
    pub optical_params: [f32; 4],
    /// 4 Gerstner waves: `[dir_x, dir_z, amplitude_m, k_rad_per_m]`.
    pub wave_geom: [[f32; 4]; 4],
    /// 4 Gerstner waves: `[steepness, angular_speed, phase_offset, 0.0]`.
    pub wave_kin: [[f32; 4]; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Water3dUniform>() == 240);
};

/// Generates a subdivided unit grid in `[-1, 1] x [-1, 1]` (`(segs + 1)^2` `[f32; 2]` vertices
/// and `segs * segs * 6` CCW Y-up triangle indices) for GPU Gerstner wave tessellation.
#[must_use]
pub fn generate_water_grid_3d(segments: u32) -> (Vec<[f32; 2]>, Vec<u32>) {
    let seg = segments.clamp(4, 96);
    let side = seg + 1;
    let side_f = f32::from(u16::try_from(seg).unwrap_or(48));
    let mut verts = Vec::with_capacity(usize::try_from(side * side).unwrap_or(0));
    for iz in 0..side {
        let vz = (f32::from(u16::try_from(iz).unwrap_or(0)) / side_f) * 2.0 - 1.0;
        for ix in 0..side {
            let vx = (f32::from(u16::try_from(ix).unwrap_or(0)) / side_f) * 2.0 - 1.0;
            verts.push([vx, vz]);
        }
    }
    let mut indices = Vec::with_capacity(usize::try_from(seg * seg * 6).unwrap_or(0));
    for iz in 0..seg {
        for ix in 0..seg {
            let i00 = iz * side + ix;
            let i10 = i00 + 1;
            let i01 = (iz + 1) * side + ix;
            let i11 = i01 + 1;
            // CCW outward +Y winding: (0,0) -> (0,1) -> (1,1) and (0,0) -> (1,1) -> (1,0)
            indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
        }
    }
    (verts, indices)
}

/// 3D Gerstner animated water shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
///
/// Displaces vertices with 4 Gerstner waves, computes exact analytical normals, compares linear
/// depth against `water_prepass_tex` for crisp occlusion + Beer-Lambert absorption + coastline
/// contact foam, and shades via octahedral environment IBL Fresnel reflection + sun specular.
pub const WATER_3D_WGSL: &str = r#"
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

struct Water3dUniform {
    origin_hx: vec4<f32>,
    size_time_scale: vec4<f32>,
    screen_far_foam: vec4<f32>,
    shallow_rgba: vec4<f32>,
    deep_rgba: vec4<f32>,
    foam_absorb: vec4<f32>,
    optical_params: vec4<f32>,
    wave_geom: array<vec4<f32>, 4>,
    wave_kin: array<vec4<f32>, 4>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var<uniform> water: Water3dUniform;
@group(0) @binding(2) var depth_prepass_tex: texture_2d<f32>;
@group(0) @binding(3) var nearest_samp: sampler;
@group(0) @binding(4) var env_prefilter_tex: texture_2d<f32>;
@group(0) @binding(5) var ibl_samp: sampler;

struct WaterVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) local_xz: vec2<f32>,
    @location(3) view_depth: f32,
};

@vertex
fn vs_water(@location(0) grid_xz: vec2<f32>) -> WaterVsOut {
    let lx = grid_xz.x * water.origin_hx.w;
    let lz = grid_xz.y * water.size_time_scale.x;
    let t = water.size_time_scale.y;

    var disp = vec3<f32>(0.0, 0.0, 0.0);
    var tang = vec3<f32>(1.0, 0.0, 0.0);
    var bitang = vec3<f32>(0.0, 0.0, 1.0);

    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let g = water.wave_geom[i];
        let kin = water.wave_kin[i];
        let amp = g.z;
        if (amp > 1e-6) {
            let dir = g.xy;
            let k = g.w;
            let q = kin.x;
            let omega = kin.y;
            let phase = k * (dir.x * lx + dir.y * lz) - omega * t + kin.z;
            let s = sin(phase);
            let c = cos(phase);

            let h_disp = q * amp;
            disp.x = disp.x + dir.x * h_disp * c;
            disp.y = disp.y + amp * s;
            disp.z = disp.z + dir.y * h_disp * c;

            let wa = k * amp;
            let qwa = q * wa;
            tang.x = tang.x - dir.x * dir.x * qwa * s;
            tang.y = tang.y + dir.x * wa * c;
            tang.z = tang.z - dir.x * dir.y * qwa * s;

            bitang.x = bitang.x - dir.x * dir.y * qwa * s;
            bitang.y = bitang.y + dir.y * wa * c;
            bitang.z = bitang.z - dir.y * dir.y * qwa * s;
        }
    }

    let rel_world = vec3<f32>(
        water.origin_hx.x + lx + disp.x,
        water.origin_hx.y + disp.y,
        water.origin_hx.z + lz + disp.z,
    );
    let view_pos = (frame.view * vec4<f32>(rel_world, 1.0)).xyz;

    var out: WaterVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(rel_world, 1.0);
    out.rel_world_pos = rel_world;
    out.world_normal = normalize(cross(bitang, tang));
    out.local_xz = vec2<f32>(lx, lz);
    out.view_depth = select(
        -view_pos.z,
        out.clip_pos.z * water.screen_far_foam.z,
        frame.debug_params.y > 1.5,
    );
    return out;
}

fn oct_encode_water_dir(d_in: vec3<f32>) -> vec2<f32> {
    let d = normalize(d_in);
    let denom = max(abs(d.x) + abs(d.y) + abs(d.z), 1e-6);
    var p = vec2<f32>(d.x / denom, d.z / denom);
    if (d.y < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn decode_ibl_reinhard_water(encoded: vec3<f32>) -> vec3<f32> {
    let c = min(encoded, vec3<f32>(0.992));
    return c / (vec3<f32>(1.0) - c);
}

@fragment
fn fs_water(in: WaterVsOut) -> @location(0) vec4<f32> {
    let screen_uv = in.clip_pos.xy * water.screen_far_foam.xy;
    let pre = textureSampleLevel(depth_prepass_tex, nearest_samp, screen_uv, 0.0);
    let d_norm = pre.b + pre.a / 255.0;
    let far_plane = water.screen_far_foam.z;
    let scene_depth = select(d_norm * far_plane, far_plane * 2.0, d_norm >= 0.994);

    var v_dir: vec3<f32>;
    if (frame.debug_params.y < 0.5) {
        v_dir = normalize(-in.rel_world_pos);
    } else if (frame.debug_params.y < 1.5) {
        v_dir = normalize(vec3<f32>(frame.view[0].z, frame.view[1].z, frame.view[2].z));
    } else {
        v_dir = normalize(vec3<f32>(frame.debug_params.z, 1.0, frame.debug_params.w));
    }
    let n_dir = normalize(in.world_normal);
    let refl_dir = reflect(-v_dir, n_dir);
    let refl_uv = oct_encode_water_dir(refl_dir);
    let env_mip = clamp(water.optical_params.w * 4.0, 0.0, 4.0);
    let env_raw = textureSampleLevel(env_prefilter_tex, ibl_samp, refl_uv, env_mip).rgb;
    let env_hdr = decode_ibl_reinhard_water(env_raw) * water.optical_params.z;

    let depth_diff = scene_depth - in.view_depth;
    if (depth_diff <= 0.0) {
        discard;
    }

    let absorb = 1.0 - exp(-depth_diff * water.foam_absorb.w);
    var absorb_t = clamp(absorb, 0.0, 1.0);
    let is_cel = water.size_time_scale.w > 0.5;
    if (is_cel) {
        absorb_t = select(select(0.0, 0.5, absorb_t > 0.25), 1.0, absorb_t > 0.65);
    }

    let body_rgb = mix(water.shallow_rgba.rgb, water.deep_rgba.rgb, absorb_t);
    let sun_dir = normalize(frame.sun_dir_intensity.xyz);
    let ndotl = max(dot(n_dir, sun_dir), 0.0);
    let diffuse_lit = body_rgb * (
        frame.ground_ambient_hdr_scale.rgb
        + frame.sky_horizon_near.rgb * 0.28
        + frame.sun_color_shadow.rgb * (frame.sun_dir_intensity.w * (0.28 + 0.52 * ndotl))
    );

    // Schlick Fresnel reflection (water F0 = 0.02)
    let ndotv = clamp(dot(n_dir, v_dir), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);
    let refl_mix = clamp(fresnel * 0.88 + 0.08, 0.0, 0.92);
    var rgb = mix(diffuse_lit, env_hdr, refl_mix);

    // Sun specular glitter (HDR > 1.0 feeds Bloom!)
    let half_v = normalize(sun_dir + v_dir);
    let ndoth = max(dot(n_dir, half_v), 0.0);
    var spec = pow(ndoth, water.optical_params.x) * water.optical_params.y;
    if (is_cel) {
        spec = select(0.0, water.optical_params.y * 0.85, spec > 0.35);
    }
    rgb = rgb + frame.sun_color_shadow.rgb * (spec * frame.sun_dir_intensity.w);

    // Contact shoreline foam around intersecting 3D terrain/obstacles
    let foam_d = water.screen_far_foam.w;
    var foam_m = 0.0;
    if (foam_d > 0.01 && depth_diff < foam_d) {
        let t_sec = water.size_time_scale.y;
        let ripple = 0.65 + 0.35 * sin(in.local_xz.x * 3.1 + in.local_xz.y * 2.7 - t_sec * 3.0);
        let foam_band = 1.0 - smoothstep(0.0, foam_d * ripple, depth_diff);
        foam_m = select(foam_band, step(0.38, foam_band), is_cel);
        let foam_lit = water.foam_absorb.rgb
            * (0.45 + 0.55 * frame.sun_color_shadow.rgb * max(frame.sun_dir_intensity.w * 0.5, 0.5));
        rgb = mix(rgb, foam_lit, clamp(foam_m, 0.0, 1.0));
    }

    // Smooth wet shoreline feather + Beer-Lambert opacity
    let base_alpha = mix(water.shallow_rgba.a, water.deep_rgba.a, absorb_t);
    let edge_fade = smoothstep(0.0, 0.14, depth_diff);
    let alpha = clamp(max(base_alpha * edge_fade, foam_m * 0.95), 0.0, 1.0);

    return vec4<f32>(rgb * water.size_time_scale.z, alpha);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gerstner_water_waves_animate_have_upward_normals_and_are_100km_bit_identical() {
        let mut w_origin = WaterPlane3d::default();
        let (y0, n0) = w_origin.sample_height_and_normal_world(1.5, -2.25);
        assert!(n0[1] > 0.7, "water normal must point upward, got {n0:?}");
        assert!(
            (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2] - 1.0).abs() < 1e-4,
            "water normal must be unit length"
        );

        w_origin.time_sec = 1.4;
        let (y1, n1) = w_origin.sample_height_and_normal_world(1.5, -2.25);
        assert!(
            (y1 - y0).abs() > 0.02 || (n1[0] - n0[0]).abs() > 0.02,
            "advancing time_sec must animate Gerstner wave height/normal"
        );

        // +100 km f64 world shift produces bit-identical Water3dUniform AND exact relative height/normal!
        let shift = [100_000.0, -5_000.0, 100_000.0];
        let mut w_far = w_origin;
        w_far.center_world = [
            w_origin.center_world[0] + shift[0],
            w_origin.center_world[1] + shift[1],
            w_origin.center_world[2] + shift[2],
        ];
        let cam_origin = Camera3d::default();
        let cam_far = Camera3d {
            position_world: [
                cam_origin.position_world[0] + shift[0],
                cam_origin.position_world[1] + shift[1],
                cam_origin.position_world[2] + shift[2],
            ],
            target_world: [
                cam_origin.target_world[0] + shift[0],
                cam_origin.target_world[1] + shift[1],
                cam_origin.target_world[2] + shift[2],
            ],
            ..cam_origin
        };
        let u0 = w_origin.to_uniform(&cam_origin, 320, 180, 80.0, 1.0);
        let u_far = w_far.to_uniform(&cam_far, 320, 180, 80.0, 1.0);
        assert_eq!(
            bytemuck::bytes_of(&u0),
            bytemuck::bytes_of(&u_far),
            "Water3dUniform must be bit-identical at +100 km world shift"
        );
        let (y_far, n_far) = w_far.sample_height_and_normal_world(1.5 + shift[0], -2.25 + shift[2]);
        assert!(((y_far - shift[1]) - y1).abs() < 1e-6);
        assert_eq!(n_far, n1);

        let (verts, idx) = generate_water_grid_3d(16);
        assert_eq!(verts.len(), 17 * 17);
        assert_eq!(idx.len(), 16 * 16 * 6);
    }
}
