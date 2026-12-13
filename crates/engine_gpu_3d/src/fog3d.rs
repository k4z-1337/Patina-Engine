//! Singularity-free analytical 3D exponential height-fog line integral and CPU reference oracle
//! (`ADR-0010` Milestone `M6` / `engine_mesh::evaluate_exponential_height_fog_cpu` parity).
//!
//! Integrates $\sigma(y) = \sigma_0 \exp(-k_h (y - y_{\text{base}}))$ along $P(t) = C + t D$
//! over $t \in [t_{\text{start}}, d]$ by factoring out the lower-altitude endpoint
//! $a_{\min} = \min(a_0, a_1)$ and $|u| = |a_1 - a_0| \ge 0$:
//! $$\tau = \sigma_0 \cdot \Delta t \cdot e^{-a_{\min}} \cdot \frac{1 - e^{-|u|}}{|u|}$$
//! using a 4-term Horner Taylor expansion on $|u| \le 0.05$ so near-horizontal rays never hit
//! `0 / 0` or `f32` subtractive cancellation (`< 1` `f32` ULP across the `0.05` seam), and high
//! altitudes never produce `0 * Inf = NaN`.

use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera3d::{Fog3dSettings, f64_to_f32_camera_rel};

#[inline]
fn sanitize_range_3d(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_vec3_nonneg_3d(v: Vec3) -> Vec3 {
    Vec3::new(
        sanitize_range_3d(v.x, 0.0, 1.0e6, 0.0),
        sanitize_range_3d(v.y, 0.0, 1.0e6, 0.0),
        sanitize_range_3d(v.z, 0.0, 1.0e6, 0.0),
    )
}

/// Exact IEC 61966-2-1 sRGB `[0, 1]` channel to linear light conversion.
#[inline]
#[must_use]
pub fn srgb_channel_to_linear_3d(srgb: f32) -> f32 {
    let s = sanitize_range_3d(srgb, 0.0, 1.0, 0.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let lin = ((f64::from(s) + 0.055) / 1.055).powf(2.4) as f32;
        lin
    }
}

/// Exact IEC 61966-2-1 linear light `[0, 1]` channel to sRGB conversion.
#[inline]
#[must_use]
pub fn linear_channel_to_srgb_3d(linear: f32) -> f32 {
    let l = sanitize_range_3d(linear, 0.0, 1.0, 0.0);
    if l <= 0.003_130_8 {
        l * 12.92
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let s = (1.055 * f64::from(l).powf(1.0 / 2.4) - 0.055) as f32;
        s.clamp(0.0, 1.0)
    }
}

/// Singularity-free evaluation of $(1 - e^{-|u|}) / |u|$ for $|u| \ge 0$.
#[inline]
#[must_use]
pub fn expm1_neg_abs_over_abs_3d(abs_u: f32) -> f32 {
    if !abs_u.is_finite() || abs_u < 0.0 {
        return 0.0;
    }
    if abs_u <= 0.05 {
        1.0 - abs_u * (0.5 - abs_u * ((1.0 / 6.0) - abs_u * (1.0 / 24.0)))
    } else {
        let num = 1.0 - (-f64::from(abs_u.min(80.0))).exp();
        #[allow(clippy::cast_possible_truncation)]
        let out = (num / f64::from(abs_u)) as f32;
        out
    }
}

/// Analytical 3D exponential height-fog configuration (`ADR-0010` `M6` / `engine_mesh::HeightFogEvalParams3d` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeightFogSettings3d {
    /// Whether height fog is active.
    pub enabled: bool,
    /// Maximum base extinction $\sigma_{\max}$ in $\text{m}^{-1}$ (`0.0..=10.0`, default `0.045`).
    pub max_extinction: f32,
    /// Reference Y-up altitude $y_{\text{base}}$ in metres (`-10_000.0..=10_000.0`, default `0.0`).
    pub base_height_m: f32,
    /// Exponential vertical decay rate $k_h$ in $\text{m}^{-1}$ (`0.0..=50.0`, default `0.18`).
    pub height_falloff_per_m: f32,
    /// Fog-free near buffer $t_{\text{start}}$ in metres (`0.0..=10_000.0`, default `1.5`).
    pub start_distance_m: f32,
    /// Maximum fog opacity cap (`0.0..=1.0`, default `0.95`).
    pub max_opacity: f32,
    /// Optional explicit sRGB `[0, 1]` base inscattering colour override (`None` = follow sky light).
    pub color_override: Option<[f32; 3]>,
    /// sRGB `[0, 1]` atmospheric scatter tint (default `[208/255, 222/255, 240/255]`).
    pub inscatter_tint: [f32; 3],
    /// Diurnal sky horizon irradiance scale (`0.0..=16.0`, default `1.25`).
    pub inscatter_sky_scale: f32,
    /// Additive linear ambient scatter floor (`0.0..=16.0`, default `0.0`).
    pub inscatter_ambient_floor: f32,
    /// Mie forward sun-inscattering strength (`0.0..=16.0`, default `0.35`).
    pub inscatter_sun_strength: f32,
    /// Mie forward sun-inscattering lobe exponent (`1.0..=128.0`, default `8.0`).
    pub inscatter_sun_power: f32,
}

impl Default for HeightFogSettings3d {
    fn default() -> Self {
        Self {
            enabled: true,
            max_extinction: 0.045,
            base_height_m: 0.0,
            height_falloff_per_m: 0.18,
            start_distance_m: 1.5,
            max_opacity: 0.95,
            color_override: None,
            inscatter_tint: [208.0 / 255.0, 222.0 / 255.0, 240.0 / 255.0],
            inscatter_sky_scale: 1.25,
            inscatter_ambient_floor: 0.0,
            inscatter_sun_strength: 0.35,
            inscatter_sun_power: 8.0,
        }
    }
}

impl HeightFogSettings3d {
    /// Explicitly disabled 3D height-fog configuration (`fog_factor == 0.0`).
    #[inline]
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Overrides maximum base extinction $\sigma_{\max}$ in $\text{m}^{-1}$.
    #[inline]
    #[must_use]
    pub fn with_max_extinction(mut self, max_extinction: f32) -> Self {
        self.max_extinction = max_extinction;
        self
    }

    /// Sets or clears an explicit sRGB `[0, 1]` base inscattering colour override.
    #[inline]
    #[must_use]
    pub fn with_color_override(mut self, color: Option<[f32; 3]>) -> Self {
        self.color_override = color;
        self
    }

    /// Overrides reference Y-up altitude $y_{\text{base}}$ in metres.
    #[inline]
    #[must_use]
    pub fn with_base_height_m(mut self, y_base_m: f32) -> Self {
        self.base_height_m = y_base_m;
        self
    }

    /// Overrides exponential vertical decay rate $k_h$ in $\text{m}^{-1}$.
    #[inline]
    #[must_use]
    pub fn with_height_falloff_per_m(mut self, falloff_per_m: f32) -> Self {
        self.height_falloff_per_m = falloff_per_m;
        self
    }

    /// Overrides fog-free near buffer $t_{\text{start}}$ in metres.
    #[inline]
    #[must_use]
    pub fn with_start_distance_m(mut self, start_m: f32) -> Self {
        self.start_distance_m = start_m;
        self
    }

    /// Overrides maximum fog opacity cap (`0.0..=1.0`).
    #[inline]
    #[must_use]
    pub fn with_max_opacity(mut self, max_opacity: f32) -> Self {
        self.max_opacity = max_opacity;
        self
    }

    /// Overrides sRGB `[0, 1]` atmospheric scatter tint.
    #[inline]
    #[must_use]
    pub fn with_inscatter_tint(mut self, tint: [f32; 3]) -> Self {
        self.inscatter_tint = tint;
        self
    }

    /// Overrides diurnal sky horizon irradiance scale (`0.0..=16.0`).
    #[inline]
    #[must_use]
    pub fn with_inscatter_sky_scale(mut self, scale: f32) -> Self {
        self.inscatter_sky_scale = scale;
        self
    }

    /// Overrides additive linear ambient scatter floor (`0.0..=16.0`).
    #[inline]
    #[must_use]
    pub fn with_inscatter_ambient_floor(mut self, floor: f32) -> Self {
        self.inscatter_ambient_floor = floor;
        self
    }

    /// Overrides Mie forward sun-inscattering `(strength, power)`.
    #[inline]
    #[must_use]
    pub fn with_sun_inscatter(mut self, strength: f32, power: f32) -> Self {
        self.inscatter_sun_strength = strength;
        self.inscatter_sun_power = power;
        self
    }

    /// Sanitizes all public fields without calling `.clamp()` on `NaN` or `±Inf`.
    #[inline]
    #[must_use]
    pub fn sanitized(self) -> Self {
        let def = Self::default();
        let tint = [
            sanitize_range_3d(self.inscatter_tint[0], 0.0, 1.0, def.inscatter_tint[0]),
            sanitize_range_3d(self.inscatter_tint[1], 0.0, 1.0, def.inscatter_tint[1]),
            sanitize_range_3d(self.inscatter_tint[2], 0.0, 1.0, def.inscatter_tint[2]),
        ];
        let ov_sanitized = self.color_override.map(|c| {
            [
                sanitize_range_3d(c[0], 0.0, 1.0, def.inscatter_tint[0]),
                sanitize_range_3d(c[1], 0.0, 1.0, def.inscatter_tint[1]),
                sanitize_range_3d(c[2], 0.0, 1.0, def.inscatter_tint[2]),
            ]
        });
        Self {
            enabled: self.enabled,
            max_extinction: sanitize_range_3d(self.max_extinction, 0.0, 10.0, 0.0),
            base_height_m: sanitize_range_3d(
                self.base_height_m,
                -10_000.0,
                10_000.0,
                def.base_height_m,
            ),
            height_falloff_per_m: sanitize_range_3d(
                self.height_falloff_per_m,
                0.0,
                50.0,
                def.height_falloff_per_m,
            ),
            start_distance_m: sanitize_range_3d(
                self.start_distance_m,
                0.0,
                10_000.0,
                def.start_distance_m,
            ),
            max_opacity: sanitize_range_3d(self.max_opacity, 0.0, 1.0, def.max_opacity),
            color_override: ov_sanitized,
            inscatter_tint: tint,
            inscatter_sky_scale: sanitize_range_3d(
                self.inscatter_sky_scale,
                0.0,
                16.0,
                def.inscatter_sky_scale,
            ),
            inscatter_ambient_floor: sanitize_range_3d(
                self.inscatter_ambient_floor,
                0.0,
                16.0,
                def.inscatter_ambient_floor,
            ),
            inscatter_sun_strength: sanitize_range_3d(
                self.inscatter_sun_strength,
                0.0,
                16.0,
                def.inscatter_sun_strength,
            ),
            inscatter_sun_power: sanitize_range_3d(
                self.inscatter_sun_power,
                1.0,
                128.0,
                def.inscatter_sun_power,
            ),
        }
    }

    /// Resolves normalized `[0.0..=1.0]` fog density from environment weather (`0.0` when disabled or absent).
    #[inline]
    #[must_use]
    pub fn resolve_effective_fog_density(&self, env_fog_density: Option<f32>) -> f32 {
        if !self.enabled {
            return 0.0;
        }
        env_fog_density.map_or(0.0, |d| sanitize_range_3d(d, 0.0, 1.0, 0.0))
    }

    /// Decodes sanitized `inscatter_tint` into linear RGB.
    #[inline]
    #[must_use]
    pub fn inscatter_tint_linear(&self) -> Vec3 {
        let s = self.sanitized();
        Vec3::new(
            srgb_channel_to_linear_3d(s.inscatter_tint[0]),
            srgb_channel_to_linear_3d(s.inscatter_tint[1]),
            srgb_channel_to_linear_3d(s.inscatter_tint[2]),
        )
    }
}

/// Input bundle for [`evaluate_exponential_height_fog_cpu`] (`ADR-0010` `M6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightFogEvalParams3d {
    /// Camera world position $C$ in right-handed Y-up metres.
    pub camera_pos_yup: Vec3,
    /// Surface fragment world position $P$ in right-handed Y-up metres.
    pub fragment_pos_yup: Vec3,
    /// Height-fog settings.
    pub settings: HeightFogSettings3d,
    /// Optional environment weather fog density (`0.0..=1.0`).
    pub env_fog_density: Option<f32>,
    /// Linear RGB sky zenith colour (`Vec3::ZERO` if unlit).
    pub sky_zenith_linear: Vec3,
    /// Linear RGB sky ground-bounce colour (`Vec3::ZERO` if unlit).
    pub sky_ground_bounce_linear: Vec3,
    /// Sky intensity scalar (`>= 0.0`).
    pub sky_intensity: f32,
    /// Optional unit vector **toward** the primary sun/moon directional light in Y-up space.
    pub primary_sun_dir_yup: Option<Vec3>,
    /// Linear RGB `color * intensity` of the primary directional light.
    pub primary_sun_color_linear: Vec3,
}

/// Analytical height-fog evaluation output from [`evaluate_exponential_height_fog_cpu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightFogSample3d {
    /// Resolved normalized `[0.0..=1.0]` fog density.
    pub effective_fog_density: f32,
    /// Line-integrated optical depth $\tau \in [0, 80]$.
    pub optical_depth_tau: f32,
    /// Clamped fog blend factor $f_{\text{fog}} = \min(1 - e^{-\tau}, \text{max\_opacity}) \in [0, 1]$.
    pub fog_factor: f32,
    /// Pre-exposure linear RGB atmospheric + Mie sun inscattering radiance.
    pub inscatter_linear: Vec3,
}

impl HeightFogSample3d {
    /// Blends pre-tonemap exposed linear surface radiance toward exposed fog inscattering.
    #[inline]
    #[must_use]
    pub fn apply_exposed_linear(&self, shaded_exposed_linear: Vec3, camera_exposure: f32) -> Vec3 {
        let base = Vec3::new(
            if shaded_exposed_linear.x.is_finite() {
                shaded_exposed_linear.x.max(0.0)
            } else {
                0.0
            },
            if shaded_exposed_linear.y.is_finite() {
                shaded_exposed_linear.y.max(0.0)
            } else {
                0.0
            },
            if shaded_exposed_linear.z.is_finite() {
                shaded_exposed_linear.z.max(0.0)
            } else {
                0.0
            },
        );
        if !self.fog_factor.is_finite() || self.fog_factor <= 0.0 {
            return base;
        }
        let f = self.fog_factor.min(1.0);
        let exp = if camera_exposure.is_finite() && camera_exposure > 1e-4 {
            f64::from(camera_exposure)
        } else {
            1e-4_f64
        };
        let scale_ch = |c: f32| -> f32 {
            if !c.is_finite() || c <= 0.0 {
                0.0
            } else {
                #[allow(clippy::cast_possible_truncation)]
                {
                    (f64::from(c) * exp).min(f64::from(f32::MAX)) as f32
                }
            }
        };
        let insc_exp = Vec3::new(
            scale_ch(self.inscatter_linear.x),
            scale_ch(self.inscatter_linear.y),
            scale_ch(self.inscatter_linear.z),
        );
        base.lerp(insc_exp, f)
    }
}

/// Evaluates the base horizon fog inscattering colour (`color_override` decoded to linear RGB when
/// set, else `tint * (horizon_sky * sky_scale + floor)`).
#[inline]
#[must_use]
pub fn compute_base_fog_inscatter_linear(
    sanitized_settings: &HeightFogSettings3d,
    sky_zenith_linear: Vec3,
    sky_ground_bounce_linear: Vec3,
    sky_intensity: f32,
) -> Vec3 {
    if let Some(ov) = sanitized_settings.color_override {
        return Vec3::new(
            srgb_channel_to_linear_3d(sanitize_range_3d(ov[0], 0.0, 1.0, 0.0)),
            srgb_channel_to_linear_3d(sanitize_range_3d(ov[1], 0.0, 1.0, 0.0)),
            srgb_channel_to_linear_3d(sanitize_range_3d(ov[2], 0.0, 1.0, 0.0)),
        );
    }
    let tint = sanitized_settings.inscatter_tint_linear();
    let sky_int = sanitize_range_3d(sky_intensity, 0.0, 1.0e4, 0.0);
    let z_col = sanitize_vec3_nonneg_3d(sky_zenith_linear) * sky_int;
    let b_col = sanitize_vec3_nonneg_3d(sky_ground_bounce_linear) * sky_int;
    let horizon_irr = b_col.lerp(z_col, 0.55);
    tint * (horizon_irr * sanitized_settings.inscatter_sky_scale
        + Vec3::splat(sanitized_settings.inscatter_ambient_floor))
}

/// Pure GPU-free CPU reference mirror of Patina's singularity-free analytical 3D exponential
/// height-fog line integral (`ADR-0010` Milestone `M6` / `engine_mesh::evaluate_exponential_height_fog_cpu` parity).
#[must_use]
pub fn evaluate_exponential_height_fog_cpu(params: &HeightFogEvalParams3d) -> HeightFogSample3d {
    let cfg = params.settings.sanitized();
    let eff_density = cfg.resolve_effective_fog_density(params.env_fog_density);
    let base_inscatter = compute_base_fog_inscatter_linear(
        &cfg,
        params.sky_zenith_linear,
        params.sky_ground_bounce_linear,
        params.sky_intensity,
    );

    if !cfg.enabled
        || eff_density <= 0.0
        || cfg.max_extinction <= 0.0
        || !params.camera_pos_yup.is_finite()
        || !params.fragment_pos_yup.is_finite()
    {
        return HeightFogSample3d {
            effective_fog_density: eff_density,
            optical_depth_tau: 0.0,
            fog_factor: 0.0,
            inscatter_linear: base_inscatter,
        };
    }

    let delta_d = DVec3::new(
        f64::from(params.fragment_pos_yup.x) - f64::from(params.camera_pos_yup.x),
        f64::from(params.fragment_pos_yup.y) - f64::from(params.camera_pos_yup.y),
        f64::from(params.fragment_pos_yup.z) - f64::from(params.camera_pos_yup.z),
    );
    let dist_d = delta_d.length();
    if !dist_d.is_finite() || dist_d > f64::from(f32::MAX) {
        return HeightFogSample3d {
            effective_fog_density: eff_density,
            optical_depth_tau: 0.0,
            fog_factor: 0.0,
            inscatter_linear: base_inscatter,
        };
    }
    #[allow(clippy::cast_possible_truncation)]
    let dist = dist_d as f32;
    let ray_dir = if dist_d > 1e-6 {
        let rd = delta_d / dist_d;
        #[allow(clippy::cast_possible_truncation)]
        Vec3::new(rd.x as f32, rd.y as f32, rd.z as f32)
    } else {
        Vec3::NEG_Z
    };

    let mut inscatter = base_inscatter;
    if cfg.inscatter_sun_strength > 0.0
        && let Some(raw_sun_dir) = params.primary_sun_dir_yup
        && raw_sun_dir.is_finite()
    {
        let sun_d = DVec3::new(
            f64::from(raw_sun_dir.x),
            f64::from(raw_sun_dir.y),
            f64::from(raw_sun_dir.z),
        );
        let sun_len = sun_d.length();
        if sun_len > 1e-12 && sun_len.is_finite() {
            let sun_unit = sun_d / sun_len;
            #[allow(clippy::cast_possible_truncation)]
            let sun_dir = Vec3::new(sun_unit.x as f32, sun_unit.y as f32, sun_unit.z as f32);
            let sun_col = sanitize_vec3_nonneg_3d(params.primary_sun_color_linear);
            let align = ray_dir.dot(sun_dir).max(0.0);
            #[allow(clippy::cast_possible_truncation)]
            let lobe = f64::from(align).powf(f64::from(cfg.inscatter_sun_power)) as f32;
            inscatter += sun_col * (cfg.inscatter_sun_strength * lobe);
        }
    }

    let sigma_0 = eff_density * cfg.max_extinction;
    if dist <= cfg.start_distance_m || sigma_0 <= 0.0 {
        return HeightFogSample3d {
            effective_fog_density: eff_density,
            optical_depth_tau: 0.0,
            fog_factor: 0.0,
            inscatter_linear: inscatter,
        };
    }

    let dt = f64::from(dist) - f64::from(cfg.start_distance_m);
    let y0 =
        f64::from(params.camera_pos_yup.y) + f64::from(cfg.start_distance_m) * f64::from(ray_dir.y);
    let y1 = f64::from(params.fragment_pos_yup.y);
    let kh = f64::from(cfg.height_falloff_per_m);
    let base_h = f64::from(cfg.base_height_m);
    let a0 = kh * (y0 - base_h);
    let a1 = kh * (y1 - base_h);
    let a_min = if a0.is_finite() && a1.is_finite() {
        a0.min(a1).clamp(-40.0, 80.0)
    } else {
        80.0
    };
    let abs_u = (a1 - a0).abs();
    let integral_f64 = if !abs_u.is_finite() {
        0.0
    } else if abs_u <= 1.0e-5 {
        1.0 - 0.5 * abs_u + (abs_u * abs_u) * (1.0 / 6.0)
    } else if abs_u >= 80.0 {
        1.0 / abs_u
    } else {
        (1.0 - (-abs_u).exp()) / abs_u
    };
    let raw_tau_f64 = f64::from(sigma_0) * dt * (-a_min).exp() * integral_f64;
    #[allow(clippy::cast_possible_truncation)]
    let tau = if raw_tau_f64.is_finite() {
        raw_tau_f64.clamp(0.0, 80.0) as f32
    } else if raw_tau_f64 > 0.0 {
        80.0
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let one_minus_exp_tau = (1.0 - (-f64::from(tau)).exp()) as f32;
    let f_fog = sanitize_range_3d(one_minus_exp_tau, 0.0, cfg.max_opacity, 0.0);

    HeightFogSample3d {
        effective_fog_density: eff_density,
        optical_depth_tau: tau,
        fog_factor: f_fog,
        inscatter_linear: inscatter,
    }
}

impl Fog3dSettings {
    /// Camera-relative `f64` CPU reference mirror of `FORWARD_PLUS_WGSL` and `FOLIAGE_3D_WGSL`
    /// analytical height-fog blending (`+100 km` world-shift invariant).
    ///
    /// `sun_dir_toward_light` is the unit direction **toward** the directional sun (`-sun.direction`).
    /// Returns `(inscatter_linear_rgb, fog_factor)`.
    #[must_use]
    pub fn evaluate_world_cpu(
        &self,
        camera_world: [f64; 3],
        fragment_world: [f64; 3],
        sun_dir_toward_light: [f32; 3],
    ) -> ([f32; 3], f32) {
        let base_col = [
            sanitize_range_3d(self.color[0], 0.0, 16.0, 0.5),
            sanitize_range_3d(self.color[1], 0.0, 16.0, 0.6),
            sanitize_range_3d(self.color[2], 0.0, 16.0, 0.7),
        ];
        let sigma_0 = if self.enabled {
            sanitize_range_3d(self.density, 0.0, 64.0, 0.0)
        } else {
            0.0
        };
        if sigma_0 <= 0.0
            || !camera_world.iter().all(|c| c.is_finite())
            || !fragment_world.iter().all(|c| c.is_finite())
        {
            return (base_col, 0.0);
        }

        let rel = [
            f64_to_f32_camera_rel(fragment_world[0] - camera_world[0]),
            f64_to_f32_camera_rel(fragment_world[1] - camera_world[1]),
            f64_to_f32_camera_rel(fragment_world[2] - camera_world[2]),
        ];
        let rel_v = Vec3::from_array(rel);
        let frag_dist = rel_v.length();
        let fog_start = sanitize_range_3d(self.start_distance, 0.0, 1.0e6, 0.0);
        let eff_dist = (frag_dist - fog_start).max(0.0);
        if !frag_dist.is_finite() || eff_dist <= 0.0 {
            return (base_col, 0.0);
        }

        let ray_dir = if frag_dist > 1e-6 {
            rel_v / frag_dist
        } else {
            Vec3::NEG_Z
        };
        let height_base_rel = if self.height_base_world.is_finite() {
            f64_to_f32_camera_rel(self.height_base_world - camera_world[1])
        } else {
            0.0
        };
        let k_h = sanitize_range_3d(self.height_falloff, 0.0, 64.0, 0.0);
        let max_op = sanitize_range_3d(self.max_opacity, 0.0, 1.0, 1.0);

        let y0 = f64::from(fog_start) * f64::from(ray_dir.y) - f64::from(height_base_rel);
        let y1 = f64::from(rel_v.y) - f64::from(height_base_rel);
        let kh_f64 = f64::from(k_h);
        let a0 = kh_f64 * y0;
        let a1 = kh_f64 * y1;
        let a_min = if a0.is_finite() && a1.is_finite() {
            a0.min(a1).clamp(-40.0, 80.0)
        } else {
            80.0
        };
        let abs_u = (a1 - a0).abs();
        let integral_f64 = if !abs_u.is_finite() {
            0.0
        } else if abs_u <= 1.0e-5 {
            1.0 - 0.5 * abs_u + (abs_u * abs_u) * (1.0 / 6.0)
        } else if abs_u >= 80.0 {
            1.0 / abs_u
        } else {
            (1.0 - (-abs_u).exp()) / abs_u
        };
        let raw_tau_f64 = f64::from(sigma_0) * f64::from(eff_dist) * (-a_min).exp() * integral_f64;
        #[allow(clippy::cast_possible_truncation)]
        let tau = if raw_tau_f64.is_finite() {
            raw_tau_f64.clamp(0.0, 80.0) as f32
        } else if raw_tau_f64 > 0.0 {
            80.0
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation)]
        let fog_f = sanitize_range_3d((1.0 - (-f64::from(tau)).exp()) as f32, 0.0, max_op, 0.0);

        let sun_d = DVec3::new(
            if sun_dir_toward_light[0].is_finite() {
                f64::from(sun_dir_toward_light[0])
            } else {
                0.0
            },
            if sun_dir_toward_light[1].is_finite() {
                f64::from(sun_dir_toward_light[1])
            } else {
                1.0
            },
            if sun_dir_toward_light[2].is_finite() {
                f64::from(sun_dir_toward_light[2])
            } else {
                0.0
            },
        );
        let sun_len = sun_d.length();
        let sun_l = if sun_len > 1e-12 && sun_len.is_finite() {
            let u = sun_d / sun_len;
            #[allow(clippy::cast_possible_truncation)]
            Vec3::new(u.x as f32, u.y as f32, u.z as f32)
        } else {
            Vec3::Y
        };
        let sun_strength = sanitize_range_3d(self.sun_inscatter_strength, 0.0, 16.0, 0.0);
        #[allow(clippy::cast_possible_truncation)]
        let mie = f64::from(ray_dir.dot(sun_l).max(0.0)).powf(8.0) as f32 * sun_strength;
        let sun_col = [
            sanitize_range_3d(self.sun_inscatter_color[0], 0.0, 16.0, 1.0),
            sanitize_range_3d(self.sun_inscatter_color[1], 0.0, 16.0, 0.9),
            sanitize_range_3d(self.sun_inscatter_color[2], 0.0, 16.0, 0.7),
        ];
        let fog_col = [
            base_col[0] + sun_col[0] * mie,
            base_col[1] + sun_col[1] * mie,
            base_col[2] + sun_col[2] * mie,
        ];
        (fog_col, fog_f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn height_fog_cpu_matches_riemann_quadrature_and_is_continuous_across_taylor_seam() {
        let cfg = HeightFogSettings3d::default()
            .with_max_extinction(0.06)
            .with_base_height_m(1.0)
            .with_height_falloff_per_m(0.25)
            .with_start_distance_m(2.0)
            .with_max_opacity(1.0);

        // 1. Slanted downward ray from camera y=12m to valley y=-3m at z=-40m: compare analytical
        //    closed-form optical depth against 8,192-step midpoint Riemann quadrature!
        let cam = Vec3::new(0.0, 12.0, 0.0);
        let frag = Vec3::new(6.0, -3.0, -40.0);
        let sample = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
            camera_pos_yup: cam,
            fragment_pos_yup: frag,
            settings: cfg,
            env_fog_density: Some(0.8),
            sky_zenith_linear: Vec3::new(0.2, 0.4, 0.8),
            sky_ground_bounce_linear: Vec3::new(0.1, 0.1, 0.1),
            sky_intensity: 1.0,
            primary_sun_dir_yup: Some(Vec3::new(0.0, 0.4, -0.9).normalize()),
            primary_sun_color_linear: Vec3::new(1.0, 0.9, 0.7),
        });

        let dist = (frag - cam).length();
        let ray_dir = (frag - cam) / dist;
        let sigma_0 = 0.8_f64 * 0.06_f64;
        let steps = 8192_u32;
        let dt_total = f64::from(dist - 2.0);
        let h = dt_total / f64::from(steps);
        let mut riemann_tau = 0.0_f64;
        for i in 0..steps {
            let t = 2.0 + (f64::from(i) + 0.5) * h;
            let y = f64::from(cam.y) + t * f64::from(ray_dir.y);
            riemann_tau += sigma_0 * (-0.25 * (y - 1.0)).exp() * h;
        }
        assert!(
            (f64::from(sample.optical_depth_tau) - riemann_tau).abs() < 1e-4,
            "closed-form tau={} must match Riemann quadrature={riemann_tau}",
            sample.optical_depth_tau
        );

        // 2. Continuity across the `|u| = 0.05` Horner-Taylor / closed-form seam (< 1e-6).
        let left = expm1_neg_abs_over_abs_3d(0.049_999_9);
        let right = expm1_neg_abs_over_abs_3d(0.050_000_1);
        assert!(
            (left - right).abs() < 1e-6,
            "Taylor seam at |u|=0.05 must be C0-continuous: left={left}, right={right}"
        );

        // 3. Hostile NaN / Inf inputs never panic or emit NaN.
        let hostile = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
            camera_pos_yup: Vec3::splat(f32::NAN),
            fragment_pos_yup: Vec3::splat(f32::INFINITY),
            settings: HeightFogSettings3d {
                max_extinction: f32::NAN,
                height_falloff_per_m: f32::INFINITY,
                ..cfg
            },
            env_fog_density: Some(f32::NAN),
            sky_zenith_linear: Vec3::splat(f32::NAN),
            sky_ground_bounce_linear: Vec3::splat(f32::NEG_INFINITY),
            sky_intensity: f32::NAN,
            primary_sun_dir_yup: Some(Vec3::ZERO),
            primary_sun_color_linear: Vec3::splat(f32::INFINITY),
        });
        assert!(
            hostile.fog_factor == 0.0
                && hostile.optical_depth_tau == 0.0
                && hostile.inscatter_linear.is_finite()
        );
    }
}
