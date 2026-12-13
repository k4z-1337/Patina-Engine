//! Procedural Rayleigh/Mie atmospheric sky dome, animated procedural FBM cloud layer,
//! HDR sun disk, twinkling night starfield, and continuous 24-hour time-of-day presets.
//!
//! Designed to execute inside [`crate::SKY_WGSL`] (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean)
//! with **zero extra render passes**:
//! - When [`SkyAtmosphere3d::enabled`] is `false` (the default), [`crate::SKY_WGSL`] runs the
//!   legacy 3-stop gradient + sun halo path bit-identically.
//! - When [`SkyAtmosphere3d::enabled`] is `true`, the sky pass evaluates Rayleigh vertical
//!   optical-depth scattering, a warm low-sun sunset/dawn horizon band, Henyey–Greenstein Mie
//!   solar forward scattering, a sharp HDR sun disk, animated 3-octave trig-free value-noise FBM
//!   clouds with solar silver-lining, and a crisp 3D cell-hashed twinkling night starfield.
//! - Because [`crate::Renderer3d::capture_environment_probe`] renders all 6 cube faces through the
//!   same sky pass, enabling [`SkyAtmosphere3d`] automatically populates live 360° octahedral IBL
//!   reflections (for chrome PBR surfaces and 3D Gerstner water) and automatically drives
//!   [`ShIrradianceL2`] diffuse IBL when [`crate::Scene3d::custom_sh_irradiance`] is `None`.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

use crate::camera3d::DirectionalLight3d;
use crate::ibl::ShIrradianceL2;

/// Procedural Rayleigh/Mie atmospheric sky, animated clouds, sun disk, and night starfield.
///
/// Defaults to `enabled: false` so scenes using [`crate::Scene3d::sky_horizon`] /
/// [`crate::Scene3d::sky_zenith`] remain 100% bit-identical unless opted in.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkyAtmosphere3d {
    /// Enable the procedural atmospheric sky dome (`false` keeps the legacy 3-stop sky).
    pub enabled: bool,
    /// Solar elevation angle above the horizon in radians (`[-PI/2, PI/2]`; negative = night).
    pub sun_elevation_rad: f32,
    /// Solar compass azimuth in radians (`0.0` = `+Z`, `+PI/2` = `+X`).
    pub sun_azimuth_rad: f32,
    /// Rayleigh vertical gradient strength (`0.25..=3.0`, default `1.0`).
    pub rayleigh_strength: f32,
    /// Henyey–Greenstein Mie solar forward-scattering glow strength (`0.0..=2.0`).
    pub mie_strength: f32,
    /// Henyey–Greenstein Mie anisotropy factor `g` (`0.0..=0.95`, typical `0.76`).
    pub mie_g: f32,
    /// Cosine of the visible solar disk angular half-radius (e.g. `0.9985` ≈ `3.1°`).
    pub sun_disk_cos_radius: f32,
    /// Linear HDR radiance of the visible solar disk (values `> 1.0` feed HDR Bloom).
    pub sun_disk_intensity: f32,
    /// Cloud coverage fraction (`0.0` = cloudless clear sky, `1.0` = full overcast).
    pub cloud_coverage: f32,
    /// Cloud optical opacity multiplier (`0.0..=2.0`).
    pub cloud_density: f32,
    /// Virtual cloud-dome projection scale (higher values yield denser, finer cloud wisps).
    pub cloud_altitude: f32,
    /// Horizontal wind drift speed in cloud-UV units per second.
    pub cloud_speed: f32,
    /// Deterministic animation clock in seconds (drives cloud drift and star twinkle).
    pub time_secs: f32,
    /// Night starfield HDR brightness multiplier (`0.0` disables stars).
    pub star_intensity: f32,
    /// Global sky radiance scale (`1.0` nominal).
    pub exposure_scale: f32,
    /// Linear atmospheric zenith color tint.
    pub zenith_tint: [f32; 3],
    /// Linear atmospheric horizon color tint.
    pub horizon_tint: [f32; 3],
    /// Linear warm horizon band tint applied near sunrise/sunset and solar forward glow.
    pub sunset_tint: [f32; 3],
    /// Linear sunlit cloud scatter tint.
    pub cloud_color: [f32; 3],
    /// Linear lower-hemisphere ground bounce color below the horizon.
    pub ground_color: [f32; 3],
}

impl Default for SkyAtmosphere3d {
    fn default() -> Self {
        let mut noon = Self::noon();
        noon.enabled = false;
        noon
    }
}

impl SkyAtmosphere3d {
    /// Crisp midday sky with high azure zenith, bright horizon, and sunlit cumulus clouds.
    #[must_use]
    pub fn noon() -> Self {
        Self {
            enabled: true,
            sun_elevation_rad: 56.0_f32.to_radians(),
            sun_azimuth_rad: 38.0_f32.to_radians(),
            rayleigh_strength: 1.0,
            mie_strength: 0.35,
            mie_g: 0.76,
            sun_disk_cos_radius: 0.9985,
            sun_disk_intensity: 12.0,
            cloud_coverage: 0.46,
            cloud_density: 0.85,
            cloud_altitude: 1.35,
            cloud_speed: 0.08,
            time_secs: 0.0,
            star_intensity: 1.6,
            exposure_scale: 1.0,
            zenith_tint: [0.06, 0.21, 0.62],
            horizon_tint: [0.46, 0.69, 0.96],
            sunset_tint: [1.0, 0.76, 0.46],
            cloud_color: [0.98, 0.99, 1.0],
            ground_color: [0.09, 0.10, 0.12],
        }
    }

    /// Cool lavender-rose sunrise sky with low eastern sun and softly backlit morning clouds.
    #[must_use]
    pub fn dawn() -> Self {
        Self {
            enabled: true,
            sun_elevation_rad: 7.0_f32.to_radians(),
            sun_azimuth_rad: 85.0_f32.to_radians(),
            rayleigh_strength: 1.15,
            mie_strength: 0.65,
            mie_g: 0.78,
            sun_disk_cos_radius: 0.9982,
            sun_disk_intensity: 11.0,
            cloud_coverage: 0.50,
            cloud_density: 0.82,
            cloud_altitude: 1.30,
            cloud_speed: 0.07,
            time_secs: 0.0,
            star_intensity: 1.2,
            exposure_scale: 1.0,
            zenith_tint: [0.08, 0.12, 0.34],
            horizon_tint: [0.58, 0.44, 0.56],
            sunset_tint: [1.15, 0.44, 0.26],
            cloud_color: [1.0, 0.72, 0.62],
            ground_color: [0.07, 0.06, 0.09],
        }
    }

    /// Dramatic golden-amber sunset sky with deep cobalt zenith, strong Mie forward glow,
    /// crisp low solar disk, and warm silver-lined clouds.
    #[must_use]
    pub fn sunset() -> Self {
        Self {
            enabled: true,
            sun_elevation_rad: 6.5_f32.to_radians(),
            sun_azimuth_rad: -92.0_f32.to_radians(),
            rayleigh_strength: 1.2,
            mie_strength: 0.82,
            mie_g: 0.80,
            sun_disk_cos_radius: 0.9978,
            sun_disk_intensity: 14.0,
            cloud_coverage: 0.52,
            cloud_density: 0.88,
            cloud_altitude: 1.32,
            cloud_speed: 0.09,
            time_secs: 0.0,
            star_intensity: 1.4,
            exposure_scale: 1.0,
            zenith_tint: [0.04, 0.10, 0.30],
            horizon_tint: [0.68, 0.32, 0.14],
            sunset_tint: [1.45, 0.42, 0.10],
            cloud_color: [1.15, 0.64, 0.34],
            ground_color: [0.06, 0.05, 0.06],
        }
    }

    /// Clear midnight indigo sky with twinkling 3D cell-hashed starfield and subtle moonlight haze.
    #[must_use]
    pub fn night() -> Self {
        Self {
            enabled: true,
            sun_elevation_rad: -28.0_f32.to_radians(),
            sun_azimuth_rad: -40.0_f32.to_radians(),
            rayleigh_strength: 0.9,
            mie_strength: 0.15,
            mie_g: 0.72,
            sun_disk_cos_radius: 0.9985,
            sun_disk_intensity: 0.0,
            cloud_coverage: 0.24,
            cloud_density: 0.45,
            cloud_altitude: 1.40,
            cloud_speed: 0.04,
            time_secs: 0.0,
            star_intensity: 2.6,
            exposure_scale: 1.0,
            zenith_tint: [0.005, 0.010, 0.032],
            horizon_tint: [0.018, 0.032, 0.072],
            sunset_tint: [0.04, 0.05, 0.10],
            cloud_color: [0.07, 0.09, 0.16],
            ground_color: [0.008, 0.010, 0.018],
        }
    }

    /// Evaluates a smooth continuous 24-hour time-of-day cycle (`hour_0_to_24` wraps modulo 24):
    /// - `0.0` / `24.0`: midnight (`night`)
    /// - `6.0`: sunrise (`dawn`)
    /// - `12.0`: solar zenith (`noon`)
    /// - `18.0`: sunset (`sunset`)
    #[must_use]
    pub fn from_time_of_day(hour_0_to_24: f32, time_secs: f32) -> Self {
        let h = if hour_0_to_24.is_finite() {
            hour_0_to_24.rem_euclid(24.0)
        } else {
            12.0
        };
        let phase = (h - 6.0) * (std::f32::consts::TAU / 24.0);
        let elev = (phase.sin() * 64.0_f32.to_radians())
            .clamp(-65.0_f32.to_radians(), 68.0_f32.to_radians());
        let azim = (std::f32::consts::FRAC_PI_2 - (h - 6.0) * (std::f32::consts::PI / 12.0))
            .rem_euclid(std::f32::consts::TAU);

        let noon = Self::noon();
        let dawn = Self::dawn();
        let sunset = Self::sunset();
        let night = Self::night();

        let mut blended = if h < 4.5 {
            night
        } else if h < 7.5 {
            let t = smoothstep(4.5, 7.5, h);
            lerp_palette(&night, &dawn, t)
        } else if h < 10.5 {
            let t = smoothstep(7.5, 10.5, h);
            lerp_palette(&dawn, &noon, t)
        } else if h < 15.5 {
            noon
        } else if h < 18.5 {
            let t = smoothstep(15.5, 18.5, h);
            lerp_palette(&noon, &sunset, t)
        } else if h < 20.5 {
            let t = smoothstep(18.5, 20.5, h);
            lerp_palette(&sunset, &night, t)
        } else {
            night
        };

        blended.enabled = true;
        blended.sun_elevation_rad = elev;
        blended.sun_azimuth_rad = azim;
        blended.time_secs = if time_secs.is_finite() {
            time_secs
        } else {
            0.0
        };
        blended
    }

    /// Returns a copy with every scalar and RGB field clamped to a finite physical range
    /// (preventing deserialized `NaN`/`Inf` values from poisoning CPU sky sampling, L2 SH
    /// irradiance quadrature, or GPU uniform uploads).
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let def = Self::noon();
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        let clean_rgb = |rgb: [f32; 3], fb: [f32; 3]| -> [f32; 3] {
            [
                clean(rgb[0], 0.0, 16.0, fb[0]),
                clean(rgb[1], 0.0, 16.0, fb[1]),
                clean(rgb[2], 0.0, 16.0, fb[2]),
            ]
        };
        #[allow(clippy::cast_possible_truncation)]
        let clean_time = if self.time_secs.is_finite() {
            f64::from(self.time_secs).rem_euclid(86_400.0) as f32
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation)]
        let clean_azim = if self.sun_azimuth_rad.is_finite() {
            f64::from(self.sun_azimuth_rad).rem_euclid(std::f64::consts::TAU) as f32
        } else {
            def.sun_azimuth_rad
        };
        Self {
            enabled: self.enabled,
            sun_elevation_rad: clean(
                self.sun_elevation_rad,
                -std::f32::consts::FRAC_PI_2 + 0.001,
                std::f32::consts::FRAC_PI_2 - 0.001,
                def.sun_elevation_rad,
            ),
            sun_azimuth_rad: clean_azim,
            rayleigh_strength: clean(self.rayleigh_strength, 0.25, 8.0, def.rayleigh_strength),
            mie_strength: clean(self.mie_strength, 0.0, 16.0, def.mie_strength),
            mie_g: clean(self.mie_g, 0.0, 0.95, def.mie_g),
            sun_disk_cos_radius: clean(
                self.sun_disk_cos_radius,
                0.95,
                0.9999,
                def.sun_disk_cos_radius,
            ),
            sun_disk_intensity: clean(self.sun_disk_intensity, 0.0, 128.0, def.sun_disk_intensity),
            cloud_coverage: clean(self.cloud_coverage, 0.0, 1.0, 0.0),
            cloud_density: clean(self.cloud_density, 0.0, 2.0, def.cloud_density),
            cloud_altitude: clean(self.cloud_altitude, 0.2, 64.0, def.cloud_altitude),
            cloud_speed: clean(self.cloud_speed, -64.0, 64.0, def.cloud_speed),
            time_secs: clean_time,
            star_intensity: clean(self.star_intensity, 0.0, 16.0, def.star_intensity),
            exposure_scale: clean(self.exposure_scale, 0.0, 16.0, def.exposure_scale),
            zenith_tint: clean_rgb(self.zenith_tint, def.zenith_tint),
            horizon_tint: clean_rgb(self.horizon_tint, def.horizon_tint),
            sunset_tint: clean_rgb(self.sunset_tint, def.sunset_tint),
            cloud_color: clean_rgb(self.cloud_color, def.cloud_color),
            ground_color: clean_rgb(self.ground_color, def.ground_color),
        }
    }

    /// Unit world-space direction pointing toward the sun.
    #[must_use]
    pub fn sun_direction(&self) -> Vec3 {
        let s = self.sanitized();
        let cos_e = s.sun_elevation_rad.cos();
        let sin_e = s.sun_elevation_rad.sin();
        let sin_a = s.sun_azimuth_rad.sin();
        let cos_a = s.sun_azimuth_rad.cos();
        Vec3::new(cos_e * sin_a, sin_e, cos_e * cos_a).normalize_or(Vec3::Y)
    }

    /// Smooth night visibility factor in `[0.0, 1.0]` (`0.0` daytime, `1.0` full night).
    #[must_use]
    pub fn night_factor(&self) -> f32 {
        let s = self.sanitized();
        let sin_e = s.sun_elevation_rad.sin();
        (1.0 - smoothstep(-0.22, 0.08, sin_e)).clamp(0.0, 1.0)
    }

    /// Builds a matching [`DirectionalLight3d`] for this atmospheric time of day.
    ///
    /// During daytime and golden hour, the light tracks the solar disk with realistic warm-to-white
    /// tinting. At night, it seamlessly transitions into a cool moonlit directional fill from the
    /// opposite upper hemisphere so shadowed geometry remains readable.
    #[must_use]
    pub fn matching_sun_light(&self) -> DirectionalLight3d {
        let sun_dir = self.sun_direction();
        let sin_e = sun_dir.y;
        let day_t = smoothstep(-0.04, 0.35, sin_e);
        let twilight_t = smoothstep(-0.10, 0.06, sin_e) * (1.0 - smoothstep(0.06, 0.32, sin_e));

        let mut light = DirectionalLight3d::default();
        if sin_e > -0.05 {
            light.direction_to_light = Vec3::new(sun_dir.x, sun_dir.y.max(0.08), sun_dir.z)
                .normalize_or(Vec3::Y)
                .to_array();
            let noon_col = Vec3::new(1.0, 0.97, 0.92);
            let sunset_col = Vec3::new(1.0, 0.56, 0.24);
            let c = sunset_col.lerp(noon_col, day_t) + Vec3::new(0.15, 0.05, 0.0) * twilight_t;
            light.color = c.to_array();
            light.intensity = 1.4 + 2.0 * day_t;
        } else {
            // Nighttime cool moonlight from the opposite upper sky hemisphere.
            let moon_dir =
                Vec3::new(-sun_dir.x, (-sun_dir.y).max(0.32), -sun_dir.z).normalize_or(Vec3::Y);
            light.direction_to_light = moon_dir.to_array();
            light.color = [0.42, 0.56, 0.88];
            light.intensity = 0.45;
        }
        light
    }

    /// CPU mirror of the atmospheric sky shader (`SKY_WGSL`) for a unit view direction `ray`.
    ///
    /// Matches the WGSL Rayleigh gradient, sunset horizon band, Henyey–Greenstein Mie forward
    /// scattering, crisp solar disk, 3-octave trig-free FBM clouds, and 3D cell-hashed stars.
    #[must_use]
    pub fn sample_cpu_radiance(&self, ray_dir: Vec3) -> Vec3 {
        let s = self.sanitized();
        let ray = if ray_dir.is_finite() {
            let max_abs = ray_dir.abs().max_element();
            if max_abs > 0.0 {
                let s = 1.0 / f64::from(max_abs);
                let d = glam::DVec3::new(
                    f64::from(ray_dir.x) * s,
                    f64::from(ray_dir.y) * s,
                    f64::from(ray_dir.z) * s,
                );
                let len = d.length();
                if len > 0.0 {
                    let u = d / len;
                    #[allow(clippy::cast_possible_truncation)]
                    Vec3::new(u.x as f32, u.y as f32, u.z as f32)
                } else {
                    Vec3::Y
                }
            } else {
                Vec3::Y
            }
        } else {
            Vec3::Y
        };
        let sun_dir = s.sun_direction();
        let sun_elev_sin = sun_dir.y;
        let sun_dot = ray.dot(sun_dir);
        let sun_dot_pos = sun_dot.max(0.0);

        let up_t = ray.y.clamp(0.0, 1.0);
        let rayleigh_exp = 0.52 / s.rayleigh_strength.max(0.25);
        let rayleigh_t = up_t.powf(rayleigh_exp).clamp(0.0, 1.0);

        let horizon = Vec3::from_array(s.horizon_tint);
        let zenith = Vec3::from_array(s.zenith_tint);
        let sunset_col = Vec3::from_array(s.sunset_tint);
        let cloud_col = Vec3::from_array(s.cloud_color);
        let ground_col = Vec3::from_array(s.ground_color);

        let mut sky_col = horizon.lerp(zenith, rayleigh_t);

        // Warm golden/crimson horizon glow when sun approaches horizon.
        let low_sun = (1.0 - (sun_elev_sin.abs() * 2.6)).clamp(0.0, 1.0)
            * smoothstep(-0.26, 0.04, sun_elev_sin);
        let horizon_band = (-up_t * 4.2).exp();
        let sun_side = 0.42 + 0.58 * sun_dot_pos * sun_dot_pos;
        sky_col += sunset_col * (low_sun * horizon_band * sun_side * 0.85);

        // Henyey-Greenstein Mie forward scattering glow around sun.
        let day_vis = smoothstep(-0.14, 0.08, sun_elev_sin);
        let g = s.mie_g.clamp(0.0, 0.95);
        let g2 = g * g;
        let denom = (1.0 + g2 - 2.0 * g * sun_dot).max(0.02);
        let hg = ((1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())).min(4.5);
        let mie_tint = sunset_col.lerp(
            Vec3::new(1.0, 0.96, 0.88),
            smoothstep(0.05, 0.45, sun_elev_sin),
        );
        sky_col += mie_tint * (hg * s.mie_strength * day_vis * (0.45 + 0.55 * horizon_band));

        // Crisp HDR sun disk (visible above horizon when sun is up).
        let disk_cos = s.sun_disk_cos_radius;
        let disk_mask = smoothstep(disk_cos - 0.0012, disk_cos + 0.0005, sun_dot)
            * smoothstep(-0.04, 0.02, ray.y)
            * smoothstep(-0.06, 0.02, sun_elev_sin);
        sky_col += mie_tint * (disk_mask * s.sun_disk_intensity);

        // Procedural 3-octave trig-free value-noise FBM cloud dome.
        let mut cloud_alpha = 0.0_f32;
        if s.cloud_coverage > 0.001 && s.cloud_density > 0.001 && ray.y > 0.015 {
            let proj_scale = s.cloud_altitude / (ray.y + 0.16);
            #[allow(clippy::cast_possible_truncation)]
            let wx =
                (f64::from(s.time_secs) * f64::from(s.cloud_speed)).rem_euclid(10_000.0) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let wz = (f64::from(s.time_secs) * f64::from(s.cloud_speed) * 0.43).rem_euclid(10_000.0)
                as f32;
            let wind = Vec2::new(wx, wz);
            let cuv = Vec2::new(ray.x, ray.z) * proj_scale + wind;
            let fbm = sky_fbm3_cpu(cuv);
            let cov = s.cloud_coverage;
            let threshold = 1.0 - cov;
            let raw_mask = smoothstep(threshold, threshold + 0.34, fbm);
            let horizon_fade = smoothstep(0.015, 0.18, ray.y);
            cloud_alpha = (raw_mask * s.cloud_density * horizon_fade).clamp(0.0, 0.94);

            let silver = sun_dot_pos.powf(6.0) * 0.65 * day_vis;
            let lit_top = (0.55 + 0.45 * fbm).clamp(0.0, 1.0);
            let shadow_base = sky_col * 0.58 + ground_col * 0.25;
            let cloud_shaded = shadow_base.lerp(cloud_col, lit_top) + mie_tint * silver;
            sky_col = sky_col.lerp(cloud_shaded, cloud_alpha);
        }

        // Procedural 3D cell-hashed twinkling night starfield (attenuated by clouds & horizon).
        let night = s.night_factor();
        if night * s.star_intensity > 0.001 && ray.y > 0.02 {
            let star_vis =
                night * s.star_intensity * (1.0 - cloud_alpha) * smoothstep(0.02, 0.16, ray.y);
            let star_rgb = sample_stars_cpu(ray, s.time_secs);
            sky_col += star_rgb * star_vis;
        }

        // Lower hemisphere ground transition.
        let below_t = (-ray.y * 5.0).clamp(0.0, 1.0);
        let final_col = sky_col.lerp(ground_col, below_t);
        final_col * s.exposure_scale
    }

    /// Projects this atmospheric sky dome into an Order-2 Spherical Harmonics diffuse irradiance probe.
    ///
    /// Clamps the extreme solar disk spike gently during diffuse quadrature so ambient diffuse
    /// bounce remains smooth and energy-conserving while direct shadows carry the hard sun highlight.
    #[must_use]
    pub fn compute_sh_irradiance(&self) -> ShIrradianceL2 {
        let s = self.sanitized();
        let cap = |c: f32| -> f32 {
            if c.is_finite() {
                c.clamp(0.0, 2.5)
            } else {
                0.0
            }
        };
        ShIrradianceL2::project(|dir| {
            let r = s.sample_cpu_radiance(dir);
            Vec3::new(cap(r.x), cap(r.y), cap(r.z))
        })
    }

    /// Deterministic cross-width `u64` FNV-1a state digest of all sky parameters.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_u8 = |state: &mut u64, b: u8| {
            *state ^= u64::from(b);
            *state = state.wrapping_mul(0x0100_0000_01b3);
        };
        let mix_f32 = |state: &mut u64, v: f32| {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000_u32
            } else {
                v.to_bits()
            };
            for byte in bits.to_le_bytes() {
                mix_u8(state, byte);
            }
        };
        mix_u8(&mut h, u8::from(self.enabled));
        for v in [
            self.sun_elevation_rad,
            self.sun_azimuth_rad,
            self.rayleigh_strength,
            self.mie_strength,
            self.mie_g,
            self.sun_disk_cos_radius,
            self.sun_disk_intensity,
            self.cloud_coverage,
            self.cloud_density,
            self.cloud_altitude,
            self.cloud_speed,
            self.time_secs,
            self.star_intensity,
            self.exposure_scale,
        ] {
            mix_f32(&mut h, v);
        }
        for rgb in [
            self.zenith_tint,
            self.horizon_tint,
            self.sunset_tint,
            self.cloud_color,
            self.ground_color,
        ] {
            for c in rgb {
                mix_f32(&mut h, c);
            }
        }
        h
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp_f32(a[0], b[0], t),
        lerp_f32(a[1], b[1], t),
        lerp_f32(a[2], b[2], t),
    ]
}

fn lerp_palette(a: &SkyAtmosphere3d, b: &SkyAtmosphere3d, t: f32) -> SkyAtmosphere3d {
    SkyAtmosphere3d {
        enabled: true,
        sun_elevation_rad: lerp_f32(a.sun_elevation_rad, b.sun_elevation_rad, t),
        sun_azimuth_rad: lerp_f32(a.sun_azimuth_rad, b.sun_azimuth_rad, t),
        rayleigh_strength: lerp_f32(a.rayleigh_strength, b.rayleigh_strength, t),
        mie_strength: lerp_f32(a.mie_strength, b.mie_strength, t),
        mie_g: lerp_f32(a.mie_g, b.mie_g, t),
        sun_disk_cos_radius: lerp_f32(a.sun_disk_cos_radius, b.sun_disk_cos_radius, t),
        sun_disk_intensity: lerp_f32(a.sun_disk_intensity, b.sun_disk_intensity, t),
        cloud_coverage: lerp_f32(a.cloud_coverage, b.cloud_coverage, t),
        cloud_density: lerp_f32(a.cloud_density, b.cloud_density, t),
        cloud_altitude: lerp_f32(a.cloud_altitude, b.cloud_altitude, t),
        cloud_speed: lerp_f32(a.cloud_speed, b.cloud_speed, t),
        time_secs: lerp_f32(a.time_secs, b.time_secs, t),
        star_intensity: lerp_f32(a.star_intensity, b.star_intensity, t),
        exposure_scale: lerp_f32(a.exposure_scale, b.exposure_scale, t),
        zenith_tint: lerp_rgb(a.zenith_tint, b.zenith_tint, t),
        horizon_tint: lerp_rgb(a.horizon_tint, b.horizon_tint, t),
        sunset_tint: lerp_rgb(a.sunset_tint, b.sunset_tint, t),
        cloud_color: lerp_rgb(a.cloud_color, b.cloud_color, t),
        ground_color: lerp_rgb(a.ground_color, b.ground_color, t),
    }
}

#[inline]
fn wgsl_fract_f32(x: f32) -> f32 {
    x - x.floor()
}

/// Trig-free deterministic 2D hash matching `sky_hash21` in `SKY_WGSL`.
#[inline]
fn sky_hash21_cpu(p: Vec2) -> f32 {
    let mut p3 = Vec3::new(p.x * 0.1031, p.y * 0.1031, p.x * 0.1031).fract_gl();
    let d = p3.dot(Vec3::new(p3.y, p3.z, p3.x) + Vec3::splat(33.33));
    p3 += Vec3::splat(d);
    wgsl_fract_f32((p3.x + p3.y) * p3.z)
}

#[inline]
fn sky_value_noise_cpu(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - f * 2.0);
    let a = sky_hash21_cpu(i);
    let b = sky_hash21_cpu(i + Vec2::new(1.0, 0.0));
    let c = sky_hash21_cpu(i + Vec2::new(0.0, 1.0));
    let d = sky_hash21_cpu(i + Vec2::new(1.0, 1.0));
    lerp_f32(lerp_f32(a, b, u.x), lerp_f32(c, d, u.x), u.y)
}

#[inline]
fn sky_fbm3_cpu(p: Vec2) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.55;
    let mut q = p;
    for _ in 0..3 {
        sum += amp * sky_value_noise_cpu(q);
        q = Vec2::new(
            q.x * 1.62 - q.y * 1.18 + 13.7,
            q.x * 1.18 + q.y * 1.62 + 7.3,
        );
        amp *= 0.48;
    }
    sum.clamp(0.0, 1.0)
}

/// Trig-free deterministic 3D hash matching `sky_hash33` in `SKY_WGSL`.
#[inline]
fn sky_hash33_cpu(p: Vec3) -> Vec3 {
    let mut p3 = (p * Vec3::new(0.1031, 0.1030, 0.0973)).fract_gl();
    let d = p3.dot(Vec3::new(p3.y, p3.x, p3.z) + Vec3::splat(33.33));
    p3 += Vec3::splat(d);
    Vec3::new(
        (p3.x + p3.y) * p3.z,
        (p3.x + p3.z) * p3.y,
        (p3.y + p3.z) * p3.x,
    )
    .fract_gl()
}

fn sample_stars_cpu(ray: Vec3, time_secs: f32) -> Vec3 {
    let scaled = ray * 68.0;
    let cell = scaled.floor();
    let local = scaled - cell;
    let rnd = sky_hash33_cpu(cell);
    if rnd.x < 0.925 {
        return Vec3::ZERO;
    }
    let center = Vec3::splat(0.2) + rnd * 0.6;
    let dist = (local - center).length();
    let core = 1.0 - smoothstep(0.04, 0.24, dist);
    if core <= 0.0 {
        return Vec3::ZERO;
    }
    let twinkle =
        0.72 + 0.28 * (time_secs * (1.8 + rnd.y * 3.0) + rnd.z * std::f32::consts::TAU).cos();
    let bright = smoothstep(0.925, 0.998, rnd.x);
    let tint = Vec3::new(0.84, 0.90, 1.0).lerp(Vec3::new(1.0, 0.90, 0.74), rnd.y);
    tint * (core * twinkle * (0.45 + 1.35 * bright))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_produce_distinct_physical_palettes_and_stars() {
        let noon = SkyAtmosphere3d::noon();
        let sunset = SkyAtmosphere3d::sunset();
        let night = SkyAtmosphere3d::night();
        let def = SkyAtmosphere3d::default();
        assert!(
            !def.enabled,
            "default SkyAtmosphere3d must preserve legacy sky"
        );
        assert!(noon.enabled && sunset.enabled && night.enabled);

        // Noon zenith is strongly blue, brighter than night zenith.
        let noon_up = noon.sample_cpu_radiance(Vec3::Y);
        let night_up = night.sample_cpu_radiance(Vec3::Y);
        assert!(
            noon_up.z > noon_up.x * 1.5,
            "noon zenith should be azure: {noon_up:?}"
        );
        assert!(
            noon_up.z > night_up.z * 5.0,
            "noon zenith must dwarf night: {noon_up:?} vs {night_up:?}"
        );

        // Sunset horizon toward the sun is strongly warm (red >> blue).
        let sunset_dir = sunset.sun_direction();
        let sunset_hor =
            sunset.sample_cpu_radiance(Vec3::new(sunset_dir.x, 0.04, sunset_dir.z).normalize());
        assert!(
            sunset_hor.x > sunset_hor.z * 1.8,
            "sunset solar horizon must be warm amber/crimson: {sunset_hor:?}"
        );

        // Looking straight at the noon sun yields bright HDR radiance (> 4.0) for Bloom.
        let sun_hit = noon.sample_cpu_radiance(noon.sun_direction());
        assert!(
            sun_hit.x > 4.0 && sun_hit.y > 4.0,
            "sun disk must be HDR: {sun_hit:?}"
        );

        // Night starfield emits pinpoint stars on some upper-hemisphere rays.
        let mut star_hits = 0u32;
        for ix in 0..80u32 {
            for iz in 0..80u32 {
                let fx = (f32::from(u16::try_from(ix).unwrap_or(0)) / 79.0) * 2.0 - 1.0;
                let fz = (f32::from(u16::try_from(iz).unwrap_or(0)) / 79.0) * 2.0 - 1.0;
                let dir = Vec3::new(fx, 0.72, fz).normalize();
                if sample_stars_cpu(dir, 0.0).length() > 0.15 {
                    star_hits = star_hits.saturating_add(1);
                }
            }
        }
        assert!(
            star_hits >= 5,
            "night sky must yield visible pinpoint stars, got {star_hits}"
        );
    }

    #[test]
    fn time_of_day_wraps_continuously_and_drives_sh_and_sun_light() {
        let midnight_0 = SkyAtmosphere3d::from_time_of_day(0.0, 1.5);
        let midnight_24 = SkyAtmosphere3d::from_time_of_day(24.0, 1.5);
        assert!(
            (midnight_0.sun_elevation_rad - midnight_24.sun_elevation_rad).abs() < 1e-4,
            "24h wrap must be continuous"
        );
        assert!(midnight_0.night_factor() > 0.9);

        let noon_12 = SkyAtmosphere3d::from_time_of_day(12.0, 0.0);
        assert!(noon_12.sun_elevation_rad > 0.9);
        assert!(noon_12.night_factor() < 0.01);

        let sunset_18 = SkyAtmosphere3d::from_time_of_day(18.0, 0.0);
        assert!(sunset_18.sun_elevation_rad.abs() < 0.1);

        let noon_light = noon_12.matching_sun_light();
        let night_light = midnight_0.matching_sun_light();
        assert!(noon_light.intensity > night_light.intensity * 3.0);
        assert!(
            night_light.direction_to_light[1] > 0.2,
            "moonlight must come from upper sky"
        );

        let sh_noon = noon_12.compute_sh_irradiance();
        let sh_night = midnight_0.compute_sh_irradiance();
        assert!(
            sh_noon.coeffs[0][2] > sh_night.coeffs[0][2] * 4.0,
            "noon diffuse SH must be much brighter than night SH"
        );

        let d0 = noon_12.state_digest_u64();
        let d1 = SkyAtmosphere3d::from_time_of_day(12.0, 5.0).state_digest_u64();
        assert_eq!(d0, noon_12.state_digest_u64());
        assert_ne!(d0, d1, "changing time_secs must perturb state digest");
    }
}
