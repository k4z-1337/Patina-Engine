//! Authored, GPU-free 2D particle emitter configuration shared by `engine_scene`, Studio, MCP,
//! and `engine_render::particles`.
//!
//! All persisted fields use explicit fixed-width types so scene files, replays, and preview
//! samples are identical on 64-bit native desktop and 32-bit WebAssembly targets.

use crate::GridProjection;
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// Maximum periodic particle births allowed per emission interval on one authored emitter.
pub const MAX_EMITTER_PER_INTERVAL: u32 = 256;

/// Maximum one-shot initial burst allowed when an authored emitter activates.
pub const MAX_EMITTER_INITIAL_BURST: u32 = 4096;

/// Maximum interval between periodic emissions in fixed simulation ticks.
pub const MAX_EMITTER_INTERVAL_TICKS: u32 = 3600;

/// Compositing blend mode for authored 2D GPU particles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParticleBlendMode {
    /// Straight-alpha compositing (default).
    #[default]
    Alpha,
    /// Alpha-weighted additive RGB glow while preserving destination alpha.
    Additive,
}

impl ParticleBlendMode {
    /// Stable serialized slug used by Inspector dropdowns and MCP schemas.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Additive => "additive",
        }
    }
}

/// Authored 2D GPU particle emitter component (`engine.particle_emitter_2d`).
///
/// Motion uses Patina's shared `(X, Y, H)` world-space convention where `+H` rises upward on
/// screen via `(X, Y - H)`. Leave `image` empty to emit crisp procedural quads without extra
/// asset setup, or point `image` at a project-relative PNG asset path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParticleEmitterConfig2d {
    /// Enables or pauses emission without removing the component.
    pub enabled: bool,
    /// Blend mode (`alpha` or `additive`).
    pub blend: ParticleBlendMode,
    /// Relative sort layer across particle systems (`i16`).
    pub layer: i16,
    /// Deterministic PRNG seed for birth jitter and lifetimes.
    pub seed: u64,
    /// Optional project-relative PNG texture path; empty uses the built-in crisp quad.
    pub image: String,
    /// Minimum particle lifetime in fixed ticks (`>= 1`).
    pub lifetime_min_ticks: u16,
    /// Maximum particle lifetime in fixed ticks (`>= lifetime_min_ticks`).
    pub lifetime_max_ticks: u16,
    /// Fixed ticks between periodic emissions (`0` disables periodic emission).
    pub interval_ticks: u32,
    /// Particles emitted on each periodic interval.
    pub per_interval: u32,
    /// One-shot burst emitted when the emitter becomes active.
    pub initial_burst: u32,
    /// Emitter origin offset `[x, y]` in world pixels.
    pub offset: [f32; 2],
    /// Emitter origin height offset `h` in world pixels (`+H` lifts upward).
    pub height_offset: f32,
    /// Half-width uniform spawn spread `[x, y]` in world pixels (`>= 0`).
    pub position_spread: [f32; 2],
    /// Half-width uniform spawn height spread `h` in world pixels (`>= 0`).
    pub height_spread: f32,
    /// Mean initial velocity `[vx, vy]` in world pixels per second.
    pub velocity: [f32; 2],
    /// Mean initial vertical velocity `vh` in world pixels per second (`+H` rises).
    pub height_velocity: f32,
    /// Half-width uniform velocity spread `[vx, vy]` in world pixels per second (`>= 0`).
    pub velocity_spread: [f32; 2],
    /// Half-width uniform vertical velocity spread `vh` in world pixels per second (`>= 0`).
    pub height_velocity_spread: f32,
    /// Constant acceleration `[ax, ay]` in world pixels per second squared.
    pub acceleration: [f32; 2],
    /// Constant vertical acceleration `ah` in world pixels per second squared (e.g. `-18` gravity).
    pub height_acceleration: f32,
    /// Weather wind advection scale (`1.0` matches `Environment` wind).
    pub wind_response: f32,
    /// Quad size `[w, h]` in world pixels at birth.
    pub size_start: [f32; 2],
    /// Quad size `[w, h]` in world pixels at half-life.
    pub size_mid: [f32; 2],
    /// Quad size `[w, h]` in world pixels at death.
    pub size_end: [f32; 2],
    /// Raw sRGB RGBA tint `[r, g, b, a]` in `0..=1` at birth.
    pub color_start: [f32; 4],
    /// Raw sRGB RGBA tint `[r, g, b, a]` in `0..=1` at half-life.
    pub color_mid: [f32; 4],
    /// Raw sRGB RGBA tint `[r, g, b, a]` in `0..=1` at death.
    pub color_end: [f32; 4],
}

impl Default for ParticleEmitterConfig2d {
    fn default() -> Self {
        Self {
            enabled: true,
            blend: ParticleBlendMode::Alpha,
            layer: 0,
            seed: 1,
            image: String::new(),
            lifetime_min_ticks: 30,
            lifetime_max_ticks: 60,
            interval_ticks: 4,
            per_interval: 2,
            initial_burst: 0,
            offset: [0.0, 0.0],
            height_offset: 0.0,
            position_spread: [4.0, 4.0],
            height_spread: 0.0,
            velocity: [0.0, 0.0],
            height_velocity: 24.0,
            velocity_spread: [12.0, 6.0],
            height_velocity_spread: 8.0,
            acceleration: [0.0, 0.0],
            height_acceleration: -18.0,
            wind_response: 0.25,
            size_start: [4.0, 4.0],
            size_mid: [3.0, 3.0],
            size_end: [1.0, 1.0],
            color_start: [1.0, 0.92, 0.55, 1.0],
            color_mid: [1.0, 0.52, 0.22, 0.85],
            color_end: [0.35, 0.16, 0.12, 0.0],
        }
    }
}

impl ParticleEmitterConfig2d {
    /// Validates all numeric bounds, finite invariants, lifetime order, and relative texture path.
    pub fn validate(&self) -> Result<(), String> {
        if self.lifetime_min_ticks == 0 {
            return Err("lifetime_min_ticks must be at least 1".into());
        }
        if self.lifetime_max_ticks < self.lifetime_min_ticks {
            return Err("lifetime_max_ticks must be >= lifetime_min_ticks".into());
        }
        if self.interval_ticks > MAX_EMITTER_INTERVAL_TICKS {
            return Err(format!(
                "interval_ticks must be <= {MAX_EMITTER_INTERVAL_TICKS}"
            ));
        }
        if self.per_interval > MAX_EMITTER_PER_INTERVAL {
            return Err(format!(
                "per_interval must be <= {MAX_EMITTER_PER_INTERVAL}"
            ));
        }
        if self.initial_burst > MAX_EMITTER_INITIAL_BURST {
            return Err(format!(
                "initial_burst must be <= {MAX_EMITTER_INITIAL_BURST}"
            ));
        }
        check_vec2_finite("offset", self.offset)?;
        check_finite("height_offset", self.height_offset)?;
        check_vec2_non_neg("position_spread", self.position_spread)?;
        check_non_neg("height_spread", self.height_spread)?;
        check_vec2_finite("velocity", self.velocity)?;
        check_finite("height_velocity", self.height_velocity)?;
        check_vec2_non_neg("velocity_spread", self.velocity_spread)?;
        check_non_neg("height_velocity_spread", self.height_velocity_spread)?;
        check_vec2_finite("acceleration", self.acceleration)?;
        check_finite("height_acceleration", self.height_acceleration)?;
        check_finite("wind_response", self.wind_response)?;
        if !(-8.0..=8.0).contains(&self.wind_response) {
            return Err("wind_response must be within -8.0..=8.0".into());
        }
        check_size("size_start", self.size_start)?;
        check_size("size_mid", self.size_mid)?;
        check_size("size_end", self.size_end)?;
        check_color("color_start", self.color_start)?;
        check_color("color_mid", self.color_mid)?;
        check_color("color_end", self.color_end)?;
        validate_optional_image_path(&self.image)?;
        Ok(())
    }

    /// Combined `(X, Y, H)` offset vector.
    pub fn offset_vec3(&self) -> Vec3 {
        Vec3::new(self.offset[0], self.offset[1], self.height_offset)
    }

    /// Combined `(X, Y, H)` spawn position spread vector.
    pub fn position_spread_vec3(&self) -> Vec3 {
        Vec3::new(
            self.position_spread[0],
            self.position_spread[1],
            self.height_spread,
        )
    }

    /// Combined `(X, Y, H)` mean initial velocity vector.
    pub fn velocity_vec3(&self) -> Vec3 {
        Vec3::new(self.velocity[0], self.velocity[1], self.height_velocity)
    }

    /// Combined `(X, Y, H)` velocity spread vector.
    pub fn velocity_spread_vec3(&self) -> Vec3 {
        Vec3::new(
            self.velocity_spread[0],
            self.velocity_spread[1],
            self.height_velocity_spread,
        )
    }

    /// Combined `(X, Y, H)` constant acceleration vector.
    pub fn acceleration_vec3(&self) -> Vec3 {
        Vec3::new(
            self.acceleration[0],
            self.acceleration[1],
            self.height_acceleration,
        )
    }

    /// Deterministically samples live preview particles at `elapsed_secs` (60 Hz fixed clock)
    /// using the same SplitMix64 PRNG, ballistic curve, and `(X, Y - H)` plane projection as
    /// `engine_render::particles`.
    pub fn sample_preview_particles(
        &self,
        origin_xy: Vec2,
        elapsed_secs: f32,
        max_samples: u32,
    ) -> Vec<PreviewParticle2d> {
        self.sample_projected_particles(
            origin_xy,
            elapsed_secs,
            max_samples,
            GridProjection::Orthogonal,
        )
    }

    /// Evaluate the logical trajectory before projecting its ground position and height.
    pub fn sample_projected_particles(
        &self,
        origin_xy: Vec2,
        elapsed_secs: f32,
        max_samples: u32,
        projection: GridProjection,
    ) -> Vec<PreviewParticle2d> {
        if !self.enabled
            || max_samples == 0
            || !elapsed_secs.is_finite()
            || self.validate().is_err()
        {
            return Vec::new();
        }
        let dt = 1.0_f32 / 60.0;
        // Finite time above is clamped to the one-minute preview and floored to whole ticks.
        let now_ticks = (elapsed_secs.max(0.0) * 60.0).floor().min(3600.0) as u32;
        let max_life = u32::from(self.lifetime_max_ticks.max(1));
        let lo = u32::from(self.lifetime_min_ticks.max(1));
        let span = 1 + max_life - lo;
        let offset = self.offset_vec3();
        let pos_spread = self.position_spread_vec3();
        let vel_mean = self.velocity_vec3();
        let vel_spread = self.velocity_spread_vec3();
        let accel = self.acceleration_vec3();

        let mut rng = SplitMix64(self.seed);
        let mut live = Vec::new();

        for tick in 0..=now_ticks {
            let mut births = if tick == 0 { self.initial_burst } else { 0 };
            if self.interval_ticks > 0 && tick % self.interval_ticks == 0 {
                births = births.saturating_add(self.per_interval);
            }
            for _ in 0..births {
                let p_jitter = rng.jitter_vec3();
                let v_jitter = rng.jitter_vec3();
                let life = lo + rng.next_u32() % span;
                let age_ticks = now_ticks.saturating_sub(tick);
                if age_ticks >= life {
                    continue;
                }
                // Both counts are bounded by the emitter's u16 lifetime, exactly representable.
                let seconds = age_ticks as f32 * dt;
                let frac = age_ticks as f32 / life as f32;
                let start_3d = origin_xy.extend(0.0) + offset + p_jitter * pos_spread;
                let vel_3d = vel_mean + v_jitter * vel_spread;
                let pos_3d = start_3d + vel_3d * seconds + accel * (0.5 * seconds * seconds);
                let size = eval_curve_vec2(self.size_start, self.size_mid, self.size_end, frac);
                let color = eval_curve_rgba(self.color_start, self.color_mid, self.color_end, frac);
                // Evict before each append so the count never exceeds max_samples.
                if u32::try_from(live.len()) == Ok(max_samples) {
                    live.remove(0);
                }
                live.push(PreviewParticle2d {
                    center_plane: projection.to_plane(pos_3d),
                    size,
                    color,
                });
            }
        }
        live
    }
}

/// One analytically evaluated preview particle in 2D plane coordinates (`(X, Y - H)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreviewParticle2d {
    pub center_plane: Vec2,
    pub size: Vec2,
    pub color: [f32; 4],
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 32) as u32
    }

    fn jitter_vec3(&mut self) -> Vec3 {
        let mut coord = || (self.next_u32() >> 8) as f32 * (2.0 / 16_777_216.0) - 1.0;
        Vec3::new(coord(), coord(), coord())
    }
}

fn eval_curve_vec2(a: [f32; 2], b: [f32; 2], c: [f32; 2], t: f32) -> Vec2 {
    let va = Vec2::from_array(a);
    let vb = Vec2::from_array(b);
    let vc = Vec2::from_array(c);
    if t <= 0.5 {
        va.lerp(vb, (t * 2.0).clamp(0.0, 1.0))
    } else {
        vb.lerp(vc, ((t - 0.5) * 2.0).clamp(0.0, 1.0))
    }
}

fn eval_curve_rgba(a: [f32; 4], b: [f32; 4], c: [f32; 4], t: f32) -> [f32; 4] {
    let (lo, hi, u) = if t <= 0.5 {
        (a, b, (t * 2.0).clamp(0.0, 1.0))
    } else {
        (b, c, ((t - 0.5) * 2.0).clamp(0.0, 1.0))
    };
    [
        lo[0] + (hi[0] - lo[0]) * u,
        lo[1] + (hi[1] - lo[1]) * u,
        lo[2] + (hi[2] - lo[2]) * u,
        lo[3] + (hi[3] - lo[3]) * u,
    ]
}

fn check_finite(name: &str, v: f32) -> Result<(), String> {
    if !v.is_finite() {
        return Err(format!("{name} must be finite"));
    }
    Ok(())
}

fn check_non_neg(name: &str, v: f32) -> Result<(), String> {
    check_finite(name, v)?;
    if v < 0.0 {
        return Err(format!("{name} must be >= 0"));
    }
    Ok(())
}

fn check_vec2_finite(name: &str, v: [f32; 2]) -> Result<(), String> {
    check_finite(name, v[0])?;
    check_finite(name, v[1])
}

fn check_vec2_non_neg(name: &str, v: [f32; 2]) -> Result<(), String> {
    check_non_neg(name, v[0])?;
    check_non_neg(name, v[1])
}

fn check_size(name: &str, v: [f32; 2]) -> Result<(), String> {
    check_vec2_non_neg(name, v)?;
    if v[0] > 512.0 || v[1] > 512.0 {
        return Err(format!("{name} components must be <= 512.0 pixels"));
    }
    Ok(())
}

fn check_color(name: &str, v: [f32; 4]) -> Result<(), String> {
    for c in v {
        if !c.is_finite() || !(0.0..=1.0).contains(&c) {
            return Err(format!("{name} channels must be within 0.0..=1.0"));
        }
    }
    Ok(())
}

fn validate_optional_image_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Ok(());
    }
    if path.len() > 512 {
        return Err("image path exceeds 512 bytes".into());
    }
    if path.contains('\0') || path.starts_with('/') || path.starts_with('\\') || path.contains(':')
    {
        return Err("image path must be a relative project path".into());
    }
    for seg in path.split(['/', '\\']) {
        if seg == ".." || seg == "." || seg.is_empty() {
            return Err("image path contains an invalid relative segment".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_particle_config_is_valid_and_deterministic_across_widths() {
        let cfg = ParticleEmitterConfig2d::default();
        assert!(cfg.validate().is_ok());

        let json = serde_json::to_string(&cfg).expect("serialize");
        let parsed: ParticleEmitterConfig2d = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, cfg);

        let a = cfg.sample_preview_particles(Vec2::new(64.0, 96.0), 1.0, 32);
        let b = cfg.sample_preview_particles(Vec2::new(64.0, 96.0), 1.0, 32);
        assert!(!a.is_empty());
        assert_eq!(a.len(), b.len());
        let bits_a: Vec<[u32; 4]> = a
            .iter()
            .map(|p| {
                [
                    p.center_plane.x.to_bits(),
                    p.center_plane.y.to_bits(),
                    p.size.x.to_bits(),
                    p.color[3].to_bits(),
                ]
            })
            .collect();
        let bits_b: Vec<[u32; 4]> = b
            .iter()
            .map(|p| {
                [
                    p.center_plane.x.to_bits(),
                    p.center_plane.y.to_bits(),
                    p.size.x.to_bits(),
                    p.color[3].to_bits(),
                ]
            })
            .collect();
        assert_eq!(bits_a, bits_b);
        // Rising embers (+H velocity) lift upward on screen (plane Y < origin Y).
        assert!(a.iter().any(|p| p.center_plane.y < 96.0));
    }

    #[test]
    fn particle_config_validation_rejects_unsafe_paths_and_out_of_range_values() {
        let bad_life = ParticleEmitterConfig2d {
            lifetime_min_ticks: 80,
            lifetime_max_ticks: 40,
            ..Default::default()
        };
        assert!(bad_life.validate().is_err());

        let bad_rate = ParticleEmitterConfig2d {
            per_interval: MAX_EMITTER_PER_INTERVAL + 1,
            ..Default::default()
        };
        assert!(bad_rate.validate().is_err());

        let mut cfg = ParticleEmitterConfig2d {
            image: "../escape.png".into(),
            ..Default::default()
        };
        assert!(cfg.validate().is_err());

        cfg.image = "/etc/passwd".into();
        assert!(cfg.validate().is_err());

        cfg.image = "assets/spark.png".into();
        assert!(cfg.validate().is_ok());
    }
}
