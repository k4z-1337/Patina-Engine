//! Deterministic fixed-tick (`u64`-PRNG) 2D particle pool emitting batched [`Sprite2d`] quads.
//!
//! Zero pointer-width dependence: uses explicit `u64` Xorshift64* PRNG state and fixed-width
//! integer tick lifetimes so particle trajectories and state digests are bit-identical across
//! 64-bit native and 32-bit WebAssembly.

use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::renderer::Sprite2d;
use crate::sort_key::Layer2d;

/// Configuration for a [`ParticlePool2d`] emitter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ParticleEmitterConfig2d {
    /// Emitter origin `(x, y)` in world pixels.
    pub origin_px: [f32; 2],
    /// Random spawn box half-extents `(hx, hy)` in pixels.
    pub spawn_jitter_px: [f32; 2],
    /// Base initial velocity `(vx, vy)` in pixels per tick.
    pub base_vel_px_per_tick: [f32; 2],
    /// Random initial velocity jitter `(jx, jy)` in pixels per tick.
    pub vel_jitter_px_per_tick: [f32; 2],
    /// Constant acceleration `(gx, gy)` in pixels per tick².
    pub gravity_px_per_tick2: [f32; 2],
    /// Velocity damping factor per tick (`0.0..=1.0`, e.g. `0.98`).
    pub drag_per_tick: f32,
    /// Minimum/maximum particle lifetime in fixed ticks (`>= 1`).
    pub lifetime_ticks_range: [u32; 2],
    /// Particle size `(start_px, end_px)` interpolated over lifetime.
    pub size_start_end_px: [f32; 2],
    /// Linear RGBA start color at spawn.
    pub color_start: [f32; 4],
    /// Linear RGBA end color at expiration.
    pub color_end: [f32; 4],
    /// Angular spin velocity in radians per tick.
    pub spin_rad_per_tick: f32,
    /// Blend pipeline (default [`BlendMode::Additive`] for glowing embers/sparks).
    pub blend: BlendMode,
    /// Render layer (default [`Layer2d::FX`]).
    pub layer: Layer2d,
}

impl Default for ParticleEmitterConfig2d {
    fn default() -> Self {
        Self {
            origin_px: [0.0, 0.0],
            spawn_jitter_px: [3.0, 1.5],
            base_vel_px_per_tick: [0.0, -0.45],
            vel_jitter_px_per_tick: [0.18, 0.14],
            gravity_px_per_tick2: [0.0, -0.008],
            drag_per_tick: 0.985,
            lifetime_ticks_range: [22, 46],
            size_start_end_px: [3.0, 1.0],
            color_start: [1.0, 0.92, 0.42, 0.95],
            color_end: [0.95, 0.25, 0.05, 0.0],
            spin_rad_per_tick: 0.08,
            blend: BlendMode::Additive,
            layer: Layer2d::FX,
        }
    }
}

/// Single live 2D particle state (fixed-width types only).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Particle2d {
    /// Current center position in world pixels.
    pub pos_px: [f32; 2],
    /// Current velocity in pixels per tick.
    pub vel_px: [f32; 2],
    /// Current rotation in radians.
    pub rotation_rad: f32,
    /// Elapsed age in fixed ticks.
    pub age_ticks: u32,
    /// Total lifetime in fixed ticks (`>= 1`).
    pub max_ticks: u32,
    /// Stable per-particle ID for deterministic sort tie-breaking.
    pub id: u64,
}

/// Hard cap on simultaneous 2D particles in one [`ParticlePool2d`] (`4,096`).
pub const MAX_PARTICLES_2D: u32 = 4_096;

const DEFAULT_NONZERO_SEED_2D: u64 = 0x9E37_79B9_7F4A_7C15;

fn finite_or_2d(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn finite_clamp_2d(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        fallback
    }
}

#[derive(Deserialize)]
struct ParticlePool2dWire {
    config: ParticleEmitterConfig2d,
    max_particles: u32,
    rng_state: u64,
    next_id: u64,
    particles: Vec<Particle2d>,
}

impl From<ParticlePool2dWire> for ParticlePool2d {
    fn from(wire: ParticlePool2dWire) -> Self {
        let capped_max = wire.max_particles.min(MAX_PARTICLES_2D);
        let cap_usize = usize::try_from(capped_max).unwrap_or(64);
        let particles: Vec<Particle2d> = wire
            .particles
            .into_iter()
            .filter(|p| {
                p.pos_px[0].is_finite()
                    && p.pos_px[1].is_finite()
                    && p.vel_px[0].is_finite()
                    && p.vel_px[1].is_finite()
                    && p.rotation_rad.is_finite()
            })
            .take(cap_usize)
            .collect();
        Self {
            config: wire.config,
            max_particles: capped_max,
            rng_state: if wire.rng_state == 0 {
                DEFAULT_NONZERO_SEED_2D
            } else {
                wire.rng_state
            },
            next_id: wire.next_id.max(1),
            particles,
        }
    }
}

/// Deterministic fixed-tick 2D particle pool with bounded capacity and `u64` Xorshift64* PRNG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "ParticlePool2dWire")]
pub struct ParticlePool2d {
    /// Emitter physics & visual configuration.
    pub config: ParticleEmitterConfig2d,
    /// Maximum simultaneous live particles (`<= MAX_PARTICLES_2D`).
    pub max_particles: u32,
    rng_state: u64,
    next_id: u64,
    particles: Vec<Particle2d>,
}

impl ParticlePool2d {
    /// Creates a new deterministic particle pool seeded with `seed` (never zero internally).
    #[must_use]
    pub fn new(config: ParticleEmitterConfig2d, max_particles: u32, seed: u64) -> Self {
        let capped = max_particles.min(MAX_PARTICLES_2D);
        let cap = usize::try_from(capped).unwrap_or(64);
        Self {
            config,
            max_particles: capped,
            rng_state: if seed == 0 {
                DEFAULT_NONZERO_SEED_2D
            } else {
                seed
            },
            next_id: 1,
            particles: Vec::with_capacity(cap),
        }
    }

    fn next_u64(&mut self) -> u64 {
        if self.rng_state == 0 {
            self.rng_state = DEFAULT_NONZERO_SEED_2D;
        }
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Deterministic uniform float in `[0.0, 1.0)` derived from top 24 bits of `u64`.
    fn next_unit_f32(&mut self) -> f32 {
        let top24 = u32::try_from(self.next_u64() >> 40).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let v = (top24 as f32) / 16_777_216.0;
        v
    }

    /// Deterministic symmetric float in `[-1.0, 1.0)`.
    fn next_signed_f32(&mut self) -> f32 {
        self.next_unit_f32() * 2.0 - 1.0
    }

    /// Spawns `count` particles deterministically up to `max_particles` (clamped to [`MAX_PARTICLES_2D`]).
    pub fn spawn(&mut self, count: u32) {
        self.max_particles = self.max_particles.min(MAX_PARTICLES_2D);
        let cap = usize::try_from(self.max_particles).unwrap_or(0);
        let min_life = self.config.lifetime_ticks_range[0].max(1);
        let max_life = self.config.lifetime_ticks_range[1].max(min_life);
        let life_span = max_life.saturating_sub(min_life).saturating_add(1);
        let ox = finite_or_2d(self.config.origin_px[0], 0.0);
        let oy = finite_or_2d(self.config.origin_px[1], 0.0);
        let sjx = finite_or_2d(self.config.spawn_jitter_px[0], 0.0);
        let sjy = finite_or_2d(self.config.spawn_jitter_px[1], 0.0);
        let bvx = finite_or_2d(self.config.base_vel_px_per_tick[0], 0.0);
        let bvy = finite_or_2d(self.config.base_vel_px_per_tick[1], 0.0);
        let vjx = finite_or_2d(self.config.vel_jitter_px_per_tick[0], 0.0);
        let vjy = finite_or_2d(self.config.vel_jitter_px_per_tick[1], 0.0);

        for _ in 0..count {
            if self.particles.len() >= cap {
                break;
            }
            let jx = self.next_signed_f32() * sjx;
            let jy = self.next_signed_f32() * sjy;
            let vx = bvx + self.next_signed_f32() * vjx;
            let vy = bvy + self.next_signed_f32() * vjy;
            let extra = u32::try_from(self.next_u64() % u64::from(life_span)).unwrap_or(0);
            let rot = self.next_unit_f32() * std::f32::consts::TAU;
            let id = self.next_id;
            self.next_id = self.next_id.saturating_add(1);
            let px = finite_or_2d(ox + jx, ox);
            let py = finite_or_2d(oy + jy, oy);
            let svx = finite_or_2d(vx, bvx);
            let svy = finite_or_2d(vy, bvy);
            self.particles.push(Particle2d {
                pos_px: [px, py],
                vel_px: [svx, svy],
                rotation_rad: rot,
                age_ticks: 0,
                max_ticks: min_life.saturating_add(extra),
                id,
            });
        }
    }

    /// Advances all live particles by one fixed simulation tick and removes expired ones.
    pub fn step_tick(&mut self) {
        let gx = finite_or_2d(self.config.gravity_px_per_tick2[0], 0.0);
        let gy = finite_or_2d(self.config.gravity_px_per_tick2[1], 0.0);
        let drag = finite_clamp_2d(self.config.drag_per_tick, 0.0, 1.0, 1.0);
        let spin = finite_or_2d(self.config.spin_rad_per_tick, 0.0);

        self.particles.retain_mut(|p| {
            p.age_ticks = p.age_ticks.saturating_add(1);
            if p.age_ticks >= p.max_ticks {
                return false;
            }
            p.vel_px[0] = (p.vel_px[0] + gx) * drag;
            p.vel_px[1] = (p.vel_px[1] + gy) * drag;
            p.pos_px[0] += p.vel_px[0];
            p.pos_px[1] += p.vel_px[1];
            p.rotation_rad += spin;
            p.pos_px[0].is_finite()
                && p.pos_px[1].is_finite()
                && p.vel_px[0].is_finite()
                && p.vel_px[1].is_finite()
                && p.rotation_rad.is_finite()
        });
    }

    /// Number of currently active particles.
    #[must_use]
    pub fn active_count(&self) -> u32 {
        u32::try_from(self.particles.len()).unwrap_or(u32::MAX)
    }

    /// Computes a deterministic 64-bit FNV-1a digest over emitter config and active particle state (cross-width safe).
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let canon = |v: f32| -> u32 {
            if v.is_nan() {
                0x7fc0_0000
            } else if v == 0.0 {
                0
            } else {
                v.to_bits()
            }
        };
        for v in [
            self.config.origin_px[0],
            self.config.origin_px[1],
            self.config.spawn_jitter_px[0],
            self.config.spawn_jitter_px[1],
            self.config.base_vel_px_per_tick[0],
            self.config.base_vel_px_per_tick[1],
            self.config.vel_jitter_px_per_tick[0],
            self.config.vel_jitter_px_per_tick[1],
            self.config.gravity_px_per_tick2[0],
            self.config.gravity_px_per_tick2[1],
            self.config.drag_per_tick,
            self.config.size_start_end_px[0],
            self.config.size_start_end_px[1],
            self.config.color_start[0],
            self.config.color_start[1],
            self.config.color_start[2],
            self.config.color_start[3],
            self.config.color_end[0],
            self.config.color_end[1],
            self.config.color_end[2],
            self.config.color_end[3],
            self.config.spin_rad_per_tick,
        ] {
            mix(&mut h, &canon(v).to_le_bytes());
        }
        mix(&mut h, &self.config.lifetime_ticks_range[0].to_le_bytes());
        mix(&mut h, &self.config.lifetime_ticks_range[1].to_le_bytes());
        let blend_tag: [u8; 7] = match self.config.blend {
            BlendMode::Opaque => [0, 0, 0, 0, 0, 0, 0],
            BlendMode::AlphaBlend => [1, 0, 0, 0, 0, 0, 0],
            BlendMode::Additive => [2, 0, 0, 0, 0, 0, 0],
            BlendMode::PremultipliedAlpha => [3, 0, 0, 0, 0, 0, 0],
            BlendMode::Custom(s) => [
                4,
                s.color.src_factor as u8,
                s.color.dst_factor as u8,
                s.color.operation as u8,
                s.alpha.src_factor as u8,
                s.alpha.dst_factor as u8,
                s.alpha.operation as u8,
            ],
            _ => [255, 0, 0, 0, 0, 0, 0],
        };
        mix(&mut h, &blend_tag);
        mix(&mut h, &[self.config.layer.0]);
        mix(&mut h, &self.rng_state.to_le_bytes());
        mix(&mut h, &self.max_particles.to_le_bytes());
        mix(&mut h, &self.next_id.to_le_bytes());
        mix(&mut h, &self.active_count().to_le_bytes());
        for p in &self.particles {
            mix(&mut h, &p.id.to_le_bytes());
            mix(&mut h, &p.age_ticks.to_le_bytes());
            mix(&mut h, &p.max_ticks.to_le_bytes());
            mix(&mut h, &canon(p.pos_px[0]).to_le_bytes());
            mix(&mut h, &canon(p.pos_px[1]).to_le_bytes());
            mix(&mut h, &canon(p.vel_px[0]).to_le_bytes());
            mix(&mut h, &canon(p.vel_px[1]).to_le_bytes());
            mix(&mut h, &canon(p.rotation_rad).to_le_bytes());
        }
        h
    }

    /// Emits batched [`Sprite2d`] quads for all live particles into `out`.
    pub fn emit_sprites(
        &self,
        texture: TextureSlotHandle,
        base_id: u64,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        let s0 = finite_clamp_2d(self.config.size_start_end_px[0], 0.5, 4096.0, 4.0);
        let s1 = finite_clamp_2d(self.config.size_start_end_px[1], 0.5, 4096.0, 2.0);
        let clean_c = |c: [f32; 4]| {
            [
                finite_clamp_2d(c[0], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[1], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[2], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[3], 0.0, 1.0, 1.0),
            ]
        };
        let c0 = clean_c(self.config.color_start);
        let c1 = clean_c(self.config.color_end);
        let mut emitted = 0u32;

        for p in &self.particles {
            if !p.pos_px[0].is_finite() || !p.pos_px[1].is_finite() {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let t = (p.age_ticks as f32 / p.max_ticks.max(1) as f32).clamp(0.0, 1.0);
            let sz = s0 + (s1 - s0) * t;
            let tint = [
                c0[0] + (c1[0] - c0[0]) * t,
                c0[1] + (c1[1] - c0[1]) * t,
                c0[2] + (c1[2] - c0[2]) * t,
                c0[3] + (c1[3] - c0[3]) * t,
            ];
            let mut sp = Sprite2d::new(
                texture,
                [p.pos_px[0] - sz * 0.5, p.pos_px[1] - sz * 0.5],
                [sz, sz],
            );
            sp.tint = tint;
            sp.rotation_rad = finite_or_2d(p.rotation_rad, 0.0);
            sp.layer = self.config.layer;
            sp.blend = self.config.blend;
            sp.sort_y = p.pos_px[1];
            sp.stable_id = base_id.saturating_add(p.id);
            out.push(sp);
            emitted = emitted.saturating_add(1);
        }
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particle_pool_fixed_tick_simulation_is_deterministic_and_bounded() {
        let cfg = ParticleEmitterConfig2d {
            origin_px: [40.0, 50.0],
            ..ParticleEmitterConfig2d::default()
        };
        let mut a = ParticlePool2d::new(cfg, 32, 0x1234_5678_9ABC_DEF0);
        let mut b = ParticlePool2d::new(cfg, 32, 0x1234_5678_9ABC_DEF0);
        for _ in 0..30 {
            a.spawn(2);
            b.spawn(2);
            a.step_tick();
            b.step_tick();
        }
        assert!(a.active_count() > 10 && a.active_count() <= 32);
        assert_eq!(a.state_digest_u64(), b.state_digest_u64());
        assert_eq!(a, b);
    }
}
