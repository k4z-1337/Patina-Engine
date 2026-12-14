//! Deterministic fixed-tick (`u64`-PRNG) 2D particle pool emitting batched [`Sprite2d`] quads.
//!
//! Zero pointer-width dependence: uses explicit `u64` Xorshift64* PRNG state and fixed-width
//! integer tick lifetimes so particle trajectories and state digests are bit-identical across
//! 64-bit native and 32-bit WebAssembly.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindGroupLayoutHandle, BindingKind, BindingResource, BlendComponent,
    BlendFactor, BlendMode, BlendOperation, BlendState, BufferDesc, BufferHandle, BufferUsage,
    ColorAttachment, ColorTarget, ColorTargetState, CullMode, FilterMode, FrameEncoder, GpuDevice,
    GpuError, LoadOp, PrimitiveTopology, RenderPassDesc, RenderPipelineDesc, RenderPipelineHandle,
    SamplerDesc, SamplerHandle, ShaderDesc, ShaderHandle, ShaderStages, StoreOp, TextureDesc,
    TextureFormat, TextureHandle, TextureSlotHandle, TextureUsage, VertexAttribute,
    VertexBufferLayout, VertexFormat, VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::encode_copies::{EncodeCopies, EncodeSet};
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
        let mut seen_ids = std::collections::BTreeSet::new();
        let mut max_seen_id = 0_u64;
        let mut particles = Vec::with_capacity(wire.particles.len().min(cap_usize));
        let mut pos_exact_px = Vec::with_capacity(wire.particles.len().min(cap_usize));
        for mut p in wire.particles {
            if particles.len() >= cap_usize {
                break;
            }
            if !p.pos_px[0].is_finite()
                || !p.pos_px[1].is_finite()
                || !p.vel_px[0].is_finite()
                || !p.vel_px[1].is_finite()
                || !p.rotation_rad.is_finite()
                || p.max_ticks == 0
                || p.age_ticks >= p.max_ticks
                || !seen_ids.insert(p.id)
            {
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            {
                p.rotation_rad = f64::from(p.rotation_rad).rem_euclid(std::f64::consts::TAU) as f32;
            }
            max_seen_id = max_seen_id.max(p.id);
            pos_exact_px.push([f64::from(p.pos_px[0]), f64::from(p.pos_px[1])]);
            particles.push(p);
        }
        let min_next = if seen_ids.is_empty() {
            1
        } else {
            max_seen_id.saturating_add(1)
        };
        Self {
            config: wire.config,
            max_particles: capped_max,
            rng_state: if wire.rng_state == 0 {
                DEFAULT_NONZERO_SEED_2D
            } else {
                wire.rng_state
            },
            next_id: wire.next_id.max(min_next),
            particles,
            pos_exact_px,
        }
    }
}

/// Deterministic fixed-tick 2D particle pool with bounded capacity and `u64` Xorshift64* PRNG.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "ParticlePool2dWire")]
pub struct ParticlePool2d {
    /// Emitter physics & visual configuration.
    pub config: ParticleEmitterConfig2d,
    /// Maximum simultaneous live particles (`<= MAX_PARTICLES_2D`).
    pub max_particles: u32,
    rng_state: u64,
    next_id: u64,
    particles: Vec<Particle2d>,
    #[serde(skip)]
    pos_exact_px: Vec<[f64; 2]>,
}

impl PartialEq for ParticlePool2d {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.max_particles == other.max_particles
            && self.rng_state == other.rng_state
            && self.next_id == other.next_id
            && self.particles == other.particles
    }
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
            pos_exact_px: Vec::with_capacity(cap),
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
            let px_d = f64::from(ox) + f64::from(jx);
            let py_d = f64::from(oy) + f64::from(jy);
            #[allow(clippy::cast_possible_truncation)]
            let px = finite_or_2d(px_d as f32, ox);
            #[allow(clippy::cast_possible_truncation)]
            let py = finite_or_2d(py_d as f32, oy);
            let svx = finite_or_2d(vx, bvx);
            let svy = finite_or_2d(vy, bvy);
            self.pos_exact_px.push([
                if px_d.is_finite() {
                    px_d
                } else {
                    f64::from(px)
                },
                if py_d.is_finite() {
                    py_d
                } else {
                    f64::from(py)
                },
            ]);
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

        if self.pos_exact_px.len() != self.particles.len() {
            self.pos_exact_px = self
                .particles
                .iter()
                .map(|p| [f64::from(p.pos_px[0]), f64::from(p.pos_px[1])])
                .collect();
        }
        let mut write = 0usize;
        for read in 0..self.particles.len() {
            let mut p = self.particles[read];
            let mut pos_d = self.pos_exact_px[read];
            p.age_ticks = p.age_ticks.saturating_add(1);
            if p.age_ticks >= p.max_ticks {
                continue;
            }
            p.vel_px[0] = (p.vel_px[0] + gx) * drag;
            p.vel_px[1] = (p.vel_px[1] + gy) * drag;
            for ((pos_f, vel_f), pd) in p.pos_px.iter_mut().zip(p.vel_px).zip(&mut pos_d) {
                if pd.abs() <= 65_536.0 {
                    let next_f = *pos_f + vel_f;
                    *pos_f = next_f;
                    *pd = f64::from(next_f);
                } else {
                    *pd += f64::from(vel_f);
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        *pos_f = pd.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
                    }
                }
            }
            let next_rot_d = f64::from(p.rotation_rad) + f64::from(spin);
            if next_rot_d.abs() <= 16.0 {
                p.rotation_rad += spin;
            } else {
                #[allow(clippy::cast_possible_truncation)]
                {
                    p.rotation_rad = next_rot_d.rem_euclid(std::f64::consts::TAU) as f32;
                }
            }
            if pos_d[0].is_finite()
                && pos_d[1].is_finite()
                && p.pos_px[0].is_finite()
                && p.pos_px[1].is_finite()
                && p.vel_px[0].is_finite()
                && p.vel_px[1].is_finite()
                && p.rotation_rad.is_finite()
            {
                self.particles[write] = p;
                self.pos_exact_px[write] = pos_d;
                write += 1;
            }
        }
        self.particles.truncate(write);
        self.pos_exact_px.truncate(write);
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

/// Hardened policy cap on GPU particle instances drawn per [`Particle2dPass::encode`] call (`16,384`).
pub const MAX_GPU_PARTICLE_INSTANCES_2D: usize = 16_384;

/// Straight-alpha vs additive blend mode for [`Particle2dPass`].
///
/// Under dual-target `lamp_share` MRT (`fs_particle_graded`), [`Self::Alpha`] attenuates
/// `@location(1)` `lamp_share` by `1 - color.a` (so opaque unlit smoke over a lamp pool receives
/// the full scene grade LUT), whereas [`Self::Additive`] leaves `@location(1)` `lamp_share`
/// unchanged (`0 * a + dst_share * 1 = dst_share`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParticleBlend2d {
    /// Straight-alpha compositing (`src.rgb * a + dst.rgb * (1 - a)`), attenuating `lamp_share` by `1 - a`.
    #[default]
    Alpha,
    /// Straight-alpha additive glow (`src.rgb * a + dst.rgb`), preserving underlying `lamp_share`.
    Additive,
}

const PARTICLE_ADDITIVE_BLEND_STATE_2D: BlendState = BlendState {
    color: BlendComponent {
        src_factor: BlendFactor::SrcAlpha,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    },
    alpha: BlendComponent {
        src_factor: BlendFactor::Zero,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    },
};

/// `32`-byte (`2 × vec4<f32>`) view uniform bound at `@group(0) @binding(0)` for [`Particle2dPass`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ParticleViewUniform2d {
    /// `[scene_zoom, art_zoom, 2.0 / target_w, 2.0 / target_h]`.
    pub zoom_inv_target: [f32; 4],
    /// `[origin_rem_x, origin_rem_y, wind_ax, wind_ay]`.
    pub rem_wind: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ParticleViewUniform2d>() == 32);
};

/// `128`-byte (`8 × vec4<f32>`) per-particle GPU vertex-instance payload for [`PARTICLES_2D_WGSL`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuParticleInstance2d {
    /// `[origin_rel_x, origin_rel_y, vx, vy]`.
    pub origin_v0: [f32; 4],
    /// `[ax, ay, age_sec, inv_lifetime_sec]`.
    pub accel_age_invlife: [f32; 4],
    /// `[size0_px, size1_px, size2_px, wind_factor]`.
    pub sizes_wind: [f32; 4],
    /// `[rot0_rad, rot_vel_rad_per_sec, u0, v0]`.
    pub rot_snap_uv0: [f32; 4],
    /// `[u1, v1, snap_flag, 0.0]`.
    pub uv1_flags: [f32; 4],
    /// Spawn RGBA keyframe (`t = 0.0`).
    pub color0: [f32; 4],
    /// Mid-life RGBA keyframe (`t = 0.5`).
    pub color1: [f32; 4],
    /// End-of-life RGBA keyframe (`t = 1.0`).
    pub color2: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuParticleInstance2d>() == 128);
};

impl GpuParticleInstance2d {
    /// Vertex buffer layout (`stride = 128`, `VertexStepMode::Instance`, `@location(0..=7)` `Float32x4`).
    #[must_use]
    pub fn vertex_layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 128,
            step_mode: VertexStepMode::Instance,
            attributes: (0..8_u32)
                .map(|loc| VertexAttribute {
                    offset: u64::from(loc) * 16,
                    shader_location: loc,
                    format: VertexFormat::Float32x4,
                })
                .collect(),
        }
    }
}

/// Authored world-space (`f64` `+100 km`-safe) 2D particle instance input for [`Particle2dPass`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GpuParticleInput2d {
    /// `f64` world-space particle spawn/current origin `[x, y]` in world pixels (`+100 km`-safe).
    pub origin_world: [f64; 2],
    /// Initial velocity `[vx, vy]` in world pixels per second.
    pub velocity_px_per_sec: [f32; 2],
    /// Constant acceleration `[ax, ay]` in world pixels per second².
    pub accel_px_per_sec2: [f32; 2],
    /// Elapsed particle age in seconds (`>= 0.0`).
    pub age_sec: f32,
    /// Total particle lifetime in seconds (`> 0.0`).
    pub lifetime_sec: f32,
    /// 3-keyframe (`t = 0.0, 0.5, 1.0`) quad edge size in world pixels.
    pub size_keyframes_px: [f32; 3],
    /// Scene wind acceleration coupling factor (`0.0` = unaffected, `1.0` = full wind).
    pub wind_factor: f32,
    /// Initial rotation in radians.
    pub rotation_rad: f32,
    /// Angular velocity in radians per second.
    pub angular_vel_rad_per_sec: f32,
    /// Normalized texture UV rectangle `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// 3-keyframe (`t = 0.0, 0.5, 1.0`) straight-alpha RGBA tint.
    pub color_keyframes: [[f32; 4]; 3],
}

impl Default for GpuParticleInput2d {
    fn default() -> Self {
        Self {
            origin_world: [0.0, 0.0],
            velocity_px_per_sec: [0.0, 0.0],
            accel_px_per_sec2: [0.0, 0.0],
            age_sec: 0.0,
            lifetime_sec: 1.0,
            size_keyframes_px: [4.0, 4.0, 4.0],
            wind_factor: 0.0,
            rotation_rad: 0.0,
            angular_vel_rad_per_sec: 0.0,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color_keyframes: [[1.0, 1.0, 1.0, 1.0]; 3],
        }
    }
}

impl GpuParticleInput2d {
    /// Convenience constructor for a stationary solid-color quad of `size_px` centered at `center_world`.
    #[must_use]
    pub const fn stationary_quad(center_world: [f64; 2], size_px: f32, color: [f32; 4]) -> Self {
        Self {
            origin_world: center_world,
            velocity_px_per_sec: [0.0, 0.0],
            accel_px_per_sec2: [0.0, 0.0],
            age_sec: 0.0,
            lifetime_sec: 1.0,
            size_keyframes_px: [size_px, size_px, size_px],
            wind_factor: 0.0,
            rotation_rad: 0.0,
            angular_vel_rad_per_sec: 0.0,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            color_keyframes: [color, color, color],
        }
    }
}

/// One draw batch of [`GpuParticleInput2d`] sharing a texture and [`ParticleBlend2d`].
#[derive(Debug, Default, Clone, PartialEq)]
pub struct GpuParticleBatch2d {
    /// Optional sprite/particle texture (`None` uses [`Particle2dPass`]'s built-in `1×1` opaque white texture).
    pub texture: Option<TextureHandle>,
    /// Straight-alpha vs additive blend pipeline.
    pub blend: ParticleBlend2d,
    /// Snap particle center to the `art_zoom` pixel grid before quad expansion.
    pub pixel_snap: bool,
    /// Live particles in submission order.
    pub particles: Vec<GpuParticleInput2d>,
}

impl GpuParticleBatch2d {
    /// Projects a deterministic fixed-tick [`ParticlePool2d`] into a [`GpuParticleBatch2d`],
    /// adding `world_offset` in `f64` so large-world `+100 km` emitters preserve sub-pixel precision.
    #[must_use]
    pub fn from_pool(
        pool: &ParticlePool2d,
        texture: Option<TextureHandle>,
        world_offset: [f64; 2],
    ) -> Self {
        let blend = match pool.config.blend {
            BlendMode::Additive => ParticleBlend2d::Additive,
            _ => ParticleBlend2d::Alpha,
        };
        let s0 = finite_clamp_2d(pool.config.size_start_end_px[0], 0.5, 4096.0, 4.0);
        let s2 = finite_clamp_2d(pool.config.size_start_end_px[1], 0.5, 4096.0, 2.0);
        let s1 = 0.5 * (s0 + s2);
        let clean_c = |c: [f32; 4]| {
            [
                finite_clamp_2d(c[0], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[1], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[2], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[3], 0.0, 1.0, 1.0),
            ]
        };
        let c0 = clean_c(pool.config.color_start);
        let c2 = clean_c(pool.config.color_end);
        let c1 = [
            0.5 * (c0[0] + c2[0]),
            0.5 * (c0[1] + c2[1]),
            0.5 * (c0[2] + c2[2]),
            0.5 * (c0[3] + c2[3]),
        ];
        let off_x = if world_offset[0].is_finite() {
            world_offset[0]
        } else {
            0.0
        };
        let off_y = if world_offset[1].is_finite() {
            world_offset[1]
        } else {
            0.0
        };

        let mut particles = Vec::with_capacity(pool.particles.len());
        for (idx, p) in pool.particles.iter().enumerate() {
            let exact = pool
                .pos_exact_px
                .get(idx)
                .copied()
                .unwrap_or([f64::from(p.pos_px[0]), f64::from(p.pos_px[1])]);
            if !exact[0].is_finite() || !exact[1].is_finite() {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let age = p.age_ticks as f32;
            #[allow(clippy::cast_precision_loss)]
            let life = p.max_ticks.max(1) as f32;
            particles.push(GpuParticleInput2d {
                origin_world: [exact[0] + off_x, exact[1] + off_y],
                velocity_px_per_sec: [0.0, 0.0],
                accel_px_per_sec2: [0.0, 0.0],
                age_sec: age,
                lifetime_sec: life,
                size_keyframes_px: [s0, s1, s2],
                wind_factor: 0.0,
                rotation_rad: finite_or_2d(p.rotation_rad, 0.0),
                angular_vel_rad_per_sec: 0.0,
                uv_rect: [0.0, 0.0, 1.0, 1.0],
                color_keyframes: [c0, c1, c2],
            });
        }

        Self {
            texture,
            blend,
            pixel_snap: false,
            particles,
        }
    }
}

/// Frame parameters for [`Particle2dPass::encode`].
#[derive(Debug, Clone, Copy)]
pub struct ParticleFrame2d<'a> {
    /// Destination `Rgba8Unorm` scene color attachment (`LoadOp::Load`).
    pub color_target: TextureHandle,
    /// Optional `R8Unorm` `lamp_share` attachment (`Some` binds dual-target `fs_particle_graded` MRT).
    pub lamp_share_target: Option<TextureHandle>,
    /// Scene target dimensions `[width, height]` in texels (`>= 1`).
    pub target_size: [u32; 2],
    /// Top-left target texel origin `[x, y]` in `scene_zoom` texels (`i64` for `+100 km` invariance).
    pub target_origin_texels: [i64; 2],
    /// Integer art zoom (`>= 1`).
    pub art_zoom: u32,
    /// Integer scene density (`>= 1`; `scene_zoom = art_zoom * density`).
    pub density: u32,
    /// Global wind acceleration `[ax, ay]` in world pixels per second² (`[0, 0]` when `reduced_motion` is true).
    pub wind_accel_px_per_sec2: [f32; 2],
    /// Ordered particle batches to render.
    pub batches: &'a [GpuParticleBatch2d],
}

/// Telemetry returned by [`Particle2dPass::encode`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParticlePassStats2d {
    /// Particle instances uploaded and drawn.
    pub instances: u32,
    /// GPU draw calls issued.
    pub draw_calls: u32,
    /// Whether dual-target `fs_particle_graded` (`Rgba8Unorm` + `R8Unorm` `lamp_share`) MRT was used.
    pub graded_mrt: bool,
}

/// Instanced 2D particle shader with single-target (`fs_particle`) and dual-target `lamp_share` MRT
/// (`fs_particle_graded`) entry points (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean,
/// `engine_render::particles` parity).
pub const PARTICLES_2D_WGSL: &str = r#"
struct ParticleViewUniform {
    zoom_inv_target: vec4<f32>,
    rem_wind: vec4<f32>,
};

@group(0) @binding(0) var<uniform> view: ParticleViewUniform;
@group(1) @binding(0) var particle_tex: texture_2d<f32>;
@group(1) @binding(1) var particle_samp: sampler;

struct ParticleInst {
    @location(0) origin_v0: vec4<f32>,
    @location(1) accel_age_invlife: vec4<f32>,
    @location(2) sizes_wind: vec4<f32>,
    @location(3) rot_snap_uv0: vec4<f32>,
    @location(4) uv1_flags: vec4<f32>,
    @location(5) color0: vec4<f32>,
    @location(6) color1: vec4<f32>,
    @location(7) color2: vec4<f32>,
};

struct ParticleVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_particle(@builtin(vertex_index) vid: u32, inst: ParticleInst) -> ParticleVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid % 6u];
    let age = max(inst.accel_age_invlife.z, 0.0);
    let t = clamp(age * inst.accel_age_invlife.w, 0.0, 1.0);
    let total_accel = inst.accel_age_invlife.xy + view.rem_wind.zw * inst.sizes_wind.w;
    var pos_rel = inst.origin_v0.xy + inst.origin_v0.zw * age + total_accel * (0.5 * age * age);
    if (inst.uv1_flags.z > 0.5) {
        let az = max(view.zoom_inv_target.y, 1.0);
        pos_rel = floor(pos_rel * az + vec2<f32>(0.5)) / az;
    }

    var size: f32;
    var col: vec4<f32>;
    if (t <= 0.5) {
        let k = clamp(t * 2.0, 0.0, 1.0);
        size = mix(inst.sizes_wind.x, inst.sizes_wind.y, k);
        col = mix(inst.color0, inst.color1, k);
    } else {
        let k = clamp(t * 2.0 - 1.0, 0.0, 1.0);
        size = mix(inst.sizes_wind.y, inst.sizes_wind.z, k);
        col = mix(inst.color1, inst.color2, k);
    }

    let rot = inst.rot_snap_uv0.x + inst.rot_snap_uv0.y * age;
    let cs = cos(rot);
    let sn = sin(rot);
    let local = (c - vec2<f32>(0.5, 0.5)) * max(size, 0.0);
    let rot_xy = vec2<f32>(local.x * cs - local.y * sn, local.x * sn + local.y * cs);
    let world_rel = pos_rel + rot_xy;
    let texel = world_rel * max(view.zoom_inv_target.x, 1.0) - view.rem_wind.xy;

    var out: ParticleVsOut;
    out.clip_pos = vec4<f32>(
        texel.x * view.zoom_inv_target.z - 1.0,
        1.0 - texel.y * view.zoom_inv_target.w,
        0.0,
        1.0,
    );
    out.uv = mix(inst.rot_snap_uv0.zw, inst.uv1_flags.xy, c);
    out.color = col;
    return out;
}

@fragment
fn fs_particle(in: ParticleVsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(particle_tex, particle_samp, in.uv);
    let a = clamp(tex.a * in.color.a, 0.0, 1.0);
    if (a <= 0.0) {
        discard;
    }
    return vec4<f32>(tex.rgb * in.color.rgb, a);
}

struct GradedParticleOut {
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
};

@fragment
fn fs_particle_graded(in: ParticleVsOut) -> GradedParticleOut {
    let tex = textureSample(particle_tex, particle_samp, in.uv);
    let a = clamp(tex.a * in.color.a, 0.0, 1.0);
    if (a <= 0.0) {
        discard;
    }
    var out: GradedParticleOut;
    out.color = vec4<f32>(tex.rgb * in.color.rgb, a);
    out.share = vec4<f32>(0.0, 0.0, 0.0, a);
    return out;
}
"#;

#[derive(Debug, Clone, Copy)]
struct ParticleDrawRun2d {
    texture: TextureHandle,
    blend: ParticleBlend2d,
    start: u32,
    count: u32,
}

/// Composable GPU instanced 2D particle renderer with lazy dual-target `fs_particle_graded`
/// `lamp_share = 0.0` MRT support (`engine_render::particles::ParticlePass` parity).
#[derive(Debug)]
pub struct Particle2dPass {
    /// The view uniform and instance buffer the next encode writes.
    set: ParticleEncodeSet2d,
    /// Copies of `set` for encodes that overlap an open encoder's.
    copies: EncodeCopies<ParticleEncodeSet2d>,
    view_bgl: BindGroupLayoutHandle,
    tex_bgl: BindGroupLayoutHandle,
    nearest_sampler: SamplerHandle,
    white_1x1_tex: TextureHandle,
    white_1x1_bg: BindGroupHandle,
    shader: ShaderHandle,
    alpha_pipe: RenderPipelineHandle,
    additive_pipe: RenderPipelineHandle,
    graded_pipes: Option<(RenderPipelineHandle, RenderPipelineHandle)>,
    tex_bg_cache: HashMap<TextureHandle, BindGroupHandle>,
    retired_bgs: Vec<BindGroupHandle>,
    scratch_instances: Vec<GpuParticleInstance2d>,
    scratch_runs: Vec<ParticleDrawRun2d>,
}

/// The resources one [`Particle2dPass::encode`] writes and records with.
#[derive(Debug)]
struct ParticleEncodeSet2d {
    view_ubo: BufferHandle,
    view_bg: BindGroupHandle,
    inst_vbo: BufferHandle,
    inst_cap: usize,
}

impl ParticleEncodeSet2d {
    const INITIAL_CAP: usize = 32;

    fn create(gpu: &mut GpuDevice, view_bgl: BindGroupLayoutHandle) -> Result<Self, GpuError> {
        let view_ubo = gpu.create_buffer(&BufferDesc {
            label: "particles_2d_view_ubo".to_owned(),
            size_bytes: u64::try_from(std::mem::size_of::<ParticleViewUniform2d>()).unwrap_or(32),
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })?;
        let view_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "particles_2d_view_bg".to_owned(),
            layout: view_bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: view_ubo,
                    offset: 0,
                    size: None,
                },
            }],
        })?;
        let inst_vbo = gpu.create_buffer(&BufferDesc {
            label: "particles_2d_inst_vbo".to_owned(),
            size_bytes: u64::try_from(
                Self::INITIAL_CAP * std::mem::size_of::<GpuParticleInstance2d>(),
            )
            .unwrap_or(4096),
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
        })?;
        Ok(Self {
            view_ubo,
            view_bg,
            inst_vbo,
            inst_cap: Self::INITIAL_CAP,
        })
    }
}

impl EncodeSet for ParticleEncodeSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_bind_group(self.view_bg);
        let _ = gpu.destroy_buffer(self.view_ubo);
        let _ = gpu.destroy_buffer(self.inst_vbo);
    }
}

impl Particle2dPass {
    /// Creates a [`Particle2dPass`], validating [`PARTICLES_2D_WGSL`] against
    /// `ShaderTier::WebGl2Compat` and leaving dual-target `graded_pipes` uncompiled until a frame
    /// actually supplies `lamp_share_target`.
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        #[cfg(feature = "naga-validate")]
        {
            let validated = engine_gpu::validate_contract(&engine_gpu::ShaderContract {
                name: "particles_2d".to_owned(),
                tier: engine_gpu::ShaderTier::WebGl2Compat,
                wgsl: PARTICLES_2D_WGSL.to_owned(),
                entry_points: vec![
                    engine_gpu::EntryPointSpec {
                        name: "vs_particle".to_owned(),
                        stage: engine_gpu::ShaderStage::Vertex,
                    },
                    engine_gpu::EntryPointSpec {
                        name: "fs_particle".to_owned(),
                        stage: engine_gpu::ShaderStage::Fragment,
                    },
                    engine_gpu::EntryPointSpec {
                        name: "fs_particle_graded".to_owned(),
                        stage: engine_gpu::ShaderStage::Fragment,
                    },
                ],
                ..engine_gpu::ShaderContract::default()
            })?;
            validated.assert_struct_layout::<ParticleViewUniform2d>(
                "ParticleViewUniform",
                &[
                    (
                        "zoom_inv_target",
                        std::mem::offset_of!(ParticleViewUniform2d, zoom_inv_target),
                    ),
                    (
                        "rem_wind",
                        std::mem::offset_of!(ParticleViewUniform2d, rem_wind),
                    ),
                ],
            )?;
        }

        gpu.run_transactional(Self::new_inner)
    }

    fn new_inner(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let view_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "particles_2d_view_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let set = ParticleEncodeSet2d::create(gpu, view_bgl)?;
        let tex_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "particles_2d_tex_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
            ],
        })?;
        let nearest_sampler = gpu.create_sampler(&SamplerDesc {
            label: "particles_2d_nearest_sampler".to_owned(),
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            ..SamplerDesc::default()
        })?;
        let white_1x1_tex = gpu.create_texture(&TextureDesc {
            label: "particles_2d_white_1x1".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(white_1x1_tex, &[255, 255, 255, 255])?;
        let white_1x1_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "particles_2d_white_1x1_bg".to_owned(),
            layout: tex_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(white_1x1_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(nearest_sampler),
                },
            ],
        })?;
        let shader = gpu.create_shader(&ShaderDesc {
            label: "particles_2d_wgsl".to_owned(),
            wgsl: PARTICLES_2D_WGSL.to_owned(),
        })?;

        let vbo_layout = GpuParticleInstance2d::vertex_layout();
        let alpha_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "particles_2d_alpha_pipe".to_owned(),
            shader,
            vertex_entry: "vs_particle".to_owned(),
            fragment_entry: Some("fs_particle".to_owned()),
            bind_group_layouts: vec![view_bgl, tex_bgl],
            vertex_buffers: vec![vbo_layout.clone()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        let additive_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "particles_2d_additive_pipe".to_owned(),
            shader,
            vertex_entry: "vs_particle".to_owned(),
            fragment_entry: Some("fs_particle".to_owned()),
            bind_group_layouts: vec![view_bgl, tex_bgl],
            vertex_buffers: vec![vbo_layout],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Custom(PARTICLE_ADDITIVE_BLEND_STATE_2D),
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;

        Ok(Self {
            set,
            copies: EncodeCopies::default(),
            view_bgl,
            tex_bgl,
            nearest_sampler,
            white_1x1_tex,
            white_1x1_bg,
            shader,
            alpha_pipe,
            additive_pipe,
            graded_pipes: None,
            tex_bg_cache: HashMap::new(),
            retired_bgs: Vec::new(),
            scratch_instances: Vec::with_capacity(ParticleEncodeSet2d::INITIAL_CAP),
            scratch_runs: Vec::new(),
        })
    }

    /// Returns `true` when the dual-target `fs_particle_graded` pipelines have been compiled.
    #[must_use]
    pub const fn has_graded_pipelines(&self) -> bool {
        self.graded_pipes.is_some()
    }

    /// Flushes retired texture bind groups from prior completed frame submissions.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) {
        for bg in self.retired_bgs.drain(..) {
            let _ = gpu.destroy_bind_group(bg);
        }
    }

    fn ensure_graded_pipelines(
        &mut self,
        gpu: &mut GpuDevice,
    ) -> Result<(RenderPipelineHandle, RenderPipelineHandle), GpuError> {
        if let Some(pipes) = self.graded_pipes {
            return Ok(pipes);
        }
        let vbo_layout = GpuParticleInstance2d::vertex_layout();
        let alpha_g = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "particles_2d_alpha_graded_pipe".to_owned(),
            shader: self.shader,
            vertex_entry: "vs_particle".to_owned(),
            fragment_entry: Some("fs_particle_graded".to_owned()),
            bind_group_layouts: vec![self.view_bgl, self.tex_bgl],
            vertex_buffers: vec![vbo_layout.clone()],
            color_targets: vec![
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::AlphaBlend,
                },
                ColorTargetState {
                    format: TextureFormat::R8Unorm,
                    blend: BlendMode::AlphaBlend,
                },
            ],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        let additive_g = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "particles_2d_additive_graded_pipe".to_owned(),
            shader: self.shader,
            vertex_entry: "vs_particle".to_owned(),
            fragment_entry: Some("fs_particle_graded".to_owned()),
            bind_group_layouts: vec![self.view_bgl, self.tex_bgl],
            vertex_buffers: vec![vbo_layout],
            color_targets: vec![
                ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Custom(PARTICLE_ADDITIVE_BLEND_STATE_2D),
                },
                ColorTargetState {
                    format: TextureFormat::R8Unorm,
                    blend: BlendMode::Custom(PARTICLE_ADDITIVE_BLEND_STATE_2D),
                },
            ],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(alpha_g);
                return Err(e);
            }
        };
        self.graded_pipes = Some((alpha_g, additive_g));
        Ok((alpha_g, additive_g))
    }

    fn ensure_tex_bg(
        &mut self,
        gpu: &mut GpuDevice,
        tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        if tex == self.white_1x1_tex {
            return Ok(self.white_1x1_bg);
        }
        if let Some(&bg) = self.tex_bg_cache.get(&tex) {
            if gpu.texture_dimensions(tex).is_ok() {
                return Ok(bg);
            }
            self.tex_bg_cache.remove(&tex);
            self.retired_bgs.push(bg);
        }
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "particles_2d_tex_bg".to_owned(),
            layout: self.tex_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(self.nearest_sampler),
                },
            ],
        })?;
        self.tex_bg_cache.insert(tex, bg);
        Ok(bg)
    }

    /// Encodes instanced 2D particle batches onto `frame.color_target` (`LoadOp::Load`), and onto
    /// `frame.lamp_share_target` (`@location(1)` `R8Unorm`) when present.
    pub fn encode(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        frame: &ParticleFrame2d<'_>,
    ) -> Result<ParticlePassStats2d, GpuError> {
        self.begin_frame(gpu);
        let [tw, th] = frame.target_size;
        if tw == 0 || th == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "ParticleFrame2d::target_size",
                detail: format!("target_size must be non-zero, got {tw}x{th}"),
            });
        }
        let color_fmt = gpu.texture_format(frame.color_target)?;
        if color_fmt != TextureFormat::Rgba8Unorm {
            return Err(GpuError::InvalidDescriptor {
                field: "ParticleFrame2d::color_target",
                detail: format!(
                    "Particle2dPass requires TextureFormat::Rgba8Unorm color_target, got {color_fmt:?}"
                ),
            });
        }
        if let Some(share_tex) = frame.lamp_share_target {
            let share_fmt = gpu.texture_format(share_tex)?;
            if share_fmt != TextureFormat::R8Unorm {
                return Err(GpuError::InvalidDescriptor {
                    field: "ParticleFrame2d::lamp_share_target",
                    detail: format!(
                        "Particle2dPass requires TextureFormat::R8Unorm lamp_share_target, got {share_fmt:?}"
                    ),
                });
            }
        }

        let art_zoom = frame.art_zoom.max(1);
        let density = frame.density.max(1);
        let scene_zoom_u64 = u64::from(art_zoom)
            .saturating_mul(u64::from(density))
            .max(1);
        let scene_zoom_i64 = i64::try_from(scene_zoom_u64).unwrap_or(i64::MAX).max(1);
        let w0_x = frame.target_origin_texels[0].div_euclid(scene_zoom_i64);
        let w0_y = frame.target_origin_texels[1].div_euclid(scene_zoom_i64);
        let rem_x = frame.target_origin_texels[0].rem_euclid(scene_zoom_i64);
        let rem_y = frame.target_origin_texels[1].rem_euclid(scene_zoom_i64);

        #[allow(clippy::cast_precision_loss)]
        let w0_f64 = [w0_x as f64, w0_y as f64];

        self.scratch_instances.clear();
        self.scratch_runs.clear();

        let clean_c = |c: [f32; 4]| {
            [
                finite_clamp_2d(c[0], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[1], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[2], 0.0, 16.0, 1.0),
                finite_clamp_2d(c[3], 0.0, 1.0, 1.0),
            ]
        };

        for batch in frame.batches {
            if batch.particles.is_empty()
                || self.scratch_instances.len() >= MAX_GPU_PARTICLE_INSTANCES_2D
            {
                continue;
            }
            let tex = batch.texture.unwrap_or(self.white_1x1_tex);
            let snap_flag = if batch.pixel_snap { 1.0 } else { 0.0 };
            for p in &batch.particles {
                if self.scratch_instances.len() >= MAX_GPU_PARTICLE_INSTANCES_2D {
                    break;
                }
                if !p.origin_world[0].is_finite()
                    || !p.origin_world[1].is_finite()
                    || !p.lifetime_sec.is_finite()
                    || p.lifetime_sec <= 0.0
                {
                    continue;
                }
                let rx = p.origin_world[0] - w0_f64[0];
                let ry = p.origin_world[1] - w0_f64[1];
                if !rx.is_finite() || !ry.is_finite() || rx.abs() > 1.0e9 || ry.abs() > 1.0e9 {
                    continue;
                }
                #[allow(clippy::cast_possible_truncation)]
                let rel = [rx as f32, ry as f32];
                let age = finite_clamp_2d(p.age_sec, 0.0, 1.0e9, 0.0);
                let inv_life = 1.0 / p.lifetime_sec.max(1e-6);
                if !inv_life.is_finite() {
                    continue;
                }
                let start_idx = u32::try_from(self.scratch_instances.len()).unwrap_or(0);
                self.scratch_instances.push(GpuParticleInstance2d {
                    origin_v0: [
                        rel[0],
                        rel[1],
                        finite_or_2d(p.velocity_px_per_sec[0], 0.0),
                        finite_or_2d(p.velocity_px_per_sec[1], 0.0),
                    ],
                    accel_age_invlife: [
                        finite_or_2d(p.accel_px_per_sec2[0], 0.0),
                        finite_or_2d(p.accel_px_per_sec2[1], 0.0),
                        age,
                        inv_life,
                    ],
                    sizes_wind: [
                        finite_clamp_2d(p.size_keyframes_px[0], 0.0, 8192.0, 0.0),
                        finite_clamp_2d(p.size_keyframes_px[1], 0.0, 8192.0, 0.0),
                        finite_clamp_2d(p.size_keyframes_px[2], 0.0, 8192.0, 0.0),
                        finite_clamp_2d(p.wind_factor, -16.0, 16.0, 0.0),
                    ],
                    rot_snap_uv0: [
                        finite_or_2d(p.rotation_rad, 0.0),
                        finite_or_2d(p.angular_vel_rad_per_sec, 0.0),
                        finite_clamp_2d(p.uv_rect[0], 0.0, 1.0, 0.0),
                        finite_clamp_2d(p.uv_rect[1], 0.0, 1.0, 0.0),
                    ],
                    uv1_flags: [
                        finite_clamp_2d(p.uv_rect[2], 0.0, 1.0, 1.0),
                        finite_clamp_2d(p.uv_rect[3], 0.0, 1.0, 1.0),
                        snap_flag,
                        0.0,
                    ],
                    color0: clean_c(p.color_keyframes[0]),
                    color1: clean_c(p.color_keyframes[1]),
                    color2: clean_c(p.color_keyframes[2]),
                });
                match self.scratch_runs.last_mut() {
                    Some(last) if last.texture == tex && last.blend == batch.blend => {
                        last.count = last.count.saturating_add(1);
                    }
                    _ => self.scratch_runs.push(ParticleDrawRun2d {
                        texture: tex,
                        blend: batch.blend,
                        start: start_idx,
                        count: 1,
                    }),
                }
            }
        }

        let graded_mrt = frame.lamp_share_target.is_some();
        if self.scratch_instances.is_empty() {
            return Ok(ParticlePassStats2d {
                instances: 0,
                draw_calls: 0,
                graded_mrt,
            });
        }

        // An open encoder that recorded with the current set gets to keep it.
        let view_bgl = self.view_bgl;
        self.copies.claim(gpu, enc, &mut self.set, |gpu| {
            ParticleEncodeSet2d::create(gpu, view_bgl)
        })?;
        if self.scratch_instances.len() > self.set.inst_cap {
            let new_cap = self
                .scratch_instances
                .len()
                .next_power_of_two()
                .min(MAX_GPU_PARTICLE_INSTANCES_2D);
            let new_vbo = gpu.create_buffer(&BufferDesc {
                label: "particles_2d_inst_vbo".to_owned(),
                size_bytes: u64::try_from(new_cap * std::mem::size_of::<GpuParticleInstance2d>())
                    .unwrap_or(4096),
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            // No open encoder recorded with the set this encode claimed.
            let old_vbo = std::mem::replace(&mut self.set.inst_vbo, new_vbo);
            let _ = gpu.destroy_buffer(old_vbo);
            self.set.inst_cap = new_cap;
        }

        let (alpha_pipe, additive_pipe) = if graded_mrt {
            self.ensure_graded_pipelines(gpu)?
        } else {
            (self.alpha_pipe, self.additive_pipe)
        };

        let mut run_bgs = Vec::with_capacity(self.scratch_runs.len());
        for i in 0..self.scratch_runs.len() {
            let tex = self.scratch_runs[i].texture;
            let bg = self.ensure_tex_bg(gpu, tex)?;
            run_bgs.push((self.scratch_runs[i], bg));
        }

        #[allow(clippy::cast_precision_loss)]
        let view_u = ParticleViewUniform2d {
            zoom_inv_target: [
                scene_zoom_u64 as f32,
                art_zoom as f32,
                2.0 / (tw as f32),
                2.0 / (th as f32),
            ],
            rem_wind: [
                rem_x as f32,
                rem_y as f32,
                finite_or_2d(frame.wind_accel_px_per_sec2[0], 0.0),
                finite_or_2d(frame.wind_accel_px_per_sec2[1], 0.0),
            ],
        };
        gpu.write_buffer(self.set.view_ubo, 0, bytemuck::bytes_of(&view_u))?;
        gpu.write_buffer(
            self.set.inst_vbo,
            0,
            bytemuck::cast_slice(&self.scratch_instances),
        )?;

        let mut attachments = vec![ColorAttachment {
            target: ColorTarget::Texture(frame.color_target),
            resolve_target: None,
            load: LoadOp::Load,
            store: StoreOp::Store,
        }];
        if let Some(share_tex) = frame.lamp_share_target {
            attachments.push(ColorAttachment {
                target: ColorTarget::Texture(share_tex),
                resolve_target: None,
                load: LoadOp::Load,
                store: StoreOp::Store,
            });
        }

        let view_bg = self.set.view_bg;
        let inst_vbo = self.set.inst_vbo;
        let inst_bytes =
            u64::try_from(std::mem::size_of_val(self.scratch_instances.as_slice())).unwrap_or(0);

        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "particles_2d_pass".to_owned(),
                color_attachments: attachments,
                depth_attachment: None,
            },
            |rp| {
                rp.set_bind_group(0, view_bg)?;
                rp.set_vertex_buffer_slice(0, inst_vbo, 0, Some(inst_bytes))?;
                let mut current_pipe: Option<RenderPipelineHandle> = None;
                for &(run, tex_bg) in &run_bgs {
                    let pipe = match run.blend {
                        ParticleBlend2d::Alpha => alpha_pipe,
                        ParticleBlend2d::Additive => additive_pipe,
                    };
                    if current_pipe != Some(pipe) {
                        rp.set_pipeline(pipe)?;
                        current_pipe = Some(pipe);
                    }
                    rp.set_bind_group(1, tex_bg)?;
                    rp.draw(0..6, run.start..(run.start + run.count));
                }
                Ok(())
            },
        )?;

        Ok(ParticlePassStats2d {
            instances: u32::try_from(self.scratch_instances.len()).unwrap_or(u32::MAX),
            draw_calls: u32::try_from(run_bgs.len()).unwrap_or(u32::MAX),
            graded_mrt,
        })
    }

    /// Releases all GPU resources owned by this pass cleanly.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        self.begin_frame(gpu);
        for (_, bg) in self.tex_bg_cache.drain() {
            let _ = gpu.destroy_bind_group(bg);
        }
        if let Some((ag, adg)) = self.graded_pipes.take() {
            let _ = gpu.destroy_render_pipeline(adg);
            let _ = gpu.destroy_render_pipeline(ag);
        }
        self.copies.destroy(gpu);
        self.set.destroy(gpu);
        gpu.destroy_render_pipeline(self.additive_pipe)?;
        gpu.destroy_render_pipeline(self.alpha_pipe)?;
        gpu.destroy_shader(self.shader)?;
        gpu.destroy_bind_group(self.white_1x1_bg)?;
        gpu.destroy_texture(self.white_1x1_tex)?;
        gpu.destroy_sampler(self.nearest_sampler)?;
        gpu.destroy_bind_group_layout(self.tex_bgl)?;
        gpu.destroy_bind_group_layout(self.view_bgl)?;
        Ok(())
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

        // Pin exact 64-bit native vs 32-bit Wasm (`village_2d`) cross-width golden digest.
        let mut embers = ParticlePool2d::new(
            ParticleEmitterConfig2d {
                origin_px: [68.0, 52.0],
                spawn_jitter_px: [4.0, 2.0],
                base_vel_px_per_tick: [0.02, -0.52],
                vel_jitter_px_per_tick: [0.22, 0.16],
                size_start_end_px: [4.0, 1.5],
                ..ParticleEmitterConfig2d::default()
            },
            32,
            0x5041_5449_4E41_3244,
        );
        for _ in 0..28 {
            embers.spawn(1);
            embers.step_tick();
        }
        assert_eq!(embers.state_digest_u64(), 0xc7b6_429b_bebe_4c49);
    }
}
