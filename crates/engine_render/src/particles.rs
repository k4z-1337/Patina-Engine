//! Seeded fixed-tick emitters and an instanced World2d particle pass. Simulation uses the
//! shared (X,Y,H) convention. Rendering projects the ground coordinates before
//! applying height in view pixels, with one quad per particle.
mod pass;
pub(crate) use pass::ParticlePass;

use crate::SpriteRect;
use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{
    App, Color, Entity, Environment, GlobalTransform, GridProjection, InheritedVisibility,
    ParticleBlendMode, ParticleEmitterConfig2d, Plugin, Resources, Stage, Time, Transform,
    Visibility, World,
};
use engine_ecs::Parent;
use glam::{Vec2, Vec3};
use std::sync::Arc;

/// Straight-alpha compositing or alpha-weighted additive RGB (preserving destination alpha).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleBlend {
    Alpha,
    Additive,
}

impl From<ParticleBlendMode> for ParticleBlend {
    fn from(mode: ParticleBlendMode) -> Self {
        match mode {
            ParticleBlendMode::Alpha => Self::Alpha,
            ParticleBlendMode::Additive => Self::Additive,
        }
    }
}

struct DefaultParticleTexture(Handle<ImageAsset>);

/// A host that resolves images itself can provide a closed set of project
/// textures. With this resource present, an unknown image never falls through
/// to the game's file loader. Blank paths still use the built-in white pixel.
#[derive(Default)]
pub struct ParticleTextures(pub std::collections::BTreeMap<String, Handle<ImageAsset>>);

struct SyncedAuthoredEmitter {
    last_config: ParticleEmitterConfig2d,
}

/// Size in world pixels and raw sRGB tint at birth, half life, and death. The GPU interpolates
/// each segment linearly. Particles paint over World2d before the look stack and UI.
#[derive(Debug, Clone)]
pub struct ParticleStyle {
    pub image: Handle<ImageAsset>,
    pub frame: Option<SpriteRect>,
    pub blend: ParticleBlend,
    pub sizes: [Vec2; 3],
    pub colors: [Color; 3],
    /// Orders particle effects relative to each other; ties retain stable spawn order.
    pub layer: i16,
}
impl ParticleStyle {
    pub fn new(image: Handle<ImageAsset>, size: Vec2) -> Self {
        Self {
            image,
            frame: None,
            blend: ParticleBlend::Alpha,
            sizes: [size; 3],
            colors: [Color::WHITE; 3],
            layer: 0,
        }
    }
}

/// World-space motion in px, px/s and px/s². Spread is the half-width of an independent
/// uniform distribution along each axis. Wind response 1 advects at the current weather wind.
#[derive(Debug, Default, Clone, Copy)]
pub struct ParticleMotion {
    pub offset: Vec3,
    pub position_spread: Vec3,
    pub velocity: Vec3,
    pub velocity_spread: Vec3,
    pub acceleration: Vec3,
    pub wind_response: f32,
}

/// Emits on the fixed simulation clock. `interval_ticks == 0` disables periodic emission.
/// Calling [`Self::burst`] enqueues extra births for the next tick. Live particles retain
/// their birth parameters and survive emitter movement or despawn.
#[derive(Debug, Clone)]
pub struct ParticleEmitter2d {
    pub style: Arc<ParticleStyle>,
    pub motion: ParticleMotion,
    /// Inclusive range; zero is clamped to a one-tick lifetime.
    pub lifetime_ticks: [u16; 2],
    pub interval_ticks: u32,
    pub per_interval: u32,
    queued: u32,
    elapsed: u32,
    random: u64,
}
impl ParticleEmitter2d {
    pub fn new(style: Arc<ParticleStyle>, seed: u64) -> Self {
        Self {
            style,
            motion: ParticleMotion::default(),
            lifetime_ticks: [60; 2],
            interval_ticks: 0,
            per_interval: 1,
            queued: 0,
            elapsed: 0,
            random: seed,
        }
    }
    pub fn burst(&mut self, count: u32) {
        self.queued = self.queued.saturating_add(count);
    }
    fn sample(&mut self) -> u32 {
        self.random = self.random.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.random;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 32) as u32
    }
    fn jitter(&mut self) -> Vec3 {
        let mut coordinate = || (self.sample() >> 8) as f32 * (2.0 / 16_777_216.0) - 1.0;
        Vec3::new(coordinate(), coordinate(), coordinate())
    }
    fn count(&mut self) -> u32 {
        let mut n = std::mem::take(&mut self.queued);
        if self.interval_ticks > 0 {
            if self.elapsed == 0 {
                n = n.saturating_add(self.per_interval);
            }
            self.elapsed = (self.elapsed.wrapping_add(1)) % self.interval_ticks;
        } else {
            self.elapsed = 0;
        }
        n
    }
}

/// WebGL2-safe upper bound. At the packed 84-byte instance stride the maximum vertex
/// buffer is 84 MiB, below the 256 MiB WebGPU baseline.
pub const MAX_LIVE_PARTICLES: u32 = 1_048_576;

/// Global live-instance cap, including simultaneous bursts, clamped to [`MAX_LIVE_PARTICLES`].
#[derive(Debug, Clone, Copy)]
pub struct ParticleBudget {
    pub max_live: u32,
}
impl Default for ParticleBudget {
    fn default() -> Self {
        Self { max_live: 8192 }
    }
}

struct Particle {
    style: Arc<ParticleStyle>,
    origin: Vec3,
    velocity: Vec3,
    acceleration: Vec3,
    wind_response: f32,
    drift: Vec3,
    prior_drift: Vec3,
    age: u16,
    life: u16,
    step: f32,
}

/// Fixed-step pool and current capacity pressure.
#[derive(Default)]
pub struct ParticleSystem {
    particles: Vec<Particle>,
    emitters: Vec<Entity>,
    dropped: u64,
}
impl ParticleSystem {
    pub fn live_count(&self) -> usize {
        self.particles.len()
    }
    /// Births discarded due to the budget since the system was installed.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}

/// Opt-in emitter simulation and render extraction.
#[derive(Default)]
pub struct ParticlePlugin;
impl Plugin for ParticlePlugin {
    fn build(&self, app: &mut App) {
        if app.resources.get::<ParticleSystem>().is_some() {
            return;
        }
        app.insert_resource(ParticleSystem::default());
        app.resources.get_or_insert_default::<ParticleBudget>();
        app.add_system(Stage::FixedUpdate, step_particles);
        app.add_extract_system(extract_particles);
    }
}

/// Synchronizes authored [`ParticleEmitterConfig2d`] components into live GPU [`ParticleEmitter2d`]
/// components using either the configured project texture or a cached crisp 1×1 white quad.
pub fn sync_authored_particle_emitters(world: &mut World, res: &mut Resources) {
    let mut to_remove = Vec::new();
    let mut to_sync: Vec<(Entity, ParticleEmitterConfig2d)> = Vec::new();
    for (entity, config, synced) in world
        .query::<(
            Entity,
            &ParticleEmitterConfig2d,
            Option<&SyncedAuthoredEmitter>,
        )>()
        .iter()
    {
        let missing = !config.image.is_empty()
            && res
                .get::<ParticleTextures>()
                .is_some_and(|textures| !textures.0.contains_key(&config.image));
        if !config.enabled || missing || config.validate().is_err() {
            if synced.is_some() {
                to_remove.push(entity);
            }
            continue;
        }
        if synced.is_none_or(|s| s.last_config != *config) {
            to_sync.push((entity, config.clone()));
        }
    }
    for entity in world
        .query::<Entity>()
        .with::<&SyncedAuthoredEmitter>()
        .without::<&ParticleEmitterConfig2d>()
        .iter()
    {
        to_remove.push(entity);
    }
    for entity in to_remove {
        let _ = world.remove::<(ParticleEmitter2d, SyncedAuthoredEmitter)>(entity);
    }
    if to_sync.is_empty() {
        return;
    }
    to_sync.sort_unstable_by_key(|(e, _)| e.to_bits().get());

    let needs_default = to_sync.iter().any(|(_, c)| c.image.is_empty());
    let default_tex = if needs_default {
        if let Some(cached) = res.get::<DefaultParticleTexture>() {
            Some(cached.0.clone())
        } else if let Some(assets) = res.get_mut::<AssetServer>() {
            let handle = assets.insert(ImageAsset::solid(1, 1, [255, 255, 255, 255]));
            res.insert(DefaultParticleTexture(handle.clone()));
            Some(handle)
        } else {
            None
        }
    } else {
        None
    };

    let mut built = Vec::with_capacity(to_sync.len());
    for (entity, config) in to_sync {
        let image = if config.image.is_empty() {
            let Some(ref h) = default_tex else {
                continue;
            };
            h.clone()
        } else if let Some(textures) = res.get::<ParticleTextures>() {
            let Some(h) = textures.0.get(&config.image) else {
                continue;
            };
            h.clone()
        } else {
            let Some(assets) = res.get_mut::<AssetServer>() else {
                continue;
            };
            assets.load_image(&config.image)
        };
        let style = Arc::new(ParticleStyle {
            image,
            frame: None,
            blend: config.blend.into(),
            sizes: [
                Vec2::from_array(config.size_start),
                Vec2::from_array(config.size_mid),
                Vec2::from_array(config.size_end),
            ],
            colors: [
                Color::rgba(
                    config.color_start[0],
                    config.color_start[1],
                    config.color_start[2],
                    config.color_start[3],
                ),
                Color::rgba(
                    config.color_mid[0],
                    config.color_mid[1],
                    config.color_mid[2],
                    config.color_mid[3],
                ),
                Color::rgba(
                    config.color_end[0],
                    config.color_end[1],
                    config.color_end[2],
                    config.color_end[3],
                ),
            ],
            layer: config.layer,
        });
        let mut emitter = ParticleEmitter2d::new(style, config.seed);
        emitter.motion = ParticleMotion {
            offset: config.offset_vec3(),
            position_spread: config.position_spread_vec3(),
            velocity: config.velocity_vec3(),
            velocity_spread: config.velocity_spread_vec3(),
            acceleration: config.acceleration_vec3(),
            wind_response: config.wind_response,
        };
        emitter.lifetime_ticks = [config.lifetime_min_ticks, config.lifetime_max_ticks];
        emitter.interval_ticks = config.interval_ticks;
        emitter.per_interval = config.per_interval;
        if config.initial_burst > 0 {
            emitter.burst(config.initial_burst);
        }
        built.push((entity, emitter, config));
    }

    for (entity, emitter, last_config) in built {
        let _ = world.insert(entity, (emitter, SyncedAuthoredEmitter { last_config }));
    }
}

/// Advances lifetimes and integrates changing wind on fixed ticks. Ballistic motion and
/// appearance are evaluated analytically in the vertex shader.
pub fn step_particles(world: &mut World, res: &mut Resources) {
    sync_authored_particle_emitters(world, res);
    let dt = res.get::<Time>().map_or(1.0 / 60.0, Time::fixed_delta_secs);
    let wind = res
        .get::<Environment>()
        .map_or(Vec3::ZERO, |env| env.weather().wind);
    let cap = res
        .get::<ParticleBudget>()
        .copied()
        .unwrap_or_default()
        .max_live
        .min(MAX_LIVE_PARTICLES) as usize;
    let system = res.get_or_insert_default::<ParticleSystem>();
    system.particles.retain_mut(|p| {
        p.age = p.age.saturating_add(1);
        p.prior_drift = p.drift;
        p.drift += wind * (p.wind_response * dt);
        p.age < p.life
    });
    system.particles.truncate(cap);
    system.emitters.clear();
    system
        .emitters
        .extend(world.query::<Entity>().with::<&ParticleEmitter2d>().iter());
    system.emitters.sort_unstable_by_key(|e| e.to_bits().get());
    for &entity in &system.emitters {
        let Ok((emitter, t, g, parent, visible, inherited)) = world.query_one_mut::<(
            &mut ParticleEmitter2d,
            Option<&Transform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>(entity) else {
            continue;
        };
        let requested = emitter.count();
        if requested == 0 || visible.is_some_and(|v| !v.visible) || inherited.is_some_and(|v| !v.0)
        {
            continue;
        }
        let pivot = if parent.is_some() {
            g.map_or_else(
                || t.map_or(Vec2::ZERO, Transform::xy),
                |global| global.translation().truncate(),
            )
        } else {
            t.map_or(Vec2::ZERO, Transform::xy)
        };
        let m = emitter.motion;
        if !pivot.is_finite()
            || !m.offset.is_finite()
            || !m.position_spread.is_finite()
            || !m.velocity.is_finite()
            || !m.velocity_spread.is_finite()
            || !m.acceleration.is_finite()
            || !m.wind_response.is_finite()
        {
            continue;
        }
        let count = (requested as usize).min(cap - system.particles.len());
        system.dropped = system
            .dropped
            .saturating_add(requested as u64 - count as u64);
        let lo = emitter.lifetime_ticks[0]
            .min(emitter.lifetime_ticks[1])
            .max(1);
        let hi = emitter.lifetime_ticks[0]
            .max(emitter.lifetime_ticks[1])
            .max(1);
        for _ in 0..count {
            let origin = pivot.extend(0.0) + m.offset + emitter.jitter() * m.position_spread;
            let velocity = m.velocity + emitter.jitter() * m.velocity_spread;
            let life = u32::from(lo) + emitter.sample() % (1 + u32::from(hi) - u32::from(lo));
            system.particles.push(Particle {
                style: Arc::clone(&emitter.style),
                origin,
                velocity,
                acceleration: m.acceleration,
                wind_response: m.wind_response,
                drift: Vec3::ZERO,
                prior_drift: Vec3::ZERO,
                age: 0,
                life: life as u16,
                step: dt,
            });
        }
    }
}

struct DrawParticle {
    style: Arc<ParticleStyle>,
    origin: Vec2,
    velocity: Vec2,
    acceleration: Vec2,
    seconds: f32,
    fraction: f32,
}
#[derive(Default)]
pub(crate) struct ExtractedParticles(Vec<DrawParticle>);
impl ExtractedParticles {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Visit the live particles in draw order, using the same projected trajectory
/// as the vertex shader. The callback receives the style, the centre in view
/// pixels before camera movement, and the elapsed fraction of the lifetime.
/// This reads the last extraction and never advances the simulation.
pub fn visit_particles(render_world: &Resources, mut draw: impl FnMut(&ParticleStyle, Vec2, f32)) {
    if let Some(pool) = render_world.get::<ExtractedParticles>() {
        for p in &pool.0 {
            let centre = p.origin + p.seconds * (p.velocity + 0.5 * p.seconds * p.acceleration);
            draw(&p.style, centre, p.fraction);
        }
    }
}

pub fn extract_particles(_world: &World, res: &Resources, render_world: &mut Resources) {
    let Some(pool) = res.get::<ParticleSystem>() else {
        render_world.remove::<ExtractedParticles>();
        return;
    };
    let alpha = res.get::<Time>().map_or(1.0, Time::fixed_alpha);
    let projection = res.get::<GridProjection>().copied().unwrap_or_default();
    let output = render_world.get_or_insert_default::<ExtractedParticles>();
    output.0.clear();
    for p in &pool.particles {
        let age = if p.age == 0 {
            0.0
        } else {
            f32::from(p.age - 1) + alpha
        };
        let origin = projection.to_plane(p.origin + p.prior_drift.lerp(p.drift, alpha));
        output.0.push(DrawParticle {
            style: Arc::clone(&p.style),
            origin,
            velocity: projection.to_plane(p.velocity),
            acceleration: projection.to_plane(p.acceleration),
            seconds: age * p.step,
            fraction: age / f32::from(p.life),
        });
    }
    output.0.sort_by_key(|p| p.style.layer);
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_assets::AssetServer;
    use engine_core::WeatherState;

    #[test]
    fn hosted_particle_images_only_resolve_through_the_installed_set() {
        let mut assets = AssetServer::new("");
        let handle = assets.insert(ImageAsset::solid(2, 2, [255; 4]));
        let mut res = Resources::new();
        res.insert(assets);
        res.insert(ParticleTextures::default());
        let mut world = World::new();
        let actor = world.spawn((ParticleEmitterConfig2d {
            image: "art/leaf.png".into(),
            ..Default::default()
        },));
        sync_authored_particle_emitters(&mut world, &mut res);
        assert!(world.get::<&ParticleEmitter2d>(actor).is_err());
        res.get_mut::<ParticleTextures>()
            .unwrap()
            .0
            .insert("art/leaf.png".into(), handle.clone());
        sync_authored_particle_emitters(&mut world, &mut res);
        assert_eq!(
            world
                .get::<&ParticleEmitter2d>(actor)
                .unwrap()
                .style
                .image
                .id(),
            handle.id()
        );
        res.get_mut::<ParticleTextures>().unwrap().0.clear();
        sync_authored_particle_emitters(&mut world, &mut res);
        assert!(world.get::<&ParticleEmitter2d>(actor).is_err());
        world
            .get::<&mut ParticleEmitterConfig2d>(actor)
            .unwrap()
            .image
            .clear();
        sync_authored_particle_emitters(&mut world, &mut res);
        assert_ne!(
            world
                .get::<&ParticleEmitter2d>(actor)
                .unwrap()
                .style
                .image
                .id(),
            handle.id()
        );
    }

    #[test]
    fn diamond_particles_project_ground_motion_before_height_without_changing_simulation() {
        let mut assets = AssetServer::new("");
        let image = assets.insert(ImageAsset::solid(1, 1, [255; 4]));
        let mut emitter =
            ParticleEmitter2d::new(Arc::new(ParticleStyle::new(image, Vec2::ONE)), 91);
        emitter.motion.offset = Vec3::new(0.0, 0.0, 3.0);
        emitter.motion.velocity = Vec3::new(-8.0, 4.0, 2.0);
        emitter.motion.acceleration = Vec3::new(4.0, 0.0, -8.0);
        emitter.burst(1);
        let mut world = World::new();
        world.spawn((emitter, Transform::from_xy(24.0, 8.0)));
        let mut res = Resources::new();
        step_particles(&mut world, &mut res);
        let mut rw = Resources::new();
        res.insert(GridProjection::Isometric2to1);
        extract_particles(&world, &res, &mut rw);
        let p = &rw.get::<ExtractedParticles>().unwrap().0[0];
        assert_eq!(p.origin, Vec2::new(8.0, 5.0));
        assert_eq!(p.velocity, Vec2::new(-6.0, -3.0));
        assert_eq!(p.acceleration, Vec2::new(2.0, 9.0));
        let mut seen = vec![];
        visit_particles(&rw, |_, pos, phase| seen.push((pos, phase)));
        assert_eq!(seen, [(p.origin, 0.0)]);
        step_particles(&mut world, &mut res);
        extract_particles(&world, &res, &mut rw);
        visit_particles(&rw, |_, pos, phase| seen.push((pos, phase)));
        let born = &res.get::<ParticleSystem>().unwrap().particles[0];
        let t = born.step;
        let expected = GridProjection::Isometric2to1
            .to_plane(born.origin + t * born.velocity + t * t * 0.5 * born.acceleration);
        assert!(seen[1].0.abs_diff_eq(expected, 0.00001));
        assert_eq!(seen[1].1, 1.0 / f32::from(born.life));
        res.remove::<GridProjection>();
        extract_particles(&world, &res, &mut rw);
        assert_eq!(
            rw.get::<ExtractedParticles>().unwrap().0[0].origin,
            Vec2::new(24.0, 5.0)
        );
        assert_eq!(
            res.get::<ParticleSystem>().unwrap().particles[0].origin,
            Vec3::new(24.0, 8.0, 3.0)
        );
    }

    #[test]
    fn fixed_seed_bursts_are_bounded_and_advection_tracks_changing_weather() {
        fn run() -> Vec<[u32; 3]> {
            let mut assets = AssetServer::new("");
            let image = assets.insert(ImageAsset::solid(1, 1, [255; 4]));
            let style = Arc::new(ParticleStyle::new(image, Vec2::ONE));
            let mut emitter = ParticleEmitter2d::new(style, 42);
            emitter.lifetime_ticks = [3; 2];
            emitter.motion.position_spread = Vec3::ONE;
            emitter.motion.wind_response = 0.5;
            emitter.burst(u32::MAX);
            let mut world = World::new();
            let e = world.spawn((emitter, Transform::from_xy(10.0, 15.0)));
            let mut res = Resources::new();
            res.insert(ParticleBudget { max_live: 4 });
            let mut environment = Environment::default();
            let mut weather = WeatherState::default();
            weather.wind = Vec3::new(120.0, -60.0, 0.0);
            environment.set_weather(weather);
            res.insert(environment);
            step_particles(&mut world, &mut res);
            let pool = res.get::<ParticleSystem>().unwrap();
            assert_eq!(pool.live_count(), 4);
            assert_eq!(pool.dropped(), u64::from(u32::MAX) - 4);
            let positions = pool
                .particles
                .iter()
                .map(|p| p.origin.to_array().map(f32::to_bits))
                .collect();
            world.despawn(e).unwrap();
            step_particles(&mut world, &mut res);
            let p = &res.get::<ParticleSystem>().unwrap().particles[0];
            assert_eq!(p.drift, Vec3::new(1.0, -0.5, 0.0));
            res.get_mut::<Environment>()
                .unwrap()
                .set_weather(WeatherState::default());
            step_particles(&mut world, &mut res);
            assert_eq!(
                res.get::<ParticleSystem>().unwrap().particles[0].drift,
                Vec3::new(1.0, -0.5, 0.0)
            );
            step_particles(&mut world, &mut res);
            assert_eq!(res.get::<ParticleSystem>().unwrap().live_count(), 0);
            positions
        }
        assert_eq!(run(), run());
    }

    #[test]
    fn interval_and_manual_bursts_share_the_tick() {
        let mut assets = AssetServer::new("");
        let style = Arc::new(ParticleStyle::new(
            assets.insert(ImageAsset::solid(1, 1, [255; 4])),
            Vec2::ONE,
        ));
        let mut emitter = ParticleEmitter2d::new(style, 1);
        emitter.interval_ticks = 3;
        emitter.per_interval = 2;
        emitter.burst(1);
        assert_eq!(emitter.count(), 3);
        assert_eq!(emitter.count(), 0);
        emitter.burst(4);
        assert_eq!(emitter.count(), 4);
        assert_eq!(emitter.count(), 2);
    }
}
