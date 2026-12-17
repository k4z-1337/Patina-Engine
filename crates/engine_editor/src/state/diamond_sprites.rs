//! Saved diamond Play uses the game's fixed sprite and collision systems. Bind the
//! project's checked sources before the first tick, so loading latency never decides
//! whether a movement step sees an obstacle.
use super::{LivePieRuntime, SceneEntityId, SceneSdkError, StudioState};
use engine_assets::AssetServer;
use engine_core::{Entity, Resources, Stage, Time, Transform, World};
use engine_ecs::physics2d::Physics2dPlugin;
use engine_scene::{
    PreviewSession,
    sprite_source::{COMPONENT, SpriteSource},
};
use engine_sprite::{AnimationPlayer, SpriteAnimationEvent, animator};
use glam::Vec2;
use std::collections::{BTreeMap, btree_map::Entry};

/// The runtime stores native sheet density on the transform. The authoring
/// viewport and picker apply it to the frame's offset and size instead.
struct Density(f32);

struct Drive {
    actor: Entity,
    velocity: Vec2,
}

pub(super) fn install(
    studio: &StudioState,
    session: &mut PreviewSession,
) -> Result<(), SceneSdkError> {
    let app = &mut session.app;
    let root = std::cell::LazyCell::new(|| studio.validation_root());
    let mut cache = BTreeMap::new();
    // In scene order, so a broken binding always names the same first entity.
    for &id in studio.doc.entities.keys() {
        let Some(&entity) = session.map.scene_to_ecs.get(&id) else {
            continue;
        };
        let Ok(source) = app.world.get::<&SpriteSource>(entity).map(|s| (*s).clone()) else {
            continue;
        };
        if source.source.is_empty() {
            continue;
        }
        let issue = |why: String| SceneSdkError::ValidationFailed {
            component: COMPONENT.to_owned(),
            field: format!("scene/entities/{}/components/{COMPONENT}/source", id.0),
            reason: format!(
                "Cannot prepare hitboxes for `{}`. {why} Check the sprite import and its selected sheet and clip.",
                source.source
            ),
        };
        let key = (
            source.source.clone(),
            source.sheet.clone(),
            source.clip.clone(),
        );
        let binding = match cache.entry(key) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let root = root
                    .as_deref()
                    .ok_or_else(|| issue("Open a project to resolve sprite files.".into()))?;
                let assets = app.resources.get_or_insert_default::<AssetServer>();
                e.insert(
                    engine_sprite::project::hitbox_player(root, &source, assets).map_err(&issue)?,
                )
            }
        };
        if let Some((player, sprite, ratio)) = binding {
            let mut tf = app
                .world
                .get::<&Transform>(entity)
                .map_or(Transform::IDENTITY, |tf| *tf);
            tf.scale.x *= *ratio;
            tf.scale.y *= *ratio;
            app.world
                .insert(
                    entity,
                    (tf, player.clone(), sprite.clone(), Density(*ratio)),
                )
                .map_err(|e| issue(e.to_string()))?;
        }
    }

    // Same order as SpriteAnimationPlugin, then the player's input system.
    // The live game also installs asynchronous source resolvers. In Studio
    // the checked in-memory bindings above already own that job.
    app.add_event::<SpriteAnimationEvent>()
        .add_system(Stage::FixedPreUpdate, animator::initialize)
        .add_system(Stage::FixedUpdate, animator::select)
        .add_system(Stage::FixedUpdate, engine_sprite::advance_animations)
        .add_system(Stage::FixedUpdate, engine_sprite::sync_hitboxes)
        .add_system(Stage::Update, engine_sprite::sync_animations)
        .add_system(Stage::FixedUpdate, drive_actor)
        .add_plugin(Physics2dPlugin);
    Ok(())
}

fn drive_actor(world: &mut World, res: &mut Resources) {
    if let (Some(input), Some(time)) = (res.get::<Drive>(), res.get::<Time>()) {
        engine_sprite::drive_actor(world, input.actor, input.velocity, time.fixed_delta_secs());
    }
}

pub(super) fn drive(pie: &mut LivePieRuntime, velocity: Vec2, from: Vec2, dt: f32) -> Vec2 {
    pie.session.app.resources.insert(Drive {
        actor: pie.player_entity,
        velocity,
    });
    crate::triggers::advance(pie, from, dt)
}

impl LivePieRuntime {
    /// Local sheet frame indices, only for entities with a fixed-tick player.
    pub(crate) fn sprite_frames(&self) -> BTreeMap<SceneEntityId, usize> {
        let map = &self.session.map.ecs_to_scene;
        self.session
            .world()
            .query::<(Entity, &AnimationPlayer)>()
            .iter()
            .filter_map(|(e, player)| Some((*map.get(&e)?, player.current_frame()?)))
            .collect()
    }

    pub(crate) fn display_transform(&self, entity: Entity, mut tf: Transform) -> Transform {
        if let Ok(scale) = self.session.world().get::<&Density>(entity) {
            tf.scale.x /= scale.0;
            tf.scale.y /= scale.0;
        }
        tf
    }
}
