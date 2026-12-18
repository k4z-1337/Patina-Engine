//! Diamond and platformer Play use the game's fixed sprite and collision systems. Bind the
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
use std::{collections::BTreeMap, path::Path};

/// The runtime stores native sheet density on the transform. The authoring
/// viewport and picker apply it to the frame's offset and size instead.
struct Density(f32);

type Binding = (AnimationPlayer, engine_render::Sprite, f32);
#[derive(Default)]
struct Bindings(BTreeMap<(String, String, String), Option<Binding>>);

struct Drive {
    actor: Entity,
    velocity: Vec2,
}

pub(super) fn install(
    studio: &StudioState,
    session: &mut PreviewSession,
) -> Result<(), SceneSdkError> {
    let root = std::cell::LazyCell::new(|| studio.validation_root());
    // In scene order, so a broken binding always names the same first entity.
    for &id in studio.doc.entities.keys() {
        let Some(&entity) = session.map.scene_to_ecs.get(&id) else {
            continue;
        };
        let Ok(source) = session
            .world()
            .get::<&SpriteSource>(entity)
            .map(|s| (*s).clone())
        else {
            continue;
        };
        bind(session, id, root.as_deref(), &source)?;
    }

    // Same order as SpriteAnimationPlugin, then the player's input system.
    // The live game also installs asynchronous source resolvers. In Studio
    // the checked in-memory bindings above already own that job.
    session
        .app
        .add_event::<SpriteAnimationEvent>()
        .add_system(Stage::FixedPreUpdate, animator::initialize)
        .add_system(Stage::FixedUpdate, animator::select)
        .add_system(Stage::FixedUpdate, engine_sprite::advance_animations)
        .add_system(Stage::FixedUpdate, engine_sprite::sync_hitboxes)
        .add_system(Stage::Update, engine_sprite::sync_animations)
        .add_system(Stage::FixedUpdate, drive_actor)
        .add_plugin(Physics2dPlugin)
        .add_system(
            Stage::FixedPostUpdate,
            engine_scene::starter::platformer::resolve_contacts,
        );
    Ok(())
}

fn refused(id: SceneEntityId, why: String) -> SceneSdkError {
    SceneSdkError::ValidationFailed {
        component: COMPONENT.to_owned(),
        field: format!("scene/entities/{}/components/{COMPONENT}/source", id.0),
        reason: format!(
            "Cannot prepare sprite hitboxes. {why} Check the sprite import and its selected sheet and clip."
        ),
    }
}

/// Resolve before publishing the temporary edit. A missing source leaves the
/// previous sprite, transform and collider active together.
pub(super) fn change_source(
    studio: &mut StudioState,
    id: SceneEntityId,
    field: &str,
    value: &serde_json::Value,
) -> Result<(), SceneSdkError> {
    let mut next = studio
        .resolve_effective_components(id)?
        .remove(COMPONENT)
        .unwrap_or_else(|| serde_json::json!({}));
    next.as_object_mut()
        .ok_or_else(|| refused(id, "Expected a sprite source object.".into()))?
        .insert(field.to_owned(), value.clone());
    let source: SpriteSource =
        serde_json::from_value(next).map_err(|e| refused(id, e.to_string()))?;
    let root = studio.validation_root();
    if let Some(pie) = &mut studio.pie {
        bind(&mut pie.session, id, root.as_deref(), &source)?;
    }
    Ok(())
}

fn bind(
    session: &mut PreviewSession,
    id: SceneEntityId,
    root: Option<&Path>,
    source: &SpriteSource,
) -> Result<(), SceneSdkError> {
    let &entity = session
        .map
        .scene_to_ecs
        .get(&id)
        .ok_or(SceneSdkError::UnknownEntity(id.0))?;
    let res = &mut session.app.resources;
    let key = (
        source.source.clone(),
        source.sheet.clone(),
        source.clip.clone(),
    );
    let binding = if source.source.is_empty() {
        None
    } else if let Some(known) = res.get_or_insert_default::<Bindings>().0.get(&key) {
        known.clone()
    } else {
        let root =
            root.ok_or_else(|| refused(id, "Open a project to resolve sprite files.".into()))?;
        let assets = res.get_or_insert_default::<AssetServer>();
        let binding = engine_sprite::project::hitbox_player(root, source, assets)
            .map_err(|why| refused(id, format!("`{}` — {why}", source.source)))?;
        res.get_or_insert_default::<Bindings>()
            .0
            .insert(key, binding.clone());
        binding
    };

    let world = session.world_mut();
    let old = world.get::<&Density>(entity).ok().map(|s| s.0);
    if let Some((player, sprite, ratio)) = binding {
        let mut tf = world
            .get::<&Transform>(entity)
            .map_or(Transform::IDENTITY, |tf| *tf);
        let prior = old.unwrap_or(1.);
        tf.scale.x = tf.scale.x / prior * ratio;
        tf.scale.y = tf.scale.y / prior * ratio;
        world
            .insert(entity, (tf, player, sprite, Density(ratio)))
            .map_err(|e| refused(id, e.to_string()))?;
    } else if let Some(scale) = old {
        // sync_hitboxes retires any animated parts on the next fixed tick,
        // before movement is evaluated.
        world
            .remove::<(AnimationPlayer, engine_render::Sprite, Density)>(entity)
            .map_err(|e| refused(id, e.to_string()))?;
        if let Ok(mut tf) = world.get::<&mut Transform>(entity) {
            tf.scale.x /= scale;
            tf.scale.y /= scale;
        }
    }
    Ok(())
}

/// A temporary transform edit replaces the runtime transform with authoring
/// units, just as on first instantiation.
pub(super) fn apply_density(world: &World, entity: Entity) {
    if let Ok(scale) = world.get::<&Density>(entity)
        && let Ok(mut tf) = world.get::<&mut Transform>(entity)
    {
        tf.scale.x *= scale.0;
        tf.scale.y *= scale.0;
    }
}

fn drive_actor(world: &mut World, res: &mut Resources) {
    if let (Some(input), Some(time)) = (res.get::<Drive>(), res.get::<Time>()) {
        engine_sprite::starter_play::drive_player(
            world,
            input.actor,
            input.velocity,
            time.fixed_delta_secs(),
        );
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
