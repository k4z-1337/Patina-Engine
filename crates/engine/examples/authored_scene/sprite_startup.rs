//! A diamond game's first playable tick needs every imported collision source.
//! Both sprite loaders run outside the fixed stages and can bind while paused.
use super::*;
use engine::{
    core::GamePause,
    platform::hold_game_pause,
    scene_sdk::sprite_source::SpriteSource,
    sprite::{AnimationPlayer, native::scene_binding_error, png_import::PngRecipeStatus},
};
use std::time::Duration;

struct Pending {
    sources: Vec<(u64, Entity)>,
    owns_pause: bool,
    // Only used to log a slow asset. Elapsed time never starts or stops play.
    warn_after: Option<Duration>,
}

pub(super) struct Failure(pub(super) String);

pub(super) fn begin(world: &World, res: &mut Resources) {
    // Include static obstacles and bodies excluded from the playable cast.
    let mut sources: Vec<_> = world
        .query::<(Entity, &ProjectedEntity2d, &SpriteSource)>()
        .iter()
        .map(|(entity, placed, _)| (placed.scene_id, entity))
        .collect();
    if sources.is_empty() {
        return;
    }
    sources.sort_unstable_by_key(|&(id, _)| id);
    let warn_after = res
        .get::<Time>()
        .and_then(|t| t.wall_elapsed().checked_add(Duration::from_secs(15)));
    let mut pending = Pending {
        sources,
        owns_pause: false,
        warn_after,
    };
    pending.hold(res);
    res.insert(pending);
}

impl Pending {
    fn hold(&mut self, res: &mut Resources) {
        if !GamePause::is_active(res) && !res.get::<Time>().is_some_and(Time::is_paused) {
            hold_game_pause(res, true);
            self.owns_pause = true;
        }
    }

    fn ready(&mut self, world: &World, res: &Resources) -> Result<bool, String> {
        let mut ready = true;
        for &(id, entity) in &self.sources {
            // A valid animation can have no hitboxes or a first frame with none.
            // Its player, bound sprite and animation set are installed together.
            if world.get::<&AnimationPlayer>(entity).is_ok()
                && world.get::<&engine::render::Sprite>(entity).is_ok()
            {
                continue;
            }
            ready = false;
            let source = world.get::<&SpriteSource>(entity).ok();
            let path = source.as_ref().map_or("", |s| s.source.as_str());
            let error = if path.is_empty() {
                Some("missing sprite source".to_owned())
            } else if path.ends_with(".sprite.json") {
                world
                    .get::<&PngRecipeStatus>(entity)
                    .ok()
                    .and_then(|s| s.error.clone())
            } else {
                scene_binding_error(world, res, entity)
            };
            if let Some(error) = error {
                return Err(format!(
                    "code=scene.sprite_binding_failed path=scene/entities/{id}/components/{COMPONENT}/source expected=a loaded animation got={path:?} ({error}). Check the source, sheet and clip, re-export and reopen the game."
                ));
            }
            if let Some(deadline) = self.warn_after
                && res
                    .get::<Time>()
                    .is_some_and(|t| t.wall_elapsed() >= deadline)
            {
                engine::log::warn!(
                    "code=scene.sprite_pending path=scene/entities/{id}/components/{COMPONENT}/source expected=a loaded animation got={path:?} still loading. Check the exported assets and their delivery."
                );
                self.warn_after = None;
            }
        }
        Ok(ready)
    }
}

pub(super) fn controls(world: &mut World, res: &mut Resources) {
    if res.contains::<Failure>() {
        return;
    }
    let Some(mut pending) = res.remove::<Pending>() else {
        scene_menu::keys(world, res);
        return;
    };
    match pending.ready(world, res) {
        Ok(false) => {
            pending.hold(res);
            res.insert(pending);
        }
        Ok(true) => {
            // The platform also checks window visibility and debugger pauses.
            if pending.owns_pause {
                hold_game_pause(res, false);
            }
        }
        Err(message) => {
            // A hidden window may have held the original pause. Keep play
            // stopped even if the window becomes visible after this failure.
            hold_game_pause(res, true);
            let failure = Failure(message);
            engine::log::error!("{}", failure.0);
            res.insert(failure);
            // Failed loads cannot safely run without their collision geometry.
            if res.contains::<Fonts>() {
                install_font(res);
                let camera = world
                    .query::<&Camera2d>()
                    .iter()
                    .next()
                    .map_or(Vec2::ZERO, |c| c.position);
                let origin = camera - Vec2::new(148.0, 24.0);
                let mut text = Text2d::new(
                    "Sprite load failed. See log for the source.\nRe-export and reopen this game.",
                    "patina-ui",
                );
                text.options.max_width = Some(296);
                world.spawn((
                    text,
                    Transform::from_xy(origin.x, origin.y),
                    RenderLayer(RenderLayer::VFX.0 + 2),
                ));
            }
        }
    }
}
