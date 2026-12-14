#![forbid(unsafe_code)]
//! Sprite-sheet animation: Aseprite JSON sheets, clips, playback and frame events.
//!
//! - [`AsepriteSheet`] parses Aseprite JSON in the "Array" and "Hash" frame layouts: frames,
//!   durations, trimming (`trimmed`, `spriteSourceSize`, `sourceSize`), frame tags with every
//!   direction and repeat count, slices with per-frame keys, and cel user data.
//! - [`AnimationSet`] (an asset) combines a sheet with its atlas image. Pivots come from a
//!   pivot slice (default name `"pivot"`), other slices are named anchors, and both live in
//!   untrimmed frame space. A [`ClipFallbackTable`] maps missing
//!   clips to existing ones with flip flags (#9).
//! - [`AnimationPlayer`] (a component) plays clips forward, reversed, ping-pong, looping or
//!   once, at a speed, either on whole fixed-step ticks (frame durations snapped once, #10) or
//!   one frame per N pixels moved. It reports frame-enter, loop and finish events.
//! - [`SpriteAnimationPlugin`] advances players in `FixedUpdate` and writes the current frame
//!   into each entity's `engine_render::Sprite` (image, source rect, pivot, flips).

mod actor;
pub use actor::{drive_actor, stop_actor};
#[cfg(feature = "animator")]
pub mod animator;
mod aseprite;
mod hitboxes;
pub use hitboxes::sync_hitboxes;
mod fallback;
#[cfg(feature = "aseprite-native")]
pub mod native;
mod player;
#[cfg(feature = "sprite-import")]
pub use engine_sprite_import as import;
#[cfg(feature = "sprite-import")]
pub mod png_import;
mod proxy_binding;
pub mod proxy_sidecar;
mod set;
#[cfg(feature = "scene")]
pub mod starter_play;
mod timing;

pub use aseprite::{
    AsepriteError, AsepriteFrame, AsepriteSheet, AsepriteSlice, AsepriteSliceKey, AsepriteTag,
    FrameListFormat, PlayDirection,
};
pub use fallback::{ClipFallback, ClipFallbackTable, ResolvedClipName};
pub use player::{
    AnimationEvent, AnimationEventKind, AnimationPlayer, AnimationTiming, PlaybackMode,
};
pub use proxy_binding::{ProxySidecarAsset, SpriteProxyBinding, sync_sprite_proxies};
pub use set::{
    AnimationClip, AnimationFrame, AnimationSet, AsepriteImportOptions, DefaultPivot, ResolvedClip,
};
pub use timing::{duration_to_ticks, fixed_hz_from_delta, scaled_ticks};

use engine_assets::AssetServer;
use engine_core::{App, Entity, Plugin, Resources, Stage, Time, Transform, World};
use engine_render::Sprite;

/// An [`AnimationEvent`] of one entity, sent to `Events<SpriteAnimationEvent>` by the plugin's
/// systems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpriteAnimationEvent {
    /// Entity whose player produced the event.
    pub entity: Entity,
    /// The event.
    pub event: AnimationEvent,
}

/// Registers `Events<SpriteAnimationEvent>`, [`advance_animations`] in `FixedUpdate` and
/// [`sync_animations`] in `Update`.
#[derive(Debug, Default)]
pub struct SpriteAnimationPlugin;

impl Plugin for SpriteAnimationPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(feature = "aseprite-native")]
        native::NativeSpritePlugin.build(app);
        app.add_event::<engine_assets::AssetEvent<AnimationSet>>();
        app.add_event::<SpriteAnimationEvent>();
        #[cfg(feature = "animator")]
        {
            app.add_system(Stage::FixedPreUpdate, animator::initialize);
            app.add_system(Stage::FixedUpdate, animator::select);
        }
        app.add_system(Stage::FixedUpdate, advance_animations);
        app.add_system(Stage::FixedUpdate, sync_hitboxes);
        #[cfg(all(feature = "sprite-import", feature = "scene"))]
        png_import::install(app);
        app.add_system(Stage::Update, sync_animations);
        app.add_event::<engine_assets::AssetEvent<ProxySidecarAsset>>();
        app.add_system(Stage::PostUpdate, sync_sprite_proxies);
    }
}

/// `FixedUpdate`: advances every [`AnimationPlayer`] by one tick (or by the distance its
/// `Transform` moved since the previous step, for distance timing) and writes the frame into
/// its `Sprite`.
pub fn advance_animations(world: &mut World, res: &mut Resources) {
    let hz = res
        .get::<Time>()
        .map_or(60.0, |t| fixed_hz_from_delta(t.fixed_delta_secs()));
    run_players(world, res, true, |player, set, transform| {
        match player.timing {
            AnimationTiming::Ticks => {
                player.tick(set, hz);
            }
            AnimationTiming::Distance { .. } => {
                let position = transform.map(|t| t.position.truncate());
                let moved = match (player.last_position, position) {
                    (Some(a), Some(b)) => a.distance(b),
                    _ => 0.0,
                };
                player.last_position = position;
                player.advance_distance(set, moved);
            }
        }
    });
}

/// `Update`: applies pending `play` / `replay` requests and writes the current frame into the
/// `Sprite`, without advancing time, so a newly spawned or switched sprite is correct on the
/// very next render.
pub fn sync_animations(world: &mut World, res: &mut Resources) {
    run_players(world, res, false, |player, set, _| {
        player.resolve(set);
    });
}

fn run_players(
    world: &mut World,
    res: &mut Resources,
    fixed: bool,
    mut step: impl FnMut(&mut AnimationPlayer, &AnimationSet, Option<&Transform>),
) {
    let mut out = Vec::new();
    {
        let Some(server) = res.get::<AssetServer>() else {
            return;
        };
        let query = world.query_mut::<(
            Entity,
            &mut AnimationPlayer,
            Option<&Transform>,
            Option<&mut Sprite>,
        )>();
        let apply = |(entity, player, transform, sprite): (
            Entity,
            &mut AnimationPlayer,
            Option<&Transform>,
            Option<&mut Sprite>,
        )| {
            let Some(set) = server.get(&player.set) else {
                return;
            };
            #[cfg(any(feature = "aseprite-native", feature = "sprite-import"))]
            if let Some(revision) = server.revision(&player.set) {
                player.observe_set_revision(revision);
            }
            step(player, set, transform);
            if let Some(sprite) = sprite {
                player.apply(set, sprite);
            }
            out.extend(
                player
                    .drain_events()
                    .map(|event| SpriteAnimationEvent { entity, event }),
            );
        };
        #[cfg(feature = "animator")]
        {
            let query = query.without::<&animator::AnimatorIssue>();
            if fixed {
                query.into_iter().for_each(apply);
            } else {
                // Imported bindings can resolve a default clip during Update. Enrolled actors
                // only publish the clip selected at their next fixed decision tick.
                query
                    .without::<&animator::Controller>()
                    .into_iter()
                    .for_each(apply);
            }
        }
        #[cfg(not(feature = "animator"))]
        {
            let _ = fixed;
            query.into_iter().for_each(apply);
        }
    }
    for event in out {
        res.send_event(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_assets::ImageAsset;
    use engine_core::AppConfig;
    use engine_render::SpriteRect;
    use glam::Vec2;
    use std::time::Duration;

    const SHEET: &str = r#"{
      "frames": {
        "w 0": { "frame": { "x": 0, "y": 0, "w": 8, "h": 8 }, "duration": 100 },
        "w 1": { "frame": { "x": 8, "y": 0, "w": 8, "h": 8 }, "duration": 100 },
        "w 2": { "frame": { "x": 16, "y": 0, "w": 8, "h": 8 }, "duration": 100 }
      },
      "meta": { "frameTags": [ { "name": "walk", "from": 0, "to": 2, "direction": "forward" } ] }
    }"#;

    #[test]
    fn plugin_drives_tick_and_distance_players_and_sends_events() {
        let mut app = App::new(AppConfig::default());
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(24, 8, [255; 4]));
        let set = server.insert(AnimationSet::from_aseprite(SHEET, image.clone()).unwrap());
        app.insert_resource(server);
        app.add_plugin(SpriteAnimationPlugin);

        let timed = app.world.spawn((
            Sprite::new(image.clone()),
            AnimationPlayer::new(set.clone()).with_clip("walk"),
        ));
        let walker = app.world.spawn((
            Sprite::new(image),
            Transform::from_xy(0.0, 0.0),
            AnimationPlayer::new(set)
                .with_clip("walk")
                .with_timing(AnimationTiming::Distance {
                    pixels_per_frame: 4.0,
                }),
        ));

        let rect = |app: &App, e: Entity| app.world.get::<&Sprite>(e).unwrap().source_rect;
        // A frame shorter than one fixed step: the Update sync already shows frame 0.
        app.tick_frame_with_dt(Duration::from_millis(1));
        assert_eq!(rect(&app, timed), Some(SpriteRect::new(0, 0, 8, 8)));
        assert_eq!(rect(&app, walker), Some(SpriteRect::new(0, 0, 8, 8)));
        let events = app.resources.events::<SpriteAnimationEvent>().unwrap();
        assert_eq!(events.iter_all_live().count(), 2);

        // 100 ms at 60 Hz = 6 ticks per frame.
        for _ in 0..6 {
            app.tick_frame_with_dt(Duration::from_micros(16_667));
        }
        assert_eq!(rect(&app, timed), Some(SpriteRect::new(8, 0, 8, 8)));
        assert_eq!(rect(&app, walker), Some(SpriteRect::new(0, 0, 8, 8)));

        // Move the walker 4 px over two steps: one frame.
        for x in [2.0, 4.0] {
            app.world.get::<&mut Transform>(walker).unwrap().position.x = x;
            app.tick_frame_with_dt(Duration::from_micros(16_667));
        }
        assert_eq!(rect(&app, walker), Some(SpriteRect::new(8, 0, 8, 8)));
        let pivot = app.world.get::<&Sprite>(walker).unwrap().pivot;
        assert_eq!(pivot, Vec2::ZERO);
    }
}

#[cfg(all(feature = "import-authoring", not(target_family = "wasm")))]
pub mod project;
#[cfg(feature = "import-authoring")]
pub mod upgrade;
#[cfg(all(feature = "import-authoring", not(target_family = "wasm")))]
pub mod project_checks;
