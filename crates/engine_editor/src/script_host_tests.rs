//! Studio's Play and the exported game play a script tick through the same shared hosts. A
//! tween moves the same entity the same way in both, a camera shake moves the view the same way
//! on the same script tick (`engine_script::camera`), and what neither plays is reported alike
//! (`engine_script::unplayed`).
use crate::state::StudioState;
use engine_core::{Transform, World};
use engine_scene::{
    ComponentRegistry, EntityRecord, PrefabRegistry, SceneEntityId, starter, tween::SceneTweens,
};
use engine_script::{
    camera::SceneCamera,
    scene_play::{self, ScenePlay},
    unplayed::{self, NotPlayed},
};
use serde_json::json;
use std::collections::BTreeMap;

const BELL: &str = "object Bell
  state zero: Int = 0
  state n: Int = 0
  signal oops()

  on interact(player)
    say \"Bong\" to player
    do patina.show_message(key: \"bell-rings\", to: player)
    do patina.camera_shake(to: player, preset: \"tremor\")
    do patina.haptic(to: player, pattern: \"bell\")
    do patina.play_tween(clip: \"swing\")
    after 2 ticks emit oops()
  end

  on oops()
    set n = 1 / zero
  end
end
";
const TICKS: usize = 25;

/// The sample scene with a bell at (32, 96) whose script swings it to (32, 32) over 20 ticks
/// on interact, shakes the camera with the scene's `tremor` kick, and commits every other
/// built-in.
fn belled() -> (StudioState, SceneEntityId) {
    let mut studio = StudioState::new_with_sample();
    studio.doc.properties.insert(
        engine_scene::camera_shakes::FIELD.to_owned(),
        json!({"tremor": {"kind": "kick", "x": [3, -2], "y": [0, 1], "hold_ticks": 2}}),
    );
    let id = studio.doc.allocate_entity_id();
    let mut components = BTreeMap::new();
    components.insert("engine.transform".to_owned(), json!({"xy": [32.0, 96.0]}));
    components.insert(
        "engine.tweens".to_owned(),
        json!({"clips": {"swing": {"span": {
            "target": {"component": "engine.transform", "field": "xy"},
            "from": [32, 96], "to": [32, 32], "ticks": 20, "ease": "linear"}}}}),
    );
    components.insert(
        "patina.behavior".to_owned(),
        json!({"asset": "behaviors/bell.pscript"}),
    );
    studio.doc.entities.insert(
        id,
        EntityRecord {
            extra: Default::default(),
            id,
            prefab: None,
            components,
        },
    );
    let doc = crate::script_workspace::ScriptDocument::new(
        "behaviors/bell.pscript",
        BELL,
        true,
        &studio.scripts.drafts.behavior_registry,
    );
    assert!(
        doc.compile.artifact.is_some(),
        "{:?}",
        doc.compile.diagnostics
    );
    studio
        .scripts
        .drafts
        .documents
        .insert("behaviors/bell.pscript".to_owned(), doc);
    studio.scripts.recompile_all_package();
    (studio, id)
}

fn xy(world: &World, entity: engine_core::Entity) -> [f32; 2] {
    let t = world.get::<&Transform>(entity).unwrap();
    [t.position.x, t.position.y]
}

/// Without tick numbers, which count from each host's own start.
fn untimed(
    reports: impl IntoIterator<Item = NotPlayed>,
) -> Vec<(u64, &'static str, String, String)> {
    reports
        .into_iter()
        .map(|n| (n.source, n.code, n.action, n.why))
        .collect()
}

/// What a host showed: the bell's path, the camera's shake after each step, and its reports.
type Played = (Vec<[f32; 2]>, Vec<glam::Vec2>, Vec<NotPlayed>);

/// Studio's Play: interact with the bell, then one script tick per step.
fn studio_play() -> Played {
    let (mut studio, bell) = belled();
    studio.start_play().unwrap();
    let mut path = Vec::new();
    let mut shakes = Vec::new();
    studio.interact_with_entity_in_play(bell);
    for _ in 0..TICKS {
        let pie = studio.pie.as_ref().unwrap();
        path.push(xy(pie.session.world(), pie.session.map.scene_to_ecs[&bell]));
        let before = studio.camera_center();
        studio.step_play(0.05, glam::Vec2::ZERO);
        let shake = studio.pie.as_ref().unwrap().camera_shake;
        // The view is the follow plus the shake. The player stands still, so the follow is
        // where it was.
        assert_eq!(studio.camera_center(), before);
        assert_eq!(studio.camera().center_world, before + shake);
        shakes.push(shake);
    }
    let reports = studio
        .pie
        .as_ref()
        .unwrap()
        .script_not_played
        .iter()
        .cloned()
        .collect();
    (path, shakes, reports)
}

/// What the exported player does with the same scene (`authored_scene.rs`): instantiate it with
/// the engine's and the starter pack's registry, run `ScenePlay`, and give each script tick to
/// the shared tween host, the shared camera and `not_played`, showing the shake after each
/// fixed step's script ticks.
fn exported_player() -> Played {
    let (studio, bell) = belled();
    let doc = &studio.doc;
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::default();
    starter::register_starter_pack(&mut registry, &mut prefabs);
    registry.register(engine_script::patina_behavior_descriptor());
    let mut world = World::new();
    let map = doc.instantiate(&mut world, &registry, &prefabs).unwrap();
    let sources: BTreeMap<String, String> = studio
        .scripts
        .drafts
        .documents
        .iter()
        .map(|(path, d)| (path.clone(), d.source.clone()))
        .collect();
    let attachments = scene_play::attachments(doc, &registry, &prefabs).unwrap();
    let player = doc
        .entities
        .iter()
        .find(|(_, r)| {
            r.resolve_components(&registry, &prefabs)
                .is_ok_and(|c| c.contains_key("sample.player_spawn"))
        })
        .map(|(id, _)| id.0)
        .unwrap();
    let mut play = ScenePlay::start(&sources, &attachments, player).unwrap();
    let mut camera = SceneCamera::new(doc, player);
    let mut tweens = SceneTweens::default();
    let mut path = Vec::new();
    let mut shakes = Vec::new();
    let mut reports = Vec::new();
    play.interact(bell.0);
    for _ in 0..TICKS {
        let out = play.step();
        let result = engine_script::tween::step(&out, &mut tweens, &registry, &map, &mut world);
        camera.play(&out);
        reports.extend(unplayed::tween_failures(out.tick, result.errors));
        reports.extend(unplayed::not_played(&out, &camera));
        path.push(xy(&world, map.scene_to_ecs[&bell]));
        shakes.push(camera.shown());
    }
    (path, shakes, reports)
}

/// A tween a script plays moves the bell along the same path in Studio's Play and in the
/// exported game, its camera shake moves the view alike, and the built-ins neither plays are
/// reported alike, once each.
#[test]
fn studio_play_and_the_exported_game_play_and_report_a_script_tick_alike() {
    let (studio_path, studio_shakes, studio_reports) = studio_play();
    let (game_path, game_shakes, game_reports) = exported_player();
    assert_eq!(studio_path, game_path);
    // Studio runs the interaction's tick as E is pressed, so after its step k it has run one
    // script tick more than the game after its step k: the same shake, one sample sooner.
    assert_eq!(studio_shakes[..TICKS - 1], game_shakes[1..]);
    // The kick holds each offset 2 script ticks from the interaction's tick, then ends.
    let v = glam::Vec2::new;
    assert_eq!(
        game_shakes[..6],
        [
            v(3.0, 0.0),
            v(3.0, 0.0),
            v(-2.0, 1.0),
            v(-2.0, 1.0),
            v(0.0, 0.0),
            v(0.0, 0.0)
        ]
    );
    // Sampled before each later tick: the interaction's tick starts the swing at its first
    // key, and 20 ticks later it is there.
    assert_eq!(game_path[0], [32.0, 96.0]);
    assert_eq!(game_path[1], [32.0, 92.8]);
    assert_eq!(game_path[19], [32.0, 35.2]);
    assert_eq!(game_path[20], [32.0, 32.0]);
    assert_eq!(game_path[TICKS - 1], [32.0, 32.0]);
    assert_eq!(untimed(studio_reports), untimed(game_reports.clone()));
    let codes: Vec<_> = game_reports.iter().map(|n| n.code).collect();
    assert_eq!(
        codes,
        [
            unplayed::MESSAGE_UNLOCALIZED,
            unplayed::HAPTIC_NOT_PLAYED,
            unplayed::RUNTIME_ERROR,
        ]
    );
}

#[test]
fn reduced_motion_suppresses_the_view_kick_without_changing_the_replay() {
    use engine_debug::replay::{ReplayGame, canonical_digest};

    let run = |preference| {
        let (mut studio, bell) = belled();
        studio.play_reduced_motion = preference;
        studio.start_play().unwrap();
        studio.interact_with_entity_in_play(bell);
        let mut digests = Vec::new();
        let mut offsets = Vec::new();
        for _ in 0..TICKS {
            studio.step_play(0.05, glam::Vec2::ZERO);
            digests.push(canonical_digest(studio.canonical_state().unwrap()).unwrap());
            let offset = studio.pie.as_ref().unwrap().camera_shake;
            assert_eq!(
                studio.camera().center_world,
                studio.camera_center() + offset
            );
            offsets.push(offset);
        }
        let reports = &studio.pie.as_ref().unwrap().script_not_played;
        let suppressed = reports
            .iter()
            .filter(|n| n.code == unplayed::CAMERA_NOT_PLAYED)
            .collect::<Vec<_>>();
        if preference == Some(true) {
            assert_eq!(suppressed.len(), 1);
            assert_eq!(
                suppressed[0].why,
                r#"shake preset "tremor" suppressed by reduced motion"#
            );
        } else {
            assert!(suppressed.is_empty());
        }
        (digests, offsets)
    };
    let (full, shakes) = run(None);
    assert_eq!(shakes[0], glam::Vec2::new(3., 0.));
    let (reduced, still) = run(Some(true));
    assert_eq!(still, [glam::Vec2::ZERO; TICKS]);
    assert_eq!(reduced, full);
}

/// A tween on an entity without clips is reported by both hosts, naming entity and clip.
#[test]
fn a_tween_without_clips_is_reported_with_its_entity_and_clip() {
    let (mut studio, bell) = belled();
    studio
        .doc
        .entities
        .get_mut(&bell)
        .unwrap()
        .components
        .remove("engine.tweens");
    studio.start_play().unwrap();
    studio.interact_with_entity_in_play(bell);
    let pie = studio.pie.as_ref().unwrap();
    let failed: Vec<_> = pie
        .script_not_played
        .iter()
        .filter(|n| n.code == unplayed::TWEEN_FAILED)
        .collect();
    assert_eq!(failed.len(), 1, "{:?}", pie.script_not_played);
    assert_eq!(
        failed[0].why,
        format!(
            "entity {} clip swing: it has no Tween clips component",
            bell.0
        )
    );
    assert_eq!(
        xy(pie.session.world(), pie.session.map.scene_to_ecs[&bell]),
        [32.0, 96.0],
        "nothing moved"
    );
}
