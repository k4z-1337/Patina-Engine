//! Studio's 3D Play around the run it shares with every other door.
use super::*;
use engine_scene::{select_active_camera_3d, starter::maps::blank_3d};

const BOX: &str = "engine.mesh3d";
const MOTION: &str = "engine.linear_motion3d";

/// The blank 3D map, its box moving 6 m in 60 ticks.
fn yard() -> StudioState {
    let mut studio = StudioState::new_with_sample();
    studio.doc = blank_3d("Yard", &studio.registry).unwrap();
    let id = holder(&studio, BOX);
    let motion = json!({"delta_m":[6.0,0.0,0.0],"duration_ticks":60});
    let components = &mut studio.doc.entities.get_mut(&id).unwrap().components;
    components.insert(MOTION.to_owned(), motion);
    studio
}

fn holder(studio: &StudioState, component: &str) -> SceneEntityId {
    let mut entities = studio.doc.entities.values();
    let found = entities.find(|e| e.components.contains_key(component));
    found.unwrap().id
}

fn x(studio: &StudioState, id: SceneEntityId) -> f32 {
    let session = &studio.pie.as_ref().unwrap().session;
    let entity = session.map.scene_to_ecs[&id];
    session
        .world()
        .get::<&Transform>(entity)
        .unwrap()
        .position
        .x
}

fn tick(studio: &StudioState) -> u64 {
    studio.pie.as_ref().unwrap().world_tick
}

/// Play is the shared run of the map on screen, unsaved edits included, and Stop gives back the
/// editor as it was, whatever was pressed meanwhile.
#[test]
fn play_is_the_shared_run_and_stop_restores_the_editor() {
    let mut studio = yard();
    let (doc, rig, revision) = (studio.doc.clone(), *studio.rig_3d(), studio.undo.revision());
    let (mut preview, mut run) = studio.prepare_play_3d().unwrap().into_run();
    assert_eq!(studio.preview_start_play().unwrap(), []);
    assert!(studio.pie.is_none());

    studio.start_play().unwrap();
    assert_eq!(
        studio.play_state_digest_3d(),
        Ok(run.digest(&preview).unwrap())
    );
    studio.advance_play(0.05, Vec2::ZERO, false);
    assert_eq!(tick(&studio), 3);
    for _ in 0..3 {
        run.step(&mut preview).unwrap();
    }
    assert_eq!(
        studio.play_state_digest_3d(),
        Ok(run.digest(&preview).unwrap())
    );

    // The game is seen through its own camera: the canvas controls move nothing.
    studio.step_zoom(1);
    studio.execute_command_action(CommandAction::ResetCameraView);
    assert_eq!((*studio.rig_3d(), studio.undo.revision()), (rig, revision));

    // A paused game takes no time, now or later.
    studio.pie.as_mut().unwrap().comment_paused = true;
    studio.advance_play(0.2, Vec2::ZERO, false);
    studio.pie.as_mut().unwrap().comment_paused = false;
    studio.advance_play(0.0, Vec2::ZERO, false);
    assert_eq!(tick(&studio), 3);

    studio.stop_play();
    assert!(studio.pie.is_none());
    assert_eq!((&studio.doc, *studio.rig_3d()), (&doc, rig));
    assert_eq!(studio.undo.revision(), revision);
}

/// An Inspector edit in Play moves the game, says it is temporary, and leaves the map alone. A
/// refused one leaves the game alone too.
#[test]
fn an_edit_in_play_is_temporary() {
    let mut studio = yard();
    let id = holder(&studio, BOX);
    let doc = studio.doc.clone();
    studio.start_play().unwrap();
    assert_eq!(studio.step_play_3d(30).0, 30);
    assert!((x(&studio, id) - 3.0).abs() < 1e-4);
    let slower = json!([2.0, 0.0, 0.0]);
    studio
        .set_entity_property(id, MOTION, "delta_m", slower, None)
        .unwrap();
    assert!((x(&studio, id) - 1.0).abs() < 1e-4);
    let pie = studio.pie.as_ref().unwrap();
    assert_eq!(pie.temp_tweak_count, 1);
    assert!(
        pie.discarded_edit_notice
            .as_deref()
            .unwrap()
            .contains("Temporary")
    );

    let before = studio.play_state_digest_3d();
    for (component, field, value) in [
        (MOTION, "delta_m", json!("far")),
        (MOTION, "no_such_field", json!(1)),
        ("engine.no_such", "x", json!(1)),
    ] {
        let edited = studio.set_entity_property(id, component, field, value, None);
        assert!(edited.is_err(), "{component}.{field}");
        assert!(studio.last_error_banner.is_some());
    }
    assert_eq!(studio.play_state_digest_3d(), before);
    assert_eq!(studio.pie.as_ref().unwrap().temp_tweak_count, 1);
    studio.stop_play();
    assert_eq!(studio.doc, doc);
}

/// A game that cannot step pauses where it last stood and says so once.
#[test]
fn a_game_that_cannot_step_pauses() {
    let mut studio = yard();
    let id = holder(&studio, BOX);
    studio.start_play().unwrap();
    assert!(studio.step_play_3d(2).1.is_ok());
    let session = &mut studio.pie.as_mut().unwrap().session;
    let entity = session.map.scene_to_ecs[&id];
    session
        .world_mut()
        .get::<&mut Transform>(entity)
        .unwrap()
        .scale
        .x = 0.0;
    let lines = studio.console.len();
    for _ in 0..3 {
        studio.advance_play(0.05, Vec2::ZERO, false);
    }
    assert_eq!((tick(&studio), studio.comment_paused()), (2, true));
    assert_eq!(studio.console.len(), lines + 1);
    let (ran, stepped) = studio.step_play_3d(5);
    assert_eq!((ran, stepped.is_err(), tick(&studio)), (0, true, 2));
}

/// What is missing from a map that still plays is logged when it starts.
#[test]
fn a_map_without_a_light_plays_with_a_warning() {
    let mut studio = yard();
    let light = holder(&studio, "engine.light3d");
    studio.doc.entities.remove(&light);
    let warnings = studio.preview_start_play().unwrap();
    assert_eq!(warnings.len(), 1);
    studio.start_play().unwrap();
    assert!(studio.console.iter().any(|line| {
        matches!(line.level, LogLevel::Warn) && line.text.contains(warnings[0].code)
    }));
    let world = studio.pie.as_ref().unwrap().session.world();
    assert!(select_active_camera_3d(world).is_some());
}
