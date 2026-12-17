//! The shared view follows the hosted map, including while another tab is active.
use super::studio_hosts::{MAIN, agent, studio_sharing_meadowbrook};
use engine_editor::{CommandAction, GridProjection};
use engine_scene::viewport::ViewportOp;
use glam::Vec2;
use serde_json::{Value, json};

fn request(view: &Value, op: ViewportOp, dry: bool) -> Value {
    json!({"expected_revision":view["revision"], "expected_view_revision":view["view_revision"],
        "dry_run":dry, "ops":[op]})
}

const ISO: ViewportOp = ViewportOp::SetProjection {
    projection: GridProjection::Isometric2to1,
};

#[test]
fn shared_pick_tracks_the_unsaved_map_when_parked_and_the_live_player_in_play() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let disk = std::fs::read(root.join(MAIN)).unwrap();
    let (c, authored) = agent(&mut studio, c, |c| {
        let rev = c.call("viewport", json!({}), true)["revision"].clone();
        c.call(
            "transaction_apply",
            json!({"expected_revision":rev,"dry_run":false,
            "label":"Diamond game","edits":[{"op":"scene.property.set",
            "field":"game_projection","value":"isometric_2_to_1"}]}),
            true,
        );
        // Player 3 is at (64,96) with its feet at (80,112).
        let v = c.call("viewport", json!({"pick":[-16,20]}), true);
        assert_eq!(v["pick"]["entity"], "3");
        assert_eq!(v["projection"], "isometric_2_to_1");
        assert_eq!(v["view_revision"], "0");
        v
    });
    assert_eq!(studio.pick_entity_at(Vec2::new(24., 56.)).unwrap().0, 3);
    studio.open_project_file("scenes/north.scene.json");
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    let (c, ()) = agent(&mut studio, c, |c| {
        let parked = c.call("viewport", json!({"pick":[-16,20]}), true);
        assert_eq!(parked["pick"], authored["pick"]);
        assert_eq!(parked["scene"], MAIN);
    });
    studio.open_project_file(MAIN);
    studio.start_play().unwrap();
    for _ in 0..10 {
        studio.step_play(0.05, Vec2::X);
    }
    let play = studio.pie.as_ref().unwrap();
    let logical = play
        .session
        .world()
        .get::<&engine_core::Transform>(play.player_entity)
        .unwrap()
        .xy()
        + Vec2::splat(16.);
    let projected = GridProjection::Isometric2to1.to_view(logical) - Vec2::Y * 28.;
    assert!(projected.x > 0.0, "{projected:?}");
    let (_c, ()) = agent(&mut studio, c, |c| {
        let v = c.call("viewport", json!({"pick":projected.to_array()}), true);
        assert_eq!(v["display"]["playing"], true);
        assert_eq!(v["pick"]["entity"], "3");
        assert_eq!(v["revision"], authored["revision"]);
        assert_ne!(
            c.call("viewport", json!({"pick":[-16,20]}), true)["pick"]["entity"],
            "3"
        );
    });
    studio.stop_play();
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), disk);
}

#[test]
fn studio_and_agent_share_projection_history_without_editing_the_scene() {
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let disk = std::fs::read(root.join(MAIN)).unwrap();
    let doc = studio.doc.clone();
    let revision = studio.undo.revision();
    let center = Vec2::new(96., -32.);
    studio.set_camera_center(center).unwrap();
    let (c, iso) = agent(&mut studio, c, |c| {
        let flat = c.call("viewport", json!({}), true);
        assert_eq!(flat["scene"], MAIN);
        assert_eq!(flat["revision"], revision.to_string());
        assert_eq!(flat["view_revision"], "0");
        assert_eq!(flat["logical_center"], json!(center.to_array()));
        assert_eq!(flat["display"]["center_world"], flat["logical_center"]);
        assert_eq!(flat["display"]["playing"], false);
        assert_eq!(flat["display"]["shake"], json!([0., 0.]));
        let mut stale = request(&flat, ISO, false);
        stale["expected_revision"] = json!(u64::MAX.to_string());
        assert_eq!(
            c.call("viewport", stale, false)["code"],
            "revision_conflict"
        );
        let preview = c.call("viewport", request(&flat, ISO, true), true);
        assert_eq!(preview["center_world"], json!([64., 16.]));
        assert_eq!(preview["view_revision"], "0");
        assert_eq!(c.call("viewport", json!({}), true), flat);
        let iso = c.call("viewport", request(&flat, ISO, false), true);
        assert_eq!(iso["view_revision"], "1");
        assert_eq!(iso["display"]["center_world"], preview["center_world"]);
        iso
    });
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_eq!(studio.camera().center_world, Vec2::new(64., 16.));
    assert_eq!(iso["display"]["zoom"], json!(studio.camera().scale()));
    assert_eq!(
        iso["display"]["scale"],
        json!(studio.camera().effective_px_scale())
    );
    studio
        .apply_viewport(&[ViewportOp::Undo {}], 1, false)
        .unwrap();
    let (c, ()) = agent(&mut studio, c, |c| {
        let redo = ViewportOp::Redo {};
        let stale = c.call("viewport", request(&iso, redo, false), false);
        assert_eq!(stale["code"], "view_revision_conflict");
        let flat = c.call("viewport", json!({}), true);
        assert_eq!(flat["projection"], "orthogonal");
        assert_eq!(flat["can_redo"], true);
        let redone = c.call("viewport", request(&flat, redo, false), true);
        assert_eq!(redone["view_revision"], "3");
        assert_eq!(redone["audit"][0]["actor"], "stdio:test-studio");
        assert_eq!(redone["audit"][1]["actor"], "studio");
        assert_eq!(redone["audit"][2]["actor"], "stdio:test-studio");
        for entry in redone["audit"].as_array().unwrap() {
            assert_eq!(entry["entry"], redone["audit"][0]["entry"]);
        }
    });
    assert_eq!(studio.view_revision(), 3);
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    studio.execute_command_action(CommandAction::ToggleProjection);
    let (_c, ()) = agent(&mut studio, c, |c| {
        let flat = c.call("viewport", json!({}), true);
        assert_eq!(flat["audit"][3]["actor"], "studio");
        let undo = request(&flat, ViewportOp::Undo {}, false);
        let undone = c.call("viewport", undo, true);
        assert_eq!(undone["view_revision"], "5");
        assert_eq!(undone["revision"], revision.to_string());
        assert_eq!(undone["audit"][4]["actor"], "stdio:test-studio");
        assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
    });
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_eq!(studio.view_revision(), 5);
    assert_eq!(studio.undo.revision(), revision);
    assert_eq!(studio.doc, doc);
    assert!(!studio.undo.is_dirty());
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), disk);
}

#[test]
fn parked_view_keeps_its_exact_center_and_leaves_the_active_camera_alone() {
    const NORTH: &str = "scenes/north.scene.json";
    let (_p, _s, root, mut studio, c) = studio_sharing_meadowbrook();
    let files = || [MAIN, NORTH].map(|path| std::fs::read(root.join(path)).unwrap());
    let disk = files();
    // The quarter pixel cannot survive an inverse of the rounded diamond position.
    let center = Vec2::new(10_000_000., 0.25);
    studio.set_camera_center(center).unwrap();
    let revision = studio.undo.revision();
    studio.open_project_file(NORTH);
    let other = Vec2::new(-32., 48.);
    studio.set_camera_center(other).unwrap();
    let (c, iso) = agent(&mut studio, c, |c| {
        let flat = c.call("viewport", json!({}), true);
        assert_eq!(flat["scene"], MAIN);
        assert_eq!(flat["revision"], revision.to_string());
        assert_eq!(flat["logical_center"], json!(center.to_array()));
        let iso = c.call("viewport", request(&flat, ISO, false), true);
        assert_eq!(iso["logical_center"], flat["logical_center"]);
        assert_eq!(iso["projection"], "isometric_2_to_1");
        assert_eq!(iso["view_revision"], "1");
        assert_eq!(c.call("viewport", json!({}), true), iso);
        iso
    });
    assert!(studio.scene_path.ends_with(NORTH));
    assert_eq!(studio.camera().center_world, other);
    assert_eq!(studio.camera().projection, GridProjection::Orthogonal);
    assert_eq!(studio.view_revision(), 0);
    studio.open_project_file(MAIN);
    assert_eq!(studio.view_revision(), 1);
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
    assert_eq!(studio.camera_center(), center);
    assert_eq!(
        iso["center_world"],
        json!(studio.camera().center_world.to_array())
    );
    let (_c, ()) = agent(&mut studio, c, |c| {
        let undone = c.call("viewport", request(&iso, ViewportOp::Undo {}, false), true);
        assert_eq!(undone["center_world"], json!(center.to_array()));
    });
    assert_eq!(studio.camera().center_world, center);
    assert_eq!(studio.undo.revision(), revision);
    assert!(!studio.has_any_unsaved_changes());
    assert_eq!(files(), disk);
}

#[test]
fn changing_projection_during_play_keeps_the_follow_and_applies_the_shake_once() {
    let (_p, _s, root, mut studio, c) =
        super::studio_hosts::studio_sharing_meadowbrook_with(|root| {
            let guide = root.join("behaviors/guide.pscript");
            let source = std::fs::read_to_string(&guide).unwrap().replace(
                "  on interact(player)\n",
                "  on interact(player)\n    do patina.camera_shake(to: player, preset: \"kick\")\n",
            );
            std::fs::write(guide, source).unwrap();
        });
    let disk = std::fs::read(root.join(MAIN)).unwrap();
    studio
        .set_scene_property(
            "camera_shakes",
            Some(json!({
                "kick": {"kind":"kick", "x":[3], "y":[-5], "hold_ticks":4}
            })),
        )
        .unwrap();
    let revision = studio.undo.revision();
    let authoring = Vec2::new(96., -32.);
    studio.set_camera_center(authoring).unwrap();
    studio.start_play().unwrap();
    studio.interact_with_entity_in_play(engine_scene::SceneEntityId(2));
    studio.step_play(0.05, Vec2::X);
    let follow = studio.camera_center();
    // The default rig caps the authored -5 at -4 before the view applies it.
    let shake = Vec2::new(3., -4.);
    assert_eq!(studio.camera().center_world, follow + shake);
    let projected = Vec2::new((follow.x - follow.y) * 0.5, (follow.x + follow.y) * 0.25);
    let (c, ()) = agent(&mut studio, c, |c| {
        let flat = c.call("viewport", json!({}), true);
        assert_eq!(flat["display"]["playing"], true);
        assert_eq!(flat["display"]["shake"], json!(shake.to_array()));
        assert_eq!(
            flat["display"]["center_world"],
            json!((follow + shake).to_array())
        );
        // Preview proposes a projection, while display still describes the live Play camera.
        let preview = c.call("viewport", request(&flat, ISO, true), true);
        assert_eq!(preview["projection"], "isometric_2_to_1");
        assert_eq!(preview["center_world"], json!(projected.to_array()));
        assert_ne!(preview["center_world"], flat["center_world"]);
        assert_eq!(
            preview["display"]["center_world"],
            flat["display"]["center_world"]
        );
        assert_eq!(preview["display"], flat["display"]);
        assert_eq!(c.call("viewport", json!({}), true), flat);
        let iso = c.call("viewport", request(&flat, ISO, false), true);
        assert_eq!(iso["logical_center"], json!(follow.to_array()));
        assert_eq!(iso["center_world"], json!(projected.to_array()));
        assert_eq!(
            iso["display"]["center_world"],
            json!((projected + shake).to_array())
        );
    });
    assert_eq!(studio.camera().center_world, projected + shake);
    studio.stop_play();
    let (_c, ()) = agent(&mut studio, c, |c| {
        let stopped = c.call("viewport", json!({}), true);
        assert_eq!(stopped["display"]["playing"], false);
        assert_eq!(stopped["logical_center"], json!(authoring.to_array()));
        assert_eq!(stopped["display"]["center_world"], json!([64., 16.]));
        assert_eq!(stopped["revision"], revision.to_string());
        assert_eq!(stopped["view_revision"], "1");
    });
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), disk);
}

#[test]
fn hosted_reader_can_preview_but_cannot_take_the_writers_view_history() {
    let (_p, s, root, mut studio, writer) = studio_sharing_meadowbrook();
    let mut cmd = super::command(&root, MAIN, false);
    cmd.env(engine_session::SESSION_DIR_ENV, s.path().join("s"));
    let reader =
        super::studio_hosts::pump_while(&mut studio, || super::Client::launch_as(cmd, "observer"));
    let (_writer, iso) = agent(&mut studio, writer, |c| {
        let flat = c.call("viewport", json!({}), true);
        c.call("viewport", request(&flat, ISO, false), true)
    });
    let (_reader, ()) = agent(&mut studio, reader, |c| {
        let undo = ViewportOp::Undo {};
        let preview = c.call("viewport", request(&iso, undo, true), true);
        assert_eq!(preview["projection"], "orthogonal");
        assert_eq!(
            c.call("viewport", request(&iso, undo, false), false)["code"],
            "permission_denied"
        );
        assert_eq!(c.call("viewport", json!({}), true), iso);
    });
    assert_eq!(studio.view_revision(), 1);
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
}

#[cfg(unix)]
#[test]
fn hosted_view_accepts_the_held_spelling_of_the_shared_file() {
    let project = super::meadowbrook::meadowbrook_copy();
    let root = project.path().canonicalize().unwrap();
    let alias = root.join("scenes/alias.scene.json");
    std::os::unix::fs::symlink(root.join(MAIN), &alias).unwrap();
    let mut studio = engine_editor::StudioState::new_with_sample();
    studio.open_project_directory(&root).unwrap();
    studio.open_scene_from(&alias).unwrap();
    assert_eq!(studio.scene_path, alias);
    let center = Vec2::new(144., -24.);
    studio.set_camera_center(center).unwrap();
    let sessions = tempfile::tempdir().unwrap();
    let dir = sessions.path().join("s");
    studio
        .start_sharing(Some(&dir), std::sync::Arc::new(|| {}))
        .unwrap();
    let mut cmd = super::command(&root, MAIN, true);
    cmd.env(engine_session::SESSION_DIR_ENV, dir);
    let c = super::studio_hosts::pump_while(&mut studio, || super::Client::launch(cmd));
    let (_c, ()) = agent(&mut studio, c, |c| {
        let flat = c.call("viewport", json!({}), true);
        assert_eq!(flat["scene"], MAIN);
        assert_eq!(flat["logical_center"], json!(center.to_array()));
        c.call("viewport", request(&flat, ISO, false), true);
    });
    assert_eq!(studio.camera().projection, GridProjection::Isometric2to1);
}
