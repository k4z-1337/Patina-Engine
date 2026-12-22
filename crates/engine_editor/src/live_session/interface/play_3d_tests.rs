//! An agent plays, steps and reads a 3D map in the Studio a person has open, and gets the game,
//! the digest and the refusals Studio itself has.
use super::{Client, StudioState, Value, hosted, json, request};
use engine_scene::{Play3dRefusal, SceneDocument, starter::maps::blank_3d};
use glam::Vec2;
use std::path::Path;

const YARD: &str = "scenes/yard.scene.json";

/// Shares `doc` as the open map with an agent that may write and execute.
fn sharing(doc: &SceneDocument, check: impl FnOnce(&mut StudioState, &mut Client)) {
    hosted(false, |studio: &mut StudioState, sessions: &Path| {
        let root = studio.files.project_root.clone().unwrap();
        std::fs::write(root.join(YARD), doc.to_json_pretty().unwrap()).unwrap();
        studio.files.register_map_entry(YARD);
        studio.open_project_file(YARD);
        assert_eq!(studio.doc, *doc);
        studio.stop_sharing();
        studio
            .start_sharing(Some(sessions), std::sync::Arc::new(|| {}))
            .unwrap();
        let mut agent = Client::with_grants(studio, sessions, "agent", true, true);
        check(studio, &mut agent);
        agent.close(studio);
    });
}

fn play(agent: &mut Client, studio: &mut StudioState, on: bool, dry_run: bool, ok: bool) -> Value {
    let view = agent.read(studio);
    let op = json!({"op":"viewport.studio","controls":{"playing":on}});
    agent.viewport(studio, request(&view, op, dry_run), ok)
}

fn step(agent: &mut Client, studio: &mut StudioState, play: Value, ok: bool) -> Value {
    agent.viewport(studio, json!({"play":play}), ok)
}

/// `yard` with a light or without, and with its box moving 6 m in 60 ticks.
fn yard(lit: bool) -> SceneDocument {
    let registry = engine_scene::ComponentRegistry::with_engine_defaults();
    let mut doc = blank_3d("Yard", &registry).unwrap();
    for entity in doc.entities.values_mut() {
        if entity.components.contains_key("engine.mesh3d") {
            let motion = json!({"delta_m":[6.0,0.0,0.0],"duration_ticks":60});
            entity
                .components
                .insert("engine.linear_motion3d".to_owned(), motion);
        }
    }
    if !lit {
        doc.entities
            .retain(|_, e| !e.components.contains_key("engine.light3d"));
    }
    doc
}

#[test]
fn an_agent_plays_and_steps_the_game_studio_shows() {
    let doc = yard(true);
    sharing(&doc, |studio, agent| {
        // The game this map is, from the function every door uses.
        let ready = studio.prepare_play_3d().unwrap();
        let (mut preview, mut run) = ready.into_run();

        let planned = play(agent, studio, true, true, true);
        assert!(studio.pie.is_none());
        assert_eq!(planned["warnings"], json!([]), "{planned}");
        let started = play(agent, studio, true, false, true);
        assert_eq!(started["warnings"], json!([]), "{started}");
        assert!(studio.playing_3d());
        // A later read is not told about the start again.
        assert!(agent.read(studio).get("warnings").is_none());

        let dry = json!({"ticks":30,"dry_run":true});
        let dry = &step(agent, studio, dry, true)["play"];
        let start = run.digest(&preview).unwrap();
        assert_eq!(
            (
                &dry["tick_after"],
                &dry["ticks_advanced"],
                &dry["state_digest"]
            ),
            (&json!("30"), &json!(0), &json!(start)),
            "{dry}"
        );
        for _ in 0..30 {
            run.step(&mut preview).unwrap();
        }
        let half = run.digest(&preview).unwrap();
        let args = json!({"ticks":30,"expected_tick":"0"});
        let reply = step(agent, studio, args, true);
        let stepped = &reply["play"];
        assert_eq!(
            (&stepped["tick_after"], &stepped["ticks_advanced"]),
            (&json!("30"), &json!(30)),
            "{stepped}"
        );
        assert_eq!(stepped["state_digest"], half, "{stepped}");
        assert_eq!(studio.play_state_digest_3d().unwrap(), half);

        // The agent's own debugger, beside Play, runs the same game.
        let mut debug = |studio: &mut StudioState, args: Value| {
            let call = json!({"name":"debug_session","arguments":args});
            let reply = agent.rpc(studio, "tools/call", call);
            assert_eq!(reply["isError"], false, "{reply}");
            reply["structuredContent"]["state_digest"].clone()
        };
        assert_eq!(debug(studio, json!({"op":"start"})), start);
        assert_eq!(debug(studio, json!({"op":"step","ticks":30})), half);
        assert_eq!(debug(studio, json!({"op":"scrub","tick":0})), start);
        assert_eq!(studio.play_state_digest_3d().unwrap(), half);

        // What a 3D map has no use for is refused before a tick runs.
        for (args, path) in [
            (json!({"ticks":1,"movement":[1.0,0.0]}), "play.movement"),
            (json!({"ticks":1,"interact":true}), "play.interact"),
        ] {
            let error = step(agent, studio, args, false);
            assert_eq!(
                (&error["code"], &error["path"], &error["mutated"]),
                (&json!("space_unsupported"), &json!(path), &json!(false)),
                "{error}"
            );
        }
        let error = step(agent, studio, json!({"ticks":1,"expected_tick":"3"}), false);
        assert_eq!(error["code"], "play_tick_conflict", "{error}");
        assert_eq!(studio.play_state_digest_3d().unwrap(), half);

        let stopped = play(agent, studio, false, false, true);
        assert!(stopped.get("warnings").is_none(), "{stopped}");
        assert!(studio.pie.is_none());
        assert_eq!(studio.doc, doc);
    });
}

#[test]
fn a_dark_map_plays_with_a_warning_and_one_without_a_camera_does_not() {
    sharing(&yard(false), |studio, agent| {
        for dry_run in [true, false] {
            let reply = play(agent, studio, true, dry_run, true);
            let warnings = reply["warnings"].as_array().unwrap();
            assert_eq!(warnings.len(), 1, "{reply}");
            assert_eq!(warnings[0]["code"], "no_active_light", "{reply}");
        }
        assert!(studio.playing_3d());
        play(agent, studio, false, false, true);
    });
    sharing(&SceneDocument::new_3d("Yard"), |studio, agent| {
        let mut expected = Play3dRefusal::no_active_camera().wire();
        expected["mutated"] = json!(false);
        for dry_run in [true, false] {
            let error = play(agent, studio, true, dry_run, false);
            for (key, value) in expected.as_object().unwrap() {
                assert_eq!(error[key], *value, "{key}: {error}");
            }
            assert!(studio.pie.is_none());
        }
        let call = json!({"name":"debug_session","arguments":{"op":"start"}});
        let reply = agent.rpc(studio, "tools/call", call);
        assert_eq!(reply["isError"], true, "{reply}");
        for (key, value) in expected.as_object().unwrap() {
            assert_eq!(reply["structuredContent"][key], *value, "{key}: {reply}");
        }
        // `game_frame` in Edit draws the map as Play starts it, so it refuses it alike.
        let error = crate::observation::still(studio, &mut |_| panic!("nothing to draw"));
        assert_eq!(error.unwrap_err(), expected);
    });
}

/// A stored value Play refuses has one reply, detail included, at every door.
#[test]
fn a_refused_field_reads_the_same_at_every_door() {
    let mut doc = yard(true);
    let camera = doc
        .entities
        .values_mut()
        .find_map(|record| record.components.get_mut("engine.camera3d"))
        .unwrap();
    camera["msaa_samples"] = json!(3);
    sharing(&doc, |studio, agent| {
        let frame = crate::observation::still(studio, &mut |_| panic!("nothing to draw"));
        let expected = frame.unwrap_err();
        assert_eq!(expected["detail"]["code"], "not_one_of", "{expected}");
        assert_eq!(expected["got"], 3, "{expected}");
        let call = json!({"name":"debug_session","arguments":{"op":"start"}});
        let debug = agent.rpc(studio, "tools/call", call)["structuredContent"].clone();
        let replies = [
            play(agent, studio, true, true, false),
            play(agent, studio, true, false, false),
            debug,
        ];
        for reply in replies {
            for (key, value) in expected.as_object().unwrap() {
                assert_eq!(reply[key], *value, "{key}: {reply}");
            }
        }
        assert!(studio.pie.is_none());
    });
}

/// The game canvas and an agent's read say the same about a frame the game refused.
#[test]
fn a_frame_the_game_refused_is_readable_until_stop() {
    sharing(&yard(true), |studio, agent| {
        play(agent, studio, true, false, true);
        super::publish(studio, super::FIRST);
        let shown = |view: &Value| view["display"]["studio"]["viewport"].clone();
        let view = shown(&agent.read(studio));
        assert_eq!(view.get("game_frame_refused"), Some(&Value::Null), "{view}");
        let refused = Play3dRefusal::no_active_camera();
        studio.game_frame_refused_3d = Some(Box::new(refused.clone()));
        let view = shown(&agent.read(studio));
        assert_eq!(view["game_frame_refused"], refused.wire(), "{view}");
        studio.advance_play(0.05, Vec2::ZERO, false);
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, 3);
        play(agent, studio, false, false, true);
    });
}
