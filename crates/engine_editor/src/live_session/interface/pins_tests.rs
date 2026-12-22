//! An agent pins the paused Studio Play moment over the shared session, through the same plan
//! and commit as the person's Comments dock, and is refused with a code and a path when it
//! cannot. Every pin lands under an injected data root, never the developer's own.
use super::{Client, FIRST, MAIN, OTHER, StudioState, Value, hosted, json, publish};
use crate::play_pins::{LivePinRequest, PinTarget};
use engine_debug::{MemoryClipboard, PinCategory, RgbaImage, debug_pins::store::StoredPin};
use engine_scene::viewport::{ViewportOp, studio::StudioPatch};
use glam::Vec2;
use std::{
    cell::Cell,
    path::{Path, PathBuf},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

/// Every file under `data`, so a refusal can be shown to write nothing.
fn listing(data: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    let mut stack = vec![data.to_owned()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for e in entries {
            let path = e.unwrap().path();
            if path.is_dir() {
                stack.push(path.clone());
            }
            all.push(path);
        }
    }
    all.sort();
    all
}

/// `debug_pins` with `args`, answered by pumps that render a fixed 640x360 frame (counted in
/// `renders`), or by pumps with no renderer.
fn pins(
    client: &mut Client,
    studio: &mut StudioState,
    args: Value,
    renders: Option<&Cell<u32>>,
) -> (Value, bool) {
    client.id += 1;
    client.send(json!({"jsonrpc":"2.0","id":client.id,"method":"tools/call",
        "params":{"name":"debug_pins","arguments":args}}));
    let deadline = Instant::now() + Duration::from_secs(30);
    let reply = loop {
        match client.replies.try_recv() {
            Ok(value) => break value,
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => panic!("stdio bridge closed"),
        }
        assert!(
            Instant::now() < deadline,
            "shared session stopped answering"
        );
        let report = match renders {
            Some(count) => studio.pump_with_host(Some(&mut |_: &StudioState| {
                count.set(count.get() + 1);
                Ok(RgbaImage::solid(640, 360, [30, 80, 50, 255]))
            })),
            None => studio.pump_with_host(None),
        };
        assert!(!report.unwrap().closed);
        thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(reply["id"], client.id, "{reply}");
    let result = &reply["result"];
    (
        result["structuredContent"].clone(),
        result["isError"].as_bool().unwrap(),
    )
}

fn pause(studio: &mut StudioState, paused: bool) {
    studio.set_workspace(StudioPatch {
        comment_paused: Some(paused),
        ..Default::default()
    });
    assert_eq!(studio.comment_paused(), paused);
}

/// Play recorded for `ticks` Studio frames, then paused with the guide framed and selected.
fn paused_play(studio: &mut StudioState, data: &Path, ticks: u32) {
    studio.pin_store_root = Some(data.to_owned());
    studio.start_play().unwrap();
    for _ in 0..ticks {
        studio.advance_play(0.05, Vec2::X, false);
    }
    pause(studio, true);
    let guide = studio.selected_entity.unwrap_or_else(|| {
        let pie = studio.pie.as_ref().unwrap();
        *studio
            .doc
            .entities
            .keys()
            .find(|id| pie.session.map.scene_to_ecs.contains_key(id))
            .unwrap()
    });
    studio.select_entity(Some(guide), false);
    let xy = studio.live_pin_point(PinTarget::Entity(guide)).unwrap();
    studio.set_camera_center(xy).unwrap();
}

/// What two pins of one moment share: all but what names the pin, when, and its note.
fn same(pin: &StoredPin) -> Value {
    let mut v = serde_json::to_value(&pin.comment).unwrap();
    let fields = v.as_object_mut().unwrap();
    for key in ["comment_id", "created_at_utc", "save_latency_ms", "note"] {
        fields.remove(key).unwrap();
    }
    // The annotated frame's badge names the pin.
    fields["artifacts"]
        .as_array_mut()
        .unwrap()
        .retain(|a| a["filename"] != "frame_annotated.png");
    v
}

#[test]
fn an_agent_pins_the_paused_play_moment_the_person_pins() {
    hosted(false, |studio, sessions| {
        let data = tempfile::tempdir().unwrap();
        let mut artist = Client::connect(studio, sessions, "artist", true);
        paused_play(studio, data.path(), 61);
        let guide = studio.selected_entity.unwrap();
        publish(studio, FIRST);
        let recording = studio
            .pie
            .as_ref()
            .unwrap()
            .recorder
            .as_ref()
            .unwrap()
            .id
            .clone();
        let view = artist.read(studio);
        let play = &view["display"]["studio"]["play"];
        assert_eq!(play["tick"], "61", "{play}");
        assert_eq!(
            play["recording"],
            json!({"tick":"61","session_id":recording,"replay":true,"replay_unavailable":null})
        );
        assert_eq!(play["pins_revision"], "0");
        let controls = studio.controls();
        let renders = Cell::new(0);
        let create = json!({"op":"create","source":"studio_play","note":"Guide clips the door",
            "category":"collision","entity":guide.0.to_string(),"expected_tick":"61"});

        // A dry run plans the same pin and writes, renders and counts nothing.
        let before = listing(data.path());
        let mut preview = create.clone();
        preview["dry_run"] = json!(true);
        let (planned, failed) = pins(&mut artist, studio, preview, Some(&renders));
        assert!(!failed, "{planned}");
        assert_eq!(planned["mutated"], false);
        assert_eq!(planned["dry_run"], true);
        assert_eq!(planned["id"], Value::Null);
        assert_eq!(planned["tick"], 61);
        assert_eq!(planned["session_id"], recording.as_str());
        assert_eq!(planned["has_replay"], true);
        assert_eq!(planned["target"], json!({"entity":guide.0.to_string()}));
        assert_eq!(planned["window_px"].as_array().map(Vec::len), Some(2));
        assert_eq!((renders.get(), studio.pins_revision()), (0, 0));
        assert_eq!(listing(data.path()), before);

        // The person's door: the dock's Save is this plan and commit, as `studio`.
        let plan = studio
            .plan_live_pin(&LivePinRequest {
                target: PinTarget::Entity(guide),
                note: "Seen by the person".into(),
                category: PinCategory::Collision,
                expected_tick: None,
            })
            .unwrap();
        let frame = RgbaImage::solid(640, 360, [30, 80, 50, 255]);
        let person = studio
            .commit_live_pin(plan, &frame, &MemoryClipboard::new(), "studio")
            .unwrap();

        // A pin never touches the map document, so another agent's lease does not block it.
        let mut keeper = Client::connect(studio, sessions, "keeper", true);
        let lease = keeper.rpc(
            studio,
            "tools/call",
            json!({"name":"session_lease","arguments":{"op":"acquire","dry_run":false}}),
        );
        assert_eq!(lease["isError"], false, "{lease}");
        let (pin, failed) = pins(&mut artist, studio, create, Some(&renders));
        assert!(!failed, "{pin}");
        assert_eq!(renders.get(), 1, "one frame, the paused one");
        assert_eq!(pin["mutated"], true);
        assert_eq!(pin["source"], "studio_play");
        assert_eq!(pin["tick"], 61);
        assert_eq!(pin["has_replay"], true);
        assert_eq!(pin["replay_unavailable"], Value::Null);
        assert_eq!(pin["session_id"], recording.as_str());
        assert_eq!(pin["map"], MAIN);
        assert_eq!(pin["actor"], "stdio:artist");
        assert_eq!(pin["pins_revision"], "2");
        assert_eq!(pin["tier"], "write");
        for key in [
            "category",
            "note",
            "map",
            "target",
            "window_px",
            "plane_xy",
            "tile_coord",
        ] {
            assert_eq!(pin[key], planned[key], "{key}");
        }
        let id = pin["id"].as_str().unwrap().to_owned();
        let agent = engine_debug::debug_pins::store::find_project_pin(
            data.path(),
            &studio.pin_project_root(),
            &id,
        )
        .unwrap();
        assert_eq!(same(&person.pin), same(&agent));
        let root = studio.files.project_root.clone().unwrap();
        for pin in [&person.pin, &agent] {
            let report = crate::replay::verify_studio_pin(
                &pin.comment_dir,
                Some(&root),
                Some(&root.join(MAIN)),
            )
            .unwrap();
            assert_eq!(report.simulated_ticks, 61);
        }
        let line = format!("stdio:artist pinned {id} at tick 61");
        assert!(studio.console.iter().any(|e| e.text == line), "{line}");
        // The plan and the pin have the fields every change result has, as TOOL_DOCS says.
        for (v, entry, label) in [
            (&planned, Value::Null, Value::Null),
            (&pin, json!("2"), json!(format!("pinned {id} at tick 61"))),
        ] {
            assert_eq!(
                (&v["op"], &v["command"], &v["trashed"]),
                (
                    &json!("create"),
                    &json!("debug_pin.create_live"),
                    &json!(false)
                ),
                "{v}"
            );
            assert_eq!((&v["entry"], &v["label"]), (&entry, &label), "{v}");
        }

        // The person's view of Play is as they left it.
        assert_eq!(studio.controls(), controls);
        assert_eq!(studio.selected_entity, Some(guide));
        assert!(studio.comment_paused());

        // Each door lists the other's pin, with no Refresh.
        let mut dock = crate::comments::StudioComments::default();
        let ctx = egui::Context::default();
        ctx.run_ui(egui::RawInput::default(), |ui| dock.draw(ui, studio))
            .textures_delta
            .clear();
        let shown = dock.listed();
        assert!(shown.contains(&id), "{shown:?}");
        assert!(shown.contains(&person.pin.comment.comment_id), "{shown:?}");
        let (listed, failed) = pins(&mut artist, studio, json!({"op":"list"}), None);
        assert!(!failed, "{listed}");
        let ids: Vec<_> = listed["pins"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].as_str().unwrap().to_owned())
            .collect();
        assert!(ids.contains(&person.pin.comment.comment_id), "{ids:?}");
        assert!(ids.contains(&id), "{ids:?}");
        let view = artist.read(studio);
        assert_eq!(view["display"]["studio"]["play"]["pins_revision"], "2");

        // The audit names the agent and the write, and each read as a read.
        let result = artist.rpc(
            studio,
            "tools/call",
            json!({"name":"history_list","arguments":{}}),
        );
        let audited: Vec<_> = result["structuredContent"]["actions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| a["tool"] == "debug_pins")
            .map(|a| (a["actor"].clone(), a["tier"].clone()))
            .collect();
        assert_eq!(
            audited,
            [
                (json!("stdio:artist"), json!("write")),
                (json!("stdio:artist"), json!("read"))
            ]
        );
        artist.close(studio);
        keeper.close(studio);
    });
}

#[test]
fn hosted_play_pins_are_refused_with_code_and_path_and_write_nothing() {
    hosted(false, |studio, sessions| {
        let data = tempfile::tempdir().unwrap();
        studio.pin_store_root = Some(data.path().to_owned());
        let mut artist = Client::connect(studio, sessions, "artist", true);
        let mut viewer = Client::connect(studio, sessions, "viewer", false);
        let renders = Cell::new(0);
        let create = |extra: Value| {
            let mut args = json!({"op":"create","source":"studio_play","note":"Door"});
            for (k, v) in extra.as_object().unwrap() {
                args[k] = v.clone();
            }
            args
        };
        let refused =
            |client: &mut Client, studio: &mut StudioState, args: Value, code: &str, path: &str| {
                let before = listing(data.path());
                let (error, failed) = pins(client, studio, args.clone(), Some(&renders));
                assert!(failed, "{args}: {error}");
                assert_eq!(error["code"], code, "{args}: {error}");
                assert_eq!(error["path"], path, "{args}: {error}");
                assert_eq!(error["mutated"], false, "{error}");
                for key in ["message", "hint"] {
                    assert!(error[key].is_string(), "{key}: {error}");
                }
                // Argument refusals carry the schema MCP publishes as expected.
                for key in ["expected", "got"] {
                    assert!(!error[key].is_null(), "{key}: {error}");
                }
                assert_eq!(listing(data.path()), before, "{args}");
                error
            };

        refused(
            &mut artist,
            studio,
            create(json!({})),
            "studio_not_playing",
            "source",
        );
        studio.start_play().unwrap();
        refused(
            &mut artist,
            studio,
            create(json!({})),
            "play_not_paused",
            "source",
        );
        pause(studio, true);
        refused(
            &mut artist,
            studio,
            create(json!({})),
            "recording_not_started",
            "source",
        );
        pause(studio, false);
        for _ in 0..3 {
            studio.advance_play(0.05, Vec2::ZERO, false);
        }
        pause(studio, true);
        let conflict = refused(
            &mut artist,
            studio,
            create(json!({"expected_tick":"2"})),
            "pin_tick_conflict",
            "expected_tick",
        );
        assert_eq!(
            (&conflict["expected"], &conflict["got"]),
            (&json!("2"), &json!("3"))
        );
        refused(
            &mut artist,
            studio,
            create(json!({"entity":"999999"})),
            "pin_target_absent",
            "entity",
        );
        let player = studio.live_pin_point(PinTarget::Player).unwrap();
        studio
            .set_camera_center(player + Vec2::new(5000., 0.))
            .unwrap();
        refused(
            &mut artist,
            studio,
            create(json!({})),
            "pin_target_outside_frame",
            "entity",
        );
        studio.set_camera_center(player).unwrap();
        for (extra, path) in [
            (json!({"note":" \n "}), "note"),
            (json!({"note":"x".repeat(4097)}), "note"),
            (json!({"position":[1.0, 2.0]}), "position"),
            (json!({"expected_tick":"three"}), "expected_tick"),
            (
                json!({"ignore_scene_fingerprint":true}),
                "ignore_scene_fingerprint",
            ),
        ] {
            refused(
                &mut artist,
                studio,
                create(extra),
                "invalid_arguments",
                path,
            );
        }
        refused(
            &mut artist,
            studio,
            create(json!({"entity":"x"})),
            "invalid_id",
            "entity",
        );
        refused(
            &mut artist,
            studio,
            json!({"op":"create","note":"Door"}),
            "source_required",
            "source",
        );
        refused(
            &mut viewer,
            studio,
            create(json!({})),
            "permission_denied",
            "op",
        );
        // A reader may plan a pin, as it may preview any change.
        let (planned, failed) = pins(
            &mut viewer,
            studio,
            create(json!({"dry_run":true})),
            Some(&renders),
        );
        assert!(!failed, "{planned}");
        assert_eq!(planned["tick"], 3);
        assert_eq!(renders.get(), 0);

        // A pump without a renderer cannot capture the frame the pin keeps, and its dry run
        // says so rather than approve a pin that cannot be written.
        for dry_run in [true, false] {
            let before = listing(data.path());
            let args = create(json!({"dry_run":dry_run}));
            let (error, failed) = pins(&mut artist, studio, args, None);
            assert!(failed, "dry_run {dry_run}: {error}");
            assert_eq!(error["code"], "game_frame_unavailable", "{error}");
            assert_eq!(listing(data.path()), before);
        }

        // Stop, then Undo Stop: a fresh Play that no Studio frame has recorded yet.
        let stop = ViewportOp::Studio {
            controls: StudioPatch {
                playing: Some(false),
                ..Default::default()
            },
        };
        studio
            .apply_viewport(&[stop], studio.view_revision(), false)
            .unwrap();
        studio
            .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
            .unwrap();
        assert!(studio.comment_paused());
        refused(
            &mut artist,
            studio,
            create(json!({})),
            "recording_not_started",
            "source",
        );
        assert_eq!(studio.pins_revision(), 0);

        // The shared map in a background tab is not the Play the person sees.
        studio.stop_play();
        studio.open_project_file(OTHER);
        assert_ne!(studio.current_map_path(), MAIN);
        let error = refused(
            &mut artist,
            studio,
            create(json!({})),
            "studio_play_unavailable",
            "source",
        );
        assert_eq!(error["got"], "shared map is parked");
        assert_eq!(renders.get(), 0, "no refusal renders");
        artist.close(studio);
        viewer.close(studio);
    });
}

/// `debug_pins` `op` at `revision`, with `extra` arguments.
fn pin_op(op: &str, revision: &str, extra: Value) -> Value {
    let mut args = json!({"op": op, "expected_pins_revision": revision});
    for (k, v) in extra.as_object().unwrap() {
        args[k] = v.clone();
    }
    args
}

/// The person's pin of the paused Play moment, as the dock's Save makes it.
fn person_pins(studio: &mut StudioState) -> String {
    let guide = studio.selected_entity.unwrap();
    let plan = studio
        .plan_live_pin(&LivePinRequest {
            target: PinTarget::Entity(guide),
            note: "Seen by the person".into(),
            category: PinCategory::Collision,
            expected_tick: None,
        })
        .unwrap();
    let frame = RgbaImage::solid(640, 360, [30, 80, 50, 255]);
    studio
        .commit_live_pin(plan, &frame, &MemoryClipboard::new(), "studio")
        .unwrap()
        .pin
        .comment
        .comment_id
}

/// Where pin `id` is: "live", "trash", or a panic.
fn place(studio: &StudioState, data: &Path, id: &str) -> &'static str {
    use engine_debug::debug_pins::store::{PinPlace, locate_project_pin};
    match locate_project_pin(data, &studio.pin_project_root(), id).unwrap() {
        PinPlace::Live(_) => "live",
        PinPlace::Trashed(_) => "trash",
        PinPlace::Both => panic!("{id} in both"),
        PinPlace::Absent => panic!("{id} absent"),
    }
}

/// The dock drawn once, as the person sees it after a pump.
fn dock_after(studio: &mut StudioState, dock: &mut crate::comments::StudioComments) {
    let ctx = egui::Context::default();
    ctx.run_ui(egui::RawInput::default(), |ui| dock.draw(ui, studio))
        .textures_delta
        .clear();
}

/// One pin history across both doors: the person's Undo pin change takes only the person's own
/// steps and names an agent's trash by entry to undo it, an agent undoes and redoes its own
/// steps and names the person's by entry, and each is listed, logged and audited with its actor
/// and tier. No lease is consulted.
#[test]
fn the_person_and_an_agent_share_one_pin_history() {
    hosted(false, |studio, sessions| {
        let data = tempfile::tempdir().unwrap();
        let mut artist = Client::connect(studio, sessions, "artist", true);
        paused_play(studio, data.path(), 5);
        publish(studio, FIRST);
        let id = person_pins(studio);
        let mut dock = crate::comments::StudioComments::default();
        dock_after(studio, &mut dock);
        assert_eq!(dock.listed(), std::slice::from_ref(&id));

        // Another agent's lease blocks none of this: pins never touch the map document.
        let mut keeper = Client::connect(studio, sessions, "keeper", true);
        let lease = keeper.rpc(
            studio,
            "tools/call",
            json!({"name":"session_lease","arguments":{"op":"acquire","dry_run":false}}),
        );
        assert_eq!(lease["isError"], false, "{lease}");

        let (listed, failed) = pins(&mut artist, studio, json!({"op":"list"}), None);
        assert!(!failed, "{listed}");
        assert_eq!(listed["pins_revision"], "1");
        assert_eq!(
            listed["undo"],
            json!([{"entry":"1","actor":"studio","command":"debug_pin.create_live","id":id,
                "label":format!("pinned {id} at tick 5")}])
        );

        // The agent's dry run reports the destructive tier and moves nothing.
        let before = listing(data.path());
        let trash = pin_op("trash", "1", json!({"id":id}));
        let mut preview = trash.clone();
        preview["dry_run"] = json!(true);
        let (planned, failed) = pins(&mut artist, studio, preview, None);
        assert!(!failed, "{planned}");
        assert_eq!(
            (&planned["tier"], &planned["mutated"], &planned["trashed"]),
            (&json!("destructive"), &json!(false), &json!(true))
        );
        assert_eq!(listing(data.path()), before);
        assert_eq!(studio.pins_revision(), 1);

        let (trashed, failed) = pins(&mut artist, studio, trash, None);
        assert!(!failed, "{trashed}");
        assert_eq!(
            (
                &trashed["tier"],
                &trashed["actor"],
                &trashed["pins_revision"]
            ),
            (&json!("destructive"), &json!("stdio:artist"), &json!("2"))
        );
        assert_eq!(place(studio, data.path(), &id), "trash");
        let line = format!("stdio:artist moved {id} to Trash");
        assert!(studio.console.iter().any(|e| e.text == line), "{line}");
        // The dock lists it under Trash with no Refresh.
        dock_after(studio, &mut dock);
        assert_eq!(dock.listed(), Vec::<String>::new());
        assert_eq!(dock.listed_trash(), std::slice::from_ref(&id));

        // The person's Undo pin change takes the person's own newest step, as Ctrl+Z does on
        // the map, never the agent's: here the create, which the agent's trash builds on.
        assert_eq!(
            studio.pin_history.next_undo().unwrap().actor,
            "stdio:artist"
        );
        assert_eq!(studio.pin_history.next_undo_by("studio").unwrap().entry, 1);
        let refused = studio.undo_pin_change("studio").unwrap_err();
        assert_eq!((refused.code, refused.entry), ("undo_conflict", Some(1)));
        assert_eq!(place(studio, data.path(), &id), "trash");
        // The person takes back the agent's trash by naming it, from Pin history.
        studio.undo_pin_entry(2, "studio").unwrap();
        assert_eq!(place(studio, data.path(), &id), "live");
        // The agent's own newest step is now undone, so its undo has nothing; its redo
        // takes its trash again.
        let (empty, failed) = pins(&mut artist, studio, pin_op("undo", "3", json!({})), None);
        assert!(failed);
        assert_eq!(
            (&empty["code"], &empty["path"]),
            (&json!("empty_history"), &json!("op"))
        );
        let (redone, failed) = pins(&mut artist, studio, pin_op("redo", "3", json!({})), None);
        assert!(!failed, "{redone}");
        assert_eq!(redone["redone"]["actor"], "stdio:artist");
        assert_eq!(place(studio, data.path(), &id), "trash");

        // The person's create is under the agent's trash; undone in order, by entry.
        let (conflict, failed) = pins(
            &mut artist,
            studio,
            pin_op("undo", "4", json!({"entry":"1"})),
            None,
        );
        assert!(failed);
        assert_eq!(conflict["code"], "undo_conflict", "{conflict}");
        assert_eq!(conflict["dependents"][0]["entry"], "2");
        let (back, failed) = pins(&mut artist, studio, pin_op("undo", "4", json!({})), None);
        assert!(!failed, "{back}");
        let (uncreated, failed) = pins(
            &mut artist,
            studio,
            pin_op("undo", "5", json!({"entry":"1"})),
            None,
        );
        assert!(!failed, "{uncreated}");
        assert_eq!(uncreated["undone"]["actor"], "studio");
        assert_eq!(uncreated["trashed"], true);
        assert_eq!(place(studio, data.path(), &id), "trash");

        let (listed, _) = pins(&mut artist, studio, json!({"op":"list"}), None);
        let view = artist.read(studio);
        assert_eq!(
            view["display"]["studio"]["play"]["pins_revision"],
            listed["pins_revision"]
        );
        assert_eq!(listed["pins_revision"], "6");
        let line = format!("stdio:artist undid pinned {id} at tick 5");
        assert!(studio.console.iter().any(|e| e.text == line), "{line}");

        let result = artist.rpc(
            studio,
            "tools/call",
            json!({"name":"history_list","arguments":{}}),
        );
        let audited: Vec<_> = result["structuredContent"]["actions"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| a["tool"] == "debug_pins" && a["tier"] != "read")
            .map(|a| {
                assert_eq!(a["actor"], "stdio:artist", "{a}");
                assert_eq!(a["id"], id.as_str(), "{a}");
                (a["tier"].clone(), a["command"].clone())
            })
            .collect();
        assert_eq!(
            audited,
            [
                (json!("destructive"), json!("debug_pin.trash")),
                (json!("write"), json!("debug_pin.redo")),
                (json!("write"), json!("debug_pin.undo")),
                (json!("write"), json!("debug_pin.undo")),
            ]
        );
        artist.close(studio);
        keeper.close(studio);
    });
}

/// Every hosted refusal names its code and path and moves nothing, a pin changed on disk
/// between pumps among them.
#[test]
fn hosted_pin_history_refusals_carry_code_and_path() {
    hosted(false, |studio, sessions| {
        let data = tempfile::tempdir().unwrap();
        let mut artist = Client::connect(studio, sessions, "artist", true);
        let mut viewer = Client::connect(studio, sessions, "viewer", false);
        paused_play(studio, data.path(), 3);
        publish(studio, FIRST);
        let id = person_pins(studio);
        let refused =
            |client: &mut Client, studio: &mut StudioState, args: Value, code: &str, path: &str| {
                let before = (listing(data.path()), studio.pins_revision());
                let (error, failed) = pins(client, studio, args.clone(), None);
                assert!(failed, "{args}: {error}");
                assert_eq!(error["code"], code, "{args}: {error}");
                assert_eq!(error["path"], path, "{args}: {error}");
                assert_eq!(error["mutated"], false, "{error}");
                for key in ["message", "hint"] {
                    assert!(error[key].is_string(), "{key}: {error}");
                }
                assert_eq!((listing(data.path()), studio.pins_revision()), before);
                error
            };
        let stale = refused(
            &mut artist,
            studio,
            pin_op("trash", "0", json!({"id":id})),
            "revision_conflict",
            "expected_pins_revision",
        );
        assert_eq!(
            (&stale["expected"], &stale["got"]),
            (&json!("0"), &json!("1"))
        );
        refused(
            &mut artist,
            studio,
            json!({"op":"trash","id":id}),
            "invalid_arguments",
            "expected_pins_revision",
        );
        refused(
            &mut artist,
            studio,
            pin_op("trash", "1", json!({"id":"DBG-20261219-7K3M9Q"})),
            "pin_not_found",
            "id",
        );
        refused(
            &mut artist,
            studio,
            pin_op("restore", "1", json!({"id":id})),
            "pin_exists",
            "id",
        );
        refused(
            &mut artist,
            studio,
            pin_op("undo", "1", json!({"id":id})),
            "invalid_arguments",
            "id",
        );
        refused(
            &mut artist,
            studio,
            pin_op("undo", "1", json!({"entry":"7"})),
            "unknown_entry",
            "entry",
        );
        refused(
            &mut viewer,
            studio,
            pin_op("trash", "1", json!({"id":id})),
            "permission_denied",
            "op",
        );
        refused(
            &mut artist,
            studio,
            pin_op("redo", "1", json!({})),
            "empty_history",
            "op",
        );

        // Another program rewrites the pin between pumps: undoing the person's create is
        // refused, and the step stays for a later try.
        let dir = engine_debug::debug_pins::store::find_project_pin(
            data.path(),
            &studio.pin_project_root(),
            &id,
        )
        .unwrap()
        .comment_dir;
        let original = std::fs::read(dir.join("comment.json")).unwrap();
        let mut changed = original.clone();
        changed.extend_from_slice(b"\n");
        std::fs::write(dir.join("comment.json"), &changed).unwrap();
        let drift = refused(
            &mut artist,
            studio,
            pin_op("undo", "1", json!({"entry":"1"})),
            "pin_changed_elsewhere",
            "id",
        );
        assert_ne!(drift["expected"], drift["got"], "{drift}");
        assert!(studio.pin_history.next_undo().is_some_and(|e| e.entry == 1));
        assert!(studio.undo_pin_change("studio").is_err());
        assert_eq!(studio.pins_revision(), 1);
        std::fs::write(dir.join("comment.json"), &original).unwrap();
        let (undone, failed) = pins(
            &mut artist,
            studio,
            pin_op("undo", "1", json!({"entry":"1"})),
            None,
        );
        assert!(!failed, "{undone}");
        artist.close(studio);
        viewer.close(studio);
    });
}

/// An agent's hosted debug_session pin is one step of Studio's history: the dock lists it
/// with no Refresh, Undo pin change leaves it (not the person's), and the person's undo of it by
/// entry moves the pin to Trash.
#[test]
fn a_hosted_debug_session_pin_is_undone_from_the_dock() {
    hosted(false, |studio, sessions| {
        let data = tempfile::tempdir().unwrap();
        studio.pin_store_root = Some(data.path().to_owned());
        let mut artist = Client::connect(studio, sessions, "artist", true);
        let (pin, failed) = pins(
            &mut artist,
            studio,
            json!({"op":"create","source":"debug_session","note":"Isolated gate"}),
            None,
        );
        assert!(!failed, "{pin}");
        assert_eq!(
            (&pin["command"], &pin["entry"], &pin["pins_revision"]),
            (&json!("debug_pin.create"), &json!("1"), &json!("1"))
        );
        let id = pin["id"].as_str().unwrap().to_owned();
        let line = format!("stdio:artist pinned {id} at tick 0");
        assert!(studio.console.iter().any(|e| e.text == line), "{line}");
        let mut dock = crate::comments::StudioComments::default();
        dock_after(studio, &mut dock);
        assert_eq!(dock.listed(), std::slice::from_ref(&id));
        let next = studio.pin_history.next_undo().unwrap();
        assert_eq!(
            (next.actor.as_str(), next.pin_id.as_str(), next.entry),
            ("stdio:artist", id.as_str(), 1)
        );
        // Undo pin change takes only the person's own steps; Pin history names the agent's.
        let none = studio.undo_pin_change("studio").unwrap_err();
        assert_eq!((none.code, none.path), ("empty_history", "op"));
        studio.undo_pin_entry(1, "studio").unwrap();
        assert_eq!(place(studio, data.path(), &id), "trash");
        dock_after(studio, &mut dock);
        assert_eq!(dock.listed_trash(), std::slice::from_ref(&id));
        let (listed, _) = pins(&mut artist, studio, json!({"op":"list"}), None);
        assert_eq!(listed["redo"][0]["id"], id.as_str(), "{listed}");
        assert_eq!(listed["pins_revision"], "2");
        artist.close(studio);
    });
}

/// The dock's Verify replay of a pin an agent's `debug_session` recorded runs the isolated
/// debugger's check, as the agent's `verify_replay` does, so both doors give the pin one verdict
/// and one final state digest; Studio Play's verifier would refuse it.
#[test]
fn the_dock_verifies_an_agents_debug_session_pin_as_verify_replay_does() {
    hosted(false, |studio, sessions| {
        let data = tempfile::tempdir().unwrap();
        studio.pin_store_root = Some(data.path().to_owned());
        let mut artist = Client::with_grants(studio, sessions, "artist", true, true);
        let mut session = |studio: &mut StudioState, args: Value| {
            let result = artist.rpc(
                studio,
                "tools/call",
                json!({"name":"debug_session","arguments":args}),
            );
            assert_eq!(result["isError"], false, "{result}");
        };
        session(studio, json!({"op":"start","hz":20}));
        session(studio, json!({"op":"step","ticks":30,"movement":[1.0,0.0]}));
        let (pin, failed) = pins(
            &mut artist,
            studio,
            json!({"op":"create","source":"debug_session","note":"Isolated gate"}),
            None,
        );
        assert!(!failed, "{pin}");
        assert_eq!(pin["has_replay"], true, "{pin}");
        let id = pin["id"].as_str().unwrap().to_owned();
        let (agent, failed) = pins(
            &mut artist,
            studio,
            json!({"op":"verify_replay","id":id}),
            None,
        );
        assert!(!failed, "{agent}");
        assert_eq!(
            (&agent["adapter"], &agent["verified"]),
            (&json!("isolated_preview_v1"), &json!(true))
        );

        let stored = engine_debug::debug_pins::store::find_project_pin(
            data.path(),
            &studio.pin_project_root(),
            &id,
        )
        .unwrap();
        assert!(stored.has_replay() && !stored.is_studio_play());
        let mut dock = crate::comments::StudioComments::default();
        dock_after(studio, &mut dock);
        dock.start_verify(studio, &stored).unwrap();
        let ctx = egui::Context::default();
        let start = Instant::now();
        while dock.verified().is_none() {
            assert!(start.elapsed() < Duration::from_secs(60), "never verified");
            thread::sleep(Duration::from_millis(5));
            dock.tick(&ctx, studio);
        }
        let (verified, out) = dock.verified().unwrap();
        assert_eq!(verified, &id);
        let (digest, report) = out.as_ref().unwrap();
        assert_eq!(agent["state_digest"], digest.as_str());
        assert_eq!(agent["simulated_ticks"], report.simulated_ticks);
        assert_eq!(agent["verified_checkpoints"], report.verified_checkpoints);
        let line = format!("studio verified {id}: ");
        assert!(
            studio.console.iter().any(|e| e.text.starts_with(&line)),
            "{line}"
        );
        artist.close(studio);
    });
}

/// On a 3D map Studio shares, what plays or picks a 2D one gives the space's own refusal, never
/// advice to start Play or an answer read from the 2D view.
#[test]
fn a_shared_3d_map_refuses_what_needs_a_2d_one() {
    hosted(false, |studio, sessions| {
        let root = studio.files.project_root.clone().unwrap();
        let sky = root.join("scenes/sky.scene.json");
        let map = engine_scene::SceneDocument::new_3d("Sky");
        std::fs::write(&sky, map.to_json_pretty().unwrap()).unwrap();
        studio.files.register_map_entry("scenes/sky.scene.json");
        studio.open_project_file("scenes/sky.scene.json");
        assert_eq!(studio.doc, map);
        // Sharing keeps to the map it began with.
        studio.stop_sharing();
        studio
            .start_sharing(Some(sessions), std::sync::Arc::new(|| {}))
            .unwrap();
        let data = tempfile::tempdir().unwrap();
        studio.pin_store_root = Some(data.path().to_owned());
        let hint = studio.no_game_reason().unwrap();
        let mut agent = Client::with_grants(studio, sessions, "agent", true, true);
        let view = agent.read(studio);
        let start = json!({"op":"viewport.studio","controls":{"playing":true}});
        let play = |dry_run: bool| super::request(&view, start.clone(), dry_run);
        // `Sky` is an empty 3D map with no `engine.camera3d`: both dry-run and commit refuse
        // with `studio_play_failed`, while `play.ticks` when stopped refuses with `studio_not_playing`.
        for args in [play(true), play(false)] {
            let error = agent.viewport(studio, args, false);
            assert_eq!(error["code"], "studio_play_failed", "{error}");
        }
        let error = agent.viewport(studio, json!({"play":{"ticks":1}}), false);
        assert_eq!(error["code"], "studio_not_playing", "{error}");
        // As a standalone session refuses it, whether or not the point could be a 2D one.
        let flat = engine_mcp::embed::require_2d(&map).unwrap_err();
        assert_eq!(flat["path"], "/properties/space", "{flat}");
        let picks = [json!([16.0, 16.0]), json!([1e38, 0.0]), json!([0])];
        for at in &picks {
            let error = agent.viewport(studio, json!({"pick":at}), false);
            for key in ["code", "path", "expected", "got", "hint"] {
                assert_eq!(error[key], flat[key], "{at}: {error}");
            }
        }
        for (op, path) in [
            (
                json!({"op":"viewport.studio","controls":{"context":"tiles"}}),
                "ops[0].controls.context",
            ),
            (
                json!({"op":"viewport.studio","controls":{"drawer":"tile_palette"}}),
                "ops[0].controls.drawer",
            ),
            (
                json!({"op":"viewport.set_projection","projection":"isometric_2_to_1"}),
                "ops[0].projection",
            ),
        ] {
            for dry_run in [true, false] {
                let error =
                    agent.viewport(studio, super::request(&view, op.clone(), dry_run), false);
                assert_eq!(error["code"], "space_unsupported", "{error}");
                assert_eq!(error["path"], path, "{error}");
            }
        }
        // A tool and `view_3d` that contradict each other are refused as the 2D half is alone,
        // never with advice a 3D map would refuse too.
        let studio_op = |controls: Value| json!({"op":"viewport.studio","controls":controls});
        for (tool, view_3d, alone) in [
            ("brush", true, json!({"tool":"brush"})),
            ("eraser", true, json!({"tool":"eraser"})),
            ("fill", true, json!({"tool":"fill"})),
            ("rotate", false, json!({"view_3d":false})),
            ("scale", false, json!({"view_3d":false})),
        ] {
            for dry_run in [true, false] {
                let single = super::request(&view, studio_op(alone.clone()), dry_run);
                let single = agent.viewport(studio, single, false);
                assert_eq!(single["code"], "space_unsupported", "{single}");
                let both = studio_op(json!({"tool":tool,"view_3d":view_3d}));
                let both = super::request(&view, both, dry_run);
                assert_eq!(agent.viewport(studio, both, false), single, "{tool}");
            }
        }
        assert_eq!(agent.read(studio)["view_revision"], view["view_revision"]);
        for source in ["studio_play", "debug_session"] {
            let args = json!({"op":"create","source":source,"note":"x","dry_run":false});
            let (error, failed) = pins(&mut agent, studio, args, None);
            assert!(failed, "{error}");
            assert_eq!(
                error["code"], "scene_space_unsupported",
                "{source}: {error}"
            );
        }
        assert!(listing(data.path()).is_empty());
        assert!(studio.pie.is_none());
        // Nor does the map take a projection while the person looks at another one.
        studio.open_project_file(MAIN);
        assert_ne!(studio.doc, map);
        let parked = agent.read(studio);
        assert_eq!(parked["studio_controls"], Value::Null, "{parked}");
        for at in &picks {
            let error = agent.viewport(studio, json!({"pick":at}), false);
            for key in ["code", "path", "expected", "got", "hint"] {
                assert_eq!(error[key], flat[key], "{at}: {error}");
            }
        }
        let op = json!({"op":"viewport.set_projection","projection":"isometric_2_to_1"});
        for dry_run in [true, false] {
            let error = agent.viewport(studio, super::request(&parked, op.clone(), dry_run), false);
            assert_eq!(error["code"], "space_unsupported", "{error}");
            assert_eq!(error["path"], "ops[0].projection", "{error}");
        }
        // Parked 3D tab refuses `play` as parked (`studio_play_unavailable`), while `debug_pins`
        // `create` (`source: "studio_play"`) stays refused with `scene_space_unsupported`.
        for dry_run in [true, false] {
            let step = json!({"play":{"ticks":1,"dry_run":dry_run}});
            let error = agent.viewport(studio, step, false);
            assert_eq!(error["code"], "studio_play_unavailable", "{error}");
            assert_eq!(error["path"], "play", "{error}");
            assert_eq!(error["got"], "shared map is parked", "{error}");
            let args = json!({"op":"create","source":"studio_play","note":"x","dry_run":dry_run});
            let (error, failed) = pins(&mut agent, studio, args, None);
            assert!(failed, "{error}");
            assert_eq!(error["code"], "scene_space_unsupported", "{error}");
            assert_eq!(error["path"], "source", "{error}");
            assert_eq!(error["hint"], hint, "{error}");
        }
        assert!(listing(data.path()).is_empty());
        assert_eq!(agent.read(studio), parked);
        agent.close(studio);
    });
}
