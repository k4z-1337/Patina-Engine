//! Layer eyes and locks on both doors: a real Studio host and stdio bridges read, preview,
//! commit and undo the same per-map view state the Layers panel changes, and a person's lock
//! refuses an agent's tile edits as it refuses Studio's own.
use super::{Client, MAIN, OTHER, StudioState, Value, connect, hosted, json, request};
use engine_scene::viewport::{LayerSet, ViewportOp, layers::layer_index};

fn controls(patch: Value) -> Value {
    json!({"op":"viewport.studio","controls":patch})
}

fn call(c: &mut Client, studio: &mut StudioState, tool: &str, args: Value, ok: bool) -> Value {
    let result = c.rpc(
        studio,
        "tools/call",
        json!({"name": tool, "arguments": args}),
    );
    assert_eq!(result["isError"], !ok, "{tool}: {result}");
    result["structuredContent"].clone()
}

fn index(studio: &StudioState, name: &str) -> u32 {
    layer_index(&studio.doc, name).expect("the sample has this layer")
}

fn set(indices: &[u32]) -> LayerSet {
    indices
        .iter()
        .fold(LayerSet::default(), |set, &i| set.with(i, true).unwrap())
}

/// `(hidden_layers, locked_layers)` as Studio's own view holds them.
fn studio_flags(studio: &StudioState) -> (LayerSet, LayerSet) {
    let controls = studio.controls();
    (controls.hidden_layers, controls.locked_layers)
}

/// `(name, hidden, locked)` of each row of a viewport reply's `layers`, in scene order.
fn rows(view: &Value) -> Vec<(String, Value, Value)> {
    view["layers"]
        .as_array()
        .unwrap_or_else(|| panic!("layers: {view}"))
        .iter()
        .map(|row| {
            (
                row["name"].as_str().unwrap().to_owned(),
                row["hidden"].clone(),
                row["locked"].clone(),
            )
        })
        .collect()
}

fn viewport_actions(c: &mut Client, studio: &mut StudioState) -> Vec<Value> {
    call(c, studio, "history_list", json!({}), true)["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["tool"] == "viewport")
        .cloned()
        .collect()
}

fn view_undo(studio: &mut StudioState) {
    studio
        .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
        .unwrap();
}

fn scene_revision(c: &mut Client, studio: &mut StudioState) -> Value {
    call(c, studio, "history_list", json!({}), true)["revision"].clone()
}

fn transaction(revision: &Value, dry_run: bool, edits: Value) -> Value {
    json!({"expected_revision": revision, "label": "Agent tiles", "dry_run": dry_run,
        "edits": edits})
}

#[test]
fn hosted_layer_eye_and_lock_read_preview_commit_and_undo_across_doors() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let (ground, decor, collision) = (
            index(studio, "Ground"),
            index(studio, "Decor"),
            index(studio, "Collision"),
        );
        assert_eq!((ground, decor, collision), (0, 1, 2));
        let cold = viewer.read(studio);
        assert_eq!(cold["studio_controls"]["hidden_layers"], json!([]));
        assert_eq!(cold["studio_controls"]["locked_layers"], json!([]));
        assert_eq!(
            cold["studio_controls_schema"],
            engine_scene::ComponentRegistry::studio_controls_schema()
        );
        assert_eq!(
            cold["studio_controls_schema"]["properties"]["locked_layers"],
            LayerSet::schema()
        );
        assert_eq!(cold["max_view_layers"], 256);
        let shown = !studio.camera().show_collision;
        assert_eq!(
            cold["layers"],
            json!([
                {"index":0,"name":"Ground","hidden":false,"locked":false,"addressable":true},
                {"index":1,"name":"Decor","hidden":false,"locked":false,"addressable":true},
                {"index":2,"name":"Collision","hidden":shown,"eye":"collision","locked":false,
                    "addressable":true},
            ])
        );

        // A reader previews: the proposed rows, with nothing changed.
        let hide = controls(json!({"hidden_layers":[decor]}));
        let mut edit = request(&cold, hide, true);
        let preview = viewer.viewport(studio, edit.clone(), true);
        assert_eq!(preview["layers"][1]["hidden"], true);
        assert_eq!(preview["studio_controls"]["hidden_layers"], json!([decor]));
        for key in ["view_revision", "revision", "audit"] {
            assert_eq!(preview[key], cold[key], "{key}");
        }
        assert_eq!(viewer.read(studio), cold);
        assert_eq!(
            studio_flags(studio),
            (LayerSet::default(), LayerSet::default())
        );

        edit["dry_run"] = json!(false);
        assert_eq!(
            viewer.viewport(studio, edit.clone(), false)["code"],
            "permission_denied"
        );
        let held = studio.lease_command("acquire", None, false).unwrap();
        assert_eq!(
            writer.viewport(studio, edit.clone(), false)["code"],
            "lease_held"
        );
        studio
            .lease_command("release", held["lease"]["lease_id"].as_str(), false)
            .unwrap();
        let mut stale = edit.clone();
        stale["expected_view_revision"] = json!("7");
        assert_eq!(
            writer.viewport(studio, stale, false)["code"],
            "view_revision_conflict"
        );
        let current: u64 = edit["expected_revision"].as_str().unwrap().parse().unwrap();
        let mut stale = edit.clone();
        stale["expected_revision"] = json!((current + 1).to_string());
        assert_eq!(
            writer.viewport(studio, stale, false)["code"],
            "revision_conflict"
        );
        let gesture = studio.start_gesture();
        assert_eq!(
            writer.viewport(studio, edit.clone(), false)["code"],
            "document_busy"
        );
        studio.undo.end_gesture(gesture);
        assert_eq!(viewer.read(studio), cold);
        assert!(viewport_actions(&mut viewer, studio).is_empty());

        // A writer hides Decor: Studio's own view, which its panel and Edit view draw, has it.
        let committed = writer.viewport(studio, edit, true);
        assert_eq!(committed["layers"][1]["hidden"], true);
        assert_eq!(committed["view_revision"], "1");
        assert_eq!(studio_flags(studio), (set(&[decor]), LayerSet::default()));
        assert_eq!(
            committed["audit"],
            json!([{"entry":"1","view_revision":"1","actor":"stdio:artist","change":"edit"}])
        );
        let log = viewport_actions(&mut viewer, studio);
        assert_eq!(log.len(), 1);
        assert_eq!(log[0]["label"], "Studio layers");
        assert_eq!(log[0]["tier"], "write");
        assert_eq!(log[0]["actor"], "stdio:artist");
        assert_eq!(log[0]["scene"], MAIN);
        assert_eq!(log[0]["view_revision"], "1");

        // The person's Undo view change reverts the agent's hide.
        view_undo(studio);
        assert_eq!(
            studio_flags(studio),
            (LayerSet::default(), LayerSet::default())
        );
        let read = viewer.read(studio);
        assert_eq!(read["layers"][1]["hidden"], false);

        // The person's lock, as the panel's lock button makes it; the agent sees who made it
        // and its viewport.undo lifts it.
        studio.set_layer_locked(ground, true);
        let read = viewer.read(studio);
        assert_eq!(read["layers"][0]["locked"], true);
        assert_eq!(read["studio_controls"]["locked_layers"], json!([ground]));
        let last = read["audit"].as_array().unwrap().last().unwrap().clone();
        assert_eq!(last["actor"], "studio");
        let undone = writer.viewport(
            studio,
            request(&read, json!({"op":"viewport.undo"}), false),
            true,
        );
        assert_eq!(undone["layers"][0]["locked"], false);
        assert_eq!(
            studio_flags(studio),
            (LayerSet::default(), LayerSet::default())
        );

        // A writer can lift a lock outright too, audited as its own change.
        studio.set_layer_locked(ground, true);
        let read = viewer.read(studio);
        let lifted = writer.viewport(
            studio,
            request(&read, controls(json!({"locked_layers":[]})), false),
            true,
        );
        assert_eq!(lifted["layers"][0]["locked"], false);
        assert_eq!(studio_flags(studio).1, LayerSet::default());
        let last = lifted["audit"].as_array().unwrap().last().unwrap().clone();
        assert_eq!(last["actor"], "stdio:artist");
        assert_eq!(last["change"], "edit");
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn hosted_strict_layer_refusals_leave_both_views_intact() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let collision = index(studio, "Collision");
        let before = viewer.read(studio);
        for dry_run in [true, false] {
            for bad in [
                json!({"hidden_layers":null}),
                json!({"locked_layers":[256]}),
                json!({"hidden_layers":[1, 1]}),
                json!({"locked_layers":"Ground"}),
                json!({"hidden_layers":{}}),
                json!({"locked_layers":[-1]}),
            ] {
                let error = writer.viewport(
                    studio,
                    request(&before, controls(bad.clone()), dry_run),
                    false,
                );
                assert_eq!(error["code"], "invalid_arguments", "{bad}: {error}");
                for key in ["path", "expected", "got", "hint"] {
                    assert!(
                        error[key].as_str().is_some_and(|s| !s.is_empty()),
                        "{bad}: {error}"
                    );
                }
            }
            for (bad, code, path) in [
                (
                    json!({"locked_layers":[9]}),
                    "unknown_view_layer",
                    "locked_layers",
                ),
                (
                    json!({"hidden_layers":[collision]}),
                    "collision_layer_eye",
                    "hidden_layers",
                ),
            ] {
                let error =
                    writer.viewport(studio, request(&before, controls(bad), dry_run), false);
                assert_eq!(error["code"], code, "{error}");
                assert_eq!(error["path"], format!("ops[].controls.{path}"), "{error}");
                for key in ["expected", "got", "hint"] {
                    assert!(
                        error[key].as_str().is_some_and(|s| !s.is_empty()),
                        "{error}"
                    );
                }
            }
        }
        assert_eq!(viewer.read(studio), before);
        assert!(viewport_actions(&mut viewer, studio).is_empty());
        assert_eq!(
            studio_flags(studio),
            (LayerSet::default(), LayerSet::default())
        );

        // A parked map's eyes and locks are readable, and set only on its own active tab.
        let ground = index(studio, "Ground");
        studio.set_layer_locked(ground, true);
        studio.open_project_file(OTHER);
        let parked = viewer.read(studio);
        assert_eq!(parked["scene"], MAIN);
        assert_eq!(parked.get("studio_controls"), Some(&Value::Null));
        assert_eq!(
            rows(&parked)[..2],
            [
                ("Ground".to_owned(), json!(false), json!(true)),
                ("Decor".to_owned(), json!(false), json!(false)),
            ]
        );
        for dry_run in [true, false] {
            let error = writer.viewport(
                studio,
                request(&parked, controls(json!({"locked_layers":[]})), dry_run),
                false,
            );
            assert_eq!(error["code"], "studio_unavailable", "{error}");
        }
        assert_eq!(viewer.read(studio), parked);
        studio.open_project_file(MAIN);
        assert_eq!(studio_flags(studio), (LayerSet::default(), set(&[ground])));
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn hosted_agent_tile_edits_on_a_person_locked_layer_are_refused_with_layer_locked() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let ground = index(studio, "Ground");
        let cell = [-30, -30];
        let rev = scene_revision(&mut writer, studio);
        call(
            &mut writer,
            studio,
            "transaction_apply",
            transaction(
                &rev,
                false,
                json!([{"op":"tile.paint","layer":"Ground","cell":cell,"tile":5}]),
            ),
            true,
        );
        studio.set_layer_locked(ground, true);
        let painted = studio.doc.clone();
        let entries = studio.undo.undo_len();
        let rev = scene_revision(&mut writer, studio);
        let paint_decor = json!({"op":"tile.paint","layer":"Decor","cell":cell,"tile":2});
        for dry_run in [true, false] {
            for (edits, at) in [
                (
                    json!([{"op":"tile.paint","layer":"Ground","cell":[0, 0],"tile":6}]),
                    0,
                ),
                (
                    json!([{"op":"tile.fill","layer":"Ground","cell":[40, 40],"tile":3}]),
                    0,
                ),
                (
                    json!([{"op":"layer.tileset.set","layer":"Ground","path":null}]),
                    0,
                ),
                (
                    json!([paint_decor, {"op":"tile.paint","layer":"Ground","cell":[1, 1],"tile":6}]),
                    1,
                ),
            ] {
                let error = call(
                    &mut writer,
                    studio,
                    "transaction_apply",
                    transaction(&rev, dry_run, edits.clone()),
                    false,
                );
                assert_eq!(error["code"], "layer_locked", "{edits}: {error}");
                assert_eq!(error["path"], format!("edits[{at}].layer"));
                assert_eq!(error["got"], "Ground");
                assert_eq!(error["layer_index"], ground);
                assert!(error.get("via").is_none(), "{error}");
                for key in ["expected", "hint", "message"] {
                    assert!(
                        error[key].as_str().is_some_and(|s| !s.is_empty()),
                        "{error}"
                    );
                }
                assert_eq!(studio.doc, painted);
                assert_eq!(studio.undo.undo_len(), entries);
                assert_eq!(scene_revision(&mut viewer, studio), rev);
            }
        }
        // Decor is not locked.
        call(
            &mut writer,
            studio,
            "transaction_apply",
            transaction(&rev, false, json!([paint_decor])),
            true,
        );
        // Undo is never refused, even of the agent's own earlier paint on the locked layer.
        for _ in 0..2 {
            let rev = scene_revision(&mut writer, studio);
            call(
                &mut writer,
                studio,
                "undo",
                json!({"expected_revision": rev}),
                true,
            );
        }
        assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(cell.into()), 0);

        // The agent lifts the lock through the view door; its next transaction commits.
        let view = viewer.read(studio);
        writer.viewport(
            studio,
            request(&view, controls(json!({"locked_layers":[]})), false),
            true,
        );
        let rev = scene_revision(&mut writer, studio);
        call(
            &mut writer,
            studio,
            "transaction_apply",
            transaction(
                &rev,
                false,
                json!([{"op":"tile.paint","layer":"Ground","cell":cell,"tile":5}]),
            ),
            true,
        );

        // A lock on the shared map holds while another tab is in front.
        studio.set_layer_locked(ground, true);
        studio.open_project_file(OTHER);
        let rev = scene_revision(&mut writer, studio);
        let error = call(
            &mut writer,
            studio,
            "transaction_apply",
            transaction(
                &rev,
                false,
                json!([{"op":"tile.paint","layer":"Ground","cell":[2, 2],"tile":6}]),
            ),
            false,
        );
        assert_eq!(error["code"], "layer_locked", "{error}");
        studio.open_project_file(MAIN);

        // A terrain paint writes its display layer too: a lock on either refuses it.
        studio.doc.layer_mut("Collision").unwrap().chunks.clear();
        let terrain: Value =
            serde_json::from_str(include_str!("../../../../../testdata/terrain/yard.json"))
                .unwrap();
        studio.doc.properties.insert(
            "autotiles".into(),
            json!({"Collision":{"display":"Ground","seed":"18446744073709551615","set":terrain}}),
        );
        engine_scene::terrain::rebuild_displays(&mut studio.doc).unwrap();
        let collision = index(studio, "Collision");
        let before = studio.doc.clone();
        let rev = scene_revision(&mut writer, studio);
        let paint = json!([{"op":"terrain.paint","layer":"Collision","cell":[3, 0],"terrain":1}]);
        // tile.paint and tile.fill on a terrain source run the terrain brush too.
        let brushes = [
            paint.clone(),
            json!([{"op":"tile.paint","layer":"Collision","cell":[3, 0],"tile":1}]),
            json!([{"op":"tile.fill","layer":"Collision","cell":[3, 0],"tile":1}]),
        ];
        for (locked, name, via) in [
            (ground, "Ground", Some("terrain display")),
            (collision, "Collision", None),
        ] {
            let view = viewer.read(studio);
            writer.viewport(
                studio,
                request(&view, controls(json!({"locked_layers":[locked]})), false),
                true,
            );
            for (dry_run, edits) in [true, false]
                .into_iter()
                .flat_map(|dry_run| brushes.iter().map(move |edits| (dry_run, edits)))
            {
                let error = call(
                    &mut writer,
                    studio,
                    "transaction_apply",
                    transaction(&rev, dry_run, edits.clone()),
                    false,
                );
                assert_eq!(error["code"], "layer_locked", "{edits}: {error}");
                assert_eq!(error["path"], "edits[0].layer");
                assert_eq!(error["got"], name);
                assert_eq!(error["layer_index"], locked);
                assert_eq!(error.get("via").and_then(Value::as_str), via, "{error}");
                assert_eq!(studio.doc, before);
            }
        }
        let view = viewer.read(studio);
        writer.viewport(
            studio,
            request(&view, controls(json!({"locked_layers":[]})), false),
            true,
        );
        call(
            &mut writer,
            studio,
            "transaction_apply",
            transaction(&rev, false, paint),
            true,
        );
        viewer.close(studio);
        writer.close(studio);
    });
}

/// Layers sharing a name share the first one's eye and lock on both doors: the read shows the
/// first's flags on every row with the name, and a later row's own index is refused.
#[test]
fn hosted_layers_sharing_a_name_share_the_first_ones_eye_and_lock() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let decor = index(studio, "Decor");
        studio
            .doc
            .tile_layers
            .push(engine_scene::TileLayerDoc::new("Decor", 0.0));
        let twin = u32::try_from(studio.doc.tile_layers.len() - 1).unwrap();
        let view = viewer.read(studio);
        assert_eq!(
            view["layers"][3],
            json!({"index":twin,"name":"Decor","hidden":false,"locked":false,
                "addressable":false,"same_as":decor}),
        );
        for field in ["hidden_layers", "locked_layers"] {
            let error = writer.viewport(
                studio,
                request(&view, controls(json!({field: [twin]})), false),
                false,
            );
            assert_eq!(error["code"], "duplicate_view_layer", "{error}");
            assert_eq!(error["path"], format!("ops[].controls.{field}"));
            assert_eq!(
                studio_flags(studio),
                (LayerSet::default(), LayerSet::default())
            );
        }
        let view = viewer.read(studio);
        let done = writer.viewport(
            studio,
            request(
                &view,
                controls(json!({"hidden_layers":[decor],"locked_layers":[decor]})),
                false,
            ),
            true,
        );
        for row in [1, 3] {
            assert_eq!(done["layers"][row]["hidden"], true, "{done}");
            assert_eq!(done["layers"][row]["locked"], true, "{done}");
        }
        assert_eq!(studio_flags(studio), (set(&[decor]), set(&[decor])));
        viewer.close(studio);
        writer.close(studio);
    });
}
