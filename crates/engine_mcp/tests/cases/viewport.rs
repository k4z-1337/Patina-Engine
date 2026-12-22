use super::*;

fn project() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    root
}

fn set() -> Value {
    json!({"op":"viewport.set_projection","projection":"isometric_2_to_1"})
}

#[test]
fn projected_pick_places_paints_and_picks_without_changing_view_history() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("map.scene.json");
    let mut doc = SceneDocument::new_template("Creek", 32);
    doc.tile_layers[1].px_offset = [7, -18];
    doc.tile_layers[2].px_offset = [-5, 17];
    doc.tile_layers[2].int_grid_size = Some(8);
    doc.save_to_path(&path).unwrap();
    let baseline = fs::read(&path).unwrap();
    let mut c = Client::new(root.path(), true);
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","dry_run":false,
        "label":"Diamond map","edits":[{"op":"scene.property.set","field":"game_projection",
        "value":"isometric_2_to_1"}]}),
        true,
    );
    let view = c.call("viewport", json!({"pick":[-16,0]}), true);
    assert_eq!(view["tile_size"], 32);
    assert_eq!(view["projection"], "isometric_2_to_1");
    assert_eq!(view["game_projection"], view["projection"]);
    assert_eq!(
        view["logical_axes_in_view"],
        json!([[0.5, 0.25], [-0.5, 0.25]])
    );
    let hit = &view["pick"];
    assert_eq!(hit["logical"], json!([-16., 16.]));
    assert_eq!(hit["cell"], json!([-1, 0]));
    assert_eq!(hit["layers"][1]["cell"], json!([-1, 1]));
    assert_eq!(hit["layers"][2]["cell"], json!([-2, -1]));
    assert!(hit["entity"].is_null());
    let mut action = json!({"expected_revision":view["revision"],"label":"Place on pick",
        "dry_run":true,"edits":[
            {"op":"entity.spawn","position":hit["logical"],"name":"Pip","prefab":"player.spawn"},
            {"op":"tile.paint","layer":"Decor","cell":hit["layers"][1]["cell"],"tile":6}]});
    c.call("transaction_apply", action.clone(), true);
    assert_eq!(c.call("viewport", json!({"pick":[-16,0]}), true), view);
    action["dry_run"] = json!(false);
    c.call("transaction_apply", action, true);
    let placed = c.call("viewport", json!({"pick":[-16,0]}), true);
    assert_eq!(placed["pick"]["layers"][1]["tile"], 6);
    // The placement point is now between the boots. Only the exact
    // centre of the cell doubles as the keyboard selection handle.
    assert!(placed["pick"]["entity"].is_null());
    let feet = c.call("viewport", json!({"pick":[-16,8]}), true);
    assert_eq!(feet["pick"]["entity"], "1");
    // The tall character extends beyond its logical tile.
    let body = c.call("viewport", json!({"pick":[-16,-28]}), true);
    assert_ne!(body["pick"]["cell"], hit["cell"]);
    assert_eq!(body["pick"]["entity"], "1");
    assert_eq!(body["view_revision"], "0");
    assert_eq!(body["revision"], "2");
    assert_eq!(body["audit"], json!([]));
    c.call("undo", revision(2), true);
    assert_eq!(
        c.call("viewport", json!({"pick":[-16,0]}), true)["pick"],
        *hit
    );
    c.call("undo", revision(3), true);
    let flat = c.call("viewport", json!({"pick":[-16,0]}), true);
    assert_eq!(flat["projection"], "orthogonal");
    assert_eq!(flat["pick"]["logical"], json!([-16., 0.]));
    assert_eq!(fs::read(&path).unwrap(), baseline);
}

#[test]
fn disabling_mask_coverage_does_not_make_a_hidden_color_sprite_pickable() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("Creek", 32)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let mut c = Client::new(root.path(), true);
    c.call("transaction_apply", json!({"expected_revision":"0","dry_run":false,
        "label":"Hide the mask sprite","edits":[
          {"op":"scene.property.set","field":"game_projection","value":"isometric_2_to_1"},
          {"op":"entity.spawn","position":[-16,16],"name":"Pip","prefab":"player.spawn"},
          {"op":"component.set","entity":"1","component":"engine.sprite_mask","field":"enabled","value":false}
        ]}), true);
    for pos in [[-16, 8], [-16, -28]] {
        assert!(c.call("viewport", json!({"pick":pos}), true)["pick"]["entity"].is_null());
    }
    c.call("transaction_apply", json!({"expected_revision":"1","dry_run":false,
        "label":"Show the color sprite","edits":[
          {"op":"component.set","entity":"1","component":"engine.sprite_mask","field":"draw_sprite","value":true}
        ]}), true);
    assert_eq!(
        c.call("viewport", json!({"pick":[-16,-28]}), true)["pick"]["entity"],
        "1"
    );
    c.call("undo", revision(2), true);
    assert!(c.call("viewport", json!({"pick":[-16,-28]}), true)["pick"]["entity"].is_null());
}

#[test]
fn pick_is_a_bounded_read_and_never_hides_an_edit() {
    let root = project();
    let mut c = Client::new(root.path(), false);
    let view = c.call("viewport", json!({}), true);
    let pick = c.call("viewport", json!({"pick":[-0.5,-0.25]}), true);
    assert_eq!(pick["pick"]["cell"], json!([-1, -1]));
    let mut bad = request(&view, set(), false);
    bad["pick"] = json!([0, 0]);
    for args in [
        bad,
        json!({"pick":[1e38,0]}),
        json!({"pick":[0]}),
        json!({"pick":[0,1,2]}),
        json!({"pick":null}),
        json!({"pick":[0,0],"extra":true}),
    ] {
        let e = c.call("viewport", args, false);
        assert_eq!(e["code"], "invalid_view_pick");
        assert_eq!(e["path"], "pick");
        assert!(e["expected"].is_string() && e["got"].is_string() && e["hint"].is_string());
    }
    assert_eq!(c.call("viewport", json!({}), true), view);
}

fn diagnostics(mode: &str) -> Value {
    json!({"op":"viewport.set_diagnostics","mode":mode})
}

fn request(status: &Value, op: Value, dry_run: bool) -> Value {
    view_batch(status, json!([op]), dry_run)
}

fn view_batch(status: &Value, ops: Value, dry_run: bool) -> Value {
    json!({"expected_revision":status["revision"],"expected_view_revision":status["view_revision"],
        "ops":ops,"dry_run":dry_run})
}

#[test]
fn viewport_discovery_and_reader_preview() {
    for (write, execute) in [(false, false), (false, true), (true, false), (true, true)] {
        let root = project();
        let mut c = Client::with_permissions(root.path(), write, execute);
        let list = c.rpc("tools/list", json!({}));
        let entry = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "viewport")
            .expect("viewport is discoverable");
        assert_eq!(entry["annotations"]["readOnlyHint"] == true, !write);
        let schema = &entry["inputSchema"]["properties"]["ops"];
        assert_eq!(schema["maxItems"], 16);
        for query in [
            "viewport.set_projection",
            "viewport.set_diagnostics",
            "diagnostics_mode",
            "isometric_2_to_1",
            "viewport.undo",
            "viewport.redo",
            "expected_view_revision",
        ] {
            let hits = c.call("docs_search", json!({"query":query}), true);
            assert!(
                hits["matches"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|h| h["tool"] == "viewport"),
                "{query}"
            );
        }
        let view = c.call("viewport", json!({}), true);
        assert_eq!(
            *schema,
            engine_scene::ComponentRegistry::viewport_ops_schema()
        );
        assert_eq!(
            view["ops_schema"],
            engine_scene::ComponentRegistry::current_viewport_ops_schema()
        );
        assert_eq!(view["diagnostics_mode"], "off");
        assert_eq!(view["projection"], "orthogonal");
        assert_eq!(view["view_revision"], "0");
        assert_eq!(view["scene"], "map.scene.json");
        assert_eq!(view["logical_center"], json!([0.0, 0.0]));
        assert_eq!(view["center_world"], view["logical_center"]);
        let preview = c.call("viewport", request(&view, set(), true), true);
        assert_eq!(preview["projection"], "isometric_2_to_1");
        assert_eq!(preview["view_revision"], "0");
        let mut proposed = view.clone();
        proposed["diagnostics_mode"] = json!("summary");
        proposed["can_undo"] = json!(true);
        assert_eq!(
            c.call(
                "viewport",
                request(&view, diagnostics("summary"), true),
                true
            ),
            proposed
        );
        assert_eq!(c.call("viewport", json!({}), true), view);
        if !write {
            for op in [
                set(),
                diagnostics("panel"),
                json!({"op":"viewport.undo"}),
                json!({"op":"viewport.redo"}),
            ] {
                assert_eq!(
                    c.call("viewport", request(&view, op, false), false)["code"],
                    "permission_denied"
                );
            }
            assert_eq!(c.call("viewport", json!({}), true), view);
        }
    }
}

/// A standalone session has no Studio view: no eyes or locks to read, none to set, and so none
/// refuses a tile edit.
#[test]
fn standalone_reads_null_layer_flags_and_never_refuses_for_locks() {
    let root = project();
    let mut c = Client::new(root.path(), true);
    let view = c.call("viewport", json!({}), true);
    assert_eq!(view["max_view_layers"], 256);
    let layers = view["layers"].as_array().expect("layers");
    let names: Vec<_> = layers.iter().map(|row| row["name"].clone()).collect();
    assert_eq!(names, [json!("Ground"), json!("Decor"), json!("Collision")]);
    for (i, row) in (0_u32..).zip(layers) {
        assert_eq!(row["index"], i);
        assert_eq!(row["hidden"], Value::Null, "{row}");
        assert_eq!(row["locked"], Value::Null, "{row}");
        assert_eq!(row["addressable"], true, "{row}");
    }
    assert_eq!(layers[2]["eye"], "collision");
    for dry_run in [true, false] {
        let error = c.call(
            "viewport",
            request(
                &view,
                json!({"op":"viewport.studio","controls":{"locked_layers":[0]}}),
                dry_run,
            ),
            false,
        );
        assert_eq!(error["code"], "studio_unavailable", "{error}");
    }
    assert_eq!(c.call("viewport", json!({}), true), view);
    c.call(
        "transaction_apply",
        json!({"expected_revision":view["revision"],"label":"Paint","dry_run":false,
            "edits":[{"op":"tile.paint","layer":"Ground","cell":[0, 0],"tile":3}]}),
        true,
    );
}

#[test]
fn diagnostics_and_projection_share_atomic_preview_history_and_audit() {
    let root = project();
    let file = root.path().join("map.scene.json");
    let bytes = fs::read(&file).unwrap();
    let mut c = Client::with_capabilities(
        command(root.path(), "map.scene.json", true),
        "artist",
        json!({}),
    );
    let hit = c.call(
        "tool_search",
        json!({"query":"viewport.set_diagnostics"}),
        true,
    );
    let tool = hit["matches"]
        .as_array()
        .unwrap()
        .iter()
        .find(|hit| hit["name"] == "viewport")
        .unwrap();
    let schema = &tool["inputSchema"]["properties"]["ops"];
    let spec = schema["items"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .find(|spec| spec["properties"]["op"]["const"] == "viewport.set_diagnostics")
        .unwrap();
    assert_eq!(spec["additionalProperties"], false);
    assert_eq!(spec["required"], json!(["op", "mode"]));
    assert_eq!(
        spec["properties"]["mode"]["enum"],
        json!(["off", "summary", "panel"])
    );

    let mut view = c.call("viewport", json!({}), true);
    assert_eq!(view["ops_schema"], *schema);
    let iso = "isometric_2_to_1";
    let flat = json!({"op":"viewport.set_projection","projection":"orthogonal"});
    let mixed = json!([
        set(),
        diagnostics("panel"),
        flat,
        set(),
        diagnostics("summary")
    ]);
    let panel = json!([diagnostics("panel")]);
    let undo = || json!([{"op":"viewport.undo"}]);
    let redo = || json!([{"op":"viewport.redo"}]);
    // The last set of each property wins. A second, diagnostics-only edit
    // must undo without moving the camera or losing the mixed entry.
    for (ops, projection, mode, revision, entry, change) in [
        (mixed, iso, "summary", "1", "1", "edit"),
        (panel, iso, "panel", "2", "2", "edit"),
        (undo(), iso, "summary", "3", "2", "undo"),
        (undo(), "orthogonal", "off", "4", "1", "undo"),
        (redo(), iso, "summary", "5", "1", "redo"),
        (redo(), iso, "panel", "6", "2", "redo"),
    ] {
        let preview = c.call("viewport", view_batch(&view, ops.clone(), true), true);
        assert_eq!(preview["projection"], projection);
        assert_eq!(preview["diagnostics_mode"], mode);
        assert_eq!(preview["view_revision"], view["view_revision"]);
        assert_eq!(preview["audit"], view["audit"]);
        assert_eq!(c.call("viewport", json!({}), true), view);
        view = c.call("viewport", view_batch(&view, ops, false), true);
        for key in [
            "projection",
            "diagnostics_mode",
            "can_undo",
            "can_redo",
            "center_world",
        ] {
            assert_eq!(view[key], preview[key], "{key}");
        }
        assert_eq!(view["view_revision"], revision);
        assert_eq!(view["revision"], "0");
        let audit = view["audit"].as_array().unwrap().last().unwrap();
        assert_eq!(audit["actor"], "stdio:artist");
        assert_eq!(audit["entry"], entry);
        assert_eq!(audit["view_revision"], revision);
        assert_eq!(audit["change"], change);
        // Even on the redo branch a no-op must not consume history.
        let same = json!([diagnostics("off"), diagnostics("panel"), diagnostics(mode)]);
        assert_eq!(
            c.call("viewport", view_batch(&view, same, false), true),
            view
        );
    }
    let history = c.call("history_list", json!({}), true);
    assert_eq!(history["undo_count"], 0);
    let actions = history["actions"].as_array().unwrap();
    assert_eq!(actions.len(), 6);
    assert!(
        actions
            .iter()
            .all(|a| a["tool"] == "viewport" && a["tier"] == "write")
    );
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
    assert_eq!(fs::read(&file).unwrap(), bytes);
    drop(c);
    let mut reopened = Client::new(root.path(), false);
    let reset = reopened.call("viewport", json!({}), true);
    assert_eq!(reset["diagnostics_mode"], "off");
    assert_eq!(reset["projection"], "orthogonal");
    assert_eq!(reset["view_revision"], "0");
}

#[test]
fn malformed_and_stale_diagnostics_batches_preserve_the_redo_branch() {
    let root = project();
    let mut c = Client::new(root.path(), true);
    let initial = c.call("viewport", json!({}), true);
    let panel = c.call(
        "viewport",
        request(&initial, diagnostics("panel"), false),
        true,
    );
    for dry_run in [true, false] {
        let invalid = request(&panel, json!(["viewport.undo"]), dry_run);
        let error = c.call("viewport", invalid, false);
        assert_eq!(error["code"], "invalid_arguments");
        assert_eq!(error["mutated"], false);
        assert_eq!(c.call("viewport", json!({}), true), panel);
    }
    let view = c.call(
        "viewport",
        request(&panel, json!({"op":"viewport.undo"}), false),
        true,
    );
    let history = c.call("history_list", json!({}), true);
    for dry_run in [true, false] {
        let stale = c.call(
            "viewport",
            request(&initial, diagnostics("summary"), dry_run),
            false,
        );
        assert_eq!(stale["code"], "view_revision_conflict");
        assert_eq!(stale["path"], "expected_view_revision");
        assert_eq!(stale["expected"], "2");
        assert_eq!(stale["got"], "0");
        assert_eq!(stale["mutated"], false);
        let invalid = request(&view, json!(["viewport.redo"]), dry_run);
        assert_eq!(
            c.call("viewport", invalid, false)["code"],
            "invalid_arguments"
        );
        for bad in [
            diagnostics("expanded"),
            json!({"op":"viewport.set_diagnostics"}),
            json!({"op":"viewport.set_diagnostics","mode":null}),
            json!({"op":"viewport.set_diagnostics","mode":{"panel":null}}),
            json!({"op":"viewport.set_diagnostics","mode":"panel","extra":true}),
            json!(["viewport.set_diagnostics", "panel"]),
            json!(["viewport.studio",{"theme":"light"}]),
            json!({"op":"viewport.studio","controls":["light"]}),
            json!({"op":"viewport.studio","controls":[]}),
            json!({"op":"viewport.studio","controls":null}),
            json!({"op":"viewport.studio","controls":{"playing":null}}),
            json!({"op":"viewport.studio","controls":{"grid":true,"extra":false}}),
        ] {
            let ops = json!([set(), diagnostics("summary"), bad]);
            let error = c.call("viewport", view_batch(&view, ops, dry_run), false);
            assert_eq!(error["code"], "invalid_arguments");
            assert_eq!(error["mutated"], false);
            for key in ["path", "expected", "got", "hint"] {
                assert!(error[key].is_string(), "{error}");
            }
            if bad["mode"] == "expanded" {
                for choice in ["off", "summary", "panel"] {
                    assert!(error["got"].as_str().unwrap().contains(choice), "{error}");
                }
            }
        }
        let mixed = json!([diagnostics("summary"),set(),{"op":"viewport.redo"}]);
        let error = c.call("viewport", view_batch(&view, mixed, dry_run), false);
        assert_eq!(error["code"], "invalid_view_batch");
        assert_eq!(error["path"], "ops");
        assert_eq!(c.call("viewport", json!({}), true), view);
        assert_eq!(c.call("history_list", json!({}), true), history);
    }
    let redo = c.call(
        "viewport",
        request(&view, json!({"op":"viewport.redo"}), false),
        true,
    );
    assert_eq!(redo["diagnostics_mode"], "panel");
    assert_eq!(redo["projection"], "orthogonal");
}

#[test]
fn diagnostics_alone_follow_authored_projection_across_both_histories() {
    let root = project();
    let mut c = Client::new(root.path(), true);
    let start = c.call("viewport", json!({}), true);
    let view = c.call(
        "viewport",
        request(&start, diagnostics("summary"), false),
        true,
    );
    c.call(
        "transaction_apply",
        json!({"expected_revision":"0","dry_run":false,
        "label":"Project the map","edits":[{"op":"scene.property.set","field":"game_projection",
        "value":"isometric_2_to_1"}]}),
        true,
    );
    let pick = c.call("viewport", json!({"pick":[-16,0]}), true);
    assert_eq!(pick["diagnostics_mode"], "summary");
    assert_eq!(pick["pick"]["logical"], json!([-16., 16.]));
    assert_eq!(pick["view_revision"], view["view_revision"]);
    for dry_run in [true, false] {
        let error = c.call(
            "viewport",
            request(&view, diagnostics("panel"), dry_run),
            false,
        );
        assert_eq!(error["code"], "revision_conflict");
        assert_eq!(error["path"], "expected_revision");
        assert_eq!(error["mutated"], false);
        assert_eq!(c.call("viewport", json!({"pick":[-16,0]}), true), pick);
        let result = c.call(
            "viewport",
            request(&pick, json!({"op":"viewport.undo"}), dry_run),
            true,
        );
        assert_eq!(result["diagnostics_mode"], "off");
        assert_eq!(result["projection"], "isometric_2_to_1");
        assert_eq!(result["revision"], "1");
    }
    c.call("undo", revision(1), true);
    let flat = c.call("viewport", json!({}), true);
    assert_eq!(flat["projection"], "orthogonal");
    assert_eq!(flat["view_revision"], "2");
    let redo = c.call(
        "viewport",
        request(&flat, json!({"op":"viewport.redo"}), false),
        true,
    );
    assert_eq!(redo["diagnostics_mode"], "summary");
    assert_eq!(redo["projection"], "orthogonal");
    assert_eq!(redo["revision"], "2");
}

#[test]
fn viewport_history_and_audit_are_separate_from_scene_edits() {
    let root = project();
    let file = root.path().join("map.scene.json");
    let bytes = fs::read(&file).unwrap();
    let mut c = Client::new(root.path(), true);
    let before = c.call("history_list", json!({}), true);
    let flat = c.call("viewport", json!({}), true);
    let mut batch = request(&flat, set(), false);
    batch["ops"] = json!([set(), set()]);
    let iso = c.call("viewport", batch.clone(), true);
    assert_eq!(iso["view_revision"], "1");
    assert_eq!(iso["can_undo"], true);
    assert_eq!(iso["audit"][0]["actor"], "stdio:test-studio");
    let stale = c.call("viewport", batch, false);
    assert_eq!(stale["code"], "view_revision_conflict");
    assert_eq!(stale["path"], "expected_view_revision");
    assert_eq!(stale["expected"], "1");
    assert_eq!(stale["got"], "0");
    let undone = c.call(
        "viewport",
        request(&iso, json!({"op":"viewport.undo"}), false),
        true,
    );
    assert_eq!(undone["projection"], "orthogonal");
    assert_eq!(undone["view_revision"], "2");
    assert_eq!(undone["can_redo"], true);
    let noop = json!({"op":"viewport.set_projection","projection":"orthogonal"});
    assert_eq!(
        c.call("viewport", request(&undone, noop, false), true),
        undone
    );
    let redone = c.call(
        "viewport",
        request(&undone, json!({"op":"viewport.redo"}), false),
        true,
    );
    assert_eq!(redone["projection"], "isometric_2_to_1");
    assert_eq!(redone["view_revision"], "3");
    assert_eq!(redone["audit"][2]["change"], "redo");
    assert_eq!(c.call("session_info", json!({}), true)["dirty"], false);
    let mut history = c.call("history_list", json!({}), true);
    let actions = history["actions"].as_array().unwrap();
    assert_eq!(actions.len(), 3);
    assert_eq!(actions[2]["tool"], "viewport");
    assert_eq!(actions[2]["view_revision"], "3");
    assert_eq!(actions[2]["revision"], flat["revision"]);
    assert_eq!(actions[2]["tier"], "write");
    history["actions"] = before["actions"].clone();
    assert_eq!(history, before);
    assert_eq!(fs::read(file).unwrap(), bytes);
}

#[test]
fn viewport_invalid_requests_never_change_either_history() {
    let root = project();
    let mut c = Client::new(root.path(), true);
    let view = c.call("viewport", json!({}), true);
    let before = c.call("history_list", json!({}), true);
    for (field, bad) in [
        ("ops", json!([set(),{"op":"viewport.undo"}])),
        (
            "ops",
            json!([set(),{"op":"viewport.set_projection","projection":"bad"}]),
        ),
        ("ops", json!([{"op":"viewport.undo","extra":true}])),
        ("ops", json!([])),
        ("ops", json!(vec![set(); 17])),
        ("expected_revision", json!("4294967297")),
        ("expected_view_revision", json!("4294967297")),
        ("expected_view_revision", json!("18446744073709551616")),
        ("expected_view_revision", json!("00")),
        ("expected_revision", json!(null)),
        ("actor", json!("someone")),
        ("dry_run", json!(null)),
    ] {
        let mut req = request(&view, set(), false);
        req[field] = bad;
        let e = c.call("viewport", req, false);
        for k in ["code", "path", "hint"] {
            assert!(e[k].is_string(), "{e}");
        }
    }
    assert_eq!(c.call("viewport", json!({}), true), view);
    assert_eq!(c.call("history_list", json!({}), true), before);
}

#[test]
fn viewport_refuses_an_actor_over_the_byte_limit_without_renaming_it() {
    let root = project();
    // Client names are bounded in characters, viewport attribution in UTF-8 bytes.
    let name = "地".repeat(90);
    let mut c = Client::launch_as(command(root.path(), "map.scene.json", true), &name);
    let view = c.call("viewport", json!({}), true);
    for preview in [true, false] {
        let failure = c.call("viewport", request(&view, set(), preview), false);
        assert_eq!(failure["code"], "invalid_view_actor");
    }
    assert_eq!(c.call("viewport", json!({}), true), view);
    assert_eq!(
        c.call("history_list", json!({}), true)["you"],
        format!("stdio:{name}")
    );
}
