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

fn request(status: &Value, op: Value, dry_run: bool) -> Value {
    json!({"expected_revision":status["revision"],"expected_view_revision":status["view_revision"],
        "ops":[op],"dry_run":dry_run})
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
        assert_eq!(view["ops_schema"], *schema);
        assert_eq!(view["projection"], "orthogonal");
        assert_eq!(view["view_revision"], "0");
        assert_eq!(view["scene"], "map.scene.json");
        assert_eq!(view["logical_center"], json!([0.0, 0.0]));
        assert_eq!(view["center_world"], view["logical_center"]);
        let preview = c.call("viewport", request(&view, set(), true), true);
        assert_eq!(preview["projection"], "isometric_2_to_1");
        assert_eq!(preview["view_revision"], "0");
        assert_eq!(c.call("viewport", json!({}), true), view);
        if !write {
            for op in [
                set(),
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
