use super::*;
use engine_sprite::project::{Edit, SpriteDocument};
const NATIVE: &[u8] =
    include_bytes!("../../../engine_aseprite/tests/fixtures/current/indexed-opacity.ase");
const PNG: &[u8] =
    include_bytes!("../../../engine_aseprite/tests/fixtures/current/indexed-opacity-rgba.png");
fn project() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    initial()
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    fs::write(root.path().join("bell.ase"), NATIVE).unwrap();
    fs::write(root.path().join("idle.png"), PNG).unwrap();
    fs::write(root.path().join("step.png"), PNG).unwrap();
    root
}
#[test]
fn imported_bytes_clip_selection_reimport_scene_binding_and_undo_work_across_clients() {
    let root = project();
    let mut client = Client::new(root.path(), true);
    let stage = client.call(
        "sprite_import_stage",
        json!({"name":"sailor","paths":["idle.png","step.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap();
    let mut def = stage["definition"].clone();
    def["clips"] = json!([{"id":"walk","name":"Walk east","frames":[{"frame":"image_1","duration_ms":250},{"frame":"image_0","duration_ms":50},{"frame":"image_1"}]}]);
    let edit = |preview| json!({"source":source,"expected_revision":"0","dry_run":preview,"edit":{"op":"replace","definition":def}});
    let before = client.call("sprite_import_edit", edit(true), true);
    assert!(!root.path().join(source).exists());
    assert_eq!(before["preview"]["frames"][0]["duration_ms"], 250);
    let mut studio = SpriteDocument::stage_project_files(
        root.path(),
        "sailor",
        &["idle.png".into(), "step.png".into()],
    )
    .unwrap();
    let shared = studio
        .edit(
            0,
            Edit::Replace {
                definition: def.clone(),
            },
            true,
            None,
        )
        .unwrap();
    assert_eq!(before["preview"], shared.report(0, 64));
    let result = client.call("sprite_import_edit", edit(false), true);
    assert_eq!(result["revision"], "1");
    let history =
        |rev: &str, op: &str| json!({"source":source,"expected_revision":rev,"operation":op});
    client.call("sprite_import_history", history("1", "persist"), true);
    assert_eq!(
        fs::read(root.path().join("sprites/sailor/step.png")).unwrap(),
        PNG
    );
    let mut second = Client::new(root.path(), false);
    let reimport = |c: &mut Client| {
        c.call(
            "sprite_reimport",
            json!({"source":source,"offset":1,"limit":1}),
            true,
        )
    };
    let reopened = reimport(&mut second);
    assert_eq!(reopened["preview"]["frames"][0]["id"], "image_0");
    assert_eq!(reopened["preview"]["frame_count"], 3);
    let entity = initial().entities.keys().next().unwrap().0.to_string();
    let bind = |clip: &str, dry_run: bool| json!({"source":source,"sheet":"merged","clip":clip,"entity":entity,"expected_revision":"0","dry_run":dry_run});
    assert_eq!(
        second.call("sprite_bind", bind("walk", false), false)["code"],
        "permission_denied"
    );
    assert_eq!(
        client.call("sprite_bind", bind("unknown", true), false)["code"],
        "sprite_import_error"
    );
    client.call("sprite_bind", bind("walk", true), true);
    client.call("sprite_bind", bind("walk", false), true);
    client.call("undo", revision(1), true);
    client.call("sprite_import_history", history("1", "undo"), true);
    client.call("sprite_import_history", history("2", "persist"), true);
    assert!(!root.path().join("sprites/sailor").exists());
    client.call("sprite_import_history", history("2", "redo"), true);
    client.call("sprite_import_history", history("3", "persist"), true);
    assert_eq!(reimport(&mut second)["preview"], reopened["preview"]);
    fs::write(root.path().join("sprites/sailor/notes.txt"), "artist note").unwrap();
    client.call("sprite_import_history", history("3", "undo"), true);
    client.call("sprite_import_history", history("4", "persist"), false);
    assert!(root.path().join(source).is_file());
}
#[test]
fn native_import_preserves_authored_bytes_and_rejects_stale_sources_or_settings() {
    let root = project();
    let mut c = Client::new(root.path(), true);
    let base = c.call("sprite_reimport", json!({"source":"bell.ase"}), true);
    assert_eq!(base["preview"]["layer_count"], 2);
    let mut settings = base["definition"].clone();
    settings["layers"] = json!("individual");
    settings["padding"] = json!(0);
    let edit = |hash: Value, dry_run| json!({"source":"bell.ase","expected_revision":"0","dry_run":dry_run,"expected_source_digest":hash,"edit":{"op":"replace","definition":settings}});
    assert_eq!(
        c.call("sprite_import_edit", edit(json!("wrong"), true), false)["code"],
        "sprite_import_error"
    );
    let valid = c.call(
        "sprite_import_edit",
        edit(base["preview"]["source_digest"].clone(), false),
        true,
    );
    assert_eq!(valid["preview"]["clip_count"], 2);
    let save = json!({"source":"bell.ase","operation":"persist","expected_revision":"1"});
    fs::write(root.path().join("bell.ase.import.json"), "{}").unwrap();
    assert_eq!(
        c.call("sprite_import_history", save.clone(), false)["code"],
        "sprite_import_error"
    );
    fs::remove_file(root.path().join("bell.ase.import.json")).unwrap();
    c.call("sprite_import_history", save, true);
    assert_eq!(fs::read(root.path().join("bell.ase")).unwrap(), NATIVE);
    assert_eq!(
        c.call("sprite_import_read", json!({"source":"../bell.ase"}), false)["code"],
        "sprite_import_error"
    );
    assert_eq!(
        c.call("sprite_import_schema", json!({"format":"native"}), true)["properties"]["padding"]["maximum"],
        64
    );
}
#[test]
fn named_upstream_aseprite_export_has_same_pixels_in_stdio_and_runtime() {
    let root = project();
    let ase = include_bytes!("../../../../testdata/aseprite/basic-16x16.aseprite");
    let img = engine_assets_for_fixture(include_bytes!(
        "../../../../testdata/aseprite/basic-16x16.png"
    ));
    fs::write(root.path().join("pilot.aseprite"), ase).unwrap();
    let mut c = Client::new(root.path(), true);
    let r=c.call("sprite_import_edit",json!({"source":"pilot.aseprite","dry_run":true,"expected_revision":"0","edit":{"op":"replace","definition":{"trim":false,"padding":0}}}),true);
    let preview = &r["preview"];
    assert_eq!(preview["native"]["canvas"], json!([16, 16]));
    assert_eq!(preview["pages"][0]["size"], json!([16, 16]));
    assert_eq!(preview["pages"][0]["rgba_sha256"], img["rgba_sha256"]);
}
fn engine_assets_for_fixture(data: &[u8]) -> Value {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join("gold.png"), data).unwrap();
    let d = SpriteDocument::stage_project_files(root.path(), "reference", &["gold.png".into()])
        .unwrap();
    d.preview().unwrap().report(0, 1)["pages"][0].clone()
}

#[test]
fn place_sprite_and_tilemap_in_empty_scene_save_and_reopen_original_ids() {
    use engine_scene::SceneDocument;
    let dir = project();
    let root = dir.path();
    SceneDocument::new_template("First scene", 16)
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    fs::write(
        root.join("town.aseprite"),
        include_bytes!("../../../../testdata/aseprite/tilemap.aseprite"),
    )
    .unwrap();
    let mut client = Client::new(root, true);
    let mut reader = Client::new(root, false);
    let sprite = |dry| json!({"source":"bell.ase","sheet":"merged","clip":"default","position":[-12.0,9.5],"expected_revision":"0","dry_run":dry});
    assert_eq!(
        reader.call("sprite_place", sprite(false), false)["code"],
        "permission_denied"
    );
    assert_eq!(
        reader.call("sprite_place", sprite(true), true)["entity"],
        "1"
    );
    assert_eq!(
        client.call("sprite_place", sprite(false), true)["entity"],
        "1"
    );
    let view = client.call(
        "sprite_tilemap",
        json!({"source":"town.aseprite","offset":1,"limit":1}),
        true,
    );
    assert_eq!(view["cell_count"], 4);
    assert_eq!(view["cells"].as_array().unwrap().len(), 1);
    let tile = |frame| json!({"source":"town.aseprite","position":[1.,2.],"frame":frame,"include_hidden":false,"expected_revision":"1","dry_run":false});
    client.call("sprite_place_tilemap", tile(65535), false);
    assert_eq!(
        client.call("sprite_place_tilemap", tile(0), true)["entity"],
        "2"
    );
    client.call("undo", revision(2), true);
    client.call("entity_get", json!({"entity":"2"}), false);
    client.call("redo", revision(3), true);
    client.call("scene_save", revision(4), true);
    let mut reopened = Client::new(root, false);
    assert_eq!(
        reopened.call("entity_get", json!({"entity":"2"}), true)["components"]["engine.aseprite_tilemap"]
            ["frame"],
        0
    );
    assert_eq!(
        reopened.call("entity_get", json!({"entity":"1"}), true)["components"]["engine.transform"]
            ["xy"],
        json!([-12., 9.5])
    );
}

#[test]
fn sprite_hitbox_edits_discover_validate_preview_commit_undo_and_persist_over_stdio() {
    let root = project();
    let mut writer = Client::new(root.path(), true);
    let mut reader = Client::new(root.path(), false);

    // Discovery via schemas and docs_search.
    for format in ["png", "native"] {
        let schema = reader.call("sprite_import_schema", json!({"format": format}), true);
        assert_eq!(schema["$defs"]["hitbox"]["required"], json!(["id", "rect"]));
        assert!(schema["properties"]["hitboxes"]["properties"]["frames"].is_object());
        assert!(schema["properties"]["hitboxes"]["properties"]["clips"].is_object());
    }
    let docs = reader.call("docs_search", json!({"query": "hitbox"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["tool"] == "sprite_import_edit")
    );

    // Stage and persist a 2-frame PNG recipe.
    let stage = writer.call(
        "sprite_import_stage",
        json!({"name": "guard", "paths": ["idle.png", "step.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap().to_owned();
    let mut def = stage["definition"].clone();
    def["clips"] = json!([{
        "id": "swing",
        "name": "Swing",
        "frames": [
            {"frame": "image_0", "duration_ms": 80},
            {"frame": "image_1", "duration_ms": 80}
        ]
    }]);
    writer.call(
        "sprite_import_edit",
        json!({"source": source, "expected_revision": "0", "dry_run": false, "edit": {"op": "replace", "definition": def}}),
        true,
    );
    writer.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "1", "operation": "persist"}),
        true,
    );

    // Read-only client may dry-run preview but cannot commit.
    let clip_box = json!({
        "op": "set_hitboxes",
        "scope": "clip",
        "key": "swing",
        "rectangles": [{"id": 1, "rect": [1, 1, 2, 2], "sensor": false}]
    });
    assert_eq!(
        reader.call(
            "sprite_import_edit",
            json!({"source": source, "expected_revision": "0", "dry_run": false, "edit": clip_box}),
            false
        )["code"],
        "permission_denied"
    );
    let dry = reader.call(
        "sprite_import_edit",
        json!({"source": source, "expected_revision": "0", "dry_run": true, "edit": clip_box}),
        true,
    );
    assert_eq!(dry["dry_run"], true);
    assert_eq!(dry["revision"], "0");

    // Reject unknown target, zero size, duplicate ID, and out-of-bounds coords without advancing revision.
    for bad in [
        json!({"op": "set_hitboxes", "scope": "frame", "key": "missing_frame", "rectangles": [{"id": 1, "rect": [0, 0, 2, 2]}]}),
        json!({"op": "set_hitboxes", "scope": "clip", "key": "missing_clip", "rectangles": [{"id": 1, "rect": [0, 0, 2, 2]}]}),
        json!({"op": "set_hitboxes", "scope": "frame", "key": "image_0", "rectangles": [{"id": 1, "rect": [0, 0, 0, 2]}]}),
        json!({"op": "set_hitboxes", "scope": "frame", "key": "image_0", "rectangles": [{"id": 1, "rect": [0, 0, 2, 2]}, {"id": 1, "rect": [1, 1, 2, 2]}]}),
        json!({"op": "set_hitboxes", "scope": "frame", "key": "image_0", "rectangles": [{"id": 1, "rect": [70000, 0, 2, 2]}]}),
    ] {
        assert_eq!(
            writer.call(
                "sprite_import_edit",
                json!({"source": source, "expected_revision": "1", "dry_run": false, "edit": bad}),
                false
            )["code"],
            "sprite_import_error"
        );
    }

    // Commit clip fallback, frame sensor override, and explicit empty-frame suppression.
    let c1 = writer.call(
        "sprite_import_edit",
        json!({"source": source, "expected_revision": "1", "dry_run": false, "edit": clip_box}),
        true,
    );
    assert_eq!(c1["revision"], "2");
    assert_eq!(c1["definition"]["hitboxes"]["clips"]["swing"][0]["id"], 1);
    let c2 = writer.call(
        "sprite_import_edit",
        json!({
            "source": source,
            "expected_revision": "2",
            "dry_run": false,
            "edit": {
                "op": "set_hitboxes",
                "scope": "frame",
                "key": "image_0",
                "rectangles": [
                    {"id": 1, "rect": [0, 0, 2, 2], "sensor": false},
                    {"id": 2, "rect": [2, 0, 2, 2], "sensor": true}
                ]
            }
        }),
        true,
    );
    assert_eq!(c2["revision"], "3");
    let c3 = writer.call(
        "sprite_import_edit",
        json!({
            "source": source,
            "expected_revision": "3",
            "dry_run": false,
            "edit": {"op": "set_hitboxes", "scope": "frame", "key": "image_1", "rectangles": []}
        }),
        true,
    );
    assert_eq!(c3["revision"], "4");
    assert_eq!(c3["definition"]["hitboxes"]["frames"]["image_1"], json!([]));

    // Undo and redo over stdio, then persist and verify in a fresh client.
    let undone = writer.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "4", "operation": "undo"}),
        true,
    );
    assert!(undone["definition"]["hitboxes"]["frames"]["image_1"].is_null());
    writer.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "5", "operation": "redo"}),
        true,
    );
    writer.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "6", "operation": "persist"}),
        true,
    );
    let mut fresh = Client::new(root.path(), false);
    let saved = fresh.call("sprite_import_read", json!({"source": source}), true);
    assert_eq!(
        saved["definition"]["hitboxes"],
        c3["definition"]["hitboxes"]
    );

    // Native Aseprite hitboxes: set clip + frame, remove rule with null, persist sidecar.
    let native_base = writer.call("sprite_reimport", json!({"source": "bell.ase"}), true);
    let digest = native_base["preview"]["source_digest"].clone();
    let n1 = writer.call(
        "sprite_import_edit",
        json!({
            "source": "bell.ase",
            "expected_revision": "0",
            "dry_run": false,
            "expected_source_digest": digest,
            "edit": {
                "op": "set_hitboxes",
                "scope": "frame",
                "key": "0",
                "rectangles": [{"id": 7, "rect": [0, 0, 2, 2], "sensor": true}]
            }
        }),
        true,
    );
    assert_eq!(n1["revision"], "1");
    assert_eq!(n1["definition"]["hitboxes"]["frames"]["0"][0]["id"], 7);
    let n2 = writer.call(
        "sprite_import_edit",
        json!({
            "source": "bell.ase",
            "expected_revision": "1",
            "dry_run": false,
            "edit": {"op": "set_hitboxes", "scope": "frame", "key": "0", "rectangles": null}
        }),
        true,
    );
    assert_eq!(n2["revision"], "2");
    assert!(n2["definition"]["hitboxes"].is_null());
    // Undo the removal so frame 0 hitbox is persisted in bell.ase.import.json.
    writer.call(
        "sprite_import_history",
        json!({"source": "bell.ase", "expected_revision": "2", "operation": "undo"}),
        true,
    );
    writer.call(
        "sprite_import_history",
        json!({"source": "bell.ase", "expected_revision": "3", "operation": "persist"}),
        true,
    );
    let reopened_native = fresh.call("sprite_import_read", json!({"source": "bell.ase"}), true);
    assert_eq!(
        reopened_native["definition"]["hitboxes"]["frames"]["0"][0]["sensor"],
        true
    );
}

#[test]
fn unified_export_targets_and_empty_project_first_hour_exports_work_over_stdio() {
    use engine_sprite::project::export::ExportTarget;

    let parent = tempfile::tempdir().unwrap();
    let root = parent.path().join("PaperTown");
    let templates = tempfile::tempdir().unwrap();

    // Deterministic synthetic web and host-desktop player templates.
    let web_dir = templates.path().join("web");
    fs::create_dir(&web_dir).unwrap();
    for name in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(web_dir.join(name), name).unwrap();
    }
    fs::write(
        web_dir.join("authored_scene_bg.wasm"),
        b"\0asm\x01\0\0\0demo",
    )
    .unwrap();

    let native_bin = templates.path().join("patina-player");
    if let Some(desktop) = ExportTarget::host_desktop() {
        let magic: &[u8] = match desktop {
            ExportTarget::Linux => b"\x7fELFpatina-player",
            ExportTarget::Windows => b"MZpatina-player",
            ExportTarget::MacOs => b"\xCF\xFA\xED\xFEpatina-player",
            ExportTarget::Web => unreachable!(),
        };
        fs::write(&native_bin, magic).unwrap();
    }

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_patina-mcp"));
    cmd.arg("--stdio")
        .arg("--project")
        .arg(&root)
        .arg("--write")
        .env("PATINA_WEB_PLAYER", &web_dir)
        .env("PATINA_NATIVE_PLAYER", &native_bin);
    let mut client = Client::launch(cmd);

    // 1. Cold empty-project creation and persistence.
    client.call(
        "project_create",
        json!({"expected_revision":"0","project":{"name":"Paper Town","tile_size":16},"dry_run":false}),
        true,
    );
    client.call(
        "project_history",
        json!({"expected_revision":"1","operation":"persist"}),
        true,
    );
    let mut change = String::new();
    client.output.read_line(&mut change).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&change).unwrap()["method"],
        "notifications/tools/list_changed"
    );

    // 2. Discover unified export tools via docs_search and scene_export_targets.
    let docs = client.call("docs_search", json!({"query": "export"}), true);
    let hits = docs["matches"].as_array().unwrap();
    assert!(hits.iter().any(|h| h["tool"] == "scene_export_targets"));
    assert!(hits.iter().any(|h| h["tool"] == "scene_export"));

    let targets = client.call("scene_export_targets", json!({}), true);
    let list = targets["targets"].as_array().unwrap();
    assert_eq!(list.len(), 4);
    assert!(
        list.iter()
            .any(|t| t["target"] == "web" && t["available"] == true)
    );
    let mut unavailable_targets = Vec::new();
    for entry in list {
        if entry["available"] == false {
            assert!(
                entry["reason"]
                    .as_str()
                    .unwrap()
                    .starts_with("Build this target on ")
            );
            unavailable_targets.push(entry["target"].as_str().unwrap().to_owned());
        } else {
            assert!(entry["reason"].is_null());
        }
    }
    assert_eq!(unavailable_targets.len(), 2);

    // 3. Import PNG sprite with authored hitbox + native Aseprite tilemap, place both, save scene.
    fs::write(root.join("actor.png"), PNG).unwrap();
    fs::write(
        root.join("town.aseprite"),
        include_bytes!("../../../../testdata/aseprite/tilemap.aseprite"),
    )
    .unwrap();
    fs::write(root.join("unrelated.txt"), "must not ship").unwrap();

    let stage = client.call(
        "sprite_import_stage",
        json!({"name": "pilot", "paths": ["actor.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap().to_owned();
    client.call(
        "sprite_import_edit",
        json!({
            "source": source,
            "expected_revision": "0",
            "dry_run": false,
            "edit": {
                "op": "set_hitboxes",
                "scope": "frame",
                "key": "image_0",
                "rectangles": [{"id": 1, "rect": [0, 0, 2, 2], "sensor": false}]
            }
        }),
        true,
    );
    client.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "1", "operation": "persist"}),
        true,
    );
    client.call(
        "sprite_place",
        json!({"source": source, "sheet": "merged", "clip": "default", "position": [48, 32], "expected_revision": "0", "dry_run": false}),
        true,
    );
    client.call(
        "sprite_place_tilemap",
        json!({"source": "town.aseprite", "frame": 0, "include_hidden": false, "position": [8, 32], "expected_revision": "1", "dry_run": false}),
        true,
    );
    client.call("scene_save", json!({"expected_revision": "2"}), true);

    // 4. Reject non-host desktop targets with structured unsupported_target error.
    for other in &unavailable_targets {
        let err = client.call(
            "scene_export",
            json!({"expected_revision": "2", "target": other}),
            false,
        );
        super::export_issues::check_issue(&err, "unsupported_target");
        assert_eq!(err["path"], "target");
        assert_eq!(
            client.call(
                "scene_export",
                json!({"expected_revision": "2", "target": other, "dry_run": true}),
                false,
            ),
            err,
        );
        assert!(
            err["message"]
                .as_str()
                .unwrap()
                .starts_with("Build this target on ")
        );
    }

    // 5. Export Web build (and confirm scene_export_web alias produces identical receipt).
    let web = client.call(
        "scene_export",
        json!({"expected_revision": "2", "target": "web"}),
        true,
    );
    assert_eq!(web["target"], "web");
    assert_eq!(
        client.call("scene_export_web", json!({"expected_revision": "2"}), true),
        web
    );
    let web_out = root.join(web["directory"].as_str().unwrap());
    assert!(web_out.join("index.html").is_file());
    assert!(web_out.join("assets/scene.json").is_file());
    assert!(web_out.join("assets/sprites/pilot/actor.png").is_file());
    assert!(web_out.join("assets/town.aseprite").is_file());
    assert!(!web_out.join("assets/unrelated.txt").exists());
    let shipped_recipe: Value = serde_json::from_slice(
        &fs::read(web_out.join("assets/sprites/pilot/pilot.sprite.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(shipped_recipe["hitboxes"]["frames"]["image_0"][0]["id"], 1);

    // 6. Export host desktop build and verify standalone files + modified-export guard.
    if let Some(desktop) = ExportTarget::host_desktop() {
        let desk = client.call(
            "scene_export",
            json!({"expected_revision": "2", "target": desktop.as_str()}),
            true,
        );
        assert_eq!(desk["target"], desktop.as_str());
        let desk_dir = root.join(desk["directory"].as_str().unwrap());
        let entry = root.join(desk["entry"].as_str().unwrap());
        assert!(entry.exists());
        let assets = if desktop == ExportTarget::MacOs {
            entry.join("Contents/Resources/assets")
        } else {
            desk_dir.join("assets")
        };
        assert!(assets.join("scene.json").is_file());
        assert!(assets.join("sprites/pilot/actor.png").is_file());
        assert!(assets.join("town.aseprite").is_file());
        assert!(!assets.join("unrelated.txt").exists());

        // Modified desktop export must never be silently overwritten.
        let shipped_png = assets.join("sprites/pilot/actor.png");
        fs::write(&shipped_png, b"edited").unwrap();
        let blocked = client.call(
            "scene_export",
            json!({"expected_revision": "2", "target": desktop.as_str()}),
            false,
        );
        super::export_issues::check_issue(&blocked, "export_previous_modified");
        assert!(
            blocked["message"]
                .as_str()
                .unwrap()
                .contains("previous export was modified")
        );
        assert_eq!(fs::read(&shipped_png).unwrap(), b"edited");
    }
}

#[test]
fn sorting_groups_and_sprite_masks_discover_validate_edit_undo_and_export_over_stdio() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("MaskScene", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    fs::write(root.path().join("idle.png"), PNG).unwrap();
    let templates = tempfile::tempdir().unwrap();
    let web_dir = templates.path().join("web");
    fs::create_dir(&web_dir).unwrap();
    for name in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(web_dir.join(name), name).unwrap();
    }
    fs::write(
        web_dir.join("authored_scene_bg.wasm"),
        b"\0asm\x01\0\0\0mask",
    )
    .unwrap();

    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", &web_dir);
    let mut writer = Client::launch(cmd);
    let mut reader = Client::new(root.path(), false);

    // 1. Discover all reflected sorting & mask components via schema_describe and docs_search.
    for comp in [
        "engine.render_layer",
        "engine.ysort",
        "engine.sorting_group",
        "engine.sprite_mask",
        "engine.sprite_mask_interaction",
    ] {
        let schema = reader.call("schema_describe", json!({"component": comp}), true);
        assert_eq!(schema["component"], comp);
        assert!(!schema["fields"].as_array().unwrap().is_empty());
    }
    let docs_group = reader.call("docs_search", json!({"query": "sorting_group"}), true);
    assert!(
        docs_group["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["component"] == "engine.sorting_group")
    );
    let docs_mask = reader.call("docs_search", json!({"query": "sprite_mask"}), true);
    assert!(
        docs_mask["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["component"] == "engine.sprite_mask")
    );

    // 2. Stage and place a sprite entity, then attach sorting group & sprite mask interaction.
    let stage = writer.call(
        "sprite_import_stage",
        json!({"name": "hero", "paths": ["idle.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap().to_owned();
    let def = stage["definition"].clone();
    writer.call(
        "sprite_import_edit",
        json!({"source": source, "expected_revision": "0", "dry_run": false, "edit": {"op": "replace", "definition": def}}),
        true,
    );
    writer.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "1", "operation": "persist"}),
        true,
    );
    let placed = writer.call(
        "sprite_place",
        json!({"source": source, "sheet": "merged", "clip": "default", "position": [16, 24], "expected_revision": "0", "dry_run": false}),
        true,
    );
    let entity = placed["entity"].as_str().unwrap().to_owned();

    // 3. Reject out-of-range mask channel (>7) and invalid mode without advancing revision.
    let bad_channel = writer.call(
        "transaction_apply",
        json!({
            "expected_revision": "1",
            "label": "Bad mask channel",
            "dry_run": false,
            "edits": [{
                "op": "component.set",
                "entity": entity,
                "component": "engine.sprite_mask",
                "field": "channel",
                "value": 8
            }]
        }),
        false,
    );
    assert_eq!(bad_channel["code"], "invalid_edit");

    let bad_mode = writer.call(
        "transaction_apply",
        json!({
            "expected_revision": "1",
            "label": "Bad mask mode",
            "dry_run": false,
            "edits": [{
                "op": "component.set",
                "entity": entity,
                "component": "engine.sprite_mask_interaction",
                "field": "mode",
                "value": "bogus"
            }]
        }),
        false,
    );
    assert_eq!(bad_mode["code"], "invalid_edit");

    // 4. Dry-run and commit reflected sorting group + mask interaction + render layer edits.
    let tx_edits = json!([
        {"op": "component.set", "entity": entity, "component": "engine.sorting_group", "field": "group_id", "value": 4},
        {"op": "component.set", "entity": entity, "component": "engine.sorting_group", "field": "order", "value": 2},
        {"op": "component.set", "entity": entity, "component": "engine.sprite_mask_interaction", "field": "mode", "value": "visible_inside_mask"},
        {"op": "component.set", "entity": entity, "component": "engine.sprite_mask_interaction", "field": "channel", "value": 1}
    ]);
    let preview = writer.call(
        "transaction_apply",
        json!({"expected_revision": "1", "label": "Configure group and mask", "dry_run": true, "edits": tx_edits}),
        true,
    );
    assert_eq!(preview["revision"], "1");
    let applied = writer.call(
        "transaction_apply",
        json!({"expected_revision": "1", "label": "Configure group and mask", "dry_run": false, "edits": tx_edits}),
        true,
    );
    assert_eq!(applied["revision"], "2");

    let inspected = writer.call("entity_get", json!({"entity": entity}), true);
    assert_eq!(
        inspected["components"]["engine.sorting_group"]["group_id"],
        4
    );
    assert_eq!(
        inspected["components"]["engine.sprite_mask_interaction"]["mode"],
        "visible_inside_mask"
    );
    assert_eq!(
        inspected["components"]["engine.sprite_mask_interaction"]["channel"],
        1
    );

    // 5. Undo and redo cleanly over stdio, save, and verify scene_export accepts these components.
    writer.call("undo", json!({"expected_revision": "2"}), true);
    let after_undo = writer.call("entity_get", json!({"entity": entity}), true);
    assert!(after_undo["components"]["engine.sorting_group"].is_null());
    writer.call("redo", json!({"expected_revision": "3"}), true);
    writer.call("scene_save", json!({"expected_revision": "4"}), true);

    // Remove the default template placeholder entity? No, initial() only has an empty component entity,
    // so export succeeds directly with our sorting group + mask interaction components!
    let exported = writer.call(
        "scene_export",
        json!({"expected_revision": "4", "target": "web"}),
        true,
    );
    let shipped_scene: Value = serde_json::from_slice(
        &fs::read(
            root.path()
                .join(exported["directory"].as_str().unwrap())
                .join("assets/scene.json"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        shipped_scene["scene"]["entities"][&entity]["components"]["engine.sorting_group"]["group_id"],
        4
    );
    assert_eq!(
        shipped_scene["scene"]["entities"][&entity]["components"]["engine.sprite_mask_interaction"]
            ["mode"],
        "visible_inside_mask"
    );
}

#[test]
fn particle_emitters_discover_validate_edit_undo_and_export_over_stdio() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("EmberYard", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    fs::write(root.path().join("idle.png"), PNG).unwrap();
    fs::create_dir_all(root.path().join("fx")).unwrap();
    fs::write(root.path().join("fx/spark.png"), PNG).unwrap();

    let templates = tempfile::tempdir().unwrap();
    let web_dir = templates.path().join("web");
    fs::create_dir(&web_dir).unwrap();
    for name in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(web_dir.join(name), name).unwrap();
    }
    fs::write(web_dir.join("authored_scene_bg.wasm"), b"\0asm\x01\0\0\0").unwrap();

    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", &web_dir);
    let mut writer = Client::launch(cmd);

    // 1. Discover engine.particle_emitter_2d via generic reflection with zero hand-wired MCP tools.
    let schema = writer.call(
        "schema_describe",
        json!({"component": "engine.particle_emitter_2d"}),
        true,
    );
    assert_eq!(schema["component"], "engine.particle_emitter_2d");
    assert!(!schema["fields"].as_array().unwrap().is_empty());
    let docs = writer.call("docs_search", json!({"query": "particle"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["component"] == "engine.particle_emitter_2d")
    );

    // 2. Import and place a sprite entity so the scene is exportable.
    let stage = writer.call(
        "sprite_import_stage",
        json!({"name": "ember_prop", "paths": ["idle.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap().to_owned();
    let def = stage["definition"].clone();
    writer.call(
        "sprite_import_edit",
        json!({"source": source, "expected_revision": "0", "dry_run": false, "edit": {"op": "replace", "definition": def}}),
        true,
    );
    writer.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "1", "operation": "persist"}),
        true,
    );
    let placed = writer.call(
        "sprite_place",
        json!({
            "source": source,
            "sheet": "merged",
            "clip": "default",
            "position": [48, 48],
            "expected_revision": "0",
            "dry_run": false
        }),
        true,
    );
    let entity = placed["entity"].as_str().unwrap().to_owned();

    // 3. Invalid blend mode and over-limit per_interval are rejected with structured errors.
    let bad_blend = writer.call(
        "transaction_apply",
        json!({
            "expected_revision": "1",
            "label": "Bad blend",
            "dry_run": false,
            "edits": [{
                "op": "component.set",
                "entity": entity,
                "component": "engine.particle_emitter_2d",
                "field": "blend",
                "value": "multiply"
            }]
        }),
        false,
    );
    assert_eq!(bad_blend["code"], "invalid_edit");

    let bad_count = writer.call(
        "transaction_apply",
        json!({
            "expected_revision": "1",
            "label": "Over cap",
            "dry_run": false,
            "edits": [{
                "op": "component.set",
                "entity": entity,
                "component": "engine.particle_emitter_2d",
                "field": "per_interval",
                "value": 9999
            }]
        }),
        false,
    );
    assert_eq!(bad_count["code"], "invalid_edit");

    // 4. Dry-run and commit reflected particle emitter edits.
    let edits = json!([
        {"op": "component.set", "entity": entity, "component": "engine.particle_emitter_2d", "field": "blend", "value": "additive"},
        {"op": "component.set", "entity": entity, "component": "engine.particle_emitter_2d", "field": "image", "value": "fx/spark.png"},
        {"op": "component.set", "entity": entity, "component": "engine.particle_emitter_2d", "field": "per_interval", "value": 4},
        {"op": "component.set", "entity": entity, "component": "engine.particle_emitter_2d", "field": "initial_burst", "value": 8},
        {"op": "component.set", "entity": entity, "component": "engine.particle_emitter_2d", "field": "color_start", "value": [1.0, 0.8, 0.2, 1.0]}
    ]);
    let dry = writer.call(
        "transaction_apply",
        json!({"expected_revision": "1", "label": "Add ember emitter", "dry_run": true, "edits": edits}),
        true,
    );
    assert_eq!(dry["revision"], "1");
    let committed = writer.call(
        "transaction_apply",
        json!({"expected_revision": "1", "label": "Add ember emitter", "dry_run": false, "edits": edits}),
        true,
    );
    assert_eq!(committed["revision"], "2");

    // 5. Undo, redo, save, and verify scene_export bundles custom fx/spark.png and component data.
    writer.call("undo", json!({"expected_revision": "2"}), true);
    let after_undo = writer.call("entity_get", json!({"entity": entity}), true);
    assert!(after_undo["components"]["engine.particle_emitter_2d"].is_null());
    writer.call("redo", json!({"expected_revision": "3"}), true);
    writer.call("scene_save", json!({"expected_revision": "4"}), true);

    let exported = writer.call(
        "scene_export",
        json!({"expected_revision": "4", "target": "web"}),
        true,
    );
    let out_dir = root.path().join(exported["directory"].as_str().unwrap());
    assert!(out_dir.join("assets/fx/spark.png").is_file());
    let shipped_scene: Value =
        serde_json::from_slice(&fs::read(out_dir.join("assets/scene.json")).unwrap()).unwrap();
    let emitter =
        &shipped_scene["scene"]["entities"][&entity]["components"]["engine.particle_emitter_2d"];
    assert_eq!(emitter["blend"], "additive");
    assert_eq!(emitter["image"], "fx/spark.png");
    assert_eq!(emitter["initial_burst"], 8);
}

#[test]
fn audio_emitters_discover_validate_edit_undo_and_export_over_stdio() {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("SoundYard", 16)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    fs::write(root.path().join("idle.png"), PNG).unwrap();
    fs::create_dir_all(root.path().join("sfx")).unwrap();
    // Minimal 44-byte silent PCM WAV header + 2 sample bytes + optional loop sidecar.
    let wav_stub = b"RIFF$\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0D\xac\0\0\x88X\x01\0\x02\0\x10\0data\x02\0\0\0\0\0";
    fs::write(root.path().join("sfx/campfire.wav"), wav_stub).unwrap();
    fs::write(
        root.path().join("sfx/campfire.wav.meta.json"),
        br#"{"loop_start_frame":0,"loop_end_frame":1}"#,
    )
    .unwrap();

    let templates = tempfile::tempdir().unwrap();
    let web_dir = templates.path().join("web");
    fs::create_dir(&web_dir).unwrap();
    for name in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(web_dir.join(name), name).unwrap();
    }
    fs::write(web_dir.join("authored_scene_bg.wasm"), b"\0asm\x01\0\0\0").unwrap();

    let mut cmd = command(root.path(), "map.scene.json", true);
    cmd.env("PATINA_WEB_PLAYER", &web_dir);
    let mut writer = Client::launch(cmd);

    // 1. Discover engine.audio_emitter_2d via generic reflection with zero hand-wired MCP tools.
    let schema = writer.call(
        "schema_describe",
        json!({"component": "engine.audio_emitter_2d"}),
        true,
    );
    assert_eq!(schema["component"], "engine.audio_emitter_2d");
    assert!(!schema["fields"].as_array().unwrap().is_empty());
    let docs = writer.call("docs_search", json!({"query": "audio"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["component"] == "engine.audio_emitter_2d")
    );

    // 2. Stage and place a sprite entity so the scene exports cleanly.
    let stage = writer.call(
        "sprite_import_stage",
        json!({"name": "hearth", "paths": ["idle.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap().to_owned();
    let def = stage["definition"].clone();
    writer.call(
        "sprite_import_edit",
        json!({"source": source, "expected_revision": "0", "dry_run": false, "edit": {"op": "replace", "definition": def}}),
        true,
    );
    writer.call(
        "sprite_import_history",
        json!({"source": source, "expected_revision": "1", "operation": "persist"}),
        true,
    );
    let placed = writer.call(
        "sprite_place",
        json!({
            "source": source,
            "sheet": "merged",
            "clip": "default",
            "position": [32, 32],
            "expected_revision": "0",
            "dry_run": false
        }),
        true,
    );
    let entity = placed["entity"].as_str().unwrap().to_owned();

    // 3. Reject invalid bus and zero max_polyphony with structured errors.
    let bad_bus = writer.call(
        "transaction_apply",
        json!({
            "expected_revision": "1",
            "label": "Bad bus",
            "dry_run": false,
            "edits": [{
                "op": "component.set",
                "entity": entity,
                "component": "engine.audio_emitter_2d",
                "field": "bus",
                "value": "ambient"
            }]
        }),
        false,
    );
    assert_eq!(bad_bus["code"], "invalid_edit");

    let bad_poly = writer.call(
        "transaction_apply",
        json!({
            "expected_revision": "1",
            "label": "Zero polyphony",
            "dry_run": false,
            "edits": [{
                "op": "component.set",
                "entity": entity,
                "component": "engine.audio_emitter_2d",
                "field": "max_polyphony",
                "value": 0
            }]
        }),
        false,
    );
    assert_eq!(bad_poly["code"], "invalid_edit");

    // 4. Dry-run and commit reflected spatial audio emitter edits.
    let edits = json!([
        {"op": "component.set", "entity": entity, "component": "engine.audio_emitter_2d", "field": "sound", "value": "sfx/campfire.wav"},
        {"op": "component.set", "entity": entity, "component": "engine.audio_emitter_2d", "field": "bus", "value": "sfx"},
        {"op": "component.set", "entity": entity, "component": "engine.audio_emitter_2d", "field": "volume", "value": 0.8},
        {"op": "component.set", "entity": entity, "component": "engine.audio_emitter_2d", "field": "near_px", "value": 24.0},
        {"op": "component.set", "entity": entity, "component": "engine.audio_emitter_2d", "field": "far_px", "value": 180.0}
    ]);
    let dry = writer.call(
        "transaction_apply",
        json!({"expected_revision": "1", "label": "Attach campfire audio", "dry_run": true, "edits": edits}),
        true,
    );
    assert_eq!(dry["revision"], "1");
    let committed = writer.call(
        "transaction_apply",
        json!({"expected_revision": "1", "label": "Attach campfire audio", "dry_run": false, "edits": edits}),
        true,
    );
    assert_eq!(committed["revision"], "2");

    // 5. Undo, redo, save, and verify scene_export bundles WAV + loop sidecar + scene data.
    writer.call("undo", json!({"expected_revision": "2"}), true);
    let after_undo = writer.call("entity_get", json!({"entity": entity}), true);
    assert!(after_undo["components"]["engine.audio_emitter_2d"].is_null());
    writer.call("redo", json!({"expected_revision": "3"}), true);
    writer.call("scene_save", json!({"expected_revision": "4"}), true);

    let exported = writer.call(
        "scene_export",
        json!({"expected_revision": "4", "target": "web"}),
        true,
    );
    let out_dir = root.path().join(exported["directory"].as_str().unwrap());
    assert!(out_dir.join("assets/sfx/campfire.wav").is_file());
    assert!(out_dir.join("assets/sfx/campfire.wav.meta.json").is_file());
    let shipped_scene: Value =
        serde_json::from_slice(&fs::read(out_dir.join("assets/scene.json")).unwrap()).unwrap();
    let audio =
        &shipped_scene["scene"]["entities"][&entity]["components"]["engine.audio_emitter_2d"];
    assert_eq!(audio["sound"], "sfx/campfire.wav");
    assert_eq!(audio["near_px"], 24.0);
    assert_eq!(audio["far_px"], 180.0);
}

#[test]
fn an_atlas_past_the_webgl2_side_is_reported_to_agents_and_studio() {
    let root = project();
    let mut wide = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut wide, 2304, 4);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&vec![200; 2304 * 4 * 4]).unwrap();
    }
    fs::write(root.path().join("banner.png"), wide).unwrap();
    let mut client = Client::new(root.path(), true);
    let stage = client.call(
        "sprite_import_stage",
        json!({"name":"banner","paths":["banner.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap();
    let preview = client.call(
        "sprite_import_edit",
        json!({"source":source,"expected_revision":"0","dry_run":true,
            "edit":{"op":"replace","definition":stage["definition"]}}),
        true,
    )["preview"]
        .clone();
    assert_eq!(preview["pages"][0]["size"], json!([2304, 4]));
    assert_eq!(preview["pages"][0]["webgl2_fallback_exceeded"], true);
    let warning = preview["warnings"][0].as_str().unwrap();
    assert!(
        warning.contains("2304x4") && warning.contains("WebGL2"),
        "{warning}"
    );

    // Studio shows the same notes from the same preview.
    let studio =
        SpriteDocument::stage_project_files(root.path(), "banner", &["banner.png".into()]).unwrap();
    assert_eq!(studio.preview().unwrap().webgl2_warnings(), [warning]);

    // A page within the WebGL2 side carries no note.
    let small = client.call(
        "sprite_import_stage",
        json!({"name":"sailor","paths":["idle.png"]}),
        true,
    );
    let small_source = small["source"].as_str().unwrap();
    let small_preview = client.call(
        "sprite_import_edit",
        json!({"source":small_source,"expected_revision":"0","dry_run":true,
            "edit":{"op":"replace","definition":small["definition"]}}),
        true,
    )["preview"]
        .clone();
    assert_eq!(small_preview["pages"][0]["webgl2_fallback_exceeded"], false);
    assert_eq!(small_preview["warnings"], json!([]));
}

#[test]
fn unsaved_sprite_drafts_read_as_studio_reads_them_and_clear_on_persist() {
    let root = project();
    let mut client = Client::new(root.path(), true);
    let stage = client.call(
        "sprite_import_stage",
        json!({"name":"sailor","paths":["idle.png","step.png"]}),
        true,
    );
    let source = stage["source"].as_str().unwrap().to_owned();
    // A staged source is unsaved work until it is persisted.
    let drafts = client.call("unsaved_drafts", json!({}), true)["drafts"].clone();
    assert_eq!(drafts.as_array().unwrap().len(), 1);
    assert_eq!(drafts[0]["kind"], "sprite");
    assert_eq!(drafts[0]["source"], source.as_str());
    assert_eq!(drafts[0]["settings"], stage["definition"]);

    let mut def = stage["definition"].clone();
    def["clips"] = json!([{"id":"walk","name":"Walk east","frames":[{"frame":"image_1","duration_ms":250},{"frame":"image_0"}]}]);
    let edit = |preview| json!({"source":source,"expected_revision":"0","dry_run":preview,"edit":{"op":"replace","definition":def}});
    client.call("sprite_import_edit", edit(true), true);
    assert_eq!(
        client.call("unsaved_drafts", json!({}), true)["drafts"][0]["settings"],
        stage["definition"],
        "a dry run changes nothing"
    );
    client.call("sprite_import_edit", edit(false), true);
    let drafts = client.call("unsaved_drafts", json!({}), true)["drafts"].clone();
    assert_eq!(drafts[0]["revision"], "1");
    assert_eq!(drafts[0]["unapplied"], false);
    assert_eq!(drafts[0]["settings"]["clips"][0]["id"], "walk");

    // Studio's state, given the same source and edit, reads the same draft.
    let mut studio = engine_editor::StudioState::new_with_sample();
    let doc = SpriteDocument::stage_project_files(
        root.path(),
        "sailor",
        &["idle.png".into(), "step.png".into()],
    )
    .unwrap();
    studio
        .sprite_drafts
        .insert(root.path(), doc)
        .edit_at(
            0,
            Edit::Replace {
                definition: def.clone(),
            },
            false,
            None,
        )
        .unwrap();
    assert_eq!(drafts, json!(studio.unsaved_drafts()));
    assert!(studio.has_any_unsaved_changes());

    let history =
        |rev: &str, op: &str| json!({"source":source,"expected_revision":rev,"operation":op});
    client.call("sprite_import_history", history("1", "persist"), true);
    assert_eq!(
        client.call("unsaved_drafts", json!({}), true)["drafts"],
        json!([])
    );
    client.call("sprite_import_history", history("1", "undo"), true);
    assert_eq!(
        client.call("unsaved_drafts", json!({}), true)["drafts"][0]["revision"],
        "2"
    );
}

#[test]
fn attached_sprite_history_preserves_pending_import_in_both_directions() {
    use super::studio_hosts::{agent, studio_sharing_meadowbrook};
    let (_project, _sessions, root, mut studio, client) = studio_sharing_meadowbrook();
    fs::write(root.join("idle.png"), PNG).unwrap();
    let (client, staged) = agent(&mut studio, client, |c| {
        c.call(
            "sprite_import_stage",
            json!({"name": "sailor", "paths": ["idle.png"]}),
            true,
        )
    });
    let source = staged["source"].as_str().unwrap();
    let draft = studio.sprite_drafts.get_mut(&root, source).unwrap();
    for name in ["Walking", "Sailing"] {
        draft.definition_mut()["name"] = json!(name);
        draft.apply(false).unwrap();
    }
    draft.undo_redo(false).unwrap();
    let rev = draft.document().revision().to_string();
    let before = draft.document().inspect();
    draft.definition_mut()["name"] = json!("Swimming");
    let pending = draft.definition().clone();
    let args = |op: &str| json!({"source": source, "expected_revision": rev, "operation": op});
    let (client, ()) = agent(&mut studio, client, |c| {
        for op in ["undo", "redo"] {
            let result = c.call("sprite_import_history", args(op), false);
            assert_eq!(result["code"], "unapplied_edits", "{result}");
            assert_eq!(result["path"], source);
        }
    });
    let draft = studio.sprite_drafts.get_mut(&root, source).unwrap();
    assert_eq!(draft.document().inspect(), before);
    assert_eq!(draft.definition(), &pending);
    draft.reload().unwrap();
    agent(&mut studio, client, |c| {
        c.call("sprite_import_history", args("redo"), true);
    });
}
