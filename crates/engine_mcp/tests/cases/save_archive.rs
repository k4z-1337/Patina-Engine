use super::*;
use engine_save::SaveArchive;
#[test]
fn actual_stdio_validates_imports_previews_and_undoes_a_progress_archive() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let original = include_bytes!("../../../engine_save/tests/fixtures/town-v1.sav");
    fs::write(root.join("open.sav"), original).unwrap();
    fs::write(root.join("invalid.sav"), b"damaged").unwrap();
    let mut imported = SaveArchive::decode(original).unwrap();
    imported.world.ticks += 30;
    fs::write(root.join("import.sav"), imported.encode().unwrap()).unwrap();
    let mut other = imported.clone();
    other.header.game_id = "other".into();
    fs::write(root.join("other.sav"), other.encode().unwrap()).unwrap();
    initial()
        .save_to_path(&root.join("map.scene.json"))
        .unwrap();
    let mut command = command(root, "map.scene.json", true);
    command.args(["--save-archive", "open.sav"]);
    let mut c = Client::launch(command);
    assert!(
        c.rpc("tools/list", json!({}))
            .to_string()
            .contains("save_archive_edit")
    );
    let original_digest =
        c.call("save_archive_read", json!({}), true)["archive"]["state_digest"].clone();
    let mut args = json!({"expected_revision":"0","label":"Use town save","dry_run":true,"edits":[{"op":"save.label.set","value":"ignored"},{"op":"save.import","file":"invalid.sav"}]});
    c.call("save_archive_edit", args.clone(), false);
    // A standalone archive import has no primary or backup generation.
    args["edits"][1]["file"] = json!("other.sav");
    let error = c.call("save_archive_edit", args.clone(), false);
    assert_eq!(error["code"], "archive_error");
    assert_eq!(error["message"], "expected game town.demo, found other");
    assert_eq!(
        c.call("save_archive_read", json!({}), true)["revision"],
        "0"
    );
    args["edits"][1]["file"] = json!("import.sav");
    args["edits"]
        .as_array_mut()
        .unwrap()
        .push(json!({"op":"save.label.set","value":"Imported"}));
    let plan = c.call("save_archive_edit", args.clone(), true);
    assert_eq!(plan["archive"]["label"], "Imported");
    assert_ne!(plan["archive"]["state_digest"], original_digest);
    assert_eq!(
        c.call("save_archive_read", json!({}), true)["archive"]["label"],
        "North gate"
    );
    args["dry_run"] = json!(false);
    assert_eq!(
        c.call("save_archive_edit", args.clone(), true)["revision"],
        "1"
    );
    assert_eq!(
        c.call("save_archive_edit", args, false)["code"],
        "revision_conflict"
    );
    c.call("save_archive_undo", revision(1), true);
    assert_eq!(
        c.call("save_archive_read", json!({}), true)["archive"]["state_digest"],
        original_digest
    );
    c.call("save_archive_redo", revision(2), true);
    c.call("save_archive_persist", revision(3), true);
    let persisted = SaveArchive::decode(&fs::read(root.join("open.sav")).unwrap()).unwrap();
    assert_eq!(persisted.world, imported.world);
    assert_eq!(persisted.header.label, "Imported");
    assert_eq!(fs::read(root.join("open.sav.bak")).unwrap(), original);
}
