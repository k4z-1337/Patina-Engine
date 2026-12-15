//! Studio's file operations stay inside the open project. A name typed into Studio, a script
//! path written into a scene, or a tileset path must never create, overwrite, move, delete or
//! show a file outside the project folder.
#![cfg(not(target_family = "wasm"))]

use engine_editor::StudioState;
use std::fs;
use std::path::{Path, PathBuf};

fn open_sample(outer: &Path) -> (StudioState, PathBuf) {
    let proj = outer.join("proj");
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&proj).unwrap();
    (studio, proj)
}

fn outside_files(outer: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(outer)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n != "proj")
        .collect();
    names.sort();
    names
}

#[test]
fn creating_a_script_stays_inside_the_project() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, proj) = open_sample(outer.path());
    let abs = outer.path().join("abs_escape");
    for bad in [
        "../escape",
        "behaviors/../../escape",
        abs.to_str().unwrap(),
        "behaviors//x",
    ] {
        let err = studio.create_project_script(bad).unwrap_err();
        assert!(err.to_string().contains("rel_path"), "{bad}: {err}");
    }
    assert!(outside_files(outer.path()).is_empty());
    // Ordinary names still work, and Undo removes the file.
    let made = studio.create_project_script("quests/fetch").unwrap();
    assert_eq!(made, "quests/fetch.pscript");
    assert!(proj.join("quests/fetch.pscript").is_file());
    studio.undo_file_operation().unwrap();
    assert!(!proj.join("quests/fetch.pscript").exists());
}

#[test]
fn moving_or_renaming_cannot_take_a_file_out_of_the_project() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, proj) = open_sample(outer.path());
    let guide = "behaviors/guide.pscript";
    assert!(proj.join(guide).is_file());
    let abs = outer.path().join("hijack.pscript");
    assert!(studio.move_project_file(guide, "../outside").is_err());
    assert!(studio.move_project_file(guide, "behaviors/../..").is_err());
    assert!(
        studio
            .rename_or_move_project_file(guide, abs.to_str().unwrap())
            .is_err()
    );
    assert!(
        studio
            .rename_or_move_project_file(guide, "behaviors/../../b.pscript")
            .is_err()
    );
    assert!(proj.join(guide).is_file(), "the script never moved");
    assert!(outside_files(outer.path()).is_empty());
    // A move inside the project still works.
    let moved = studio.move_project_file(guide, "behaviors/north").unwrap();
    assert!(proj.join(&moved).is_file());
}

#[test]
fn a_scene_naming_a_script_outside_the_project_cannot_read_or_trash_it() {
    let outer = tempfile::tempdir().unwrap();
    let (_, proj) = open_sample(outer.path());
    let victim = outer.path().join("victim.pscript");
    fs::write(&victim, "KEEP\n").unwrap();
    let scene = proj.join("scenes/meadowbrook.scene.json");
    let text = fs::read_to_string(&scene).unwrap();
    assert!(text.contains("behaviors/guide.pscript"));
    fs::write(
        &scene,
        text.replace("behaviors/guide.pscript", "../victim.pscript"),
    )
    .unwrap();

    let mut studio = StudioState::new_with_sample();
    let _ = studio.open_project_directory(&proj);
    assert!(
        !studio
            .scripts
            .drafts
            .documents
            .contains_key("../victim.pscript"),
        "the outside file was not read"
    );
    assert!(studio.trash_project_file("../victim.pscript").is_err());
    let _ = studio.save_scene();
    assert_eq!(fs::read_to_string(&victim).unwrap(), "KEEP\n");
}

#[test]
fn saving_never_writes_a_script_outside_the_project() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, _proj) = open_sample(outer.path());
    let victim = outer.path().join("victim.pscript");
    fs::write(&victim, "KEEP\n").unwrap();
    studio.scripts.open_script("../victim.pscript", None);
    assert!(
        !studio
            .scripts
            .drafts
            .documents
            .contains_key("../victim.pscript")
    );
    let _ = studio.save_scene();
    assert_eq!(fs::read_to_string(&victim).unwrap(), "KEEP\n");
}

#[test]
fn a_behavior_asset_outside_the_project_is_refused_by_validation() {
    // The same check MCP's set_property and the Inspector go through.
    let registry = StudioState::new_with_sample().registry;
    let spec = registry
        .get("patina.behavior")
        .unwrap()
        .fields
        .iter()
        .find(|f| f.name == "asset")
        .unwrap();
    for bad in ["../victim.pscript", "/etc/passwd", "C:/x.pscript"] {
        assert!(
            spec.validate("patina.behavior", &serde_json::json!(bad))
                .is_err(),
            "{bad}"
        );
    }
    assert!(
        spec.validate(
            "patina.behavior",
            &serde_json::json!("behaviors/guide.pscript")
        )
        .is_ok()
    );
}

#[test]
fn tileset_paths_cannot_climb_out_of_the_project() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, _proj) = open_sample(outer.path());
    studio.new_blank_scene("Garden", 16);
    studio.active_layer = "Ground".into();
    studio.set_layer_tileset("../tiles/ground.png").unwrap();
    assert!(studio.set_layer_tileset("../../outside.png").is_err());
    assert!(
        studio
            .set_layer_tileset("../../../../tmp/secret.png")
            .is_err()
    );
}
