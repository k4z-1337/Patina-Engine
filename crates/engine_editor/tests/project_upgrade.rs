//! Studio and project upgrades: a sample project Studio makes is current, and a project a
//! newer Patina wrote is refused before anything opens.
#![cfg(not(target_family = "wasm"))]

use engine_editor::StudioState;
use engine_sprite::upgrade::project_registry;
use engine_upgrade::{PlanStatus, fs};

#[test]
fn a_sample_project_studio_makes_needs_no_upgrade() {
    let outer = tempfile::tempdir().unwrap();
    let proj = outer.path().join("proj");
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&proj).unwrap();
    assert_eq!(
        std::fs::read_to_string(proj.join("patina.project.json")).unwrap(),
        engine_scene::project::sample_manifest_text()
    );
    let plan = fs::inspect(&proj, &project_registry().unwrap())
        .unwrap()
        .plan;
    assert_eq!(plan.status, PlanStatus::Current, "{}", plan.to_text());
    assert!(studio.scene_path.ends_with("scenes/meadowbrook.scene.json"));
}

#[test]
fn studio_refuses_a_project_a_newer_patina_wrote_and_keeps_the_open_one() {
    let outer = tempfile::tempdir().unwrap();
    let first = outer.path().join("first");
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&first).unwrap();
    let newer = outer.path().join("newer");
    std::fs::create_dir_all(newer.join("scenes")).unwrap();
    std::fs::copy(
        first.join("scenes/meadowbrook.scene.json"),
        newer.join("scenes/meadowbrook.scene.json"),
    )
    .unwrap();
    let manifest = r#"{"format_version": 7, "default_scene": "scenes/meadowbrook.scene.json"}"#;
    std::fs::write(newer.join("patina.project.json"), manifest).unwrap();
    let err = studio
        .open_project_directory(&newer)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("made by a newer Patina (project format 7"),
        "{err}"
    );
    assert_eq!(studio.files.project_root.as_deref(), Some(first.as_path()));
    assert_eq!(
        std::fs::read_to_string(newer.join("patina.project.json")).unwrap(),
        manifest
    );
}
