//! Upgrading real Preview 1 projects (`testdata/upgrade/preview1`) and synthetic older and newer
//! files with the formats `engine_scene` registers.
#![cfg(not(target_family = "wasm"))]

use engine_scene::{
    ComponentRegistry, PREFAB_SCHEMA_VERSION, PrefabRegistry, SCENE_SCHEMA_VERSION, SceneDocument,
    preview::{ProblemSeverity, validate_scene},
    project::{self, EmptyProject, ProjectDraft},
    starter::register_starter_pack,
    upgrade::project_registry,
};
use engine_upgrade::{FileStatus, PlanStatus, fs};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/upgrade/preview1")
        .join(name)
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dest = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &dest);
        } else {
            std::fs::copy(entry.path(), dest).unwrap();
        }
    }
}

fn project_copy(name: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&fixture(name), dir.path());
    dir
}

fn json_at(root: &Path, rel: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root.join(rel)).unwrap()).unwrap()
}

fn errors_in(doc: &SceneDocument) -> Vec<String> {
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::default();
    register_starter_pack(&mut registry, &mut prefabs);
    validate_scene(doc, &registry, &prefabs, &[])
        .into_iter()
        .filter(|p| p.severity == ProblemSeverity::Error)
        // `patina.behavior` is registered by the script host (`engine_script`), which Studio and
        // MCP add; their own tests validate the upgraded project with it.
        .filter(|p| {
            !p.message
                .contains("unregistered component `patina.behavior`")
        })
        .map(|p| p.message)
        .collect()
}

#[test]
fn manifest_and_explicit_scene_open_require_recovery_of_a_partial_generation() {
    let dir = project_copy("meadowbrook");
    let root = dir.path();
    let registry = project_registry().unwrap();
    let plan = fs::inspect(root, &registry).unwrap().plan;
    fs::apply_with_fault(
        root,
        &registry,
        &plan.plan_id,
        "test",
        fs::Fault::StopAfterRenames(1),
    )
    .unwrap();

    for err in [
        project::read_manifest_value(root).unwrap_err(),
        project::manifest_scene(root).unwrap_err(),
    ] {
        let issue = err
            .get_ref()
            .unwrap()
            .downcast_ref::<fs::UpgradeError>()
            .unwrap();
        assert_eq!(issue.code, "upgrade.interrupted");
    }
    assert!(project::refuse_newer_project(root).is_err());
    let id = fs::inspect(root, &registry).unwrap().interrupted[0].id;
    fs::restore(root, id, "test").unwrap();
    assert_eq!(project::manifest_scene(root).unwrap(), None);
    assert_eq!(
        fs::inspect(root, &registry).unwrap().plan.plan_id,
        plan.plan_id
    );
}

#[test]
fn the_preview_1_meadowbrook_project_upgrades_and_opens_by_its_manifest() {
    let dir = project_copy("meadowbrook");
    let root = dir.path();
    let scene_before = std::fs::read(root.join("scenes/meadowbrook.scene.json")).unwrap();
    let registry = project_registry().unwrap();
    assert_eq!(
        project::manifest_scene(root).unwrap(),
        None,
        "a Preview 1 project has no manifest, so a host cannot find its map without being told"
    );

    let plan = fs::inspect(root, &registry).unwrap().plan;
    assert_eq!(plan.status, PlanStatus::Ready);
    let manifest = &plan.files[0];
    assert_eq!(manifest.path, "patina.project.json");
    assert_eq!(
        (manifest.found, manifest.status, manifest.creates),
        (None, FileStatus::Upgrade, true)
    );
    let changes = &manifest.steps[0].changes;
    assert!(
        changes
            .iter()
            .any(|c| c.contains("Created patina.project.json")),
        "{changes:?}"
    );
    assert!(
        changes
            .iter()
            .any(|c| c.contains("scenes/meadowbrook.scene.json")),
        "{changes:?}"
    );
    let scene = &plan.files[1];
    assert_eq!(scene.path, "scenes/meadowbrook.scene.json");
    assert_eq!((scene.found, scene.status), (Some(1), FileStatus::Upgrade));
    assert_eq!(scene.steps.len(), 3);
    assert_eq!((scene.steps[0].from, scene.steps[0].to), (1, 2));
    assert_eq!((scene.steps[1].from, scene.steps[1].to), (2, 3));
    assert_eq!((scene.steps[2].from, scene.steps[2].to), (3, 4));
    assert!(
        scene.steps[0].changes.is_empty(),
        "Preview 1 had no tile filters"
    );
    assert_eq!(plan.files.len(), 2, "scripts have no version to upgrade");

    fs::apply(root, &registry, &plan.plan_id, "test").unwrap();
    assert_eq!(
        json_at(root, "patina.project.json"),
        json!({"default_scene":"scenes/meadowbrook.scene.json","format_version":1,"include_sample_assets":true})
    );
    assert_eq!(
        std::fs::read(root.join(".patina-upgrade/1/before/scenes/meadowbrook.scene.json")).unwrap(),
        scene_before,
        "the Preview 1 map is backed up byte for byte"
    );
    assert_eq!(
        json_at(root, "scenes/meadowbrook.scene.json")["schema_version"],
        SCENE_SCHEMA_VERSION
    );
    assert_eq!(
        project::manifest_scene(root).unwrap(),
        Some(PathBuf::from("scenes/meadowbrook.scene.json"))
    );
    assert!(
        project::include_sample_assets(root),
        "the sample catalog Preview showed is kept"
    );
    let doc =
        engine_scene::document::load_map(&root.join("scenes/meadowbrook.scene.json")).unwrap();
    assert_eq!(errors_in(&doc), Vec::<String>::new());

    let rerun = fs::inspect(root, &registry).unwrap().plan;
    assert_eq!(
        rerun.status,
        PlanStatus::Current,
        "upgrading again does nothing"
    );
    assert_eq!(
        fs::apply(root, &registry, &rerun.plan_id, "test")
            .unwrap_err()
            .code,
        "upgrade.nothing_to_do"
    );
}

#[test]
fn a_preview_era_manifest_keeps_its_keys_and_gains_a_version_and_default_map() {
    let dir = project_copy("floodgate");
    let root = dir.path();
    let before = json_at(root, "patina.project.json");
    let registry = project_registry().unwrap();
    assert!(
        project::manifest_scene(root)
            .unwrap_err()
            .to_string()
            .contains("no default_scene"),
        "before the upgrade the manifest names no map"
    );
    let plan = fs::inspect(root, &registry).unwrap().plan;
    let manifest = &plan.files[1];
    assert_eq!(manifest.path, "patina.project.json");
    assert_eq!((manifest.found, manifest.creates), (Some(0), false));
    fs::apply(root, &registry, &plan.plan_id, "test").unwrap();
    let after = json_at(root, "patina.project.json");
    assert_eq!(after["name"], before["name"]);
    assert_eq!(
        after["triggers"], before["triggers"],
        "script triggers are kept exactly"
    );
    assert_eq!(after["format_version"], json!(1));
    assert_eq!(after["include_sample_assets"], json!(true));
    assert_eq!(after["default_scene"], json!("Maps/gatehouse.scene.json"));
    assert_eq!(
        project::manifest_scene(root).unwrap(),
        Some(PathBuf::from("Maps/gatehouse.scene.json"))
    );
    engine_scene::document::load_map(&root.join("Maps/gatehouse.scene.json")).unwrap();
    assert_eq!(
        std::fs::read(root.join(".patina-upgrade/1/before/patina.project.json")).unwrap(),
        std::fs::read(fixture("floodgate").join("patina.project.json")).unwrap(),
        "the original manifest is backed up byte for byte"
    );
}

#[test]
fn an_old_map_and_prefab_upgrade_while_current_files_stay() {
    let dir = project_copy("meadowbrook");
    let root = dir.path();
    let mut old_map = json_at(root, "scenes/meadowbrook.scene.json");
    let current = root.join("scenes/meadowbrook.scene.json");
    let current_map = SceneDocument::load_from_path(&current)
        .unwrap()
        .to_json_pretty()
        .unwrap();
    std::fs::write(&current, &current_map).unwrap();
    old_map["schema_version"] = json!(0);
    old_map["from_a_future_tool"] = json!({"kept": [1, 2]});
    std::fs::write(root.join("scenes/old.scene.json"), old_map.to_string()).unwrap();
    std::fs::create_dir_all(root.join("Prefabs")).unwrap();
    let prefab = json!({"schema_version": 0, "prefab_id": "prop.lamp", "display_name": "Lamp", "category": "Props", "components": {}});
    std::fs::write(root.join("Prefabs/lamp.prefab.json"), prefab.to_string()).unwrap();
    let registry = project_registry().unwrap();
    let plan = fs::inspect(root, &registry).unwrap().plan;
    let status = |p: &str| {
        plan.files
            .iter()
            .find(|f| f.path == p)
            .map(|f| (f.found, f.status))
    };
    assert_eq!(
        status("scenes/old.scene.json"),
        Some((Some(0), FileStatus::Upgrade))
    );
    assert_eq!(
        status("Prefabs/lamp.prefab.json"),
        Some((Some(0), FileStatus::Upgrade))
    );
    assert_eq!(
        status("scenes/meadowbrook.scene.json"),
        Some((Some(SCENE_SCHEMA_VERSION), FileStatus::Current))
    );
    let manifest = plan
        .files
        .iter()
        .find(|f| f.path == "patina.project.json")
        .unwrap();
    assert!(
        manifest.warnings.iter().any(|w| w.contains("2 maps")),
        "{:?}",
        manifest.warnings
    );
    fs::apply(root, &registry, &plan.plan_id, "test").unwrap();
    let map = json_at(root, "scenes/old.scene.json");
    assert_eq!(std::fs::read_to_string(current).unwrap(), current_map);
    assert_eq!(map["schema_version"], SCENE_SCHEMA_VERSION);
    assert_eq!(
        map["from_a_future_tool"],
        json!({"kept": [1, 2]}),
        "unknown keys are kept"
    );
    assert_eq!(
        json_at(root, "Prefabs/lamp.prefab.json")["schema_version"],
        PREFAB_SCHEMA_VERSION
    );
    assert_eq!(
        json_at(root, "patina.project.json")["default_scene"],
        json!("scenes/meadowbrook.scene.json")
    );
}

#[test]
fn a_project_from_a_newer_patina_is_refused_and_left_alone() {
    let dir = project_copy("meadowbrook");
    let root = dir.path();
    let manifest = json!({"format_version": 2, "default_scene": "scenes/meadowbrook.scene.json"});
    std::fs::write(root.join("patina.project.json"), manifest.to_string()).unwrap();
    let err = project::manifest_scene(root).unwrap_err().to_string();
    assert!(
        err.contains("newer Patina") && err.contains("project format 2"),
        "{err}"
    );
    let mut future_map = json_at(root, "scenes/meadowbrook.scene.json");
    future_map["schema_version"] = json!(SCENE_SCHEMA_VERSION + 1);
    std::fs::write(root.join("scenes/next.scene.json"), future_map.to_string()).unwrap();
    let registry = project_registry().unwrap();
    let plan = fs::inspect(root, &registry).unwrap().plan;
    assert_eq!(plan.status, PlanStatus::Blocked);
    let futures: Vec<&str> = plan
        .files
        .iter()
        .filter(|f| f.status == FileStatus::Future)
        .map(|f| f.path.as_str())
        .collect();
    assert_eq!(futures, ["patina.project.json", "scenes/next.scene.json"]);
    assert_eq!(
        fs::apply(root, &registry, &plan.plan_id, "test")
            .unwrap_err()
            .code,
        "upgrade.blocked"
    );
    assert_eq!(json_at(root, "patina.project.json"), manifest);
}

fn fresh_project_draft() -> ProjectDraft {
    let mut draft = ProjectDraft::default();
    draft
        .create(
            0,
            EmptyProject {
                name: "Fresh".into(),
                tile_size: 16,
                start: Default::default(),
            },
            false,
            "test",
        )
        .unwrap();
    draft
}

fn fresh_manifest_bytes() -> Vec<u8> {
    serde_json::to_vec_pretty(&json!({
        "name": "Fresh",
        "format_version": 1,
        "default_scene": "scenes/main.scene.json",
        "include_sample_assets": false,
    }))
    .unwrap()
}

#[test]
fn a_new_project_is_already_current() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fresh_project_draft().persist(1, root).unwrap();
    assert_eq!(
        std::fs::read(root.join("patina.project.json")).unwrap(),
        fresh_manifest_bytes()
    );
    assert_eq!(
        std::fs::read(root.join("scenes/main.scene.json")).unwrap(),
        SceneDocument::new_template("Main", 16)
            .to_json_pretty()
            .unwrap()
            .as_bytes()
    );
    // Include any hidden staging artifacts skipped by the upgrade scanner.
    assert_eq!(std::fs::read_dir(root).unwrap().count(), 2);
    assert_eq!(std::fs::read_dir(root.join("scenes")).unwrap().count(), 1);
    let plan = fs::inspect(dir.path(), &project_registry().unwrap())
        .unwrap()
        .plan;
    assert_eq!(plan.status, PlanStatus::Current);
    assert_eq!(plan.files.len(), 2);
}

#[test]
fn new_project_publication_preserves_a_manifest_created_after_preflight() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let draft = fresh_project_draft();
    project::check_destination(root).unwrap();
    let manifest = root.join(project::MANIFEST);
    let rival = project::sample_manifest_text();
    fs::publish_new_file(&manifest, rival.as_bytes()).unwrap();

    // Exercise the final publication independently of the command's earlier
    // empty-directory check, then verify a command retry also leaves it alone.
    let failure = fs::publish_new_file(&manifest, &fresh_manifest_bytes()).unwrap_err();
    assert_eq!(failure.error.kind(), std::io::ErrorKind::AlreadyExists);
    assert!(!failure.incomplete);
    assert!(draft.persist(1, root).is_err());
    assert_eq!(std::fs::read(manifest).unwrap(), rival.as_bytes());
    assert_eq!(std::fs::read_dir(root).unwrap().count(), 1);
}

#[test]
fn the_shipped_meadowbrook_template_is_current() {
    let template = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/distribution/templates/Meadowbrook");
    assert_eq!(
        std::fs::read_to_string(template.join("patina.project.json")).unwrap(),
        project::sample_manifest_text(),
        "the template carries the manifest a new sample project gets"
    );
    let dir = tempfile::tempdir().unwrap();
    copy_dir(&template, dir.path());
    let plan = fs::inspect(dir.path(), &project_registry().unwrap())
        .unwrap()
        .plan;
    assert_eq!(plan.status, PlanStatus::Current, "{}", plan.to_text());
    let up = project_copy("meadowbrook");
    let reg = project_registry().unwrap();
    let preview = fs::inspect(up.path(), &reg).unwrap().plan;
    let map = "scenes/meadowbrook.scene.json";
    let shipped = std::fs::read(template.join(map)).unwrap();
    assert_eq!(preview.output_bytes(map), Some(shipped.as_slice()));
    fs::apply(up.path(), &reg, &preview.plan_id, "test").unwrap();
    assert_eq!(std::fs::read(up.path().join(map)).unwrap(), shipped);
    assert_eq!(
        project::sample_manifest_text(),
        std::fs::read_to_string(up.path().join("patina.project.json")).unwrap(),
        "upgrading Preview 1's Meadowbrook gives the same manifest"
    );
}

#[test]
fn the_shipped_firefly_template_is_preview_2s_upgraded() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let template = root.join("tools/distribution/templates/FireflyCrossing");
    let reg = project_registry().unwrap();
    let plan = fs::inspect(&template, &reg).unwrap().plan;
    assert_eq!(plan.status, PlanStatus::Current, "{}", plan.to_text());
    let old = fs::inspect(
        &root.join("testdata/upgrade/preview2/FireflyCrossing"),
        &reg,
    )
    .unwrap()
    .plan;
    let map = "scenes/main.scene.json";
    assert_eq!(
        old.output_bytes(map),
        Some(std::fs::read(template.join(map)).unwrap().as_slice())
    );
}

#[test]
fn opening_refuses_a_newer_projects_manifest_but_not_older_ones() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    assert!(
        project::refuse_newer_project(root).is_ok(),
        "no manifest: nothing to refuse"
    );
    for (manifest, refused) in [
        ("{}", false),
        (r#"{"format_version": 0}"#, false),
        (r#"{"format_version": 1}"#, false),
        (r#"{"format_version": 2}"#, true),
        (r#"{"format_version": 18446744073709551616}"#, true),
        (r#"{"format_version": "1"}"#, true),
        (r#"{"format_version": -1}"#, true),
    ] {
        std::fs::write(root.join("patina.project.json"), manifest).unwrap();
        assert_eq!(
            project::refuse_newer_project(root).is_err(),
            refused,
            "{manifest}"
        );
    }
}
