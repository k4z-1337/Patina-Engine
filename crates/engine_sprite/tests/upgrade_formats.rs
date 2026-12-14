//! The sprite formats in the shared project upgrade registry: current files plan nothing,
//! newer ones block the upgrade and are left untouched, and the real recipe in testdata reads
//! as current.
#![cfg(all(feature = "import-authoring", not(target_family = "wasm")))]

use engine_upgrade::{FileStatus, PlanStatus, fs};
use std::{fs as stdfs, path::Path};

const RECIPE: &str = r#"{"version": 1, "id": "hero", "name": "Hero",
  "sources": [{"id": "art", "path": "hero.png"}], "layout": {"kind": "images"}}"#;
const SIDECAR: &str = r#"{"version": 1, "units": "world_px", "objects": {}}"#;

fn project(files: &[(&str, &str)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    stdfs::write(
        dir.path().join("patina.project.json"),
        engine_scene::project::sample_manifest_text(),
    )
    .unwrap();
    for (path, text) in files {
        let p = dir.path().join(path);
        stdfs::create_dir_all(p.parent().unwrap()).unwrap();
        stdfs::write(p, text).unwrap();
    }
    dir
}

fn inspect(root: &Path) -> fs::Inspection {
    let registry = engine_sprite::upgrade::project_registry().unwrap();
    fs::inspect(root, &registry).unwrap()
}

fn status_of<'a>(i: &'a fs::Inspection, path: &str) -> &'a engine_upgrade::FileReport {
    i.plan
        .files
        .iter()
        .find(|f| f.path == path)
        .unwrap_or_else(|| panic!("{path} not planned: {:?}", i.plan.files))
}

#[test]
fn the_shared_registry_knows_every_project_format_once() {
    let registry = engine_sprite::upgrade::project_registry().unwrap();
    let ids: Vec<&str> = registry.formats().iter().map(|f| f.id).collect();
    for id in [
        "patina.project",
        "patina.scene",
        "patina.prefab",
        "patina.sprite_recipe",
        "patina.sprite_import_settings",
        "patina.lighting_sidecar",
    ] {
        assert_eq!(ids.iter().filter(|i| **i == id).count(), 1, "{id} in {ids:?}");
    }
}

#[test]
fn current_sprite_files_plan_nothing() {
    let dir = project(&[
        ("sprites/hero/hero.sprite.json", RECIPE),
        ("sprites/knight.aseprite.import.json", "{}"),
        ("sprites/bat.ase.import.json", r#"{"schema_version": 1}"#),
        ("sprites/kit.lighting.json", SIDECAR),
        ("sprites/lamp.proxy.json", SIDECAR),
    ]);
    let i = inspect(dir.path());
    assert_eq!(i.plan.status, PlanStatus::Current, "{}", i.plan.to_text());
    for (path, format) in [
        ("sprites/hero/hero.sprite.json", "patina.sprite_recipe"),
        ("sprites/knight.aseprite.import.json", "patina.sprite_import_settings"),
        ("sprites/bat.ase.import.json", "patina.sprite_import_settings"),
        ("sprites/kit.lighting.json", "patina.lighting_sidecar"),
        ("sprites/lamp.proxy.json", "patina.lighting_sidecar"),
    ] {
        let f = status_of(&i, path);
        assert_eq!((f.format, f.status), (format, FileStatus::Current), "{path}");
        assert_eq!(f.found, Some(1), "{path}");
    }
}

#[test]
fn newer_or_unversioned_sprite_files_block_and_are_left_untouched() {
    let newer_recipe = RECIPE.replace(r#""version": 1"#, r#""version": 2"#);
    let newer_sidecar = SIDECAR.replace(r#""version": 1"#, r#""version": 7"#);
    let unversioned = RECIPE.replace(r#""version": 1, "#, "");
    let files = [
        ("sprites/new.sprite.json", newer_recipe.as_str()),
        ("sprites/new.aseprite.import.json", r#"{"schema_version": 2}"#),
        ("sprites/new.lighting.json", newer_sidecar.as_str()),
        ("sprites/old.sprite.json", unversioned.as_str()),
    ];
    let dir = project(&files);
    let i = inspect(dir.path());
    assert_eq!(i.plan.status, PlanStatus::Blocked);
    for (path, found) in [
        ("sprites/new.sprite.json", 2),
        ("sprites/new.aseprite.import.json", 2),
        ("sprites/new.lighting.json", 7),
    ] {
        let f = status_of(&i, path);
        assert_eq!((f.status, f.found), (FileStatus::Future, Some(found)), "{path}");
        assert_eq!(f.issue.as_ref().unwrap().code, "upgrade.future_version", "{path}");
    }
    let f = status_of(&i, "sprites/old.sprite.json");
    assert!(f.status.blocks(), "{:?}", f.status);
    assert_eq!(f.issue.as_ref().unwrap().code, "upgrade.bad_version");
    let refused = fs::apply(
        dir.path(),
        &engine_sprite::upgrade::project_registry().unwrap(),
        &i.plan.plan_id,
        "test",
    )
    .unwrap_err();
    assert_eq!(refused.code, "upgrade.blocked");
    for (path, text) in files {
        assert_eq!(stdfs::read_to_string(dir.path().join(path)).unwrap(), text);
    }
}

/// The real recipe kept in testdata reads as a current sprite recipe.
#[test]
fn the_real_courier_recipe_is_current() {
    let real = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/animator/courier.sprite.json");
    let text = stdfs::read_to_string(real).unwrap();
    let dir = project(&[("sprites/courier.sprite.json", &text)]);
    let i = inspect(dir.path());
    let f = status_of(&i, "sprites/courier.sprite.json");
    assert_eq!((f.status, f.found), (FileStatus::Current, Some(1)));
    engine_sprite_import::Recipe::from_json(text.as_bytes()).unwrap();
}

/// A folder of sprite files alone is not a project: nothing is offered and no manifest is
/// planned. Sprite files in source-art folders are read, and an Aseprite sheet export named
/// like a recipe is left alone.
#[test]
fn sprite_files_alone_are_not_a_project_and_art_folders_are_read() {
    let dir = tempfile::tempdir().unwrap();
    for (path, text) in [
        ("hero.sprite.json", RECIPE),
        ("kit.lighting.json", SIDECAR),
    ] {
        stdfs::write(dir.path().join(path), text).unwrap();
    }
    let i = inspect(dir.path());
    assert_eq!(i.plan.status, PlanStatus::Current, "{}", i.plan.to_text());
    assert!(i.plan.files.iter().all(|f| f.path != "patina.project.json"));

    let newer = RECIPE.replace(r#""version": 1"#, r#""version": 2"#);
    let sheet = r#"{"frames": {"hero 0.aseprite": {}}, "meta": {"version": "1.3", "app": "aseprite"}}"#;
    let dir = project(&[
        ("art/wall.sprite.json", newer.as_str()),
        ("art/hero.aseprite.import.json", r#"{"schema_version": 2}"#),
        ("sprites/hero.sprite/hero.sprite.json", sheet),
    ]);
    let i = inspect(dir.path());
    assert_eq!(status_of(&i, "art/wall.sprite.json").status, FileStatus::Future);
    assert_eq!(status_of(&i, "art/hero.aseprite.import.json").status, FileStatus::Future);
    assert!(
        i.plan.files.iter().all(|f| !f.path.starts_with("sprites/hero.sprite/")),
        "an Aseprite sheet is not a recipe"
    );
}
