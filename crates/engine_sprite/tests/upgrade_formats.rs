//! The asset formats in the shared project upgrade registry (sprite recipes, import settings,
//! lighting sidecars, materials, audio loop sidecars): current files plan nothing, newer ones
//! block the upgrade and are left untouched, the real recipe in testdata reads as current, and
//! Preview 1 materials and an unversioned loop sidecar upgrade, keep every key, and restore.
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
        "patina.material",
        "patina.audio_loop_sidecar",
    ] {
        assert_eq!(
            ids.iter().filter(|i| **i == id).count(),
            1,
            "{id} in {ids:?}"
        );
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
        (
            "sprites/knight.aseprite.import.json",
            "patina.sprite_import_settings",
        ),
        (
            "sprites/bat.ase.import.json",
            "patina.sprite_import_settings",
        ),
        ("sprites/kit.lighting.json", "patina.lighting_sidecar"),
        ("sprites/lamp.proxy.json", "patina.lighting_sidecar"),
    ] {
        let f = status_of(&i, path);
        assert_eq!(
            (f.format, f.status),
            (format, FileStatus::Current),
            "{path}"
        );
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
        (
            "sprites/new.aseprite.import.json",
            r#"{"schema_version": 2}"#,
        ),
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
        assert_eq!(
            (f.status, f.found),
            (FileStatus::Future, Some(found)),
            "{path}"
        );
        assert_eq!(
            f.issue.as_ref().unwrap().code,
            "upgrade.future_version",
            "{path}"
        );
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
    let real =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/animator/courier.sprite.json");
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
    for (path, text) in [("hero.sprite.json", RECIPE), ("kit.lighting.json", SIDECAR)] {
        stdfs::write(dir.path().join(path), text).unwrap();
    }
    let i = inspect(dir.path());
    assert_eq!(i.plan.status, PlanStatus::Current, "{}", i.plan.to_text());
    assert!(i.plan.files.iter().all(|f| f.path != "patina.project.json"));

    let newer = RECIPE.replace(r#""version": 1"#, r#""version": 2"#);
    let sheet =
        r#"{"frames": {"hero 0.aseprite": {}}, "meta": {"version": "1.3", "app": "aseprite"}}"#;
    let dir = project(&[
        ("art/wall.sprite.json", newer.as_str()),
        ("art/hero.aseprite.import.json", r#"{"schema_version": 2}"#),
        ("sprites/hero.sprite/hero.sprite.json", sheet),
    ]);
    let i = inspect(dir.path());
    assert_eq!(
        status_of(&i, "art/wall.sprite.json").status,
        FileStatus::Future
    );
    assert_eq!(
        status_of(&i, "art/hero.aseprite.import.json").status,
        FileStatus::Future
    );
    assert!(
        i.plan
            .files
            .iter()
            .all(|f| !f.path.starts_with("sprites/hero.sprite/")),
        "an Aseprite sheet is not a recipe"
    );
}

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/upgrade");
const PREVIEW_MATERIALS: [&str; 3] = ["damage", "heat", "water"];
const SOUND_SIDECAR: &str = "sounds/bell.wav.meta.json";

fn fixture(path: &str) -> String {
    stdfs::read_to_string(Path::new(FIXTURES).join(path)).unwrap()
}

/// A current project holding Preview 1's three materials (with their hooks) and the
/// constructed Preview-era loop sidecar, each as its fixture has it.
fn older_assets_project() -> tempfile::TempDir {
    let mut files = Vec::new();
    for m in PREVIEW_MATERIALS {
        for ext in ["material.json", "wgsl"] {
            files.push((
                format!("materials/{m}.{ext}"),
                fixture(&format!("preview1/materials/{m}.{ext}")),
            ));
        }
    }
    files.push((
        SOUND_SIDECAR.to_owned(),
        fixture("constructed/sound-loop-v0/sounds/bell.wav.meta.json"),
    ));
    let refs: Vec<(&str, &str)> = files
        .iter()
        .map(|(p, t)| (p.as_str(), t.as_str()))
        .collect();
    project(&refs)
}

/// Preview 1 materials and an unversioned loop sidecar are planned from version 0, upgrade to
/// version 1 with every definition and key unchanged, plan nothing on a second look, and
/// restore byte for byte.
#[test]
fn older_materials_and_loop_sidecars_upgrade_keep_their_data_and_restore() {
    let dir = older_assets_project();
    let registry = engine_sprite::upgrade::project_registry().unwrap();
    let i = inspect(dir.path());
    assert_eq!(i.plan.status, PlanStatus::Ready, "{}", i.plan.to_text());
    let mut before = Vec::new();
    for m in PREVIEW_MATERIALS {
        let path = format!("materials/{m}.material.json");
        let f = status_of(&i, &path);
        assert_eq!(
            (f.format, f.status, f.found),
            ("patina.material", FileStatus::Upgrade, Some(0))
        );
        let text = fixture(&format!("preview1/materials/{m}.material.json"));
        let def = engine_material::MaterialDef::from_file_json(text.as_bytes()).unwrap();
        before.push((path, text, def));
    }
    let f = status_of(&i, SOUND_SIDECAR);
    assert_eq!(
        (f.format, f.status, f.found),
        ("patina.audio_loop_sidecar", FileStatus::Upgrade, Some(0))
    );
    let sidecar_before = fixture("constructed/sound-loop-v0/sounds/bell.wav.meta.json");
    let text = i.plan.to_text();
    assert!(text.contains("Record the material file version"), "{text}");
    assert!(
        text.contains("Record the audio loop sidecar version"),
        "{text}"
    );

    let receipt = fs::apply(dir.path(), &registry, &i.plan.plan_id, "test").unwrap();
    for (path, _, def) in &before {
        assert!(
            receipt.files.contains(path),
            "{path} in {:?}",
            receipt.files
        );
        let after = stdfs::read_to_string(dir.path().join(path)).unwrap();
        assert!(after.starts_with("{\n  \"version\": 1,"), "{after}");
        let read = engine_material::MaterialDef::from_file_json(after.as_bytes()).unwrap();
        assert_eq!(&read, def, "{path}");
        read.validate().unwrap();
        assert_eq!(
            after,
            def.file_json().unwrap(),
            "{path}: written as Studio saves it"
        );
    }
    let after: serde_json::Value =
        serde_json::from_str(&stdfs::read_to_string(dir.path().join(SOUND_SIDECAR)).unwrap())
            .unwrap();
    let mut expected: serde_json::Value = serde_json::from_str(&sidecar_before).unwrap();
    expected["version"] = 1.into();
    assert_eq!(after, expected, "every key kept, the version recorded");
    let meta: engine_assets::AudioLoopMeta = serde_json::from_value(after).unwrap();
    assert_eq!(
        (
            meta.version,
            meta.loop_start_samples,
            meta.loop_end_samples,
            meta.volume_db
        ),
        (1, Some(2000), Some(18000), Some(-3.0))
    );

    let again = inspect(dir.path());
    assert_eq!(
        again.plan.status,
        PlanStatus::Current,
        "{}",
        again.plan.to_text()
    );

    fs::restore(dir.path(), receipt.record, "test").unwrap();
    for (path, text, _) in &before {
        assert_eq!(&stdfs::read_to_string(dir.path().join(path)).unwrap(), text);
    }
    assert_eq!(
        stdfs::read_to_string(dir.path().join(SOUND_SIDECAR)).unwrap(),
        sidecar_before
    );
}

/// A material or loop sidecar from a newer Patina blocks the upgrade and is left untouched;
/// the material reader refuses it plainly.
#[test]
fn newer_materials_and_loop_sidecars_block_and_are_left_untouched() {
    let water =
        fixture("preview1/materials/water.material.json").replacen('{', "{\n  \"version\": 2,", 1);
    let sidecar = r#"{"version": 3, "loop_start_samples": 0, "loop_end_samples": 10}"#;
    let files = [
        ("materials/water.material.json", water.as_str()),
        (SOUND_SIDECAR, sidecar),
    ];
    let dir = project(&files);
    let i = inspect(dir.path());
    assert_eq!(i.plan.status, PlanStatus::Blocked);
    for (path, found) in [("materials/water.material.json", 2), (SOUND_SIDECAR, 3)] {
        let f = status_of(&i, path);
        assert_eq!(
            (f.status, f.found),
            (FileStatus::Future, Some(found)),
            "{path}"
        );
    }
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
    let err = engine_material::MaterialDef::from_file_json(water.as_bytes()).unwrap_err();
    assert!(
        err.contains("saved by a newer Patina (material version 2"),
        "{err}"
    );
}

/// Studio's loop tab and MCP's `sound_loop` read an unversioned sidecar, save the loop with the
/// version recorded and every other key kept, and refuse a newer sidecar without writing.
#[cfg(feature = "sound-loop")]
#[test]
fn the_loop_editor_reads_both_versions_and_refuses_newer() {
    use engine_sprite::project::sound_loop;
    let dir = older_assets_project();
    let samples = vec![0.1_f32; 20_000];
    stdfs::write(
        dir.path().join("sounds/bell.wav"),
        engine_audio::encode_wav(&samples, 1, 44_100),
    )
    .unwrap();
    let track = sound_loop::read(dir.path(), "sounds/bell.wav").unwrap();
    assert_eq!(track.range(), [2000, 18000]);
    let saved = sound_loop::save(
        dir.path(),
        "sounds/bell.wav",
        track.metadata.as_deref(),
        [100, 19_000],
    )
    .unwrap();
    let v: serde_json::Value = serde_json::from_str(&saved).unwrap();
    assert_eq!(v["version"], 1);
    assert_eq!(v["composer"], "Rowan Vale");
    assert_eq!(v["volume_db"], -3.0);
    assert_eq!(
        sound_loop::read(dir.path(), "sounds/bell.wav")
            .unwrap()
            .range(),
        [100, 19_000]
    );

    let newer = r#"{"version": 2, "loop_start_samples": 0, "loop_end_samples": 10}"#;
    stdfs::write(dir.path().join(SOUND_SIDECAR), newer).unwrap();
    let err = sound_loop::read(dir.path(), "sounds/bell.wav")
        .err()
        .unwrap();
    assert!(err.contains("saved by a newer Patina (version 2"), "{err}");
    let err = sound_loop::save(dir.path(), "sounds/bell.wav", Some(newer), [0, 5]).unwrap_err();
    assert!(err.contains("newer Patina"), "{err}");
    assert_eq!(
        stdfs::read_to_string(dir.path().join(SOUND_SIDECAR)).unwrap(),
        newer
    );
}
