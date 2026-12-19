//! Pre-v4 2D export goldens (3D-1 C4.0). The Preview 2 maps exported before the scene format
//! bump are pinned under `testdata/export_goldens/pre_v4`. The same version-3 fixtures must
//! export the same game bytes afterwards. Only `scene.schema_version` may differ, and only as
//! 3 in the golden against the current version in the export. The played lines are checked by
//! `tools/export_verify/pre_v4_goldens.py`; see that directory's SOURCE.md.
#![cfg(all(feature = "import-authoring", not(target_family = "wasm")))]

use engine_core::digest::sha256_hex;
use engine_scene::{ComponentRegistry, PrefabRegistry, SCENE_SCHEMA_VERSION, SceneDocument};
use engine_sprite::project::export::{ExportTarget, export_scene};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
};

const PRE_V4_SCHEMA: u64 = 3;

fn repo(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

/// A stand-in web player, so the payload is the same on every host.
fn web_stub(dir: &Path) -> PathBuf {
    for name in [
        "index.html",
        "authored_scene.js",
        "icon-192.png",
        "icon-512.png",
        "manifest.webmanifest",
    ] {
        fs::write(dir.join(name), name).unwrap();
    }
    fs::write(dir.join("authored_scene_bg.wasm"), b"\0asm\x01\0\0\0").unwrap();
    dir.to_owned()
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let dest = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &dest);
        } else {
            fs::copy(entry.path(), dest).unwrap();
        }
    }
}

fn tree(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    let mut entries: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap()).collect();
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        if entry.file_type().unwrap().is_dir() {
            out.extend(tree(&entry.path()));
        } else {
            out.push((entry.path(), fs::read(entry.path()).unwrap()));
        }
    }
    out
}

/// The JSON pointer of the first place `actual` differs from `golden`. Numbers compare by
/// kind as well as value, so `1` and `1.0` differ.
fn first_difference(golden: &Value, actual: &Value, pointer: &str) -> Option<String> {
    let here = || Some(if pointer.is_empty() { "/" } else { pointer }.to_owned());
    match (golden, actual) {
        (Value::Object(g), Value::Object(a)) => {
            let mut keys: Vec<&String> = g.keys().chain(a.keys()).collect();
            keys.sort();
            keys.dedup();
            keys.into_iter().find_map(|key| {
                let at = format!("{pointer}/{}", key.replace('~', "~0").replace('/', "~1"));
                match (g.get(key), a.get(key)) {
                    (Some(g), Some(a)) => first_difference(g, a, &at),
                    _ => Some(at),
                }
            })
        }
        (Value::Array(g), Value::Array(a)) => g
            .iter()
            .zip(a)
            .enumerate()
            .find_map(|(i, (g, a))| first_difference(g, a, &format!("{pointer}/{i}")))
            .or_else(|| {
                (g.len() != a.len()).then(|| format!("{pointer}/{}", g.len().min(a.len())))
            }),
        _ if golden == actual => None,
        _ => here(),
    }
}

/// Exports the Preview 2 fixture `name` with a web stub and compares the game's
/// `assets/scene.json` with its pre-v4 golden. `golden_sha` is the golden's SHA-256, equal to
/// the `storage_export.rs` pin when the goldens were made.
fn check(name: &str, golden_sha: &str) {
    let fixture = repo("testdata/upgrade/preview2").join(name);
    let golden_bytes = fs::read(
        repo("testdata/export_goldens/pre_v4")
            .join(name)
            .join("scene.json"),
    )
    .unwrap();
    assert_eq!(
        sha256_hex(&golden_bytes),
        golden_sha,
        "{name} golden changed"
    );
    let before = tree(&fixture);

    let copy = tempfile::tempdir().unwrap();
    let root = copy.path();
    copy_tree(&fixture, root);
    let project: Value =
        serde_json::from_slice(&fs::read(root.join("patina.project.json")).unwrap()).unwrap();
    let scene = project["default_scene"].as_str().unwrap();
    let folder = Path::new(scene).parent().and_then(Path::to_str);
    let doc = SceneDocument::load_from_path(&root.join(scene)).unwrap();
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    engine_script::register_authoring(&mut registry, &mut prefabs);
    let player = tempfile::tempdir().unwrap();
    let receipt = export_scene(
        root,
        folder,
        &doc,
        &registry,
        &prefabs,
        ExportTarget::Web,
        &web_stub(player.path()),
    )
    .unwrap();
    let exported = fs::read(
        root.join(receipt["directory"].as_str().unwrap())
            .join("assets/scene.json"),
    )
    .unwrap();

    let golden: Value = serde_json::from_slice(&golden_bytes).unwrap();
    let mut actual: Value = serde_json::from_slice(&exported).unwrap();
    assert_eq!(
        golden["scene"]["schema_version"], PRE_V4_SCHEMA,
        "{name} golden"
    );
    assert_eq!(
        actual["scene"]["schema_version"], SCENE_SCHEMA_VERSION,
        "{name} export"
    );
    actual["scene"]["schema_version"] = PRE_V4_SCHEMA.into();
    if let Some(at) = first_difference(&golden, &actual, "") {
        panic!(
            "{name}: scene.json differs from the pre-v4 golden at {at}: golden {} export {}",
            golden.pointer(&at).unwrap_or(&Value::Null),
            actual.pointer(&at).unwrap_or(&Value::Null)
        );
    }
    // The same values written as the export writes them: number text has not drifted.
    assert!(
        serde_json::to_vec(&actual).unwrap() == golden_bytes,
        "{name}: scene.json is the golden's values but not its bytes"
    );
    assert!(tree(&fixture) == before, "{name}: the fixture changed");
}

#[test]
fn meadowbrook_exports_as_its_pre_v4_golden() {
    check(
        "Meadowbrook",
        "06c1700d5c1760fc59c3cd0d0a686e591a99650498dbcf6511e40486f7d52c0f",
    );
}

#[test]
fn firefly_crossing_exports_as_its_pre_v4_golden() {
    check(
        "FireflyCrossing",
        "74a2ef5203b17674b4df28bf10c5180081a876d7b4fbd2b1334b7d6bd0f01135",
    );
}

#[test]
fn a_difference_is_reported_at_its_json_pointer() {
    let golden = serde_json::json!({"scene": {"a": [1, 2.5], "b/c": 1}});
    assert_eq!(first_difference(&golden, &golden, ""), None);
    let moved = serde_json::json!({"scene": {"a": [1, 2.5], "b/c": 2}});
    assert_eq!(
        first_difference(&golden, &moved, "").as_deref(),
        Some("/scene/b~1c")
    );
    let float = serde_json::json!({"scene": {"a": [1.0, 2.5], "b/c": 1}});
    assert_eq!(
        first_difference(&golden, &float, "").as_deref(),
        Some("/scene/a/0")
    );
    let longer = serde_json::json!({"scene": {"a": [1, 2.5, 3], "b/c": 1}});
    assert_eq!(
        first_difference(&golden, &longer, "").as_deref(),
        Some("/scene/a/2")
    );
    let added = serde_json::json!({"scene": {"a": [1, 2.5], "b/c": 1, "depth": 0.0}});
    assert_eq!(
        first_difference(&golden, &added, "").as_deref(),
        Some("/scene/depth")
    );
}
