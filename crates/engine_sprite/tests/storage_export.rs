//! Preview 2 source, Play identity and loose game bytes before storage migration.
//! Stub players isolate packaging. Launch evidence belongs to the distribution checks.
#![cfg(all(feature = "import-authoring", not(target_family = "wasm")))]

use engine_core::digest::{canonical_digest, sha256_hex};
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument};
use engine_sprite::project::export::{ExportTarget, export_scene, play_content_digest};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

fn player_stub(dir: &Path, target: ExportTarget) -> PathBuf {
    let header: &[u8] = match target {
        ExportTarget::Linux => b"\x7fELF",
        ExportTarget::Windows => b"MZ",
        ExportTarget::MacOs => b"\xCF\xFA\xED\xFE",
        ExportTarget::Web => {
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
            return dir.to_owned();
        }
    };
    let path = dir.join("patina-player");
    fs::write(&path, header).unwrap();
    path
}

// Inventory the actual files independently of the paths listed in the receipt.
fn files(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        if entry.file_type().unwrap().is_dir() {
            for (child, bytes) in files(&entry.path()) {
                out.insert(format!("{name}/{child}"), bytes);
            }
        } else {
            out.insert(name, fs::read(entry.path()).unwrap());
        }
    }
    out
}

fn check_receipt(root: &Path, target: ExportTarget, receipt: &Value) -> BTreeMap<String, Vec<u8>> {
    let dir = root.join(receipt["directory"].as_str().unwrap());
    let hashes: BTreeMap<_, _> = files(&dir)
        .into_iter()
        .map(|(path, bytes)| (path, sha256_hex(&bytes)))
        .collect();
    let digest = sha256_hex(&serde_json::to_vec(&hashes).unwrap());
    assert_eq!(receipt["files"], json!(hashes));
    assert_eq!(receipt["sha256"], digest);
    assert_eq!(
        receipt["directory"],
        format!("exports/{}-{digest}", target.as_str())
    );
    let entry = root.join(receipt["entry"].as_str().unwrap());
    if target == ExportTarget::MacOs {
        files(&entry.join("Contents/Resources/assets"))
    } else {
        assert!(entry.is_file());
        files(&dir.join("assets"))
    }
}

fn check_template(name: &str, raw_scene_sha: &str, payload_sha: &str, play_sha: &str) {
    let source = files(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/upgrade/preview2")
            .join(name),
    );
    let project: Value = serde_json::from_slice(&source["patina.project.json"]).unwrap();
    let scene = project["default_scene"].as_str().unwrap();
    assert_eq!(sha256_hex(&source[scene]), raw_scene_sha);
    let mut registry = ComponentRegistry::with_engine_defaults();
    let mut prefabs = PrefabRegistry::new();
    engine_script::register_authoring(&mut registry, &mut prefabs);
    let mut first_assets = None;
    let mut first_receipts = None;
    for _ in 0..2 {
        let copy = tempfile::tempdir().unwrap();
        let root = copy.path();
        for (path, bytes) in &source {
            let dest = root.join(path);
            fs::create_dir_all(dest.parent().unwrap()).unwrap();
            fs::write(dest, bytes).unwrap();
        }
        let doc = SceneDocument::load_from_path(&root.join(scene)).unwrap();
        let play = play_content_digest(root, Some("scenes"), &doc, &registry, &prefabs).unwrap();
        assert_eq!(play, play_sha);
        let mut receipts = Vec::new();
        for target in std::iter::once(ExportTarget::Web).chain(ExportTarget::host_desktop()) {
            let player = tempfile::tempdir().unwrap();
            let stub = player_stub(player.path(), target);
            let receipt = export_scene(
                root,
                Some("scenes"),
                &doc,
                &registry,
                &prefabs,
                target,
                &stub,
            )
            .unwrap();
            let assets = check_receipt(root, target, &receipt);
            assert!(assets.contains_key("patina/starter_atlas.png"));
            // Both maps use generated starter art. Attached script text ships inline.
            // Only external source assets enter the legacy Play digest's assets map.
            let payload = sha256_hex(&assets["scene.json"]);
            assert_eq!(payload, payload_sha);
            let expected = canonical_digest(json!({"scene":payload, "assets":{}})).unwrap();
            assert_eq!(play, expected);
            if let Some(first) = &first_assets {
                assert!(
                    first == &assets,
                    "{name} game bytes changed across targets or copies"
                );
            } else {
                first_assets = Some(assets);
            }
            receipts.push(receipt);
        }
        if let Some(first) = &first_receipts {
            assert_eq!(first, &receipts);
        } else {
            first_receipts = Some(receipts);
        }
        for (path, bytes) in &source {
            assert!(
                &fs::read(root.join(path)).unwrap() == bytes,
                "{name} changed {path}"
            );
        }
    }
}

#[test]
fn preview2_meadowbrook() {
    check_template(
        "Meadowbrook",
        "a0fd9ebf83caf8cfe185e8742f8208ecafbc34781381307f4e9b3ff7591a617e",
        "d711acc24c9b9e5f32e1cc266ac8bc0bcf215c263a849ac3a5c13595ea0629a4",
        "58c2d99781f743512abbde181830dbc062bd3b6f1674e862f2ef279ec275dae8",
    );
}

#[test]
fn preview2_firefly_crossing() {
    check_template(
        "FireflyCrossing",
        "397a8a4411085b0897087ac74c49fbe99da618936026f029a29610a8f6b86ebb",
        "6b86e23c46e0129d503e9f4f8add88e158324035edb882d5ea518cc7c7af15a6",
        "0356ad61e556b0c2233a1de4c06f8255778c10f6b1f4bf35685eb9d518814847",
    );
}
