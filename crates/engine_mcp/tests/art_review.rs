#![cfg(not(target_family = "wasm"))]
//! The public MCP transport, real project importer and independent PNG
//! decoder. See testdata/aseprite/README.md and LICENSE for the MIT art.
use base64::Engine;
use engine_core::digest::sha256_hex;
use engine_debug::RgbaImage;
use engine_scene::{ComponentRegistry, SceneDocument};
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path};

const ART: &str = "basic-16x16.png";
const DIGEST: &str = "61ce34f37041e860fd3152a54a8548b2f59f92fba55d4c21625455d871235735";
const SOURCE: &str = "sprites/token/token.sprite.json";
const MEDIA: &str = "sprites/token/basic-16x16.png";
const STAGE: &str = "sprite_import_stage";
const EDIT: &str = "sprite_import_edit";
const HISTORY: &str = "sprite_import_history";
const READ: &str = "sprite_reimport";

fn project() -> tempfile::TempDir {
    let root = tempfile::tempdir().unwrap();
    SceneDocument::new_template("Art review", 32)
        .save_to_path(&root.path().join("map.scene.json"))
        .unwrap();
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/aseprite");
    for file in [ART, "LICENSE", "linked_cels_01.png"] {
        fs::copy(corpus.join(file), root.path().join(file)).unwrap();
    }
    root
}

fn manifest() -> Value {
    json!({"style":"Three-color 16 px pixel art","images":[{
        "name":ART, "provider":"Alpine Alpaca Games",
        "provenance":"Asset-Hoard/ah-asefile 43b15fa3f535f012c9316c879b54e522f768a7d2 tests/data/basic-16x16.png",
        "license":"MIT", "sha256":DIGEST, "size":[16,16]
    }],"palette":["#00396D","#134C4C","#EA323C"],"pivot":[8,16]})
}

fn stage() -> Value {
    json!({"name":"token","paths":[ART],"manifest":manifest()})
}
fn edit(revision: &str, dry_run: bool) -> Value {
    let sources = json!({(MEDIA):DIGEST});
    json!({"source":SOURCE,"expected_revision":revision,"dry_run":dry_run,
        "manifest":manifest(),"expected_source_digest":sha256_hex(&serde_json::to_vec(&sources).unwrap()),
        "edit":{"op":"replace","definition":{
            "version":1,"id":"token","name":"token","pivot":[8,16],"layout":{"kind":"images"},
            "sources":[{"id":"image_0","path":MEDIA}],"clips":[]
        }}
    })
}
fn history(revision: &str, operation: &str) -> Value {
    json!({"source":SOURCE,"expected_revision":revision,"operation":operation})
}

fn call(root: &Path, write: bool, commands: &[(&str, Value)]) -> Vec<Value> {
    let mut input = Vec::new();
    writeln!(
        input,
        "{}",
        json!({"jsonrpc":"2.0","id":0,"method":"initialize",
        "params":{"protocolVersion":"2025-11-25","capabilities":{},
        "clientInfo":{"name":"art-review","version":"1"}}})
    )
    .unwrap();
    writeln!(
        input,
        "{}",
        json!({"jsonrpc":"2.0","method":"notifications/initialized"})
    )
    .unwrap();
    for (id, (name, args)) in (1u32..).zip(commands) {
        writeln!(
            input,
            "{}",
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call",
            "params":{"name":name,"arguments":args}})
        )
        .unwrap();
    }
    let mut output = Vec::new();
    engine_mcp::serve_scene(
        root,
        Path::new("map.scene.json"),
        write,
        ComponentRegistry::with_engine_defaults(),
        input.as_slice(),
        &mut output,
    )
    .unwrap();
    let output = String::from_utf8(output).unwrap();
    let replies = output
        .lines()
        .skip(1)
        .map(|line| {
            let mut rpc: Value = serde_json::from_str(line).unwrap();
            assert!(rpc.get("error").is_none(), "{rpc}");
            let result = rpc["result"].take();
            assert_eq!(
                serde_json::from_str::<Value>(result["content"][0]["text"].as_str().unwrap())
                    .unwrap(),
                result["structuredContent"]
            );
            assert!(result["structuredContent"].get("image").is_none());
            result
        })
        .collect::<Vec<_>>();
    assert_eq!(replies.len(), commands.len());
    replies
}

fn refused(reply: &Value, code: &str) {
    let data = &reply["structuredContent"];
    assert_eq!(reply["isError"], true, "{data}");
    assert_eq!(data["code"], code, "{data}");
    assert_eq!(reply["content"].as_array().unwrap().len(), 1);
    if code.starts_with("art_") {
        assert_eq!(data["mutated"], false);
        for field in ["path", "hint", "expected", "got"] {
            assert!(!data[field].is_null(), "{data}");
        }
    }
}

fn verify(reply: &Value, expected_revision: &str) {
    let data = &reply["structuredContent"];
    assert_eq!(reply["isError"], false, "{data}");
    assert_eq!(data["source"], SOURCE);
    assert_eq!(data["revision"], expected_revision);
    assert_eq!(data["art_review"]["manifest"], manifest());
    assert_eq!(
        data["art_review"]["source_digest"],
        data["preview"]["source_digest"]
    );
    let contact = &data["art_review"]["contact_sheet"];
    assert_eq!(contact["size"], json!([16, 16]));
    assert_eq!(contact["frames"][0]["rect"], json!([0, 0, 16, 16]));
    assert_eq!(contact["frames"][0]["pivot"], json!([8, 16]));
    let content = &reply["content"];
    assert_eq!(content.as_array().unwrap().len(), 2);
    assert_eq!(content[1]["type"], "image");
    assert_eq!(content[1]["mimeType"], "image/png");
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(content[1]["data"].as_str().unwrap())
        .unwrap();
    let decoded = RgbaImage::decode_png(&bytes).unwrap();
    let reference = engine_sprite_import::decode_png(include_bytes!(
        "../../../testdata/aseprite/basic-16x16.png"
    ))
    .unwrap();
    assert_eq!((decoded.width, decoded.height), (16, 16));
    assert_eq!(decoded.rgba8, reference.rgba8);
    assert_eq!(contact["rgba_sha256"], sha256_hex(&reference.rgba8));
}

#[test]
fn rejected_stage_and_edit_leave_import_and_redo_intact() {
    let temp = project();
    let root = temp.path();
    let original = fs::read(root.join("map.scene.json")).unwrap();
    let mut wrong_hash = stage();
    wrong_hash["manifest"]["images"][0]["sha256"] = json!("0".repeat(64));
    let mut bad_edit = edit("2", false);
    bad_edit["edit"]["definition"]["pivot"] = json!([4, 4]);
    let replies = call(
        root,
        true,
        &[
            (STAGE, wrong_hash),
            (STAGE, stage()),
            (EDIT, edit("0", true)),
            (EDIT, edit("0", false)),
            (HISTORY, history("1", "persist")),
            (HISTORY, history("1", "undo")),
            (EDIT, bad_edit),
            ("sprite_import_read", json!({"source":SOURCE})),
            (HISTORY, history("2", "redo")),
            (HISTORY, history("3", "persist")),
            (READ, json!({"source":SOURCE,"manifest":manifest()})),
        ],
    );
    refused(&replies[0], "art_identity_mismatch");
    assert_eq!(
        replies[0]["structuredContent"]["path"],
        "manifest.images[0].sha256"
    );
    verify(&replies[1], "0");
    let definition = &replies[1]["structuredContent"]["definition"];
    assert_eq!(*definition, edit("0", true)["edit"]["definition"]);
    verify(&replies[2], "0");
    assert_eq!(replies[2]["structuredContent"]["undo_count"], 0);
    verify(&replies[3], "1");
    for i in [4, 5, 7, 8, 9] {
        assert_eq!(replies[i]["isError"], false, "{}", replies[i]);
    }
    refused(&replies[6], "art_pivot_mismatch");
    let unchanged = &replies[7]["structuredContent"];
    assert_eq!(unchanged["revision"], "2");
    assert_eq!(unchanged["redo_count"], 1);
    verify(&replies[10], "3");
    assert_eq!(fs::read(root.join("map.scene.json")).unwrap(), original);
    assert_eq!(
        fs::read(root.join(MEDIA)).unwrap(),
        fs::read(root.join(ART)).unwrap()
    );
    let saved: Value = serde_json::from_slice(&fs::read(root.join(SOURCE)).unwrap()).unwrap();
    // The existing importer canonicalizes defaults on apply. The manifest
    // stays on the wire and contributes no fields to the saved recipe.
    assert_eq!(saved, replies[3]["structuredContent"]["definition"]);
    assert!(saved.get("manifest").is_none());
    assert_eq!(saved["pivot"], json!([8, 16]));

    let read = json!({"source":SOURCE,"manifest":manifest()});
    let reopened = call(root, false, &[(READ, read.clone())]);
    verify(&reopened[0], "0");
    // Simulate an artist replacing a saved PNG outside the session, at
    // the same dimensions and under the same name.
    fs::copy(root.join("linked_cels_01.png"), root.join(MEDIA)).unwrap();
    let stale = call(root, false, &[(READ, read)]);
    refused(&stale[0], "art_identity_mismatch");
}

#[test]
fn reader_can_review_and_preview_without_creating_a_saved_asset() {
    let temp = project();
    let root = temp.path();
    let mut license = stage();
    license["manifest"]["images"][0]["license"] = json!(" ");
    let mut null = stage();
    null["manifest"] = Value::Null;
    let replies = call(
        root,
        false,
        &[
            ("sprite_import_schema", json!({"format":"manifest"})),
            (STAGE, license),
            (STAGE, null),
            (STAGE, stage()),
            (EDIT, edit("0", true)),
            (EDIT, edit("0", false)),
            (READ, json!({"source":SOURCE})),
            (STAGE, json!({"name":"legacy","paths":[ART]})),
        ],
    );
    assert_eq!(
        replies[0]["structuredContent"]["properties"]["images"]["maxItems"],
        16
    );
    refused(&replies[1], "art_manifest_invalid");
    assert_eq!(
        replies[1]["structuredContent"]["path"],
        "manifest.images[0].license"
    );
    refused(&replies[2], "art_manifest_invalid");
    verify(&replies[3], "0");
    verify(&replies[4], "0");
    refused(&replies[5], "permission_denied");
    for result in &replies[6..] {
        assert_eq!(result["isError"], false, "{result}");
        assert!(result["structuredContent"].get("art_review").is_none());
        assert_eq!(result["content"].as_array().unwrap().len(), 1);
        assert_eq!(result["structuredContent"]["revision"], "0");
    }
    assert!(!root.join("sprites").exists());
}
