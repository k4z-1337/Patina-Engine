//! The MIT test corpus and its exact upstream revision are recorded in
//! testdata/aseprite/{README.md,LICENSE}. Use the PNGs as independent
//! references for both the PNG cook and the native Aseprite cook.
#![cfg(all(feature = "import-authoring", not(target_family = "wasm")))]

use engine_core::digest::sha256_hex;
use engine_sprite::project::{Edit, art_review::Manifest};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

const PNG: &str = "basic-16x16.png";
const NATIVE: &str = "basic-16x16.aseprite";
const BASIC: &[&str] = &["#00396D", "#134C4C", "#EA323C"];
const LINKED: [&str; 3] = [
    "linked_cels_01.png",
    "linked_cels_02.png",
    "linked_cels_03.png",
];
const COLORS: &[&str] = &["#1EBC73", "#FBB954", "#EAADED", "#4D65B4"];

fn corpus() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/aseprite")
}

fn brief(names: &[&str], palette: &[&str]) -> Value {
    let images = names.iter().map(|name|json!({
        "name":name, "provider":"Alpine Alpaca Games",
        "provenance":format!("Asset-Hoard/ah-asefile 43b15fa3f535f012c9316c879b54e522f768a7d2 tests/data/{name}"),
        "license":"MIT", "size":[16,16],
        "sha256":sha256_hex(&fs::read(corpus().join(name)).unwrap())
    })).collect::<Vec<_>>();
    json!({"style":"16 px pixel art with flat colors","images":images,"palette":palette,"pivot":[8,16]})
}

fn media(names: &[&str]) -> (tempfile::TempDir, Vec<String>) {
    let root = tempfile::tempdir().unwrap();
    fs::copy(corpus().join("LICENSE"), root.path().join("LICENSE")).unwrap();
    let paths = names
        .iter()
        .map(|name| {
            fs::copy(corpus().join(name), root.path().join(name)).unwrap();
            (*name).to_owned()
        })
        .collect();
    (root, paths)
}

#[test]
fn every_cell_is_the_cooked_image_in_pick_order_with_exact_transparency() {
    let (root, paths) = media(&LINKED);
    let raw = brief(&LINKED, COLORS);
    let manifest = Manifest::parse(raw.clone()).unwrap();
    let (mut doc, preview, review) = manifest
        .stage_project_files(root.path(), "linked", &paths)
        .unwrap();
    assert_eq!(review.report["manifest"], raw);
    assert_eq!(review.report["source_digest"], preview.source_digest());
    let before = doc.inspect();
    assert_eq!(before["definition"]["pivot"], json!([8, 16]));
    assert!(!root.path().join("sprites").exists());
    let mut definition = doc.definition().unwrap();
    definition["clips"] = json!([{"id":"shuffle","name":"Shuffle","frames":[
        {"frame":"image_2"},{"frame":"image_0"},{"frame":"image_1"}
    ]}]);
    let shuffled = doc
        .edit(0, Edit::Replace { definition }, true, None)
        .unwrap();
    let result = manifest.review(&shuffled).unwrap();
    assert_eq!(doc.revision(), 0);
    assert_eq!(
        doc.inspect(),
        before,
        "dry run must preserve all stage state"
    );
    assert!(!root.path().join("sprites").exists());
    assert_eq!((result.sheet.width, result.sheet.height), (34, 34));
    let metadata = &result.report["contact_sheet"];
    assert_eq!(metadata["rgba_sha256"], sha256_hex(&result.sheet.rgba8));
    assert_eq!(metadata["columns"], 2);
    assert_ne!(result.sheet.rgba8, review.sheet.rgba8);
    let mut expected = vec![0; 34 * 34 * 4];
    for (i, (x, y, source)) in [(0u32, 0u32, 2), (18, 0, 0), (0, 18, 1)]
        .into_iter()
        .enumerate()
    {
        let info = &metadata["frames"][i];
        assert_eq!(info["rect"], json!([x, y, 16, 16]));
        assert_eq!(info["pivot"], json!([8, 16]));
        let source = &preview.inputs[&format!("sprites/linked/{}", LINKED[source])];
        for row in 0..16 {
            let start = usize::try_from(((y + row) * 34 + x) * 4).unwrap();
            let row = usize::try_from(row).unwrap();
            expected[start..start + 64].copy_from_slice(&source.rgba8[row * 64..row * 64 + 64]);
        }
    }
    assert_eq!(result.sheet.rgba8, expected);
}

#[test]
fn native_trim_keeps_the_canvas_pivot_and_matches_the_reference_png() {
    let (root, paths) = media(&[NATIVE]);
    let manifest = Manifest::parse(brief(&[NATIVE], BASIC)).unwrap();
    let (_, _, review) = manifest
        .stage_project_files(root.path(), "native", &paths)
        .unwrap();
    let reference =
        engine_sprite_import::decode_png(&fs::read(corpus().join(PNG)).unwrap()).unwrap();
    let frame = &review.report["contact_sheet"]["frames"][0];
    assert_eq!(frame["pivot"], json!([8, 16]));
    let [x, y]: [u32; 2] = serde_json::from_value(frame["trim_offset"].clone()).unwrap();
    let w = review.sheet.width;
    let h = review.sheet.height;
    assert_eq!((x, y, w, h), (2, 3, 12, 11));
    let mut visible = 0;
    for row in 0..h {
        for col in 0..w {
            let i = usize::try_from(4 * (row * w + col)).unwrap();
            let j = usize::try_from(4 * ((y + row) * 16 + x + col)).unwrap();
            let color = &review.sheet.rgba8[i..i + 4];
            assert_eq!(color[3], reference.rgba8[j + 3]);
            if color[3] != 0 {
                assert_eq!(color, &reference.rgba8[j..j + 4]);
                visible += 1;
            }
        }
    }
    assert_eq!(visible, 43);
}

#[test]
fn declared_fields_and_bounds_fail_closed_before_media_access() {
    let raw = brief(&[PNG], BASIC);
    for (field, bad) in [
        ("/style", json!(" ")),
        ("/images/0/provider", json!("unknown")),
        ("/images/0/license", Value::Null),
        ("/images/0/provenance", json!("")),
        ("/images/0/size", json!([1_u64 << 32, 2])),
        ("/images/0/sha256", json!("abcd")),
        ("/palette", json!(["#FFab34", "#ffAB34"])),
        ("/palette", json!(["#F01"])),
        ("/pivot", json!([0, u64::MAX])),
        ("/images", json!(vec![raw["images"][0].clone(); 17])),
    ] {
        let mut input = raw.clone();
        *input.pointer_mut(field).unwrap() = bad;
        let err = Manifest::parse(input).unwrap_err();
        assert_eq!(err["code"], "art_manifest_invalid", "{field}");
        assert_eq!(err["mutated"], false);
        assert!(!err["expected"].is_null() && !err["got"].is_null());
    }
    let mut long = raw.clone();
    long["images"] = json!(
        (0..16)
            .map(|i| {
                let mut image = raw["images"][0].clone();
                image["name"] = json!(format!("art_{i}.png"));
                image["provenance"] = json!("🖼".repeat(512));
                image
            })
            .collect::<Vec<_>>()
    );
    assert_eq!(
        Manifest::parse(long).unwrap_err()["code"],
        "art_manifest_too_large"
    );
    let mut extra = raw.clone();
    extra["silent"] = json!(true);
    assert_eq!(
        Manifest::parse(extra).unwrap_err()["code"],
        "art_manifest_invalid"
    );
    let mut missing = raw;
    missing["images"][0]
        .as_object_mut()
        .unwrap()
        .remove("license");
    assert_eq!(
        Manifest::parse(missing).unwrap_err()["path"],
        "manifest.images[0].license"
    );
}

#[test]
fn mismatches_explain_the_exact_missing_evidence_without_staging() {
    let (root, paths) = media(&[PNG]);
    let raw = brief(&[PNG], BASIC);
    for (field, bad, code) in [
        ("/images/0/name", json!("other.png"), "art_source_mismatch"),
        (
            "/images/0/sha256",
            json!("f".repeat(64)),
            "art_identity_mismatch",
        ),
        ("/images/0/size", json!([17, 16]), "art_size_mismatch"),
        ("/palette", json!(["#00396D"]), "art_palette_mismatch"),
        (
            "/palette",
            json!(["#00396D", "#134C4C", "#EA323C", "#ABCDEF"]),
            "art_palette_unused",
        ),
        ("/pivot", json!([8, 17]), "art_pivot_outside"),
    ] {
        let mut input = raw.clone();
        *input.pointer_mut(field).unwrap() = bad;
        let err = Manifest::parse(input)
            .unwrap()
            .stage_project_files(root.path(), "token", &paths)
            .err()
            .expect("bad declaration must refuse the stage");
        assert_eq!(err["code"], code, "{err}");
        assert_eq!(err["mutated"], false);
        for key in ["path", "expected", "got", "hint"] {
            assert!(!err[key].is_null(), "{err}");
        }
        assert!(!root.path().join("sprites").exists());
    }
    let (root, paths) = media(&[PNG, LINKED[0]]);
    let err = Manifest::parse(raw)
        .unwrap()
        .stage_project_files(root.path(), "token", &paths)
        .err()
        .unwrap();
    assert_eq!(err["code"], "art_source_undeclared");
}

#[test]
fn per_pick_pivots_and_sheet_limits_cover_the_whole_clip() {
    let (root, paths) = media(&[PNG]);
    let manifest = Manifest::parse(brief(&[PNG], BASIC)).unwrap();
    let (mut doc, _, _) = manifest
        .stage_project_files(root.path(), "token", &paths)
        .unwrap();
    for (frames, code) in [
        (
            json!([{"frame":"image_0"},{"frame":"image_0","pivot":[8,15]}]),
            "art_pivot_mismatch",
        ),
        (
            json!(vec![json!({"frame":"image_0"}); 33]),
            "art_sheet_too_large",
        ),
    ] {
        let mut definition = doc.definition().unwrap();
        definition["clips"] = json!([{"id":"idle","name":"Idle","frames":frames}]);
        let draft = doc
            .edit(0, Edit::Replace { definition }, true, None)
            .unwrap();
        let error = manifest.review(&draft).unwrap_err();
        assert_eq!(error["code"], code);
        if code == "art_pivot_mismatch" {
            assert_eq!(error["path"], "preview.frames[1].pivot");
        }
        assert_eq!(doc.revision(), 0);
    }
}
