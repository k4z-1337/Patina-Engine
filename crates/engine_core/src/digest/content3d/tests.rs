use super::*;
use serde_json::{Value, json};

const PAYLOAD: &[u8] = br#"{"scene":{"x":1},"manifest":{"files":{"a.glb":"a.glb","z.bin":"z.bin","patina/starter_atlas.png":"patina/starter_atlas.png"},"bundles":{}},"scripts":{}}"#;
const GOLDEN: &[u8] = br#"{"content_sha256":"6c9360a83708cdca1a501883a2f33375b97c6db58858bebba21ba09b90c21f6e","generated":{"patina/starter_atlas.png":"7c82602500857aa6ed0cf38c4c3e4ec645bdcaa82c00b9155eb08be100c778a9"},"scene_sha256":"b9af88980b1b818fbbfbdc5b22d35fa39b04f58f1d08ee20321e1ec2261bdd75","sources":{"a.glb":"c74f919439792582aa4f0b188ec2a928675cdb3ba72797781ceb6dfaa86b313f","z.bin":"06eb7d6a69ee19e5fbdf749018d3d2abfa04bcbd1365db312eb86dc7169389b8"},"version":1}"#;

fn build(scene: &[u8], mesh: &[u8], atlas: &[u8]) -> ContentIdentity3d {
    let mut builder = ContentBuilder3d::new(scene).unwrap();
    builder.source("z.bin", &[0, 255]).unwrap();
    builder.starter_atlas(atlas).unwrap();
    builder.source("a.glb", mesh).unwrap();
    builder.finish().unwrap()
}

fn altered(change: impl FnOnce(&mut Value)) -> Vec<u8> {
    let mut value = serde_json::from_slice(GOLDEN).unwrap();
    change(&mut value);
    canonical_bytes(value).unwrap()
}

#[test]
fn portable_golden_receipt_and_world_digest_input() {
    let actual = build(PAYLOAD, b"glTF", b"atlas");
    assert_eq!(actual.encode(), GOLDEN);
    let shipped = ContentIdentity3d::decode(Some(GOLDEN)).unwrap();
    assert_eq!(shipped.encode(), GOLDEN);
    let bytes = shipped.verify(&actual).unwrap();
    assert_eq!(
        bytes,
        [
            0x6c, 0x93, 0x60, 0xa8, 0x37, 0x08, 0xcd, 0xca, 0x1a, 0x50, 0x18, 0x83, 0xa2, 0xf3,
            0x33, 0x75, 0xb9, 0x7c, 0x6d, 0xb5, 0x88, 0x58, 0xbe, 0xbb, 0xa2, 0x1b, 0xa0, 0x9b,
            0x90, 0xc2, 0x1f, 0x6e,
        ]
    );
    // Same identity shape as the existing resolved export digest.
    assert_eq!(
        actual.content_sha256(),
        canonical_digest(json!({
            "scene":sha256_hex(PAYLOAD),
            "assets":{"z.bin":sha256_hex(&[0,255]),"a.glb":sha256_hex(b"glTF")}
        }))
        .unwrap()
    );
}

#[test]
fn exact_scene_and_asset_bytes_matter_and_generated_art_is_verified_separately() {
    let receipt = ContentIdentity3d::decode(Some(GOLDEN)).unwrap();
    let mut spaced = PAYLOAD.to_vec();
    spaced.push(b'\n');
    let changed = String::from_utf8(PAYLOAD.to_vec())
        .unwrap()
        .replace("\"x\":1", "\"x\":2");
    for scene in [spaced.as_slice(), changed.as_bytes()] {
        let other = build(scene, b"glTF", b"atlas");
        assert_ne!(receipt.content_sha256(), other.content_sha256());
        assert_eq!(receipt.begin_verification(scene).unwrap_err().path, SCENE);
        assert_eq!(receipt.verify(&other).unwrap_err().path, SCENE);
    }
    let mesh = build(PAYLOAD, b"glTf", b"atlas");
    assert_ne!(receipt.content_sha256(), mesh.content_sha256());
    let e = receipt.verify(&mesh).unwrap_err();
    assert_eq!(e.code, "content_identity_mismatch");
    assert_eq!(e.path, "a.glb");
    assert_eq!(e.expected, sha256_hex(b"glTF"));
    assert_eq!(e.got, sha256_hex(b"glTf"));
    let atlas = build(PAYLOAD, b"glTF", b"other");
    assert_eq!(receipt.content_sha256(), atlas.content_sha256());
    assert_eq!(
        receipt.verify(&atlas).unwrap_err().path,
        CONTENT_STARTER_ATLAS
    );
}

#[test]
fn player_preflights_all_paths_then_verifies_the_exact_buffers() {
    let shipped = ContentIdentity3d::decode(Some(GOLDEN)).unwrap();
    for atlas in [b"atlas", b"wrong"] {
        let mut builder = shipped.begin_verification(PAYLOAD).unwrap();
        for path in shipped.sources().keys() {
            let bytes: &[u8] = match path.as_str() {
                "a.glb" => b"glTF",
                "z.bin" => &[0, 255],
                other => panic!("unexpected source {other}"),
            };
            builder.source(path, bytes).unwrap();
        }
        assert!(shipped.generated().contains_key(CONTENT_STARTER_ATLAS));
        builder.starter_atlas(atlas).unwrap();
        let verified = shipped.verify(&builder.finish().unwrap());
        if atlas == b"atlas" {
            assert_eq!(
                verified.unwrap(),
                identity_bytes(shipped.content_sha256()).unwrap()
            );
        } else {
            assert_eq!(verified.unwrap_err().path, CONTENT_STARTER_ATLAS);
        }
    }
}

#[test]
fn one_buffer_per_manifest_file_in_its_declared_role() {
    let mut builder = ContentBuilder3d::new(PAYLOAD).unwrap();
    assert_eq!(
        builder
            .source(CONTENT_STARTER_ATLAS, b"x")
            .unwrap_err()
            .code,
        "export_reserved_path"
    );
    assert!(builder.source("extra", b"x").is_err());
    builder.source("z.bin", b"x").unwrap();
    assert!(builder.source("z.bin", b"x").is_err());
    assert_eq!(builder.finish().unwrap_err().path, "a.glb");
    let empty = br#"{"scene":{},"manifest":{"files":{},"bundles":{}}}"#;
    let mut builder = ContentBuilder3d::new(empty).unwrap();
    assert!(builder.starter_atlas(b"x").is_err());
    let receipt = builder.finish().unwrap();
    assert!(receipt.generated().is_empty() && receipt.sources().is_empty());
    ContentIdentity3d::decode(Some(receipt.encode()))
        .unwrap()
        .verify(&receipt)
        .unwrap();
}

#[test]
fn rejects_ambiguous_manifest_entries_redirects_and_preload_bundles() {
    for manifest in [
        r#"{"files":{"x":"x","\u0078":"x"},"bundles":{}}"#,
        r#"{"files":{},"files":{},"bundles":{}}"#,
        r#"{"files":{"x":"other"},"bundles":{}}"#,
        r#"{"files":{"x":"x"},"bundles":{"start":["x"]}}"#,
        r#"{"files":{},"bundles":{},"extra":{}}"#,
        r#"{"files":{}}"#,
        r#"[{},{}]"#,
    ] {
        let raw = format!(r#"{{"manifest":{manifest}}}"#);
        assert!(ContentBuilder3d::new(raw.as_bytes()).is_err(), "{manifest}");
    }
}

#[test]
fn reserved_paths_and_escaping_or_colliding_names_are_rejected() {
    let hash = sha256_hex(b"x");
    for path in [
        "Scene.json",
        "CONTENT_identity.json/x",
        "PATINA",
        "patina/STARTER_atlas.png",
        "patina/starter_atlas.png/a",
    ] {
        let files = Entries::from([(path.into(), hash.clone())]);
        assert_eq!(
            play_identity(&hash, &files).unwrap_err().code,
            "export_reserved_path",
            "{path}"
        );
    }
    for path in [
        "",
        "/x",
        "a/",
        "a//b",
        "./x",
        "a/../x",
        "a\\b",
        "C:x",
        "abc\u{7f}",
        "a\0b",
    ] {
        assert!(
            play_identity(&hash, &Entries::from([(path.into(), hash.clone())])).is_err(),
            "{path:?}"
        );
    }
    for pair in [["a", "A"], ["b", "B/file"]] {
        let files = Entries::from(pair.map(|path| (path.into(), hash.clone())));
        assert!(play_identity(&hash, &files).is_err());
    }
    let ok = Entries::from([
        ("scene.json.bak".into(), hash.clone()),
        ("patina/é".into(), hash.clone()),
    ]);
    play_identity(&hash, &ok).unwrap();
}

#[test]
fn simple_unicode_case_aliases_are_rejected_before_files_are_staged() {
    let hash = sha256_hex(b"x");
    for paths in [
        ["models/Ä.glb", "models/ä.glb"],
        ["Ä", "ä/mesh.glb"],
        ["models/ä", "MODELS/Ä/mesh.glb"],
        ["σ.glb", "ς.glb"],
    ] {
        let files = Entries::from(paths.map(|p| (p.to_owned(), p.to_owned())));
        let scene = json!({"manifest":{"files":files, "bundles":{}}}).to_string();
        let error = ContentBuilder3d::new(scene.as_bytes()).unwrap_err();
        assert_eq!(error.code, "duplicate_asset_path");
        assert!(paths.contains(&error.path.as_str()));
        assert!(paths.contains(&error.got.as_str()));
        assert_ne!(error.path, error.got);
        let hashes = Entries::from(paths.map(|p| (p.to_owned(), hash.clone())));
        assert_eq!(play_identity(&hash, &hashes).unwrap_err(), error);
    }
}

#[test]
fn non_ascii_sources_keep_their_exact_spelling_in_receipts_and_hashes() {
    let paths = ["Äpfel/ß.glb", "Äpfel/ss.glb", "模型/木.glb"];
    let files = Entries::from(paths.map(|p| (p.to_owned(), p.to_owned())));
    let scene = json!({"manifest":{"files":files, "bundles":{}}}).to_string();
    let mut builder = ContentBuilder3d::new(scene.as_bytes()).unwrap();
    for path in paths {
        builder.source(path, b"mesh").unwrap();
    }
    let receipt = builder.finish().unwrap();
    let decoded = ContentIdentity3d::decode(Some(receipt.encode())).unwrap();
    let assets = Entries::from(paths.map(|p| (p.to_owned(), sha256_hex(b"mesh"))));
    assert_eq!(decoded.sources(), &assets);
    let expected =
        canonical_digest(json!({"scene":sha256_hex(scene.as_bytes()), "assets":assets})).unwrap();
    assert_eq!(decoded.content_sha256(), expected);
    decoded.verify(&receipt).unwrap();
}

#[test]
fn malformed_headers_never_recommend_a_different_player() {
    for raw in [
        r#"{"version":1,"version":2}"#,
        r#"{"version":2,"version":1}"#,
        r#"{"version":2,"version":2}"#,
        r#"{"version":2} trailing-junk"#,
        r#"{"version":2} {}"#,
    ] {
        let error = ContentIdentity3d::decode(Some(raw.as_bytes())).unwrap_err();
        assert_eq!(error.code, INVALID, "{raw}");
        assert_eq!(error.path, CONTENT_IDENTITY_PATH, "{raw}");
    }
}

#[test]
fn sidecar_requires_known_version_fields_unique_keys_and_lowercase_hashes() {
    assert_eq!(
        ContentIdentity3d::decode(None).unwrap_err().code,
        "content_identity_missing"
    );
    let future = ContentIdentity3d::decode(Some(br#"{"next":true,"version":2}"#)).unwrap_err();
    assert_eq!(future.code, "content_identity_version");
    assert_eq!((future.expected.as_str(), future.got.as_str()), ("1", "2"));
    let extra = altered(|v| v["unexpected"] = json!(1));
    let err = ContentIdentity3d::decode(Some(&extra)).unwrap_err();
    assert_eq!(err.code, INVALID);
    assert_eq!(err.path, "unexpected");
    let text = std::str::from_utf8(GOLDEN).unwrap();
    for raw in [
        text.replace("\"version\":1", "\"version\":1,\"version\":1")
            .into_bytes(),
        text.replace("\"a.glb\":", "\"a.glb\":\"duplicate\",\"a.glb\":")
            .into_bytes(),
        altered(|v| v["generated"]["extra"] = json!(sha256_hex(b"x"))),
        altered(|v| v["scene_sha256"] = json!("A".repeat(64))),
        altered(|v| v["sources"]["a.glb"] = json!(sha256_hex(b"changed"))),
        altered(|v| v["content_sha256"] = json!("0".repeat(64))),
    ] {
        assert!(ContentIdentity3d::decode(Some(&raw)).is_err());
    }
    for hex in [
        "a".repeat(63),
        "0".repeat(65),
        "A".repeat(64),
        "é".repeat(32),
    ] {
        assert!(identity_bytes(&hex).is_err());
    }
}

#[test]
fn verifies_exact_sets_even_when_received_hashes_are_consistent() {
    let actual = build(PAYLOAD, b"glTF", b"atlas");
    for key in ["missing", "extra", "generated"] {
        let altered = altered(|v| {
            match key {
                "missing" => {
                    v["sources"].as_object_mut().unwrap().remove("a.glb");
                }
                "extra" => v["sources"]["b.bin"] = json!(sha256_hex(b"extra")),
                _ => v["generated"] = json!({}),
            }
            v["content_sha256"] = json!(
                canonical_digest(json!({
                    "scene":v["scene_sha256"], "assets":v["sources"]
                }))
                .unwrap()
            );
        });
        let sidecar = ContentIdentity3d::decode(Some(&altered)).unwrap();
        let error = sidecar.verify(&actual).unwrap_err();
        let early = sidecar.begin_verification(PAYLOAD).unwrap_err();
        assert_eq!((&early.path, early.code), (&error.path, error.code));
        assert_eq!(error.code, "content_identity_mismatch");
        assert_eq!(
            error.path,
            match key {
                "missing" => "a.glb",
                "extra" => "b.bin",
                _ => CONTENT_STARTER_ATLAS,
            }
        );
    }
}

#[test]
fn check_caps_before_hashing_and_account_for_receipt_bytes() {
    assert_eq!(content_file_limit("path/a.gLb"), 160 << 20);
    assert_eq!(content_file_limit("a.glb.png"), 64 << 20);
    assert_eq!(
        add_bytes(MAX_CONTENT_BYTES - 1, 1).unwrap(),
        MAX_CONTENT_BYTES
    );
    assert!(add_bytes(0, 1u64 << 32).is_err());
    assert!(add_bytes(u64::MAX, 1).is_err());
    let mut builder = ContentBuilder3d::new(br#"{"manifest":{"files":{},"bundles":{}}}"#).unwrap();
    builder.total = MAX_CONTENT_BYTES;
    assert_eq!(
        builder.finish().unwrap_err().code,
        "content_identity_too_large"
    );
    let hash = sha256_hex(b"x");
    let long = Entries::from([("x".repeat(1025), hash.clone())]);
    assert_eq!(
        play_identity(&hash, &long).unwrap_err().code,
        "content_identity_too_large"
    );
    let many = (0..=MAX_CONTENT_SOURCE_FILES)
        .map(|i| (i.to_string(), hash.clone()))
        .collect();
    assert_eq!(
        play_identity(&hash, &many).unwrap_err().code,
        "content_identity_too_large"
    );
}
