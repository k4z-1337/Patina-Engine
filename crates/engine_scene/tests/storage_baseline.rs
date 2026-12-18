//! Freeze the five released Preview 2 files and their decoded grids on native and WASI.
use engine_core::{GridProjection, digest::sha256_hex};
use engine_scene::{SceneDocument, SceneLayerKind, TILE_CHUNK_SIDE, document::check_tile_chunks};
use serde_json::Value;

#[track_caller]
fn original(bytes: &'static [u8], sha256: &str) -> &'static str {
    assert_eq!(sha256_hex(bytes), sha256);
    std::str::from_utf8(bytes).unwrap()
}

fn scene(manifest: &str, path: &str, text: &str, projection: GridProjection) -> SceneDocument {
    let project: Value = serde_json::from_str(manifest).unwrap();
    assert_eq!(project["format_version"], 1);
    assert_eq!(project["default_scene"], path);
    let doc = SceneDocument::from_json(text).unwrap();
    check_tile_chunks(&doc).unwrap();
    assert_eq!(TILE_CHUNK_SIDE, 16);
    assert_eq!(doc.tile_size, 32);
    assert_eq!(doc.game_projection().unwrap(), projection);
    let names: Vec<_> = doc
        .tile_layers
        .iter()
        .map(|layer| layer.name.as_str())
        .collect();
    assert_eq!(names, ["Ground", "Decor", "Collision"]);

    // Meadowbrook has compact chunk rows. Its first ordinary Save can change whitespace.
    let saved = doc.to_json_for_save(text).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&saved).unwrap()["schema_version"],
        3
    );
    let reopened = SceneDocument::from_json(&saved).unwrap();
    assert_eq!(reopened, doc);
    assert_eq!(reopened.to_json_for_save(&saved).unwrap(), saved);
    doc
}

#[track_caller]
fn layer_digest(
    doc: &SceneDocument,
    name: &str,
    chunks: u32,
    painted: u32,
    origin: [i32; 2],
    size: [u32; 2],
) -> String {
    let layer = doc.layer(name).unwrap();
    let kind = if name == "Collision" {
        SceneLayerKind::IntGrid
    } else {
        SceneLayerKind::Tiles
    };
    assert_eq!(layer.kind, kind, "{name}");
    assert_eq!(u32::try_from(layer.chunks.len()).unwrap(), chunks, "{name}");
    assert_eq!(
        u32::try_from(layer.painted_tile_count()).unwrap(),
        painted,
        "{name}"
    );
    let (start, width, height, cells) = doc.extract_layer_grid(name).unwrap();
    assert_eq!(
        (start.to_array(), [width, height]),
        (origin, size),
        "{name}"
    );
    // Independently decoded from the original sparse arrays. Hash every row-major
    // cell in the painted bounds, including interior zeros, as little-endian i32.
    let bytes: Vec<_> = cells.into_iter().flat_map(i32::to_le_bytes).collect();
    sha256_hex(&bytes)
}

#[test]
fn meadowbrook() {
    let manifest = original(
        include_bytes!("../../../testdata/upgrade/preview2/Meadowbrook/patina.project.json"),
        "38c16fb5c0ee2eb6bd1dd2d742deea4c8ff7c061fc9388770be915cc1397c0d0",
    );
    let text = original(
        include_bytes!(
            "../../../testdata/upgrade/preview2/Meadowbrook/scenes/meadowbrook.scene.json"
        ),
        "a0fd9ebf83caf8cfe185e8742f8208ecafbc34781381307f4e9b3ff7591a617e",
    );
    original(
        include_bytes!("../../../testdata/upgrade/preview2/Meadowbrook/behaviors/guide.pscript"),
        "5696ff7c283cecec6b9fccff085146ec85bffc4cfd3b6b13722da23176bd5e1c",
    );
    let doc = scene(
        manifest,
        "scenes/meadowbrook.scene.json",
        text,
        GridProjection::Orthogonal,
    );
    assert_eq!(
        layer_digest(&doc, "Ground", 4, 240, [-10, -6], [20, 12]),
        "3b9e3f9248774275fd691707b8231688ba4b099b98c0caa790a7f725c2cc40c5"
    );
    assert_eq!(
        layer_digest(&doc, "Decor", 4, 35, [-8, -4], [16, 7]),
        "4a994b405ad949041aac7376555dba071b5b6c8ec1f605d3608d8231a9c1f5ff"
    );
    assert_eq!(
        layer_digest(&doc, "Collision", 1, 9, [-6, -3], [3, 3]),
        "85e2fa683575850201a7e8ab9fa0a2e9de8d4276312678961d849895ea5609ef"
    );
}

#[test]
fn firefly_crossing() {
    let manifest = original(
        include_bytes!("../../../testdata/upgrade/preview2/FireflyCrossing/patina.project.json"),
        "b48085e3eec2c1b70e542ebe7e54f30300e2ee88f111d34462c7b032b8ffe052",
    );
    let text = original(
        include_bytes!("../../../testdata/upgrade/preview2/FireflyCrossing/scenes/main.scene.json"),
        "397a8a4411085b0897087ac74c49fbe99da618936026f029a29610a8f6b86ebb",
    );
    let doc = scene(
        manifest,
        "scenes/main.scene.json",
        text,
        GridProjection::Isometric2to1,
    );
    assert_eq!(
        layer_digest(&doc, "Ground", 16, 2209, [-23, -23], [47, 47]),
        "f87401ae71071444f6e04090b7a710c9e46d9bfe69e7b1c726dc7e450dd7a55e"
    );
    assert_eq!(
        layer_digest(&doc, "Decor", 16, 517, [-22, -22], [46, 46]),
        "eca57dfbd572cfb2e40d99a20366b6b0c942bc85ab401c4462a9466fe1fbb093"
    );
    assert_eq!(
        layer_digest(&doc, "Collision", 4, 141, [-12, -12], [25, 25]),
        "c15eb1f75c82a0fed31db9db83247e9555bbcfc6d3e67928395baaf0f045cba9"
    );
}
