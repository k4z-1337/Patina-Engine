//! A painted layer with its own tileset exports, drawn from that image as Studio draws it: the
//! game carries the image under its project path and its scene names it so, from MCP's
//! `scene_export` and Studio's Export window alike. A tile outside the image, or a missing image,
//! is refused before anything is written, in both hosts.
use super::export_transforms::{export, studio_export_in_folder};
use super::meadowbrook::{meadowbrook_copy, open};
use super::rename_prefab_references::MAIN;
use serde_json::{Value, json};
use std::path::Path;

/// A 96 x 64 RGBA tileset: 3 x 2 cells at Meadowbrook's 32 px grid, cell `i` grey level
/// `40 * (i + 1)`.
pub(super) fn write_tileset(root: &Path) {
    let (w, h) = (96u32, 64u32);
    let mut px = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let cell = u8::try_from((y / 32) * 3 + x / 32).unwrap();
            let level = 40 * (cell + 1);
            px.extend([level, level, level, 255]);
        }
    }
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&px).unwrap();
    std::fs::create_dir_all(root.join("tiles")).unwrap();
    std::fs::write(root.join("tiles/props.png"), bytes).unwrap();
}

fn paint(x: i32, y: i32, tile: i32) -> Value {
    json!({"op": "tile.paint", "layer": "Decor", "cell": [x, y], "tile": tile})
}

/// Meadowbrook with Decor bound to `../tiles/props.png` (relative to the map's `scenes/` folder)
/// and painted with tiles 1 and 6, saved over MCP. Returns the saved revision.
pub(super) fn bind_and_paint(c: &mut super::Client, extra: Vec<Value>) -> String {
    let mut edits = vec![
        json!({"op": "layer.tileset.set", "layer": "Decor", "path": "../tiles/props.png"}),
        paint(0, 0, 1),
        paint(1, 0, 6),
    ];
    edits.extend(extra);
    c.call(
        "transaction_apply",
        json!({"expected_revision": "0", "label": "Own tileset", "dry_run": false,
            "edits": edits}),
        true,
    );
    c.call("scene_save", json!({"expected_revision": "1"}), true);
    "1".to_owned()
}

fn game_scene(root: &Path, receipt: &Value) -> Value {
    let dir = root.join(receipt["directory"].as_str().unwrap());
    serde_json::from_slice(&std::fs::read(dir.join("assets/scene.json")).unwrap()).unwrap()
}

#[test]
fn a_layer_with_its_own_tileset_exports_from_both_hosts() {
    let project = meadowbrook_copy();
    let root = project.path();
    write_tileset(root);
    let mut c = open(root, true);
    let revision = bind_and_paint(&mut c, Vec::new());
    let plan = export(&mut c, &revision, true);
    assert_eq!(plan["ready"], true, "{plan}");
    let problems = c.call("scene_validate", json!({}), true)["problems"].clone();
    assert!(
        !problems.to_string().contains("scene.tileset_unusable"),
        "{problems}"
    );
    let receipt = export(&mut c, &revision, false);
    assert_eq!(receipt["message"], Value::Null, "{receipt}");
    drop(c);
    let game = game_scene(root, &receipt);
    let decor = game["scene"]["tile_layers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|l| l["name"] == "Decor")
        .unwrap();
    // The game's scene names the image by its project path, which its manifest carries.
    assert_eq!(decor["tileset_rel_path"], "tiles/props.png", "{decor}");
    assert!(game["manifest"]["files"].get("tiles/props.png").is_some());
    let dir = root.join(receipt["directory"].as_str().unwrap());
    assert_eq!(
        std::fs::read(dir.join("assets/tiles/props.png")).unwrap(),
        std::fs::read(root.join("tiles/props.png")).unwrap()
    );
    // Studio's Export window exports the same map from its folder to the same game.
    let studio = studio_export_in_folder(root).unwrap();
    assert_eq!(studio["directory"], receipt["directory"], "{studio}");
}

#[test]
fn a_tile_outside_its_image_or_a_missing_image_is_refused_in_both_hosts() {
    for (case, extra, remove) in [
        ("outside", vec![paint(2, 0, 7)], false),
        ("missing", Vec::new(), true),
    ] {
        let project = meadowbrook_copy();
        let root = project.path();
        write_tileset(root);
        let mut c = open(root, true);
        let revision = bind_and_paint(&mut c, extra);
        if remove {
            std::fs::remove_file(root.join("tiles/props.png")).unwrap();
        }
        let plan = export(&mut c, &revision, true);
        let refused = export(&mut c, &revision, false);
        // Validation says so before an export is tried, in export's words, in both hosts.
        let validated: Vec<Value> = c.call("scene_validate", json!({}), true)["problems"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["code"] == "scene.tileset_unusable")
            .cloned()
            .collect();
        drop(c);
        let message = refused["message"].as_str().unwrap_or_default().to_owned();
        match case {
            "outside" => assert!(
                message.contains("Layer Decor paints tile 7 at (2, 0), outside its tileset")
                    && message.contains("3 x 2 tiles"),
                "{refused}"
            ),
            _ => assert!(
                message.starts_with("Layer Decor: tileset tiles/props.png"),
                "{refused}"
            ),
        }
        assert_eq!(
            plan["message"],
            json!(message),
            "{case}: preflight refuses it too"
        );
        assert_eq!(validated.len(), 1, "{case}: {validated:?}");
        assert_eq!(validated[0]["message"], json!(message), "{case}");
        assert_eq!(validated[0]["severity"], "error", "{case}");
        let in_studio = |root: &Path| -> Vec<Value> {
            let mut studio = super::uncompilable_script::studio(root);
            studio.refresh_validation();
            super::uncompilable_script::studio_problems(&studio)
                .into_iter()
                .filter(|p| p["code"] == "scene.tileset_unusable")
                .collect()
        };
        assert_eq!(
            in_studio(root),
            validated,
            "{case}: Studio's Problems list says the same"
        );
        // A project opened by a path that is not its canonical one (on Windows, a short or
        // unprefixed path; here, a link to it) is judged the same.
        #[cfg(unix)]
        {
            let elsewhere = tempfile::tempdir().unwrap();
            let link = elsewhere.path().join("project");
            std::os::unix::fs::symlink(root, &link).unwrap();
            assert_eq!(
                in_studio(&link),
                validated,
                "{case}: through a link, Studio's Problems list says the same"
            );
        }
        assert_eq!(studio_export_in_folder(root), Err(message), "{case}");
        assert!(!root.join("exports").exists(), "{case}: nothing is written");
    }
}

/// The map's tileset path is relative to its folder: the same text at the project root names
/// another file, so Studio's export from `scenes/` is what makes it right.
#[test]
fn studio_names_the_map_s_folder() {
    let project = meadowbrook_copy();
    let root = project.path();
    let s = super::uncompilable_script::studio(root);
    assert_eq!(s.scene_folder().as_deref(), Some("scenes"));
    assert_eq!(MAIN, "scenes/meadowbrook.scene.json");
}
