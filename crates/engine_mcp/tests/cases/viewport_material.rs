//! Studio's viewport draws a sprite's surface material as the game does: the material and its
//! shader are compiled by `engine_render`'s shared surface shader and paint the sprite's frame
//! through the same program. Here two starter signposts are placed over MCP as the export check
//! places them (`tools/export_verify/build_scenes.py material`), one dyed teal by testdata's ink
//! material. Studio's game frame, in edit and in Play, draws the plain one as the starter art
//! and the dyed one as that art times the dye on every opaque texel: what
//! `tools/export_verify/material.mjs` checks of the exported game in a browser.
use super::meadowbrook::{meadowbrook_copy, open};
use serde_json::{Value, json};
use std::{fs, path::Path};

const DYE: [f32; 3] = [0.1, 0.6, 0.7];
/// The signpost's rectangle of the starter atlas (`engine_scene::starter::sprite_rects`).
const SIGN: [u32; 4] = [160, 64, 32, 32];
const SIZE: (u32, u32) = (320, 180);
/// The dyed signpost stands this far right of the plain one.
const SHIFT: u32 = 64;

fn write_ink(root: &Path) {
    let testdata = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/materials");
    fs::create_dir_all(root.join("materials")).unwrap();
    fs::copy(testdata.join("ink.wgsl"), root.join("materials/ink.wgsl")).unwrap();
    let mut def: Value =
        serde_json::from_slice(&fs::read(testdata.join("ink.material.json")).unwrap()).unwrap();
    def["shader"] = json!("materials/ink.wgsl");
    fs::write(root.join("materials/ink.material.json"), def.to_string()).unwrap();
}

/// The starter signpost's texels, row by row.
fn sign_texels() -> Vec<[u8; 4]> {
    let atlas = engine_editor::viewport_gpu::StudioAtlasData::build();
    let w = engine_editor::viewport_gpu::ATLAS_W;
    let mut out = Vec::new();
    for y in SIGN[1]..SIGN[1] + SIGN[3] {
        for x in SIGN[0]..SIGN[0] + SIGN[2] {
            let i = usize::try_from((y * w + x) * 4).unwrap();
            out.push(atlas.rgba[i..i + 4].try_into().unwrap());
        }
    }
    out
}

/// Studio's game frame of the open scene, or `None` without a GPU adapter.
pub(super) fn studio_frame(
    studio: &engine_editor::StudioState,
    renderer: &mut Option<(
        engine_render::GpuContext,
        engine_editor::viewport_gpu::WgpuViewportRenderer,
    )>,
) -> Option<Vec<u8>> {
    use engine_editor::viewport_gpu::{StudioAtlasData, WgpuViewportRenderer};
    if renderer.is_none() {
        let gpu = match engine_render::GpuContext::new_headless_blocking(&Default::default()) {
            Ok(gpu) => gpu,
            Err(e) => {
                eprintln!("skipped Studio's GPU frame: {e}");
                return None;
            }
        };
        let r = WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
        *renderer = Some((gpu, r));
    }
    let (gpu, r) = renderer.as_mut()?;
    let texture = r.render_game_frame_to_texture(&gpu.device, &gpu.queue, studio, SIZE.0, SIZE.1);
    Some(engine_render::read_texture_rgba8(gpu, &texture).unwrap())
}

fn pixel(frame: &[u8], x: u32, y: u32) -> [u8; 3] {
    let i = usize::try_from((y * SIZE.0 + x) * 4).unwrap();
    frame[i..i + 3].try_into().unwrap()
}

/// Where the plain signpost is drawn: the top-left screen pixel at which every opaque texel of
/// the art is shown unchanged.
fn plain_at(frame: &[u8], sign: &[[u8; 4]]) -> Option<(u32, u32)> {
    let w = SIGN[2];
    (0..SIZE.1 - SIGN[3])
        .flat_map(|y| (0..SIZE.0 - w - SHIFT).map(move |x| (x, y)))
        .find(|&(x, y)| {
            sign.iter().zip(0u32..).all(|(t, i)| {
                t[3] != 255 || pixel(frame, x + i % w, y + i / w) == [t[0], t[1], t[2]]
            })
        })
}

/// Opaque signpost texels drawn `SHIFT` px right of the plain one, and of those, how many are
/// the plain pixel times the dye (within two levels: the shader works in floats). The first
/// that is not is named.
fn dyed(frame: &[u8], sign: &[[u8; 4]], (x0, y0): (u32, u32)) -> (usize, usize, Option<String>) {
    let (mut opaque, mut matching, mut first) = (0, 0, None);
    for (t, i) in sign.iter().zip(0u32..) {
        if t[3] != 255 {
            continue;
        }
        opaque += 1;
        let (x, y) = (x0 + i % SIGN[2], y0 + i / SIGN[2]);
        let plain = pixel(frame, x, y);
        let got = pixel(frame, x + SHIFT, y);
        let want: [f32; 3] = std::array::from_fn(|k| f32::from(plain[k]) * DYE[k]);
        if (0..3).all(|k| (f32::from(got[k]) - want[k]).abs() <= 2.0) {
            matching += 1;
        } else if first.is_none() {
            first = Some(format!(
                "({}, {y}) is {got:?}, not {plain:?} dyed",
                x + SHIFT
            ));
        }
    }
    (opaque, matching, first)
}

#[test]
fn studios_viewport_draws_a_signposts_surface_material_as_the_game_does() {
    let project = meadowbrook_copy();
    let root = project.path();
    write_ink(root);
    // Studio's game frame centres on the scene's game camera; the signposts stand on the clear
    // path right of the spawn.
    let centre = super::uncompilable_script::studio(root).clamped_game_camera_center();
    let plain = [centre.x + 40.0, centre.y + 20.0];
    let dyed_at = [plain[0] + 64.0, plain[1]];
    let mut c = open(root, true);
    let ink = json!({"material": "materials/ink.material.json",
        "overrides": {"color": [DYE[0], DYE[1], DYE[2], 1.0]}});
    c.call(
        "transaction_apply",
        json!({"expected_revision": "0", "label": "Signposts", "dry_run": false, "edits": [
            {"op": "entity.spawn", "position": plain, "name": "Plain",
             "prefab": "prop.signpost"},
            {"op": "entity.spawn", "position": dyed_at, "name": "Dyed",
             "prefab": "prop.signpost", "components": {"engine.material2d": ink}}]}),
        true,
    );
    let problems = c.call("scene_validate", json!({}), true);
    let material_problems: Vec<_> = problems["problems"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["message"].as_str().unwrap_or("").contains("material"))
        .collect();
    assert!(material_problems.is_empty(), "{material_problems:?}");
    c.call("scene_save", json!({"expected_revision": "1"}), true);
    drop(c);

    let mut studio = super::uncompilable_script::studio(root);
    let sign = sign_texels();
    let mut renderer = None;
    let Some(edit) = studio_frame(&studio, &mut renderer) else {
        return;
    };
    let check = |frame: &[u8], when: &str| {
        let at = plain_at(frame, &sign)
            .unwrap_or_else(|| panic!("{when}: the plain signpost is drawn as its art"));
        let (opaque, matching, first) = dyed(frame, &sign, at);
        assert!(opaque > 300, "{when}: {opaque} opaque texels");
        assert_eq!(matching, opaque, "{when}: {first:?}");
        println!("{when}: plain signpost at {at:?}, {matching} of {opaque} texels dyed");
    };
    check(&edit, "edit");

    studio.start_play().unwrap();
    studio.set_camera_center(centre).unwrap();
    let play = studio_frame(&studio, &mut renderer).unwrap();
    check(&play, "Play");
    studio.stop_play();

    // An edit to the material's shader is drawn without reopening the scene.
    let shader = root.join("materials/ink.wgsl");
    let source = fs::read_to_string(&shader).unwrap();
    fs::write(&shader, source.replace("base.rgb * color.rgb", "base.rgb")).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(600));
    let undyed = studio_frame(&studio, &mut renderer).unwrap();
    let at = plain_at(&undyed, &sign).unwrap();
    let (opaque, matching, _) = dyed(&undyed, &sign, at);
    assert!(matching < opaque / 4, "{matching} of {opaque} still dyed");
    for (t, i) in sign.iter().zip(0u32..) {
        if t[3] == 255 {
            let (x, y) = (at.0 + i % SIGN[2] + SHIFT, at.1 + i / SIGN[2]);
            assert_eq!(pixel(&undyed, x, y), [t[0], t[1], t[2]], "at ({x}, {y})");
        }
    }
}
