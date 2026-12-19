#![cfg(not(target_family = "wasm"))]
//! The map-size caption stays below the projected map and handles signed tile edges.
use egui::epaint::{ClippedShape, Shape};
use egui::{Context, Pos2, RawInput, Rect, TextureId, vec2};
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_editor::{GridProjection, StudioState};
use glam::{IVec2, UVec2, Vec2};
use std::{fs, path::Path};

const VIEWPORT: TextureId = TextureId::User(1);

fn draw(cells: [IVec2; 2]) {
    let mut studio = StudioState::new_with_sample();
    for layer in &mut studio.doc.tile_layers {
        layer.chunks.clear();
    }
    for cell in cells {
        studio
            .paint_specific_tile_at("Ground", cell, 1, None)
            .unwrap();
    }
    assert_eq!(studio.painted_map_tile_bounds(), (cells[0], cells[1]));
    let _ = frame(&mut studio, vec2(1280., 800.));
}

fn frame(studio: &mut StudioState, size: egui::Vec2) -> (Vec<ClippedShape>, Vec2) {
    let ctx = Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    ctx.set_pixels_per_point(1.);
    let mut interaction = StudioUiInteraction::default();
    let mut shapes = Vec::new();
    for _ in 0..2 {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |root| {
            draw_studio_ui(
                root,
                studio,
                &mut interaction,
                VIEWPORT,
                TextureId::User(2),
                1. / 60.,
            );
        });
        output.textures_delta.clear();
        shapes = output.shapes;
    }
    let pixels = UVec2::from_array(interaction.viewport_pixel_size).as_vec2();
    (shapes, pixels)
}

#[test]
fn a_map_spanning_from_the_first_signed_column_or_row_draws() {
    draw([IVec2::new(i32::MIN, 0), IVec2::ZERO]);
    draw([IVec2::new(0, i32::MIN), IVec2::ZERO]);
}

#[test]
fn a_map_ending_on_the_last_signed_row_or_column_draws() {
    for cell in [IVec2::new(0, i32::MAX), IVec2::new(i32::MAX, 0)] {
        draw([cell, cell]);
    }
}

#[test]
fn firefly_caption_is_visible_below_the_diamond_at_half_scale() {
    let template = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/distribution/templates/FireflyCrossing");
    let project = tempfile::tempdir().unwrap();
    fs::create_dir(project.path().join("scenes")).unwrap();
    for file in ["patina.project.json", "scenes/main.scene.json"] {
        fs::copy(template.join(file), project.path().join(file)).unwrap();
    }
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(project.path()).unwrap();
    let (shapes, pixels) = frame(&mut studio, vec2(1440., 900.));
    let camera = studio.camera();
    assert_eq!(camera.projection, GridProjection::Isometric2to1);
    assert_eq!(camera.scale(), 0.5);
    assert_eq!(camera.pixels_per_point, 1.);
    assert_eq!(studio.doc.tile_size, 32);
    assert_eq!(
        studio.painted_map_tile_bounds(),
        (IVec2::splat(-23), IVec2::splat(23))
    );

    let mut viewport = None;
    let mut caption = None;
    for clipped in shapes {
        match clipped.shape {
            Shape::Mesh(mesh) if mesh.texture_id == VIEWPORT => {
                viewport = Some((mesh.calc_bounds(), clipped.clip_rect));
            }
            Shape::Text(text)
                if text.galley.text() == "Main · 47 × 47 tiles · camera frame 320 × 180" =>
            {
                let bounds = text.galley.rect.translate(text.pos.to_vec2());
                assert!(!text.galley.elided && bounds.is_positive());
                assert!(
                    clipped.clip_rect.contains_rect(bounds),
                    "clipped caption {bounds:?}"
                );
                assert!(caption.replace(bounds).is_none(), "duplicate caption");
            }
            _ => {}
        }
    }
    let (viewport, clip) = viewport.expect("painted viewport image");
    let caption = caption.expect("painted Firefly Crossing map dimensions");
    // The southern tip maximizes x + y at the exclusive far corner of tile (23, 23).
    let south = camera.world_to_screen(Vec2::splat(24. * 32.), pixels, 32.);
    let bottom = viewport.top() + south.y;
    assert!(
        viewport.intersect(clip).contains_rect(caption),
        "{caption:?} outside {viewport:?}"
    );
    assert!(
        caption.top() >= bottom,
        "{caption:?} overlaps the diamond ending at y={bottom}"
    );
}
