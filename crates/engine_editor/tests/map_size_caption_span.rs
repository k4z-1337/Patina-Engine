#![cfg(not(target_family = "wasm"))]
//! The viewport's map-size caption measures a painted span reaching the `i32` tile edge
//! without overflowing.
use egui::{Context, Pos2, RawInput, Rect, TextureId, vec2};
use engine_editor::StudioState;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use glam::IVec2;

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
    let ctx = Context::default();
    let mut interaction = StudioUiInteraction::default();
    for _ in 0..2 {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |root| {
            draw_studio_ui(
                root,
                &mut studio,
                &mut interaction,
                TextureId::User(1),
                TextureId::User(2),
                1. / 60.,
            );
        });
        output.textures_delta.clear();
    }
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
