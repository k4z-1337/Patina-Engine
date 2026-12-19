//! Match the 1280 × 800 Meadowbrook interaction in tools/measure_studio.py.
#![cfg(not(target_family = "wasm"))]

use crate::{state::StudioState, ui::draw_studio_ui, ui::place_browser_tests::Window};
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, TextureId, pos2, vec2};
use glam::{IVec2, Vec2};

const BRUSH: Pos2 = pos2(311., 266.);
const CELL: IVec2 = IVec2::new(-10, -6);

fn file_rows(w: &Window) -> [Rect; 3] {
    ["meadowbrook.scene.json (", "guide.pscript (", "Libraries ("]
        .map(|name| w.rect_where(name, |label, _, _| label.starts_with(name)))
}

fn text(w: &Window, expected: &str) -> Rect {
    w.rect_where(expected, |label, value, _| {
        label == expected || value == Some(expected)
    })
}

fn button(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

#[test]
fn paint_and_undo_keep_files_still_and_restore_the_brush_on_first_motion() {
    let project = tempfile::tempdir().unwrap();
    let mut s = StudioState::new_with_sample();
    s.bootstrap_and_open_sample_project(project.path()).unwrap();
    let mut w = Window::new(
        |ui, ctx, s, state| {
            draw_studio_ui(ui, s, state, TextureId::default(), TextureId::default(), 0.);
            if ctx.input(|i| i.pointer.latest_pos()) == Some(BRUSH) {
                // Check the actual preview input. A stale keyboard cursor at the
                // same cell would otherwise pass even with the preview missing.
                let world = state.hovered_world_pos.expect("brush preview");
                let rect = state.viewport_rect.unwrap();
                let size = Vec2::new(rect.width().round(), rect.height().round());
                let px = s.camera().world_to_screen(world, size, 32.);
                assert!((rect.min + vec2(px.x, px.y)).distance(BRUSH) < 0.01);
                assert_eq!(s.world_to_tile(world), Some(CELL));
            }
        },
        vec2(1280., 800.),
    );
    w.wait(&mut s, 5);
    assert!(w.shows("files"));
    let rows = file_rows(&w);
    assert!(rows[2].bottom() <= text(&w, "Saved").top());
    let clean = s.doc.layer("Ground").unwrap().get_tile(CELL);
    assert_ne!(clean, s.selected_tile_id);

    w.frame(&mut s, vec![Event::PointerMoved(BRUSH)]);
    assert_eq!(s.cursor_tile, CELL);
    w.frame(&mut s, vec![button(BRUSH, true)]);
    w.frame(&mut s, vec![button(BRUSH, false)]);
    assert_eq!(
        s.doc.layer("Ground").unwrap().get_tile(CELL),
        s.selected_tile_id
    );
    assert!(s.undo.is_dirty());
    text(&w, "Unsaved");
    assert_eq!(file_rows(&w), rows);
    // The Files panel is drawn before the canvas receives the edit.
    for _ in 0..4 {
        w.wait(&mut s, 1);
        assert_eq!(file_rows(&w), rows);
        assert!(text(&w, "Unsaved 1").bottom() < rows[0].top());
        w.rect_where("dirty file", |label, _, _| {
            label.starts_with("meadowbrook.scene.json (") && label.ends_with(", Unsaved")
        });
    }

    let undo = text(&w, "Undo (Ctrl+Z)").center();
    w.frame(&mut s, vec![Event::PointerMoved(undo)]);
    w.frame(&mut s, vec![button(undo, true)]);
    w.frame(&mut s, vec![button(undo, false)]);
    assert_eq!(s.doc.layer("Ground").unwrap().get_tile(CELL), clean);
    assert!(!s.undo.is_dirty());
    text(&w, "Saved");
    assert_eq!(file_rows(&w), rows);
    w.frame(&mut s, vec![Event::PointerMoved(BRUSH)]);
    assert_eq!(s.cursor_tile, CELL);
    assert_eq!(file_rows(&w), rows);
    w.wait(&mut s, 4);
    assert_eq!(file_rows(&w), rows);
    text(&w, "Saved");
}
