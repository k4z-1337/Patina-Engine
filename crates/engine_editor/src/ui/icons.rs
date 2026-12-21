//! Studio controls share a 20-point drawing grid. The caller owns the hit
//! target, accessible label and tint, including hover and disabled states.
use egui::{Color32, Painter, Pos2, Rect, Shape, Stroke, StrokeKind, vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Glyph {
    Select,
    Move,
    Rotate,
    Scale,
    Brush,
    Eraser,
    Fill,
    Undo,
    Redo,
    Play,
    Stop,
    Save,
    Fit,
    Grid,
    Focus,
    Stats,
    Layers,
    Files,
    Search,
    Scene,
    Inspect,
    PanelLeft,
    PanelRight,
    Plus,
    Close,
    More,
    Chevron,
    ZoomIn,
    ZoomOut,
    Warning,
    History,
    Console,
    Settings,
    Help,
    Plug,
    Project,
}

/// Fit the drawing inside the shortest side, preserving its aspect ratio.
pub(crate) fn draw(painter: &Painter, rect: Rect, glyph: Glyph, color: Color32) {
    use Glyph::*;
    let scale = rect.width().min(rect.height()) / 20.;
    if !rect.is_finite() || scale <= 0. {
        return;
    }
    let stroke = Stroke::new((1.65 * scale).max(1.4), color);
    let mirror = matches!(glyph, Redo | PanelRight);
    let p = |(x, y): (i8, i8)| {
        let x = if mirror { 20 - x } else { x };
        rect.center() + vec2(f32::from(x) - 10., f32::from(y) - 10.) * scale
    };
    let points = |v: &[(i8, i8)]| v.iter().copied().map(p).collect::<Vec<Pos2>>();
    let line = |a, b| {
        painter.line_segment([p(a), p(b)], stroke);
    };
    let path = |v: &[_]| {
        painter.add(Shape::line(points(v), stroke));
    };
    let outline = |v: &[_]| {
        painter.add(Shape::closed_line(points(v), stroke));
    };
    let solid = |v: &[_]| {
        painter.add(Shape::convex_polygon(points(v), color, Stroke::NONE));
    };
    let curve = |v: [_; 4]| {
        painter.add(egui::epaint::CubicBezierShape::from_points_stroke(
            v.map(p),
            false,
            Color32::TRANSPARENT,
            stroke,
        ));
    };
    let frame = |a, b| {
        painter.rect_stroke(
            Rect::from_two_pos(p(a), p(b)),
            2.,
            stroke,
            StrokeKind::Middle,
        );
    };
    let ring = |center, r: f32| {
        painter.circle_stroke(p(center), r * scale, stroke);
    };
    let dot = |center| {
        painter.circle_filled(p(center), 1.4 * scale, color);
    };

    match glyph {
        Select => outline(&[
            (3, 2),
            (17, 9),
            (11, 10),
            (15, 16),
            (12, 18),
            (8, 12),
            (4, 16),
        ]),
        Move => {
            line((2, 10), (18, 10));
            line((10, 2), (10, 18));
            for (end, base) in [(2, 5), (18, 15)] {
                path(&[(7, base), (10, end), (13, base)]);
                path(&[(base, 7), (end, 10), (base, 13)]);
            }
        }
        Rotate => {
            curve([(10, 3), (15, 3), (17, 6), (17, 10)]);
            curve([(17, 10), (17, 15), (14, 17), (10, 17)]);
            curve([(10, 17), (5, 17), (3, 14), (3, 10)]);
            path(&[(7, 3), (10, 3), (8, 6)]);
            dot((10, 10));
        }
        Scale => {
            frame((3, 9), (11, 17));
            path(&[(11, 3), (17, 3), (17, 9)]);
            line((10, 10), (17, 3));
        }
        Brush => {
            outline(&[(7, 10), (14, 2), (16, 2), (18, 4), (18, 6), (10, 13)]);
            line((9, 8), (12, 11));
            solid(&[
                (2, 18),
                (3, 13),
                (5, 11),
                (7, 10),
                (10, 13),
                (9, 16),
                (6, 18),
            ]);
        }
        Eraser => {
            outline(&[(2, 12), (12, 2), (18, 8), (9, 17), (7, 17)]);
            line((7, 7), (13, 13));
            line((8, 17), (18, 17));
        }
        Fill => {
            outline(&[(2, 10), (9, 3), (16, 10), (9, 17)]);
            solid(&[(2, 10), (16, 10), (9, 17)]);
            line((4, 2), (9, 7));
            solid(&[(16, 12), (18, 16), (17, 18), (15, 18), (14, 16)]);
        }
        Undo | Redo => {
            path(&[(7, 3), (2, 8), (7, 13)]);
            line((2, 8), (10, 8));
            curve([(10, 8), (15, 8), (18, 11), (18, 16)]);
        }
        Play => solid(&[(5, 2), (18, 10), (5, 18)]),
        Stop => {
            painter.rect_filled(Rect::from_two_pos(p((4, 4)), p((16, 16))), 2., color);
        }
        Save => {
            outline(&[(2, 2), (14, 2), (18, 6), (18, 18), (2, 18)]);
            path(&[(6, 2), (6, 7), (12, 7), (12, 2)]);
            path(&[(6, 18), (6, 12), (14, 12), (14, 18)]);
        }
        Fit => {
            for (x, xx) in [(2, 7), (18, 13)] {
                for (y, yy) in [(2, 7), (18, 13)] {
                    path(&[(x, yy), (x, y), (xx, y)]);
                }
            }
            solid(&[(10, 7), (14, 10), (10, 13), (6, 10)]);
        }
        Grid => {
            frame((2, 2), (18, 18));
            for d in [7, 13] {
                line((2, d), (18, d));
                line((d, 2), (d, 18));
            }
        }
        Focus => {
            ring((10, 10), 6.);
            for d in [2, 14] {
                line((d, 10), (d + 4, 10));
                line((10, d), (10, d + 4));
            }
            dot((10, 10));
        }
        Stats => {
            path(&[(2, 3), (2, 17), (18, 17)]);
            for (x, h) in [(6, 10), (11, 4), (16, 7)] {
                line((x, h), (x, 13));
            }
        }
        Layers => {
            outline(&[(2, 6), (10, 2), (18, 6), (10, 10)]);
            for y in [10, 14] {
                path(&[(2, y), (10, y + 4), (18, y)]);
            }
        }
        Files => {
            outline(&[(2, 3), (8, 3), (11, 6), (18, 6), (18, 17), (2, 17)]);
            line((2, 9), (18, 9));
        }
        Search | ZoomIn | ZoomOut => {
            ring((8, 8), 6.);
            line((12, 12), (18, 18));
            if glyph != Search {
                line((5, 8), (11, 8));
            }
            if glyph == ZoomIn {
                line((8, 5), (8, 11));
            }
        }
        Scene => {
            frame((2, 3), (18, 17));
            path(&[(2, 14), (7, 9), (10, 12), (14, 8), (18, 12)]);
            dot((7, 6));
        }
        Inspect => {
            for (y, x) in [(4, 7), (10, 13), (16, 7)] {
                line((2, y), (x - 2, y));
                ring((x, y), 2.);
                line((x + 2, y), (18, y));
            }
        }
        PanelLeft | PanelRight => {
            frame((2, 3), (18, 17));
            painter.rect_filled(Rect::from_two_pos(p((2, 3)), p((8, 17))), 1., color);
        }
        Plus => {
            line((3, 10), (17, 10));
            line((10, 3), (10, 17));
        }
        Close => {
            line((4, 4), (16, 16));
            line((16, 4), (4, 16));
        }
        More => {
            for x in [4, 10, 16] {
                dot((x, 10));
            }
        }
        Chevron => path(&[(4, 7), (10, 13), (16, 7)]),
        Warning => {
            outline(&[(2, 18), (10, 2), (18, 18)]);
            line((10, 7), (10, 12));
            dot((10, 15));
        }
        History => {
            path(&[(2, 3), (2, 8), (7, 8)]);
            curve([(2, 8), (5, -2), (18, 1), (18, 10)]);
            curve([(18, 10), (18, 19), (6, 21), (3, 14)]);
            path(&[(10, 6), (10, 10), (13, 12)]);
        }
        Console => {
            frame((2, 3), (18, 17));
            path(&[(5, 7), (8, 10), (5, 13)]);
            line((10, 13), (15, 13));
        }
        Settings => {
            outline(&[(2, 10), (6, 3), (14, 3), (18, 10), (14, 17), (6, 17)]);
            ring((10, 10), 3.);
        }
        Help => {
            ring((10, 10), 8.);
            curve([(7, 8), (7, 4), (13, 4), (13, 8)]);
            curve([(13, 8), (13, 10), (10, 10), (10, 12)]);
            dot((10, 15));
        }
        Plug => {
            for x in [7, 13] {
                line((x, 2), (x, 7));
            }
            line((3, 7), (17, 7));
            path(&[(5, 7), (5, 12), (8, 15), (12, 15), (15, 12), (15, 7)]);
            line((10, 15), (10, 18));
        }
        Project => {
            outline(&[(2, 6), (10, 2), (18, 6), (18, 14), (10, 18), (2, 14)]);
            path(&[(2, 6), (10, 10), (18, 6)]);
            line((10, 10), (10, 18));
        }
    }
}

#[test]
fn every_glyph_has_visible_ink_inside_its_button() {
    use Glyph::*;
    let ctx = egui::Context::default();
    for glyph in [
        Select, Move, Rotate, Scale, Brush, Eraser, Fill, Undo, Redo, Play, Stop, Save, Fit, Grid,
        Focus, Stats, Layers, Files, Search, Scene, Inspect, PanelLeft, PanelRight, Plus, Close,
        More, Chevron, ZoomIn, ZoomOut, Warning, History, Console, Settings, Help, Plug, Project,
    ] {
        for (size, ink) in [
            (16., Color32::WHITE),
            (18., Color32::BLACK),
            (20., Color32::WHITE),
            (22., Color32::BLACK),
        ] {
            let rect = Rect::from_center_size(egui::pos2(32., 32.), egui::Vec2::splat(size));
            let mut output = ctx.run_ui(Default::default(), |ui| {
                draw(ui.painter(), rect, glyph, ink)
            });
            output.textures_delta.clear();
            let mut visible = false;
            for job in ctx.tessellate(output.shapes, output.pixels_per_point) {
                let egui::epaint::Primitive::Mesh(mesh) = job.primitive else {
                    panic!("unexpected callback for {glyph:?}")
                };
                for v in mesh.vertices {
                    if v.color.a() > 0 {
                        assert!(
                            rect.contains(v.pos),
                            "{glyph:?} at {size} escaped to {:?}",
                            v.pos
                        );
                        visible |= v.color == ink;
                    }
                }
            }
            assert!(visible, "{glyph:?} at {size}");
        }
    }
}
