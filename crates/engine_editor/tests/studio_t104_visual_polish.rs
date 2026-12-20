//! Display-list & layout regression tests for `T-104` (`@claude` `#845` visual polish):
//! (a) `While You Were Away` digest panel background alpha `>= 235` (`>= 92.1%`),
//! (b) `"640x360 1x fit"` debug label absent from rendered UI and source,
//! (c) Section 5 (`"5. Resume"`) rendered as a unified card matching Sections 1-4 containing
//!     `"Back to where I left off"` inside `640x360` `1x` (`14 px` symmetric outer margins, `0` clipping),
//! (d) All examples and tutorials scroll fully into view at both desktop sizes.
//! The launcher snaps its thumbnails to whole pixels in both themes.

#![cfg(not(target_family = "wasm"))]

use egui::epaint::{RectShape, Shape, TextShape};
use egui::{Pos2, RawInput, Rect, TextureOptions, vec2};
use engine_editor::theme::install_studio_fonts;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_editor::viewport_gpu::StudioAtlasData;
use engine_editor::{StudioModal, StudioState, StudioTheme};

type FrameShapes = (
    egui::TextureId,
    Vec<RectShape>,
    Vec<TextShape>,
    Vec<(egui::TextureId, Rect)>,
);

fn flatten_shapes(
    shapes: &[Shape],
    rects: &mut Vec<RectShape>,
    texts: &mut Vec<TextShape>,
    meshes: &mut Vec<(egui::TextureId, Rect)>,
) {
    for shape in shapes {
        match shape {
            Shape::Vec(inner) => flatten_shapes(inner, rects, texts, meshes),
            Shape::Rect(r) => rects.push(r.clone()),
            Shape::Text(t) => texts.push(t.clone()),
            Shape::Mesh(m) => meshes.push((m.texture_id, m.calc_bounds())),
            _ => {}
        }
    }
}

fn run_studio_frame(studio: &mut StudioState, width: f32, height: f32) -> FrameShapes {
    let ctx = egui::Context::default();
    install_studio_fonts(&ctx);
    ctx.set_pixels_per_point(1.0);

    let atlas = StudioAtlasData::build();
    let atlas_tex = ctx.load_texture(
        "test_studio_atlas",
        atlas.to_egui_color_image(),
        TextureOptions::NEAREST,
    );
    let vp_img = egui::ColorImage::filled([640, 360], egui::Color32::from_rgb(40, 70, 40));
    let vp_tex = ctx.load_texture("test_vp_tex", vp_img, TextureOptions::NEAREST);

    let mut ui_state = StudioUiInteraction::new();
    let mut rects = Vec::new();
    let mut texts = Vec::new();
    let mut meshes = Vec::new();

    // Run 2 frames so theme + font metrics settle deterministically.
    for frame in 0..2 {
        rects.clear();
        texts.clear();
        meshes.clear();
        let mut raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(width, height))),
            time: Some(f64::from(frame) / 60.0),
            predicted_dt: 1.0 / 60.0,
            ..Default::default()
        };
        raw.viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(1.0);

        let mut out = ctx.run_ui(raw, |root_ui| {
            draw_studio_ui(
                root_ui,
                studio,
                &mut ui_state,
                vp_tex.id(),
                atlas_tex.id(),
                1.0 / 60.0,
            );
        });
        out.textures_delta.clear();
        let raw_shapes: Vec<Shape> = out.shapes.into_iter().map(|cs| cs.shape).collect();
        flatten_shapes(&raw_shapes, &mut rects, &mut texts, &mut meshes);
    }

    (atlas_tex.id(), rects, texts, meshes)
}

#[test]
fn t104_digest_banner_640x360_unified_section_5_card_high_opacity_and_no_debug_label() {
    let ui_source = include_str!("../src/ui.rs");
    assert!(
        !ui_source.contains("640x360 1x fit"),
        "(b) shipping ui.rs must not contain the `640x360 1x fit` debug label"
    );

    let mut studio = StudioState::new_with_sample();
    studio.apply_digest_banner_preview_showcase();

    let (_atlas_id, rects, texts, _meshes) = run_studio_frame(&mut studio, 640.0, 360.0);

    // (b) Verify zero rendered text galleys contain `"640x360 1x fit"`
    let rendered_strings: Vec<String> = texts.iter().map(|t| t.galley.text().to_owned()).collect();
    assert!(
        !rendered_strings
            .iter()
            .any(|s| s.contains("640x360 1x fit")),
        "(b) rendered UI must not contain `640x360 1x fit`: {rendered_strings:?}"
    );

    // (a) Verify top banner & main 5-section container fill alpha >= 235 (>= 92.1%) and symmetric 14px margins
    let banner_rect = rects
        .iter()
        .find(|r| {
            (r.rect.min.x - 14.0).abs() < 0.5
                && (r.rect.max.x - 626.0).abs() < 0.5
                && (r.rect.height() - 32.0).abs() < 0.5
                && r.fill.a() > 0
        })
        .expect("top While You Were Away banner rect present with 14px symmetric margins");
    assert!(
        banner_rect.fill.a() >= 235,
        "(a) top banner alpha must be >= 235 (>= 92%), got {}",
        banner_rect.fill.a()
    );

    let panel_rect = rects
        .iter()
        .find(|r| {
            (r.rect.min.x - 14.0).abs() < 0.5
                && (r.rect.max.x - 626.0).abs() < 0.5
                && r.rect.height() >= 280.0
                && r.fill.a() > 0
        })
        .expect("main digest container rect present with 14px symmetric margins");
    assert!(
        panel_rect.fill.a() >= 235,
        "(a) digest panel background alpha must be >= 235 (>= 92%), got {}",
        panel_rect.fill.a()
    );
    assert!(
        panel_rect.rect.min.y >= 0.0 && panel_rect.rect.max.y <= 360.0,
        "(c) digest panel must fit completely inside 640x360 without vertical clipping: {:?}",
        panel_rect.rect
    );

    // (c) Verify all 5 section cards (`x: 24..616`) form one unified 5-card stack, and Section 5 encloses `"Back to where I left off"`!
    let mut section_cards: Vec<Rect> = rects
        .iter()
        .filter(|r| {
            (r.rect.min.x - 24.0).abs() < 0.5
                && (r.rect.max.x - 616.0).abs() < 0.5
                && r.rect.height() >= 40.0
                && r.rect.height() <= 55.0
                && r.fill.a() > 0
        })
        .map(|r| r.rect)
        .collect();
    section_cards.sort_by(|a, b| a.min.y.partial_cmp(&b.min.y).unwrap());
    section_cards.dedup_by(|a, b| (a.min.y - b.min.y).abs() < 0.5);
    assert_eq!(
        section_cards.len(),
        5,
        "(c) expected unified stack of 5 section cards (1..=5), found {}: {section_cards:?}",
        section_cards.len()
    );
    for pair in section_cards.windows(2) {
        let gap = pair[1].min.y - pair[0].max.y;
        assert!(
            (gap - 6.0).abs() < 0.5,
            "(c) expected uniform 6px vertical gap between unified section cards, got {gap}"
        );
    }

    let sec5_card = section_cards[4];
    assert!(
        panel_rect.rect.contains_rect(sec5_card),
        "(c) Section 5 card must sit inside main digest panel without clipping"
    );

    let resume_text = texts
        .iter()
        .find(|t| t.galley.text() == "Back to where I left off")
        .expect("Resume button label `Back to where I left off` rendered");
    let resume_bounds = Rect::from_min_size(resume_text.pos, resume_text.galley.size());
    assert!(
        sec5_card.contains_rect(resume_bounds),
        "(c) Section 5 card ({sec5_card:?}) must enclose `Back to where I left off` ({resume_bounds:?})"
    );

    let sec5_title = texts
        .iter()
        .find(|t| t.galley.text() == "5. Resume")
        .expect("Section 5 header `5. Resume` rendered");
    assert!(
        sec5_card.contains(sec5_title.pos),
        "(c) Section 5 card must enclose `5. Resume` header"
    );
}

// An example can be below the fold. Count it only after the user has actually
// scrolled its icon, title and description fully inside the same display list.
struct Launcher {
    ctx: egui::Context,
    studio: StudioState,
    state: StudioUiInteraction,
    atlas: egui::TextureHandle,
    screen: Rect,
    time: f64,
}

impl Launcher {
    fn new(width: f32, height: f32, theme: StudioTheme) -> Self {
        let ctx = egui::Context::default();
        install_studio_fonts(&ctx);
        let atlas = ctx.load_texture(
            "examples",
            StudioAtlasData::build().to_egui_color_image(),
            TextureOptions::NEAREST,
        );
        let mut studio = StudioState::new_with_sample();
        studio.theme = theme;
        studio.open_modal(StudioModal::StartScreen);
        let mut this = Self {
            ctx,
            studio,
            atlas,
            state: StudioUiInteraction::new(),
            screen: Rect::from_min_size(Pos2::ZERO, vec2(width, height)),
            time: 0.,
        };
        this.frame(vec![]);
        this
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> DisplayList {
        self.time += 1.0 / 60.;
        let raw = RawInput {
            screen_rect: Some(self.screen),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut output = self.ctx.run_ui(raw, |ui| {
            draw_studio_ui(
                ui,
                &mut self.studio,
                &mut self.state,
                egui::TextureId::default(),
                self.atlas.id(),
                1. / 60.,
            );
        });
        output.textures_delta.clear();
        let mut list = DisplayList::default();
        for clipped in output.shapes {
            let clip = self.screen.intersect(clipped.clip_rect);
            match clipped.shape {
                Shape::Text(text) => {
                    let bounds = Rect::from_min_size(text.pos, text.galley.size());
                    if !text.galley.elided && clip.expand(0.5).contains_rect(bounds) {
                        list.labels
                            .push((text.galley.text().to_owned(), bounds, clip));
                    }
                }
                Shape::Mesh(mesh) if mesh.texture_id == self.atlas.id() => {
                    let bounds = mesh.calc_bounds();
                    if clip.contains_rect(bounds) {
                        list.icons.push(bounds);
                    }
                }
                _ => {}
            }
        }
        list
    }

    fn click(&mut self, pos: Pos2) -> DisplayList {
        self.frame(vec![egui::Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            self.frame(vec![egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            }]);
        }
        self.frame(vec![])
    }
}

#[derive(Default)]
struct DisplayList {
    labels: Vec<(String, Rect, Rect)>,
    icons: Vec<Rect>,
}

impl DisplayList {
    fn visible(&self, label: &str) -> Rect {
        self.labels
            .iter()
            .find(|(name, _, _)| name == label)
            .unwrap_or_else(|| {
                panic!(
                    "missing or clipped {label:?} in {:?}",
                    self.labels.iter().map(|(s, _, _)| s).collect::<Vec<_>>()
                )
            })
            .1
    }
}

const EXAMPLES: [&str; 20] = [
    "Meadowbrook",
    "Firefly Crossing",
    "Top-down adventure",
    "Gated 3v3 trial",
    "Approach road",
    "Supply counter",
    "Party / Roster gate",
    "Reconnect digest",
    "Errand notice board",
    "Practice trial",
    "Empty map",
    "Import LDtk level",
    "Paint your first path",
    "Make a character talk",
    "Build a gated 3v3 trial",
    "Tease a future road",
    "Price a supply counter",
    "Swap a party roster",
    "Build a reconnect digest",
    "Play, test and fix a problem",
];

#[test]
fn t104_every_example_scrolls_into_view_with_a_crisp_icon_and_aligned_text() {
    for (w, h) in [(1440., 900.), (1024., 640.)] {
        for theme in [StudioTheme::PatinaDark, StudioTheme::PatinaLight] {
            let mut launcher = Launcher::new(w, h, theme);
            let first = launcher.frame(vec![]);
            let open = first.visible("Open project");
            assert!(first.visible("Patina Studio").right() < open.left());
            assert!(open.right() < first.visible("+  New project").left());
            let recents = first.visible("Recent projects");
            let examples = first.visible("Examples");
            assert!(open.bottom() < examples.top() && recents.right() < examples.left());
            assert!(
                (recents.top() - examples.top()).abs() < 3.,
                "{recents:?} vs {examples:?}"
            );
            let search = first.visible("Search examples");
            assert!(
                !first
                    .labels
                    .iter()
                    .any(|(s, _, _)| s == "Keep current map  ·  Esc"),
                "cold launch without a project must not offer Keep current map · Esc"
            );
            let footer = first.visible("Controls  ·  F1");
            let meadow = first
                .labels
                .iter()
                .find(|(name, r, _)| {
                    name == EXAMPLES[0] && r.left() > examples.left() && r.top() > search.bottom()
                })
                .expect("first example below search")
                .1;
            assert!(examples.bottom() < search.top() && search.bottom() < meadow.top());
            let mut seen = [false; EXAMPLES.len()];
            let mut left_edge = None;
            for step in 0..95 {
                let mut events = vec![egui::Event::PointerMoved(meadow.center())];
                if step % 4 == 1 {
                    events.push(egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        phase: egui::TouchPhase::Move,
                        source: egui::MouseWheelSource::Unknown,
                        delta: vec2(0., -90.),
                        modifiers: egui::Modifiers::NONE,
                    });
                }
                let list = launcher.frame(events);
                let mut last_y = search.bottom();
                for (index, title) in EXAMPLES.iter().enumerate() {
                    let Some((_, label, clip)) = list.labels.iter().find(|(name, r, _)| {
                        name == title && r.left() > examples.left() && r.top() > search.bottom()
                    }) else {
                        continue;
                    };
                    let Some((_, detail, _)) = list
                        .labels
                        .iter()
                        .find(|(_, r, c)| c == clip && r.top() > label.bottom())
                    else {
                        continue;
                    };
                    let Some(icon) = list
                        .icons
                        .iter()
                        .find(|r| (r.center().y - label.center().y - 10.).abs() < 1.5)
                    else {
                        continue;
                    };
                    assert!(
                        label.top() > last_y && detail.bottom() < footer.top(),
                        "{title} overlaps another row or footer"
                    );
                    assert!(
                        icon.right() < label.left()
                            && icon.top() > search.bottom()
                            && icon.bottom() < footer.top()
                    );
                    assert!((label.left() - detail.left()).abs() < 1.);
                    assert!((label.left() - *left_edge.get_or_insert(label.left())).abs() < 1.);
                    assert!(icon.min.x.fract() == 0. && icon.min.y.fract() == 0.);
                    if matches!(index, 3 | 4 | 6 | 7 | 8 | 9 | 10 | 11) {
                        assert_eq!(icon.size(), vec2(32., 32.), "{title}");
                    } else if matches!(index, 2 | 5) {
                        assert!(icon.height() >= 34., "{title}");
                    }
                    last_y = detail.bottom();
                    seen[index] = true;
                }
                if seen.iter().all(|v| *v) {
                    break;
                }
            }
            for (name, visible) in EXAMPLES.into_iter().zip(seen) {
                assert!(visible, "{w}x{h} {theme:?} could not display all of {name}");
            }
        }
    }
}

#[test]
fn t105_launch_filters_reset_scroll_and_open_the_requested_action() {
    for (w, h) in [(1440., 900.), (1024., 640.)] {
        let mut launcher = Launcher::new(w, h, StudioTheme::PatinaDark);
        let screen = launcher.frame(vec![]);
        let tutorials = launcher.click(screen.visible("Tutorials").center());
        tutorials.visible("Paint your first path");
        assert_eq!(launcher.studio.start_category_filter, "Tutorials");
        assert!(!tutorials.labels.iter().any(|(s, r, _)| s == "Meadowbrook" && r.left()>screen.visible("Examples").left()), "{:?}", tutorials.labels);
        let maps = launcher.click(tutorials.visible("Maps").center());
        maps.visible("Meadowbrook");
        launcher.click(maps.visible("Search examples").center());
        launcher.frame(vec![egui::Event::Text("LDtk".into())]);
        let filtered = launcher.frame(vec![]);
        assert_eq!(launcher.studio.start_search_query, "LDtk");
        assert!(!filtered.labels.iter().any(|(s, r, _)| s == "Meadowbrook" && r.left()>screen.visible("Examples").left()));
        launcher.click(filtered.visible("Import LDtk level").center());
        let picker = launcher.frame(vec![]);
        assert!(launcher.studio.modal.is_none());
        assert!(launcher.studio.files.project_root.is_none());
        picker.visible("New project");

        let temp = tempfile::tempdir().unwrap();
        let dest = temp.path().join("ldtk_project");
        launcher.frame(vec![egui::Event::Text(dest.display().to_string())]);
        let picker = launcher.frame(vec![]);
        let staged = launcher.click(picker.visible("Stage project").center());
        assert!(!dest.exists());
        launcher.click(staged.visible("Save and open project").center());
        assert_eq!(
            launcher.studio.files.project_root.as_deref(),
            Some(dest.as_path())
        );
        assert!(
            matches!(launcher.studio.modal, Some(StudioModal::ImportLdtk { .. })),
            "Save and open project after choosing Import LDtk level must open ImportLdtk modal, got {:?}",
            launcher.studio.modal
        );
    }
}
