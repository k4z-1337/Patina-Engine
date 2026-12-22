//! Editing a 3D map by hand, through the panels Studio draws.
use super::place_browser_tests::Window;
use super::*;
use engine_scene::SceneDocument;
use engine_scene::scene3d::{CAMERA, LIGHT, MESH};
use engine_scene::viewport::studio::StudioPatch;

/// Studio with a new 3D map in a project that holds one model file.
fn yard() -> (tempfile::TempDir, StudioState) {
    let project = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.files.project_root = Some(project.path().to_owned());
    studio.files.register_model3d_entry("models/crate.glb");
    studio.new_scene(Space::ThreeD, "Yard", 32);
    assert_eq!(studio.last_error_banner, None);
    studio.selected_entity = None;
    (project, studio)
}

fn side_panels() -> Window {
    Window::new(
        |ui, _, studio, state| {
            draw_entity_hierarchy(ui, studio);
            draw_inspector_panel(ui, studio, state, egui::TextureId::default());
        },
        vec2(460., 3200.),
    )
}

fn shown(window: &Window, text: &str) -> bool {
    !window
        .rects_where(|l, v, _| l == text || v == Some(text))
        .is_empty()
}

fn component(studio: &StudioState, id: SceneEntityId, name: &str) -> Value {
    studio.doc.entity(id).unwrap().components[name].clone()
}

fn position(studio: &StudioState, id: SceneEntityId) -> [f64; 3] {
    let t = studio.resolve_effective_components(id).unwrap()["engine.transform"].clone();
    let n = |v: &Value| v.as_f64().unwrap();
    [n(&t["xy"][0]), n(&t["xy"][1]), n(&t["z"])]
}

/// Each kind of object is added at a height that suits it, as one undoable step that holds only
/// what the 3D map can use.
#[test]
fn objects_are_added_to_a_3d_map_by_hand() {
    let (_project, mut studio) = yard();
    let mut window = side_panels();
    window.wait(&mut studio, 2);
    let before = studio.doc.clone();
    for (label, holds, height) in [
        ("Box", Some(MESH), 0.5),
        ("Light", Some(LIGHT), 4.0),
        ("Camera", Some(CAMERA), 1.5),
        ("Empty object", None, 0.0),
    ] {
        window.click(&mut studio, "+ Add object");
        window.click(&mut studio, label);
        assert_eq!(studio.last_error_banner, None, "{label}");
        let id = studio.selected_entity.unwrap();
        assert_eq!(studio.doc.entities.len(), before.entities.len() + 1);
        assert_eq!(position(&studio, id)[1], height, "{label}");
        let resolved = studio.resolve_effective_components(id).unwrap();
        for kind in [MESH, LIGHT, CAMERA] {
            assert_eq!(resolved.contains_key(kind), holds == Some(kind), "{label}");
        }
        let map = |doc: &SceneDocument| (doc.entities.clone(), doc.properties.clone());
        assert!(studio.undo().unwrap().is_some());
        assert_eq!(map(&studio.doc), map(&before), "{label}");
    }
}

/// The Inspector offers what the map's space has: 3D fields and components, and no 2D cards.
#[test]
fn the_inspector_of_a_3d_map_offers_only_what_3d_uses() {
    let (_project, mut studio) = yard();
    let mut window = side_panels();
    window.wait(&mut studio, 2);
    assert!(!shown(&window, "Play x2 · movement sandbox"));
    assert!(!shown(&window, "Add Game projection"));
    // The map's space is shown, and nothing offers to add, change or remove it.
    assert!(shown(&window, "3D") && shown(&window, "Space is set at creation"));
    assert!(!shown(&window, "Add Space"));

    let id = studio.add_object_3d("Post", None, 0.0).unwrap();
    window.wait(&mut studio, 2);
    for two_d in [
        "Add NPC brain",
        "Add cutscene timeline",
        "Make destructible",
    ] {
        assert!(!shown(&window, two_d), "{two_d}");
    }
    window.click(&mut studio, "Add component");
    let offered: Vec<_> = studio
        .registry
        .iter()
        .filter(|d| shown(&window, d.display_name) && d.stable_id != "engine.name")
        .filter(|d| d.stable_id != "engine.transform")
        .collect();
    assert!(offered.iter().any(|d| d.stable_id == LIGHT));
    for desc in offered {
        assert!(desc.check_add(Space::ThreeD).is_ok(), "{}", desc.stable_id);
    }
    window.click(&mut studio, "3D Light");
    assert_eq!(studio.last_error_banner, None);
    assert!(
        studio
            .doc
            .entity(id)
            .unwrap()
            .components
            .contains_key(LIGHT)
    );
    assert!(studio.undo().unwrap().is_some());
    assert!(
        !studio
            .doc
            .entity(id)
            .unwrap()
            .components
            .contains_key(LIGHT)
    );
}

/// A model path is typed a letter at a time: what is not a path yet stays in the box with the
/// reason, the map keeps its value, and the finished path is written.
#[test]
fn a_model_path_can_be_typed_or_chosen() {
    let (_project, mut studio) = yard();
    let id = studio.add_object_3d("Crate", Some(MESH), 0.5).unwrap();
    let mut window = side_panels();
    window.wait(&mut studio, 2);
    let revision = studio.undo.revision();
    let boxes = window.rects_where(|_, v, input| input && v == Some(""));
    let [model] = boxes.as_slice() else {
        panic!("one empty box: {boxes:?}");
    };
    window.click_at(&mut studio, model.center(), egui::PointerButton::Primary);
    for part in ["mod", "els/crate", ".gl"] {
        window.type_text(&mut studio, part);
        window.wait(&mut studio, 1);
        assert_eq!(studio.undo.revision(), revision, "{part}");
        assert_eq!(studio.last_error_banner, None);
    }
    assert!(shown(&window, "models/crate.gl"));
    assert!(shown(&window, "Put back"));
    window.type_text(&mut studio, "b");
    window.wait(&mut studio, 1);
    assert_eq!(component(&studio, id, MESH)["glb"], "models/crate.glb");
    assert!(!shown(&window, "Put back"));

    // Put back returns to the stored path.
    window.type_text(&mut studio, "x");
    window.wait(&mut studio, 1);
    window.click(&mut studio, "Put back");
    window.wait(&mut studio, 1);
    assert!(!shown(&window, "models/crate.glbx"));
    assert_eq!(component(&studio, id, MESH)["glb"], "models/crate.glb");

    // Choosing one sets the shape with the file, and one Undo takes both back.
    let other = studio.add_object_3d("Other", Some(MESH), 0.5).unwrap();
    let before = studio.doc.entity(other).unwrap().clone();
    window.wait(&mut studio, 2);
    window.click(&mut studio, "Choose model…");
    window.click(&mut studio, "models/crate.glb");
    assert_eq!(studio.last_error_banner, None);
    let mesh = component(&studio, other, MESH);
    assert_eq!(
        (&mesh["source"], &mesh["glb"]),
        (&json!("glb"), &json!("models/crate.glb"))
    );
    assert!(studio.undo().unwrap().is_some());
    assert_eq!(*studio.doc.entity(other).unwrap(), before);
}

/// Only prefabs of the map's space are offered, and one goes on the ground where it is put.
#[test]
fn a_3d_prefab_is_placed_on_the_ground() {
    let (_project, mut studio) = yard();
    let post = json!({
        "schema_version": 3, "space": "3d", "prefab_id": "post", "display_name": "Post",
        "category": "Props", "components": {"engine.transform": {}},
    });
    let post = engine_scene::PrefabDocument::from_json(&post.to_string()).unwrap();
    studio.prefabs.register(post);
    let listed: Vec<_> = studio.place_listed_prefabs();
    assert_eq!(
        listed.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(),
        ["post"]
    );

    let id = studio.place_prefab_on_ground("post", [1.1, -2.4]).unwrap();
    assert_eq!(position(&studio, id), [1.0, 0.0, -2.5]);
    studio.snap_to_grid = false;
    let id = studio
        .place_prefab_on_ground("post", [1.5, -2.375])
        .unwrap();
    assert_eq!(position(&studio, id), [1.5, 0.0, -2.375]);
    let before = studio.doc.clone();
    assert!(
        studio
            .place_prefab_on_ground("npc.ranger", [0.0, 0.0])
            .is_err()
    );
    assert_eq!(studio.doc, before);

    // The middle of the view is the point the camera orbits; above the horizon there is none.
    let rect = Rect::from_min_size(egui::Pos2::ZERO, vec2(800., 600.));
    let [x, z] = studio.ground_in_view();
    let hit = crate::gizmo3d_ui::ground_under_pointer(&studio, rect, rect.center()).unwrap();
    if studio.rig_3d().focus_m[1] == 0.0 {
        assert!(
            (hit[0] - x).abs() < 1e-3 && (hit[1] - z).abs() < 1e-3,
            "{hit:?}"
        );
    }
    let outside = egui::pos2(900., 300.);
    assert!(crate::gizmo3d_ui::ground_under_pointer(&studio, rect, outside).is_none());
    studio.doc = SceneDocument::new_template("Flat", 16);
    assert!(crate::gizmo3d_ui::ground_under_pointer(&studio, rect, rect.center()).is_none());
}

/// Selecting an object writes nothing, whatever its defaults are rounded to in the Inspector.
#[test]
fn looking_at_an_object_edits_nothing() {
    let (_project, mut studio) = yard();
    // Off every step a slider's rail has, as a drag without snap leaves it.
    let edits: Vec<_> = [
        ("engine.transform", "xy", json!([1.234_567, -0.765_432])),
        ("engine.transform", "z", json!(1.234_567)),
        ("engine.transform", "scale_z", json!(0.123_456)),
        (CAMERA, "exposure", json!(0.053_217)),
    ]
    .into_iter()
    .map(
        |(component, field, value)| engine_scene::command_bus::SceneEdit::Set {
            entity: *studio.doc.entities.keys().next().unwrap(),
            component: component.into(),
            field: field.into(),
            value,
        },
    )
    .collect();
    for edit in edits {
        edit.execute(
            &mut studio.undo,
            &mut studio.doc,
            &studio.registry,
            &studio.prefabs,
            None,
        )
        .unwrap();
    }
    let mut window = side_panels();
    let ids: Vec<_> = studio.doc.entities.keys().copied().collect();
    let before = (studio.doc.clone(), studio.undo.revision());
    for id in ids {
        studio.select_entity(Some(id), false);
        window.wait(&mut studio, 3);
        // Tab through every box: leaving one parses its text again.
        for _ in 0..60 {
            window.key(&mut studio, Key::Tab, egui::Modifiers::NONE);
        }
        assert!(
            before == (studio.doc.clone(), studio.undo.revision()),
            "{id:?}"
        );
        assert_eq!(studio.last_error_banner, None);
    }
}

fn whole_window() -> Window {
    Window::new(
        |ui, _, studio, state| {
            let none = egui::TextureId::default();
            draw_studio_ui(ui, studio, state, none, none, 0.0);
        },
        vec2(1600., 900.),
    )
}

/// A new 3D map is chosen in the New Scene window, and is the map MCP's `new_scene` writes.
#[test]
fn a_3d_map_is_made_from_the_new_scene_window() {
    let project = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.files.project_root = Some(project.path().to_owned());
    studio.open_modal(StudioModal::NewScene {
        space: Space::TwoD,
        name: "Yard".into(),
        tile_size: 32,
        refused: None,
    });
    let mut window = Window::new(
        |_, ctx, studio, state| draw_active_modal(ctx, studio, state),
        vec2(900., 700.),
    );
    window.wait(&mut studio, 2);
    assert!(shown(&window, "Logical Tile Size:"));
    window.click(&mut studio, "3D");
    window.wait(&mut studio, 2);
    assert!(!shown(&window, "Logical Tile Size:"));
    window.click(&mut studio, "Create Scene");
    assert_eq!((&studio.modal, &studio.last_error_banner), (&None, &None));
    let expected = engine_scene::starter::maps::blank_3d("Yard", &studio.registry).unwrap();
    assert_eq!(studio.doc, expected);
}

/// Play and Export are off on a 3D map, whoever asks, and say the reason MCP gives. The
/// first-steps card says which of its steps need a 2D map.
#[test]
fn a_3d_map_offers_no_play_or_export_and_says_why() {
    let (_project, mut studio) = yard();
    let reason = studio.no_game_reason().unwrap();
    assert!(reason.contains("3D"), "{reason}");
    studio.set_workspace(StudioPatch {
        first_steps: Some(true),
        ..Default::default()
    });
    assert_eq!(studio.last_error_banner, None);
    let mut window = whole_window();
    window.wait(&mut studio, 3);
    assert!(shown(&window, "Painting and Play need a 2D map."));
    studio.execute_command_action(CommandAction::TogglePlayStop);
    assert!(studio.pie.is_none());
    let banner = studio.last_error_banner.as_deref().unwrap_or_default();
    assert!(banner.contains(&reason), "{banner}");

    studio.new_scene(Space::TwoD, "Flat", 32);
    assert_eq!(studio.no_game_reason(), None);
    window.wait(&mut studio, 3);
    assert!(!shown(&window, "Painting and Play need a 2D map."));
}

/// A placed 3D prefab is an object like any other: it has a gizmo, and a problem with it brings
/// it into view.
#[test]
fn a_placed_3d_prefab_has_a_gizmo_and_can_be_framed() {
    let (_project, mut studio) = yard();
    let post = json!({
        "schema_version": 3, "space": "3d", "prefab_id": "post", "display_name": "Post",
        "category": "Props", "components": {"engine.transform": {"z": 0.0}},
    });
    let post = engine_scene::PrefabDocument::from_json(&post.to_string()).unwrap();
    studio.prefabs.register(post);
    let id = studio.place_prefab_on_ground("post", [40.0, 7.5]).unwrap();
    let target = engine_scene::viewport::gizmo3d::resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        Space::ThreeD,
        id,
    )
    .unwrap();
    assert_eq!(target.position_m.to_array(), [40.0, 0.0, 7.5]);

    studio.selected_entity = None;
    studio.problems = vec![engine_scene::ValidationProblem {
        severity: ProblemSeverity::Warning,
        message: "Look here".into(),
        entity: Some(id),
        asset_ref: None,
        code: None,
        diagnostic: None,
        asset_kind: None,
        parameter: None,
        material: None,
        size: None,
        finding: None,
    }];
    studio.focus_problem(0);
    assert_eq!(studio.last_error_banner, None);
    assert_eq!(studio.selected_entity, Some(id));
    let focus = studio.rig_3d().focus_m;
    assert!(
        (focus[0] - 40.0).abs() < 1e-3 && (focus[2] - 7.5).abs() < 1e-3,
        "{focus:?}"
    );
}

/// A number typed into a box is the number stored, whatever steps its slider has, and typing it is
/// one step to undo.
#[test]
fn a_typed_number_is_stored_as_typed() {
    let (_project, mut studio) = yard();
    let id = *studio.doc.entities.keys().next().unwrap();
    studio.select_entity(Some(id), false);
    let mut window = side_panels();
    window.wait(&mut studio, 2);
    for (component, field, from, typed, stored) in [
        ("engine.transform", "z", 77.0, "1.25", 1.25),
        ("engine.transform", "scale_z", 78.0, "0.1", 0.1),
        ("engine.transform", "scale_z", 78.0, "0.3", 0.3),
        (CAMERA, "exposure", 57.0, "0.05", 0.05),
        // Out of range is brought into it.
        (CAMERA, "exposure", 57.0, "900", 64.0),
    ] {
        let edit = engine_scene::command_bus::SceneEdit::Set {
            entity: id,
            component: component.into(),
            field: field.into(),
            value: json!(from),
        };
        edit.execute(
            &mut studio.undo,
            &mut studio.doc,
            &studio.registry,
            &studio.prefabs,
            None,
        )
        .unwrap();
        window.wait(&mut studio, 2);
        let before = studio.doc.clone();
        let text = format!("{from}");
        let at = window
            .rects_where(|_, v, _| v.is_some_and(|v| v == text || v == format!("{text}.0")))
            .last()
            .unwrap_or_else(|| panic!("no box shows {text}"))
            .center();
        window.click_at(&mut studio, at, egui::PointerButton::Primary);
        for key in typed.chars() {
            window.type_text(&mut studio, &key.to_string());
            window.wait(&mut studio, 1);
        }
        window.key(&mut studio, Key::Enter, egui::Modifiers::NONE);
        window.wait(&mut studio, 2);
        let now = studio.resolve_effective_components(id).unwrap();
        assert_eq!(now[component][field], json!(stored), "{field} {typed}");
        assert_eq!(studio.last_error_banner, None, "{field} {typed}");
        assert!(studio.undo().unwrap().is_some());
        assert_eq!(studio.doc, before, "{field} {typed}");
    }
}

/// The whole window on a 3D map shows no tile, layer or 2D view control, its zoom buttons move the
/// 3D camera, and the 2D map opened after it has its Tiles tab back.
#[test]
fn a_3d_map_shows_no_2d_controls() {
    let (_project, mut studio) = yard();
    studio.simple_tab = SimpleTab::Tiles;
    studio.bottom_tab = BottomTab::TilePalette;
    let mut window = whole_window();
    window.wait(&mut studio, 3);
    for two_d in [
        "Tiles",
        "Layers",
        "Tile palette",
        "Tile grid (H)",
        "Top down",
        "200%",
    ] {
        assert!(!shown(&window, two_d), "{two_d}");
    }
    assert!(!shown(&window, &studio.active_layer));

    window.click(&mut studio, "Place");
    window.wait(&mut studio, 2);
    assert_eq!(studio.simple_tab, SimpleTab::Place);
    assert!(shown(&window, "Place objects") && !shown(&window, "Layers"));
    window.click(&mut studio, "Inspect");
    let id = studio.add_object_3d("Post", None, 0.0).unwrap();
    window.wait(&mut studio, 2);
    assert!(shown(&window, &format!("Object · #{}", id.0)));

    studio.execute_command_action(CommandAction::ToggleUiMode);
    window.wait(&mut studio, 2);
    assert!(!shown(&window, "Tile palette"));
    assert_eq!(
        studio.controls().drawer,
        engine_scene::viewport::studio::Drawer::Problems
    );

    window.click(&mut studio, "3D view");
    window.wait(&mut studio, 2);
    assert!(shown(&window, "Ground grid") && shown(&window, "Undo view change"));
    for two_d in [
        "Collision",
        "Entity bounds",
        "Camera frame",
        "Tile grid",
        "Isometric",
    ] {
        assert!(!shown(&window, two_d), "{two_d}");
    }
    window.click(&mut studio, "3D view");

    let (far, zoom) = (studio.rig_3d().distance_m, studio.camera().zoom_index);
    window.click(&mut studio, "Zoom in");
    let near = studio.rig_3d().distance_m;
    assert!(near < far, "{near} {far}");
    assert_eq!(studio.camera().zoom_index, zoom);
    window.wait(&mut studio, 2);
    assert!(shown(&window, &format!("{near:.1} m")));
    window.click(&mut studio, "Zoom out");
    assert!(studio.rig_3d().distance_m > near);
    assert_eq!(studio.last_error_banner, None);

    let view = (studio.view_revision(), studio.active_layer.clone());
    for entry in crate::state::STUDIO_COMMANDS {
        if entry.action.needs_2d_map() {
            studio.last_error_banner = None;
            studio.execute_command_action(entry.action);
            assert!(studio.last_error_banner.is_some(), "{}", entry.label);
        }
    }
    assert_eq!((studio.view_revision(), studio.active_layer.clone()), view);

    studio.simple_tab = SimpleTab::Tiles;
    studio.execute_command_action(CommandAction::ToggleGrid);
    studio.new_scene(Space::TwoD, "Flat", 32);
    window.wait(&mut studio, 3);
    assert_eq!(studio.simple_tab, SimpleTab::Tiles);
    assert!(shown(&window, "Tiles") && shown(&window, "Layers"));
}

/// Every text the 3D view paints, drawn as it is when the shaded picture is behind it.
fn painted(studio: &mut StudioState) -> Vec<String> {
    let ctx = egui::Context::default();
    crate::theme::install_studio_fonts(&ctx);
    let mut state = StudioUiInteraction::new();
    let none = egui::TextureId::default();
    state.renderer3d_tex_id = Some(none);
    let mut texts = Vec::new();
    for _ in 0..3 {
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, vec2(1600., 900.))),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            draw_studio_ui(ui, studio, &mut state, none, none, 0.0);
        });
        out.textures_delta.clear();
        texts = out
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
                _ => None,
            })
            .collect();
    }
    texts
}

/// A light and a camera show as plain boxes, so the 3D view names them: also when a prefab holds
/// the component, and when the outlines are off. Other objects are named only when selected.
#[test]
fn the_3d_view_names_lights_and_cameras() {
    let (_project, mut studio) = yard();
    let mut lamp = engine_scene::PrefabDocument::new_3d("lamp", "Lamp", "Props");
    lamp.components
        .insert("engine.light3d".into(), json!({"kind": "point"}));
    studio.prefabs.register(lamp);
    let lamp = studio.place_prefab_on_ground("lamp", [1.0, 0.0]).unwrap();
    let post = studio.add_object_3d("Post", None, 0.0).unwrap();
    studio.selected_entity = None;
    for outlines in [true, false] {
        let renderer = engine_scene::viewport::Renderer3dPatch {
            wireframe_overlay: Some(outlines),
            ..Default::default()
        };
        let revision = studio.view_revision();
        studio
            .apply_viewport(
                &[engine_scene::viewport::ViewportOp::SetRenderer3d { renderer }],
                revision,
                false,
            )
            .unwrap();
        let texts = painted(&mut studio);
        let named = |name: String| texts.contains(&name);
        assert!(
            named(format!("lamp · #{}", lamp.0)),
            "{outlines}: {texts:?}"
        );
        assert!(
            texts.iter().any(|t| t.starts_with("Light · #"))
                && texts.iter().any(|t| t.starts_with("Camera · #")),
            "{outlines}: {texts:?}"
        );
        assert!(!named(format!("Post · #{}", post.0)), "{outlines}");
    }
    studio.selected_entity = Some(post);
    assert!(painted(&mut studio).contains(&format!("Post · #{}", post.0)));
}
