//! Editing a 3D map by hand, through the panels Studio draws.
use super::place_browser_tests::Window;
use super::*;
use engine_scene::SceneDocument;
use engine_scene::scene3d::{CAMERA, LIGHT, MESH};

/// Studio with a new 3D map in a project that holds one model file.
fn yard() -> (tempfile::TempDir, StudioState) {
    let project = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.files.project_root = Some(project.path().to_owned());
    studio.files.register_model3d_entry("models/crate.glb");
    studio.doc = engine_scene::starter::maps::blank_3d("Yard", &studio.registry).unwrap();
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
    assert!(!shown(&window, "Add Projection"));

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
