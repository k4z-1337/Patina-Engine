//! Studio 3D viewport gizmos (`Translate` / `Rotate` / `Scale`, `Local` / `World`, coalesced
//! undo/redo, `Escape` mid-drag cancel) and `.glb` 3D Model Inspector integration tests (`E4`).
#![cfg(not(target_family = "wasm"))]

use egui::{Pos2, Rect, vec2};
use engine_editor::gizmo3d_ui::{
    cancel_gizmo_drag_3d, current_gizmo_visual_3d, finish_gizmo_drag_3d, pick_entity_3d_at,
    project_pointer_to_2d_plane_in_3d_view, try_begin_gizmo_drag_3d, update_gizmo_drag_3d,
};
use engine_editor::glb_inspector::load_project_glb_preview;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_editor::{CommandAction, GizmoSpace, ProjectItemKind, StudioState, StudioTool};
use engine_scene::SceneEntityId;
use engine_scene::command_bus::SceneEdit;
use engine_scene::project_files::OpenTabKind;
use engine_scene::registry::{ComponentDescriptor, EditPolicy, FieldKind, FieldSpec, Spaces};
use engine_scene::viewport::ViewportOp;
use engine_scene::viewport::gizmo3d::{
    GizmoAxis3d, GizmoHandle3d, document_space, resolve_entity_transform_3d,
};
use glam::DVec2;
use serde_json::{Value, json};

const TEST_3D_COMP: &str = "test.transform3d";

static TEST_3D_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "position_m",
        label: "Position (m)",
        kind: FieldKind::Vec3 {
            min: Some(-10_000.0),
            max: Some(10_000.0),
        },
        edit: EditPolicy::Editable,
        tooltip: "3D position in metres",
        default_value: || json!([0.0, 0.0, 0.0]),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "rotation",
        label: "Rotation",
        kind: FieldKind::Quat,
        edit: EditPolicy::Editable,
        tooltip: "Unit quaternion [x, y, z, w]",
        default_value: || json!([0.0, 0.0, 0.0, 1.0]),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "scale",
        label: "Scale",
        kind: FieldKind::Vec3 {
            min: Some(0.001),
            max: Some(1_000.0),
        },
        edit: EditPolicy::Editable,
        tooltip: "3D scale",
        default_value: || json!([1.0, 1.0, 1.0]),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "mesh_asset",
        label: "Mesh Asset",
        kind: FieldKind::Asset { kind: "glb" },
        edit: EditPolicy::Editable,
        tooltip: "Authored .glb model path",
        default_value: || json!("models/crate.glb"),
        ..FieldSpec::BASE
    },
];

fn default_test_3d_json() -> Value {
    json!({
        "position_m": [0.0, 0.0, 0.0],
        "rotation": [0.0, 0.0, 0.0, 1.0],
        "scale": [1.0, 1.0, 1.0],
        "mesh_asset": "models/crate.glb"
    })
}

static TEST_3D_DESC: ComponentDescriptor = ComponentDescriptor {
    stable_id: TEST_3D_COMP,
    display_name: "Transform 3D",
    category: "3D",
    spaces: Spaces::Any,
    edit: EditPolicy::Editable,
    fields: TEST_3D_FIELDS,
    default_json: default_test_3d_json,
    apply_to_entity: |_, _, _| Ok(()),
    ..ComponentDescriptor::BASE
};

fn build_minimal_triangle_glb(with_skin: bool) -> Vec<u8> {
    let positions: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.5, -1.0]];
    let indices: [u16; 3] = [0, 1, 2];
    let mut bin = Vec::new();
    for p in positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_offset = bin.len();
    for idx in indices {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let mut root = json!({
        "asset": { "version": "2.0", "generator": "patina-e4-studio-test" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "name": "CrateRoot", "mesh": 0, "translation": [0.0, 0.5, 0.0] }],
        "meshes": [{
            "name": "CrateMesh",
            "primitives": [{
                "attributes": { "POSITION": 0 },
                "indices": 1,
                "material": 0
            }]
        }],
        "materials": [{
            "name": "CrateWood",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.6, 0.35, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.85
            }
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": 6 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0.0, 0.0, -1.0],
                "max": [2.0, 1.5, 0.0]
            },
            {
                "bufferView": 1,
                "componentType": 5123,
                "count": 3,
                "type": "SCALAR"
            }
        ]
    });
    if with_skin {
        root["skins"] = json!([{ "joints": [0] }]);
    }

    let mut json_bytes = serde_json::to_vec(&root).unwrap();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&u32::try_from(total_len).unwrap().to_le_bytes());
    glb.extend_from_slice(&u32::try_from(json_bytes.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&u32::try_from(bin.len()).unwrap().to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn setup_3d_studio() -> (StudioState, SceneEntityId) {
    let mut studio = StudioState::new_with_sample();
    studio.registry.register(TEST_3D_DESC);
    studio.doc.entities.clear();
    let entity = SceneEntityId(99);
    studio.doc.entities.insert(
        entity,
        engine_scene::EntityRecord {
            id: entity,
            extra: Default::default(),
            prefab: None,
            components: [(TEST_3D_COMP.to_owned(), default_test_3d_json())]
                .into_iter()
                .collect(),
        },
    );
    studio.select_entity(Some(entity), false);
    studio.snap_to_grid = false;
    (studio, entity)
}

#[test]
fn studio_3d_gizmo_translate_rotate_scale_coalesce_undo_and_escape_cancel() {
    let (mut studio, entity) = setup_3d_studio();
    let mut ui_state = StudioUiInteraction::default();
    let rect = Rect::from_min_size(Pos2::new(100.0, 80.0), vec2(800.0, 520.0));

    // 1. Activate 3D Move/Translate tool via CommandAction -> shared view history updates!
    let view_rev_0 = studio.view_revision();
    studio.execute_command_action(CommandAction::ToggleView3d);
    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Move));
    assert!(studio.view_3d_active());
    assert!(studio.view_revision() > view_rev_0);

    // Ray-picking hits the 3D entity at the viewport center.
    let center = DVec2::new(f64::from(rect.center().x), f64::from(rect.center().y));
    assert_eq!(pick_entity_3d_at(&studio, rect, center), Some(entity));

    // Grab the +X axis handle and drag across 12 frames -> coalesced into ONE undo entry!
    let visual = current_gizmo_visual_3d(&studio, rect).expect("projected 3D translate gizmo");
    let x_ax = visual
        .axes
        .iter()
        .find(|a| a.axis == GizmoAxis3d::X)
        .unwrap();
    let grab_x = x_ax.origin_screen.lerp(x_ax.tip_screen, 0.8);
    assert_eq!(
        visual.hit_test(grab_x, 8.0),
        Some(GizmoHandle3d::Axis(GizmoAxis3d::X))
    );

    let undo_before = studio.undo.undo_len();
    assert!(try_begin_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        grab_x
    ));
    let axis_dir = (x_ax.tip_screen - x_ax.origin_screen).normalize();
    for step in 1..=12 {
        let pt = grab_x + axis_dir * (f64::from(step) * 5.0);
        update_gizmo_drag_3d(&mut studio, &mut ui_state, rect, pt, false);
    }
    finish_gizmo_drag_3d(&mut studio, &mut ui_state);

    assert_eq!(studio.undo.undo_len(), undo_before + 1);
    let after_translate = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap();
    assert!(
        after_translate.position_m.x > 0.25,
        "entity moved along +X: {:?}",
        after_translate.position_m
    );
    assert!(after_translate.position_m.y.abs() < 1e-4);
    assert!(after_translate.position_m.z.abs() < 1e-4);

    // Single Ctrl+Z undoes the entire 12-frame 3D translate gesture; Redo restores it!
    studio.undo().unwrap();
    let undone_pos = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap()
    .position_m;
    assert!(undone_pos.length() < 1e-5);
    studio.redo().unwrap();
    let redone_pos = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap()
    .position_m;
    assert!((redone_pos - after_translate.position_m).length() < 1e-5);

    // 2. Switch to Rotate (`R`), drag Y ring, then press Escape mid-drag -> reverts ONLY the live drag!
    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Rotate));
    assert_eq!(studio.active_tool, StudioTool::Rotate);
    let rot_vis = current_gizmo_visual_3d(&studio, rect).expect("projected 3D rotate gizmo");
    let y_ring = rot_vis
        .rings
        .iter()
        .find(|r| r.axis == GizmoAxis3d::Y)
        .unwrap();
    let (seg_a, seg_b) = y_ring.segments_screen[y_ring.segments_screen.len() / 3];
    let ring_grab = seg_a.lerp(seg_b, 0.5);
    let ring_tan = (seg_b - seg_a).normalize();

    assert!(try_begin_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        ring_grab
    ));
    for step in 1..=8 {
        update_gizmo_drag_3d(
            &mut studio,
            &mut ui_state,
            rect,
            ring_grab + ring_tan * (f64::from(step) * 8.0),
            false,
        );
    }
    let mid_rot = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap()
    .rotation_xyzw;
    assert!(
        (mid_rot[3] - 1.0).abs() > 1e-3,
        "entity rotated during drag: {mid_rot:?}"
    );

    // Cancel via Escape -> reverts live drag AND leaves `redo_len() == 0`!
    assert!(cancel_gizmo_drag_3d(&mut studio, &mut ui_state));
    assert_eq!(
        studio.undo.redo_len(),
        0,
        "Esc cancel must not push cancelled half-drag onto Redo"
    );
    let cancelled_t = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap();
    assert!(
        (cancelled_t.rotation_xyzw[3] - 1.0).abs() < 1e-5,
        "Escape restored pre-drag identity rotation: {:?}",
        cancelled_t.rotation_xyzw
    );
    assert!(
        (cancelled_t.position_m - after_translate.position_m).length() < 1e-5,
        "Earlier translate edit remained intact after Escape cancel"
    );

    // 3. Switch to Scale (`T`) + toggle GizmoSpace (`X`) -> uniform center scale coalesces & undoes cleanly!
    assert_eq!(studio.gizmo_space, GizmoSpace::Local);
    studio.execute_command_action(CommandAction::ToggleGizmoSpace);
    assert_eq!(studio.gizmo_space, GizmoSpace::World);
    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Scale));
    let scale_vis = current_gizmo_visual_3d(&studio, rect).expect("projected 3D scale gizmo");
    let c_grab = scale_vis.origin_screen;
    let undo_before_scale = studio.undo.undo_len();
    assert!(try_begin_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        c_grab
    ));
    for step in 1..=6 {
        update_gizmo_drag_3d(
            &mut studio,
            &mut ui_state,
            rect,
            c_grab + DVec2::new(f64::from(step) * 12.0, 0.0),
            false,
        );
    }
    finish_gizmo_drag_3d(&mut studio, &mut ui_state);
    assert_eq!(studio.undo.undo_len(), undo_before_scale + 1);
    let scaled = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap()
    .scale;
    assert!(
        scaled.x > 1.2 && (scaled.x - scaled.y).abs() < 1e-5 && (scaled.y - scaled.z).abs() < 1e-5
    );

    // 4. Shared undoable 3D camera (`ResetCameraView` / `Home` -> `ViewportOp::SetCamera3d`,
    //    `#5470` Item 1): framing selection advances `view_revision` and undoes via `ViewportOp::Undo`!
    let cam_before_home = studio.rig_3d().state();
    let vrev_before_home = studio.view_revision();
    studio.execute_command_action(CommandAction::ResetCameraView);
    assert!(studio.view_revision() > vrev_before_home);
    assert_ne!(studio.rig_3d().state(), cam_before_home);
    studio
        .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
        .unwrap();
    assert_eq!(studio.rig_3d().state(), cam_before_home);

    // 5. Multi-entry `Escape` cancel when an unrelated foreign edit lands mid-drag (`#5470` Item 4):
    let other_entity = SceneEntityId(100);
    studio.doc.entities.insert(
        other_entity,
        engine_scene::EntityRecord {
            id: other_entity,
            extra: Default::default(),
            prefab: None,
            components: [(
                TEST_3D_COMP.to_owned(),
                json!({
                    "position_m": [4.0, 0.0, 0.0],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "scale": [1.0, 1.0, 1.0],
                    "mesh_asset": "models/crate.glb"
                }),
            )]
            .into_iter()
            .collect(),
        },
    );
    studio.select_entity(Some(entity), false);
    studio.execute_command_action(CommandAction::SelectTool(StudioTool::Move));
    let pos_before_multi_cancel = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap()
    .position_m;
    let vis_m = current_gizmo_visual_3d(&studio, rect).unwrap();
    let x_ax_m = vis_m
        .axes
        .iter()
        .find(|a| a.axis == GizmoAxis3d::X)
        .unwrap();
    let grab_m = x_ax_m.origin_screen.lerp(x_ax_m.tip_screen, 0.75);
    let dir_m = (x_ax_m.tip_screen - x_ax_m.origin_screen).normalize();
    assert!(try_begin_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        grab_m
    ));
    update_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        grab_m + dir_m * 18.0,
        false,
    );

    // Foreign actor edits `other_entity` mid-drag, splitting Studio's drag across 2 undo entries!
    studio.undo.set_actor("stdio:helper");
    SceneEdit::Set {
        entity: other_entity,
        component: TEST_3D_COMP.to_owned(),
        field: "position_m".to_owned(),
        value: json!([4.0, 3.0, 0.0]),
    }
    .execute(
        &mut studio.undo,
        &mut studio.doc,
        &studio.registry,
        &studio.prefabs,
        None,
    )
    .unwrap();
    studio.undo.set_actor(engine_scene::actor::STUDIO);

    // Frame 2 of Studio's drag creates a second `UndoStack` entry for this gesture.
    update_gizmo_drag_3d(
        &mut studio,
        &mut ui_state,
        rect,
        grab_m + dir_m * 36.0,
        false,
    );
    assert_eq!(
        ui_state
            .gizmo3d
            .active_drag
            .as_ref()
            .unwrap()
            .undo_entry_ids
            .len(),
        2
    );

    // `Escape` reverts BOTH drag entries while preserving `stdio:helper`'s edit and `redo_len == 0`!
    assert!(cancel_gizmo_drag_3d(&mut studio, &mut ui_state));
    assert_eq!(studio.undo.redo_len(), 0);
    let pos_after_multi_cancel = resolve_entity_transform_3d(
        &studio.doc,
        &studio.registry,
        &studio.prefabs,
        document_space(&studio.doc),
        entity,
    )
    .unwrap()
    .position_m;
    assert!((pos_after_multi_cancel - pos_before_multi_cancel).length() < 1e-5);
    assert_eq!(
        studio.doc.entities[&other_entity].components[TEST_3D_COMP]["position_m"],
        json!([4.0, 3.0, 0.0])
    );

    // 6. Out-of-bounds entity (`> 10,000 m`) is skipped by `pick_with_report` without disabling
    //    3D picking (`#5470` Item 6), and `Enter` / 2D cursor actions are blocked in 3D view
    //    (`#5470` Items 5 & 11)!
    let far_entity = SceneEntityId(101);
    studio.doc.entities.insert(
        far_entity,
        engine_scene::EntityRecord {
            id: far_entity,
            extra: Default::default(),
            prefab: None,
            components: [(
                TEST_3D_COMP.to_owned(),
                json!({
                    "position_m": [50_000.0, 0.0, 0.0],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "scale": [1.0, 1.0, 1.0],
                    "mesh_asset": "models/crate.glb"
                }),
            )]
            .into_iter()
            .collect(),
        },
    );
    studio.select_entity(Some(other_entity), false);
    studio.execute_command_action(CommandAction::ResetCameraView);
    assert_eq!(pick_entity_3d_at(&studio, rect, center), Some(other_entity));
    assert!(project_pointer_to_2d_plane_in_3d_view(&studio, rect, rect.center()).is_some());

    let entity_count_before_enter = studio.doc.entities.len();
    studio.apply_keyboard_map_action().unwrap();
    assert_eq!(
        studio.doc.entities.len(),
        entity_count_before_enter,
        "2D keyboard cursor action must not spawn at hidden cursor_tile in 3D view"
    );

    // 7. Rapid 3D wheel dolly ticks coalesce into a single `viewport.undo` entry (`#5486` Item 7)!
    let dist_before_wheel = studio.rig_3d().distance_m;
    let ctx = egui::Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    for frame in 0..5 {
        let mut raw = egui::RawInput {
            screen_rect: Some(rect),
            time: Some(1.0 + f64::from(frame) * 0.05),
            ..Default::default()
        };
        raw.events.push(egui::Event::PointerMoved(rect.center()));
        if frame > 0 {
            raw.events.push(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                delta: egui::vec2(0.0, 24.0),
                modifiers: egui::Modifiers::NONE,
            });
        }
        let mut out = ctx.run_ui(raw, |ui| {
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            let ui_ctx = ui.ctx().clone();
            engine_editor::gizmo3d_ui::draw_viewport_stage_3d(
                ui,
                &ui_ctx,
                rect,
                &response,
                &mut studio,
                &mut ui_state,
            );
        });
        out.textures_delta.clear();
    }
    assert!(
        studio.rig_3d().distance_m < dist_before_wheel * 0.65,
        "4 wheel ticks dollied closer (0.88^4 ≈ 0.60x): {} vs {}",
        studio.rig_3d().distance_m,
        dist_before_wheel
    );
    studio
        .apply_viewport(
            &[engine_scene::viewport::ViewportOp::Undo {}],
            studio.view_revision(),
            false,
        )
        .unwrap();
    assert!(
        (studio.rig_3d().distance_m - dist_before_wheel).abs() < 1e-9,
        "one viewport.undo reverts the coalesced wheel dolly burst: {} vs {}",
        studio.rig_3d().distance_m,
        dist_before_wheel
    );
}

#[test]
fn studio_files_and_glb_inspector_tab_render_valid_and_refused_glb_models() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);

    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(
        root.join("models/crate.glb"),
        build_minimal_triangle_glb(false),
    )
    .unwrap();
    std::fs::write(
        root.join("models/skinned.glb"),
        build_minimal_triangle_glb(true),
    )
    .unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();

    // 1. Project Files discovers both `.glb` files as `ProjectItemKind::Model3d`, and moving a
    //    `.glb` into a subfolder updates `parent_folder` and `folders` cleanly (`#5470` Item 9)!
    assert_eq!(
        studio.files.entries.get("models/crate.glb").map(|e| e.kind),
        Some(ProjectItemKind::Model3d)
    );
    std::fs::create_dir_all(root.join("models/props")).unwrap();
    studio
        .rename_or_move_project_file("models/crate.glb", "models/props/crate.glb")
        .unwrap();
    assert_eq!(
        studio
            .files
            .entries
            .get("models/props/crate.glb")
            .map(|e| e.parent_folder.as_str()),
        Some("Models/props")
    );
    assert!(studio.files.folders.iter().any(|f| f == "Models/props"));
    studio.undo_file_operation().unwrap();
    assert_eq!(
        studio.files.entries.get("models/crate.glb").map(|e| e.kind),
        Some(ProjectItemKind::Model3d)
    );
    assert_eq!(
        studio
            .files
            .entries
            .get("models/skinned.glb")
            .map(|e| e.kind),
        Some(ProjectItemKind::Model3d)
    );

    // 2. Confined loader inspects valid `.glb`, extracts wireframe segments, and refuses skinned/traversal paths.
    let valid = load_project_glb_preview(root, "models/crate.glb").expect("valid crate.glb");
    assert_eq!(valid.report.totals.meshes, 1);
    assert_eq!(valid.report.totals.triangles, 1);
    assert_eq!(valid.report.totals.materials, 1);
    assert_eq!(valid.wireframe_segments.len(), 3);
    let bounds = valid.report.scene_bounds.expect("scene bounds");
    assert!((bounds.min_m[1] - 0.5).abs() < 1e-5);
    assert!((bounds.max_m[1] - 2.0).abs() < 1e-5);

    let refused_skin = load_project_glb_preview(root, "models/skinned.glb").unwrap_err();
    assert_eq!(refused_skin.code, "unsupported_gltf_feature");
    assert_eq!(refused_skin.path.as_ref(), "skins");

    let refused_outside = load_project_glb_preview(root, "../escape.glb").unwrap_err();
    assert_eq!(refused_outside.code, "path_outside_project");

    // 3. Opening `models/crate.glb` and `models/skinned.glb` in Studio renders the `glb_inspector` surface cleanly!
    studio.open_project_file("models/crate.glb");
    assert!(matches!(
        studio.files.open_tabs.get(studio.files.active_tab),
        Some(OpenTabKind::AssetPreview {
            rel_path,
            kind: ProjectItemKind::Model3d,
            is_missing: false
        }) if rel_path == "models/crate.glb"
    ));

    let ctx = egui::Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    let mut ui_state = StudioUiInteraction::default();
    let raw = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw.clone(), |ui| {
        draw_studio_ui(
            ui,
            &mut studio,
            &mut ui_state,
            egui::TextureId::default(),
            egui::TextureId::default(),
            0.0,
        );
    });
    out.textures_delta.clear();
    assert!(ui_state.visible_panels().contains(&"glb_inspector"));
    assert!(ui_state.glb_inspector.cached_outcome().unwrap().is_ok());

    // Switch to the refused skinned.glb tab and render -> surfaces structured refusal card without panicking!
    studio.open_project_file("models/skinned.glb");
    let mut out2 = ctx.run_ui(raw, |ui| {
        draw_studio_ui(
            ui,
            &mut studio,
            &mut ui_state,
            egui::TextureId::default(),
            egui::TextureId::default(),
            0.0,
        );
    });
    out2.textures_delta.clear();
    assert!(ui_state.visible_panels().contains(&"glb_inspector"));
    assert_eq!(
        ui_state
            .glb_inspector
            .cached_outcome()
            .unwrap()
            .as_ref()
            .unwrap_err()
            .code,
        "unsupported_gltf_feature"
    );
}

#[test]
fn the_grid_of_a_2d_map_lies_on_its_ground() {
    use glam::DVec3;

    let mut studio = StudioState::new_with_sample();
    studio.doc.entities.clear();
    let id = SceneEntityId(5);
    studio.doc.entities.insert(
        id,
        engine_scene::EntityRecord {
            id,
            extra: Default::default(),
            prefab: None,
            components: [(
                "engine.transform".to_owned(),
                json!({"xy": [0.0, 0.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 4.0]}),
            )]
            .into(),
        },
    );
    studio.select_entity(None, false);
    let rect = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0));
    let ctx = egui::Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    let mut ui_state = StudioUiInteraction::default();
    let raw = egui::RawInput {
        screen_rect: Some(rect),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let ui_ctx = ui.ctx().clone();
        engine_editor::gizmo3d_ui::draw_viewport_stage_3d(
            ui,
            &ui_ctx,
            rect,
            &response,
            &mut studio,
            &mut ui_state,
        );
    });
    out.textures_delta.clear();
    let view = engine_editor::gizmo3d_ui::rig_view3d(studio.rig_3d(), rect);
    // Whether the grid's line along X between 1 m and 2 m is drawn at height `y`.
    let has_line = |y: f64| {
        let [a, b] = [1.0, 2.0].map(|x| {
            view.world_to_screen(DVec3::new(x, y, 0.0))
                .unwrap()
                .unwrap()
        });
        let near = |p: Pos2, q: DVec2| (DVec2::new(p.x.into(), p.y.into()) - q).length() < 0.1;
        out.shapes.iter().any(|s| {
            matches!(&s.shape, egui::Shape::LineSegment { points, .. }
                if near(points[0], a) && near(points[1], b))
        })
    };
    assert!(has_line(-2.0), "the grid is under the 4 m tall object");
    assert!(!has_line(0.0));
}

#[test]
fn the_overlay_keeps_the_exact_shape_of_a_thin_panel() {
    let rig = engine_editor::CameraRig3d {
        focus_m: [0.0; 3],
        yaw_rad: 0.0,
        pitch_rad: 0.0,
        distance_m: 10.0,
        ..Default::default()
    };
    let half_w = (rig.fov_y_rad * 0.5).tan() * 10.0 * (3000.0 / 40.4);
    let at = rig
        .view3d_bounds(0.0, 0.0, 3000.0, 40.4)
        .world_to_screen(glam::DVec3::new(0.9 * half_w, 0.0, 0.0))
        .unwrap()
        .unwrap();
    assert!((at.x - 2850.0).abs() < 1.0, "{at}");
}

/// Each 3D view passes on the size its picture is drawn at, in physical pixels. One UI state serves
/// both, so a view that passed on nothing would leave the other's size behind.
#[test]
fn both_3d_views_pass_on_the_size_their_picture_is_drawn_at() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut seed = StudioState::new_with_sample();
    seed.bootstrap_and_open_sample_project(root).unwrap();
    drop(seed);
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(
        root.join("models/crate.glb"),
        build_minimal_triangle_glb(false),
    )
    .unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).unwrap();
    studio.execute_command_action(CommandAction::ToggleView3d);

    let ctx = egui::Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    let picture = egui::TextureId::User(7);
    let mut ui_state = StudioUiInteraction::default();
    ui_state.renderer3d_tex_id = Some(picture);
    let mut sizes = Vec::new();
    for panel in ["viewport_3d", "glb_inspector"] {
        if panel == "glb_inspector" {
            studio.open_project_file("models/crate.glb");
        }
        for ppp in [1.0_f32, 1.5] {
            // The layout settles over a few frames, and only the last one counts.
            let mut drawn = None;
            for _ in 0..3 {
                let mut raw = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1283.0, 801.0))),
                    ..Default::default()
                };
                raw.viewports
                    .entry(egui::ViewportId::ROOT)
                    .or_default()
                    .native_pixels_per_point = Some(ppp);
                let mut out = ctx.run_ui(raw, |ui| {
                    let none = egui::TextureId::default();
                    draw_studio_ui(ui, &mut studio, &mut ui_state, none, none, 0.0);
                });
                out.textures_delta.clear();
                drawn = out
                    .shapes
                    .iter()
                    .find(|s| s.shape.texture_id() == picture)
                    .map(|s| s.shape.visual_bounding_rect());
            }
            assert_eq!(ctx.pixels_per_point(), ppp);
            assert!(ui_state.visible_panels().contains(&panel));
            assert_eq!(
                ui_state.renderer3d_glb_target.is_some(),
                panel == "glb_inspector"
            );
            let drawn = drawn.unwrap_or_else(|| panic!("{panel} draws its picture"));
            let sent = ui_state.renderer3d_pixel_size;
            for (sent, side) in sent.into_iter().zip([drawn.width(), drawn.height()]) {
                let want = f64::from(side) * f64::from(ppp);
                assert!(
                    (sent - want).abs() < 0.01,
                    "{panel} at {ppp}: {sent} for {want}"
                );
            }
            sizes.push(sent);
        }
    }
    // The two views differ at either scale, so neither size can stand in for the other.
    for stage in &sizes[..2] {
        assert!(!sizes[2..].contains(stage), "{sizes:?}");
    }
}
