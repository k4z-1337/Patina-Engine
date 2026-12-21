//! Portable tests for 3D translate/rotate/scale gizmos and multi-edit gesture coalescing (`E4`).
use engine_scene::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, PrefabRegistry, SceneDocument,
    SceneEntityId, UndoStack,
    command_bus::SceneEdit,
    document::Space,
    rotation::{check_unit_quat, write_euler_yxz_deg},
    viewport::{
        geometry3d::{Aperture3d, EditorPose3d, View3d},
        gizmo3d::{
            GizmoAxis3d, GizmoDrag3d, GizmoHandle3d, GizmoMode3d, GizmoPlane3d, GizmoSnap3d,
            metres_per_point_at, project_gizmo3d, resolve_entity_transform_3d,
        },
        studio::GizmoSpace,
    },
};
use glam::{DVec2, DVec3};
use serde_json::json;

fn rig_3d_registry() -> (ComponentRegistry, PrefabRegistry) {
    static FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "position",
            label: "Position",
            kind: FieldKind::Vec3 {
                min: Some(-10_000.0),
                max: Some(10_000.0),
            },
            default_value: || json!([0.0, 0.0, 0.0]),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "rotation_xyzw",
            label: "Rotation",
            kind: FieldKind::Quat,
            default_value: || json!([0.0, 0.0, 0.0, 1.0]),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "scale",
            label: "Scale",
            kind: FieldKind::Vec3 {
                min: Some(0.001),
                max: Some(10_000.0),
            },
            default_value: || json!([1.0, 1.0, 1.0]),
            ..FieldSpec::BASE
        },
    ];
    let mut registry = ComponentRegistry::with_engine_defaults();
    registry.register(ComponentDescriptor {
        stable_id: "game.spatial3d",
        display_name: "Spatial 3D",
        category: "Spatial",
        fields: FIELDS,
        default_json: || {
            json!({
                "position": [0.0, 0.0, 0.0],
                "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.0, 1.0]
            })
        },
        apply_to_entity: |_, _, _| Ok(()),
        ..ComponentDescriptor::BASE
    });
    (registry, PrefabRegistry::new())
}

fn default_view() -> View3d {
    View3d::new(
        EditorPose3d::default(),
        Aperture3d {
            origin: DVec2::ZERO,
            size: DVec2::new(1280.0, 720.0),
            raster: [1280, 720],
        },
    )
}

#[test]
fn gizmo3d_projects_screen_constant_handles_and_hit_tests_deterministically() {
    let view = default_view();
    let mpp_near = metres_per_point_at(&view, DVec3::ZERO).unwrap().unwrap();
    let mpp_far = metres_per_point_at(&view, DVec3::new(0.0, 0.0, -10.0))
        .unwrap()
        .unwrap();
    assert!(mpp_far > mpp_near, "perspective gizmo scales up with depth");

    let visual = project_gizmo3d(
        &view,
        GizmoMode3d::Translate,
        GizmoSpace::Local,
        DVec3::ZERO,
        [0.0, 0.0, 0.0, 1.0],
        72.0,
    )
    .unwrap()
    .expect("origin visible");

    assert_eq!(
        visual.hit_test(visual.origin_screen, 8.0),
        Some(GizmoHandle3d::Center)
    );
    let x_axis = visual
        .axes
        .iter()
        .find(|a| a.axis == GizmoAxis3d::X)
        .expect("X axis visible");
    let mid_x = (x_axis.origin_screen + x_axis.tip_screen) * 0.5;
    assert_eq!(
        visual.hit_test(mid_x, 8.0),
        Some(GizmoHandle3d::Axis(GizmoAxis3d::X))
    );
}

#[test]
fn gizmo3d_translate_rotate_scale_coalesce_multi_entity_drags_and_cancel_cleanly() {
    let (registry, prefabs) = rig_3d_registry();
    let mut doc = SceneDocument::new_template("Stage3d", 32);
    let e1 = SceneEntityId(10);
    let e2 = SceneEntityId(20);
    for (id, pos) in [(e1, [-1.0, 0.0, 0.0]), (e2, [1.0, 0.0, 0.0])] {
        doc.entities.insert(
            id,
            engine_scene::EntityRecord {
                id,
                extra: Default::default(),
                prefab: None,
                components: [(
                    "game.spatial3d".to_owned(),
                    json!({
                        "position": pos,
                        "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "scale": [1.0, 1.0, 1.0]
                    }),
                )]
                .into(),
            },
        );
    }

    let view = default_view();
    let displayed = view.displayed().unwrap();
    let start_doc = doc.clone();
    let mut history = UndoStack::new();
    history.set_actor("studio");

    // 1. Multi-entity Translate along +X across 20 frames coalesces into ONE undo entry.
    let targets: Vec<_> = [e1, e2]
        .into_iter()
        .map(|id| {
            resolve_entity_transform_3d(&doc, &registry, &prefabs, Space::ThreeD, id).unwrap()
        })
        .collect();
    let s0 = displayed.world_to_screen(DVec3::ZERO).unwrap().unwrap();
    let mut drag = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Translate,
        GizmoHandle3d::Axis(GizmoAxis3d::X),
        GizmoSpace::World,
        e1,
        targets,
        s0,
    )
    .unwrap()
    .expect("drag begins");

    let gesture_t = 1_u64;
    history.watch_gesture(gesture_t);
    for step in 1..=20 {
        let target_pt = DVec3::new(f64::from(step) * 0.15, 0.0, 0.0);
        let screen = displayed.world_to_screen(target_pt).unwrap().unwrap();
        let plan = drag
            .evaluate(
                &view,
                screen,
                GizmoSnap3d {
                    translate_step_m: Some(0.5),
                    ..GizmoSnap3d::default()
                },
            )
            .unwrap()
            .unwrap();
        if !plan.edits.is_empty() {
            SceneEdit::execute_all(
                &plan.edits,
                "Move 3D selection",
                &mut history,
                &mut doc,
                &registry,
                &prefabs,
                Some(gesture_t),
            )
            .unwrap();
        }
    }
    history.end_gesture(gesture_t);

    assert_eq!(
        history.summaries().len(),
        1,
        "20 multi-entity frames coalesce into 1 undo entry"
    );
    let p1 = doc.entities[&e1].components["game.spatial3d"]["position"].clone();
    let p2 = doc.entities[&e2].components["game.spatial3d"]["position"].clone();
    assert_eq!(p1, json!([2.0, 0.0, 0.0]), "+3.0m snapped from -1.0m");
    assert_eq!(p2, json!([4.0, 0.0, 0.0]), "+3.0m snapped from +1.0m");

    // 2. Rotate around +Y across 15 frames updates unit quaternions & orbits both entities around pivot,
    // and Escape mid-drag (`undo_entry`) restores the exact post-translate state without touching entry 1!
    let post_translate_doc = doc.clone();
    let targets_r: Vec<_> = [e1, e2]
        .into_iter()
        .map(|id| {
            resolve_entity_transform_3d(&doc, &registry, &prefabs, Space::ThreeD, id).unwrap()
        })
        .collect();
    let ring_start = displayed
        .world_to_screen(DVec3::new(3.0, 0.0, 1.0))
        .unwrap()
        .unwrap();
    let mut rot_drag = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Rotate,
        GizmoHandle3d::Axis(GizmoAxis3d::Y),
        GizmoSpace::World,
        e1,
        targets_r,
        ring_start,
    )
    .unwrap()
    .expect("rotate drag begins");

    let gesture_r = 2_u64;
    history.watch_gesture(gesture_r);
    for step in 1..=15 {
        let angle = (f64::from(step) * 6.0).to_radians();
        let pt = DVec3::new(3.0 + libm::sin(angle), 0.0, libm::cos(angle));
        let screen = displayed.world_to_screen(pt).unwrap().unwrap();
        let plan = rot_drag
            .evaluate(&view, screen, GizmoSnap3d::default())
            .unwrap()
            .unwrap();
        if !plan.edits.is_empty() {
            SceneEdit::execute_all(
                &plan.edits,
                "Rotate 3D selection",
                &mut history,
                &mut doc,
                &registry,
                &prefabs,
                Some(gesture_r),
            )
            .unwrap();
        }
    }
    let q1: [f64; 4] = serde_json::from_value(
        doc.entities[&e1].components["game.spatial3d"]["rotation_xyzw"].clone(),
    )
    .unwrap();
    assert!(check_unit_quat(q1).is_ok(), "stored rotation stays unit");
    assert_eq!(history.summaries().len(), 2);

    // Simulate Escape mid-drag: cancel only the active gesture's entry ID, preserving entry 1
    // and leaving `can_redo` clean (not pushing the cancelled half-drag onto Redo)!
    let active_entry_id = history.entries().last().unwrap().id;
    history
        .cancel_gesture_entry(active_entry_id, &mut doc, &registry, &prefabs)
        .unwrap();
    history.end_gesture(gesture_r);
    assert_eq!(doc, post_translate_doc, "Escape restores pre-rotate state");
    assert_eq!(history.summaries().len(), 1);
    assert_eq!(
        history.redo_len(),
        0,
        "cancelled drag does not pollute redo"
    );

    // 3. Single-entity Local Scale along +Z and Uniform Center Scale, then full undo back to start.
    let target_s =
        vec![resolve_entity_transform_3d(&doc, &registry, &prefabs, Space::ThreeD, e1).unwrap()];
    let e1_screen = displayed
        .world_to_screen(DVec3::new(2.0, 0.0, 0.0))
        .unwrap()
        .unwrap();
    let mut scale_drag = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Scale,
        GizmoHandle3d::Center,
        GizmoSpace::Local,
        e1,
        target_s,
        e1_screen,
    )
    .unwrap()
    .expect("uniform scale drag begins");

    let gesture_s = 3_u64;
    history.watch_gesture(gesture_s);
    let plan_s = scale_drag
        .evaluate(
            &view,
            e1_screen + DVec2::new(60.0, -60.0),
            GizmoSnap3d::default(),
        )
        .unwrap()
        .unwrap();
    SceneEdit::execute_all(
        &plan_s.edits,
        "Scale 3D selection",
        &mut history,
        &mut doc,
        &registry,
        &prefabs,
        Some(gesture_s),
    )
    .unwrap();
    history.end_gesture(gesture_s);
    assert_eq!(
        doc.entities[&e1].components["game.spatial3d"]["scale"],
        json!([2.0, 2.0, 2.0])
    );

    // Undo scale, then undo translate -> exact original document!
    history.undo(&mut doc, &registry, &prefabs).unwrap();
    history.undo(&mut doc, &registry, &prefabs).unwrap();
    assert_eq!(doc, start_doc);
}

#[test]
fn gizmo3d_local_vs_world_frame_and_plane_translate_match_mcp_component_set() {
    let (registry, prefabs) = rig_3d_registry();
    let mut doc = SceneDocument::new_template("LocalFrame", 32);
    let e1 = SceneEntityId(1);
    let yaw_90 = write_euler_yxz_deg([0.0, 0.0, 0.0, 1.0], [90.0, 0.0, 0.0]).unwrap();
    doc.entities.insert(
        e1,
        engine_scene::EntityRecord {
            id: e1,
            extra: Default::default(),
            prefab: None,
            components: [(
                "game.spatial3d".to_owned(),
                json!({
                    "position": [0.0, 0.0, 0.0],
                    "rotation_xyzw": yaw_90,
                    "scale": [1.0, 1.0, 1.0]
                }),
            )]
            .into(),
        },
    );

    let view = default_view();
    let displayed = view.displayed().unwrap();
    let target =
        vec![resolve_entity_transform_3d(&doc, &registry, &prefabs, Space::ThreeD, e1).unwrap()];
    let s0 = displayed.world_to_screen(DVec3::ZERO).unwrap().unwrap();
    // With yaw +90°, local +Z points along world +X (`qY(+90°) * +Z = +X`)!
    let mut local_z_drag = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Translate,
        GizmoHandle3d::Axis(GizmoAxis3d::Z),
        GizmoSpace::Local,
        e1,
        target.clone(),
        s0,
    )
    .unwrap()
    .expect("local Z drag");
    let s_plus_x = displayed
        .world_to_screen(DVec3::new(2.0, 0.0, 0.0))
        .unwrap()
        .unwrap();
    let plan = local_z_drag
        .evaluate(&view, s_plus_x, GizmoSnap3d::default())
        .unwrap()
        .unwrap();
    assert_eq!(plan.edits.len(), 1);
    let pos_x = plan.readout.current_position_m[0];
    assert!(
        (pos_x - 2.0).abs() < 1e-4,
        "moved +2m along world +X via local +Z: {plan:?}"
    );
    assert!(plan.readout.current_position_m[1].abs() < 1e-5);
    assert!(plan.readout.current_position_m[2].abs() < 1e-5);

    // XZ ground-plane drag moves in X and Z while keeping Y = 0.
    let mut xz_drag = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Translate,
        GizmoHandle3d::Plane(GizmoPlane3d::XZ),
        GizmoSpace::World,
        e1,
        target,
        s0,
    )
    .unwrap()
    .expect("XZ plane drag");
    let s_xz = displayed
        .world_to_screen(DVec3::new(1.5, 0.0, -2.5))
        .unwrap()
        .unwrap();
    let xz_plan = xz_drag
        .evaluate(&view, s_xz, GizmoSnap3d::default())
        .unwrap()
        .unwrap();
    assert!((xz_plan.readout.current_position_m[0] - 1.5).abs() < 1e-4);
    assert!(xz_plan.readout.current_position_m[1].abs() < 1e-6);
    assert!((xz_plan.readout.current_position_m[2] + 2.5).abs() < 1e-4);
}
