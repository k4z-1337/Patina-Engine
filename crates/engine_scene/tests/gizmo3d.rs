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
            RotationBinding3d, metres_per_point_at, project_gizmo3d, project_gizmo3d_filtered,
            resolve_entity_transform_3d, writable_handles_for_targets,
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

#[test]
fn gizmo3d_edge_on_rotate_tangent_matches_plane_hit_and_mirrored_scale_preserves_sign() {
    let (mut registry, prefabs) = rig_3d_registry();
    static EXTRA_QUAT_FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "aim_offset_quat",
        label: "Aim Offset",
        kind: FieldKind::Quat,
        default_value: || json!([0.0, 0.0, 0.0, 1.0]),
        ..FieldSpec::BASE
    }];
    registry.register(ComponentDescriptor {
        stable_id: "game.aim_rig",
        display_name: "Aim Rig",
        category: "Gameplay",
        fields: EXTRA_QUAT_FIELDS,
        default_json: || json!({"aim_offset_quat": [0.0, 0.0, 0.0, 1.0]}),
        apply_to_entity: |_, _, _| Ok(()),
        ..ComponentDescriptor::BASE
    });

    // 1. Edge-on rotate ring tangent continuity across the `0.15` grazing threshold (`#5470` Item 3):
    //    Look at the `+Y` ring around origin from `z = 10.0` at `y = 1.75` (`|ray.y| > 0.15`)
    //    and `y = 1.25` (`|ray.y| <= 0.15`), dragging `+24 pt` right (`+X`) from the near
    //    ring point `(0, 0, 1)` — both branches must rotate with the exact same positive sign!
    let mut doc3d = SceneDocument::new_template("Grazing3d", 32);
    let e3d = SceneEntityId(1);
    doc3d.entities.insert(
        e3d,
        engine_scene::EntityRecord {
            id: e3d,
            extra: Default::default(),
            prefab: None,
            components: [(
                "game.spatial3d".to_owned(),
                json!({
                    "position": [0.0, 0.0, 0.0],
                    "rotation_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "scale": [0.5, 0.5, 0.5]
                }),
            )]
            .into(),
        },
    );
    let target3d =
        resolve_entity_transform_3d(&doc3d, &registry, &prefabs, Space::ThreeD, e3d).unwrap();

    let eval_yaw_sign = |cam_y: f64, ring_z: f64| -> f64 {
        let pitch = -libm::atan2(cam_y, 10.0);
        let hp = 0.5 * pitch;
        let view = View3d::new(
            EditorPose3d {
                position_m: [0.0, cam_y, 10.0],
                rotation_xyzw: [libm::sin(hp), 0.0, 0.0, libm::cos(hp)],
            },
            Aperture3d {
                origin: DVec2::ZERO,
                size: DVec2::new(1280.0, 720.0),
                raster: [1280, 720],
            },
        );
        let disp = view.displayed().unwrap();
        let arc_pt = disp
            .world_to_screen(DVec3::new(0.0, 0.0, ring_z))
            .unwrap()
            .unwrap();
        let mut drag = GizmoDrag3d::begin(
            &view,
            GizmoMode3d::Rotate,
            GizmoHandle3d::Axis(GizmoAxis3d::Y),
            GizmoSpace::World,
            e3d,
            vec![target3d.clone()],
            arc_pt,
        )
        .unwrap()
        .expect("yaw ring begins");
        drag.evaluate(
            &view,
            arc_pt + DVec2::new(24.0, 0.0),
            GizmoSnap3d::default(),
        )
        .unwrap()
        .unwrap()
        .readout
        .delta_angle_deg
    };
    let near_above = eval_yaw_sign(1.75, 1.0);
    let near_below = eval_yaw_sign(1.25, 1.0);
    assert!(
        near_above > 0.0 && near_below > 0.0,
        "near arc plane-hit ({near_above}) and edge-on ({near_below}) both turn positive"
    );
    let far_above = eval_yaw_sign(1.75, -1.0);
    let far_below = eval_yaw_sign(1.25, -1.0);
    assert!(
        far_above < 0.0 && far_below < 0.0,
        "far arc plane-hit ({far_above}) and edge-on ({far_below}) both turn negative"
    );

    // Shrinking a `0.5` 3D scale all the way down clamps cleanly to `SCALE_MIN` (`>= 0.001`)
    // instead of aborting the drag with `out_of_range` (`#5470` Item 7).
    let view = default_view();
    let origin_sc = view
        .displayed()
        .unwrap()
        .world_to_screen(DVec3::ZERO)
        .unwrap()
        .unwrap();
    let mut shrink_drag = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Scale,
        GizmoHandle3d::Center,
        GizmoSpace::Local,
        e3d,
        vec![target3d],
        origin_sc,
    )
    .unwrap()
    .unwrap();
    let shrunk = shrink_drag
        .evaluate(
            &view,
            origin_sc + DVec2::new(-500.0, 500.0),
            GizmoSnap3d::default(),
        )
        .unwrap()
        .unwrap();
    for s in shrunk.readout.current_scale {
        assert!((0.001..=0.0011).contains(&s), "clamped at SCALE_MIN: {s}");
    }
    let mut hist3d = UndoStack::new();
    SceneEdit::execute_all(
        &shrunk.edits,
        "Shrink 3D",
        &mut hist3d,
        &mut doc3d,
        &registry,
        &prefabs,
        None,
    )
    .expect("clamped f32 scale passes FieldKind::Vec3 min: 0.001 check");

    // 2. 2D mirrored entity (`scale_xy: [-1.0, 1.0]`) + non-rotation `aim_offset_quat` (`#5470`
    //    Items 7, 10 & 12):
    let mut doc2d = SceneDocument::new_template("Mirrored2d", 32);
    let e2d = SceneEntityId(2);
    doc2d.entities.insert(
        e2d,
        engine_scene::EntityRecord {
            id: e2d,
            extra: Default::default(),
            prefab: None,
            components: [
                (
                    "engine.transform".to_owned(),
                    json!({
                        "xy": [0.0, 0.0],
                        "z": 0.0,
                        "rotation_deg": 30.0,
                        "scale_xy": [-1.0, 1.0]
                    }),
                ),
                (
                    "game.aim_rig".to_owned(),
                    json!({ "aim_offset_quat": [0.0, 0.0, 0.0, 1.0] }),
                ),
            ]
            .into(),
        },
    );
    let target2d =
        resolve_entity_transform_3d(&doc2d, &registry, &prefabs, Space::TwoD, e2d).unwrap();
    assert!(
        matches!(
            target2d.rot_binding,
            Some(RotationBinding3d::YawZDeg2d { .. })
        ),
        "unrelated FieldKind::Quat `aim_offset_quat` must not hijack entity rotation: {:?}",
        target2d.rot_binding
    );

    let (rot_axes, rot_center) =
        writable_handles_for_targets(GizmoMode3d::Rotate, std::slice::from_ref(&target2d));
    assert_eq!(rot_axes, [false, false, true]);
    assert!(!rot_center);
    let rot_vis = project_gizmo3d_filtered(
        &view,
        GizmoMode3d::Rotate,
        GizmoSpace::Local,
        target2d.position_m,
        target2d.rotation_xyzw,
        72.0,
        rot_axes,
        rot_center,
    )
    .unwrap()
    .unwrap();
    assert_eq!(rot_vis.rings.len(), 1);
    assert_eq!(rot_vis.rings[0].axis, GizmoAxis3d::Z);
    assert!(
        GizmoDrag3d::begin(
            &view,
            GizmoMode3d::Rotate,
            GizmoHandle3d::Axis(GizmoAxis3d::X),
            GizmoSpace::Local,
            e2d,
            vec![target2d.clone()],
            origin_sc,
        )
        .unwrap()
        .is_none()
    );

    let (scale_axes, scale_center) =
        writable_handles_for_targets(GizmoMode3d::Scale, std::slice::from_ref(&target2d));
    assert_eq!(scale_axes, [true, true, false]);
    assert!(scale_center);
    assert!(
        GizmoDrag3d::begin(
            &view,
            GizmoMode3d::Scale,
            GizmoHandle3d::Axis(GizmoAxis3d::Z),
            GizmoSpace::Local,
            e2d,
            vec![target2d.clone()],
            origin_sc,
        )
        .unwrap()
        .is_none()
    );

    let mut center_scale = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Scale,
        GizmoHandle3d::Center,
        GizmoSpace::Local,
        e2d,
        vec![target2d],
        origin_sc,
    )
    .unwrap()
    .unwrap();
    let plan2d = center_scale
        .evaluate(
            &view,
            origin_sc + DVec2::new(60.0, -60.0),
            GizmoSnap3d::default(),
        )
        .unwrap()
        .unwrap();
    assert!((plan2d.readout.current_scale[0] + 2.0).abs() < 1e-5);
    assert!((plan2d.readout.current_scale[1] - 2.0).abs() < 1e-5);
    assert_eq!(plan2d.readout.current_scale[2], 1.0);
    assert_eq!(plan2d.readout.scale_factor[2], 1.0);
}

#[test]
fn document_space_delegates_to_scene_space_policy() {
    use engine_scene::viewport::gizmo3d::document_space;

    let doc_2d = SceneDocument::new_template("meadow", 32);
    assert_eq!(document_space(&doc_2d), Space::TwoD);

    let doc_3d = SceneDocument::new_3d("arena");
    assert_eq!(document_space(&doc_3d), Space::ThreeD);

    let mut legacy_conflict = SceneDocument::new_template("legacy", 32);
    legacy_conflict.schema_version = 3;
    legacy_conflict
        .properties
        .insert("space".into(), json!("3d"));
    assert_eq!(document_space(&legacy_conflict), Space::TwoD);
}

#[test]
fn gizmo3d_scale_preserves_exact_1x_value_and_respects_bound_field_limits() {
    static NARROW_FIELDS: &[FieldSpec] = &[FieldSpec {
        name: "scale",
        label: "Narrow Scale",
        kind: FieldKind::Vec3 {
            min: Some(0.5),
            max: Some(2.0),
        },
        default_value: || json!([1.0, 1.0, 1.0]),
        ..FieldSpec::BASE
    }];
    let (mut registry, prefabs) = rig_3d_registry();
    registry.register(ComponentDescriptor {
        stable_id: "game.narrow_scale",
        display_name: "Narrow Scale",
        category: "3D",
        fields: NARROW_FIELDS,
        default_json: || json!({"scale": [1.0, 1.0, 1.0]}),
        apply_to_entity: |_, _, _| Ok(()),
        ..ComponentDescriptor::BASE
    });

    // 1. Unbounded 2D `engine.transform.scale_xy` (`[20_000.0, 0.0]`) + exact `0.7` non-f32-exact:
    //    - At `×1.00`, `0.7`, `20_000.0`, and `0.0` stay bit-exact and emit ZERO edits!
    //    - Scaling `×1.5` scales `20_000.0 -> 30_000.0` (never clamped to `10_000`) and leaves `0.0 -> 0.0` (never bumped to `0.001`)!
    let mut doc2d = SceneDocument::new_template("Unbounded2d", 32);
    let e_exact = SceneEntityId(1);
    let e_wide = SceneEntityId(2);
    doc2d.entities.insert(
        e_exact,
        engine_scene::EntityRecord {
            id: e_exact,
            extra: Default::default(),
            prefab: None,
            components: [(
                "engine.transform".to_owned(),
                json!({"xy": [0.0, 0.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [0.7, 0.7]}),
            )]
            .into(),
        },
    );
    doc2d.entities.insert(
        e_wide,
        engine_scene::EntityRecord {
            id: e_wide,
            extra: Default::default(),
            prefab: None,
            components: [(
                "engine.transform".to_owned(),
                json!({"xy": [0.0, 0.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [20_000.0, 0.0]}),
            )]
            .into(),
        },
    );

    let view = default_view();
    let origin_sc = view
        .displayed()
        .unwrap()
        .world_to_screen(DVec3::ZERO)
        .unwrap()
        .unwrap();

    let t_exact =
        resolve_entity_transform_3d(&doc2d, &registry, &prefabs, Space::TwoD, e_exact).unwrap();
    let mut drag_1x = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Scale,
        GizmoHandle3d::Center,
        GizmoSpace::Local,
        e_exact,
        vec![t_exact],
        origin_sc,
    )
    .unwrap()
    .unwrap();
    let plan_1x = drag_1x
        .evaluate(&view, origin_sc, GizmoSnap3d::default())
        .unwrap()
        .unwrap();
    assert!(
        plan_1x.edits.is_empty(),
        "×1.00 scale must emit zero edits so 0.7 does not drift to f32(0.7): {:?}",
        plan_1x.edits
    );
    assert_eq!(plan_1x.readout.current_scale[0], 0.7);
    assert_eq!(plan_1x.readout.current_scale[1], 0.7);

    let t_wide =
        resolve_entity_transform_3d(&doc2d, &registry, &prefabs, Space::TwoD, e_wide).unwrap();
    let mut drag_wide = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Scale,
        GizmoHandle3d::Center,
        GizmoSpace::Local,
        e_wide,
        vec![t_wide],
        origin_sc,
    )
    .unwrap()
    .unwrap();
    // `delta_pts = 60` -> `1.0 + 60 / 120 = 1.5×`.
    let plan_wide = drag_wide
        .evaluate(
            &view,
            origin_sc + DVec2::new(30.0, -30.0),
            GizmoSnap3d::default(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(plan_wide.readout.current_scale[0], 30_000.0);
    assert_eq!(plan_wide.readout.current_scale[1], 0.0);
    let mut hist2d = UndoStack::new();
    SceneEdit::execute_all(
        &plan_wide.edits,
        "Scale wide 2D",
        &mut hist2d,
        &mut doc2d,
        &registry,
        &prefabs,
        None,
    )
    .unwrap();
    assert_eq!(
        doc2d.entities[&e_wide].components["engine.transform"]["scale_xy"],
        json!([30_000.0, 0.0])
    );

    // 2. Narrower bounded field `[0.5, 2.0]` clamps cleanly to `[0.5, 2.0]` on shrink & grow.
    let mut doc_narrow = SceneDocument::new_template("Narrow3d", 32);
    let e_narrow = SceneEntityId(3);
    doc_narrow.entities.insert(
        e_narrow,
        engine_scene::EntityRecord {
            id: e_narrow,
            extra: Default::default(),
            prefab: None,
            components: [(
                "game.narrow_scale".to_owned(),
                json!({"scale": [1.0, 1.0, 1.0]}),
            )]
            .into(),
        },
    );
    let t_narrow =
        resolve_entity_transform_3d(&doc_narrow, &registry, &prefabs, Space::ThreeD, e_narrow)
            .unwrap();
    let mut drag_narrow = GizmoDrag3d::begin(
        &view,
        GizmoMode3d::Scale,
        GizmoHandle3d::Center,
        GizmoSpace::Local,
        e_narrow,
        vec![t_narrow],
        origin_sc,
    )
    .unwrap()
    .unwrap();
    let shrunk_narrow = drag_narrow
        .evaluate(
            &view,
            origin_sc + DVec2::new(-500.0, 500.0),
            GizmoSnap3d::default(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(shrunk_narrow.readout.current_scale, [0.5, 0.5, 0.5]);
    let mut hist_n = UndoStack::new();
    SceneEdit::execute_all(
        &shrunk_narrow.edits,
        "Shrink narrow",
        &mut hist_n,
        &mut doc_narrow,
        &registry,
        &prefabs,
        None,
    )
    .unwrap();

    let grown_narrow = drag_narrow
        .evaluate(
            &view,
            origin_sc + DVec2::new(500.0, -500.0),
            GizmoSnap3d::default(),
        )
        .unwrap()
        .unwrap();
    assert_eq!(grown_narrow.readout.current_scale, [2.0, 2.0, 2.0]);
    SceneEdit::execute_all(
        &grown_narrow.edits,
        "Grow narrow",
        &mut hist_n,
        &mut doc_narrow,
        &registry,
        &prefabs,
        None,
    )
    .unwrap();
}

#[test]
fn the_ground_of_a_2d_map_is_under_the_objects_over_it() {
    use engine_scene::viewport::gizmo3d::{reference_ground_m, resolved_objects_3d};

    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::new();
    let mut doc = SceneDocument::new_template("Flat", 32);
    let mut ground_with = |id: u64, transform: serde_json::Value| {
        let id = SceneEntityId(id);
        doc.entities.insert(
            id,
            engine_scene::EntityRecord {
                id,
                prefab: None,
                components: [("engine.transform".to_owned(), transform)].into(),
                extra: Default::default(),
            },
        );
        reference_ground_m(Space::TwoD, &resolved_objects_3d(&doc, &registry, &prefabs))
    };
    let at = |x: f64, y: f64, scale_y: f64, deg: f64| json!({"xy": [x, y], "z": 0.0, "rotation_deg": deg, "scale_xy": [1.0, scale_y]});
    // Raised objects, objects beside the ground and objects far below it leave it at 0.
    assert_eq!(ground_with(1, at(0.0, 3.0, 1.0, 0.0)), 0.0);
    assert_eq!(ground_with(2, at(-256.0, -8.0, 1.0, 0.0)), 0.0);
    assert_eq!(ground_with(3, at(5.0, -180.0, 1.0, 0.0)), 0.0);
    // It drops under a centred, a turned, a tall and a low one.
    assert_eq!(ground_with(4, at(-3.0, 0.0, 1.0, 0.0)), -0.5);
    let turned = ground_with(4, at(-3.0, 0.0, 1.0, 45.0));
    assert!((turned + 0.5_f64.sqrt()).abs() < 1e-9, "{turned}");
    assert_eq!(ground_with(4, at(-3.0, 0.0, 4.0, 0.0)), -2.0);
    assert_eq!(ground_with(5, at(20.4, -7.0, 1.0, 0.0)), -7.5);
    // The lowered ground reaches this one, whatever the order of their numbers.
    assert_eq!(ground_with(0, at(0.0, -24.0, 1.0, 0.0)), -24.5);
    // One that starts far below but reaches up through the ground is not cut either.
    assert_eq!(ground_with(3, at(5.0, -180.0, 400.0, 0.0)), -380.0);

    // The ground of a 3D map stays at 0, wherever its objects are.
    let mut deep = SceneDocument::new_3d("Yard");
    deep.entities = doc.entities.clone();
    let objects = resolved_objects_3d(&deep, &registry, &prefabs);
    assert!(!objects.is_empty());
    assert_eq!(reference_ground_m(Space::ThreeD, &objects), 0.0);
}
