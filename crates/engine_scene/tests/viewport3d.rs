//! The hosted and standalone paths share a transient view and its audit.
use engine_scene::{
    ComponentRegistry, PrefabRegistry,
    tier::{self, Tier},
    viewport::{
        DiagnosticsMode::{Off, Panel},
        GridProjection::{Isometric2to1, Orthogonal},
        ViewError, ViewRequest, ViewStatus, Viewport,
        ViewportOp::{self, Redo, SetCamera3d, SetDiagnostics, SetProjection, Studio, Undo},
        geometry3d::EditorPose3d,
        studio::{StudioControls, StudioPatch},
    },
};
use glam::Vec2;

const PANEL: ViewportOp = SetDiagnostics { mode: Panel };

fn pose(x: f64) -> EditorPose3d {
    EditorPose3d {
        position_m: [x, -1.5, 9.],
        rotation_xyzw: [0., 0., 0., -1.],
    }
}

fn camera(pose: EditorPose3d) -> ViewportOp {
    SetCamera3d {
        position_m: pose.position_m,
        rotation_xyzw: pose.rotation_xyzw,
    }
}

fn request<'a>(
    ops: &'a [ViewportOp],
    revision: u64,
    actor: &'a str,
    dry_run: bool,
) -> ViewRequest<'a> {
    ViewRequest {
        ops,
        logical_center: Vec2::ZERO,
        expected_revision: revision,
        actor,
        dry_run,
    }
}

fn run(
    view: &mut Viewport,
    ops: &[ViewportOp],
    revision: u64,
    actor: &str,
    dry_run: bool,
) -> Result<ViewStatus, ViewError> {
    view.execute(
        request(ops, revision, actor, dry_run),
        &ComponentRegistry::new(),
        &PrefabRegistry::new(),
    )
}

#[test]
fn camera_wire_is_named_strict_and_uses_write_permission() {
    let wire = r#"{"op":"viewport.set_camera_3d","position_m":[10000.0,-1.5,9.0],"rotation_xyzw":[0.0,0.0,0.0,-1.0]}"#;
    let command: ViewportOp = serde_json::from_str(wire).unwrap();
    assert_eq!(command, camera(pose(10_000.)));
    assert_eq!(serde_json::to_string(&command).unwrap(), wire);
    assert_eq!(command.tier(), Tier::Write);
    assert_eq!(tier::of_change("viewport.set_camera_3d"), command.tier());
    for bad in [
        r#"["viewport.set_camera_3d",[0,0,0],[0,0,0,1]]"#,
        r#"{"op":"viewport.set_camera_3d","position_m":[0,0,0]}"#,
        r#"{"op":"viewport.set_camera_3d","position_m":[0,0],"rotation_xyzw":[0,0,0,1]}"#,
        r#"{"op":"viewport.set_camera_3d","position_m":[0,0,0],"rotation_xyzw":[0,0,0,1,2]}"#,
        r#"{"op":"viewport.set_camera_3d","position_m":[0,0,0],"rotation_xyzw":[0,0,null,1]}"#,
        r#"{"op":"viewport.set_camera_3d","position_m":[0,0,0],"rotation_xyzw":[0,0,0,1],"fov":1}"#,
        r#"{"op":"viewport.set_camera_3d","position_m":[0,0,0],"position_m":[1,1,1],"rotation_xyzw":[0,0,0,1]}"#,
    ] {
        assert!(serde_json::from_str::<ViewportOp>(bad).is_err(), "{bad}");
    }
}

#[test]
fn dimension_is_fixed_even_for_a_no_op_or_an_authored_projection_update() {
    let mut flat = Viewport::new(Isometric2to1);
    let mut world = Viewport::new_3d();
    world.follow_game_projection(Isometric2to1);
    assert!(!world.follows_game_projection());
    let original = world.status(Vec2::ZERO).unwrap();
    assert_eq!(original.projection, Orthogonal);
    assert_eq!(original.camera_3d, Some(EditorPose3d::default()));
    let map = flat.status(Vec2::ZERO).unwrap();
    assert_eq!(map.camera_3d, None);
    for preview in [true, false] {
        let set = camera(EditorPose3d::default());
        assert_eq!(
            run(&mut flat, &[PANEL, set], 0, "agent", preview)
                .unwrap_err()
                .code,
            "view_dimension_mismatch"
        );
        for projection in [Orthogonal, Isometric2to1] {
            let error = run(
                &mut world,
                &[PANEL, SetProjection { projection }],
                0,
                "agent",
                preview,
            )
            .unwrap_err();
            assert_eq!(
                (error.code, error.got.as_str()),
                ("view_dimension_mismatch", "3D viewport")
            );
        }
        assert_eq!(
            run(&mut world, &[set], 0, "agent", preview).unwrap(),
            original
        );
    }
    assert_eq!(flat.status(Vec2::ZERO).unwrap(), map);
    assert!(flat.follows_game_projection());
    assert_eq!(world.audit().len(), 0);
}

#[test]
fn mixed_camera_batch_replays_exact_f64_values_as_one_reversible_edit() {
    // Same f32 renderer inputs as [1, -1.5, 9] and a negative identity.
    let final_pose = EditorPose3d {
        rotation_xyzw: [0., 0., 0., -1.000_000_001],
        ..pose(1.000_000_001)
    };
    let batch = [camera(pose(1.)), PANEL, camera(final_pose)];
    let mut view = Viewport::new_3d();
    let initial = view.status(Vec2::ZERO).unwrap();
    let preview = run(&mut view, &batch, 0, "agent", true).unwrap();
    assert_eq!(preview.camera_3d, Some(final_pose));
    assert_eq!(preview.diagnostics_mode, Panel);
    assert_eq!(preview.revision, 0);
    assert_eq!(view.status(Vec2::ZERO).unwrap(), initial);
    assert_eq!(view.last_tier(), Tier::Read);
    let after = run(&mut view, &batch, 0, "agent", false).unwrap();
    assert_eq!(
        after,
        ViewStatus {
            revision: 1,
            ..preview
        }
    );
    assert_eq!(
        view.undo_label(),
        Some("Set viewport 3D camera and diagnostics")
    );
    let replay: Vec<ViewportOp> =
        serde_json::from_slice(&serde_json::to_vec(&batch).unwrap()).unwrap();
    assert_eq!(
        run(&mut Viewport::new_3d(), &replay, 0, "agent", false).unwrap(),
        after
    );
    assert_eq!(
        run(&mut view, &[PANEL], 0, "studio", false)
            .unwrap_err()
            .code,
        "view_revision_conflict"
    );

    let undo = run(&mut view, &[Undo {}], 1, "studio", true).unwrap();
    assert_eq!(undo.camera_3d, initial.camera_3d);
    assert_eq!(undo.diagnostics_mode, Off);
    assert_eq!(view.status(Vec2::ZERO).unwrap(), after);
    let restored = run(&mut view, &[Undo {}], 1, "studio", false).unwrap();
    assert_eq!(
        restored,
        ViewStatus {
            revision: 2,
            ..undo
        }
    );
    // A set followed by a reset must not consume the redo branch.
    let cancel = [camera(final_pose), camera(EditorPose3d::default())];
    assert_eq!(
        run(&mut view, &cancel, 2, "agent", false).unwrap(),
        restored
    );
    assert_eq!(
        run(&mut view, &[Redo {}], 2, "agent", false).unwrap(),
        ViewStatus {
            revision: 3,
            ..after
        }
    );
    assert_eq!(view.audit().map(|c| c.entry).collect::<Vec<_>>(), [1, 1, 1]);
    assert_eq!(view.last_tier(), Tier::Write);
    view.restart_history();
    let reset = view.status(Vec2::ZERO).unwrap();
    assert_eq!(reset.camera_3d, Some(final_pose));
    assert!(reset.revision > 3 && !reset.can_undo && !reset.can_redo);
}

#[test]
fn every_pose_is_checked_before_the_batch_even_if_a_later_set_would_replace_it() {
    let mut view = Viewport::new_3d();
    let initial = view.status(Vec2::ZERO).unwrap();
    for (x, w, code, path) in [
        (f64::NAN, 1., "non_finite", "position_m[0]"),
        (0., f64::INFINITY, "non_finite", "rotation_xyzw[3]"),
        (-10_000.000_001, 1., "out_of_range", "position_m[0]"),
        (0., 0., "quat_not_unit", "rotation_xyzw"),
        (0., 0.99995, "quat_not_unit", "rotation_xyzw"),
    ] {
        let bad = EditorPose3d {
            rotation_xyzw: [0., 0., 0., w],
            ..pose(x)
        };
        let batch = [PANEL, camera(bad), camera(pose(1.))];
        for preview in [true, false] {
            let error = run(&mut view, &batch, 0, "agent", preview).unwrap_err();
            assert_eq!((error.code, error.path), (code, path));
            assert!(!error.got.is_empty() && !error.hint.is_empty());
            assert_eq!(view.status(Vec2::ZERO).unwrap(), initial);
        }
    }
    assert_eq!(view.audit().len(), 0);
}

#[test]
fn camera_schema_replaces_only_the_2d_projection_command() {
    let flat = ComponentRegistry::viewport_ops_schema();
    let world = ComponentRegistry::viewport_ops_schema_3d();
    let map_ops = flat["items"]["oneOf"].as_array().unwrap();
    let ops = world["items"]["oneOf"].as_array().unwrap();
    assert_eq!(ops.len(), 4);
    assert_eq!(map_ops.len(), 4);
    assert_eq!(
        map_ops[0]["properties"]["op"]["const"],
        "viewport.set_projection"
    );
    assert_eq!(&ops[1..], &map_ops[1..]);
    let schema = &ops[0];
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(
        schema["required"],
        serde_json::json!(["op", "position_m", "rotation_xyzw"])
    );
    let fields = &schema["properties"];
    let command = serde_json::to_value(camera(pose(3.))).unwrap();
    assert_eq!(fields["op"]["const"], command["op"]);
    for (field, len) in [("position_m", 3), ("rotation_xyzw", 4)] {
        assert_eq!(fields[field]["type"], "array");
        assert_eq!(fields[field]["minItems"], len);
        assert_eq!(fields[field]["maxItems"], len);
        assert_eq!(fields[field]["items"]["type"], "number");
    }
    assert_eq!(fields["position_m"]["items"]["minimum"], -10_000);
    assert_eq!(fields["position_m"]["items"]["maximum"], 10_000);
}

fn gesture(view: &mut Viewport, req: ViewRequest<'_>, start: u64) -> Result<ViewStatus, ViewError> {
    view.execute_camera_gesture(
        req,
        &ComponentRegistry::new(),
        &PrefabRegistry::new(),
        None,
        start,
    )
}

#[test]
fn drag_merges_only_changed_frames_and_restores_first_and_last_poses() {
    let mut view = Viewport::new_3d();
    let first = [camera(pose(1.))];
    let last = [camera(pose(2.))];
    let original = view.status(Vec2::ZERO).unwrap();
    let committed = gesture(&mut view, request(&first, 0, "studio", false), 0).unwrap();
    assert_eq!(committed.revision, 1);
    assert_eq!(
        gesture(&mut view, request(&first, 1, "studio", false), 0).unwrap(),
        committed
    );
    let preview = gesture(&mut view, request(&last, 1, "studio", true), 0).unwrap();
    assert_eq!(preview.camera_3d, Some(pose(2.)));
    assert_eq!(view.status(Vec2::ZERO).unwrap(), committed);
    for (req, code) in [
        (request(&last, 0, "studio", false), "view_revision_conflict"),
        (request(&last, 1, "agent", false), "view_gesture_conflict"),
        (
            request(&[camera(pose(f64::NEG_INFINITY))], 1, "studio", false),
            "non_finite",
        ),
    ] {
        assert_eq!(gesture(&mut view, req, 0).unwrap_err().code, code);
        assert_eq!(view.status(Vec2::ZERO).unwrap(), committed);
    }
    let changed = gesture(&mut view, request(&last, 1, "studio", false), 0).unwrap();
    assert_eq!(
        changed,
        ViewStatus {
            revision: 2,
            ..preview
        }
    );
    assert_eq!(view.audit().len(), 1);
    let log = view.audit().next().unwrap();
    assert_eq!((log.entry, log.first_revision, log.revision), (1, 1, 2));
    assert_eq!(log.actor.as_deref(), Some("studio"));
    let undo = run(&mut view, &[Undo {}], 2, "agent", false).unwrap();
    assert_eq!(undo.camera_3d, original.camera_3d);
    assert!(!undo.can_undo && undo.can_redo);
    let redo = run(&mut view, &[Redo {}], 3, "studio", false).unwrap();
    assert_eq!(redo.camera_3d, Some(pose(2.)));
    assert_eq!(
        gesture(&mut view, request(&first, 4, "studio", false), 0)
            .unwrap_err()
            .code,
        "view_gesture_conflict"
    );
    gesture(&mut view, request(&first, 4, "studio", false), 4).unwrap();
    let reverted = run(&mut view, &[Undo {}], 5, "studio", false).unwrap();
    assert_eq!(reverted.camera_3d, redo.camera_3d);
    assert!(reverted.can_undo);
}

#[test]
fn intervening_edits_and_ordinary_camera_sets_cannot_be_reclaimed_as_a_drag() {
    for (actor, op) in [("agent", PANEL), ("studio", camera(pose(2.)))] {
        let mut view = Viewport::new_3d();
        let frame = [camera(pose(1.))];
        gesture(&mut view, request(&frame, 0, "studio", false), 0).unwrap();
        let changed = run(&mut view, &[op], 1, actor, false).unwrap();
        for start in [0, 1, u64::MAX] {
            let err = gesture(&mut view, request(&frame, 2, "studio", false), start).unwrap_err();
            assert_eq!(
                (err.code, err.path),
                ("view_gesture_conflict", "camera_gesture_start")
            );
        }
        assert_eq!(view.status(Vec2::ZERO).unwrap(), changed);
        let previous = run(&mut view, &[Undo {}], 2, "studio", false).unwrap();
        assert_eq!(previous.camera_3d, Some(pose(1.)));
        assert_eq!(previous.diagnostics_mode, Off);
        assert_eq!(
            gesture(&mut view, request(&frame, 3, "studio", true), 0)
                .unwrap_err()
                .code,
            "view_gesture_conflict"
        );
    }
}

#[test]
fn hosted_camera_frames_cannot_bypass_execute_on_play_or_its_inverse() {
    let mut view = Viewport::new_3d();
    let registry = ComponentRegistry::new();
    let prefabs = PrefabRegistry::new();
    let play = Studio {
        controls: StudioPatch {
            playing: Some(true),
            ..Default::default()
        },
    };
    let frame = camera(pose(7.));
    let current = StudioControls::default();
    for ops in [&[play][..], &[play, frame], &[Undo {}], &[frame, PANEL]] {
        let err = view
            .execute_camera_gesture(
                request(ops, 0, "agent", false),
                &registry,
                &prefabs,
                Some(current),
                0,
            )
            .unwrap_err();
        assert_eq!(err.code, "invalid_view_batch");
    }
    assert_eq!(view.revision(), 0);
    let started = view
        .execute_hosted(
            request(&[play], 0, "studio", false),
            &registry,
            &prefabs,
            current,
            true,
        )
        .unwrap();
    let active = started.studio_controls.unwrap();
    assert!(active.playing);
    assert_eq!(view.last_tier(), Tier::Execute);
    let moved = view
        .execute_camera_gesture(
            request(&[frame], 1, "agent", false),
            &registry,
            &prefabs,
            Some(active),
            1,
        )
        .unwrap();
    assert_eq!(moved.studio_controls, Some(active));
    assert_eq!(moved.camera_3d, Some(pose(7.)));
    assert_eq!(view.last_tier(), Tier::Write);
    let undone = view
        .execute_hosted(
            request(&[Undo {}], 2, "studio", false),
            &registry,
            &prefabs,
            active,
            false,
        )
        .unwrap();
    assert_eq!(
        undone,
        ViewStatus {
            revision: 3,
            can_redo: true,
            ..started
        }
    );
    let refusal = view
        .execute_hosted(
            request(&[Undo {}], 3, "agent", false),
            &registry,
            &prefabs,
            active,
            false,
        )
        .unwrap_err();
    assert_eq!(refusal.code, "permission_denied");
    assert_eq!(view.revision(), 3);
    let preview = view
        .execute_hosted(
            request(&[Undo {}], 3, "agent", true),
            &registry,
            &prefabs,
            active,
            false,
        )
        .unwrap();
    assert!(!preview.studio_controls.unwrap().playing);
    assert_eq!(view.revision(), 3);
    let restored = view
        .execute_hosted(
            request(&[Redo {}], 3, "agent", false),
            &registry,
            &prefabs,
            active,
            false,
        )
        .unwrap();
    assert_eq!(
        restored,
        ViewStatus {
            revision: 4,
            ..moved
        }
    );
}
