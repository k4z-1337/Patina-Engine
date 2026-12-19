use super::*;
use crate::{
    PivotFrame, PivotStart, SceneEntityId,
    command_bus::SceneEdit,
    plan_pivot,
    rotation::euler_yxz_deg_from_quat,
    viewport::geometry3d::{Aperture3d, EditorPose3d, Lens3d},
};
use Axis3d::{X, Y, Z};
use GizmoDelta3d::{Pivot, Translate};
use GizmoTool3d as Tool;
use glam::DQuat;
use serde_json::json;

fn facing(axis: Axis3d) -> View3d {
    let angles = match axis {
        X => [90., 0., 0.],
        Y => [0., -90., 0.],
        Z => [0., 0., 0.],
    };
    View3d {
        pose: EditorPose3d {
            position_m: (10. * axis.unit()).to_array(),
            rotation_xyzw: quat_from_euler_yxz_deg(angles).unwrap(),
        },
        lens: Lens3d::Orthographic { vertical_size: 10. },
        near: 0.1,
        far: 250.,
        aperture: Aperture3d {
            origin: DVec2::new(17.25, 33.5),
            size: DVec2::new(640., 320.),
            raster: [1280, 640],
        },
    }
}

fn screen(view: View3d, p: DVec3) -> DVec2 {
    view.world_to_screen(p).unwrap().unwrap()
}

fn drag(gizmo: Gizmo3d, p: DVec2, snap: GizmoSnap3d) -> GizmoDrag3d {
    gizmo.begin_drag(p, &[], snap).unwrap().unwrap()
}

fn pivot_op(drag: GizmoDrag3d, p: DVec2) -> PivotOp {
    let Some(Pivot(op)) = drag.sample(p, &[]).unwrap() else {
        panic!("expected a pivot")
    };
    op
}

#[test]
fn select_uses_the_presented_aperture_and_occlusion_even_at_a_tie() {
    let view = facing(Z);
    let center = screen(view, DVec3::ZERO);
    let gizmo = Gizmo3d::new(view, Tool::Select, DVec3::ZERO);
    let boxes = [u64::MAX, 17].map(|id| PickBox3d {
        entity: SceneEntityId(id),
        position_m: DVec3::ZERO,
        rotation_xyzw: [0., 0., 0., 1.],
        scale: DVec3::ONE,
        local_min: DVec3::splat(-1.),
        local_max: DVec3::ONE,
    });
    assert!(gizmo.segments(&[]).unwrap().is_empty());
    assert_eq!(gizmo.hit(center, &[]).unwrap(), None);
    assert_eq!(
        gizmo.pick(center, &boxes, &[]).unwrap().unwrap().entity,
        SceneEntityId(17)
    );
    let covered = ScreenRect3d {
        min: center - DVec2::ONE,
        max: center + DVec2::ONE,
    };
    assert_eq!(gizmo.pick(center, &boxes, &[covered]).unwrap(), None);
    let edge = view.aperture.origin + view.aperture.size;
    assert_eq!(gizmo.pick(edge, &boxes, &[]).unwrap(), None);
    let bad = ScreenRect3d {
        min: edge,
        max: center,
    };
    assert_eq!(
        gizmo.pick(center, &boxes, &[bad]).unwrap_err().code,
        "invalid_view_overlay"
    );
}

#[test]
fn pick_and_axis_drag_use_the_visible_eye_even_below_one_f32_step() {
    let mut view = facing(Z);
    view.pose.position_m = [8192.0004, 0., 1.];
    view.lens = Lens3d::Orthographic {
        vertical_size: 0.0005,
    };
    let center = view.aperture.origin + 0.5 * view.aperture.size;
    let pivot = DVec3::new(8192., 0., 0.);
    let gizmo = Gizmo3d::new(view, Tool::Translate, pivot);
    let target = PickBox3d {
        entity: SceneEntityId(17),
        position_m: pivot,
        rotation_xyzw: DQuat::IDENTITY.to_array(),
        scale: DVec3::ONE,
        local_min: DVec3::splat(-0.00001),
        local_max: DVec3::splat(0.00001),
    };
    let hit = gizmo.pick(center, &[target], &[]).unwrap().unwrap();
    assert_eq!(hit.entity, target.entity);
    assert_eq!(hit.point_m.x, pivot.x);
    let press = center + DVec2::X * 32.;
    let grab = drag(gizmo, press, GizmoSnap3d::default());
    assert_eq!(grab.handle(), Handle3d::Translate(X));
    let Some(Translate(delta)) = grab.sample(press + DVec2::X * 32., &[]).unwrap() else {
        panic!("expected a displacement along displayed X");
    };
    let metres = f64::from(0.0005_f32) * 32. / view.aperture.size.y;
    assert!(DVec3::from_array(delta).abs_diff_eq(DVec3::X * metres, 2e-12));
}

#[test]
fn world_axis_drag_uses_start_rays_on_a_stretched_perspective_image() {
    let mut view = facing(Z);
    view.lens = Lens3d::Perspective {
        fov_y_radians: 50_f64.to_radians(),
    };
    view.aperture.raster = [1920, 480];
    let pivot = DVec3::new(0.25, -1., 0.);
    let gizmo = Gizmo3d::new(view, Tool::Translate, pivot);
    let cursor = |x| screen(view, pivot + DVec3::X * x);
    let grab = drag(
        gizmo,
        cursor(1.5),
        GizmoSnap3d {
            translation_m: Some(0.25),
            ..Default::default()
        },
    );
    assert_eq!(grab.handle(), Handle3d::Translate(X));
    for (x, delta) in [(2.14, 0.75), (0.86, -0.75), (1.5, 0.), (2.14, 0.75)] {
        assert_eq!(
            grab.sample(cursor(x), &[]).unwrap(),
            Some(Translate([delta, 0., 0.]))
        );
    }
}

#[test]
fn every_positive_plane_handle_moves_only_its_two_axes() {
    for (axis, plane) in [(Z, Plane3d::XY), (X, Plane3d::YZ), (Y, Plane3d::XZ)] {
        let view = facing(axis);
        let gizmo = Gizmo3d::new(view, Tool::Translate, DVec3::ZERO);
        let (u, v) = plane.axes();
        let start = (u + v) * 0.68;
        let grab = drag(
            gizmo,
            screen(view, start),
            GizmoSnap3d {
                translation_m: Some(0.5),
                ..Default::default()
            },
        );
        assert_eq!(grab.handle(), Handle3d::TranslatePlane(plane));
        let next = screen(view, start + u * 0.65 - v * 0.8);
        assert_eq!(
            grab.sample(next, &[]).unwrap(),
            Some(Translate((u * 0.5 - v).to_array()))
        );
        for line in gizmo.segments(&[]).unwrap() {
            assert_ne!(line.handle, Handle3d::Translate(axis));
            if let Handle3d::TranslatePlane(shown) = line.handle {
                assert_eq!(shown, plane);
            }
        }
    }
}

#[test]
fn clipping_splits_a_shaft_and_a_new_overlay_suspends_the_current_sample() {
    let view = facing(Z);
    let center = screen(view, DVec3::ZERO);
    let gizmo = Gizmo3d::new(view, Tool::Translate, DVec3::ZERO);
    let point = |offset| center + DVec2::X * offset;
    let overlay = ScreenRect3d {
        min: center + DVec2::new(24., -10.),
        max: center + DVec2::new(36., 10.),
    };
    let lines = gizmo.segments(&[overlay]).unwrap();
    let mut x = lines.iter().filter(|s| s.handle == Handle3d::Translate(X));
    assert!(x.next().unwrap().b.x < overlay.min.x);
    assert!(x.next().unwrap().a.x > overlay.max.x);
    assert!(x.next().is_none());
    assert_eq!(gizmo.hit(point(30.), &[overlay]).unwrap(), None);
    let press = point(16.);
    let grab = gizmo
        .begin_drag(press, &[overlay], GizmoSnap3d::default())
        .unwrap()
        .unwrap();
    assert_eq!(grab.sample(point(30.), &[overlay]).unwrap(), None);
    assert_eq!(grab.sample(point(321.), &[]).unwrap(), None);
    let Some(Translate(delta)) = grab.sample(point(48.), &[overlay]).unwrap() else {
        panic!("expected the exposed shaft to remain usable");
    };
    assert!(DVec3::from_array(delta).abs_diff_eq(DVec3::X, 1e-12));
    assert_eq!(grab.sample(press, &[]).unwrap(), Some(Translate([0.; 3])));
}

#[test]
fn behind_near_and_far_pivots_are_hidden_and_partial_axes_end_inside() {
    let view = facing(Z);
    for z in [11., 9.99, -241.] {
        let gizmo = Gizmo3d::new(view, Tool::Rotate, DVec3::Z * z);
        assert!(gizmo.segments(&[]).unwrap().is_empty());
        assert_eq!(gizmo.hit(screen(view, DVec3::ZERO), &[]).unwrap(), None);
    }
    let gizmo = Gizmo3d::new(view, Tool::Translate, DVec3::X * 9.3);
    let axes = gizmo.segments(&[]).unwrap();
    let tip = axes
        .iter()
        .find(|s| s.handle == Handle3d::Translate(X))
        .unwrap()
        .b;
    let edge = view.aperture.origin.x + view.aperture.size.x;
    assert!(tip.x < edge && edge - tip.x < 0.001);
    assert_eq!(gizmo.hit(DVec2::new(edge, tip.y), &[]).unwrap(), None);
}

#[test]
fn axis_scale_rejects_bad_frames_and_uniform_scale_preserves_the_pivot() {
    let view = facing(Z);
    let pivot = DVec3::new(1., -0.5, 0.);
    let center = screen(view, pivot);
    let gizmo = Gizmo3d::new(view, Tool::Scale, pivot);
    let point = |offset| center + DVec2::X * offset;
    let snap = GizmoSnap3d {
        scale_step: Some(0.25),
        ..Default::default()
    };
    let axis = drag(gizmo, point(32.), snap);
    assert_eq!(axis.handle(), Handle3d::Scale(X));
    assert_eq!(pivot_op(axis, point(50.)).scale, Some([1.5, 1., 1.]));
    for offset in [-32., 0., 1.] {
        let err = axis.sample(point(offset), &[]).unwrap_err();
        assert_eq!((err.code, err.path), ("out_of_range", "scale"));
    }
    assert_eq!(pivot_op(axis, point(64.)).scale, Some([2., 1., 1.]));
    // Midway between the square edge and the shaft, use the stable tie rule.
    assert_eq!(
        gizmo.hit(point(8.5), &[]).unwrap(),
        Some(Handle3d::UniformScale)
    );
    let uniform = drag(gizmo, center, snap);
    assert_eq!(uniform.handle(), Handle3d::UniformScale);
    let op = pivot_op(uniform, point(64.));
    assert_eq!(
        op,
        PivotOp {
            pivot_m: pivot.to_array(),
            scale: Some([2.; 3]),
            rotation_xyzw: None
        }
    );
    assert!(uniform.sample(point(-64.), &[]).is_err());
    assert_eq!(pivot_op(uniform, center).scale, Some([1.; 3]));
    let invalid = GizmoSnap3d {
        scale_step: Some(0.),
        ..Default::default()
    };
    assert_eq!(
        gizmo.begin_drag(center, &[], invalid).unwrap_err().code,
        "invalid_gizmo_snap"
    );
}

#[test]
fn rotated_box_scales_the_root_offset_and_the_matching_local_channel() {
    let view = facing(Z);
    let pivot = DVec3::new(1., 1., 0.);
    let gizmo = Gizmo3d::new(view, Tool::Scale, pivot);
    let center = screen(view, pivot);
    let grab = drag(gizmo, center + 32. * DVec2::X, GizmoSnap3d::default());
    assert_eq!(grab.handle(), Handle3d::Scale(X));
    let op = pivot_op(grab, center + 64. * DVec2::X);
    let target = PivotStart {
        entity: SceneEntityId(7),
        frame: PivotFrame::Root3d,
        position_m: [3., 2., 1.],
        rotation_xyzw: quat_from_euler_yxz_deg([0., 0., 90.]).unwrap(),
        scale: [3., 4., 5.],
    };
    // The box centre moves two metres along world X. Local X doubles even
    // though it points along world Y, with no additional rotation edit.
    let writes = plan_pivot(&[target], &op, 4).unwrap();
    let expected = [
        ("xy", json!([5., 2.])),
        ("z", json!(1.)),
        ("scale_xy", json!([6., 4.])),
        ("scale_z", json!(5.)),
    ];
    assert_eq!(writes.len(), expected.len());
    for (write, (name, expected)) in writes.iter().zip(expected) {
        let SceneEdit::Set { field, value, .. } = write else {
            panic!("expected component.set");
        };
        assert_eq!(field, name);
        assert_eq!(value, &expected);
    }
}

#[test]
fn directed_rings_use_shared_yxz_rotation_and_the_pivot_planner() {
    for axis in [X, Y, Z] {
        let view = facing(axis);
        let gizmo = Gizmo3d::new(view, Tool::Rotate, DVec3::ZERO);
        let (u, v) = axis.ring();
        let cursor = |direction| screen(view, direction * 2.);
        let grab = drag(
            gizmo,
            cursor(u),
            GizmoSnap3d {
                rotation_deg: Some(15.),
                ..Default::default()
            },
        );
        assert_eq!(grab.handle(), Handle3d::Rotate(axis));
        assert!(
            gizmo
                .segments(&[])
                .unwrap()
                .iter()
                .all(|s| s.handle == grab.handle())
        );
        let (s, c) = libm::sincos(86_f64.to_radians());
        let op = pivot_op(grab, cursor(c * u + s * v));
        let q = DQuat::from_array(op.rotation_xyzw.unwrap());
        assert!((q * u).abs_diff_eq(v, 1e-12));
        assert_eq!(op.scale, None);
        let target = PivotStart {
            entity: SceneEntityId(1),
            frame: PivotFrame::Root3d,
            position_m: u.to_array(),
            rotation_xyzw: DQuat::IDENTITY.to_array(),
            scale: [1.; 3],
        };
        let writes = plan_pivot(&[target], &op, 3).unwrap();
        assert_eq!(writes.len(), 3);
        let reverse = pivot_op(grab, cursor(-v));
        assert!((DQuat::from_array(reverse.rotation_xyzw.unwrap()) * u).abs_diff_eq(-v, 1e-12));
    }
}

#[test]
fn crossing_the_rotation_center_suspends_only_the_ambiguous_sample() {
    let mut view = facing(Z);
    let pivot = DVec3::new(0.1, 0.3, 0.);
    let gizmo = Gizmo3d::new(view, Tool::Rotate, pivot);
    let center = screen(view, pivot);
    let press = screen(view, pivot + DVec3::X * 2.);
    let grab = drag(gizmo, press, GizmoSnap3d::default());
    assert_eq!(grab.sample(center, &[]).unwrap(), None);
    assert_eq!(grab.sample(center + DVec2::Y * 0.5, &[]).unwrap(), None);
    assert_eq!(
        pivot_op(grab, press).rotation_xyzw,
        Some(DQuat::IDENTITY.to_array())
    );
    let next = pivot_op(grab, screen(view, pivot + DVec3::Y * 2.));
    let q = DQuat::from_array(next.rotation_xyzw.unwrap());
    assert!((q * DVec3::X).abs_diff_eq(DVec3::Y, 1e-12));

    // On an extremely narrow view the ring itself can fall within the
    // hit tolerance at its centre. Neither hover nor press may grab it there.
    view.aperture.size.x = 32.;
    let thin = Gizmo3d::new(view, Tool::Rotate, pivot);
    let center = screen(view, pivot);
    assert_eq!(thin.hit(center, &[]).unwrap(), None);
    assert_eq!(
        thin.begin_drag(center, &[], GizmoSnap3d::default())
            .unwrap(),
        None
    );
    assert_eq!(
        thin.hit(screen(view, pivot + DVec3::X * 2.), &[]).unwrap(),
        Some(Handle3d::Rotate(Z))
    );
}

#[test]
fn thirty_samples_through_a_pitch_pole_preserve_the_original_grab() {
    let view = facing(X);
    let gizmo = Gizmo3d::new(view, Tool::Rotate, DVec3::ZERO);
    let cursor = |deg: f64| {
        let (s, c) = libm::sincos(deg.to_radians());
        screen(view, 2. * DVec3::new(0., c, s))
    };
    let grab = drag(gizmo, cursor(0.), GizmoSnap3d::default());
    let direct = pivot_op(grab, cursor(150.));
    let mut hint = [0.; 3];
    for frame in 1..=30 {
        let degrees = 5. * f64::from(frame);
        let op = pivot_op(grab, cursor(degrees));
        hint = euler_yxz_deg_from_quat(op.rotation_xyzw.unwrap(), Some(hint)).unwrap();
        assert!((hint[1] - degrees).abs() < 1e-8, "{hint:?}");
    }
    assert_eq!(pivot_op(grab, cursor(150.)), direct);
}
