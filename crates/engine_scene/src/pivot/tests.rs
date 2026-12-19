use super::*;

const UNIT: [f64; 4] = [0., 0., 0., 1.];
const ROTATE: PivotOp = PivotOp {
    pivot_m: [0.; 3],
    rotation_xyzw: Some(UNIT),
    scale: None,
};
const SCALE: PivotOp = PivotOp {
    rotation_xyzw: None,
    scale: Some([1.; 3]),
    ..ROTATE
};
const BOTH: PivotOp = PivotOp {
    scale: SCALE.scale,
    ..ROTATE
};

fn root(id: u64) -> PivotStart {
    PivotStart {
        entity: SceneEntityId(id),
        frame: PivotFrame::Root3d,
        position_m: [0.; 3],
        rotation_xyzw: UNIT,
        scale: [1.; 3],
    }
}

fn field(edit: &SceneEdit) -> (u64, &str, &Value) {
    let SceneEdit::Set {
        entity,
        component,
        field,
        value,
    } = edit
    else {
        panic!("expected an absolute component.set, got {edit:?}");
    };
    assert_eq!(component, "engine.transform");
    (entity.0, field, value)
}

fn bits(number: &Value) -> u32 {
    f32_of(number.as_f64().unwrap()).unwrap().to_bits()
}

#[test]
fn root_scale_precedes_rotation_and_world_delta_multiplies_on_the_left() {
    let mut input = root(u64::MAX);
    input.position_m = [4., 3., 0.];
    input.rotation_xyzw = [1., 0., 0., 0.];
    input.scale = [1.5, 2., 1.];
    // This exact unit delta cycles the axes, (x,y,z) -> (z,x,y).
    let op = PivotOp {
        pivot_m: [1., 2., 3.],
        rotation_xyzw: Some([0.5; 4]),
        scale: Some([2., 0.5, 3.]),
    };
    let writes = plan_pivot(&[input], &op, 5).unwrap();
    let wire = serde_json::to_string(&writes).unwrap();
    assert_eq!(
        wire,
        concat!(
            r#"[{"op":"component.set","entity":"18446744073709551615","component":"engine.transform","field":"xy","value":[-8.0,8.0]},"#,
            r#"{"op":"component.set","entity":"18446744073709551615","component":"engine.transform","field":"z","value":3.5},"#,
            r#"{"op":"component.set","entity":"18446744073709551615","component":"engine.transform","field":"rotation_xyzw","value":[0.5,0.5,-0.5,-0.5]},"#,
            r#"{"op":"component.set","entity":"18446744073709551615","component":"engine.transform","field":"scale_xy","value":[3.0,1.0]},"#,
            r#"{"op":"component.set","entity":"18446744073709551615","component":"engine.transform","field":"scale_z","value":3.0}]"#
        )
    );
    let replay: Vec<SceneEdit> = serde_json::from_str(&wire).unwrap();
    assert_eq!(serde_json::to_string(&replay).unwrap(), wire);
}

#[test]
fn identity_preserves_positions_and_writes_only_the_fixed_fields_in_numeric_order() {
    let mut first = root(2);
    first.position_m = [1e-25, -1e-25, -0.];
    first.rotation_xyzw = [-0., 0., 0., 1.];
    let input = [root(u64::MAX), root(10), first];
    for (mut op, fields) in [
        (ROTATE, &["xy", "z", "rotation_xyzw"][..]),
        (SCALE, &["xy", "z", "scale_xy", "scale_z"][..]),
        (
            BOTH,
            &["xy", "z", "rotation_xyzw", "scale_xy", "scale_z"][..],
        ),
    ] {
        op.pivot_m = [10_000.; 3];
        let writes = plan_pivot(&input, &op, MAX_BATCH_EDITS).unwrap();
        assert_eq!(writes.len(), fields.len() * input.len());
        for (group, id) in writes.chunks(fields.len()).zip([2, 10, u64::MAX]) {
            for (edit, expected) in group.iter().zip(fields) {
                let (entity, path, _) = field(edit);
                assert_eq!((entity, path), (id, *expected));
            }
        }
        let (_, _, xy) = field(&writes[0]);
        assert_eq!(bits(&xy[0]), 1e-25_f32.to_bits());
        assert_eq!(bits(&xy[1]), (-1e-25_f32).to_bits());
        assert_eq!(bits(field(&writes[1]).2), (-0_f32).to_bits());
        if op.rotation_xyzw.is_some() {
            assert_eq!(bits(&field(&writes[2]).2[0]), (-0_f32).to_bits());
        }
        let same = plan_pivot(&[first, root(10), root(u64::MAX)], &op, MAX_BATCH_EDITS).unwrap();
        assert_eq!(
            serde_json::to_vec(&writes).unwrap(),
            serde_json::to_vec(&same).unwrap()
        );
    }
}

#[test]
fn precision_is_retained_until_each_final_component_is_written() {
    // 2^-25 rounds away at 1. Squaring (1 + 2^-25) crosses the f32 midpoint.
    let v = 1. + 1. / 33_554_432.;
    let mut target = root(4);
    target.position_m[0] = v;
    target.scale[1] = v;
    target.rotation_xyzw = [0., 0., v, 0.];
    let op = PivotOp {
        pivot_m: [1., 0., 0.],
        rotation_xyzw: Some([0., 0., 0., v]),
        scale: Some([512., v, 1.]),
    };
    let writes = plan_pivot(&[target], &op, 5).unwrap();
    assert_eq!(bits(&field(&writes[0]).2[0]), 0x3f80_0080);
    assert_eq!(bits(&field(&writes[2]).2[2]), 0x3f80_0001);
    assert_eq!(bits(&field(&writes[3]).2[1]), 0x3f80_0001);
}

#[test]
fn budget_counts_the_actual_expansion_and_all_prior_edits() {
    let starts: Vec<_> = (1..=257).map(root).collect();
    for (op, fitting, cost) in [(ROTATE, 85_u16, 3_u16), (SCALE, 64, 4), (BOTH, 51, 5)] {
        let used = fitting * cost;
        let n = usize::from(fitting);
        assert_eq!(
            op.write_count(u64::from(fitting), MAX_BATCH_EDITS),
            Ok(used)
        );
        assert_eq!(
            plan_pivot(&starts[..n], &op, used).unwrap().len(),
            usize::from(used)
        );
        for (selection, remaining) in [(&starts[..=n], MAX_BATCH_EDITS), (&starts[..n], used - 1)] {
            let err = plan_pivot(selection, &op, remaining).unwrap_err();
            assert_eq!(err.code, "pivot_selection_too_large");
            assert_eq!(err.path, "entities");
            assert_eq!(err.entity, None);
            assert!(!err.hint.is_empty());
            let targets = u64::try_from(selection.len()).unwrap();
            assert_eq!(
                err.got,
                json!({
                    "targets": targets, "writes_per_target": cost,
                    "expanded_writes": targets * u64::from(cost), "remaining": remaining,
                    "max_targets": remaining / cost,
                })
            );
        }
    }
    for n in [256, 257, 1_u64 << 32, u64::MAX] {
        let err = BOTH.write_count(n, 256).unwrap_err();
        assert_eq!(err.code, "pivot_selection_too_large");
        assert_eq!(err.got["targets"], n);
    }
    assert_eq!(
        plan_pivot(&starts, &ROTATE, 256).unwrap_err().code,
        "pivot_selection_too_large"
    );
    assert_eq!(
        ROTATE.write_count(1, 0).unwrap_err().code,
        "pivot_selection_too_large"
    );
    assert_eq!(
        ROTATE.write_count(1, 257).unwrap_err().code,
        "pivot_budget_invalid"
    );
    assert_eq!(
        plan_pivot(&[], &ROTATE, 256).unwrap_err().code,
        "pivot_selection_empty"
    );
    assert_eq!(
        plan_pivot(&starts[..1], &PivotOp::default(), 256)
            .unwrap_err()
            .code,
        "pivot_missing_delta"
    );
}

#[test]
fn distinct_authored_roots_are_required_even_for_identity() {
    let id = u64::MAX;
    let duplicate = plan_pivot(&[root(id), root(1), root(id)], &SCALE, 12).unwrap_err();
    assert_eq!(
        (duplicate.code, duplicate.path.as_str()),
        ("pivot_duplicate_entity", "entities[2]")
    );
    assert_eq!(duplicate.entity, Some(SceneEntityId(id)));
    assert_eq!(duplicate.got, id.to_string());
    for (frame, code) in [
        (PivotFrame::Non3d, "pivot_not_3d"),
        (
            PivotFrame::Parent(SceneEntityId(id)),
            "pivot_parent_unsupported",
        ),
        (PivotFrame::Derived, "pivot_derived_node"),
    ] {
        let inputs = [root(id), PivotStart { frame, ..root(1) }];
        let err = plan_pivot(&inputs, &ROTATE, 6).unwrap_err();
        assert_eq!(err.code, code);
        assert_eq!(err.path, "entities[1]");
        assert_eq!(err.entity, Some(SceneEntityId(1)));
        assert_eq!(err.got["entity"], "1");
        if matches!(frame, PivotFrame::Parent(_)) {
            assert_eq!(err.got["value"]["parent"], id.to_string());
        }
    }
}

#[test]
fn bounds_are_inclusive_and_checked_before_rounding_even_for_untouched_start_fields() {
    let edge = PivotStart {
        position_m: [-10_000., 0., 10_000.],
        scale: [0.001, 1., 10_000.],
        ..root(7)
    };
    plan_pivot(&[edge], &BOTH, 5).unwrap();
    let op = PivotOp {
        pivot_m: [-10_000., 0., 10_000.],
        ..SCALE
    };
    let mut shifted = op;
    shifted.pivot_m[2] += 1e-8;
    let err = plan_pivot(&[edge], &shifted, 4).unwrap_err();
    assert_eq!(err.path, "pivot_m[2]");
    assert_eq!(err.got, shifted.pivot_m[2]);

    let mut past = edge;
    past.scale[0] -= 1e-12;
    let err = plan_pivot(&[past], &ROTATE, 3).unwrap_err();
    assert_eq!(err.code, "out_of_range");
    assert_eq!(err.got["field"], "scale_xy[0]");
    assert_eq!(err.got["phase"], "start");

    // A tiny positive factor is legal if the resulting local scale is legal.
    let shrink = PivotOp {
        scale: Some([1., 1., 0.0001]),
        ..op
    };
    let writes = plan_pivot(&[edge], &shrink, 4).unwrap();
    assert_eq!(field(&writes[3]).2, &json!(1.));
    let mut grow = op;
    grow.scale = Some([1., 1., 1. + 1e-12]);
    let err = plan_pivot(&[edge], &grow, 4).unwrap_err();
    assert_eq!(err.got["field"], "scale_z");
    assert_eq!(err.got["phase"], "result");

    let mut shift = SCALE;
    shift.scale = Some([1. + 1e-12, 1., 1.]);
    let err = plan_pivot(&[root(1), edge], &shift, 8).unwrap_err();
    assert_eq!(err.got["field"], "xy[0]");
    assert_eq!(err.got["phase"], "result");
    assert_eq!(err.entity, Some(edge.entity));
    assert_eq!(err.path, "entities[1]");
    for factor in [-1., -0., 0.] {
        let op = PivotOp {
            scale: Some([1., factor, 1.]),
            ..SCALE
        };
        let err = plan_pivot(&[edge], &op, 4).unwrap_err();
        assert_eq!(err.code, "out_of_range");
        assert_eq!(err.path, "scale[1]");
        assert_eq!(err.got, factor);
    }
}

#[test]
fn squared_unit_limit_applies_to_delta_start_and_product_on_both_sides_of_rounding() {
    let scalar = |w| [0., 0., 0., w];
    for (w, after_f32) in [(0., false), (1.00006, false), (0.99995, true)] {
        // Length 1.00006 passes the Euler length tolerance but fails the 3D
        // squared limit. 0.99995 passes as f64 and fails after rounding.
        let op = PivotOp {
            rotation_xyzw: Some(scalar(w)),
            ..ROTATE
        };
        let delta = plan_pivot(&[root(1)], &op, 3).unwrap_err();
        assert_eq!(delta.code, "quat_not_unit");
        assert_eq!(delta.path, "rotation_xyzw");
        assert_eq!(delta.got["after_f32"], after_f32);
        let target = PivotStart {
            rotation_xyzw: scalar(w),
            ..root(1)
        };
        let start = plan_pivot(&[target], &SCALE, 4).unwrap_err();
        assert_eq!(start.got["phase"], "start");
        assert_eq!(start.got["value"], delta.got);
    }
    for (w, after_f32) in [(1.00004, false), (0.999975, true)] {
        let target = PivotStart {
            rotation_xyzw: scalar(w),
            ..root(1)
        };
        let op = PivotOp {
            rotation_xyzw: Some(scalar(w)),
            ..ROTATE
        };
        let product = plan_pivot(&[target], &op, 3).unwrap_err();
        assert_eq!(product.code, "quat_not_unit");
        assert_eq!(product.got["phase"], "result");
        assert_eq!(product.got["field"], "rotation_xyzw");
        assert_eq!(product.got["value"]["after_f32"], after_f32);
    }
}

#[test]
fn non_finite_inputs_and_overflow_do_not_become_null_wire_values() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (op, path) in [
            (
                PivotOp {
                    pivot_m: [invalid, 0., 0.],
                    ..BOTH
                },
                "pivot_m[0]",
            ),
            (
                PivotOp {
                    scale: Some([1., 1., invalid]),
                    ..BOTH
                },
                "scale[2]",
            ),
            (
                PivotOp {
                    rotation_xyzw: Some([0., invalid, 0., 1.]),
                    ..BOTH
                },
                "rotation_xyzw[1]",
            ),
        ] {
            let err = plan_pivot(&[root(1)], &op, 5).unwrap_err();
            assert_eq!(err.code, "non_finite");
            assert_eq!(err.path, path);
            assert_eq!(err.got, invalid.to_string());
        }
        let mut bad = root(9);
        bad.position_m[2] = invalid;
        let err = plan_pivot(&[bad, root(1)], &BOTH, 10).unwrap_err();
        assert_eq!(err.path, "entities[0]");
        assert_eq!(err.got["field"], "z");
        assert_eq!(err.got["value"], invalid.to_string());
    }
    let op = PivotOp {
        scale: Some([f64::MAX, 1., 1.]),
        ..SCALE
    };
    let target = PivotStart {
        scale: [2., 1., 1.],
        ..root(5)
    };
    let result = plan_pivot(&[target], &op, 4).unwrap_err();
    assert_eq!(result.code, "non_finite");
    assert_eq!(result.got["value"], "inf");
    let op = PivotOp {
        rotation_xyzw: Some([f64::MAX; 4]),
        ..ROTATE
    };
    let err = plan_pivot(&[root(1)], &op, 3).unwrap_err();
    assert_eq!(err.code, "quat_not_unit");
    assert_eq!(err.got["norm_squared"], "inf");
}

#[test]
fn each_frame_uses_the_frozen_start_even_after_a_rejected_candidate() {
    let input = [PivotStart {
        position_m: [1., 2., 3.],
        ..root(5)
    }];
    let original = input;
    for frame in 1..=30 {
        let pitch = 60. + 2. * f64::from(frame);
        let rotation = crate::rotation::quat_from_euler_yxz_deg([0., pitch, 0.]).unwrap();
        let op = PivotOp {
            rotation_xyzw: Some(rotation),
            ..ROTATE
        };
        let edits = plan_pivot(&input, &op, 3).unwrap();
        if frame == 15 {
            assert_eq!(field(&edits[0]).2, &json!([1., -3.]));
            assert_eq!(field(&edits[1]).2, &json!(2.));
            let rejected = PivotOp {
                scale: Some([0.; 3]),
                ..op
            };
            assert!(plan_pivot(&input, &rejected, 5).is_err());
        }
    }
    let reset = plan_pivot(&input, &ROTATE, 3).unwrap();
    assert_eq!(field(&reset[0]).2, &json!([1., 2.]));
    assert_eq!(field(&reset[1]).2, &json!(3.));
    assert_eq!(input, original);
}
