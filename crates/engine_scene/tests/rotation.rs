//! 3D-1 C1 #7: `engine_scene::rotation`, the inspector and gizmo conversion between
//! `rotation_xyzw` quaternions and `[yaw, pitch, roll]` degrees (right-handed, Y-up, local
//! intrinsic YXZ). These tests run natively and on `wasm32-wasip1` under Wasmtime; the golden
//! bits and the composition digest must match on both. CI runs them natively only until the
//! wasip1 job adds them (HANDOFF item 430).

#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use engine_scene::rotation::{
    HINT_LIMIT_DEG, HINT_ROLL_TOLERANCE, QUAT_UNIT_TOLERANCE, ROTATION_POLE_EPS, RotationError,
    align_hemisphere, check_unit_quat, euler_yxz_deg_from_quat, quat_from_euler_yxz_deg,
};
use std::f64::consts::FRAC_1_SQRT_2 as K;

const ROUND_TRIP_TOLERANCE: f64 = 1e-12;

fn quat(angles: [f64; 3]) -> [f64; 4] {
    quat_from_euler_yxz_deg(angles).expect("finite angles convert")
}

fn euler(q: [f64; 4], hint: Option<[f64; 3]>) -> [f64; 3] {
    euler_yxz_deg_from_quat(q, hint).expect("unit quaternion converts")
}

/// Hamilton product `a * b` in `[x, y, z, w]` order.
fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// `q v q*` for a unit `q`.
fn rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let p = qmul(
        qmul(q, [v[0], v[1], v[2], 0.0]),
        [-q[0], -q[1], -q[2], q[3]],
    );
    [p[0], p[1], p[2]]
}

fn max_diff(a: [f64; 4], b: [f64; 4]) -> f64 {
    (0..4).map(|i| (a[i] - b[i]).abs()).fold(0.0, f64::max)
}

/// The distance between `a` and the nearer of `b` and `-b`.
fn diff_up_to_sign(a: [f64; 4], b: [f64; 4]) -> f64 {
    max_diff(a, b).min(max_diff(a, b.map(|v| -v)))
}

fn assert_same_rotation(a: [f64; 4], b: [f64; 4], tolerance: f64, context: &str) {
    let d = diff_up_to_sign(a, b);
    assert!(d <= tolerance, "{context}: {a:?} vs {b:?} differ by {d:e}");
}

fn assert_angles_close(got: [f64; 3], want: [f64; 3], tolerance: f64, context: &str) {
    for i in 0..3 {
        assert!(
            (got[i] - want[i]).abs() <= tolerance,
            "{context}: got {got:?}, want {want:?}"
        );
    }
}

fn assert_vec_close(got: [f64; 3], want: [f64; 3]) {
    for i in 0..3 {
        assert!(
            (got[i] - want[i]).abs() <= 1e-15,
            "got {got:?}, want {want:?}"
        );
    }
}

fn normalize(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    q.map(|v| v / n)
}

/// A fixed 64-bit LCG (Knuth's MMIX constants); results take the top 32 bits.
struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let top = u32::try_from(self.0 >> 32).expect("a u64 shifted right by 32 fits in u32");
        f64::from(top) / 4_294_967_296.0
    }

    /// A value in `[-limit, limit)`.
    fn next_signed(&mut self, limit: f64) -> f64 {
        (self.next_unit() * 2.0 - 1.0) * limit
    }

    fn next_angles(&mut self, limit: f64) -> [f64; 3] {
        [
            self.next_signed(limit),
            self.next_signed(limit),
            self.next_signed(limit),
        ]
    }
}

/// `1 - |sin(pitch)|` in the module's exact algebraic form, `2 min(u1, u2) / (u1 + u2)`.
fn pole_gap(q: [f64; 4]) -> f64 {
    let [x, y, z, w] = q;
    let u1 = (w + x) * (w + x) + (y - z) * (y - z);
    let u2 = (w - x) * (w - x) + (y + z) * (y + z);
    2.0 * u1.min(u2) / (u1 + u2)
}

fn assert_canonical(e: [f64; 3], context: &str) {
    assert!(e[0] > -180.0 && e[0] <= 180.0, "{context}: yaw {e:?}");
    assert!((-90.0..=90.0).contains(&e[1]), "{context}: pitch {e:?}");
    assert!(e[2] > -180.0 && e[2] <= 180.0, "{context}: roll {e:?}");
}

#[test]
fn identity() {
    assert_eq!(quat([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(euler([0.0, 0.0, 0.0, 1.0], None), [0.0, 0.0, 0.0]);
    assert_eq!(euler([0.0, 0.0, 0.0, -1.0], None), [0.0, 0.0, 0.0]);
    // Raw product: two half-turn sign flips cancel (yaw 360 and roll 1080 each negate).
    assert_eq!(quat([360.0, -720.0, 1080.0]), [0.0, 0.0, 0.0, 1.0]);
    // One full turn on one axis is the same rotation with the opposite sign; no flip back.
    assert_eq!(quat([360.0, 0.0, 0.0]), [0.0, 0.0, 0.0, -1.0]);
}

#[test]
fn single_axes_at_plus_minus_90_and_180_are_exact() {
    let cases: [([f64; 3], [f64; 4], [f64; 3]); 9] = [
        ([90.0, 0.0, 0.0], [0.0, K, 0.0, K], [90.0, 0.0, 0.0]),
        ([-90.0, 0.0, 0.0], [0.0, -K, 0.0, K], [-90.0, 0.0, 0.0]),
        ([180.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [180.0, 0.0, 0.0]),
        ([0.0, 90.0, 0.0], [K, 0.0, 0.0, K], [0.0, 90.0, 0.0]),
        ([0.0, -90.0, 0.0], [-K, 0.0, 0.0, K], [0.0, -90.0, 0.0]),
        // Pitch 180 is canonically yaw 180, pitch 0, roll 180.
        ([0.0, 180.0, 0.0], [1.0, 0.0, 0.0, 0.0], [180.0, 0.0, 180.0]),
        ([0.0, 0.0, 90.0], [0.0, 0.0, K, K], [0.0, 0.0, 90.0]),
        ([0.0, 0.0, -90.0], [0.0, 0.0, -K, K], [0.0, 0.0, -90.0]),
        ([0.0, 0.0, 180.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 180.0]),
    ];
    for (angles, want_q, want_e) in cases {
        let q = quat(angles);
        assert_eq!(q, want_q, "quat of {angles:?}");
        assert_eq!(euler(q, None), want_e, "euler of {angles:?}");
    }
    // Zeros keep the sign the raw arithmetic gives them.
    assert_eq!(
        quat([180.0, 0.0, 0.0]).map(f64::is_sign_negative),
        [false, false, true, false],
        "yaw 180 is [+0, 1, -0, +0]"
    );
    // -180 and +180 are the same rotation; the raw product gives opposite signs.
    assert_eq!(quat([-180.0, 0.0, 0.0]), [0.0, -1.0, 0.0, 0.0]);
    assert_eq!(quat([0.0, -180.0, 0.0]), [-1.0, 0.0, 0.0, 0.0]);
    assert_eq!(quat([0.0, 0.0, -180.0]), [0.0, 0.0, -1.0, 0.0]);
    for angles in [[-180.0, 0.0, 0.0], [0.0, -180.0, 0.0], [0.0, 0.0, -180.0]] {
        let plus = angles.map(|v: f64| -v);
        assert_eq!(quat(angles), quat(plus).map(|v| -v), "{angles:?}");
        assert_eq!(
            euler(quat(angles), None),
            euler(quat(plus), None),
            "{angles:?}"
        );
    }
}

#[test]
fn align_hemisphere_follows_the_stored_sign() {
    let stored = quat([10.0, 20.0, 30.0]);
    let edited = quat([10.0, 20.0, 31.0]);
    let flipped = edited.map(|v| -v);
    // Same hemisphere: unchanged bits. Opposite: exactly negated back.
    assert_eq!(align_hemisphere(edited, stored), edited);
    assert_eq!(align_hemisphere(flipped, stored), edited);
    assert_eq!(align_hemisphere(edited, stored.map(|v| -v)), flipped);
    // A stored quaternion with w < 0 pulls a fresh w > 0 result over to its side.
    let stored_negative = quat([370.0, 0.0, 0.0]);
    assert!(stored_negative[3] < 0.0);
    let typed = quat([11.0, 0.0, 0.0]);
    assert!(typed[3] > 0.0);
    let written = align_hemisphere(typed, stored_negative);
    assert_eq!(written, typed.map(|v| -v));
    assert_same_rotation(written, typed, 0.0, "same rotation");
    // A zero dot product keeps `new` as it is.
    let a = [1.0, 0.0, 0.0, 0.0];
    let b = [0.0, 0.0, 0.0, 1.0];
    assert_eq!(align_hemisphere(a, b), a);
    assert_eq!(
        align_hemisphere([-1.0, 0.0, 0.0, 0.0], b),
        [-1.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn signs_follow_the_right_handed_y_up_convention() {
    // Yaw +90 about +Y takes +Z to +X; pitch +90 about +X takes +Y to +Z; roll +90 about +Z
    // takes +X to +Y.
    assert_vec_close(
        rotate(quat([90.0, 0.0, 0.0]), [0.0, 0.0, 1.0]),
        [1.0, 0.0, 0.0],
    );
    assert_vec_close(
        rotate(quat([0.0, 90.0, 0.0]), [0.0, 1.0, 0.0]),
        [0.0, 0.0, 1.0],
    );
    assert_vec_close(
        rotate(quat([0.0, 0.0, 90.0]), [1.0, 0.0, 0.0]),
        [0.0, 1.0, 0.0],
    );
    // Negative angles turn the other way.
    assert_vec_close(
        rotate(quat([-90.0, 0.0, 0.0]), [0.0, 0.0, 1.0]),
        [-1.0, 0.0, 0.0],
    );
    assert_vec_close(
        rotate(quat([0.0, -90.0, 0.0]), [0.0, 1.0, 0.0]),
        [0.0, 0.0, -1.0],
    );
    assert_vec_close(
        rotate(quat([0.0, 0.0, -90.0]), [1.0, 0.0, 0.0]),
        [0.0, -1.0, 0.0],
    );
    // Intrinsic Y, then X, then Z: q = qY * qX * qZ.
    let (yaw, pitch, roll) = (37.0, -21.0, 64.0);
    let composed = qmul(
        qmul(quat([yaw, 0.0, 0.0]), quat([0.0, pitch, 0.0])),
        quat([0.0, 0.0, roll]),
    );
    assert_same_rotation(quat([yaw, pitch, roll]), composed, 1e-15, "qY * qX * qZ");
    // Negative single-axis angles read back with their sign.
    assert_angles_close(
        euler(quat([-30.0, 0.0, 0.0]), None),
        [-30.0, 0.0, 0.0],
        1e-12,
        "yaw",
    );
    assert_angles_close(
        euler(quat([0.0, -30.0, 0.0]), None),
        [0.0, -30.0, 0.0],
        1e-12,
        "pitch",
    );
    assert_angles_close(
        euler(quat([0.0, 0.0, -30.0]), None),
        [0.0, 0.0, -30.0],
        1e-12,
        "roll",
    );
}

/// The repository's 3D crates build rotations with `glam::EulerRot::YXZ`; this module is the
/// same rotation, in both directions.
#[test]
fn matches_glam_euler_yxz() {
    let mut rng = Lcg(0x5eed_0007);
    for _ in 0..200 {
        let e = [
            rng.next_signed(180.0),
            rng.next_signed(89.0),
            rng.next_signed(180.0),
        ];
        let g = glam::DQuat::from_euler(
            glam::EulerRot::YXZ,
            e[0].to_radians(),
            e[1].to_radians(),
            e[2].to_radians(),
        );
        let ours = quat(e);
        assert_same_rotation(ours, g.to_array(), 1e-14, "glam from_euler");
        let (gy, gx, gz) = glam::DQuat::from_array(ours).to_euler(glam::EulerRot::YXZ);
        let ge = [gy.to_degrees(), gx.to_degrees(), gz.to_degrees()];
        assert_angles_close(euler(ours, None), ge, 1e-9, "glam to_euler");
    }
}

#[test]
fn north_pole_without_and_with_hint() {
    let q = quat([30.0, 90.0, 20.0]);
    // A fresh pole: roll 0, yaw carries yaw - roll = 10.
    let fresh = euler(q, None);
    assert_eq!(fresh[1], 90.0, "an authored pole reads back exactly");
    assert_eq!(fresh[2], 0.0);
    assert_angles_close(fresh, [10.0, 90.0, 0.0], 1e-12, "fresh north pole");
    assert_same_rotation(quat(fresh), q, ROUND_TRIP_TOLERANCE, "fresh north pole");
    // With a hint, the hint's roll is kept exactly and yaw solved.
    let hinted = euler(q, Some([30.0, 90.0, 20.0]));
    assert_eq!(hinted[2], 20.0);
    assert_angles_close(hinted, [30.0, 90.0, 20.0], 1e-12, "hinted north pole");
    let other = euler(q, Some([0.0, 90.0, 50.0]));
    assert_eq!(other[2], 50.0);
    assert_angles_close(other, [60.0, 90.0, 50.0], 1e-12, "hint roll 50");
    assert_same_rotation(quat(other), q, ROUND_TRIP_TOLERANCE, "hint roll 50");
    // The hint's yaw picks the nearest 360° wrap of the solved yaw.
    let wrapped = euler(q, Some([400.0, 90.0, 20.0]));
    assert_angles_close(wrapped, [390.0, 90.0, 20.0], 1e-12, "hint yaw 400");
    // A hint a whole turn up (pitch 450) keeps that turn.
    let mirrored = euler(q, Some([30.0, 450.0, 20.0]));
    assert_angles_close(mirrored, [30.0, 450.0, 20.0], 1e-12, "hint pitch 450");
}

#[test]
fn south_pole_without_and_with_hint() {
    let q = quat([30.0, -90.0, 20.0]);
    // A fresh pole: roll 0, yaw carries yaw + roll = 50.
    let fresh = euler(q, None);
    assert_eq!(fresh[1], -90.0, "an authored pole reads back exactly");
    assert_eq!(fresh[2], 0.0);
    assert_angles_close(fresh, [50.0, -90.0, 0.0], 1e-12, "fresh south pole");
    assert_same_rotation(quat(fresh), q, ROUND_TRIP_TOLERANCE, "fresh south pole");
    let hinted = euler(q, Some([30.0, -90.0, 20.0]));
    assert_eq!(hinted[2], 20.0);
    assert_angles_close(hinted, [30.0, -90.0, 20.0], 1e-12, "hinted south pole");
    let other = euler(q, Some([0.0, -90.0, -40.0]));
    assert_eq!(other[2], -40.0);
    assert_angles_close(other, [90.0, -90.0, -40.0], 1e-12, "hint roll -40");
    assert_same_rotation(quat(other), q, ROUND_TRIP_TOLERANCE, "hint roll -40");
}

/// The pole threshold is wide enough that `f32` storage of an exact pole still reads as a pole,
/// and narrow enough that a near-pole outside it keeps its own roll.
#[test]
fn pole_threshold_survives_f32_narrowing() {
    let mut rng = Lcg(0x0000_f32f_9013);
    let mut widest_gap = 0.0_f64;
    for _ in 0..500 {
        let yaw = rng.next_signed(180.0);
        let roll = rng.next_signed(180.0);
        for pitch in [90.0, -90.0] {
            // Two f32 sources: our exact pole narrowed to f32 (w == x and y == -z survive the
            // rounding, so its gap is 0, as it is for glam's f32 composition), and the same f32
            // values each moved by -1, 0 or +1 f32 ulp, which models any f32 writer.
            #[allow(clippy::cast_possible_truncation)] // the deliberate f32 storage step
            let narrowed32 = quat([yaw, pitch, roll]).map(|v| v as f32);
            let narrowed = narrowed32.map(f64::from);
            let mut nudged = [0.0_f64; 4];
            for (slot, v) in nudged.iter_mut().zip(narrowed32) {
                let pick = rng.next_unit();
                let moved = if pick < 1.0 / 3.0 {
                    v.next_down()
                } else if pick < 2.0 / 3.0 {
                    v
                } else {
                    v.next_up()
                };
                *slot = f64::from(moved);
            }
            for stored in [narrowed, nudged] {
                widest_gap = widest_gap.max(pole_gap(stored));
                let fresh = euler(stored, None);
                assert_eq!(
                    fresh[2], 0.0,
                    "f32 pole at yaw {yaw} roll {roll} pitch {pitch}"
                );
                assert!((fresh[1].abs() - 90.0).abs() < 1e-4);
                assert_same_rotation(quat(fresh), stored, 1e-6, "f32 pole round trip");
                let hinted = euler(stored, Some([yaw, pitch, roll]));
                assert_eq!(hinted[2], roll, "hint roll kept");
                assert_angles_close(hinted, [yaw, pitch, roll], 1e-4, "f32 pole with hint");
            }
        }
    }
    // The threshold has a wide margin over f32 storage noise.
    println!("widest 1 - |sin(pitch)| of an f32-stored pole: {widest_gap:e}");
    assert!(widest_gap * 50.0 <= ROTATION_POLE_EPS, "{widest_gap:e}");
    // Just inside the threshold (cos(pitch) = 1e-6, 1 - |sin| = 5e-13) is a pole.
    let inside_deg = 90.0 - 1e-6_f64.to_degrees();
    let q = quat([30.0, inside_deg, 20.0]);
    assert!(pole_gap(q) < ROTATION_POLE_EPS);
    let fresh = euler(q, None);
    assert_eq!(fresh[2], 0.0, "just inside the threshold");
    assert_same_rotation(quat(fresh), q, 1e-6, "just inside the threshold");
    // Just outside the threshold is not a pole: the roll survives without a hint.
    let near_pole_deg: f64 = 90.0 - 1e-3;
    assert!(pole_gap(quat([30.0, near_pole_deg, 20.0])) > ROTATION_POLE_EPS);
    let q = quat([30.0, near_pole_deg, 20.0]);
    assert_angles_close(
        euler(q, None),
        [30.0, near_pole_deg, 20.0],
        1e-6,
        "near pole",
    );
}

#[test]
fn hint_picks_the_nearest_equivalent() {
    let q = quat([10.0, 20.0, 30.0]);
    assert_angles_close(euler(q, None), [10.0, 20.0, 30.0], 1e-12, "canonical");
    let cases: [([f64; 3], [f64; 3]); 6] = [
        ([0.0, 0.0, 0.0], [10.0, 20.0, 30.0]),
        ([370.0, 20.0, 30.0], [370.0, 20.0, 30.0]),
        ([-350.0, 380.0, -330.0], [-350.0, 380.0, -330.0]),
        // The other family: yaw + 180, 180 - pitch, roll + 180.
        ([190.0, 160.0, 210.0], [190.0, 160.0, 210.0]),
        ([-170.0, 160.0, -150.0], [-170.0, 160.0, -150.0]),
        ([200.0, 150.0, 200.0], [190.0, 160.0, 210.0]),
    ];
    for (hint, want) in cases {
        let got = euler(q, Some(hint));
        assert_angles_close(got, want, 1e-12, &format!("hint {hint:?}"));
        assert_same_rotation(quat(got), q, ROUND_TRIP_TOLERANCE, "hinted round trip");
    }
}

/// The quaternion as a stored `rotation_xyzw`: each component narrowed to `f32` and widened.
fn saved(q: [f64; 4]) -> [f64; 4] {
    #[allow(clippy::cast_possible_truncation)] // the deliberate f32 storage step
    q.map(|v| f64::from(v as f32))
}

#[test]
fn a_hinted_read_keeps_the_typed_roll_just_outside_the_pole_band() {
    // Pitch 89.9999 is about 1e-4 degrees from the pole, outside ROTATION_POLE_EPS, where the
    // yaw/roll split of an f32-saved quaternion is badly conditioned.
    let typed = [30.0, 89.9999, 20.0];
    let stored = saved(quat(typed));
    let unhinted = euler(stored, None);
    // Here the plain split reads roll about 0.27 degrees off (yaw moves with it).
    assert!(
        (unhinted[2] - 20.0).abs() > 0.1,
        "the plain split moves roll: {unhinted:?}"
    );
    // Read back with the displayed angles as the hint, roll stays exactly as typed.
    let read = euler(stored, Some(typed));
    assert_eq!(read[2], 20.0, "{read:?}");
    assert_angles_close(read, typed, 1e-5, "typed near the pole");
    assert!(diff_up_to_sign(quat(read), stored) <= HINT_ROLL_TOLERANCE);
    // Rereading with that result as the hint is stable.
    assert_eq!(euler(stored, Some(read)), read);
    // Near the pole, yaw and roll trade off: another roll whose rebuild still matches the
    // stored f32 value is an equally exact reading of it, so it is kept too.
    let other = euler(stored, Some([30.0, 89.9999, 25.0]));
    assert_eq!(other[2], 25.0, "{other:?}");
    assert!(diff_up_to_sign(quat(other), stored) <= HINT_ROLL_TOLERANCE);
}

#[test]
fn a_hint_roll_that_does_not_rebuild_the_stored_rotation_is_not_kept() {
    // Away from the pole, a roll 1e-3 degrees off rebuilds about 4e-6 away, far past
    // HINT_ROLL_TOLERANCE, so the nearest-equivalent search applies as before.
    let stored = saved(quat([30.0, 45.0, 20.0]));
    let read = euler(stored, Some([30.0, 45.0, 20.001]));
    assert_ne!(read[2], 20.001, "{read:?}");
    assert_angles_close(read, [30.0, 45.0, 20.0], 1e-5, "off-roll hint");
    assert_nearest(stored, [30.0, 45.0, 20.001], read);
    // The same with a hint roll far from the stored one, near the pole.
    let near_pole = saved(quat([30.0, 89.9999, 20.0]));
    let far = euler(near_pole, Some([30.0, 89.9999, 120.0]));
    assert_ne!(far[2], 120.0, "{far:?}");
    assert_nearest(near_pole, [30.0, 89.9999, 120.0], far);
}

/// Brute force over both families and nearby wraps: the hinted result is never farther from
/// the hint than any equivalent triple.
fn assert_nearest(q: [f64; 4], hint: [f64; 3], got: [f64; 3]) {
    let dist = |a: [f64; 3]| {
        let d = [a[0] - hint[0], a[1] - hint[1], a[2] - hint[2]];
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    };
    let c = euler(q, None);
    let families = [c, [c[0] + 180.0, 180.0 - c[1], c[2] + 180.0]];
    let got_d = dist(got);
    for f in families {
        for i in -4_i32..=4 {
            for j in -4_i32..=4 {
                for k in -4_i32..=4 {
                    let cand = [
                        f[0] + 360.0 * f64::from(i),
                        f[1] + 360.0 * f64::from(j),
                        f[2] + 360.0 * f64::from(k),
                    ];
                    assert!(
                        got_d <= dist(cand) * (1.0 + 1e-12) + 1e-9,
                        "hint {hint:?}: got {got:?} ({got_d}), but {cand:?} is nearer"
                    );
                }
            }
        }
    }
}

#[test]
fn round_trips_through_1000_compositions() {
    let mut rng = Lcg(0x03d1_c100_0007);
    let mut acc = [0.0, 0.0, 0.0, 1.0];
    let mut digest = Fnv::new();
    let mut worst = 0.0_f64;
    for step in 0..1000 {
        let e = rng.next_angles(720.0);
        acc = normalize(qmul(acc, quat(e)));
        let context = format!("step {step}");
        let canonical = euler(acc, None);
        assert_canonical(canonical, &context);
        let back = quat(canonical);
        worst = worst.max(diff_up_to_sign(back, acc));
        assert_same_rotation(back, acc, ROUND_TRIP_TOLERANCE, &context);
        // The inspector's write path: aligned to the stored sign, equal without "up to sign".
        let written = align_hemisphere(back, acc);
        assert!(
            max_diff(written, acc) <= ROUND_TRIP_TOLERANCE,
            "{context}: aligned"
        );
        // The quaternion's sign does not change the angles.
        assert_eq!(euler(acc.map(|v| -v), None), canonical, "{context}: sign");
        // A hinted read is the same rotation and the nearest equivalent to its hint.
        let hint = rng.next_angles(1000.0);
        let hinted = euler(acc, Some(hint));
        assert_same_rotation(quat(hinted), acc, ROUND_TRIP_TOLERANCE, &context);
        assert_nearest(acc, hint, hinted);
        // Canonical angles survive euler -> quat -> euler.
        assert_angles_close(euler(back, None), canonical, 1e-9, &context);
        // The output is not renormalized but its squared norm stays within a few ulps of 1.
        let squared_norm = check_unit_quat(back).expect("output is a unit quaternion");
        assert!(
            (squared_norm - 1.0).abs() <= 4e-15,
            "{context}: squared norm {squared_norm}"
        );
        for v in back.into_iter().chain(canonical).chain(hinted) {
            digest.write(v.to_bits());
        }
    }
    assert!(worst <= ROUND_TRIP_TOLERANCE);
    println!("worst quat -> euler -> quat difference over 1000 compositions: {worst:e}");
    // Pinned on x86_64; matches on wasm32-wasip1 under Wasmtime (locally, not yet in CI).
    assert_eq!(
        digest.0, COMPOSITION_DIGEST,
        "composition digest {:#018x}",
        digest.0
    );
}

#[test]
fn errors_are_typed_and_never_repair() {
    let err = euler_yxz_deg_from_quat([0.0, 0.0, 0.0, 1.001], None).unwrap_err();
    assert_eq!(err.code(), "quat_not_unit");
    assert_eq!(err.field(), "rotation_xyzw");
    assert!(
        matches!(err, RotationError::QuatNotUnit { squared_norm, tolerance }
        if squared_norm == 1.001 * 1.001 && tolerance == QUAT_UNIT_TOLERANCE)
    );
    assert!(err.to_string().starts_with("quat_not_unit: "));
    assert!(!err.fix_hint().is_empty());
    let zero = euler_yxz_deg_from_quat([0.0; 4], None).unwrap_err();
    assert_eq!(zero.code(), "quat_not_unit");
    // Inside the tolerance (squared norm about 1 + 0.8e-4) is accepted as-is and read as the
    // rotation it represents.
    let slightly_long = quat([10.0, 20.0, 30.0]).map(|v| v * (1.0 + 0.4e-4));
    assert_angles_close(
        euler(slightly_long, None),
        [10.0, 20.0, 30.0],
        1e-12,
        "scale-invariant",
    );
    let too_long = quat([10.0, 20.0, 30.0]).map(|v| v * (1.0 + 2e-4));
    assert_eq!(
        euler_yxz_deg_from_quat(too_long, None).unwrap_err().code(),
        "quat_not_unit"
    );

    for (i, field) in [
        "rotation_xyzw[0]",
        "rotation_xyzw[1]",
        "rotation_xyzw[2]",
        "rotation_xyzw[3]",
    ]
    .into_iter()
    .enumerate()
    {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut q = [0.0, 0.0, 0.0, 1.0];
            q[i] = bad;
            let err = euler_yxz_deg_from_quat(q, None).unwrap_err();
            assert_eq!(err.code(), "non_finite");
            assert_eq!(err.field(), field);
        }
    }
    for (i, field) in ["euler_yxz_deg[0]", "euler_yxz_deg[1]", "euler_yxz_deg[2]"]
        .into_iter()
        .enumerate()
    {
        let mut e = [0.0; 3];
        e[i] = f64::NAN;
        let err = quat_from_euler_yxz_deg(e).unwrap_err();
        assert_eq!(err.code(), "non_finite");
        assert_eq!(err.field(), field);
        assert!(matches!(err, RotationError::NonFinite { value, .. } if value.is_nan()));
    }
    for (i, field) in ["hint[0]", "hint[1]", "hint[2]"].into_iter().enumerate() {
        let mut h = [0.0; 3];
        h[i] = f64::INFINITY;
        let err = euler_yxz_deg_from_quat([0.0, 0.0, 0.0, 1.0], Some(h)).unwrap_err();
        assert_eq!(err.code(), "non_finite");
        assert_eq!(err.field(), field);
        h[i] = -2.0 * HINT_LIMIT_DEG;
        let err = euler_yxz_deg_from_quat([0.0, 0.0, 0.0, 1.0], Some(h)).unwrap_err();
        assert_eq!(err.code(), "hint_out_of_range");
        assert_eq!(err.field(), field);
    }
    // The limit itself is accepted.
    euler(
        [0.0, 0.0, 0.0, 1.0],
        Some([HINT_LIMIT_DEG, -HINT_LIMIT_DEG, 0.0]),
    );
    // Huge finite angles are reduced exactly, not refused.
    assert_eq!(quat([720.0 * 1e15, 0.0, 0.0]), [0.0, 0.0, 0.0, 1.0]);
}

/// The unit check is on the squared norm `s = ((x*x + y*y) + z*z) + w*w`, computed in `f64` in
/// that order, against `|s - 1| <= QUAT_UNIT_TOLERANCE`, and returns `s`. The Euler reader
/// inherits it. Near 1 the squared norm is off by about twice what the norm is, so a
/// quaternion whose norm is within 1e-4 of 1 can still be refused.
#[test]
fn the_unit_check_is_on_the_squared_norm() {
    // 1.00008² = 1.0001600064: the norm is 8e-5 from 1, the squared norm 1.6e-4.
    let long = [0.0, 0.0, 0.0, 1.000_08];
    let err = check_unit_quat(long).unwrap_err();
    assert_eq!(err.code(), "quat_not_unit");
    assert_eq!(err.field(), "rotation_xyzw");
    assert!(
        err.to_string().contains("squared norm 1.0001600064"),
        "{err}"
    );
    let err = euler_yxz_deg_from_quat(long, None).unwrap_err();
    assert_eq!(err.code(), "quat_not_unit", "the Euler reader checks too");
    // 1.00004² = 1.0000800016 is inside, and the squared norm itself comes back.
    assert_eq!(
        check_unit_quat([0.0, 0.0, 0.0, 1.000_04]),
        Ok(1.000_04 * 1.000_04)
    );
    euler([0.0, 0.0, 0.0, 1.000_04], None);
    // The returned value is the sum in its fixed order, bit for bit.
    let q = quat([10.0, 20.0, 30.0]).map(|v| v * (1.0 + 0.3e-4));
    let [x, y, z, w] = q;
    assert_eq!(
        check_unit_quat(q).map(f64::to_bits),
        Ok((((x * x + y * y) + z * z) + w * w).to_bits())
    );
    // Scaling a unit quaternion by 1 + 0.6e-4 keeps the norm inside but not the squared norm.
    let scaled = quat([10.0, 20.0, 30.0]).map(|v| v * (1.0 + 0.6e-4));
    assert_eq!(
        euler_yxz_deg_from_quat(scaled, None).unwrap_err().code(),
        "quat_not_unit"
    );
}

/// 64-bit FNV-1a over the little-endian bytes of fixed-width values.
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

const COMPOSITION_DIGEST: u64 = 0xfe3d_c5d2_a61d_1c88;

const GOLDEN_INPUTS: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [30.0, 45.0, 60.0],
    [-123.456, 78.9, 10.5],
    [90.0, 90.0, 0.0],
    [12.5, -90.0, 33.0],
    [400.0, -200.0, 725.0],
    [179.999, 0.001, -179.999],
    // 1 - sin(89.99999°) = 1.5e-14, inside ROTATION_POLE_EPS: read as a pole.
    [1e-9, 89.99999, -1e-9],
];
const GOLDEN_HINT: [f64; 3] = [200.0, 170.0, -170.0];

/// `quat` bits, canonical `euler` bits, then hinted `euler` bits, per golden input.
#[rustfmt::skip]
const GOLDEN_BITS: [[u64; 10]; 8] = [
    [0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x3ff0000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x4066800000000000, 0x4066800000000000, 0xc066800000000000],
    [0x3fdc23b67d82b034, 0x3f96cb551afdd120, 0x3fd7112d54fecc50, 0x3fea50cc9218accc, 0x403dffffffffffff, 0x4046800000000000, 0x404dfffffffffffe, 0x406a400000000000, 0x4060e00000000000, 0xc05e000000000000],
    [0x3fce65929d2776e7, 0xbfe68d522104f9b3, 0x3fe2e7393c97af61, 0x3fd40859626724f2, 0xc05edd2f1a9fbe78, 0x4053b9999999999a, 0x4024ffffffffffec, 0x404c45a1cac08310, 0x4059466666666666, 0xc065300000000001],
    [0x3fe0000000000001, 0x3fe0000000000001, 0xbfe0000000000001, 0x3fe0000000000001, 0x4056800000000000, 0x4056800000000000, 0x0000000000000000, 0x4071800000000000, 0x4056800000000000, 0xc065400000000000],
    [0xbfe4ddf569815477, 0x3fd1802369f59565, 0x3fd1802369f59565, 0x3fe4ddf569815477, 0x4046c00000000002, 0xc056800000000000, 0x0000000000000000, 0x406af00000000000, 0x4070e00000000000, 0xc065400000000000],
    [0x3fedab04f86e0a4f, 0x3f936c7d623d9f4e, 0xbfd514a87cc7cb85, 0x3fc6bf49e08adcac, 0xc061800000000000, 0x4033ffffffffffff, 0xc065e00000000000, 0x406b800000000000, 0x4033ffffffffffff, 0xc065e00000000000],
    [0xbfeffffffff04ccf, 0x3ee24d1f98840bb3, 0xbee24d1f98840bb3, 0xbee24d0aa9a0c5b1, 0x40667ff7ced91687, 0x3f50624dd2f224c3, 0xc0667ff7ced91687, 0x40667ff7ced91687, 0x3f50624dd2f224c3, 0xc0667ff7ced91687],
    [0x3fe6a09e455e53f2, 0x3dab238ec02a2e15, 0xbdab238ec02a2e15, 0x3fe6a09e87a02376, 0x3e212e0be826d695, 0x40567fffd60e94ee, 0x0000000000000000, 0x4067c000000112e1, 0x4056800029f16b12, 0xc065400000000000],
];

#[test]
fn golden_bits_match_across_targets() {
    let mut got = Vec::new();
    for e in GOLDEN_INPUTS {
        let q = quat(e);
        let c = euler(q, None);
        let h = euler(q, Some(GOLDEN_HINT));
        let mut row = [0_u64; 10];
        for (slot, v) in row.iter_mut().zip(q.into_iter().chain(c).chain(h)) {
            *slot = v.to_bits();
        }
        got.push(row);
    }
    let rendered: Vec<String> = got
        .iter()
        .map(|row| {
            let cells: Vec<String> = row.iter().map(|b| format!("{b:#018x}")).collect();
            format!("    [{}],", cells.join(", "))
        })
        .collect();
    assert_eq!(
        got.as_slice(),
        GOLDEN_BITS.as_slice(),
        "golden bits:\n{}",
        rendered.join("\n")
    );
}

/// The angles typed stay as typed while the document holds what the draft wrote, at a pole and
/// past a full turn too. Any other value is read near them, and nothing is written by reading.
#[test]
fn an_euler_draft_keeps_typed_angles_and_follows_other_values() {
    use engine_scene::rotation::{EulerDraft, write_euler_yxz_deg};
    let start = [0.0, 0.0, 0.0, 1.0];
    let mut draft = EulerDraft::read(start).unwrap();
    assert_eq!(draft.angles(), [0.0; 3]);
    let mut stored = start;
    for angles in [
        [30.0, 90.0, 20.0],
        [30.0, 90.0, 25.0],
        [30.0, -90.0, 25.0],
        [370.0, 10.0, -200.0],
        [2.0e6, 10.0, 0.0],
    ] {
        let wrote = draft.set(angles).unwrap();
        assert_eq!(wrote, write_euler_yxz_deg(stored, angles).unwrap());
        check_unit_quat(wrote).unwrap();
        let dot: f64 = wrote.iter().zip(stored).map(|(a, b)| a * b).sum();
        assert!(dot >= 0.0, "{angles:?} stays in the stored hemisphere");
        for v in wrote {
            #[allow(clippy::cast_possible_truncation)]
            let kept = f64::from(v as f32);
            assert_eq!(v.to_bits(), kept.to_bits(), "{angles:?} is f32 already");
        }
        draft.follow(wrote).unwrap();
        assert_eq!(draft.angles(), angles);
        stored = wrote;
    }

    // Another value, such as an undo, is read at the turn nearest the angles shown.
    draft.set([350.0, 10.0, 0.0]).unwrap();
    let other = write_euler_yxz_deg(start, [5.0, 10.0, 0.0]).unwrap();
    draft.follow(other).unwrap();
    for (got, want) in draft.angles().into_iter().zip([365.0, 10.0, 0.0]) {
        assert!((got - want).abs() < 1e-4, "{:?}", draft.angles());
    }

    // What cannot be read or written changes nothing.
    let before = draft;
    assert_eq!(draft.follow([0.0; 4]).unwrap_err().code(), "quat_not_unit");
    assert_eq!(
        draft.set([0.0, f64::NAN, 0.0]).unwrap_err().code(),
        "non_finite"
    );
    assert_eq!(draft, before);
    // A broken stored value does not stop the write that repairs it.
    // and counts as no turn, whatever its numbers: a yaw of 270 has a negative w until aligned.
    for broken in [[0.0; 4], [0.0, 0.0, 0.0, -2.0], [f64::NAN; 4]] {
        let mended = write_euler_yxz_deg(broken, [270.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            mended,
            write_euler_yxz_deg(start, [270.0, 0.0, 0.0]).unwrap()
        );
        check_unit_quat(mended).unwrap();
    }
}
