//! Pure, GPU-free conversion between stored quaternions and inspector Euler angles (3D-1 C1,
//! contract #7 as amended by review decision 3-16.5).
//!
//! # Convention
//!
//! - Quaternions are `rotation_xyzw`: `[x, y, z, w]`, Hamilton product, right-handed.
//! - The scene is Y-up. Euler arrays are `[yaw, pitch, roll]` in **degrees**: yaw about +Y,
//!   pitch about +X, roll about +Z. Positive angles turn counter-clockwise when looking down
//!   the axis toward the origin (yaw +90° takes +Z to +X, pitch +90° takes +Y to +Z, roll +90°
//!   takes +X to +Y).
//! - The order is local intrinsic Y, then X, then Z: `q = qY(yaw) * qX(pitch) * qZ(roll)`.
//!   This is the same rotation as `glam::DQuat::from_euler(glam::EulerRot::YXZ, yaw, pitch,
//!   roll)` (with radians), which is what the existing 3D crates (`engine_mesh`,
//!   `engine_gpu_3d`) use.
//!
//! # Canonical angles, the pole rule and hints
//!
//! Every rotation has two equivalent families of Euler triples, each repeating every 360° per
//! axis: `(yaw, pitch, roll)` and `(yaw + 180, 180 - pitch, roll + 180)`. Without a hint,
//! [`euler_yxz_deg_from_quat`] returns the canonical triple: pitch in `[-90, 90]`, yaw and roll
//! in `(-180, 180]`.
//!
//! A pole is `|sin(pitch)| >= 1 - ROTATION_POLE_EPS`. There only `yaw - roll` (pitch +90) or
//! `yaw + roll` (pitch -90) is defined. Without a hint, roll is 0 and yaw carries the whole
//! angle. With a hint, roll is the hint's roll and yaw is solved. Away from a pole, a hinted
//! read returns the candidate with the smallest sum of squared per-axis differences from the
//! hint. See [`euler_yxz_deg_from_quat`] for the exact rule and its ties.
//!
//! [`quat_from_euler_yxz_deg`] returns the raw product `qY * qX * qZ`: no sign
//! canonicalisation and no renormalisation. Hemisphere continuity is the inspector's job:
//! [`align_hemisphere`] flips a new quaternion's sign when its dot product with the stored one
//! is negative, so an edit never jumps hemispheres.
//!
//! # Signatures
//!
//! Review decision 3-16.5 writes plain return types (`-> [f64; 3]`, `-> [f64; 4]`). These
//! functions deliberately return `Result<_, RotationError>` instead: AGENTS.md requires
//! structured errors, and the 3D-1 Q-rules require the `non_finite` and `quat_not_unit` checks
//! with no input repair. The arguments are as 3-16.5 writes them: `q: [f64; 4]` (xyzw) and
//! `a: [f64; 3]` (`[yaw, pitch, roll]`).
//!
//! # Determinism
//!
//! All trigonometry goes through the workspace `libm` crate (`libm::sin`, `libm::cos`,
//! `libm::atan2`), never std `f64` trig, whose last bits differ between the native and wasm32
//! math libraries. `libm`'s trig is plain Rust with no target-specific code. Everything else is
//! IEEE-754 operations that are exactly rounded on every target (`+ - * /`, `sqrt`, `abs`,
//! `floor`, `round`, and `%`, which is exact), in a fixed order, with no fused multiply-add
//! (Rust never contracts `a * b + c`). `tests/rotation.rs` pins golden output bits and a
//! 1000-composition digest. CI checks them natively; the `wasm32-wasip1` run under Wasmtime is
//! local until CI adds it (HANDOFF item 430). Arithmetic
//! is `f64` throughout; narrowing to the stored `f32` is the caller's step.

// AGENTS.md pointer-width rule 5: the cast lints stay on for this module.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use thiserror::Error;

/// The largest accepted distance from 1 of a quaternion's squared norm,
/// `((x*x + y*y) + z*z) + w*w` in `f64`; near 1 the norm is about half as far from 1. Shared
/// with the 3D-1 transform checks (Q1, Q2, Q4, Q12): checked in fixed order, never repaired.
pub const QUAT_UNIT_TOLERANCE: f64 = 1e-4;

/// A quaternion is at a gimbal pole when `|sin(pitch)| >= 1 - ROTATION_POLE_EPS`, that is when
/// `cos(pitch) <= sqrt(2e-12) ≈ 1.41e-6`, or `|pitch| >= 90° - 8.1e-5°`.
///
/// It is computed exactly as `2 * min(u1, u2) <= ROTATION_POLE_EPS * (u1 + u2)`, where
/// `u1 = (w+x)² + (y-z)² = n²(1 + sin pitch)` and `u2 = (w-x)² + (y+z)² = n²(1 - sin pitch)`,
/// so `1 - |sin pitch| = 2 min(u1, u2) / (u1 + u2)` with no cancellation.
///
/// Why 1e-12: rotations are stored as `f32`. An exact pole narrowed to `f32` stays exact
/// (`w == x` and `y == -z` survive rounding), but any `f32` writer can be one `f32` ulp off per
/// component (about 6e-8). That leaves `1 - |sin(pitch)|` up to about 1.8e-14 (measured over
/// 1000 such poles in `tests/rotation.rs`), over 50 times below the threshold (about 7 times in
/// `cos(pitch)`), so a pole typed in the inspector still reads back as a pole after a save.
/// Treating a near-pole as a pole replaces the unreliable `yaw + roll` (north) or `yaw - roll`
/// (south) split, which moves the rotation by at most `cos(pitch) / sqrt(2)` per quaternion
/// component: at most 1e-6 here, far inside [`QUAT_UNIT_TOLERANCE`].
pub const ROTATION_POLE_EPS: f64 = 1e-12;

/// The largest accepted magnitude of a hint angle, in degrees. A policy cap, not an overflow
/// guard: past it the wrapped result would lose precision (`f64` spacing at 1e6 is about
/// 1.2e-10°), so a larger hint is refused rather than silently giving a coarser answer.
pub const HINT_LIMIT_DEG: f64 = 1.0e6;

/// How far, per component, the quaternion rebuilt with the hint's roll may be from the one read
/// for that roll to be kept: `2^-22`, two `f32` epsilons (about 2.4e-7). A stored
/// `rotation_xyzw` is `f32`, so a rotation built from the hint and then saved differs from its
/// rebuild by at most half an `f32` ulp per component (about 6e-8 near 1) plus `f64` rounding.
/// Away from a pole, a hint roll off by about 1e-3 degrees already misses it by more than ten
/// times; near a pole, yaw and roll trade off, so a different hint roll whose rebuild still
/// matches is an equally exact reading of the stored value.
pub const HINT_ROLL_TOLERANCE: f64 = 2.384_185_791_015_625e-7;

const QUAT_FIELDS: [&str; 4] = [
    "rotation_xyzw[0]",
    "rotation_xyzw[1]",
    "rotation_xyzw[2]",
    "rotation_xyzw[3]",
];
const EULER_FIELDS: [&str; 3] = ["euler_yxz_deg[0]", "euler_yxz_deg[1]", "euler_yxz_deg[2]"];
const HINT_FIELDS: [&str; 3] = ["hint[0]", "hint[1]", "hint[2]"];

/// Why a rotation conversion refused its input. Inputs are never repaired.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum RotationError {
    /// A component is NaN or infinite.
    #[error("non_finite: {field} is {value}, expected a finite number")]
    NonFinite { field: &'static str, value: f64 },
    /// The quaternion's `f64` squared norm is outside `1 ± QUAT_UNIT_TOLERANCE`.
    #[error(
        "quat_not_unit: rotation_xyzw has squared norm {squared_norm}, expected 1 ± {tolerance}"
    )]
    QuatNotUnit { squared_norm: f64, tolerance: f64 },
    /// A hint angle's magnitude exceeds [`HINT_LIMIT_DEG`].
    #[error("hint_out_of_range: {field} is {value}°, expected a magnitude <= {limit}°")]
    HintOutOfRange {
        field: &'static str,
        value: f64,
        limit: f64,
    },
}

impl RotationError {
    /// The stable error code.
    pub fn code(&self) -> &'static str {
        match self {
            Self::NonFinite { .. } => "non_finite",
            Self::QuatNotUnit { .. } => "quat_not_unit",
            Self::HintOutOfRange { .. } => "hint_out_of_range",
        }
    }

    /// The offending input path, such as `rotation_xyzw[3]` or `hint[0]`.
    pub fn field(&self) -> &'static str {
        match self {
            Self::NonFinite { field, .. } | Self::HintOutOfRange { field, .. } => field,
            Self::QuatNotUnit { .. } => "rotation_xyzw",
        }
    }

    /// What to change to make the call succeed.
    pub fn fix_hint(&self) -> &'static str {
        match self {
            Self::NonFinite { .. } => "write a finite number",
            Self::QuatNotUnit { .. } => {
                "write a unit quaternion; Patina does not renormalize rotations for you"
            }
            Self::HintOutOfRange { .. } => "wrap the hint angle into a smaller range first",
        }
    }
}

/// Checks a `rotation_xyzw` quaternion without changing it and returns its `f64` squared norm.
///
/// Order: each component must be finite (first offender reported, `x` to `w`), then the squared
/// norm `s = ((x*x + y*y) + z*z) + w*w`, summed in `f64` in that order with no fused
/// multiply-add, must satisfy `|s - 1| <= QUAT_UNIT_TOLERANCE`. The check is on the value as
/// given; a caller that stores `f32` components checks the rounded value too (the
/// [`crate::registry::FieldKind::Quat`] check does both).
pub fn check_unit_quat(q: [f64; 4]) -> Result<f64, RotationError> {
    for (field, value) in QUAT_FIELDS.into_iter().zip(q) {
        if !value.is_finite() {
            return Err(RotationError::NonFinite { field, value });
        }
    }
    let [x, y, z, w] = q;
    let squared_norm = ((x * x + y * y) + z * z) + w * w;
    if (squared_norm - 1.0).abs() <= QUAT_UNIT_TOLERANCE {
        Ok(squared_norm)
    } else {
        Err(RotationError::QuatNotUnit {
            squared_norm,
            tolerance: QUAT_UNIT_TOLERANCE,
        })
    }
}

/// Builds `rotation_xyzw` from `a = [yaw, pitch, roll]` degrees: the raw Hamilton product
/// `qY(yaw) * qX(pitch) * qZ(roll)`.
///
/// Any finite angle is accepted. Each half angle is reduced exactly modulo 360° before `libm`
/// sees it, so angles that differ by a multiple of 720° give identical bits, and multiples of
/// 90° give exact components (`0`, `±1`, `±FRAC_1_SQRT_2`, or their products).
///
/// Sign: none is chosen. Adding 360° to one angle negates the result (the same rotation), and
/// `w` may be negative. Use [`align_hemisphere`] against the stored quaternion before writing.
/// Zero components keep the sign the arithmetic gives them, so `-0.0` can occur (yaw 180°
/// gives `[+0, 1, -0, +0]`); it compares equal to `0.0` and the golden bits pin it.
///
/// Normalization: none. The product of three unit factors has a squared norm within a few
/// `f64` ulps of 1 (tested to 4e-15); it is not rescaled afterwards. The result is not checked:
/// it is unit by construction, which `tests/rotation.rs` asserts with [`check_unit_quat`].
pub fn quat_from_euler_yxz_deg(a: [f64; 3]) -> Result<[f64; 4], RotationError> {
    for (field, value) in EULER_FIELDS.into_iter().zip(a) {
        if !value.is_finite() {
            return Err(RotationError::NonFinite { field, value });
        }
    }
    let [yaw, pitch, roll] = a;
    let (sy, cy) = sin_cos_deg(yaw * 0.5);
    let (sx, cx) = sin_cos_deg(pitch * 0.5);
    let (sz, cz) = sin_cos_deg(roll * 0.5);
    let cycx = cy * cx;
    let sysx = sy * sx;
    let cysx = cy * sx;
    let sycx = sy * cx;
    Ok([
        cysx * cz + sycx * sz,
        sycx * cz - cysx * sz,
        cycx * sz - sysx * cz,
        cycx * cz + sysx * sz,
    ])
}

/// Returns `new` or `-new` (the same rotation), whichever is in `stored`'s hemisphere: `-new`
/// exactly when the dot product `((nx*sx + ny*sy) + nz*sz) + nw*sw` is negative. A zero dot
/// product (or a NaN one) returns `new` unchanged. Negation is exact.
///
/// The inspector calls this on the result of [`quat_from_euler_yxz_deg`] with the stored
/// `rotation_xyzw` before writing, so an edit never jumps hemispheres. Both inputs are expected
/// to have passed [`check_unit_quat`]; this function does not check them.
pub fn align_hemisphere(new: [f64; 4], stored: [f64; 4]) -> [f64; 4] {
    let dot = new[0] * stored[0] + new[1] * stored[1] + new[2] * stored[2] + new[3] * stored[3];
    if dot < 0.0 { new.map(|v| -v) } else { new }
}

/// The `rotation_xyzw` to write when an edit turns `stored` to `a = [yaw, pitch, roll]` degrees:
/// [`quat_from_euler_yxz_deg`] in `stored`'s hemisphere ([`align_hemisphere`]), rounded to the
/// `f32` components a document keeps. Studio's degree fields and the `component.set_euler_yxz_deg`
/// edit both write this value, so the same angles give the same rotation from either.
///
/// A `stored` that is not a unit quaternion does not stop the edit that repairs it: it counts as
/// no turn, `[0, 0, 0, 1]`.
///
/// # Errors
/// [`RotationError::NonFinite`] for an angle that is not finite.
pub fn write_euler_yxz_deg(stored: [f64; 4], a: [f64; 3]) -> Result<[f64; 4], RotationError> {
    let near = match check_unit_quat(stored) {
        Ok(_) => stored,
        Err(_) => [0.0, 0.0, 0.0, 1.0],
    };
    let q = align_hemisphere(quat_from_euler_yxz_deg(a)?, near);
    // Each component's magnitude is at most 1 plus a few f64 ulps, so its f32 is finite.
    #[allow(clippy::cast_possible_truncation)]
    Ok(q.map(|v| f64::from(v as f32)))
}

/// The degrees an editor shows for one stored quaternion, kept so the angles a user typed do not
/// change under them: the stored value has one rotation but many equal triples of angles, and at
/// a pole the split between yaw and roll is lost.
///
/// It is display state. It is never saved, and reading never writes the document.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EulerDraft {
    stored: [f64; 4],
    angles: [f64; 3],
}

impl EulerDraft {
    /// The canonical angles of `stored` ([`euler_yxz_deg_from_quat`] without a hint).
    ///
    /// # Errors
    /// When `stored` is not a finite unit quaternion.
    pub fn read(stored: [f64; 4]) -> Result<Self, RotationError> {
        let angles = euler_yxz_deg_from_quat(stored, None)?;
        Ok(Self { stored, angles })
    }

    /// Follows the document, whose value is now `stored`. The value this draft wrote keeps the
    /// angles as typed. Any other (an undo, another actor's edit) is read with them as the hint,
    /// so the numbers stay as near as they can. At a pole that keeps the roll shown and puts the
    /// difference in yaw, so undoing a roll there can show other angles for the same rotation.
    ///
    /// # Errors
    /// When `stored` is not a finite unit quaternion. The draft is unchanged.
    pub fn follow(&mut self, stored: [f64; 4]) -> Result<(), RotationError> {
        if stored != self.stored {
            // Angles past the hint's cap are no guide to the nearest turn.
            let hint = Some(self.angles).filter(|a| check_hint(*a).is_ok());
            self.angles = euler_yxz_deg_from_quat(stored, hint)?;
            self.stored = stored;
        }
        Ok(())
    }

    /// `[yaw, pitch, roll]` in degrees.
    #[must_use]
    pub fn angles(&self) -> [f64; 3] {
        self.angles
    }

    /// Takes the angles `a` and returns the quaternion to write ([`write_euler_yxz_deg`]). If the
    /// write is refused, the next [`Self::follow`] returns to the document's value.
    ///
    /// # Errors
    /// [`RotationError::NonFinite`] for an angle that is not finite. The draft is unchanged.
    pub fn set(&mut self, a: [f64; 3]) -> Result<[f64; 4], RotationError> {
        self.stored = write_euler_yxz_deg(self.stored, a)?;
        self.angles = a;
        Ok(self.stored)
    }
}

/// Reads `[yaw, pitch, roll]` degrees from a `rotation_xyzw` quaternion, without changing it.
///
/// The quaternion is checked by [`check_unit_quat`] first, so its squared norm must be within
/// [`QUAT_UNIT_TOLERANCE`] of 1. Its sign does not matter: the angles are computed from a local
/// copy folded into the `w >= 0` half (when `w == 0`, the first non-zero of `x`, `y`, `z` made
/// positive), so `q` and `-q` give identical bits; the caller's value is untouched. The angles
/// are scale-invariant, so a quaternion inside the tolerance is read as the rotation it
/// represents, without renormalizing it.
///
/// # Without a hint (`None`)
///
/// - Away from a pole: the canonical triple, pitch in `[-90, 90]`, yaw and roll in `(-180, 180]`.
/// - At a pole ([`ROTATION_POLE_EPS`]): roll is 0, yaw in `(-180, 180]` carries the whole
///   defined angle (`yaw - roll` at pitch +90, `yaw + roll` at pitch -90), and pitch is the
///   measured value (exactly ±90 for a quaternion built at ±90).
///
/// # With a hint (`Some([yaw, pitch, roll])`)
///
/// Each hint component must be finite and at most [`HINT_LIMIT_DEG`] in magnitude. The metric
/// is the sum of squared per-axis differences, `((Δyaw² + Δpitch²) + Δroll²)`.
///
/// - Away from a pole, first: if the rotation with the hint's roll exactly, and yaw and pitch
///   solved for that roll at the turns nearest the hint's, rebuilds to the quaternion read
///   (either sign) within [`HINT_ROLL_TOLERANCE`] on every component, that triple is the
///   result. This keeps the roll a user typed stable across an `f32` save just outside the pole
///   band, where the yaw/roll split is badly conditioned.
/// - Away from a pole, otherwise: the candidates are the two equivalent families, the canonical
///   `(yaw, pitch, roll)` and `(yaw + 180, 180 - pitch, roll + 180)`, each axis shifted by any
///   whole number of 360° turns. The result is the candidate with the smallest metric. The
///   metric is a sum of independent per-axis terms, so each axis takes the turn with the
///   smallest squared difference (an exact tie takes the larger angle), then the family with
///   the smaller sum wins (an exact tie takes the canonical family).
/// - At a pole: roll is the hint's roll, exactly. Yaw is solved,
///   `2 * ((yaw - roll) / 2) + roll` (north) or `2 * ((yaw + roll) / 2) - roll` (south), and
///   takes the turn nearest the hint's yaw. Pitch is the measured pitch or its mirror across the
///   pole (`180 - pitch` north, `-180 - pitch` south), equivalent there, each at the turn
///   nearest the hint's pitch; the smaller squared difference wins and a tie keeps the measured
///   pitch.
///
/// Zero outputs are `+0.0`, except that the hint's roll is copied exactly at a pole (so a hint
/// roll of `-0.0` comes back as `-0.0`).
pub fn euler_yxz_deg_from_quat(
    q: [f64; 4],
    hint: Option<[f64; 3]>,
) -> Result<[f64; 3], RotationError> {
    check_unit_quat(q)?;
    if let Some(h) = hint {
        check_hint(h)?;
    }
    let [x, y, z, w] = fold_sign(q);
    // With p = pitch, D = (yaw - roll) / 2 and S = (yaw + roll) / 2, the product
    // qY * qX * qZ gives (n = |q|):
    //   w + x = n (cos p/2 + sin p/2) cos D,   y - z = n (cos p/2 + sin p/2) sin D,
    //   w - x = n (cos p/2 - sin p/2) cos S,   y + z = n (cos p/2 - sin p/2) sin S.
    // With pitch in [-90, 90] both brackets are >= 0, so each pair is a polar form.
    let s1 = w + x;
    let t1 = y - z;
    let s2 = w - x;
    let t2 = y + z;
    let u1 = s1 * s1 + t1 * t1; // n² (1 + sin p)
    let u2 = s2 * s2 + t2 * t2; // n² (1 - sin p)
    let sin_term = u1 - u2; // 2 n² sin p
    let cos_term = 2.0 * (u1.sqrt() * u2.sqrt()); // 2 n² cos p, >= 0
    let pitch = atan2_deg(sin_term, cos_term);
    let half_diff = atan2_deg(t1, s1);
    let half_sum = atan2_deg(t2, s2);
    let at_pole = 2.0 * u1.min(u2) <= ROTATION_POLE_EPS * (u1 + u2);

    let angles = if at_pole {
        let north = sin_term > 0.0;
        match hint {
            None => {
                let yaw = if north {
                    2.0 * half_diff
                } else {
                    2.0 * half_sum
                };
                [wrap_180(yaw), pitch, 0.0]
            }
            Some([hint_yaw, hint_pitch, hint_roll]) => {
                let yaw = if north {
                    2.0 * half_diff + hint_roll
                } else {
                    2.0 * half_sum - hint_roll
                };
                let mirror = if north { 180.0 - pitch } else { -180.0 - pitch };
                let kept = nearest_turn(pitch, hint_pitch);
                let mirrored = nearest_turn(mirror, hint_pitch);
                let pitch = if square(mirrored - hint_pitch) < square(kept - hint_pitch) {
                    mirrored
                } else {
                    kept
                };
                [nearest_turn(yaw, hint_yaw), pitch, hint_roll]
            }
        }
    } else {
        let yaw = wrap_180(half_sum + half_diff);
        let roll = wrap_180(half_sum - half_diff);
        match hint {
            None => [yaw, pitch, roll],
            Some(h) => keep_hint_roll([x, y, z, w], h).unwrap_or_else(|| {
                let canonical = [
                    nearest_turn(yaw, h[0]),
                    nearest_turn(pitch, h[1]),
                    nearest_turn(roll, h[2]),
                ];
                let flipped = [
                    nearest_turn(yaw + 180.0, h[0]),
                    nearest_turn(180.0 - pitch, h[1]),
                    nearest_turn(roll + 180.0, h[2]),
                ];
                if hint_metric(flipped, h) < hint_metric(canonical, h) {
                    flipped
                } else {
                    canonical
                }
            }),
        }
    };
    Ok(angles)
}

/// Yaw and pitch with roll fixed at the hint's roll, at the turns nearest the hint, if that
/// triple rebuilds to `q` (either sign) within [`HINT_ROLL_TOLERANCE`] on every component.
///
/// With roll fixed, `q * conj(qZ(roll)) = qY(yaw) * qX(pitch)`, which has no singular pitch.
/// With `a = yaw / 2` and `b = pitch / 2` it is `(ca sb, sa cb, -sa sb, ca cb)`, so
/// `(w + x, y - z) = (cb + sb) (ca, sa)` and `(w - x, y + z) = (cb - sb) (ca, sa)`. The half
/// yaw is the angle of the longer pair (a negative bracket adds 180° to it, a whole turn of
/// yaw); then `sb = ca x - sa z` and `cb = ca w + sa y`.
fn keep_hint_roll(q: [f64; 4], hint: [f64; 3]) -> Option<[f64; 3]> {
    let [hint_yaw, hint_pitch, roll] = hint;
    let (sz, cz) = sin_cos_deg(roll * 0.5);
    let [qx, qy, qz, qw] = q;
    // q * (0, 0, -sz, cz), the Hamilton product in xyzw order.
    let x = qx * cz - qy * sz;
    let y = qy * cz + qx * sz;
    let z = qz * cz - qw * sz;
    let w = qw * cz + qz * sz;
    let (s1, t1, s2, t2) = (w + x, y - z, w - x, y + z);
    let half_yaw = if s1 * s1 + t1 * t1 >= s2 * s2 + t2 * t2 {
        atan2_deg(t1, s1)
    } else {
        atan2_deg(t2, s2)
    };
    let (sa, ca) = sin_cos_deg(half_yaw);
    let half_pitch = atan2_deg(ca * x - sa * z, ca * w + sa * y);
    let angles = [
        nearest_turn(2.0 * half_yaw, hint_yaw),
        nearest_turn(2.0 * half_pitch, hint_pitch),
        roll,
    ];
    let rebuilt = align_hemisphere(quat_from_euler_yxz_deg(angles).ok()?, q);
    rebuilt
        .iter()
        .zip(q)
        .all(|(r, s)| (r - s).abs() <= HINT_ROLL_TOLERANCE)
        .then_some(angles)
}

/// The sum of squared per-axis differences from the hint, in fixed order.
fn hint_metric(a: [f64; 3], h: [f64; 3]) -> f64 {
    square(a[0] - h[0]) + square(a[1] - h[1]) + square(a[2] - h[2])
}

fn square(v: f64) -> f64 {
    v * v
}

fn check_hint(hint: [f64; 3]) -> Result<(), RotationError> {
    for (field, value) in HINT_FIELDS.into_iter().zip(hint) {
        if !value.is_finite() {
            return Err(RotationError::NonFinite { field, value });
        }
        if value.abs() > HINT_LIMIT_DEG {
            return Err(RotationError::HintOutOfRange {
                field,
                value,
                limit: HINT_LIMIT_DEG,
            });
        }
    }
    Ok(())
}

/// A local copy of `±q` with `w >= 0`; when `w == 0`, the first non-zero of `x`, `y`, `z` is
/// positive. Negation is exact. Only for reading: it never reaches stored data.
fn fold_sign(q: [f64; 4]) -> [f64; 4] {
    let [x, y, z, w] = q;
    let negate = if w != 0.0 {
        w < 0.0
    } else if x != 0.0 {
        x < 0.0
    } else if y != 0.0 {
        y < 0.0
    } else {
        z < 0.0
    };
    if negate { q.map(|v| -v) } else { q }
}

/// Moves `v` in `(-540, 540)` into `(-180, 180]`. Both corrections are exact (Sterbenz).
fn wrap_180(v: f64) -> f64 {
    if v > 180.0 {
        v - 360.0
    } else if v <= -180.0 {
        v + 360.0
    } else {
        v
    }
}

/// `v + 360 k` for the whole number `k` that minimises `(v + 360 k - h)²`; an exact tie takes
/// the larger angle. The estimate `k0 = floor((h - v) / 360 + 0.5)` can be off by one turn
/// only through rounding, so `k0 - 1`, `k0` and `k0 + 1` are compared by the metric itself.
fn nearest_turn(v: f64, h: f64) -> f64 {
    let k0 = ((h - v) / 360.0 + 0.5).floor();
    let mut best = v + 360.0 * (k0 + 1.0);
    let mut best_d = square(best - h);
    for k in [k0, k0 - 1.0] {
        let c = v + 360.0 * k;
        let d = square(c - h);
        if d < best_d {
            best = c;
            best_d = d;
        }
    }
    best
}

const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;

/// `(sin, cos)` of `deg` degrees for any finite `deg`, exact at multiples of 45°.
///
/// `%` is exact, so the reduction to `(-360, 360)` loses nothing; the quadrant split leaves a
/// residual in `[-45, 45]` (also exact). `libm::sin` and `libm::cos` evaluate the residual,
/// except `0` and `±45`, which are exact constants. The quadrant then swaps and negates the
/// pair exactly.
fn sin_cos_deg(deg: f64) -> (f64, f64) {
    let r = deg % 360.0;
    let n = (r / 90.0).round(); // in [-4, 4]
    let t = r - n * 90.0; // exact: a multiple of ulp(r) no larger than |r|
    let (s, c) = if t == 0.0 {
        (0.0, 1.0)
    } else if t == 45.0 {
        (
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        )
    } else if t == -45.0 {
        (
            -std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        )
    } else {
        let rad = t * DEG_TO_RAD;
        (libm::sin(rad), libm::cos(rad))
    };
    let mut quadrant = n;
    if quadrant < 0.0 {
        quadrant += 4.0;
    }
    if quadrant >= 4.0 {
        quadrant -= 4.0;
    }
    if quadrant == 0.0 {
        (s, c)
    } else if quadrant == 1.0 {
        (c, -s)
    } else if quadrant == 2.0 {
        (-s, -c)
    } else {
        (-c, s)
    }
}

/// `atan2(y, x)` in degrees, in `(-180, 180]`, through `libm::atan2`. Exact on the axes and
/// diagonals, where it returns `+0.0`, `±45`, `±90`, `±135` or `180`; `(0, 0)` gives `0`.
fn atan2_deg(y: f64, x: f64) -> f64 {
    if y == 0.0 {
        return if x < 0.0 { 180.0 } else { 0.0 };
    }
    if x == 0.0 {
        return if y > 0.0 { 90.0 } else { -90.0 };
    }
    if y == x {
        return if x > 0.0 { 45.0 } else { -135.0 };
    }
    if y == -x {
        return if x > 0.0 { -45.0 } else { 135.0 };
    }
    let deg = libm::atan2(y, x) * RAD_TO_DEG;
    // atan2 returns ±fl(π) for a tiny y with x < 0, and fl(π) * RAD_TO_DEG rounds to exactly
    // 180, so -180 maps to 180. Kept for any rounding just past 180.
    if deg > 180.0 {
        deg - 360.0
    } else if deg <= -180.0 {
        deg + 360.0
    } else {
        deg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_special_angles() {
        let k = std::f64::consts::FRAC_1_SQRT_2;
        assert_eq!(sin_cos_deg(0.0), (0.0, 1.0));
        assert_eq!(sin_cos_deg(45.0), (k, k));
        assert_eq!(sin_cos_deg(90.0), (1.0, 0.0));
        assert_eq!(sin_cos_deg(-90.0), (-1.0, 0.0));
        assert_eq!(sin_cos_deg(180.0), (0.0, -1.0));
        assert_eq!(sin_cos_deg(-135.0), (-k, -k));
        assert_eq!(sin_cos_deg(720.0 + 90.0), (1.0, 0.0));
        assert_eq!(atan2_deg(1.0, 0.0), 90.0);
        assert_eq!(atan2_deg(-1.0, 0.0), -90.0);
        assert_eq!(atan2_deg(0.0, -1.0), 180.0);
        assert_eq!(atan2_deg(-0.0, -1.0), 180.0);
        assert_eq!(atan2_deg(-2.0, -2.0), -135.0);
        assert_eq!(atan2_deg(2.0, -2.0), 135.0);
        assert_eq!(atan2_deg(0.5, 0.5), 45.0);
        assert!(atan2_deg(1e-300, -1.0) <= 180.0);
        // A tiny negative y with x < 0 is -fl(π), exactly -180 in degrees: kept in range.
        assert_eq!(atan2_deg(-1e-300, -1.0), 180.0);
    }

    #[test]
    fn nearest_turn_and_wrap_rules() {
        assert_eq!(nearest_turn(10.0, 370.0), 370.0);
        assert_eq!(nearest_turn(10.0, -350.0), -350.0);
        assert_eq!(nearest_turn(10.0, 1000.0), 1090.0);
        assert_eq!(
            nearest_turn(0.0, 180.0),
            360.0,
            "a tie takes the larger angle"
        );
        assert_eq!(
            nearest_turn(0.0, -180.0),
            0.0,
            "a tie takes the larger angle"
        );
        assert_eq!(wrap_180(-180.0), 180.0);
        assert_eq!(wrap_180(360.0), 0.0);
        assert_eq!(wrap_180(180.0), 180.0);
    }
}
