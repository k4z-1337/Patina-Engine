//! What the authored 3D components share: one typed refusal and the one rounding from an
//! authored `f64` to the renderer's `f32`.

use thiserror::Error;

/// How far a unit vector's squared length may be from 1, checked in `f64` on the value as
/// authored and again once each component is rounded to `f32`.
pub const UNIT_VEC3_TOLERANCE: f64 = 1e-4;

/// Why an authored 3D component was refused. The caller holds the authored value.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
#[error("`{field}`{}: {problem}", .index.map_or_else(String::new, |i| format!(" item {i}")))]
pub struct Authored3dError {
    /// The field refused. For a rule between two fields, the one declared later.
    pub field: &'static str,
    /// The array item at fault, when the field is a vector or a colour.
    pub index: Option<u32>,
    /// Why.
    pub problem: Authored3dProblem,
}

/// The reason of an [`Authored3dError`]. New reasons may be added.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
#[non_exhaustive]
pub enum Authored3dProblem {
    /// NaN or an infinity, which only code can supply: JSON holds neither.
    #[error("not a finite number")]
    NonFinite,
    /// The number, or a value derived from it, rounds to an infinite `f32`.
    #[error("too large for an f32")]
    F32Overflow,
    /// Outside inclusive bounds.
    #[error("outside its bounds ({min:?} to {max:?})")]
    OutOfRange {
        /// Inclusive minimum, if any.
        min: Option<f64>,
        /// Inclusive maximum, if any.
        max: Option<f64>,
    },
    /// Not one of the listed integers.
    #[error("not one of {allowed:?}")]
    NotOneOf {
        /// The integers allowed.
        allowed: &'static [i64],
    },
    /// Below what another field requires of it.
    #[error("{}", if *after_f32 {
        format!("must stay above `{other}` once both are rounded to f32")
    } else {
        format!("must be at least {at_least}, which `{other}` sets")
    })]
    OrderViolation {
        /// The earlier field of the pair.
        other: &'static str,
        /// The smallest value `other` allows.
        at_least: f64,
        /// Whether only the `f32`-rounded pair failed.
        after_f32: bool,
    },
    /// The vector's squared length, `(x*x + y*y) + z*z` in `f64`, is not within `tolerance` of 1.
    #[error("squared length {squared_norm} is not within {tolerance} of 1")]
    NotUnit {
        /// The squared length found.
        squared_norm: f64,
        /// [`UNIT_VEC3_TOLERANCE`].
        tolerance: f64,
        /// Whether only the `f32`-rounded components failed.
        after_f32: bool,
    },
    /// A light's colour has an alpha other than 1.
    #[error("alpha must be 1")]
    AlphaNotOpaque,
    /// Empty, though the value of another field needs it.
    #[error("required while `{mode_field}` is `{mode}`")]
    RequiredInMode {
        /// The field that selects the mode.
        mode_field: &'static str,
        /// Its value.
        mode: &'static str,
    },
    /// A path that does not end in the extension the field takes.
    #[error("expected a path ending in `{expected}`")]
    WrongExtension {
        /// The extension, with its dot.
        expected: &'static str,
    },
}

pub(crate) fn refused(
    field: &'static str,
    index: Option<u32>,
    problem: Authored3dProblem,
) -> Authored3dError {
    Authored3dError {
        field,
        index,
        problem,
    }
}

/// `raw` as the renderer's `f32`, rounded once to nearest. The bounds apply to the number as
/// authored; rounding keeps order, so a number within them stays within the rounded bounds.
pub(crate) fn scalar(
    field: &'static str,
    index: Option<u32>,
    raw: f64,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<f32, Authored3dError> {
    if !raw.is_finite() {
        return Err(refused(field, index, Authored3dProblem::NonFinite));
    }
    if min.is_some_and(|lo| raw < lo) || max.is_some_and(|hi| raw > hi) {
        return Err(refused(
            field,
            index,
            Authored3dProblem::OutOfRange { min, max },
        ));
    }
    // Rust rounds past the f32 range to an infinity, which is refused, never kept.
    #[allow(clippy::cast_possible_truncation)]
    let rounded = raw as f32;
    if !rounded.is_finite() {
        return Err(refused(field, index, Authored3dProblem::F32Overflow));
    }
    Ok(rounded)
}

/// The squared length of `v` when it is not that of a unit vector.
pub(crate) fn not_unit([x, y, z]: [f64; 3]) -> Option<f64> {
    let squared = (x * x + y * y) + z * z;
    // Written so that a NaN is refused too.
    let unit = (squared - 1.0).abs() <= UNIT_VEC3_TOLERANCE;
    (!unit).then_some(squared)
}
