//! Pure expansion of a scene-root pivot into absolute transform edits.
//!
//! Resolve the requested IDs in request order (including prefab defaults) from
//! one trusted snapshot. For a drag, reuse that snapshot until release. For a
//! transaction, resolve against the staged document immediately before the op.
//! A missing binding fails resolution. The snapshot is never a wire argument.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeMap;

use glam::DVec3;
use serde_json::{Value, json};
use thiserror::Error;

use crate::{
    SceneEntityId,
    command_bus::{MAX_BATCH_EDITS, SceneEdit},
    registry::f32_of,
    rotation::QUAT_UNIT_TOLERANCE,
};

#[cfg(test)]
mod tests;

/// Eligibility resolved by the scene binding, independently of the shape of its fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PivotFrame {
    Root3d,
    /// Includes 2D overlays in a 3D scene.
    Non3d,
    Parent(SceneEntityId),
    /// A draw inside an imported model, without an authored transform of its own.
    Derived,
}

/// Immutable, resolved transform of one selected entity in the scene's root frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotStart {
    pub entity: SceneEntityId,
    pub frame: PivotFrame,
    pub position_m: [f64; 3],
    pub rotation_xyzw: [f64; 4],
    pub scale: [f64; 3],
}

/// Delta from the frozen start. Presence (including an explicit identity)
/// determines the written fields for the entire gesture.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PivotOp {
    pub pivot_m: [f64; 3],
    pub rotation_xyzw: Option<[f64; 4]>,
    pub scale: Option<[f64; 3]>,
}

/// An operation-level refusal. The host prefixes `path` with the enclosing
/// edit path. Target-specific details name the original request index and ID.
#[derive(Debug, Clone, PartialEq, Error)]
#[error("{code} at {path}: expected {expected}, got {got}. {hint}")]
pub struct PivotError {
    pub code: &'static str,
    pub path: String,
    pub entity: Option<SceneEntityId>,
    pub expected: &'static str,
    pub got: Value,
    pub hint: &'static str,
}

impl PivotError {
    fn new(
        code: &'static str,
        path: &str,
        expected: &'static str,
        got: Value,
        hint: &'static str,
    ) -> Self {
        Self {
            code,
            path: path.into(),
            entity: None,
            expected,
            got,
            hint,
        }
    }

    fn at_target(mut self, index: u16, id: SceneEntityId, phase: &str) -> Self {
        self.got = json!({
            "entity": id.0.to_string(), "phase": phase, "field": self.path, "value": self.got,
        });
        self.path = format!("entities[{index}]");
        self.entity = Some(id);
        self
    }
}

impl PivotOp {
    /// Preflight also available before resolving a selection. Pass the unused
    /// capacity of this batch, including any preceding expansions in the charge.
    pub fn write_count(&self, targets: u64, remaining: u16) -> Result<u16, PivotError> {
        if remaining > MAX_BATCH_EDITS {
            return Err(PivotError::new(
                "pivot_budget_invalid",
                "entities",
                "remaining budget in 0..=256",
                json!(remaining),
                "Subtract prior edits from the batch limit.",
            ));
        }
        let per_target: u16 = match (self.rotation_xyzw, self.scale) {
            (Some(_), Some(_)) => 5,
            (Some(_), None) => 3,
            (None, Some(_)) => 4,
            (None, None) => {
                return Err(PivotError::new(
                    "pivot_missing_delta",
                    "rotation_xyzw",
                    "rotation_xyzw or scale",
                    json!({}),
                    "Provide a rotation, a scale, or both.",
                ));
            }
        };
        let writes = targets.checked_mul(u64::from(per_target));
        if targets > 0
            && targets <= u64::from(MAX_BATCH_EDITS)
            && let Some(charge) = writes.and_then(|n| u16::try_from(n).ok())
            && charge <= remaining
        {
            return Ok(charge);
        }
        Err(PivotError::new(
            if targets == 0 {
                "pivot_selection_empty"
            } else {
                "pivot_selection_too_large"
            },
            "entities",
            "1..=256 distinct targets whose writes fit the remaining budget",
            json!({
                "targets": targets, "writes_per_target": per_target,
                "expanded_writes": writes, "remaining": remaining,
                "max_targets": remaining / per_target,
            }),
            "Select at least one root entity. Reduce the selection or move earlier edits to another batch.",
        ))
    }
}

/// Return a replayable list of `engine.transform` component.set operations.
/// The result is ordered by numeric scene ID, then xy, z, rotation_xyzw,
/// scale_xy, scale_z. No caller-visible write is made on any failure.
pub fn plan_pivot(
    start: &[PivotStart],
    op: &PivotOp,
    remaining: u16,
) -> Result<Vec<SceneEdit>, PivotError> {
    let count = u64::try_from(start.len()).map_err(|_| {
        PivotError::new(
            "pivot_selection_too_large",
            "entities",
            "at most 256 targets",
            json!("more than u64::MAX"),
            "Reduce the selection.",
        )
    })?;
    let writes = op.write_count(count, remaining)?;
    check_vector(op.pivot_m, Domain::Pivot)?;
    if let Some(delta) = op.rotation_xyzw {
        checked_quat(delta)?;
    }
    if let Some(factors) = op.scale {
        check_vector(factors, Domain::Factor)?;
    }

    // The product was checked before allocating either collection. Keep the
    // caller's order for diagnostic paths, independently of execution order.
    let mut ordered = BTreeMap::new();
    for (index, target) in (0_u16..).zip(start) {
        let id = target.entity;
        if ordered.insert(id, (index, target)).is_some() {
            let mut error = PivotError::new(
                "pivot_duplicate_entity",
                &format!("entities[{index}]"),
                "a distinct scene ID",
                json!(id.0.to_string()),
                "Remove the repeated ID.",
            );
            error.entity = Some(id);
            return Err(error);
        }
        let (code, got) = match target.frame {
            PivotFrame::Root3d => continue,
            PivotFrame::Non3d => ("pivot_not_3d", json!("2d")),
            PivotFrame::Parent(parent) => (
                "pivot_parent_unsupported",
                json!({"parent": parent.0.to_string()}),
            ),
            PivotFrame::Derived => ("pivot_derived_node", json!("derived")),
        };
        return Err(PivotError::new(
            code,
            "frame",
            "a 3D entity at the scene root",
            got,
            "Select authored 3D roots. For an imported model select the owning scene entity.",
        )
        .at_target(index, id, "start"));
    }

    let mut edits = Vec::with_capacity(usize::from(writes));
    for (id, (index, target)) in ordered {
        check_vector(target.position_m, Domain::Position)
            .and_then(|()| checked_quat(target.rotation_xyzw))
            .and_then(|_| check_vector(target.scale, Domain::Scale))
            .map_err(|e| e.at_target(index, id, "start"))?;
        expand(&mut edits, target, op).map_err(|e| e.at_target(index, id, "result"))?;
    }
    Ok(edits)
}

#[derive(Clone, Copy)]
enum Domain {
    Pivot,
    Position,
    Scale,
    Factor,
}

impl Domain {
    fn fields(self) -> [&'static str; 3] {
        match self {
            Self::Pivot => ["pivot_m[0]", "pivot_m[1]", "pivot_m[2]"],
            Self::Position => ["xy[0]", "xy[1]", "z"],
            Self::Scale => ["scale_xy[0]", "scale_xy[1]", "scale_z"],
            Self::Factor => ["scale[0]", "scale[1]", "scale[2]"],
        }
    }
}

fn check_vector(values: [f64; 3], domain: Domain) -> Result<(), PivotError> {
    for (path, value) in domain.fields().into_iter().zip(values) {
        finite(path, value)?;
        let (valid, expected) = match domain {
            Domain::Pivot | Domain::Position => {
                (value.abs() <= 10_000., "a position within ±10000 m")
            }
            Domain::Scale => (
                (0.001..=10_000.).contains(&value),
                "a scale in [0.001, 10000]",
            ),
            Domain::Factor => (value > 0., "a positive scale factor"),
        };
        if !valid {
            return Err(PivotError::new(
                "out_of_range",
                path,
                expected,
                json!(value),
                "Adjust the pivot or delta so the start and result meet the transform limits.",
            ));
        }
    }
    Ok(())
}

fn finite(path: &str, value: f64) -> Result<(), PivotError> {
    if value.is_finite() {
        return Ok(());
    }
    Err(PivotError::new(
        "non_finite",
        path,
        "a finite number",
        json!(value.to_string()),
        "Use finite transform values and smaller deltas.",
    ))
}

fn narrow<const N: usize>(fields: [&str; N], values: [f64; N]) -> Result<[f32; N], PivotError> {
    let mut result = [0.; N];
    for ((slot, value), path) in result.iter_mut().zip(values).zip(fields) {
        *slot = f32_of(value).ok_or_else(|| {
            PivotError::new(
                "f32_overflow",
                path,
                "a finite f32",
                json!(value),
                "Reduce the transform magnitude.",
            )
        })?;
    }
    Ok(result)
}

fn checked_quat(q: [f64; 4]) -> Result<[f32; 4], PivotError> {
    let fields = [
        "rotation_xyzw[0]",
        "rotation_xyzw[1]",
        "rotation_xyzw[2]",
        "rotation_xyzw[3]",
    ];
    for (path, value) in fields.into_iter().zip(q) {
        finite(path, value)?;
    }
    // The 3D transform limit is on squared length. The Euler conversion
    // helper checks length, which would admit a wider interval here.
    let check = |[x, y, z, w]: [f64; 4], after_f32| {
        let squared = x * x + y * y + z * z + w * w;
        if (squared - 1.).abs() > QUAT_UNIT_TOLERANCE {
            return Err(PivotError::new(
                "quat_not_unit",
                "rotation_xyzw",
                "squared length within 0.0001 of 1 before and after f32 rounding",
                json!({
                    "rotation_xyzw": q, "after_f32": after_f32,
                    "norm_squared": if squared.is_finite() { json!(squared) } else { json!(squared.to_string()) },
                }),
                "Supply a unit quaternion and ensure the composed rotation stays unit length.",
            ));
        }
        Ok(())
    };
    check(q, false)?;
    let rounded = narrow(fields, q)?;
    check(rounded.map(f64::from), true)?;
    Ok(rounded)
}

fn expand(edits: &mut Vec<SceneEdit>, target: &PivotStart, op: &PivotOp) -> Result<(), PivotError> {
    let factors = DVec3::from_array(op.scale.unwrap_or([1.; 3]));
    let size = (factors * DVec3::from_array(target.scale)).to_array();
    check_vector(size, Domain::Scale)?;

    let pivot = DVec3::from_array(op.pivot_m);
    let position = DVec3::from_array(target.position_m);
    let offset = position - pivot;
    let scaled = factors * offset;
    let [x, y, z, w] = op.rotation_xyzw.unwrap_or([0., 0., 0., 1.]);
    let axis = DVec3::new(x, y, z);
    // Unit quaternion rotation and left Hamilton product. Keep the accepted
    // f64 components exactly as supplied, without a repair or hemisphere flip.
    let rotated = scaled + 2. * axis.cross(axis.cross(scaled) + w * scaled);
    // Preserve a stationary axis even if subtracting a large pivot rounded
    // away a tiny position, in particular for explicit identity deltas.
    let moved = DVec3::select(rotated.cmpeq(offset), position, pivot + rotated).to_array();
    check_vector(moved, Domain::Position)?;
    let [px, py, pz] = narrow(Domain::Position.fields(), moved)?;

    let mut set = |field: &str, value| {
        edits.push(SceneEdit::Set {
            entity: target.entity,
            component: "engine.transform".into(),
            field: field.into(),
            value,
        });
    };
    set("xy", json!([px, py]));
    set("z", json!(pz));
    if op.rotation_xyzw.is_some() {
        let [a, b, c, d] = target.rotation_xyzw;
        let xyz = DVec3::new(a, b, c);
        let vector = w * xyz + d * axis + axis.cross(xyz);
        let rotation = if axis == DVec3::ZERO && w == 1. {
            // Avoid changing a signed zero on an explicit identity gesture.
            target.rotation_xyzw
        } else {
            [vector.x, vector.y, vector.z, w * d - axis.dot(xyz)]
        };
        set("rotation_xyzw", json!(checked_quat(rotation)?));
    }
    if op.scale.is_some() {
        let [sx, sy, sz] = narrow(Domain::Scale.fields(), size)?;
        set("scale_xy", json!([sx, sy]));
        set("scale_z", json!(sz));
    }
    Ok(())
}
