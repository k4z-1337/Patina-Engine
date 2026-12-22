//! Canonical state at a completed 60 Hz step. Every integer is little endian.
//! Header = ASCII "world3d/1", 32 raw content bytes, u64 completed tick, u64 record count.
//! Records = ascending u64 scene ID, u8 parent tag (1 adds a u64 ID), u8 pose tag,
//! pose, u8 motion tag. Pose 1 stores local xyz, xyzw and xyz. Pose 2 stores
//! authored xy, z, rotation in degrees and xy scale. Motion 1 adds frozen
//! origin xyz, delta xyz and u32 duration. Absent parent and motion use 0.
//! All pose and vector components are finite f32 bits with canonical positive zero.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use crate::{LinearMotion3d, SceneClock, SceneEntityId, rotation::QUAT_UNIT_TOLERANCE};
use engine_core::{Transform, digest::sha256_bytes};

pub const WORLD_DIGEST_3D: &str = "world3d/1";
pub const MAX_WORLD_DIGEST_BYTES: u64 = 64 << 20;
const HEADER_BYTES: u64 = 9 + 32 + 8 + 8;
const RECORD_BYTES: u64 = 8 + 1 + 1 + 1;

/// A projection of one runtime entity into the v1 state contract. The binding
/// must include every simulation-bearing entity, even if its ID is missing.
/// A parent ID names another eligible entity. Only a root has no parent.
#[derive(Debug, Clone, Copy)]
pub enum DigestEntity3d {
    /// Bound 3D scene entity without an `engine.transform` component (pose tag `0`).
    Untransformed {
        id: Option<SceneEntityId>,
        parent: Option<SceneEntityId>,
    },
    Simulation {
        id: Option<SceneEntityId>,
        parent: Option<SceneEntityId>,
        local: Transform,
        motion: Option<LinearMotion3d>,
    },
    /// Preserve the validated 2D fields without a round trip through platform trig.
    Overlay {
        id: Option<SceneEntityId>,
        parent: Option<SceneEntityId>,
        xy: [f32; 2],
        z: f32,
        rotation_deg: f32,
        scale_xy: [f32; 2],
    },
    /// A derived GLB draw with no independent simulation state.
    VisualOnly,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize, thiserror::Error)]
#[error("{code} at {path}, expected {expected}, got {got}. {hint}")]
pub struct WorldDigestError3d {
    pub code: &'static str,
    pub path: String,
    pub index: Option<u32>,
    pub expected: &'static str,
    pub got: String,
    pub hint: &'static str,
}

type Result<T> = std::result::Result<T, WorldDigestError3d>;

fn invalid(
    code: &'static str,
    id: SceneEntityId,
    field: &str,
    expected: &'static str,
    got: impl ToString,
) -> WorldDigestError3d {
    WorldDigestError3d {
        code,
        path: format!("entities[{}].{field}", id.0),
        index: None,
        expected,
        got: got.to_string(),
        hint: "Correct the entity or its binding and restart Play.",
    }
}

fn too_large() -> WorldDigestError3d {
    WorldDigestError3d {
        code: "world_digest_too_large",
        path: "entities".to_owned(),
        index: None,
        expected: "a bounded world3d/1 stream",
        got: format!(
            "count or byte length overflow, or insufficient space within {MAX_WORLD_DIGEST_BYTES} bytes"
        ),
        hint: "Reduce the number of simulated entities before starting Play.",
    }
}

// Size the stream before allocating the sorting index or byte buffer.
struct Layout {
    count: u64,
    bytes: u64,
}

impl Layout {
    fn add(&mut self, width: u64) -> Result<()> {
        let count = self.count.checked_add(1).ok_or_else(too_large)?;
        let bytes = self
            .bytes
            .checked_add(width)
            .filter(|&n| n <= MAX_WORLD_DIGEST_BYTES)
            .ok_or_else(too_large)?;
        self.count = count;
        self.bytes = bytes;
        Ok(())
    }
}

fn reserved<T>(count: u64) -> Result<Vec<T>> {
    let mut items = Vec::new();
    items
        .try_reserve_exact(usize::try_from(count).map_err(|_| too_large())?)
        .map_err(|_| too_large())?;
    Ok(items)
}

struct Row<'a> {
    id: SceneEntityId,
    parent: Option<SceneEntityId>,
    entity: &'a DigestEntity3d,
    seen_from: Option<SceneEntityId>,
}

// A chain that meets a previous walk is complete. A repeated visit from
// this walk is a cycle. No recursion or dependency on ECS traversal order.
fn check_links(rows: &mut [Row<'_>]) -> Result<()> {
    rows.sort_unstable_by_key(|r| r.id);
    if let Some(pair) = rows.windows(2).find(|pair| pair[0].id == pair[1].id) {
        let id = pair[0].id;
        return Err(invalid(
            "duplicate_scene_id",
            id,
            "id",
            "a unique scene ID",
            id.0,
        ));
    }
    for start in 0..rows.len() {
        let origin = rows[start].id;
        let mut current = start;
        while rows[current].seen_from.is_none() {
            let row = &mut rows[current];
            let id = row.id;
            row.seen_from = Some(origin);
            let Some(parent) = row.parent else { break };
            current = rows.binary_search_by_key(&parent, |r| r.id).map_err(|_| {
                invalid(
                    "missing_parent",
                    id,
                    "parent",
                    "a bound parent scene ID",
                    parent.0,
                )
            })?;
            if rows[current].seen_from == Some(origin) {
                return Err(invalid(
                    "parent_cycle",
                    id,
                    "parent",
                    "an acyclic hierarchy",
                    parent.0,
                ));
            }
        }
    }
    Ok(())
}

fn floats(
    out: &mut Vec<u8>,
    id: SceneEntityId,
    field: &str,
    values: &[f32],
    bounds: Option<std::ops::RangeInclusive<f32>>,
) -> Result<()> {
    for (axis, &v) in (0u32..).zip(values) {
        let mut reason = if !v.is_finite() {
            invalid("non_finite", id, field, "a finite f32", v)
        } else if let Some(range) = &bounds
            && !range.contains(&v)
        {
            invalid(
                "out_of_range",
                id,
                field,
                "a valid transform component",
                format!("{v} outside {range:?}"),
            )
        } else {
            let bits = if v == 0.0 { 0 } else { v.to_bits() };
            out.extend_from_slice(&bits.to_le_bytes());
            continue;
        };
        reason.index = Some(axis);
        return Err(reason);
    }
    Ok(())
}

fn write_record(row: &Row<'_>, out: &mut Vec<u8>) -> Result<()> {
    let id = row.id;
    out.extend_from_slice(&id.0.to_le_bytes());
    out.push(u8::from(row.parent.is_some()));
    if let Some(parent) = row.parent {
        out.extend_from_slice(&parent.0.to_le_bytes());
    }
    match row.entity {
        DigestEntity3d::Untransformed { .. } => {
            out.push(0);
            out.push(0);
        }
        DigestEntity3d::Simulation { local, motion, .. } => {
            out.push(1);
            floats(
                out,
                id,
                "position_m",
                &local.position.to_array(),
                Some(-10_000.0..=10_000.0),
            )?;
            let q = local.rotation.to_array();
            floats(out, id, "rotation_xyzw", &q, None)?;
            // Validate without renormalizing. Quaternion sign and near-unit bits are state.
            let [x, y, z, w] = q.map(f64::from);
            let squared = x * x + y * y + z * z + w * w;
            if (squared - 1.0).abs() > QUAT_UNIT_TOLERANCE {
                return Err(invalid(
                    "quat_not_unit",
                    id,
                    "rotation_xyzw",
                    "squared length within 1e-4 of 1",
                    squared,
                ));
            }
            floats(
                out,
                id,
                "scale",
                &local.scale.to_array(),
                Some(0.001..=10_000.0),
            )?;
            out.push(u8::from(motion.is_some()));
            if let Some(m) = motion {
                if m.scene_id() != id {
                    return Err(invalid(
                        "motion_id_mismatch",
                        id,
                        "linear_motion3d",
                        "motion bound to this scene ID",
                        m.scene_id().0,
                    ));
                }
                floats(
                    out,
                    id,
                    "linear_motion3d.origin_m",
                    &m.origin_m().to_array(),
                    None,
                )?;
                floats(
                    out,
                    id,
                    "linear_motion3d.delta_m",
                    &m.delta_m().to_array(),
                    None,
                )?;
                out.extend_from_slice(&m.duration_ticks().to_le_bytes());
            }
        }
        DigestEntity3d::Overlay {
            xy,
            z,
            rotation_deg,
            scale_xy,
            ..
        } => {
            out.push(2);
            floats(out, id, "xy", xy, None)?;
            floats(out, id, "z", &[*z], Some(-10_000.0..=10_000.0))?;
            floats(
                out,
                id,
                "rotation_deg",
                &[*rotation_deg],
                Some(-360.0..=360.0),
            )?;
            floats(out, id, "scale_xy", scale_xy, None)?;
            out.push(0);
        }
        DigestEntity3d::VisualOnly => unreachable!("only simulation records have rows"),
    }
    Ok(())
}

/// The exact preimage of [world_digest_3d()], suitable for cross-host comparisons.
pub fn world_bytes_3d(
    content: [u8; 32],
    clock: &SceneClock,
    entities: &[DigestEntity3d],
) -> Result<Vec<u8>> {
    let mut layout = Layout {
        count: 0,
        bytes: HEADER_BYTES,
    };
    for e in entities {
        let (parent, body) = match e {
            DigestEntity3d::Untransformed { parent, .. } => (parent, 0),
            DigestEntity3d::Simulation { parent, motion, .. } => {
                (parent, 40 + 28 * u64::from(motion.is_some()))
            }
            DigestEntity3d::Overlay { parent, .. } => (parent, 24),
            DigestEntity3d::VisualOnly => continue,
        };
        layout.add(RECORD_BYTES + body + 8 * u64::from(parent.is_some()))?;
    }
    let mut rows = reserved(layout.count)?;
    for entity in entities {
        let (id, parent) = match entity {
            DigestEntity3d::Untransformed { id, parent }
            | DigestEntity3d::Simulation { id, parent, .. }
            | DigestEntity3d::Overlay { id, parent, .. } => (*id, *parent),
            DigestEntity3d::VisualOnly => continue,
        };
        let id = id.ok_or_else(|| WorldDigestError3d {
            code: "unbound_simulation_entity",
            path: "entities".into(),
            index: Some(0), // Absent IDs sort before every bound record.
            expected: "a stable scene ID for every simulation entity",
            got: "missing scene ID".into(),
            hint: "Bind simulation entities at spawn. Only derived draw children are visual-only.",
        })?;
        rows.push(Row {
            id,
            parent,
            entity,
            seen_from: None,
        });
    }
    check_links(&mut rows)?;
    let mut out = reserved(layout.bytes)?;
    out.extend_from_slice(WORLD_DIGEST_3D.as_bytes());
    out.extend_from_slice(&content);
    out.extend_from_slice(&clock.completed_ticks().to_le_bytes());
    out.extend_from_slice(&layout.count.to_le_bytes());
    for row in &rows {
        write_record(row, &mut out)?;
    }
    Ok(out)
}

/// SHA-256 of a completed state. Only the verified content identity is eligible.
pub fn world_digest_3d(
    content: [u8; 32],
    clock: &SceneClock,
    entities: &[DigestEntity3d],
) -> Result<[u8; 32]> {
    world_bytes_3d(content, clock, entities).map(|bytes| sha256_bytes(&bytes))
}

/// Project all entities in a 3D [`engine_core::World`] into [`DigestEntity3d`] records,
/// classifying derived GLB child nodes (`gltf_node.is_some()` with no `SceneEntityId`) as
/// [`DigestEntity3d::VisualOnly`] and bound entities without [`Transform`] as
/// [`DigestEntity3d::Untransformed`].
pub fn collect_digest_entities_3d(world: &engine_core::World) -> Result<Vec<DigestEntity3d>> {
    let mut out = Vec::new();
    for entity in world.query::<engine_core::Entity>().iter() {
        let scene_id = world.get::<&SceneEntityId>(entity).ok().map(|r| *r);
        let key = world
            .get::<&engine_core::RenderOrderKey3d>(entity)
            .ok()
            .map(|r| *r);
        let motion = world.get::<&LinearMotion3d>(entity).ok().map(|r| *r);
        let tf = world.get::<&Transform>(entity).ok().map(|r| *r);
        if scene_id.is_none() && motion.is_none() && key.is_some_and(|k| k.gltf_node.is_some()) {
            out.push(DigestEntity3d::VisualOnly);
            continue;
        }
        if scene_id.is_some()
            || motion.is_some()
            || tf.is_some()
            || crate::spawn::space_of(world, entity) == crate::document::Space::ThreeD
        {
            let parent = if let Ok(p) = world.get::<&engine_ecs::Parent>(entity) {
                let pid = world
                    .get::<&SceneEntityId>(p.0)
                    .ok()
                    .map(|r| *r)
                    .ok_or_else(|| WorldDigestError3d {
                        code: "missing_parent",
                        path: match scene_id {
                            Some(id) => format!("entities[{}].parent", id.0),
                            None => "entities.parent".to_owned(),
                        },
                        index: None,
                        expected: "a bound parent scene ID",
                        got: format!("ecs entity {}", p.0.id()),
                        hint: "Correct the entity or its binding and restart Play.",
                    })?;
                Some(pid)
            } else {
                None
            };
            match (tf, motion) {
                (Some(local), motion) => {
                    out.push(DigestEntity3d::Simulation {
                        id: scene_id,
                        parent,
                        local,
                        motion,
                    });
                }
                (None, None) => {
                    out.push(DigestEntity3d::Untransformed {
                        id: scene_id,
                        parent,
                    });
                }
                (None, Some(_)) => {
                    return Err(WorldDigestError3d {
                        code: "missing_transform",
                        path: match scene_id {
                            Some(id) => format!("entities[{}].transform", id.0),
                            None => "entities.transform".to_owned(),
                        },
                        index: None,
                        expected: "an engine.transform component alongside engine.linear_motion3d",
                        got: "missing engine.transform".to_owned(),
                        hint: "Attach engine.transform to every entity with engine.linear_motion3d.",
                    });
                }
            }
        }
    }
    Ok(out)
}

/// Lowercase 64-character hex `"world3d/1"` SHA-256 digest of a live 3D [`engine_core::World`].
pub fn world_digest_3d_hex(
    content: [u8; 32],
    clock: &SceneClock,
    world: &engine_core::World,
) -> Result<String> {
    let entities = collect_digest_entities_3d(world)?;
    let digest = world_digest_3d(content, clock, &entities)?;
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

#[cfg(test)]
mod tests;
