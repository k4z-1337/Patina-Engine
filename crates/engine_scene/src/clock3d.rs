//! GPU-free 3D scene stepping. The sole simulation clock counts completed ticks.
//! Wall time belongs to the presenting client and is absent from snapshots.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::{num::NonZeroU32, ops::RangeInclusive, time::Duration};

use engine_core::{GlobalTransform, PreviousTransform, Resources, Transform, World};
use engine_ecs::Parent;
use glam::{DVec3, Vec3};
use serde_json::json;

use crate::{
    FieldKind, SceneEntityId, SceneSdkError,
    registry::{FieldDetail, FieldRefusal},
    rotation::QUAT_UNIT_TOLERANCE,
};

/// The shared scene rate, independent of the display refresh rate.
pub const SCENE_HZ_3D: u64 = 60;
const MAX_FRAME_NS: u64 = 250_000_000;
const MAX_STEPS: u32 = 8;
const UNITS_PER_TICK: u64 = 1_000_000_000;
const METRES: RangeInclusive<f64> = -10_000.0..=10_000.0;
const SCALE: RangeInclusive<f64> = 0.001..=10_000.0;
pub(crate) const MOTION: &str = "engine.linear_motion3d";

/// At tick zero the world holds the resolved initial transforms.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SceneClock {
    completed_ticks: u64,
}

impl SceneClock {
    /// Construct alongside the matching restored world and frozen motion origins.
    pub const fn from_completed_ticks(completed_ticks: u64) -> Self {
        Self { completed_ticks }
    }

    /// The most recent successfully published tick.
    pub const fn completed_ticks(&self) -> u64 {
        self.completed_ticks
    }

    fn after(&self, steps: u64) -> Result<u64, SceneSdkError> {
        self.completed_ticks.checked_add(steps).ok_or_else(|| {
            clock_error(
                "completed_ticks",
                format!(
                    "tick_overflow: {} + {steps} exceeds u64. Restore an earlier snapshot.",
                    self.completed_ticks
                ),
            )
        })
    }
}

fn clock_error(field: &str, reason: String) -> SceneSdkError {
    SceneSdkError::ValidationFailed {
        component: "scene.clock3d".into(),
        field: field.into(),
        reason,
    }
}

fn motion_error(id: SceneEntityId, field: &str, reason: String) -> SceneSdkError {
    SceneSdkError::ValidationFailed {
        component: MOTION.into(),
        field: format!("entities[{}].{field}", id.0),
        reason,
    }
}

fn check_vector(
    id: SceneEntityId,
    field: &str,
    point: DVec3,
    range: RangeInclusive<f64>,
) -> Result<(), SceneSdkError> {
    for (axis, value) in (0u32..).zip(point.to_array()) {
        if !range.contains(&value) {
            let (min, max) = (Some(*range.start()), Some(*range.end()));
            return Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
                component: MOTION.into(),
                field: format!("entities[{}].{field}", id.0),
                index: Some(axis),
                kind: FieldKind::Vec3 { min, max },
                detail: if value.is_finite() {
                    FieldDetail::OutOfRange { min, max }
                } else {
                    FieldDetail::NonFinite
                },
                got: if value.is_finite() {
                    json!(value)
                } else {
                    json!(value.to_string())
                },
                cause: None,
            })));
        }
    }
    Ok(())
}

/// Runtime component. The scene document retains its original authored numbers.
/// Restore the resolved origin alongside the live transform, even partway through a move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearMotion3d {
    scene_id: SceneEntityId,
    origin_m: Vec3,
    delta_m: Vec3,
    duration_ticks: NonZeroU32,
}

impl LinearMotion3d {
    /// Check the authored values before rounding and the actual runtime segment afterwards.
    /// Moving between opposite limits can require a displacement of 20,000 metres.
    pub fn from_authored(
        scene_id: SceneEntityId,
        origin_m: [f64; 3],
        delta_m: [f64; 3],
        duration_ticks: u32,
    ) -> Result<Self, SceneSdkError> {
        let origin = DVec3::from_array(origin_m);
        let delta = DVec3::from_array(delta_m);
        check_vector(scene_id, "origin_m", origin, METRES)?;
        check_vector(scene_id, "endpoint_m", origin + delta, METRES)?;
        // Both endpoints fit ±10,000 m, so both inputs are finite and fit f32.
        Self::new(scene_id, origin.as_vec3(), delta.as_vec3(), duration_ticks)
    }

    /// Validate canonical runtime values, e.g. from a snapshot.
    pub fn new(
        scene_id: SceneEntityId,
        origin_m: Vec3,
        delta_m: Vec3,
        duration_ticks: u32,
    ) -> Result<Self, SceneSdkError> {
        let duration_ticks = NonZeroU32::new(duration_ticks).ok_or_else(|| {
            motion_error(
                scene_id,
                "duration_ticks",
                "out_of_range: got 0. Set duration_ticks to a positive u32.".into(),
            )
        })?;
        check_vector(scene_id, "origin_m", origin_m.as_dvec3(), METRES)?;
        check_vector(
            scene_id,
            "endpoint_m",
            origin_m.as_dvec3() + delta_m.as_dvec3(),
            METRES,
        )?;
        Ok(Self {
            scene_id,
            origin_m,
            delta_m,
            duration_ticks,
        })
    }

    /// Stable document identity, independent of spawn order.
    pub const fn scene_id(&self) -> SceneEntityId {
        self.scene_id
    }

    /// Frozen resolved tick-zero position, in metres.
    pub const fn origin_m(&self) -> Vec3 {
        self.origin_m
    }

    /// Displacement over the full duration, in metres.
    pub const fn delta_m(&self) -> Vec3 {
        self.delta_m
    }

    /// Positive number of fixed steps in the move.
    pub const fn duration_ticks(&self) -> u32 {
        self.duration_ticks.get()
    }

    /// Sample directly from the frozen origin. The bounded tick converts exactly
    /// to f64. Divide, multiply, then add with a single final rounding to f32.
    pub fn position_at(&self, completed_ticks: u64) -> Vec3 {
        if completed_ticks == 0 {
            return self.origin_m;
        }
        let duration = self.duration_ticks();
        // Every tick above u32::MAX is past the end of every possible move.
        let tick = u32::try_from(completed_ticks)
            .unwrap_or(duration)
            .min(duration);
        let phase = f64::from(tick) / f64::from(duration);
        // The validated segment lies entirely inside the representable metre range.
        (self.origin_m.as_dvec3() + self.delta_m.as_dvec3() * phase).as_vec3()
    }
}

pub(crate) fn missing_transform_error(id: SceneEntityId) -> SceneSdkError {
    motion_error(
        id,
        "transform",
        "missing_transform: add a 3D transform before starting motion.".into(),
    )
}

/// The motion entity `id` starts with, from its resolved `components`: frozen at its authored
/// transform, before any rounding. `None` when it has none.
///
/// # Errors
/// A motion without a transform (`missing_transform`), or one that leaves the scene's range.
pub(crate) fn authored_motion_3d(
    id: SceneEntityId,
    components: &std::collections::BTreeMap<String, serde_json::Value>,
) -> Result<Option<LinearMotion3d>, SceneSdkError> {
    let Some(motion) = components.get(MOTION) else {
        return Ok(None);
    };
    let authored: crate::scene3d::AuthoredLinearMotion3d = serde_json::from_value(motion.clone())?;
    let transform = components
        .get("engine.transform")
        .ok_or_else(|| missing_transform_error(id))?;
    let number = |value: Option<&serde_json::Value>| value.and_then(|v| v.as_f64()).unwrap_or(0.0);
    let origin = [
        number(transform["xy"].get(0)),
        number(transform["xy"].get(1)),
        number(transform.get("z")),
    ];
    LinearMotion3d::from_authored(id, origin, authored.delta_m, authored.duration_ticks).map(Some)
}

/// Brings every global transform and inherited visibility of a 3D `world` up to date.
///
/// # Errors
/// The scene entity whose place in the hierarchy cannot be worked out.
pub fn propagate_scene_3d(world: &mut World) -> Result<(), SceneSdkError> {
    engine_ecs::propagate_hierarchy_3d(world, engine_mesh::MAX_HIERARCHY_DEPTH_3D).map_err(|err| {
        let place = err.key.map_or_else(
            || format!("ecs_entity[{}]", err.entity.id()),
            |key| format!("entities[{}]", key.scene_entity),
        );
        SceneSdkError::ValidationFailed {
            component: "engine.hierarchy3d".into(),
            field: format!("{place}.transform"),
            reason: format!("{}: {}", err.code, err),
        }
    })
}

/// Advance exactly one fixed tick. No script or wall-clock system runs here.
/// A refusal leaves the world, resources and clock at the last completed tick.
pub fn step_scene_3d(
    world: &mut World,
    _resources: &mut Resources,
    clock: &mut SceneClock,
) -> Result<u64, SceneSdkError> {
    let tick = clock.after(1)?;
    let has_hierarchy = world.query::<&Parent>().iter().next().is_some();
    if !has_hierarchy {
        let mut rows: Vec<_> = world
            .query_mut::<(
                &LinearMotion3d,
                Option<&SceneEntityId>,
                Option<&mut Transform>,
                Option<&mut PreviousTransform>,
                Option<&mut GlobalTransform>,
                Option<&Parent>,
            )>()
            .into_iter()
            .collect();
        rows.sort_unstable_by_key(|row| row.0.scene_id);
        if let Some(pair) = rows.windows(2).find(|p| p[0].0.scene_id == p[1].0.scene_id) {
            return Err(motion_error(
                pair[0].0.scene_id,
                "scene_id",
                "duplicate_motion: two motions share an ID. Bind one motion per scene entity."
                    .into(),
            ));
        }
        let mut writes = Vec::with_capacity(rows.len());
        for (motion, tag, transform, previous, global, parent) in rows {
            let id = motion.scene_id;
            if let Some(tag) = tag
                && *tag != id
            {
                return Err(motion_error(
                    id,
                    "scene_id",
                    format!(
                        "motion_id_mismatch: found {}. Rebind this motion to entity {}.",
                        tag.0, id.0
                    ),
                ));
            }
            let transform = transform.ok_or_else(|| missing_transform_error(id))?;
            check_vector(id, "position_m", transform.position.as_dvec3(), METRES)?;
            // Rotation and scale pass through unchanged. These checks cover both
            // poses. Use the scene contract's squared-length bound in f64.
            check_vector(id, "scale", transform.scale.as_dvec3(), SCALE)?;
            let [x, y, z, w] = transform.rotation.to_array().map(f64::from);
            let squared = x * x + y * y + z * z + w * w;
            if !squared.is_finite() || (squared - 1.).abs() > QUAT_UNIT_TOLERANCE {
                let code = if squared.is_finite() {
                    "quat_not_unit"
                } else {
                    "non_finite"
                };
                return Err(motion_error(
                    id,
                    "rotation_xyzw",
                    format!(
                        "{code}: squared length is {squared}. Use a finite unit quaternion with squared length within {QUAT_UNIT_TOLERANCE} of 1."
                    ),
                ));
            }
            let next = Transform {
                position: motion.position_at(tick),
                ..*transform
            };
            check_vector(id, "position_m", next.position.as_dvec3(), METRES)?;
            // Hierarchies propagate parent-relative transforms separately.
            let global = if let Some(target) = global.filter(|_| parent.is_none()) {
                let pose = GlobalTransform::from(next);
                if !pose.0.is_finite() {
                    return Err(motion_error(
                        id,
                        "transform",
                        "non_finite: the global matrix overflowed. Check scale and rotation."
                            .into(),
                    ));
                }
                Some((target, pose))
            } else {
                None
            };
            writes.push((transform, previous, global, next));
        }
        for (transform, previous, global, next) in writes {
            if let Some(previous) = previous {
                previous.0 = *transform;
            }
            *transform = next;
            if let Some((target, pose)) = global {
                *target = pose;
            }
        }
    } else {
        let mut updates = Vec::new();
        {
            let mut rows: Vec<_> = world
                .query::<(
                    engine_core::Entity,
                    &LinearMotion3d,
                    Option<&SceneEntityId>,
                    Option<&Transform>,
                    Option<&PreviousTransform>,
                    Option<&GlobalTransform>,
                )>()
                .iter()
                .map(|(e, m, tag, tf, prev, g)| {
                    (e, *m, tag.copied(), tf.copied(), prev.copied(), g.copied())
                })
                .collect();
            rows.sort_unstable_by_key(|row| row.1.scene_id);
            if let Some(pair) = rows.windows(2).find(|p| p[0].1.scene_id == p[1].1.scene_id) {
                return Err(motion_error(
                    pair[0].1.scene_id,
                    "scene_id",
                    "duplicate_motion: two motions share an ID. Bind one motion per scene entity."
                        .into(),
                ));
            }
            for (entity, motion, tag, transform, previous, global) in rows {
                let id = motion.scene_id;
                if let Some(tag) = tag
                    && tag != id
                {
                    return Err(motion_error(
                        id,
                        "scene_id",
                        format!(
                            "motion_id_mismatch: found {}. Rebind this motion to entity {}.",
                            tag.0, id.0
                        ),
                    ));
                }
                let transform = transform.ok_or_else(|| missing_transform_error(id))?;
                check_vector(id, "position_m", transform.position.as_dvec3(), METRES)?;
                check_vector(id, "scale", transform.scale.as_dvec3(), SCALE)?;
                let [x, y, z, w] = transform.rotation.to_array().map(f64::from);
                let squared = x * x + y * y + z * z + w * w;
                if !squared.is_finite() || (squared - 1.).abs() > QUAT_UNIT_TOLERANCE {
                    let code = if squared.is_finite() {
                        "quat_not_unit"
                    } else {
                        "non_finite"
                    };
                    return Err(motion_error(
                        id,
                        "rotation_xyzw",
                        format!(
                            "{code}: squared length is {squared}. Use a finite unit quaternion with squared length within {QUAT_UNIT_TOLERANCE} of 1."
                        ),
                    ));
                }
                let next = Transform {
                    position: motion.position_at(tick),
                    ..transform
                };
                check_vector(id, "position_m", next.position.as_dvec3(), METRES)?;
                updates.push((entity, transform, previous, global, next));
            }
        }
        for &(entity, old_tf, _, _, next) in &updates {
            if let Ok(mut prev) = world.get::<&mut PreviousTransform>(entity) {
                prev.0 = old_tf;
            }
            if let Ok(mut tf) = world.get::<&mut Transform>(entity) {
                *tf = next;
            }
        }
        if let Err(err) = propagate_scene_3d(world) {
            for (entity, old_tf, old_prev, old_global, _) in updates {
                if let Ok(mut tf) = world.get::<&mut Transform>(entity) {
                    *tf = old_tf;
                }
                if let (Some(p), Ok(mut prev)) =
                    (old_prev, world.get::<&mut PreviousTransform>(entity))
                {
                    *prev = p;
                }
                if let (Some(g), Ok(mut glob)) =
                    (old_global, world.get::<&mut GlobalTransform>(entity))
                {
                    *glob = g;
                }
            }
            return Err(err);
        }
    }
    clock.completed_ticks = tick;
    Ok(tick)
}

/// Collapse interpolation history to the current pose for a paused or headless
/// frame. Call after a snapshot restore or the last step of an exact-tick capture.
pub fn freeze_scene_3d(world: &mut World) {
    for (transform, previous) in world.query_mut::<(&Transform, &mut PreviousTransform)>() {
        previous.0 = *transform;
    }
}

/// Presentation-only backlog in nanoseconds × 60. One tick consumes exactly 10⁹
/// units, so a repeating fractional nanosecond never accumulates as clock drift.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ScenePacer3d {
    pending: u64,
}

/// What one present did, including the time excluded by the long-frame limit.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PaceReport3d {
    /// Number of fixed steps completed for this presentation, at most eight.
    pub steps: u32,
    /// Wall time beyond the 250 ms input cap. Paused time never enters the clock.
    pub dropped_ns: u64,
    /// Whole steps retained for later presentations, excluding the fractional part.
    pub backlog_ticks: u64,
}

impl ScenePacer3d {
    /// A pacer half a tick in, as a game starts. Frames that come once a tick then vary by a
    /// little on either side without one showing no tick and the next showing two.
    #[must_use]
    pub const fn mid_tick() -> Self {
        Self {
            pending: UNITS_PER_TICK / 2,
        }
    }

    /// Apply one measured frame delta. Pass false during pause or loading.
    pub fn present(
        &mut self,
        world: &mut World,
        resources: &mut Resources,
        clock: &mut SceneClock,
        elapsed: Duration,
        playing: bool,
    ) -> Result<PaceReport3d, SceneSdkError> {
        let ns = if playing {
            u64::try_from(elapsed.as_nanos()).map_err(|_| {
                clock_error(
                    "elapsed_ns",
                    format!(
                        "duration_overflow: {} ns exceeds u64. Reset the frame timer.",
                        elapsed.as_nanos()
                    ),
                )
            })?
        } else {
            0
        };
        self.present_ns(world, resources, clock, ns, playing)
    }

    /// Present using an already checked integer nanosecond delta.
    pub fn present_ns(
        &mut self,
        world: &mut World,
        resources: &mut Resources,
        clock: &mut SceneClock,
        elapsed_ns: u64,
        playing: bool,
    ) -> Result<PaceReport3d, SceneSdkError> {
        if !playing {
            return Ok(PaceReport3d {
                backlog_ticks: self.pending / UNITS_PER_TICK,
                ..Default::default()
            });
        }
        let accepted = elapsed_ns.min(MAX_FRAME_NS);
        let pending = accepted
            .checked_mul(SCENE_HZ_3D)
            .and_then(|added| self.pending.checked_add(added))
            .ok_or_else(|| {
                clock_error(
                    "pending",
                    format!("pacing_overflow: {} units plus {accepted} ns × {SCENE_HZ_3D} exceeds u64. Restore the current tick to reset pacing.", self.pending),
                )
            })?;
        let steps = u32::try_from((pending / UNITS_PER_TICK).min(u64::from(MAX_STEPS)))
            .expect("at most eight steps");
        clock.after(u64::from(steps))?;
        for done in 0..steps {
            if let Err(err) = step_scene_3d(world, resources, clock) {
                // A refused frame is not owed: only the ticks that ran are paid for.
                self.pending = self
                    .pending
                    .saturating_sub(u64::from(done) * UNITS_PER_TICK);
                return Err(err);
            }
        }
        self.pending = pending - u64::from(steps) * UNITS_PER_TICK;
        Ok(PaceReport3d {
            steps,
            dropped_ns: elapsed_ns - accepted,
            backlog_ticks: self.pending / UNITS_PER_TICK,
        })
    }

    /// Explicit paused stepping ignores playback debt and leaves it unchanged.
    pub fn single_step(
        &mut self,
        world: &mut World,
        resources: &mut Resources,
        clock: &mut SceneClock,
    ) -> Result<u64, SceneSdkError> {
        let tick = step_scene_3d(world, resources, clock)?;
        freeze_scene_3d(world);
        Ok(tick)
    }

    /// Pair with the restored world. Neither fractional wall time nor outstanding
    /// steps from the old scene belong to the restored snapshot.
    pub fn restore(&mut self, clock: &mut SceneClock, completed_ticks: u64) {
        self.pending = 0;
        *clock = SceneClock::from_completed_ticks(completed_ticks);
    }
}

#[cfg(test)]
mod tests;
