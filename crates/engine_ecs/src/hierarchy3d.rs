//! Iterative transform and visibility propagation for an authored 3D world.
//! The host opts in when it installs [`engine_core::RenderOrderContract3d`].
//! The ordinary [`crate::HierarchyPlugin`] stays on its original path.

use std::collections::{HashMap, hash_map::Entry};
use std::fmt;

use engine_core::{GlobalTransform, InheritedVisibility, RenderOrderKey3d, Transform, Visibility};
use glam::Mat4;

use crate::{Entity, Parent, World};

#[cfg(test)]
mod tests;

/// A node's resolved state at the instant of preflight. Roots have depth one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HierarchyState3d {
    pub depth: u32,
    pub global: Mat4,
    pub visible: bool,
}

/// Local handles help locate broken links. Only `key` identifies an authored
/// entity across instantiations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HierarchyError3d {
    pub code: &'static str,
    pub entity: Entity,
    pub key: Option<RenderOrderKey3d>,
    pub parent: Option<Entity>,
    pub max_depth: u32,
    pub hint: &'static str,
}

impl fmt::Display for HierarchyError3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at ", self.code)?;
        if let Some(key) = self.key {
            write!(f, "{key:?}")?;
        } else {
            write!(f, "entity {:?}", self.entity)?;
        }
        write!(f, ". {}", self.hint)
    }
}

impl std::error::Error for HierarchyError3d {}

fn refusal(
    world: &World,
    entity: Entity,
    max_depth: u32,
    code: &'static str,
    hint: &'static str,
) -> HierarchyError3d {
    HierarchyError3d {
        code,
        entity,
        key: world.get::<&RenderOrderKey3d>(entity).ok().map(|key| *key),
        parent: world.get::<&Parent>(entity).ok().map(|p| p.0),
        max_depth,
        hint,
    }
}

/// Immutable owner lookups for resolvers. Only [`propagate_hierarchy_3d`]
/// publishes results, always under the same exclusive borrow as its preflight.
#[derive(Debug, Default)]
pub struct HierarchyPlan3d {
    // None is a node on the current parent chain, never in a successful plan.
    states: HashMap<Entity, Option<HierarchyState3d>>,
    // Missing caches need a structural change, usually only on first spawn.
    attach: Vec<(Entity, HierarchyState3d)>,
}

impl HierarchyPlan3d {
    #[must_use]
    pub fn state(&self, entity: Entity) -> Option<HierarchyState3d> {
        self.states.get(&entity).copied().flatten()
    }

    fn resolve(
        &mut self,
        world: &World,
        start: Entity,
        max_depth: u32,
        path: &mut Vec<Entity>,
    ) -> Result<(), HierarchyError3d> {
        let mut cursor = start;
        let mut parent = loop {
            match self.states.entry(cursor) {
                Entry::Occupied(slot) => {
                    break slot.get().ok_or_else(|| {
                        refusal(
                            world,
                            cursor,
                            max_depth,
                            "hierarchy_cycle",
                            "Remove the parent link that closes the cycle.",
                        )
                    })?;
                }
                Entry::Vacant(slot) => {
                    slot.insert(None);
                }
            }
            path.push(cursor);
            let Ok(link) = world.get::<&Parent>(cursor) else {
                break HierarchyState3d {
                    depth: 0,
                    global: Mat4::IDENTITY,
                    visible: true,
                };
            };
            if !world.contains(link.0) {
                return Err(refusal(
                    world,
                    cursor,
                    max_depth,
                    "hierarchy_parent_missing",
                    "Restore the parent or detach this entity.",
                ));
            }
            cursor = link.0;
        };

        // Compose root first, including the full cached ancestor depth. The
        // first node past the limit is the same even for a leaf-first walk.
        for entity in path.drain(..).rev() {
            let depth = parent.depth.checked_add(1).filter(|n| *n <= max_depth)
                .ok_or_else(|| {
                    refusal(world, entity, max_depth, "hierarchy_depth_exceeded",
                        "Shorten the hierarchy including the authored owner and all imported nodes.")
                })?;
            let local = world
                .get::<&Transform>(entity)
                .map_or(Transform::IDENTITY, |t| *t);
            let invalid = || {
                refusal(
                    world,
                    entity,
                    max_depth,
                    "hierarchy_non_finite",
                    "Use finite transforms and reduce cumulative scales or translations.",
                )
            };
            if !local.position.is_finite()
                || !local.scale.is_finite()
                || !local.rotation.is_finite()
            {
                return Err(invalid());
            }
            let global = parent.global * local.compute_matrix();
            if !global.is_finite() {
                return Err(invalid());
            }
            let visible = parent.visible
                && world
                    .get::<&Visibility>(entity)
                    .ok()
                    .is_none_or(|v| v.visible);
            let state = HierarchyState3d {
                depth,
                global,
                visible,
            };
            if world.get::<&GlobalTransform>(entity).is_err()
                || world.get::<&InheritedVisibility>(entity).is_err()
            {
                self.attach.push((entity, state));
            }
            self.states.insert(entity, Some(state));
            parent = state;
        }
        Ok(())
    }
}

/// Validate the complete hierarchy without publishing any caches. Pass the
/// same inclusive depth limit used by the authored mesh resolver. Parent links
/// are authoritative. Missing local components mean identity and visible,
/// never a value inherited on an earlier frame.
pub fn preflight_hierarchy_3d(
    world: &World,
    max_depth: u32,
) -> Result<HierarchyPlan3d, HierarchyError3d> {
    let mut starts = Vec::new();
    for (entity, key, local, link, vis, global, inherited) in world
        .query::<(
            Entity,
            Option<&RenderOrderKey3d>,
            Option<&Transform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&GlobalTransform>,
            Option<&InheritedVisibility>,
        )>()
        .iter()
    {
        if key.is_some()
            || local.is_some()
            || link.is_some()
            || vis.is_some()
            || global.is_some()
            || inherited.is_some()
        {
            starts.push((key.copied(), entity));
        }
    }
    // Authored keys decide which broken chain to diagnose first. A handle
    // only disambiguates local diagnostics with no unique authored key.
    starts.sort_unstable_by_key(|(key, e)| (key.is_none(), *key, e.to_bits()));
    let mut plan = HierarchyPlan3d::default();
    let mut path = Vec::new();
    for (_, entity) in starts {
        plan.resolve(world, entity, max_depth, &mut path)?;
    }
    Ok(plan)
}

/// Publish both caches, including roots and detached children, only after
/// every chain succeeds. The host checks its authored-world marker first.
pub fn propagate_hierarchy_3d(world: &mut World, max_depth: u32) -> Result<(), HierarchyError3d> {
    let plan = preflight_hierarchy_3d(world, max_depth)?;
    for (entity, global, visible) in
        world.query_mut::<(Entity, &mut GlobalTransform, &mut InheritedVisibility)>()
    {
        if let Some(state) = plan.state(entity) {
            global.0 = state.global;
            visible.0 = state.visible;
        }
    }
    for (entity, state) in plan.attach {
        // The exclusive borrow spans validation and publication. Inserting
        // these two plain cache components cannot despawn another entity.
        world
            .insert(
                entity,
                (
                    GlobalTransform(state.global),
                    InheritedVisibility(state.visible),
                ),
            )
            .map_err(|_| {
                refusal(
                    world,
                    entity,
                    max_depth,
                    "hierarchy_entity_missing",
                    "Refresh the resolved scene before propagation.",
                )
            })?;
    }
    Ok(())
}
