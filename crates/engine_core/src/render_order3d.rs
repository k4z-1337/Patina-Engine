//! Opt-in render ordering for authored 3D worlds. Identity comes from scene
//! and source-file indices. ECS handles are only lookup keys and a way to
//! identify an unkeyed entity in a local diagnostic.

use std::collections::{HashMap, HashSet, hash_map::Entry};

use hecs::Entity;
use thiserror::Error;

#[cfg(test)]
mod tests;

/// Insert into [`crate::Resources`] when instantiating an authored 3D world.
/// An unmarked world keeps its existing extraction path without running this audit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderOrderContract3d;

/// Canonical lexicographic order. An authored root precedes node zero of the
/// same entity. Nodes and primitives use their original unsigned glTF indices.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub struct RenderOrderKey3d {
    pub scene_entity: u64,
    pub gltf_node: Option<u32>,
    pub primitive: u32,
}

impl RenderOrderKey3d {
    #[must_use]
    pub const fn root(scene_entity: u64) -> Self {
        Self {
            scene_entity,
            gltf_node: None,
            primitive: 0,
        }
    }

    #[must_use]
    pub const fn glb(scene_entity: u64, gltf_node: u32, primitive: u32) -> Self {
        Self {
            scene_entity,
            gltf_node: Some(gltf_node),
            primitive,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum RenderOrderError3d {
    /// The local handle helps locate the offender. It has no persistent identity.
    #[error("render entity {entity:?} has no authored ordering key")]
    Missing { entity: Entity },
    #[error("multiple render entities have the same authored ordering key {key:?}")]
    Duplicate { key: RenderOrderKey3d },
    #[error("the rejected entity count exceeds u32::MAX")]
    RejectedCountOverflow,
}

impl RenderOrderError3d {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Missing { .. } => "render_order_key_missing",
            Self::Duplicate { .. } => "render_order_key_duplicate",
            Self::RejectedCountOverflow => "render_order_rejected_overflow",
        }
    }
}

/// Result for a single immutable extraction snapshot. The lookup table is
/// private to prevent render order from depending on hash iteration order.
pub struct RenderOrderAudit3d {
    permitted: HashMap<Entity, RenderOrderKey3d>,
    pub rejected: u32,
    pub first_error: Option<RenderOrderError3d>,
}

impl RenderOrderAudit3d {
    /// Supply the union of all render roles from the same world. Overlapping
    /// queries may yield the same entity multiple times. Read its key once.
    /// Missing keys have diagnostic priority, then the least duplicated key.
    pub fn inspect(
        entities: impl IntoIterator<Item = Entity>,
        mut key_for: impl FnMut(Entity) -> Option<RenderOrderKey3d>,
    ) -> Result<Self, RenderOrderError3d> {
        let mut permitted = HashMap::new();
        let mut owners = HashMap::new();
        let mut rejected = HashSet::new();
        let mut missing = None;
        let mut duplicate = None;
        for entity in entities {
            if permitted.contains_key(&entity) || rejected.contains(&entity) {
                continue;
            }
            let Some(key) = key_for(entity) else {
                rejected.insert(entity);
                // Only the local missing-key diagnostic uses an ECS handle
                // as a tie-breaker. No such entity reaches a draw or a digest.
                if missing.is_none_or(|old: Entity| entity.to_bits() < old.to_bits()) {
                    missing = Some(entity);
                }
                continue;
            };
            match owners.entry(key) {
                Entry::Vacant(slot) => {
                    slot.insert(entity);
                    permitted.insert(entity, key);
                }
                Entry::Occupied(slot) => {
                    // Keep the original owner in this reverse index so a
                    // third or later claimant is excluded as well.
                    let owner = *slot.get();
                    permitted.remove(&owner);
                    rejected.insert(owner);
                    rejected.insert(entity);
                    if duplicate.is_none_or(|old| key < old) {
                        duplicate = Some(key);
                    }
                }
            }
        }
        let first_error = missing
            .map(|entity| RenderOrderError3d::Missing { entity })
            .or_else(|| duplicate.map(|key| RenderOrderError3d::Duplicate { key }));
        Ok(Self {
            permitted,
            rejected: rejected_count(rejected.len())?,
            first_error,
        })
    }

    /// A missing result always means skip in authored mode, including for
    /// entities outside the audited snapshot. Never substitute an ECS key.
    #[must_use]
    pub fn key(&self, entity: Entity) -> Option<RenderOrderKey3d> {
        self.permitted.get(&entity).copied()
    }
}

fn rejected_count(count: impl TryInto<u32>) -> Result<u32, RenderOrderError3d> {
    count
        .try_into()
        .map_err(|_| RenderOrderError3d::RejectedCountOverflow)
}
