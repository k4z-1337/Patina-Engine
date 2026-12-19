#![forbid(unsafe_code)]
//! ECS extensions over `hecs`: stable network entity mapping (`NetEntityId`, `NetEntityMap`),
//! entity `Name` labels, and parent-child `Transform` / `Visibility` propagation (`HierarchyPlugin`).

pub mod physics2d;

use std::collections::HashMap;

use engine_core::{
    App, GlobalTransform, InheritedVisibility, Plugin, Resources, Stage, Transform, Visibility,
};
pub use hecs::{
    Bundle, CommandBuffer, DynamicBundle, Entity, NoSuchEntity, Query, QueryBorrow, World,
};
use serde::{Deserialize, Serialize};

/// Stable network entity identifier assigned by an authoritative server.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct NetEntityId(pub u64);

/// Human-readable debug label attached to an ECS entity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Name(pub String);

impl Name {
    /// Creates a new `Name` component.
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

/// Parent link in a scene transform hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parent(pub Entity);

/// Cached list of child entities attached to a parent.
#[derive(Debug, Clone, Default)]
pub struct Children(pub Vec<Entity>);

/// O(1) bidirectional registry mapping authoritative `NetEntityId`s to local `hecs::Entity` handles.
#[derive(Debug, Default)]
pub struct NetEntityMap {
    net_to_local: HashMap<NetEntityId, Entity>,
    local_to_net: HashMap<Entity, NetEntityId>,
}

impl NetEntityMap {
    /// Creates an empty `NetEntityMap`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Binds `net_id` to `entity`, cleaning up any stale previous association.
    pub fn insert(&mut self, net_id: NetEntityId, entity: Entity) {
        if let Some(prev_entity) = self.net_to_local.insert(net_id, entity) {
            self.local_to_net.remove(&prev_entity);
        }
        if let Some(prev_net) = self.local_to_net.insert(entity, net_id)
            && prev_net != net_id
        {
            self.net_to_local.remove(&prev_net);
        }
    }

    /// Looks up the local `Entity` for `net_id`.
    #[inline]
    pub fn get_local(&self, net_id: NetEntityId) -> Option<Entity> {
        self.net_to_local.get(&net_id).copied()
    }

    /// Looks up the `NetEntityId` for a local `Entity`.
    #[inline]
    pub fn get_net(&self, entity: Entity) -> Option<NetEntityId> {
        self.local_to_net.get(&entity).copied()
    }

    /// Removes the mapping by `NetEntityId` and returns the associated local `Entity`, if any.
    pub fn remove_by_net(&mut self, net_id: NetEntityId) -> Option<Entity> {
        let entity = self.net_to_local.remove(&net_id)?;
        self.local_to_net.remove(&entity);
        Some(entity)
    }

    /// Removes the mapping by local `Entity` and returns the associated `NetEntityId`, if any.
    pub fn remove_by_local(&mut self, entity: Entity) -> Option<NetEntityId> {
        let net_id = self.local_to_net.remove(&entity)?;
        self.net_to_local.remove(&net_id);
        Some(net_id)
    }

    /// Despawns the entity mapped to `net_id` from `world` and removes its mapping.
    pub fn despawn_by_net(&mut self, world: &mut World, net_id: NetEntityId) -> bool {
        if let Some(entity) = self.remove_by_net(net_id) {
            let _ = world.despawn(entity);
            true
        } else {
            false
        }
    }

    /// Number of active networked entities tracked.
    pub fn len(&self) -> usize {
        self.net_to_local.len()
    }

    /// Returns `true` if no networked entities are currently registered.
    pub fn is_empty(&self) -> bool {
        self.net_to_local.is_empty()
    }
}

/// Plugin registering `NetEntityMap` and parent-child `GlobalTransform` / `InheritedVisibility` propagation.
#[derive(Debug, Default)]
pub struct HierarchyPlugin;

impl Plugin for HierarchyPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(NetEntityMap::new());
        app.add_system(Stage::PostUpdate, propagate_transforms_and_visibility);
    }
}

/// Propagates `Transform` -> `GlobalTransform` and `Visibility` -> `InheritedVisibility`
/// topologically from root parents down through arbitrary child/grandchild depths (`#155`).
pub fn propagate_transforms_and_visibility(world: &mut World, _resources: &mut Resources) {
    // Gather all parented entities (`child -> (parent, local_matrix, self_visible)`).
    let mut parented: HashMap<Entity, (Entity, glam::Mat4, bool)> = HashMap::new();
    for (child, parent, local_tf) in world.query::<(Entity, &Parent, &Transform)>().iter() {
        let self_vis = world
            .get::<&Visibility>(child)
            .map(|v| v.visible)
            .unwrap_or(true);
        parented.insert(child, (parent.0, local_tf.compute_matrix(), self_vis));
    }
    if parented.is_empty() {
        return;
    }

    let mut resolved: HashMap<Entity, (glam::Mat4, bool)> = HashMap::with_capacity(parented.len());

    fn resolve_chain(
        entity: Entity,
        world: &World,
        parented: &HashMap<Entity, (Entity, glam::Mat4, bool)>,
        resolved: &mut HashMap<Entity, (glam::Mat4, bool)>,
        depth: u32,
    ) -> (glam::Mat4, bool) {
        if let Some(&cached) = resolved.get(&entity) {
            return cached;
        }
        // Guard against accidental cycles in user hierarchy components!
        if depth > 64 {
            return (glam::Mat4::IDENTITY, true);
        }
        if let Some(&(parent, local_mat, self_vis)) = parented.get(&entity) {
            let (parent_mat, parent_vis) =
                resolve_chain(parent, world, parented, resolved, depth + 1);
            let out = (parent_mat * local_mat, parent_vis && self_vis);
            resolved.insert(entity, out);
            out
        } else {
            let root_mat = world
                .get::<&Transform>(entity)
                .map(|t| t.compute_matrix())
                .or_else(|_| world.get::<&GlobalTransform>(entity).map(|g| g.0))
                .unwrap_or(glam::Mat4::IDENTITY);
            let root_vis = world
                .get::<&Visibility>(entity)
                .map(|v| v.visible)
                .or_else(|_| world.get::<&InheritedVisibility>(entity).map(|v| v.0))
                .unwrap_or(true);
            (root_mat, root_vis)
        }
    }

    let keys: Vec<Entity> = parented.keys().copied().collect();
    for child in keys {
        let (mat, vis) = resolve_chain(child, world, &parented, &mut resolved, 0);
        if let Ok(mut g) = world.get::<&mut GlobalTransform>(child) {
            *g = GlobalTransform(mat);
        }
        if let Ok(mut v) = world.get::<&mut InheritedVisibility>(child) {
            *v = InheritedVisibility(vis);
        }
    }
}

/// Opt-in authored-world preflight and cache propagation.
#[cfg(feature = "mesh3d")]
pub mod hierarchy3d;
#[cfg(feature = "mesh3d")]
pub use hierarchy3d::{
    HierarchyError3d, HierarchyPlan3d, HierarchyState3d, preflight_hierarchy_3d,
    propagate_hierarchy_3d,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn net_entity_map_tracks_spawn_and_despawn_cleanly() {
        let mut world = World::new();
        let mut map = NetEntityMap::new();

        let e1 = world.spawn((NetEntityId(101), Transform::from_xy(4.0, 8.0)));
        map.insert(NetEntityId(101), e1);

        assert_eq!(map.get_local(NetEntityId(101)), Some(e1));
        assert_eq!(map.get_net(e1), Some(NetEntityId(101)));

        assert!(map.despawn_by_net(&mut world, NetEntityId(101)));
        assert!(map.get_local(NetEntityId(101)).is_none());
        assert!(!world.contains(e1));
    }

    #[test]
    fn hierarchy_plugin_preserves_parent_child_grandchild_global_transforms_after_app_tick() {
        let mut app = App::default();
        app.add_plugin(HierarchyPlugin);

        let root = app.world.spawn((
            Transform::from_xy(100.0, 50.0),
            GlobalTransform::IDENTITY,
            Visibility::VISIBLE,
            InheritedVisibility::default(),
        ));
        let child = app.world.spawn((
            Parent(root),
            Transform::from_xy(20.0, -10.0),
            GlobalTransform::IDENTITY,
            Visibility::VISIBLE,
            InheritedVisibility::default(),
        ));
        let grandchild = app.world.spawn((
            Parent(child),
            Transform::from_xy(5.0, 3.0),
            GlobalTransform::IDENTITY,
            Visibility::VISIBLE,
            InheritedVisibility::default(),
        ));

        app.tick_frame_with_dt(std::time::Duration::from_millis(16));

        let child_gt = app
            .world
            .get::<&GlobalTransform>(child)
            .unwrap()
            .translation();
        assert!((child_gt.x - 120.0).abs() < 1e-4 && (child_gt.y - 40.0).abs() < 1e-4);

        let grand_gt = app
            .world
            .get::<&GlobalTransform>(grandchild)
            .unwrap()
            .translation();
        assert!((grand_gt.x - 125.0).abs() < 1e-4 && (grand_gt.y - 43.0).abs() < 1e-4);
    }
}
