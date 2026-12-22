//! Capture and restore reflected ECS state using portable area deltas.
use crate::{ComponentRegistry, EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId};
use engine_core::{Entity, World};
use engine_save::{AreaDelta, ComponentState, EntityChange};
use std::collections::{BTreeMap, BTreeSet};

fn components(
    world: &World,
    entity: Entity,
    registry: &ComponentRegistry,
) -> Result<ComponentState, String> {
    let mut result = ComponentState::new();
    for desc in registry.iter() {
        if let Some(value) = (desc.serialize_entity)(world, entity) {
            desc.validate_object(&value).map_err(|e| e.to_string())?;
            result.insert(desc.stable_id.to_owned(), value);
        }
    }
    Ok(result)
}

/// Instantiated reflected entities with their normalized authored baseline. Use one per
/// persistent scene; tile meshes and other transient gameplay entities remain caller-owned.
pub struct PersistentScene {
    baseline: BTreeMap<SceneEntityId, ComponentState>,
    live: BTreeMap<SceneEntityId, Entity>,
    /// Preserve a tombstone even when a newer asset revision no longer contains its entity.
    removed: BTreeSet<SceneEntityId>,
}
impl PersistentScene {
    /// Instantiates a scene and applies its saved entity deltas as one operation.
    pub fn instantiate(
        doc: &SceneDocument,
        delta: Option<&AreaDelta>,
        world: &mut World,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Self, String> {
        let instance = doc
            .instantiate(world, registry, prefabs)
            .map_err(|e| e.to_string())?;
        let mut live: BTreeMap<_, _> = instance.scene_to_ecs.into_iter().collect();
        let result = (|| {
            let baseline = live
                .iter()
                .map(|(&id, &entity)| Ok((id, components(world, entity, registry)?)))
                .collect::<Result<_, String>>()?;
            let mut removed = BTreeSet::new();
            if let Some(delta) = delta {
                // Instantiate *all* replacements before removing any source entities. SceneDocument
                // rolls back its own partial work on errors (invalid component, missing plugin).
                #[cfg(not(feature = "mesh3d"))]
                let mut replacement = SceneDocument::new_template(&doc.name, doc.tile_size);
                #[cfg(feature = "mesh3d")]
                let mut replacement = match doc.space().map_err(|e| e.to_string())? {
                    crate::document::Space::TwoD => {
                        SceneDocument::new_template(&doc.name, doc.tile_size)
                    }
                    crate::document::Space::ThreeD => SceneDocument::new_3d(&doc.name),
                };
                for (&id, change) in &delta.entities {
                    let id = SceneEntityId(id);
                    match change {
                        EntityChange::Set { components } => {
                            replacement.entities.insert(
                                id,
                                EntityRecord {
                                    extra: Default::default(),
                                    id,
                                    prefab: None,
                                    components: components.clone(),
                                },
                            );
                        }
                        EntityChange::Removed => {
                            removed.insert(id);
                        }
                    }
                }
                let replaced = replacement
                    .instantiate(world, registry, prefabs)
                    .map_err(|e| e.to_string())?;
                for id in delta.entities.keys() {
                    if let Some(old) = live.remove(&SceneEntityId(*id)) {
                        let _ = world.despawn(old);
                    }
                }
                live.extend(replaced.scene_to_ecs);
            }
            Ok((baseline, removed))
        })();
        match result {
            Ok((baseline, removed)) => Ok(Self {
                baseline,
                live,
                removed,
            }),
            Err(err) => {
                for entity in live.into_values() {
                    let _ = world.despawn(entity);
                }
                Err(err)
            }
        }
    }

    /// Live entity handles are session-local; the map keys are the persistent identity.
    pub fn bindings(&self) -> &BTreeMap<SceneEntityId, Entity> {
        &self.live
    }

    /// Permanently binds a game-assigned ID in this scene to a new runtime entity.
    pub fn adopt(
        &mut self,
        id: SceneEntityId,
        entity: Entity,
        world: &World,
    ) -> Result<(), String> {
        if !world.contains(entity) {
            return Err("cannot adopt a despawned entity".into());
        }
        if self.live.values().any(|&owned| owned == entity) {
            return Err("entity already belongs to this scene".into());
        }
        if self.live.contains_key(&id)
            || self.baseline.contains_key(&id)
            || self.removed.contains(&id)
        {
            return Err(format!(
                "persistent ID {} is already used in this scene",
                id.0
            ));
        }
        self.live.insert(id, entity);
        Ok(())
    }
    /// Captures changed and created entities and tombstones for despawned authored entities.
    pub fn capture(
        &self,
        world: &World,
        registry: &ComponentRegistry,
    ) -> Result<AreaDelta, String> {
        let mut entities: BTreeMap<_, _> = self
            .removed
            .iter()
            .map(|id| (id.0, EntityChange::Removed))
            .collect();
        for (&id, &entity) in &self.live {
            if !world.contains(entity) {
                if self.baseline.contains_key(&id) {
                    entities.insert(id.0, EntityChange::Removed);
                }
                continue;
            }
            let current =
                components(world, entity, registry).map_err(|e| format!("entity {}: {e}", id.0))?;
            if self.baseline.get(&id) != Some(&current) {
                entities.insert(
                    id.0,
                    EntityChange::Set {
                        components: current,
                    },
                );
            }
        }
        Ok(AreaDelta { entities })
    }
}
