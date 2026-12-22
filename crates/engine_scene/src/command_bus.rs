//! Serializable scene edits shared by Studio and headless tools. A batch is validated against
//! a private scene copy. Only the command inverses are retained in the regular Studio history.
use std::any::Any;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use crate::{
    ComponentRegistry, Coords, DeleteEntityCommand, EditorCommand, PaintTileCommand,
    PlaceEntityCommand, PrefabRegistry, RemoveComponentCommand, SceneDocument, SceneEntityId,
    SceneSdkError, SetPropertyCommand, UndoStack,
    document::Space,
    registry::{FieldDetail, FieldKind, FieldRefusal, Spaces},
    rules::{self, RuleFault},
};

pub const MAX_BATCH_EDITS: u16 = 256;

/// Edits address scene data by identity. Entity IDs travel as decimal strings so JS clients
/// preserve all 64 bits without a custom JSON parser.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum SceneEdit {
    #[cfg(feature = "sprite-source")]
    #[serde(rename = "sprite.place")]
    PlaceSprite {
        position: [f32; 2],
        sprite: crate::sprite_source::SpriteSource,
    },
    #[cfg(feature = "sprite-source")]
    #[serde(rename = "tilemap.place")]
    PlaceTilemap {
        position: [f32; 2],
        tilemap: crate::sprite_source::TileSource,
    },
    #[serde(rename = "scene.property.set")]
    SetSceneProperty { field: String, value: Value },
    #[serde(rename = "scene.property.remove")]
    RemoveSceneProperty { field: String },
    #[cfg(feature = "terrain")]
    #[serde(rename = "terrain.paint")]
    Terrain {
        layer: String,
        cell: [i32; 2],
        terrain: u16,
    },
    /// Binds a visual tile layer to a PNG tileset, written `/`-separated and relative to the
    /// scene's folder, or clears the binding (`null`).
    #[serde(rename = "layer.tileset.set")]
    SetTileset {
        layer: String,
        /// Required, even when `null`: a missing key is refused, never read as a clear.
        #[serde(deserialize_with = "present_or_null")]
        path: Option<String>,
    },
    #[serde(rename = "tile.paint")]
    Paint {
        layer: String,
        cell: [i32; 2],
        tile: i32,
    },
    /// Flood-fills from `cell` with `tile`, as Studio's Fill tool: the 4-connected cells holding
    /// the start's tile, within a 32 × 32 window ([`crate::flood_fill_cells`]). One edit,
    /// however many cells it paints.
    #[serde(rename = "tile.fill")]
    Fill {
        layer: String,
        cell: [i32; 2],
        tile: i32,
    },
    /// `position` has as many numbers as the scene has axes ([`Coords`]). In a 3D scene the
    /// transform in `components` may not hold a position of its own.
    #[serde(rename = "entity.spawn")]
    SpawnEntity {
        position: Coords,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prefab: Option<String>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        components: BTreeMap<String, Value>,
    },
    /// Moves each listed entity by `delta` (`[x, y]` world units in a 2D scene, `[x, y, z]`
    /// metres in a 3D one), as Studio's drag of a multi-selection:
    /// one edit and one undo entry however many it lists ([`crate::group::MoveEntitiesCommand`]).
    #[serde(rename = "entities.move")]
    MoveEntities {
        #[serde(with = "entity_strings")]
        entities: Vec<SceneEntityId>,
        delta: Coords,
    },
    /// Deletes each listed entity, as Studio's Delete of a multi-selection: one edit and one
    /// undo entry, all or nothing ([`crate::group::DeleteEntitiesCommand`]). Destructive, as
    /// `entity.delete` is.
    #[serde(rename = "entities.delete")]
    DeleteEntities {
        #[serde(with = "entity_strings")]
        entities: Vec<SceneEntityId>,
    },
    #[serde(rename = "entity.delete")]
    DeleteEntity {
        #[serde(with = "entity_string")]
        entity: SceneEntityId,
    },
    #[serde(rename = "component.remove")]
    RemoveComponent {
        #[serde(with = "entity_string")]
        entity: SceneEntityId,
        component: String,
    },
    #[serde(rename = "component.set")]
    Set {
        #[serde(with = "entity_string")]
        entity: SceneEntityId,
        component: String,
        field: String,
        value: Value,
    },
    /// Turns a rotation field to `[yaw, pitch, roll]` degrees, as Studio's degree fields do
    /// ([`crate::commands::SetRotationCommand`]). It stores the quaternion.
    #[serde(rename = "component.set_euler_yxz_deg")]
    SetRotation {
        #[serde(with = "entity_string")]
        entity: SceneEntityId,
        component: String,
        field: String,
        #[serde(rename = "value")]
        euler_yxz_deg: [f64; 3],
    },
    /// Rewrites every asset path an entity holds with `\` between folders to its `/` form,
    /// where that form is valid ([`crate::asset_paths`]). Its dry-run `before` is the plan:
    /// the paths it rewrites and the ones it leaves, with why.
    #[serde(rename = "asset_paths.use_slash")]
    UseSlashInAssetPaths {},
}

impl SceneEdit {
    /// The edit's permission tier ([`crate::tier`]): `entity.delete` is destructive, every
    /// other scene edit is a write.
    #[must_use]
    pub fn tier(&self) -> crate::tier::Tier {
        match self {
            // Deleting a list is the same operation over several entities (hub #3006).
            Self::DeleteEntity { .. } | Self::DeleteEntities { .. } => {
                crate::tier::of_change("entity.delete")
            }
            _ => crate::tier::Tier::Write,
        }
    }
}

impl SceneEdit {
    /// The op's name when it edits something only a 2D scene has: tiles, terrain or a flat
    /// sprite.
    const fn op_2d(&self) -> Option<&'static str> {
        match self {
            #[cfg(feature = "sprite-source")]
            Self::PlaceSprite { .. } => Some("sprite.place"),
            #[cfg(feature = "sprite-source")]
            Self::PlaceTilemap { .. } => Some("tilemap.place"),
            #[cfg(feature = "terrain")]
            Self::Terrain { .. } => Some("terrain.paint"),
            Self::SetTileset { .. } => Some("layer.tileset.set"),
            Self::Paint { .. } => Some("tile.paint"),
            Self::Fill { .. } => Some("tile.fill"),
            Self::SetSceneProperty { .. }
            | Self::RemoveSceneProperty { .. }
            | Self::SpawnEntity { .. }
            | Self::MoveEntities { .. }
            | Self::DeleteEntities { .. }
            | Self::DeleteEntity { .. }
            | Self::RemoveComponent { .. }
            | Self::Set { .. }
            | Self::SetRotation { .. }
            | Self::UseSlashInAssetPaths {} => None,
        }
    }

    /// Whether a scene in `space` has what this op edits. Every way of running an edit checks
    /// it before anything else, so a host that looks at an edit's files or layers first calls
    /// it before that. What the op writes is checked when it is applied.
    ///
    /// # Errors
    /// [`SceneSdkError::FieldInvalid`] with the op as `component`, an empty `field` and
    /// [`FieldDetail::SpaceUnsupported`].
    pub fn check_space(&self, space: Space) -> Result<(), SceneSdkError> {
        let (Space::ThreeD, Some(op)) = (space, self.op_2d()) else {
            return Ok(());
        };
        Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
            component: op.to_owned(),
            field: String::new(),
            index: None,
            kind: FieldKind::Json,
            detail: FieldDetail::SpaceUnsupported {
                space,
                supported: Spaces::TwoD,
            },
            got: json!(op),
            cause: None,
        })))
    }

    /// [`Self::check_space`] of each edit, with the index of the first refused.
    ///
    /// # Errors
    /// As [`Self::check_space`].
    pub fn check_spaces(edits: &[Self], space: Space) -> Result<(), (u32, SceneSdkError)> {
        for (index, edit) in (0_u32..).zip(edits) {
            edit.check_space(space).map_err(|e| (index, e))?;
        }
        Ok(())
    }
}

/// A field that must be present but may be `null`. (A plain `Option` field would read a missing
/// key as `None`.)
fn present_or_null<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<String>, D::Error> {
    Option::<String>::deserialize(de)
}

pub(crate) mod entity_strings {
    use super::SceneEntityId;
    use serde::{Deserialize, Deserializer, Serializer, de::Error, ser::SerializeSeq};
    pub fn serialize<S: Serializer>(
        ids: &[SceneEntityId],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(ids.len()))?;
        for id in ids {
            seq.serialize_element(&id.0.to_string())?;
        }
        seq.end()
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<Vec<SceneEntityId>, D::Error> {
        Vec::<String>::deserialize(de)?
            .into_iter()
            .map(|text| {
                let id: u64 = text.parse().map_err(D::Error::custom)?;
                if id.to_string() != text {
                    return Err(D::Error::custom("expected a canonical decimal entity ID"));
                }
                Ok(SceneEntityId(id))
            })
            .collect()
    }
}

pub(crate) mod entity_string {
    use super::SceneEntityId;
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    pub fn serialize<S: Serializer>(id: &SceneEntityId, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&id.0)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<SceneEntityId, D::Error> {
        let text = String::deserialize(de)?;
        let id: u64 = text.parse().map_err(D::Error::custom)?;
        if id.to_string() != text {
            return Err(D::Error::custom("expected a canonical decimal entity ID"));
        }
        Ok(SceneEntityId(id))
    }
}

struct ScenePropertyEdit {
    field: String,
    pending: Option<Value>,
    #[cfg(feature = "terrain")]
    previous_displays: crate::terrain::Displays,
}
impl ScenePropertyEdit {
    fn swap(&mut self, doc: &mut SceneDocument) {
        self.pending = match self.pending.take() {
            Some(value) => doc.properties.insert(self.field.clone(), value),
            None => doc.properties.remove(&self.field),
        };
    }
}
impl EditorCommand for ScenePropertyEdit {
    fn label(&self) -> &str {
        "Edit scene property"
    }
    /// The property; terrain's property also repaints its display layers, so it touches the
    /// whole document.
    fn touched(&self) -> Vec<String> {
        #[cfg(feature = "terrain")]
        if self.field == crate::terrain::PROPERTY.name {
            return vec![String::new()];
        }
        vec![crate::history_path::path(&["properties", &self.field])]
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        doc.validate_property_edit(&self.field, self.pending.as_ref())?;
        #[cfg(feature = "terrain")]
        if self.field == crate::terrain::PROPERTY.name {
            let displays = crate::terrain::bake_displays(doc, self.pending.as_ref())
                .map_err(crate::terrain::error)?;
            self.previous_displays = crate::terrain::install(doc, displays);
        }
        self.swap(doc);
        Ok(())
    }
    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        #[cfg(feature = "terrain")]
        crate::terrain::install(doc, std::mem::take(&mut self.previous_displays));
        self.swap(doc);
        Ok(())
    }
}

impl SceneEdit {
    /// The paths this edit would change, in [`crate::history_path`]'s spelling, known before it
    /// runs: as wide as needed to cover what it may change (a fill, every cell of its layer; a
    /// terrain paint or `asset_paths.use_slash`, the whole map). An edit that makes a new entity
    /// changes nothing that exists, so it has none. For naming a conflict (`conflict_path`).
    #[must_use]
    pub fn paths(&self) -> Vec<String> {
        use crate::history_path::{cells, component, entity, field, path};
        match self {
            #[cfg(feature = "sprite-source")]
            Self::PlaceSprite { .. } | Self::PlaceTilemap { .. } => Vec::new(),
            Self::SpawnEntity { .. } => Vec::new(),
            Self::SetSceneProperty { field: name, .. }
            | Self::RemoveSceneProperty { field: name } => {
                #[cfg(feature = "terrain")]
                if name == crate::terrain::PROPERTY.name {
                    return vec![String::new()];
                }
                vec![path(&["properties", name])]
            }
            #[cfg(feature = "terrain")]
            Self::Terrain { .. } => vec![String::new()],
            Self::UseSlashInAssetPaths {} => vec![String::new()],
            Self::SetTileset { layer, .. } => vec![path(&["tile_layers", layer, "tileset"])],
            Self::Paint { layer, cell, .. } => cells(layer, [(cell[0], cell[1])].into_iter()),
            Self::Fill { layer, .. } => vec![path(&["tile_layers", layer, "cells"])],
            Self::MoveEntities { entities, delta } => entities
                .iter()
                .flat_map(|&id| crate::group::position_paths(id, delta.space()))
                .collect(),
            Self::DeleteEntities { entities } => entities.iter().map(|&id| entity(id)).collect(),
            Self::DeleteEntity { entity: id } => vec![entity(*id)],
            Self::RemoveComponent {
                entity: id,
                component: c,
            } => vec![component(*id, c)],
            Self::Set {
                entity: id,
                component: c,
                field: f,
                ..
            }
            | Self::SetRotation {
                entity: id,
                component: c,
                field: f,
                ..
            } => vec![field(*id, c, f)],
        }
    }
}

impl SceneEdit {
    fn command(&self, gesture: Option<u64>) -> Box<dyn EditorCommand> {
        match self {
            #[cfg(feature = "sprite-source")]
            Self::PlaceSprite { position, sprite } => Box::new(crate::PlaceEntityCommand::custom(
                "Place sprite",
                *position,
                [(crate::sprite_source::COMPONENT.to_owned(), json!(sprite))].into(),
            )),
            #[cfg(feature = "sprite-source")]
            Self::PlaceTilemap { position, tilemap } => {
                Box::new(crate::PlaceEntityCommand::custom(
                    "Place tilemap",
                    *position,
                    [(
                        crate::sprite_source::TILE_COMPONENT.to_owned(),
                        json!(tilemap),
                    )]
                    .into(),
                ))
            }
            Self::SetSceneProperty { field, value } => Box::new(ScenePropertyEdit {
                field: field.clone(),
                #[cfg(feature = "terrain")]
                previous_displays: Default::default(),
                pending: Some(value.clone()),
            }),
            Self::RemoveSceneProperty { field } => Box::new(ScenePropertyEdit {
                field: field.clone(),
                #[cfg(feature = "terrain")]
                previous_displays: Default::default(),
                pending: None,
            }),
            #[cfg(feature = "terrain")]
            Self::Terrain {
                layer,
                cell,
                terrain,
            } => Box::new(PaintTileCommand::terrain(
                layer.clone(),
                *cell,
                *terrain,
                gesture,
            )),
            Self::Paint { layer, cell, tile } => Box::new(PaintTileCommand::single(
                layer.clone(),
                (*cell).into(),
                *tile,
                gesture,
            )),
            Self::DeleteEntities { entities } => {
                Box::new(crate::group::DeleteEntitiesCommand::new(entities.clone()))
            }
            Self::MoveEntities { entities, delta } => Box::new(
                crate::group::MoveEntitiesCommand::new(entities.clone(), *delta, gesture),
            ),
            Self::Fill { layer, cell, tile } => Box::new(crate::FloodFillCommand::new(
                layer.clone(),
                (*cell).into(),
                *tile,
            )),
            Self::SpawnEntity {
                position,
                name,
                prefab,
                components,
            } => {
                let mut comps = components.clone();
                if let Some(label) = name
                    && !comps.contains_key("engine.name")
                {
                    comps.insert("engine.name".to_owned(), json!({"value": label}));
                }
                match prefab {
                    Some(pid) => Box::new(PlaceEntityCommand::from_prefab_with_overrides(
                        pid.clone(),
                        *position,
                        comps,
                    )),
                    None => Box::new(PlaceEntityCommand::custom(
                        name.as_deref().unwrap_or("Spawn entity"),
                        *position,
                        comps,
                    )),
                }
            }
            Self::DeleteEntity { entity } => Box::new(DeleteEntityCommand::new(*entity)),
            Self::SetTileset { layer, path } => {
                Box::new(crate::SetTilesetCommand::new(layer.clone(), path.clone()))
            }
            Self::RemoveComponent { entity, component } => {
                Box::new(RemoveComponentCommand::new(*entity, component))
            }
            Self::Set {
                entity,
                component,
                field,
                value,
            } => Box::new(SetPropertyCommand::new(
                *entity,
                component,
                field,
                value.clone(),
                gesture,
            )),
            Self::SetRotation {
                entity,
                component,
                field,
                euler_yxz_deg,
            } => Box::new(crate::commands::SetRotationCommand::new(
                *entity,
                component,
                field,
                *euler_yxz_deg,
            )),
            Self::UseSlashInAssetPaths {} => {
                Box::new(crate::asset_paths::UseSlashInAssetPathsCommand::default())
            }
        }
    }
    fn before(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Option<Value> {
        match self {
            #[cfg(feature = "sprite-source")]
            Self::PlaceSprite { .. } | Self::PlaceTilemap { .. } => None,
            Self::SetSceneProperty { field, .. } | Self::RemoveSceneProperty { field } => {
                doc.properties.get(field).cloned()
            }
            #[cfg(feature = "terrain")]
            Self::Terrain { layer, cell, .. } => {
                doc.layer(layer).map(|l| json!(l.get_tile((*cell).into())))
            }
            Self::Paint { layer, cell, .. } | Self::Fill { layer, cell, .. } => {
                doc.layer(layer).map(|l| json!(l.get_tile((*cell).into())))
            }
            Self::SpawnEntity { .. } => None,
            // Each listed entity's current position, by ID.
            Self::MoveEntities { entities, .. } => Some(Value::Object(
                entities
                    .iter()
                    .filter_map(|id| {
                        let space = doc.space().ok()?;
                        let resolved = doc
                            .entity(*id)?
                            .resolve_components_in(space, registry, prefabs)
                            .ok()?;
                        let transform = resolved.get("engine.transform");
                        let mut at = transform
                            .and_then(|t| t.get("xy"))
                            .cloned()
                            .unwrap_or(json!([0.0, 0.0]));
                        if space == Space::ThreeD
                            && let Some(at) = at.as_array_mut()
                        {
                            let z = transform.and_then(|t| t.get("z"));
                            at.push(z.cloned().unwrap_or(json!(0.0)));
                        }
                        Some((id.0.to_string(), at))
                    })
                    .collect(),
            )),
            Self::SetTileset { layer, .. } => doc.layer(layer).map(|l| json!(l.tileset_rel_path)),
            Self::DeleteEntity { entity } => doc.entity(*entity).map(|e| json!(e)),
            // The records it deletes, in the order listed.
            Self::DeleteEntities { entities } => Some(json!(
                entities
                    .iter()
                    .filter_map(|id| doc.entity(*id))
                    .collect::<Vec<_>>()
            )),
            Self::RemoveComponent { entity, component } => doc
                .entity(*entity)
                .and_then(|e| e.components.get(component))
                .cloned(),
            Self::Set {
                entity,
                component,
                field,
                ..
            }
            | Self::SetRotation {
                entity,
                component,
                field,
                ..
            } => doc
                .entity(*entity)
                .and_then(|e| e.components.get(component))
                .and_then(|v| v.get(field))
                .cloned(),
            Self::UseSlashInAssetPaths {} => {
                Some(json!(crate::asset_paths::plan(doc, registry, prefabs)))
            }
        }
    }
    /// Single interactive edit. The existing brush/drag gesture identifier preserves coalescing.
    pub fn execute(
        &self,
        history: &mut UndoStack,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        gesture: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        self.check_space(doc.space()?)?;
        #[cfg(all(not(target_family = "wasm"), feature = "material-authoring"))]
        crate::material::project::validate_bindings(
            doc,
            std::slice::from_ref(self),
            registry,
            prefabs,
        )
        .map_err(|(_, e)| e)?;
        history.execute_checked(doc, registry, prefabs, self.command(gesture), gesture)
    }

    /// Several interactive edits as one atomic undo entry, labelled `label`: Studio's brush
    /// footprint and stamp paste. All apply or none does. Within one `gesture`, consecutive
    /// calls merge into one entry, as a drag's frames do.
    ///
    /// Consecutive `tile.paint` edits of one layer run as one paint of all their cells, as a
    /// single command: one terrain rebuild, and touched paths that collapse past
    /// [`crate::history_path::MAX_LISTED_CELLS`]. A single command is applied in place (it is
    /// atomic on its own); several are applied to a copy first.
    ///
    /// # Errors
    /// The first edit refused, with nothing changed; or an empty `edits`.
    pub fn execute_all(
        edits: &[Self],
        label: &str,
        history: &mut UndoStack,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        gesture: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        if edits.is_empty() {
            return Err(SceneSdkError::NothingToChange(format!(
                "`{label}` has no edits"
            )));
        }
        Self::check_spaces(edits, doc.space()?).map_err(|(_, e)| e)?;
        #[cfg(all(not(target_family = "wasm"), feature = "material-authoring"))]
        crate::material::project::validate_bindings(doc, edits, registry, prefabs)
            .map_err(|(_, e)| e)?;
        // A watched gesture's edits that reach what another actor changed during it are taken
        // back.
        let guarded = history.begin_gesture(gesture)?;
        let revision = history.next_revision()?;
        let mut commands: Vec<Box<dyn EditorCommand>> = Vec::new();
        let mut i = 0;
        while let Some(edit) = edits.get(i) {
            if let Self::Paint { layer, .. } = edit {
                let mut cells = Vec::new();
                while let Some(Self::Paint {
                    layer: l,
                    cell,
                    tile,
                }) = edits.get(i)
                    && l == layer
                {
                    cells.push((glam::IVec2::from(*cell), *tile));
                    i += 1;
                }
                commands.push(Box::new(PaintTileCommand::batch(
                    layer.clone(),
                    cells,
                    gesture,
                )));
            } else {
                commands.push(edit.command(gesture));
                i += 1;
            }
        }
        let check = |history: &mut UndoStack, commands: &[Box<dyn EditorCommand>]| {
            if !guarded {
                return Ok(());
            }
            let touched: Vec<String> = commands.iter().flat_map(|c| c.touched()).collect();
            history.check_gesture(gesture, &touched)
        };
        let was_broken =
            rules::already_broken(commands.iter().map(AsRef::as_ref), doc, registry, prefabs);
        if let [only] = commands.as_mut_slice() {
            only.apply(doc, registry, prefabs)?;
            if let Err(refused) = check(history, std::slice::from_ref(only)) {
                only.undo(doc, registry, prefabs)?;
                return Err(refused);
            }
            rules::keep(only.as_mut(), doc, registry, prefabs)?;
        } else {
            let mut staged = doc.clone();
            for cmd in &mut commands {
                PlaceEntityCommand::judge_with_batch(cmd.as_mut());
                cmd.apply(&mut staged, registry, prefabs)?;
            }
            check(history, &commands)?;
            let made: Vec<&dyn EditorCommand> = commands.iter().map(AsRef::as_ref).collect();
            if let Some((_, broken)) = rules::introduced(&made, doc, &staged, registry, prefabs) {
                return Err(broken);
            }
            *doc = staged;
        }
        let id = UndoStack::<SceneDocument>::take_entry_id()?;
        let mut batch = AppliedBatch {
            label: label.into(),
            commands: Vec::with_capacity(commands.len()),
            gesture,
        };
        for cmd in commands {
            batch.push(cmd);
        }
        history.record_applied(Box::new(batch), was_broken, revision, id);
        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum TransactionError {
    #[error("expected scene revision {expected}, current revision is {actual}")]
    Conflict { expected: u64, actual: u64 },
    #[error("expected a label of 1–160 bytes and a batch of 1–256 edits")]
    InvalidBatch,
    #[error("edit {index}: {source}")]
    InvalidEdit { index: u32, source: SceneSdkError },
    #[error(transparent)]
    Scene(#[from] SceneSdkError),
}

#[derive(Serialize)]
pub struct PlannedChange<'a> {
    pub edit: &'a SceneEdit,
    /// Absent for a new override. An explicit JSON null is preserved. For
    /// `asset_paths.use_slash`, the plan: `fixes` and `left`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub before: Option<Value>,
    /// Decimal string ID allocated by an entity-creating edit (`entity.spawn`, `sprite.place`, `tilemap.place`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
}

struct AppliedBatch {
    label: String,
    commands: Vec<Box<dyn EditorCommand>>,
    /// Studio's brush or drag gesture ([`SceneEdit::execute_all`]); `None` for a transaction,
    /// which never merges.
    gesture: Option<u64>,
}
impl AppliedBatch {
    /// Adds an applied command, coalescing it into a prior command of the same batch when no
    /// intervening command in the batch touched an overlapping path.
    fn push(&mut self, mut cmd: Box<dyn EditorCommand>) {
        let touched = cmd.touched();
        for existing in self.commands.iter_mut().rev() {
            if existing.merge_with(cmd.as_any_mut()) {
                return;
            }
            let prev_touched = existing.touched();
            if touched.iter().any(|p| {
                prev_touched
                    .iter()
                    .any(|q| crate::history_path::overlaps(p, q))
            }) {
                break;
            }
        }
        self.commands.push(cmd);
    }
}
impl EditorCommand for AppliedBatch {
    fn label(&self) -> &str {
        &self.label
    }
    /// Every path its edits touched, each once, in the order first touched.
    fn touched(&self) -> Vec<String> {
        let mut seen = std::collections::BTreeSet::new();
        self.commands
            .iter()
            .flat_map(|c| c.touched())
            .filter(|p| seen.insert(p.clone()))
            .collect()
    }
    fn rule_faults(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Vec<RuleFault> {
        self.commands
            .iter()
            .flat_map(|c| c.rule_faults(doc, registry, prefabs))
            .collect()
    }
    /// The next batch of the same gesture joins this entry, already applied.
    fn merge_with(&mut self, next: &mut dyn Any) -> bool {
        let Some(next) = next.downcast_mut::<Self>() else {
            return false;
        };
        if self.gesture.is_none() || self.gesture != next.gesture {
            return false;
        }
        for cmd in std::mem::take(&mut next.commands) {
            self.push(cmd);
        }
        true
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let mut staged = doc.clone();
        for cmd in &mut self.commands {
            cmd.apply(&mut staged, registry, prefabs)?;
        }
        *doc = staged;
        Ok(())
    }
    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let mut staged = doc.clone();
        for cmd in self.commands.iter_mut().rev() {
            cmd.undo(&mut staged, registry, prefabs)?;
        }
        *doc = staged;
        Ok(())
    }
}

pub struct SceneTransaction<'a> {
    pub expected_revision: u64,
    pub label: &'a str,
    pub edits: &'a [SceneEdit],
}

/// A caller can veto a valid batch without mutating the scene, its ID
/// allocator, the history, or the redo tail. Preserve its typed reason.
#[derive(Debug)]
pub enum ReviewError<E> {
    Transaction(TransactionError),
    Rejected(E),
}

impl<E> From<TransactionError> for ReviewError<E> {
    fn from(error: TransactionError) -> Self {
        Self::Transaction(error)
    }
}

pub struct ReviewedBatch<'a, T> {
    pub changes: Vec<PlannedChange<'a>>,
    pub report: T,
}

struct StagedBatch<'a> {
    doc: SceneDocument,
    revision: u64,
    changes: Vec<PlannedChange<'a>>,
    commands: Vec<Box<dyn EditorCommand>>,
}

impl SceneTransaction<'_> {
    /// Dry-run reads its own writes exactly as commit does. Both reject a stale revision.
    pub fn run(
        &self,
        doc: &mut SceneDocument,
        history: &mut UndoStack,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        dry_run: bool,
    ) -> Result<Vec<PlannedChange<'_>>, TransactionError> {
        self.run_reviewed(doc, history, registry, prefabs, dry_run, |_, _| {
            Ok::<(), std::convert::Infallible>(())
        })
        .map(|result| result.changes)
        .map_err(|error| match error {
            ReviewError::Transaction(error) => error,
            ReviewError::Rejected(never) => match never {},
        })
    }

    /// Run the same read-only check on preview and commit. It sees the
    /// original and the final document, including indirect edits, before
    /// publication. Rejecting does not consume a history entry or revision.
    pub fn run_reviewed<T, E>(
        &self,
        doc: &mut SceneDocument,
        history: &mut UndoStack,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        dry_run: bool,
        review: impl FnOnce(&SceneDocument, &SceneDocument) -> Result<T, E>,
    ) -> Result<ReviewedBatch<'_, T>, ReviewError<E>> {
        let StagedBatch {
            doc: staged,
            revision,
            changes,
            commands,
        } = self.stage(doc, history, registry, prefabs, dry_run)?;
        let report = review(doc, &staged).map_err(ReviewError::Rejected)?;
        if !dry_run && !commands.is_empty() {
            let id = UndoStack::<SceneDocument>::take_entry_id().map_err(TransactionError::from)?;
            let was_broken =
                rules::already_broken(commands.iter().map(AsRef::as_ref), doc, registry, prefabs);
            *doc = staged;
            history.record_applied(
                Box::new(AppliedBatch {
                    label: self.label.into(),
                    commands,
                    gesture: None,
                }),
                was_broken,
                revision,
                id,
            );
        }
        Ok(ReviewedBatch { changes, report })
    }

    fn stage(
        &self,
        doc: &SceneDocument,
        history: &UndoStack,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        dry_run: bool,
    ) -> Result<StagedBatch<'_>, TransactionError> {
        if history.revision() != self.expected_revision {
            return Err(TransactionError::Conflict {
                expected: self.expected_revision,
                actual: history.revision(),
            });
        }
        if self.label.trim().is_empty()
            || self.label.len() > 160
            || self.edits.is_empty()
            || self.edits.len() > usize::from(MAX_BATCH_EDITS)
        {
            return Err(TransactionError::InvalidBatch);
        }
        let revision = if dry_run {
            history.preview_revision()?
        } else {
            history.next_revision()?
        };
        SceneEdit::check_spaces(self.edits, doc.space()?)
            .map_err(|(index, source)| TransactionError::InvalidEdit { index, source })?;
        let mut staged = doc.clone();
        #[cfg(all(not(target_family = "wasm"), feature = "material-authoring"))]
        crate::material::project::validate_bindings(doc, self.edits, registry, prefabs)
            .map_err(|(index, source)| TransactionError::InvalidEdit { index, source })?;
        let mut commands = Vec::with_capacity(self.edits.len());
        let mut changes = Vec::with_capacity(self.edits.len());
        // Which edit each command came from: one that changes nothing makes none.
        let mut made_by = Vec::with_capacity(self.edits.len());
        for (index, edit) in self.edits.iter().enumerate() {
            let before = edit.before(&staged, registry, prefabs);
            // An edit that would leave its target as it is records nothing.
            let unchanged = match edit {
                // A fill whose start already holds its tile paints nothing.
                SceneEdit::Paint { tile, .. } | SceneEdit::Fill { tile, .. } => {
                    before.as_ref().and_then(Value::as_i64) == Some(i64::from(*tile))
                }
                SceneEdit::SetTileset { path, .. } => before == Some(json!(path)),
                // A zero move changes nothing, but is still refused as any move would be.
                SceneEdit::MoveEntities { entities, delta } if delta.is_zero() => {
                    crate::group::MoveEntitiesCommand::new(entities.clone(), *delta, None)
                        .check(&staged, registry, prefabs)
                        .map_err(|source| TransactionError::InvalidEdit {
                            index: u32::try_from(index).expect("batch is bounded"),
                            source,
                        })?;
                    true
                }
                _ => false,
            };
            if unchanged {
                continue;
            }
            let mut cmd = edit.command(None);
            PlaceEntityCommand::judge_with_batch(cmd.as_mut());
            cmd.apply(&mut staged, registry, prefabs)
                .map_err(|source| TransactionError::InvalidEdit {
                    index: u32::try_from(index).expect("batch is bounded"),
                    source,
                })?;
            let entity = cmd
                .as_any_mut()
                .downcast_mut::<PlaceEntityCommand>()
                .and_then(|placed| placed.entity_id())
                .map(|id| id.0.to_string());
            changes.push(PlannedChange {
                edit,
                before,
                entity,
            });
            commands.push(cmd);
            made_by.push(u32::try_from(index).expect("batch is bounded"));
        }
        let made: Vec<&dyn EditorCommand> = commands.iter().map(AsRef::as_ref).collect();
        if let Some((at, source)) = rules::introduced(&made, doc, &staged, registry, prefabs) {
            return Err(TransactionError::InvalidEdit {
                index: made_by[at],
                source,
            });
        }
        Ok(StagedBatch {
            doc: staged,
            revision,
            changes,
            commands,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wire_bytes_preserve_full_width_ids_on_native_and_wasm() {
        let wire = r#"{"op":"component.set","entity":"18446744073709551615","component":"engine.name","field":"value","value":"Hero"}"#;
        let edit: SceneEdit = serde_json::from_str(wire).unwrap();
        assert_eq!(serde_json::to_string(&edit).unwrap(), wire);
        for invalid in ["01", "18446744073709551616", "-1", "+42"] {
            assert!(
                serde_json::from_str::<SceneEdit>(&wire.replace("18446744073709551615", invalid))
                    .is_err()
            );
        }
    }
    /// Studio's gesture guard (ADR-0014 (d)): once another actor changed a path during a
    /// watched gesture, the gesture's next edit reaching it is taken back and refused (on a
    /// staged batch of several commands too), naming who changed that path, and so is the rest
    /// of that gesture. An edit without a gesture, with one Studio does not watch (a merge
    /// only), or in another watched gesture is not refused by it.
    #[test]
    fn conflict_path_reads_cascades_and_says_when_it_cannot_know() {
        use crate::commands::{ConflictPath, LOG_LIMIT, MAX_GESTURE_PATHS};
        let mut doc = SceneDocument::new_template("garden", 16);
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut history = UndoStack::new();
        history.set_actor("a");
        let paint = |layer: &str, x: i32, tile| SceneEdit::Paint {
            layer: layer.into(),
            cell: [x, 0],
            tile,
        };
        let run = |history: &mut UndoStack, doc: &mut SceneDocument, edits: &[SceneEdit]| {
            SceneEdit::execute_all(edits, "Paint", history, doc, &registry, &prefabs, None)
                .unwrap();
            history.log().next_back().unwrap().entry
        };
        let cell = |layer: &str, x: i32| crate::history_path::cells(layer, [(x, 0)].into_iter());
        let first = run(&mut history, &mut doc, &[paint("Ground", 1, 3)]);
        run(
            &mut history,
            &mut doc,
            &[paint("Ground", 1, 4), paint("Decor", 2, 4)],
        );
        let since = history.revision();
        // Undoing the first entry takes back the second, which built on it: its Decor cell
        // changed too.
        history
            .undo_entry(first, true, &mut doc, &registry, &prefabs)
            .unwrap();
        assert_eq!(
            history.conflict_path(since, &cell("Decor", 2)),
            ConflictPath::At("/tile_layers/Decor/cells/2,0".into())
        );
        assert_eq!(
            history.conflict_path(since, &cell("Decor", 7)),
            ConflictPath::Nowhere
        );
        assert_eq!(history.conflict_path(since, &[]), ConflictPath::Nowhere);
        // A new edit by the same actor drops the undone entries: what they changed is unknown.
        run(&mut history, &mut doc, &[paint("Ground", 9, 1)]);
        assert_eq!(
            history.conflict_path(since, &cell("Decor", 7)),
            ConflictPath::Unknown
        );
        assert_eq!(
            history.conflict_path(since, &cell("Ground", 9)),
            ConflictPath::At("/tile_layers/Ground/cells/9,0".into())
        );
        // More paths than are compared.
        let many = vec![String::from("/x"); usize::try_from(MAX_GESTURE_PATHS).unwrap() + 1];
        let now = history.revision();
        assert_eq!(history.conflict_path(now - 1, &many), ConflictPath::Unknown);
        // Changes pushed out of the log are unknown; those after them are not.
        let mut fresh = UndoStack::new();
        for i in 0..=LOG_LIMIT {
            run(
                &mut fresh,
                &mut doc,
                &[paint("Ground", 0, i32::try_from(i % 2).unwrap() + 1)],
            );
        }
        assert_eq!(
            fresh.conflict_path(0, &cell("Decor", 7)),
            ConflictPath::Unknown
        );
        let recent = fresh.revision() - 2;
        assert_eq!(
            fresh.conflict_path(recent, &cell("Decor", 7)),
            ConflictPath::Nowhere
        );
    }

    #[test]
    fn a_gesture_reaching_what_another_actor_changed_is_refused() {
        let mut doc = SceneDocument::new_template("garden", 16);
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut history = UndoStack::new();
        let paint = |layer: &str, x, tile| SceneEdit::Paint {
            layer: layer.into(),
            cell: [x, 0],
            tile,
        };
        let run = |history: &mut UndoStack,
                   doc: &mut SceneDocument,
                   edits: &[SceneEdit],
                   gesture: Option<u64>| {
            SceneEdit::execute_all(edits, "Paint", history, doc, &registry, &prefabs, gesture)
        };
        let both = |x, tile| [paint("Ground", x, tile), paint("Decor", x, tile)];
        // Before any gesture: nothing is kept.
        history.note_foreign("agent", &[String::new()]);
        history.watch_gesture(7);
        history.watch_gesture(9);
        run(&mut history, &mut doc, &both(0, 3), Some(7)).unwrap();
        history.note_foreign(
            "painter",
            &crate::history_path::cells("Ground", [(9, 0)].into_iter()),
        );
        history.note_foreign(
            "agent",
            &crate::history_path::cells("Decor", [(1, 0)].into_iter()),
        );
        // A merge-only gesture is not checked, and does not disturb gesture 7.
        run(&mut history, &mut doc, &[paint("Decor", 1, 2)], Some(8)).unwrap();
        let before = (doc.clone(), history.revision(), history.entries().len());
        let refused = run(&mut history, &mut doc, &both(1, 4), Some(7)).unwrap_err();
        assert!(
            matches!(&refused, SceneSdkError::ChangedDuringGesture { path, by, .. }
                if path == "/tile_layers/Decor/cells/1,0" && by == "agent"),
            "{refused:?}"
        );
        assert_eq!(
            (doc.clone(), history.revision(), history.entries().len()),
            before
        );
        assert!(run(&mut history, &mut doc, &[paint("Ground", 2, 4)], Some(7)).is_err());
        assert!(history.take_gesture_refusal().is_some());
        assert!(history.take_gesture_refusal().is_none());
        assert_eq!(doc, before.0);
        // Gesture 9, watched as long, is refused at what it reaches, and goes on elsewhere.
        run(&mut history, &mut doc, &[paint("Ground", 3, 4)], Some(9)).unwrap();
        let painted = run(&mut history, &mut doc, &[paint("Ground", 9, 4)], Some(9)).unwrap_err();
        assert!(
            matches!(&painted, SceneSdkError::ChangedDuringGesture { by, .. } if by == "painter"),
            "{painted:?}"
        );
        // Without a gesture, and in one that ended and began again, nothing is checked.
        paint("Decor", 1, 5)
            .execute(&mut history, &mut doc, &registry, &prefabs, None)
            .unwrap();
        history.end_gesture(7);
        history.watch_gesture(7);
        run(&mut history, &mut doc, &both(1, 6), Some(7)).unwrap();
        assert_eq!(
            doc.layer("Decor").unwrap().get_tile(glam::IVec2::new(1, 0)),
            6
        );
        // Past the cap, the whole map counts as changed.
        history.watch_gesture(10);
        let many: Vec<String> = (0..=crate::commands::MAX_GESTURE_PATHS)
            .map(|i| format!("/tile_layers/Decor/cells/{i},99"))
            .collect();
        history.note_foreign("agent", &many);
        let capped = run(&mut history, &mut doc, &[paint("Ground", 0, 9)], Some(10)).unwrap_err();
        assert!(
            matches!(&capped, SceneSdkError::ChangedDuringGesture { path, .. } if path.is_empty()),
            "{capped:?}"
        );
    }

    /// Studio's brush footprint: several edits as one atomic entry, merged within a gesture.
    #[test]
    fn edits_run_together_are_atomic_and_merge_within_a_gesture() {
        let original = SceneDocument::new_template("garden", 16);
        let mut doc = original.clone();
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut history = UndoStack::new();
        let paint = |layer: &str, x, tile| SceneEdit::Paint {
            layer: layer.into(),
            cell: [x, 0],
            tile,
        };
        let mut run = |doc: &mut SceneDocument, edits: &[SceneEdit], gesture| {
            SceneEdit::execute_all(
                edits,
                "Paint",
                &mut history,
                doc,
                &registry,
                &prefabs,
                gesture,
            )
        };
        // A refused edit anywhere leaves the whole footprint unpainted.
        assert!(
            run(
                &mut doc,
                &[paint("Ground", 0, 3), paint("Nowhere", 1, 3)],
                Some(1)
            )
            .is_err()
        );
        assert!(run(&mut doc, &[], Some(1)).is_err());
        assert_eq!(doc, original);
        // Two frames of one stroke are one entry; another stroke is another.
        run(
            &mut doc,
            &[paint("Ground", 0, 3), paint("Ground", 1, 3)],
            Some(1),
        )
        .unwrap();
        run(
            &mut doc,
            &[paint("Ground", 1, 4), paint("Ground", 2, 4)],
            Some(1),
        )
        .unwrap();
        run(&mut doc, &[paint("Ground", 5, 5)], Some(2)).unwrap();
        assert_eq!(history.entries().len(), 2);
        assert_eq!(history.revision(), 3, "every frame advances the revision");
        let touched = history.entries().next().unwrap().touched;
        assert_eq!(touched.len(), 3, "{touched:?}");
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(
            doc, original,
            "the merged stroke undoes to before its first frame"
        );
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        let ground = doc.layer("Ground").unwrap();
        assert_eq!(
            [0, 1, 2].map(|x| ground.get_tile(glam::IVec2::new(x, 0))),
            [3, 4, 4]
        );
        // A stroke's paints are one command: two frames of 3,000 cells each collapse to the
        // layer's cells, which separate commands per frame or per cell would list one by one.
        let mut history = UndoStack::new();
        let mut doc = original.clone();
        for row in [10, 20] {
            let frame: Vec<_> = (0..3000)
                .map(|x| SceneEdit::Paint {
                    layer: "Ground".into(),
                    cell: [x, row],
                    tile: 2,
                })
                .collect();
            SceneEdit::execute_all(
                &frame,
                "Paint",
                &mut history,
                &mut doc,
                &registry,
                &prefabs,
                Some(9),
            )
            .unwrap();
        }
        assert_eq!(
            history.entries().next().unwrap().touched,
            [crate::history_path::path(&[
                "tile_layers",
                "Ground",
                "cells"
            ])]
        );
        // Without a gesture, nothing merges.
        let mut history = UndoStack::new();
        let mut doc = original.clone();
        for x in [0, 1] {
            SceneEdit::execute_all(
                &[paint("Ground", x, 3)],
                "Paint",
                &mut history,
                &mut doc,
                &registry,
                &prefabs,
                None,
            )
            .unwrap();
        }
        assert_eq!(history.entries().len(), 2);
    }

    #[test]
    fn preview_reads_its_writes_and_a_batch_is_one_native_undo_entry() {
        let original = SceneDocument::new_template("garden", 16);
        let mut doc = original.clone();
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut history = UndoStack::new();
        let paint = |tile| SceneEdit::Paint {
            layer: "Ground".into(),
            cell: [i32::MIN, i32::MAX],
            tile,
        };
        let edits = [paint(3), paint(5), paint(5)];
        let transaction = SceneTransaction {
            expected_revision: 0,
            label: "Paint garden",
            edits: &edits,
        };
        let planned = transaction
            .run(&mut doc, &mut history, &registry, &prefabs, true)
            .unwrap();
        assert_eq!(planned.len(), 2);
        assert_eq!(planned[1].before, Some(json!(3)));
        assert_eq!(doc, original);
        transaction
            .run(&mut doc, &mut history, &registry, &prefabs, false)
            .unwrap();
        let applied = doc.clone();
        assert_eq!(history.history_labels(), ["Paint garden"]);
        assert_eq!(history.revision(), 1);
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, original);
        assert_eq!(history.revision(), 2);
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, applied);
        assert_eq!(history.revision(), 3);
    }

    #[test]
    fn fractional_spawn_survives_the_saved_scene_check_on_reopen() {
        // The first orchard layout put Lark 6.8 tiles down a 32-pixel map. Spawn
        // accepts an f32 and the scene stores its exact value as a JSON number.
        let mut doc = SceneDocument::new_template("orchard", 32);
        let id = SceneEntityId(doc.next_entity_id);
        let spawn: SceneEdit =
            serde_json::from_str(r#"{"op":"entity.spawn","position":[104,217.6],"name":"Lark"}"#)
                .unwrap();
        spawn
            .execute(
                &mut UndoStack::new(),
                &mut doc,
                &ComponentRegistry::with_engine_defaults(),
                &PrefabRegistry::new(),
                None,
            )
            .unwrap();
        let saved = doc.to_json_pretty().unwrap();
        let opened = SceneDocument::from_json(&saved).unwrap();
        let y = |scene: &SceneDocument| {
            scene.entities[&id].components["engine.transform"]["xy"][1]
                .as_f64()
                .unwrap()
                .to_bits()
        };
        assert_eq!(y(&doc), f64::from(217.6_f32).to_bits());
        assert_eq!(y(&opened), y(&doc));
        assert_eq!(opened, doc);
        assert_eq!(opened.to_json_pretty().unwrap(), saved);
    }

    #[test]
    fn spawn_remove_component_and_delete_roundtrip_atomically_across_widths() {
        let mut doc = SceneDocument::new_template("harbor", 16);
        doc.next_entity_id = u64::MAX - 2;
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut history = UndoStack::new();
        let original = doc.clone();

        let spawn_wire = r#"{"op":"entity.spawn","position":[32.0,48.0],"name":"Beacon","components":{"engine.visibility":{"visible":true}}}"#;
        let spawn: SceneEdit = serde_json::from_str(spawn_wire).unwrap();
        let spawn_tx = SceneTransaction {
            expected_revision: 0,
            label: "Spawn Beacon",
            edits: std::slice::from_ref(&spawn),
        };
        let dry = spawn_tx
            .run(&mut doc, &mut history, &registry, &prefabs, true)
            .unwrap();
        let expected_id = (u64::MAX - 2).to_string();
        assert_eq!(dry[0].entity.as_deref(), Some(expected_id.as_str()));
        assert_eq!(doc, original);

        let committed = spawn_tx
            .run(&mut doc, &mut history, &registry, &prefabs, false)
            .unwrap();
        assert_eq!(committed[0].entity.as_deref(), Some(expected_id.as_str()));
        let eid = SceneEntityId(u64::MAX - 2);
        assert_eq!(
            doc.entities[&eid].components["engine.name"]["value"],
            "Beacon"
        );
        assert_eq!(
            doc.entities[&eid].components["engine.visibility"]["visible"],
            true
        );

        let remove_wire = format!(
            r#"{{"op":"component.remove","entity":"{expected_id}","component":"engine.visibility"}}"#
        );
        let remove: SceneEdit = serde_json::from_str(&remove_wire).unwrap();
        let delete_wire = format!(r#"{{"op":"entity.delete","entity":"{expected_id}"}}"#);
        let delete: SceneEdit = serde_json::from_str(&delete_wire).unwrap();

        let rem_tx = SceneTransaction {
            expected_revision: 1,
            label: "Remove visibility",
            edits: std::slice::from_ref(&remove),
        };
        rem_tx
            .run(&mut doc, &mut history, &registry, &prefabs, false)
            .unwrap();
        assert!(
            !doc.entities[&eid]
                .components
                .contains_key("engine.visibility")
        );

        let del_tx = SceneTransaction {
            expected_revision: 2,
            label: "Delete Beacon",
            edits: std::slice::from_ref(&delete),
        };
        del_tx
            .run(&mut doc, &mut history, &registry, &prefabs, false)
            .unwrap();
        assert!(!doc.entities.contains_key(&eid));

        // Undo delete -> entity restored; undo remove -> visibility restored; undo spawn -> original.
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert!(doc.entities.contains_key(&eid));
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert!(
            doc.entities[&eid]
                .components
                .contains_key("engine.visibility")
        );
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert!(doc.entities.is_empty());
    }

    /// Studio's `SceneEdit::execute` and the MCP transaction path refuse the same quaternions
    /// by their squared norm `((x*x + y*y) + z*z) + w*w`, as sent and once rounded to `f32`,
    /// with the same typed detail and nothing changed, and accept the same ones, undoably.
    #[test]
    fn studio_and_transactions_check_a_quaternion_by_its_squared_norm() {
        use crate::registry::{ComponentDescriptor, FieldDetail, FieldKind, FieldSpec};
        static FIELDS: &[FieldSpec] = &[FieldSpec {
            name: "heading",
            label: "Heading",
            tooltip: "",
            category: "Test",
            default_value: || json!([0.0, 0.0, 0.0, 1.0]),
            step: None,
            hidden: false,
            kind: FieldKind::Quat,
            ..FieldSpec::BASE
        }];
        let mut registry = ComponentRegistry::with_engine_defaults();
        registry.register(ComponentDescriptor {
            stable_id: "fixture.glider",
            display_name: "Glider",
            category: "Test",
            fields: FIELDS,
            default_json: || json!({"heading": [0.0, 0.0, 0.0, 1.0]}),
            serialize_entity: |_, _| None,
            apply_to_entity: |_, _, _| Ok(()),
            ..ComponentDescriptor::BASE
        });
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Glide", 16);
        let id = SceneEntityId(7);
        doc.entities.insert(
            id,
            crate::document::EntityRecord {
                id,
                prefab: None,
                components: BTreeMap::from([(
                    "fixture.glider".to_owned(),
                    json!({"heading": [0.0, 0.0, 0.0, 1.0]}),
                )]),
                extra: BTreeMap::new(),
            },
        );
        let original = doc.clone();
        let set = |value: Value| SceneEdit::Set {
            entity: id,
            component: "fixture.glider".into(),
            field: "heading".into(),
            value,
        };
        // 1.00008 has a norm 8e-5 from 1 but a squared norm 1.6e-4 from it: refused as sent.
        // [0, 0, 0.5, 0.866083136] is inside as an f64 (1.0000999984635945) and outside once
        // rounded to f32 (1.0001000142983685): refused after_f32.
        for (value, squared_norm, after_f32) in [
            (json!([0.0, 0.0, 0.0, 1.000_08]), 1.000_08 * 1.000_08, false),
            (
                json!([0.0, 0.0, 0.5, 0.866_083_136]),
                1.000_100_014_298_368_5,
                true,
            ),
        ] {
            let want = FieldDetail::QuatNotUnit {
                squared_norm,
                tolerance: crate::rotation::QUAT_UNIT_TOLERANCE,
                after_f32,
            };
            let mut history = UndoStack::new();
            let edit = set(value.clone());
            match edit.execute(&mut history, &mut doc, &registry, &prefabs, None) {
                Err(SceneSdkError::FieldInvalid(r)) => {
                    assert_eq!((r.detail, &r.got), (want, &value), "Studio {value}");
                }
                other => panic!("Studio {value}: {other:?}"),
            }
            for dry_run in [true, false] {
                let edits = [edit.clone()];
                let tx = SceneTransaction {
                    expected_revision: 0,
                    label: "Turn glider",
                    edits: &edits,
                };
                match tx.run(&mut doc, &mut history, &registry, &prefabs, dry_run) {
                    Err(TransactionError::InvalidEdit {
                        index: 0,
                        source: SceneSdkError::FieldInvalid(r),
                    }) => assert_eq!((r.detail, &r.got), (want, &value), "MCP {value}"),
                    other => panic!("MCP {value} dry_run {dry_run}: {:?}", other.map(|_| ())),
                }
            }
            assert_eq!(doc, original, "{value}");
            assert_eq!((history.revision(), history.undo_len()), (0, 0), "{value}");
        }
        // Squared norm 1.0000960036 as sent and 1.0000959909168508 once rounded: accepted on
        // both paths, and undone.
        let unit = json!([0.0, 0.0, 0.6, 0.800_06]);
        let mut history = UndoStack::new();
        set(unit.clone())
            .execute(&mut history, &mut doc, &registry, &prefabs, None)
            .unwrap();
        assert_eq!(
            doc.entities[&id].components["fixture.glider"]["heading"],
            unit
        );
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, original);
        let edits = [set(unit.clone())];
        SceneTransaction {
            expected_revision: history.revision(),
            label: "Turn glider",
            edits: &edits,
        }
        .run(&mut doc, &mut history, &registry, &prefabs, false)
        .unwrap();
        assert_eq!(
            doc.entities[&id].components["fixture.glider"]["heading"],
            unit
        );
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, original);
    }

    /// `component.set_euler_yxz_deg` writes the quaternion nearest the value the entity has now, its
    /// prefab's or default one included, alike from Studio and a transaction, undoably. It
    /// refuses a field that is not a rotation, and it repairs a stored value that is not one.
    #[test]
    fn studio_and_transactions_turn_a_rotation_to_the_same_degrees() {
        use crate::registry::{ComponentDescriptor, FieldKind, FieldSpec};
        use crate::rotation::write_euler_yxz_deg;
        static FIELDS: &[FieldSpec] = &[
            FieldSpec {
                name: "heading",
                label: "Heading",
                default_value: || json!([0.0, 0.0, 0.0, -1.0]),
                kind: FieldKind::Quat,
                ..FieldSpec::BASE
            },
            FieldSpec {
                name: "gust",
                label: "Gust",
                default_value: || json!([0.0, 0.0, 0.0]),
                kind: FieldKind::Vec3 {
                    min: None,
                    max: None,
                },
                ..FieldSpec::BASE
            },
        ];
        let mut registry = ComponentRegistry::with_engine_defaults();
        registry.register(ComponentDescriptor {
            stable_id: "fixture.glider",
            display_name: "Glider",
            category: "Test",
            fields: FIELDS,
            default_json: || json!({"heading": [0.0, 0.0, 0.0, -1.0], "gust": [0.0, 0.0, 0.0]}),
            apply_to_entity: |_, _, _| Ok(()),
            ..ComponentDescriptor::BASE
        });
        let mut prefabs = PrefabRegistry::new();
        // Both signs are no turn. The default is the negative one.
        for (prefab, component) in [
            ("fixture.kite", json!({"heading": [0.0, 0.0, 0.0, 1.0]})),
            ("fixture.bare", json!({})),
        ] {
            prefabs.register(
                crate::PrefabDocument::new(prefab, "Kite", "Test")
                    .with_component("fixture.glider", component),
            );
        }
        let id = SceneEntityId(7);
        let turn = |field: &str| -> SceneEdit {
            serde_json::from_value(json!({
                "op": "component.set_euler_yxz_deg", "entity": "7", "component": "fixture.glider",
                "field": field, "value": [30, 20, 10],
            }))
            .unwrap()
        };
        let (plus, minus) = ([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, -1.0]);
        for (prefab, stored, near) in [
            (None, None, minus),
            (None, Some(json!(plus)), plus),
            (Some("fixture.kite"), None, plus),
            (Some("fixture.kite"), Some(json!(minus)), minus),
            (Some("fixture.bare"), None, minus),
            (Some("fixture.gone"), Some(json!(plus)), plus),
            (None, Some(json!([0.0, 0.0, 0.0, 0.0])), plus),
            (None, Some(json!("north")), plus),
        ] {
            let mut original = SceneDocument::new_template("Glide", 16);
            original.entities.insert(
                id,
                crate::document::EntityRecord {
                    id,
                    prefab: prefab.map(Into::into),
                    components: stored
                        .iter()
                        .map(|q| ("fixture.glider".to_owned(), json!({ "heading": q })))
                        .collect(),
                    extra: BTreeMap::new(),
                },
            );
            let want = json!(write_euler_yxz_deg(near, [30.0, 20.0, 10.0]).unwrap());
            assert_eq!(want[3].as_f64().unwrap() > 0.0, near == plus);
            let read = |doc: &SceneDocument| {
                doc.entities[&id].components["fixture.glider"]["heading"].clone()
            };

            let mut doc = original.clone();
            let mut history = UndoStack::new();
            turn("heading")
                .execute(&mut history, &mut doc, &registry, &prefabs, None)
                .unwrap();
            assert_eq!(read(&doc), want, "Studio from {prefab:?} {stored:?}");
            history.undo(&mut doc, &registry, &prefabs).unwrap();
            assert_eq!(doc, original);
            history.redo(&mut doc, &registry, &prefabs).unwrap();
            assert_eq!(read(&doc), want);

            let mut doc = original.clone();
            let mut history = UndoStack::new();
            for dry_run in [true, false] {
                let edits = [turn("heading")];
                SceneTransaction {
                    expected_revision: 0,
                    label: "Turn glider",
                    edits: &edits,
                }
                .run(&mut doc, &mut history, &registry, &prefabs, dry_run)
                .unwrap();
                assert_eq!(doc == original, dry_run);
            }
            assert_eq!(read(&doc), want, "MCP from {prefab:?} {stored:?}");
            history.undo(&mut doc, &registry, &prefabs).unwrap();
            assert_eq!(doc, original);

            for field in ["gust", "altitude"] {
                let refused = turn(field)
                    .execute(&mut history, &mut doc, &registry, &prefabs, None)
                    .unwrap_err();
                assert!(
                    matches!(
                        &refused,
                        SceneSdkError::ValidationFailed { field: f, .. }
                        | SceneSdkError::UnknownField { field: f, .. } if f == field
                    ),
                    "{refused:?}"
                );
                assert_eq!(doc, original);
            }
        }
    }

    /// Both doors share the bus, so both refuse every set and remove of the scene's
    /// creation-only `space` (`metadata::SPACE`) with the same typed detail, as edit 2 of a
    /// transaction (dry run and commit) and as Studio's interactive edit, whatever the stored
    /// space; nothing changes and no history is recorded. Runs in CI under Wasmtime with
    /// `--lib command_bus`.
    #[test]
    fn studio_and_transactions_refuse_every_space_edit() {
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let set = |value: Value| SceneEdit::SetSceneProperty {
            field: "space".into(),
            value,
        };
        let remove = SceneEdit::RemoveSceneProperty {
            field: "space".into(),
        };
        for stored in [None, Some("2d"), Some("3d")] {
            let mut original = SceneDocument::new_template("Space", 16);
            if let Some(space) = stored {
                original.properties.insert("space".into(), json!(space));
            }
            for (edit, got) in [
                (set(json!("2d")), json!("2d")),
                (set(json!("3d")), json!("3d")),
                (set(Value::Null), Value::Null),
                (remove.clone(), Value::Null),
            ] {
                let refused = |error: &SceneSdkError, door: &str| {
                    let SceneSdkError::FieldInvalid(r) = error else {
                        panic!("{door} {edit:?} on {stored:?}: {error:?}");
                    };
                    assert_eq!(
                        (r.component.as_str(), r.field.as_str(), r.index, &r.got),
                        ("scene.properties", "space", None, &got),
                        "{door}"
                    );
                    assert_eq!(
                        serde_json::to_value(r.detail).unwrap(),
                        json!({"code": "scene_space_immutable"}),
                        "{door}"
                    );
                };
                let mut doc = original.clone();
                let mut history = UndoStack::new();
                let edits = [
                    SceneEdit::SetSceneProperty {
                        field: "plugin.scene".into(),
                        value: json!(true),
                    },
                    edit.clone(),
                ];
                for dry_run in [true, false] {
                    let tx = SceneTransaction {
                        expected_revision: 0,
                        label: "Change space",
                        edits: &edits,
                    };
                    match tx.run(&mut doc, &mut history, &registry, &prefabs, dry_run) {
                        Err(TransactionError::InvalidEdit { index: 1, source }) => {
                            refused(&source, "MCP");
                        }
                        other => panic!(
                            "MCP {edit:?} on {stored:?} dry_run {dry_run}: {:?}",
                            other.map(|_| ())
                        ),
                    }
                }
                let error = edit
                    .execute(&mut history, &mut doc, &registry, &prefabs, None)
                    .expect_err("Studio");
                refused(&error, "Studio");
                assert_eq!(doc, original);
                assert_eq!((history.revision(), history.undo_len()), (0, 0));
            }
        }
    }
}

#[cfg(all(test, feature = "sprite-source"))]
#[test]
fn exhausted_or_colliding_scene_counter_keeps_existing_placement_records() {
    let mut doc = SceneDocument::new_template("Legacy", 16);
    let edit = SceneEdit::PlaceSprite {
        position: [100., 64.],
        sprite: crate::sprite_source::SpriteSource {
            source: "pilot.ase".into(),
            ..Default::default()
        },
    };
    let registry = ComponentRegistry::with_engine_defaults();
    let prefabs = PrefabRegistry::default();
    let mut undo = UndoStack::new();
    edit.execute(&mut undo, &mut doc, &registry, &prefabs, None)
        .unwrap();
    doc.next_entity_id = 1;
    assert_eq!(doc.next_placement_id().unwrap().0, 2);
    edit.execute(&mut undo, &mut doc, &registry, &prefabs, None)
        .unwrap();
    assert_eq!(doc.entities.len(), 2);
    doc.next_entity_id = u64::MAX;
    let snapshot = doc.clone();
    assert!(
        edit.execute(&mut undo, &mut doc, &registry, &prefabs, None)
            .is_err()
    );
    assert_eq!(doc, snapshot);
}
