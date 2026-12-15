//! Reversible `EditorCommand` implementations (`PaintTileCommand`, `PlaceEntityCommand`,
//! `MoveEntityCommand`, `SetPropertyCommand`, `DeleteEntityCommand`) and `UndoStack`
//! with continuous drag coalescing (`merge_with`) and strict pre-mutation validation (`S7`).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::IVec2;
use serde_json::{Map, Value, json};

use crate::document::{EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId};
use crate::registry::{ComponentRegistry, SceneSdkError};

/// Reversible scene authoring command managed by `UndoStack`.
pub trait EditorCommand<D = SceneDocument>: Send + Sync {
    /// Short human-readable label displayed in the Undo History panel.
    fn label(&self) -> &str;

    /// Validates and applies this command to `doc`. Must NOT partially mutate `doc` if returning `Err`.
    fn apply(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError>;

    /// Reverts the exact changes made by `apply`.
    fn undo(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError>;

    /// Attempts to coalesce a consecutive command (such as mouse brush drags or slider scrubs)
    /// into `self` so `Ctrl+Z` undoes the entire drag gesture in one step (`EDITOR_DESIGN.md` `S7`).
    fn merge_with(&mut self, _next: &mut dyn Any) -> bool {
        false
    }

    /// Downcast helper for `merge_with`.
    fn as_any_mut(&mut self) -> &mut dyn Any;

    /// The paths in the document this command changed, once applied ([`crate::history_path`]).
    /// The default, the empty path, is the whole document: always safe, as it overlaps every
    /// other path, so a command only narrows it when it knows exactly what it changed.
    fn touched(&self) -> Vec<String> {
        vec![String::new()]
    }
}

/// Whether `path` is written as a layer's tileset must be: a `.png`, `/`-separated and relative
/// (no leading `/`, no `\\` or `:`), as Studio and MCP both write it. Whether it stays inside
/// the project is the host's check (`project_path::resolve_rel`), which knows the scene's folder.
///
/// # Errors
/// What is wrong with `path`, in words for the person or agent who wrote it.
pub fn check_tileset_path(path: &str) -> Result<(), String> {
    if path.is_empty()
        || !path.to_ascii_lowercase().ends_with(".png")
        || path.starts_with('/')
        || path.contains(['\\', ':'])
        || path.trim() != path
    {
        return Err(format!(
            "`{path}`: use a PNG path relative to the scene, `/`-separated (null clears the tileset)"
        ));
    }
    Ok(())
}

/// Change the PNG reference of a visual layer as a single reusable undo operation.
pub struct SetTilesetCommand {
    layer: String,
    path: Option<String>,
}

impl SetTilesetCommand {
    pub fn new(layer: impl Into<String>, path: Option<String>) -> Self {
        Self {
            layer: layer.into(),
            path,
        }
    }
    fn swap(&mut self, doc: &mut SceneDocument) -> Result<(), SceneSdkError> {
        let layer = doc
            .layer_mut(&self.layer)
            .ok_or_else(|| SceneSdkError::UnknownLayer(self.layer.clone()))?;
        if layer.kind == crate::SceneLayerKind::IntGrid {
            return Err(SceneSdkError::ValidationFailed {
                component: self.layer.clone(),
                field: "tileset_rel_path".into(),
                reason: "select a visual tile layer".into(),
            });
        }
        std::mem::swap(&mut layer.tileset_rel_path, &mut self.path);
        Ok(())
    }
}
impl EditorCommand for SetTilesetCommand {
    fn label(&self) -> &str {
        "Set layer tileset"
    }
    fn touched(&self) -> Vec<String> {
        vec![crate::history_path::path(&[
            "tile_layers",
            &self.layer,
            "tileset",
        ])]
    }
    /// Checks the new path's spelling ([`check_tileset_path`]) first. Undo puts back whatever
    /// the layer held, unchecked, so an older spelling a map already had is restored as it was.
    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if let Some(path) = &self.path {
            check_tileset_path(path).map_err(|reason| SceneSdkError::ValidationFailed {
                component: self.layer.clone(),
                field: "tileset_rel_path".into(),
                reason,
            })?;
        }
        self.swap(doc)
    }
    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        self.swap(doc)
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------- 1. PaintTileCommand ----------------

/// Paints one or more tiles on a named `TileLayerDoc`, coalescing consecutive brush strokes
/// with the same `stroke_group` (`Some(id)`) into a single undo entry.
#[derive(Debug, Clone)]
pub struct PaintTileCommand {
    layer_name: String,
    #[cfg(feature = "terrain")]
    terrain_required: bool,
    stroke_group: Option<u64>,
    edits: Vec<(IVec2, i32)>,
    previous: BTreeMap<(i32, i32), i32>,
    label_text: String,
    /// Painted through a terrain source, which also repaints its display layers.
    #[cfg(feature = "terrain")]
    painted_terrain: bool,
}

impl PaintTileCommand {
    /// Paints a single tile `(coord, tile_id)` on `layer_name`. Pass `stroke_group = Some(id)` while the mouse button is held to coalesce drags.
    pub fn single(
        layer_name: impl Into<String>,
        coord: IVec2,
        tile_id: i32,
        stroke_group: Option<u64>,
    ) -> Self {
        Self::batch(layer_name, vec![(coord, tile_id)], stroke_group)
    }

    #[cfg(feature = "terrain")]
    pub fn terrain(name: String, cell: [i32; 2], terrain: u16, stroke: Option<u64>) -> Self {
        let mut cmd = Self::single(name, cell.into(), i32::from(terrain), stroke);
        cmd.terrain_required = true;
        cmd
    }

    /// Paints multiple tiles in one atomic command.
    pub fn batch(
        layer_name: impl Into<String>,
        edits: Vec<(IVec2, i32)>,
        stroke_group: Option<u64>,
    ) -> Self {
        let layer_name = layer_name.into();
        let label_text = format!("Paint Tiles ({layer_name})");
        Self {
            layer_name,
            #[cfg(feature = "terrain")]
            terrain_required: false,
            stroke_group,
            edits,
            previous: BTreeMap::new(),
            label_text,
            #[cfg(feature = "terrain")]
            painted_terrain: false,
        }
    }
}

impl EditorCommand for PaintTileCommand {
    fn label(&self) -> &str {
        &self.label_text
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        #[cfg(feature = "terrain")]
        {
            if let Some(previous) = crate::terrain::paint(doc, &self.layer_name, &self.edits)? {
                for (p, id) in previous {
                    self.previous.entry(p).or_insert(id);
                }
                self.painted_terrain = true;
                return Ok(());
            }
            if self.terrain_required {
                return Err(crate::terrain::error(format!(
                    "{} is not a bound terrain source",
                    self.layer_name
                )));
            }
        }
        let layer = doc
            .layer_mut(&self.layer_name)
            .ok_or_else(|| SceneSdkError::UnknownLayer(self.layer_name.clone()))?;

        // Every cell's chunk is checked first, so a refused batch changes nothing.
        for &(coord, _) in &self.edits {
            layer.check_chunk_at(coord)?;
        }
        for &(coord, new_tile) in &self.edits {
            let prev = layer.set_tile(coord, new_tile)?;
            self.previous.entry((coord.x, coord.y)).or_insert(prev);
        }
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        #[cfg(feature = "terrain")]
        if crate::terrain::is_source(doc, &self.layer_name) {
            let edits: Vec<_> = self
                .previous
                .iter()
                .map(|(&(x, y), &v)| (IVec2::new(x, y), v))
                .collect();
            crate::terrain::paint(doc, &self.layer_name, &edits)?;
            return Ok(());
        }
        let layer = doc
            .layer_mut(&self.layer_name)
            .ok_or_else(|| SceneSdkError::UnknownLayer(self.layer_name.clone()))?;

        for &(x, y) in self.previous.keys() {
            layer.check_chunk_at(IVec2::new(x, y))?;
        }
        for (&(x, y), &orig_tile) in &self.previous {
            layer.set_tile(IVec2::new(x, y), orig_tile)?;
        }
        Ok(())
    }

    /// Each painted cell, or the layer's cells when there are more than
    /// [`crate::history_path::MAX_LISTED_CELLS`]. A terrain paint also repaints display layers,
    /// so it touches the whole document.
    fn touched(&self) -> Vec<String> {
        #[cfg(feature = "terrain")]
        if self.painted_terrain {
            return vec![String::new()];
        }
        crate::history_path::cells(&self.layer_name, self.previous.keys().copied())
    }

    fn merge_with(&mut self, next: &mut dyn Any) -> bool {
        let Some(other) = next.downcast_mut::<PaintTileCommand>() else {
            return false;
        };
        if self.stroke_group.is_some()
            && self.stroke_group == other.stroke_group
            && self.layer_name == other.layer_name
        {
            for (&k, &orig) in &other.previous {
                self.previous.entry(k).or_insert(orig);
            }
            self.edits.extend(other.edits.iter().copied());
            #[cfg(feature = "terrain")]
            {
                self.painted_terrain |= other.painted_terrain;
            }
            true
        } else {
            false
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Flood fill reaches this many tiles before its start, along each axis. With
/// [`FLOOD_FILL_AHEAD`] it bounds one fill to a 32 × 32 window, so a fill on an open map ends.
pub const FLOOD_FILL_BEHIND: i32 = 15;
/// Flood fill reaches this many tiles past its start, along each axis.
pub const FLOOD_FILL_AHEAD: i32 = 16;

/// The cells a flood fill from `start` paints on `layer`: those 4-connected to it that hold the
/// start's tile, inside the [`FLOOD_FILL_BEHIND`]/[`FLOOD_FILL_AHEAD`] window (clipped at the
/// edge of tile space), in breadth-first order. Empty when the start already holds `tile`.
#[must_use]
pub fn flood_fill_cells(layer: &crate::TileLayerDoc, start: IVec2, tile: i32) -> Vec<IVec2> {
    let target = layer.get_tile(start);
    if target == tile {
        return Vec::new();
    }
    let min = start.saturating_sub(IVec2::splat(FLOOD_FILL_BEHIND));
    let max = start.saturating_add(IVec2::splat(FLOOD_FILL_AHEAD));
    let mut visited = std::collections::HashSet::from([start]);
    let mut queue = std::collections::VecDeque::from([start]);
    let mut cells = Vec::new();
    while let Some(c) = queue.pop_front() {
        if layer.get_tile(c) != target {
            continue;
        }
        cells.push(c);
        for delta in [IVec2::X, IVec2::NEG_X, IVec2::Y, IVec2::NEG_Y] {
            let Some(n) = c.checked_add(delta) else {
                continue;
            };
            if n.cmpge(min).all() && n.cmple(max).all() && visited.insert(n) {
                queue.push_back(n);
            }
        }
    }
    cells
}

/// Flood-fills from one cell as one undo entry ([`flood_fill_cells`]). The cells are found when
/// it is first applied, against the document it is applied to; redo paints those same cells.
pub struct FloodFillCommand {
    layer_name: String,
    start: IVec2,
    tile: i32,
    label_text: String,
    paint: Option<PaintTileCommand>,
}

impl FloodFillCommand {
    pub fn new(layer_name: impl Into<String>, start: IVec2, tile: i32) -> Self {
        let layer_name = layer_name.into();
        let label_text = format!("Fill Tiles ({layer_name})");
        Self {
            layer_name,
            start,
            tile,
            label_text,
            paint: None,
        }
    }

    /// How many cells the fill painted, once applied.
    #[must_use]
    pub fn painted(&self) -> usize {
        self.paint.as_ref().map_or(0, |p| p.edits.len())
    }
}

impl EditorCommand for FloodFillCommand {
    fn label(&self) -> &str {
        &self.label_text
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if self.paint.is_none() {
            let layer = doc
                .layer(&self.layer_name)
                .ok_or_else(|| SceneSdkError::UnknownLayer(self.layer_name.clone()))?;
            let cells = flood_fill_cells(layer, self.start, self.tile)
                .into_iter()
                .map(|c| (c, self.tile))
                .collect();
            self.paint = Some(PaintTileCommand::batch(
                self.layer_name.clone(),
                cells,
                None,
            ));
        }
        self.paint
            .as_mut()
            .expect("set above")
            .apply(doc, registry, prefabs)
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        match &mut self.paint {
            Some(paint) => paint.undo(doc, registry, prefabs),
            None => Ok(()),
        }
    }

    fn touched(&self) -> Vec<String> {
        self.paint
            .as_ref()
            .map_or_else(Vec::new, EditorCommand::touched)
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------- 2. PlaceEntityCommand ----------------

/// Places a new entity (from a prefab or standalone component map) at `position_xy`
/// with a stable `SceneEntityId` preserved across Undo and Redo.
#[derive(Debug, Clone)]
pub struct PlaceEntityCommand {
    prefab_id: Option<String>,
    position_xy: [f32; 2],
    initial_overrides: BTreeMap<String, Value>,
    assigned_id: Option<SceneEntityId>,
    label_text: String,
}

impl PlaceEntityCommand {
    /// Places an instance of `prefab_id` at `position_xy` with optional initial component overrides.
    pub fn from_prefab_with_overrides(
        prefab_id: impl Into<String>,
        position_xy: [f32; 2],
        initial_overrides: BTreeMap<String, Value>,
    ) -> Self {
        let pid = prefab_id.into();
        let label_text = format!("Place Prefab ({pid})");
        Self {
            prefab_id: Some(pid),
            position_xy,
            initial_overrides,
            assigned_id: None,
            label_text,
        }
    }

    /// Places an instance of `prefab_id` at `position_xy`.
    pub fn from_prefab(prefab_id: impl Into<String>, position_xy: [f32; 2]) -> Self {
        Self::from_prefab_with_overrides(prefab_id, position_xy, BTreeMap::new())
    }

    /// Places a standalone entity with explicit initial components at `position_xy`.
    pub fn custom(
        label: impl Into<String>,
        position_xy: [f32; 2],
        components: BTreeMap<String, Value>,
    ) -> Self {
        Self {
            prefab_id: None,
            position_xy,
            initial_overrides: components,
            assigned_id: None,
            label_text: label.into(),
        }
    }

    /// Returns the `SceneEntityId` assigned when this command executed.
    pub fn entity_id(&self) -> Option<SceneEntityId> {
        self.assigned_id
    }
}

impl EditorCommand for PlaceEntityCommand {
    fn label(&self) -> &str {
        &self.label_text
    }

    fn touched(&self) -> Vec<String> {
        self.assigned_id.map_or_else(
            || vec![String::new()],
            |id| vec![crate::history_path::entity(id)],
        )
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if let Some(pid) = &self.prefab_id
            && prefabs.get(pid).is_none()
        {
            return Err(SceneSdkError::UnknownPrefab(pid.clone()));
        }

        if !self.position_xy.into_iter().all(f32::is_finite) {
            return Err(SceneSdkError::Io(
                "placement needs finite map coordinates".into(),
            ));
        }
        let mut comps = self.initial_overrides.clone();
        let tf_entry = comps
            .entry("engine.transform".to_owned())
            .or_insert_with(|| json!({}));
        if let Some(obj) = tf_entry.as_object_mut() {
            obj.insert(
                "xy".to_owned(),
                json!([self.position_xy[0], self.position_xy[1]]),
            );
        }

        // Validate every override against ComponentRegistry BEFORE mutating SceneDocument!
        for (cid, cval) in &comps {
            let desc = registry
                .get(cid)
                .ok_or_else(|| SceneSdkError::UnknownComponent(cid.clone()))?;
            desc.validate_object(cval)?;
        }

        let id = match self.assigned_id {
            Some(existing) => existing,
            None => {
                let fresh = doc.next_placement_id()?;
                doc.next_entity_id = fresh.0 + 1;
                self.assigned_id = Some(fresh);
                fresh
            }
        };

        if doc.entities.contains_key(&id) {
            return Err(SceneSdkError::Io(format!(
                "scene entity {} already exists",
                id.0
            )));
        }
        doc.entities.insert(
            id,
            EntityRecord {
                extra: Default::default(),
                id,
                prefab: self.prefab_id.clone(),
                components: comps,
            },
        );
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if let Some(id) = self.assigned_id {
            doc.entities.remove(&id);
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------- 3. SetPropertyCommand ----------------

/// Edits a single `(component_id, field_name)` property on `entity_id`, validating against
/// `ComponentRegistry` BEFORE mutating and coalescing slider scrubs with matching `drag_group`.
#[derive(Debug, Clone)]
pub struct SetPropertyCommand {
    entity_id: SceneEntityId,
    component_id: String,
    field_name: String,
    new_value: Value,
    previous_override: Option<Value>,
    had_component_entry: bool,
    drag_group: Option<u64>,
    label_text: String,
}

impl SetPropertyCommand {
    /// Constructs a validated property edit command.
    pub fn new(
        entity_id: SceneEntityId,
        component_id: impl Into<String>,
        field_name: impl Into<String>,
        new_value: Value,
        drag_group: Option<u64>,
    ) -> Self {
        let component_id = component_id.into();
        let field_name = field_name.into();
        let label_text = format!("Edit {component_id}.{field_name}");
        Self {
            entity_id,
            component_id,
            field_name,
            new_value,
            previous_override: None,
            had_component_entry: false,
            drag_group,
            label_text,
        }
    }
}

impl EditorCommand for SetPropertyCommand {
    fn label(&self) -> &str {
        &self.label_text
    }

    /// The field, or the whole component when this set created the component's entry (its
    /// undo removes the entry, with any field set on it since).
    fn touched(&self) -> Vec<String> {
        if self.had_component_entry {
            vec![crate::history_path::field(
                self.entity_id,
                &self.component_id,
                &self.field_name,
            )]
        } else {
            vec![crate::history_path::component(
                self.entity_id,
                &self.component_id,
            )]
        }
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        // 1. Validate component, field, and value constraints FIRST (atomic no-op on error!).
        registry.validate_property(&self.component_id, &self.field_name, &self.new_value)?;

        // 2. Verify target entity exists BEFORE mutating.
        let rec = doc
            .entities
            .get_mut(&self.entity_id)
            .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;

        self.had_component_entry = rec.components.contains_key(&self.component_id);
        let comp_obj = rec
            .components
            .entry(self.component_id.clone())
            .or_insert_with(|| Value::Object(Map::new()));

        let Some(map) = comp_obj.as_object_mut() else {
            return Err(SceneSdkError::ValidationFailed {
                component: self.component_id.clone(),
                field: self.field_name.clone(),
                reason: "stored component override is not a JSON object".into(),
            });
        };

        self.previous_override = map.insert(self.field_name.clone(), self.new_value.clone());
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let rec = doc
            .entities
            .get_mut(&self.entity_id)
            .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;

        if !self.had_component_entry {
            rec.components.remove(&self.component_id);
        } else if let Some(comp_obj) = rec.components.get_mut(&self.component_id)
            && let Some(map) = comp_obj.as_object_mut()
        {
            match &self.previous_override {
                Some(prev) => {
                    map.insert(self.field_name.clone(), prev.clone());
                }
                None => {
                    map.remove(&self.field_name);
                }
            }
        }
        Ok(())
    }

    fn merge_with(&mut self, next: &mut dyn Any) -> bool {
        let Some(other) = next.downcast_mut::<SetPropertyCommand>() else {
            return false;
        };
        if self.drag_group.is_some()
            && self.drag_group == other.drag_group
            && self.entity_id == other.entity_id
            && self.component_id == other.component_id
            && self.field_name == other.field_name
        {
            self.new_value = other.new_value.clone();
            true
        } else {
            false
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------- 4. DeleteEntityCommand ----------------

/// Deletes an entity from `SceneDocument`, capturing its complete `EntityRecord` so Undo restores it verbatim.
#[derive(Debug, Clone)]
pub struct DeleteEntityCommand {
    entity_id: SceneEntityId,
    removed_record: Option<EntityRecord>,
}

impl DeleteEntityCommand {
    /// Creates a command deleting `entity_id`.
    pub const fn new(entity_id: SceneEntityId) -> Self {
        Self {
            entity_id,
            removed_record: None,
        }
    }
}

impl EditorCommand for DeleteEntityCommand {
    fn label(&self) -> &str {
        "Delete Entity"
    }

    fn touched(&self) -> Vec<String> {
        vec![crate::history_path::entity(self.entity_id)]
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let rec = doc
            .entities
            .remove(&self.entity_id)
            .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;
        self.removed_record = Some(rec);
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if let Some(rec) = &self.removed_record {
            doc.entities.insert(self.entity_id, rec.clone());
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------- 5. RemoveComponentCommand ----------------

/// Removes an attached component override from an entity, restoring its exact JSON on Undo.
#[derive(Debug, Clone)]
pub struct RemoveComponentCommand {
    entity_id: SceneEntityId,
    component_id: String,
    removed_value: Option<Value>,
    label_text: String,
}

impl RemoveComponentCommand {
    /// Creates a command removing `component_id` from `entity_id`.
    pub fn new(entity_id: SceneEntityId, component_id: impl Into<String>) -> Self {
        let component_id = component_id.into();
        let label_text = format!("Remove {component_id}");
        Self {
            entity_id,
            component_id,
            removed_value: None,
            label_text,
        }
    }
}

impl EditorCommand for RemoveComponentCommand {
    fn label(&self) -> &str {
        &self.label_text
    }

    fn touched(&self) -> Vec<String> {
        vec![crate::history_path::component(
            self.entity_id,
            &self.component_id,
        )]
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if registry.get(&self.component_id).is_none() {
            return Err(SceneSdkError::UnknownComponent(self.component_id.clone()));
        }
        let rec = doc
            .entities
            .get_mut(&self.entity_id)
            .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;
        let prev = rec.components.remove(&self.component_id).ok_or_else(|| {
            SceneSdkError::ValidationFailed {
                component: self.component_id.clone(),
                field: String::new(),
                reason: format!(
                    "entity {} does not have component {}",
                    self.entity_id.0, self.component_id
                ),
            }
        })?;
        self.removed_value = Some(prev);
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if let Some(prev) = &self.removed_value {
            let rec = doc
                .entities
                .get_mut(&self.entity_id)
                .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;
            rec.components
                .insert(self.component_id.clone(), prev.clone());
        }
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Replaces the whole map with its crash-recovery copy as one entry on the ordinary
/// [`UndoStack`]: undo puts back the map as it was, with the history before it still reachable,
/// and redo installs the copy again. Each step advances the revision, as every edit does.
/// Studio's Recover Crash Autosave and MCP's `scene_recover` both commit this, with the copy
/// read by `document::recover_map`.
pub struct RecoverMapCommand {
    /// The map to swap in: the recovered copy until applied, then the map it replaced.
    other: SceneDocument,
}

impl RecoverMapCommand {
    /// The history entry's label.
    pub const LABEL: &'static str = "Recover crash autosave";

    /// Recovery of `recovered`, the map's copy as read back.
    pub fn new(recovered: SceneDocument) -> Self {
        Self { other: recovered }
    }
}

impl EditorCommand for RecoverMapCommand {
    fn label(&self) -> &str {
        Self::LABEL
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        std::mem::swap(doc, &mut self.other);
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        std::mem::swap(doc, &mut self.other);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------- UndoStack ----------------

/// One history entry: a command with its session-wide ID and who made it (ADR-0014 (g)).
struct Entry<D> {
    id: u64,
    actor: Option<Arc<str>>,
    command: Box<dyn EditorCommand<D>>,
}

/// A history entry as read: its ID, actor, label and the paths it touched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryEntry<'a> {
    /// Session-wide and never reused: unique across every history in this process.
    pub id: u64,
    /// Who made it, when the history was told ([`UndoStack::set_actor`]).
    pub actor: Option<&'a str>,
    pub label: &'a str,
    /// [`EditorCommand::touched`].
    pub touched: Vec<String>,
}

// The next entry ID in this process. One process hosts one session, so IDs are session-wide.
static NEXT_ENTRY_ID: AtomicU64 = AtomicU64::new(1);

/// Takes the next ID from `counter`, refusing to wrap.
fn take_entry_id(counter: &AtomicU64) -> Result<u64, SceneSdkError> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| SceneSdkError::Io("History entry IDs exhausted".into()))
}

/// Bounded undo/redo command history tracking save-dirty state (`EDITOR_DESIGN.md` `S7`).
pub struct UndoStack<D = SceneDocument> {
    done: Vec<Entry<D>>,
    redone: Vec<Entry<D>>,
    saved_depth: Option<usize>,
    revision: u64,
    actor: Option<Arc<str>>,
}

// Studio uses Default for a new unsaved document and new() for an already-saved baseline.
impl<D> Default for UndoStack<D> {
    fn default() -> Self {
        Self {
            saved_depth: None,
            ..Self::new()
        }
    }
}

impl<D> UndoStack<D> {
    /// Creates a clean `UndoStack` marked as saved at depth `0`.
    pub fn new() -> Self {
        Self {
            done: Vec::new(),
            redone: Vec::new(),
            saved_depth: Some(0),
            revision: 0,
            actor: None,
        }
    }

    /// Names who makes the entries recorded from now on.
    pub fn set_actor(&mut self, actor: &str) {
        self.actor = Some(Arc::from(actor));
    }

    /// Validates and executes `command`. If `apply` returns `Err`, neither `doc` nor `UndoStack`
    /// (nor the redo branch!) is modified.
    pub fn execute<C: EditorCommand<D> + 'static>(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        command: C,
    ) -> Result<(), SceneSdkError> {
        self.execute_boxed(doc, registry, prefabs, Box::new(command))
    }

    pub(crate) fn execute_boxed(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        mut command: Box<dyn EditorCommand<D>>,
    ) -> Result<(), SceneSdkError> {
        let revision = self.next_revision()?;
        let id = take_entry_id(&NEXT_ENTRY_ID)?;
        command.apply(doc, registry, prefabs)?;
        self.record_applied(command, revision, id);
        Ok(())
    }

    /// An ID for an entry about to be recorded with [`Self::record_applied`]. Taken before the
    /// change is made, so recording cannot fail after it.
    pub(crate) fn take_entry_id() -> Result<u64, SceneSdkError> {
        take_entry_id(&NEXT_ENTRY_ID)
    }

    pub(crate) fn next_revision(&self) -> Result<u64, SceneSdkError> {
        self.revision
            .checked_add(1)
            .ok_or_else(|| SceneSdkError::Io("Scene revision exhausted".into()))
    }

    /// Increases on edits (including merged drags), undo and redo.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Records an applied `command` as entry `id`, or merges it into the newest entry (a drag),
    /// which keeps that entry's ID.
    pub(crate) fn record_applied(
        &mut self,
        mut command: Box<dyn EditorCommand<D>>,
        revision: u64,
        id: u64,
    ) {
        self.revision = revision;
        // A savepoint on the discarded redo branch cannot be reached from this new history.
        if self
            .saved_depth
            .is_some_and(|depth| depth > self.done.len())
        {
            self.saved_depth = None;
        }
        self.redone.clear();

        // A drag only merges into an entry the same actor made (ADR-0014 (g)).
        let merged = match self.done.last_mut() {
            Some(top) if top.actor == self.actor => top.command.merge_with(command.as_any_mut()),
            _ => false,
        };

        if !merged {
            self.done.push(Entry {
                id,
                actor: self.actor.clone(),
                command,
            });
        } else if self.saved_depth == Some(self.done.len()) {
            // Merging mutated the top entry past the saved state!
            self.saved_depth = None;
        }
    }

    /// Undoes the most recent command (`Ctrl+Z`), returning its label if one existed.
    pub fn undo(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Option<String>, SceneSdkError> {
        let revision = self.next_revision()?;
        let Some(mut entry) = self.done.pop() else {
            return Ok(None);
        };
        let label = entry.command.label().to_owned();
        if let Err(error) = entry.command.undo(doc, registry, prefabs) {
            self.done.push(entry);
            return Err(error);
        }
        self.redone.push(entry);
        self.revision = revision;
        Ok(Some(label))
    }

    /// Redoes the most recently undone command (`Ctrl+Y`), returning its label if one existed.
    pub fn redo(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Option<String>, SceneSdkError> {
        let revision = self.next_revision()?;
        let Some(mut entry) = self.redone.pop() else {
            return Ok(None);
        };
        let label = entry.command.label().to_owned();
        if let Err(error) = entry.command.apply(doc, registry, prefabs) {
            self.redone.push(entry);
            return Err(error);
        }
        self.done.push(entry);
        self.revision = revision;
        Ok(Some(label))
    }

    /// Marks the current undo stack position as cleanly saved (`Ctrl+S`).
    pub fn mark_saved(&mut self) {
        self.saved_depth = Some(self.done.len());
    }

    /// Returns `true` when unsaved edits exist relative to the last `mark_saved()` call.
    pub fn is_dirty(&self) -> bool {
        self.saved_depth != Some(self.done.len())
    }

    /// Number of commands available to undo.
    pub fn undo_len(&self) -> usize {
        self.done.len()
    }

    /// Number of commands available to redo.
    pub fn redo_len(&self) -> usize {
        self.redone.len()
    }

    /// Ordered list of undo history labels (oldest to newest) for the Undo History panel.
    pub fn history_labels(&self) -> Vec<&str> {
        self.done.iter().map(|e| e.command.label()).collect()
    }

    /// The ID of the entry Undo would undo next, without reading its touched paths.
    pub fn next_undo_id(&self) -> Option<u64> {
        self.done.last().map(|e| e.id)
    }

    /// The ID of the entry Redo would redo next.
    pub fn next_redo_id(&self) -> Option<u64> {
        self.redone.last().map(|e| e.id)
    }

    /// The entries Undo can reach, oldest first (the next to undo is last). Each entry's
    /// touched paths are worked out as it is read: read from the back to read only the newest.
    pub fn entries(&self) -> impl DoubleEndedIterator<Item = HistoryEntry<'_>> + ExactSizeIterator {
        self.done.iter().map(Entry::read)
    }

    /// The entries Redo can reach, the next to redo last.
    pub fn redo_entries(
        &self,
    ) -> impl DoubleEndedIterator<Item = HistoryEntry<'_>> + ExactSizeIterator {
        self.redone.iter().map(Entry::read)
    }
}

impl<D> Entry<D> {
    fn read(&self) -> HistoryEntry<'_> {
        HistoryEntry {
            id: self.id,
            actor: self.actor.as_deref(),
            label: self.command.label(),
            touched: self.command.touched(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_ids_never_wrap() {
        let counter = AtomicU64::new(u64::MAX - 1);
        assert_eq!(take_entry_id(&counter).unwrap(), u64::MAX - 1);
        assert!(
            take_entry_id(&counter).is_err(),
            "u64::MAX is never handed out"
        );
        assert!(take_entry_id(&counter).is_err());
    }

    /// Entries keep their ID and actor through undo and redo, a drag merged into an entry keeps
    /// its ID and adds its cells, and a new entry gets a new ID.
    #[test]
    fn entries_keep_their_id_actor_and_touched_paths() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Entries", 32);
        let mut history = UndoStack::new();
        history.set_actor("stdio:agent");
        let paint = |x, stroke| PaintTileCommand::single("Ground", IVec2::new(x, 0), 3, stroke);
        history
            .execute(&mut doc, &registry, &prefabs, paint(1, Some(9)))
            .unwrap();
        history
            .execute(&mut doc, &registry, &prefabs, paint(2, Some(9)))
            .unwrap();
        // Owned, so the history can change afterwards.
        let read = |e: HistoryEntry<'_>| (e.id, e.actor.map(str::to_owned), e.touched);
        assert_eq!(history.entries().len(), 1, "the drag is one entry");
        let first = read(history.entries().next().unwrap());
        assert_eq!(first.1.as_deref(), Some("stdio:agent"));
        assert_eq!(
            first.2,
            [
                "/tile_layers/Ground/cells/1,0",
                "/tile_layers/Ground/cells/2,0"
            ]
        );
        history.set_actor("studio");
        history
            .execute(&mut doc, &registry, &prefabs, paint(3, Some(9)))
            .unwrap();
        assert_eq!(
            history.entries().len(),
            2,
            "another actor's stroke is not merged into the agent's entry"
        );
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        history
            .execute(&mut doc, &registry, &prefabs, paint(5, None))
            .unwrap();
        let second = history.entries().last().unwrap().id;
        assert!(second > first.0);
        assert_eq!(history.entries().last().unwrap().actor, Some("studio"));
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(history.redo_entries().last().unwrap().id, second);
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(history.entries().last().unwrap().id, second);
        assert_eq!(read(history.entries().next().unwrap()), first);
    }

    /// A set that creates the component's entry touches the whole component (its undo removes
    /// the entry); a set on an entry already there touches only its field.
    #[test]
    fn a_set_that_creates_its_component_touches_the_component() {
        let registry = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Touched", 32);
        let mut history = UndoStack::new();
        let mut place = PlaceEntityCommand::custom("Rock", [1.0, 2.0], BTreeMap::new());
        place.apply(&mut doc, &registry, &prefabs).unwrap();
        let id = place.entity_id().unwrap();
        let set =
            |value: &str| SetPropertyCommand::new(id, "engine.name", "value", json!(value), None);
        history
            .execute(&mut doc, &registry, &prefabs, set("Boulder"))
            .unwrap();
        history
            .execute(&mut doc, &registry, &prefabs, set("Pebble"))
            .unwrap();
        let touched: Vec<_> = history.entries().map(|e| e.touched).collect();
        assert_eq!(
            touched,
            [
                vec![crate::history_path::component(id, "engine.name")],
                vec![crate::history_path::field(id, "engine.name", "value")]
            ]
        );
    }

    /// A new tileset path is checked; undo puts back an older spelling a map already held.
    #[test]
    fn set_tileset_checks_the_new_path_and_undo_restores_the_old_one() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Tilesets", 32);
        doc.tile_layers[0].tileset_rel_path = Some("tiles\\old.png".into());
        let mut history = UndoStack::new();
        for bad in [
            "tiles\\new.png",
            "/tiles/new.png",
            "new.jpg",
            "",
            " new.png",
        ] {
            assert!(
                history
                    .execute(
                        &mut doc,
                        &registry,
                        &prefabs,
                        SetTilesetCommand::new("Ground", Some(bad.into()))
                    )
                    .is_err(),
                "{bad}"
            );
        }
        history
            .execute(
                &mut doc,
                &registry,
                &prefabs,
                SetTilesetCommand::new("Ground", Some("../tiles/new.png".into())),
            )
            .unwrap();
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(
            doc.tile_layers[0].tileset_rel_path.as_deref(),
            Some("tiles\\old.png")
        );
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(
            doc.tile_layers[0].tileset_rel_path.as_deref(),
            Some("../tiles/new.png")
        );
    }

    #[test]
    fn failed_undo_and_redo_preserve_the_command_for_retry() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Layer changes", 32);
        let mut history = UndoStack::new();
        let paint = PaintTileCommand::single("Ground", IVec2::ZERO, 7, None);
        history
            .execute(&mut doc, &registry, &prefabs, paint)
            .unwrap();

        // A paint command cannot run while its target layer is unavailable.
        doc.tile_layers[0].name = "Renamed".into();
        assert!(history.undo(&mut doc, &registry, &prefabs).is_err());
        assert_eq!((history.undo_len(), history.redo_len()), (1, 0));
        assert!(history.is_dirty());
        assert_eq!(doc.tile_layers[0].get_tile(IVec2::ZERO), 7);

        doc.tile_layers[0].name = "Ground".into();
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        doc.tile_layers[0].name = "Renamed".into();
        assert!(history.redo(&mut doc, &registry, &prefabs).is_err());
        assert_eq!((history.undo_len(), history.redo_len()), (0, 1));
        assert!(!history.is_dirty());
        assert_eq!(doc.tile_layers[0].get_tile(IVec2::ZERO), 0);

        doc.tile_layers[0].name = "Ground".into();
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc.tile_layers[0].get_tile(IVec2::ZERO), 7);
        assert!(history.is_dirty());
    }

    #[test]
    fn new_edit_after_undo_invalidates_only_a_discarded_savepoint() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Undo branches", 32);
        let mut history = UndoStack::new();
        let paint = |layer, tile| PaintTileCommand::single(layer, IVec2::ZERO, tile, None);

        history
            .execute(&mut doc, &registry, &prefabs, paint("Ground", 1))
            .unwrap();
        history.mark_saved();
        let saved = doc.clone();
        history.undo(&mut doc, &registry, &prefabs).unwrap();

        // A rejected edit leaves the original saved revision reachable by redo.
        assert!(
            history
                .execute(&mut doc, &registry, &prefabs, paint("Missing", 2))
                .is_err()
        );
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert_eq!(doc, saved);
        assert!(!history.is_dirty());

        history.undo(&mut doc, &registry, &prefabs).unwrap();
        history
            .execute(&mut doc, &registry, &prefabs, paint("Ground", 2))
            .unwrap();
        assert_eq!(history.redo_len(), 0);
        assert_ne!(doc, saved);
        assert!(history.is_dirty());
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert!(history.is_dirty());
    }
}
