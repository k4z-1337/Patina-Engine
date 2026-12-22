//! Reversible `EditorCommand` implementations (`PaintTileCommand`, `PlaceEntityCommand`,
//! `MoveEntityCommand`, `SetPropertyCommand`, `DeleteEntityCommand`) and `UndoStack`
//! with continuous drag coalescing (`merge_with`) and strict pre-mutation validation (`S7`).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::IVec2;
use serde_json::{Map, Value, json};

use crate::coords::{Coords, TRANSFORM, position_fields};
use crate::document::{EntityRecord, PrefabRegistry, SceneDocument, SceneEntityId, Space};
use crate::history_path::PathSet;
use crate::registry::{ComponentRegistry, FieldDetail, FieldRefusal, SceneSdkError};
use crate::rules::{self, BrokenComponent, RuleFault};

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

    /// The rules between fields that the components this command changed break in `doc`
    /// ([`crate::rules`]): asked of a document it is applied to, and of one it is not. An edit
    /// that breaks one is refused. A command that changes no component has none, and one that
    /// brings back a whole document says nothing of what that document holds.
    fn rule_faults(
        &self,
        _doc: &D,
        _registry: &ComponentRegistry,
        _prefabs: &PrefabRegistry,
    ) -> Vec<RuleFault> {
        Vec::new()
    }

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

/// The op name the refusals of a placement's own arguments carry as their `component`; their
/// `field` is `position`.
pub const SPAWN_OP: &str = "entity.spawn";

/// Places a new entity (from a prefab or standalone component map) at a position of the
/// scene's space ([`Coords`]) with a stable `SceneEntityId` preserved across Undo and Redo.
#[derive(Debug, Clone)]
pub struct PlaceEntityCommand {
    prefab_id: Option<String>,
    position: Coords,
    initial_overrides: BTreeMap<String, Value>,
    assigned_id: Option<SceneEntityId>,
    label_text: String,
    /// One of several edits, whose rules between fields are judged once all are applied.
    in_batch: bool,
}

impl PlaceEntityCommand {
    /// Leaves the rules between fields of `command`, when it places an entity, to the batch it
    /// is part of: a later edit of the batch may complete the entity.
    pub(crate) fn judge_with_batch(command: &mut dyn EditorCommand) {
        if let Some(place) = command.as_any_mut().downcast_mut::<Self>() {
            place.in_batch = true;
        }
    }

    /// Places an instance of `prefab_id` at `position` with optional initial component overrides.
    pub fn from_prefab_with_overrides(
        prefab_id: impl Into<String>,
        position: impl Into<Coords>,
        initial_overrides: BTreeMap<String, Value>,
    ) -> Self {
        let pid = prefab_id.into();
        let label_text = format!("Place Prefab ({pid})");
        Self {
            prefab_id: Some(pid),
            position: position.into(),
            initial_overrides,
            assigned_id: None,
            label_text,
            in_batch: false,
        }
    }

    /// Places an instance of `prefab_id` at `position`.
    pub fn from_prefab(prefab_id: impl Into<String>, position: impl Into<Coords>) -> Self {
        Self::from_prefab_with_overrides(prefab_id, position, BTreeMap::new())
    }

    /// Places a standalone entity with explicit initial components at `position`.
    pub fn custom(
        label: impl Into<String>,
        position: impl Into<Coords>,
        components: BTreeMap<String, Value>,
    ) -> Self {
        Self {
            prefab_id: None,
            position: position.into(),
            initial_overrides: components,
            assigned_id: None,
            label_text: label.into(),
            in_batch: false,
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
        let space = doc.space()?;
        if let Some(pid) = &self.prefab_id {
            prefabs
                .get(pid)
                .ok_or_else(|| SceneSdkError::UnknownPrefab(pid.clone()))?
                .require_space(space)?;
        }

        self.position.check_arity(space, SPAWN_OP, "position")?;
        if !self.position.as_slice().iter().all(|v| v.is_finite()) {
            return Err(SceneSdkError::Io(
                "placement needs finite map coordinates".into(),
            ));
        }
        let mut comps = self.initial_overrides.clone();
        let tf_entry = comps
            .entry("engine.transform".to_owned())
            .or_insert_with(|| json!({}));
        if let Some(obj) = tf_entry.as_object_mut() {
            // A 2D placement has always replaced the position the components give.
            if space == Space::ThreeD
                && let Some((field, value)) = position_fields(space)
                    .iter()
                    .find_map(|field| obj.get_key_value(*field))
            {
                return Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
                    component: TRANSFORM.to_owned(),
                    field: field.clone(),
                    index: None,
                    kind: registry
                        .get(TRANSFORM)
                        .and_then(|desc| desc.effective_field(space, field))
                        .map_or(crate::FieldKind::Json, |(_, kind)| kind),
                    detail: FieldDetail::DuplicatePosition,
                    got: value.clone(),
                    cause: None,
                })));
            }
            self.position.write(obj);
        }

        // Validate every override against ComponentRegistry BEFORE mutating SceneDocument!
        for (cid, cval) in &comps {
            let desc = registry
                .get(cid)
                .ok_or_else(|| SceneSdkError::UnknownComponent(cid.clone()))?;
            desc.validate_object_in(space, cval)?;
            for (field, value) in cval.as_object().into_iter().flatten() {
                desc.check_alone(space, field, value)?;
            }
        }

        let mut record = EntityRecord {
            extra: Default::default(),
            id: self.assigned_id.unwrap_or(SceneEntityId(0)),
            prefab: self.prefab_id.clone(),
            components: comps,
        };
        if !self.in_batch
            && let Some(broken) = rules::new_fault(&record, space, registry, prefabs)
        {
            return Err(broken);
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
        record.id = id;
        doc.entities.insert(id, record);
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

    fn rule_faults(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Vec<RuleFault> {
        self.assigned_id
            .map(|id| rules::faults_of(doc, id, registry, prefabs))
            .unwrap_or_default()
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
    /// The field already names a file that is moving ([`Self::following`]).
    follows: bool,
}

impl SetPropertyCommand {
    /// Points a stored file reference at the file's new path. The value takes no part in what a
    /// document may hold, so one stored where its space has no use for it still follows its file.
    #[cfg(feature = "project-files")]
    pub(crate) fn following(
        entity_id: SceneEntityId,
        component_id: &str,
        field_name: &str,
        path: &str,
        drag_group: Option<u64>,
    ) -> Self {
        Self {
            follows: true,
            ..Self::new(
                entity_id,
                component_id,
                field_name,
                Value::String(path.to_owned()),
                drag_group,
            )
        }
    }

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
            follows: false,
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
        // 1. Check the edit policy, then the component, field, and value constraints FIRST
        // (atomic no-op on error!).
        let space = if self.follows {
            Space::TwoD
        } else {
            doc.space()?
        };
        if let Some(desc) = registry.get(&self.component_id) {
            let stored = doc
                .entities
                .get(&self.entity_id)
                .and_then(|rec| rec.components.get(&self.component_id));
            desc.check_set(space, &self.field_name, stored, &self.new_value)?;
        }
        registry.validate_property_in(
            space,
            &self.component_id,
            &self.field_name,
            &self.new_value,
        )?;
        if !self.follows
            && let Some(desc) = registry.get(&self.component_id)
        {
            desc.check_alone(space, &self.field_name, &self.new_value)?;
        }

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

    fn rule_faults(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Vec<RuleFault> {
        rules::fault(doc, self.entity_id, &self.component_id, registry, prefabs)
            .into_iter()
            .collect()
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Turns a rotation, a [`crate::FieldKind::Quat`] field, to `[yaw, pitch, roll]` degrees
/// ([`crate::rotation::write_euler_yxz_deg`]), as Studio's degree fields do. The quaternion it
/// writes goes through [`SetPropertyCommand`], so every check, refusal and undo is that
/// command's.
pub struct SetRotationCommand {
    entity_id: SceneEntityId,
    component_id: String,
    field_name: String,
    euler_yxz_deg: [f64; 3],
    label_text: String,
    set: Option<SetPropertyCommand>,
}

impl SetRotationCommand {
    /// Creates the edit. Applying it checks the component, field and angles.
    pub fn new(
        entity_id: SceneEntityId,
        component_id: impl Into<String>,
        field_name: impl Into<String>,
        euler_yxz_deg: [f64; 3],
    ) -> Self {
        let (component_id, field_name) = (component_id.into(), field_name.into());
        Self {
            label_text: format!("Edit {component_id}.{field_name}"),
            entity_id,
            component_id,
            field_name,
            euler_yxz_deg,
            set: None,
        }
    }
}

impl EditorCommand for SetRotationCommand {
    fn label(&self) -> &str {
        &self.label_text
    }

    fn touched(&self) -> Vec<String> {
        match &self.set {
            Some(set) => set.touched(),
            None => vec![String::new()],
        }
    }

    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        let refused = |reason: String| SceneSdkError::ValidationFailed {
            component: self.component_id.clone(),
            field: self.field_name.clone(),
            reason,
        };
        let space = doc.space()?;
        // An unknown or unused component or field is left to the set, which names it.
        let spec = registry
            .get(&self.component_id)
            .and_then(|desc| desc.effective_field(space, &self.field_name));
        if spec.is_some_and(|(_, kind)| kind != crate::FieldKind::Quat) {
            return Err(refused(
                "it is not a rotation; set it with component.set".into(),
            ));
        }
        // The value the Inspector shows picks the sign: the entity's own, its prefab's, or the
        // field's default.
        let rec = doc.entities.get(&self.entity_id);
        let own = rec.and_then(|rec| {
            rec.components
                .get(&self.component_id)?
                .get(&self.field_name)
        });
        let stored = own
            .cloned()
            .or_else(|| {
                let all = rec?.resolve_components_in(space, registry, prefabs).ok()?;
                all.get(&self.component_id)?.get(&self.field_name).cloned()
            })
            .or_else(|| spec.map(|(spec, _)| (spec.default_value)()))
            .and_then(|value| serde_json::from_value(value).ok())
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let value = crate::rotation::write_euler_yxz_deg(stored, self.euler_yxz_deg)
            .map_err(|e| refused(e.to_string()))?;
        let mut set = SetPropertyCommand::new(
            self.entity_id,
            &self.component_id,
            &self.field_name,
            serde_json::json!(value),
            None,
        );
        set.apply(doc, registry, prefabs)?;
        self.set = Some(set);
        Ok(())
    }

    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        match &mut self.set {
            Some(set) => set.undo(doc, registry, prefabs),
            None => Ok(()),
        }
    }

    fn rule_faults(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Vec<RuleFault> {
        self.set
            .as_ref()
            .map_or_else(Vec::new, |set| set.rule_faults(doc, registry, prefabs))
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
        let space = doc.space()?;
        let desc = registry
            .get(&self.component_id)
            .ok_or_else(|| SceneSdkError::UnknownComponent(self.component_id.clone()))?;
        let rec = doc
            .entities
            .get_mut(&self.entity_id)
            .ok_or(SceneSdkError::UnknownEntity(self.entity_id.0))?;
        if let Some(stored) = rec.components.get(&self.component_id) {
            desc.check_remove(space, stored)?;
        }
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

    fn rule_faults(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Vec<RuleFault> {
        rules::fault(doc, self.entity_id, &self.component_id, registry, prefabs)
            .into_iter()
            .collect()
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
        // A map never changes space, whoever read the copy.
        self.other.require_space(doc.space()?)?;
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
    /// The components it changed that were broken before it: undoing it may bring that back.
    was_broken: Vec<BrokenComponent>,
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
// The highest revision any history in this process has reached (see `UndoStack::continuing`).
static REVISION_HIGH_WATER: AtomicU64 = AtomicU64::new(0);

/// Takes the next ID from `counter`, refusing to wrap.
fn take_entry_id(counter: &AtomicU64) -> Result<u64, SceneSdkError> {
    let mut id = counter.load(Ordering::Relaxed);
    loop {
        let next = id
            .checked_add(1)
            .ok_or_else(|| SceneSdkError::Io("History entry IDs exhausted".into()))?;
        match counter.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(id),
            Err(actual) => id = actual,
        }
    }
}

/// The most changes [`UndoStack::log`] keeps; older ones are dropped and counted
/// ([`UndoStack::log_dropped`]).
pub const LOG_LIMIT: usize = 256;

/// What a change in [`UndoStack::log`] did to its entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeKind {
    /// Made the entry, or merged a drag into it.
    Edit,
    Undo,
    Redo,
}

impl ChangeKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Edit => "edit",
            Self::Undo => "undo",
            Self::Redo => "redo",
        }
    }
}

/// One change to the document, in the order they happened: the revision it made, who made it,
/// and the entry it made, undid or redid. An undo or redo of several entries at once (a
/// cascade) is one change, naming the entry asked for, with the others it moved in `moved`.
/// The frames of one drag that merge into
/// one entry are one change too, spanning `first_revision` to `revision`, so a long drag does
/// not push every other change out of the log.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    /// The first revision the change made; `revision` unless frames merged into it.
    pub first_revision: u64,
    pub revision: u64,
    pub actor: Option<Arc<str>>,
    pub entry: u64,
    pub kind: ChangeKind,
    /// The other entries a cascade undid or redid with `entry`; empty otherwise.
    pub moved: Box<[u64]>,
}

/// Where refused edits meet what changed since the revision they were planned against
/// ([`UndoStack::conflict_path`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConflictPath {
    /// The first overlap found, as the narrower of the two paths.
    At(String),
    /// Nothing that changed overlaps them.
    Nowhere,
    /// No overlap was found among what is still known, but not everything that changed is:
    /// an entry a change made, undid or redid is no longer held, a change left the bounded log,
    /// or the edits name more paths than are compared.
    Unknown,
}

/// An entry named in a refusal: its ID, actor and label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryRef {
    pub id: u64,
    pub actor: Option<String>,
    pub label: String,
}

/// Why [`UndoStack::undo_entry`] or [`UndoStack::redo_entry`] changed nothing.
#[derive(Debug)]
pub enum HistoryRefusal {
    /// No entry with this ID can be undone (or redone) now: it is unknown, or on the other side.
    NotFound { id: u64 },
    /// Later live entries touched what the entry touched (or, for a redo, entries it builds on
    /// are undone). Undo (or redo) them first, or ask for the cascade.
    Dependents { id: u64, dependents: Vec<EntryRef> },
    /// A command refused; everything it and the cascade had done was put back.
    Failed(SceneSdkError),
}

impl std::fmt::Display for HistoryRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound { id } => write!(f, "No history entry {id} can be changed that way"),
            Self::Dependents { id, dependents } => write!(
                f,
                "Entry {id} has {} dependent entr{}",
                dependents.len(),
                if dependents.len() == 1 { "y" } else { "ies" }
            ),
            Self::Failed(e) => write!(f, "{e}"),
        }
    }
}

/// A transient host check. Evaluate it at commit time, since a bridge heartbeat
/// can extend a lease while the history is parked in a Studio tab.
#[cfg(not(target_family = "wasm"))]
pub struct LeaseGuard {
    active: Box<dyn Fn() -> bool + Send + Sync>,
    reason: String,
}

#[cfg(not(target_family = "wasm"))]
impl LeaseGuard {
    pub fn new(active: impl Fn() -> bool + Send + Sync + 'static, reason: String) -> Self {
        Self {
            active: Box::new(active),
            reason,
        }
    }
}

/// Bounded undo/redo command history tracking save-dirty state (`EDITOR_DESIGN.md` `S7`).
///
/// It is one session log with selective undo (ADR-0014 (g)): any live entry can be undone by
/// its ID unless a later live entry touched an overlapping path, and then only with an explicit
/// cascade that undoes those dependents too, newest first, as one change. A new entry clears
/// only its own actor's redo, and any redo it touches; another actor's other redo stays.
pub struct UndoStack<D = SceneDocument> {
    /// Live entries, in the order they were made or redone.
    done: Vec<Entry<D>>,
    /// Undone entries, the most recently undone last.
    redone: Vec<Entry<D>>,
    /// The IDs of the live entries when the document was last saved, sorted; `None` when no
    /// saved state can be reached by undo and redo.
    saved: Option<Vec<u64>>,
    revision: u64,
    /// The revision this history started at ([`Self::origin`]).
    origin: u64,
    /// Private transient histories keep their entry IDs and revision clock local.
    local: bool,
    actor: Option<Arc<str>>,
    log: std::collections::VecDeque<Change>,
    log_dropped: u64,
    /// How many times [`Self::mark_saved`] ran ([`Self::save_count`]).
    saves: u64,
    /// The person's gestures in progress that Studio watches, by gesture ID.
    gestures: BTreeMap<u64, GestureGuard>,
    // Present only while the embedded host has handed a leased map back to Studio.
    #[cfg(not(target_family = "wasm"))]
    lease_guard: Option<LeaseGuard>,
}

/// The most paths a watched gesture keeps of what others changed during it. Past it, the whole
/// map counts as changed, so the gesture's next edit is refused: a cap we can raise by decision,
/// against a gesture left open (a field kept focused) while agents paint for hours.
pub const MAX_GESTURE_PATHS: u32 = 65_536;

/// Recent gesture stops for one connection. The host owns this queue and
/// gesture guards hold only weak references. A later connection reusing a
/// display name cannot receive the previous connection's notices.
#[derive(Default)]
pub struct GestureNotices {
    stops: std::sync::Mutex<std::collections::VecDeque<(u64, String)>>,
}

impl GestureNotices {
    const LIMIT: usize = 16;

    fn record(&self, path: &str) {
        let mut stops = self.stops.lock().unwrap_or_else(|e| e.into_inner());
        let Some(id) = stops.back().map_or(0, |(id, _)| *id).checked_add(1) else {
            return;
        };
        if stops.len() == Self::LIMIT {
            stops.pop_front();
        }
        stops.push_back((id, path.to_owned()));
    }

    /// Notice IDs and history paths in arrival order. Reads never acknowledge a notice.
    pub fn recent(&self) -> Vec<(u64, String)> {
        self.stops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect()
    }
}

struct ForeignPaths {
    actor: String,
    paths: PathSet,
    notify: Vec<std::sync::Weak<GestureNotices>>,
}

/// The base check on a person's gesture in Studio (ADR-0014 (d)): what other actors changed
/// since the gesture began. The gesture's edit that touches any of it is undone at once and
/// refused, and so is the rest of that gesture; edits elsewhere carry on. Only gestures Studio
/// watches ([`UndoStack::watch_gesture`]) are checked: an edit that uses a gesture ID only to
/// merge into one entry, or has none (a transaction), never is.
#[derive(Default)]
struct GestureGuard {
    /// What each other actor changed since the gesture began, in the order first seen.
    foreign: Vec<ForeignPaths>,
    /// Paths noted, against [`MAX_GESTURE_PATHS`].
    noted: u32,
    /// Why the gesture was refused, once it was; and whether that was taken to be shown.
    refused: Option<(Refusal, bool)>,
}

/// A refused gesture's [`SceneSdkError::ChangedDuringGesture`].
struct Refusal {
    path: String,
    by: String,
}

impl Refusal {
    fn error(&self) -> SceneSdkError {
        SceneSdkError::ChangedDuringGesture {
            what: if self.path.is_empty() {
                "the map".to_owned()
            } else {
                format!("`{}`", self.path)
            },
            path: self.path.clone(),
            by: self.by.clone(),
        }
    }
}

// Studio uses Default for a new unsaved document and new() for an already-saved baseline.
impl<D> Default for UndoStack<D> {
    fn default() -> Self {
        Self {
            saved: None,
            ..Self::new()
        }
    }
}

impl<D> UndoStack<D> {
    /// Creates a clean `UndoStack`, its empty state marked as saved.
    pub fn new() -> Self {
        Self {
            done: Vec::new(),
            redone: Vec::new(),
            saved: Some(Vec::new()),
            revision: 0,
            origin: 0,
            local: false,
            actor: None,
            log: std::collections::VecDeque::new(),
            log_dropped: 0,
            saves: 0,
            gestures: BTreeMap::new(),
            #[cfg(not(target_family = "wasm"))]
            lease_guard: None,
        }
    }

    /// For private, per-map view state only. Never lend this as a document stack
    /// or expose its entry IDs as session-wide document IDs.
    pub(crate) fn local() -> Self {
        Self {
            local: true,
            ..Self::new()
        }
    }

    /// A private view history ([`Self::local`]) that replaces one which reached `revision`.
    /// It starts one past it, so an `expected_revision` read from the old history never
    /// matches and no local entry ID (a revision) is reused. Past `u64::MAX` the start stays
    /// there, and the next edit is refused as exhausted.
    pub(crate) fn local_after(revision: u64) -> Self {
        let start = revision.saturating_add(1);
        Self {
            revision: start,
            origin: start,
            ..Self::local()
        }
    }

    /// This history, starting above every revision any history in this process has reached:
    /// for a history that replaces another one of the same map, so an `expected_revision` read
    /// from the old one can never match a state of the new one.
    #[must_use]
    pub fn continuing(mut self) -> Self {
        // Past `u64::MAX` the start stays there, and the next edit is refused as exhausted.
        if self.rebind_revision().is_err() {
            self.revision = u64::MAX;
        }
        self.origin = self.revision;
        self
    }

    /// The revision this history started at. A history [`Self::continuing`] made has an origin
    /// no other history in this process has, so a holder can tell that a map's history was
    /// replaced (the map reloaded or discarded) even when its file is the same.
    pub fn origin(&self) -> u64 {
        self.origin
    }

    /// Commit a switch to this history. Its revision advances above every revision
    /// previously issued in this process, keeping its origin, saved state, entries and
    /// change log intact. Call only after the switch has passed all preflight checks.
    ///
    /// # Errors
    /// If the revision counter is exhausted, the history stays unchanged.
    pub fn rebind_revision(&mut self) -> Result<u64, SceneSdkError> {
        if self.local {
            self.revision = self.preview_revision()?;
            return Ok(self.revision);
        }
        self.rebind_above(&REVISION_HIGH_WATER)
    }

    fn rebind_above(&mut self, high_water: &AtomicU64) -> Result<u64, SceneSdkError> {
        let previous = high_water
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |r| r.checked_add(1))
            .map_err(|_| SceneSdkError::Io("Scene revision exhausted".into()))?;
        // A successful update checked this exact increment and returned the old value.
        self.revision = previous + 1;
        Ok(self.revision)
    }

    /// Whether any drag, stroke or field edit is still watching this history.
    pub fn has_live_gesture(&self) -> bool {
        !self.gestures.is_empty()
    }

    /// Starts checking the person's gesture `gesture` (a drag, a stroke, typing in a field)
    /// against what other actors change from now on, until [`Self::end_gesture`].
    pub fn watch_gesture(&mut self, gesture: u64) {
        self.gestures.entry(gesture).or_default();
    }

    /// The gesture ended (the pointer released, the field left): what others changed during it
    /// is forgotten.
    pub fn end_gesture(&mut self, gesture: u64) {
        self.gestures.remove(&gesture);
    }

    /// Every watched gesture ended.
    pub fn end_all_gestures(&mut self) {
        self.gestures.clear();
    }

    /// Notes that `actor` changed `touched` (paths in [`crate::history_path`]'s spelling): each
    /// watched gesture refuses any further edit that touches them.
    pub fn note_foreign(&mut self, actor: &str, touched: &[String]) {
        self.note_foreign_for(actor, touched, &[]);
    }

    /// As `note_foreign`, with the individual connections behind the banner's
    /// actor label. A cascade can name several. Never parse a display name.
    pub fn note_foreign_for(
        &mut self,
        actor: &str,
        touched: &[String],
        recipients: &[Arc<GestureNotices>],
    ) {
        if touched.is_empty() || self.gestures.is_empty() {
            return;
        }
        let notify: Vec<_> = recipients.iter().map(Arc::downgrade).collect();
        for guard in self.gestures.values_mut() {
            if guard.refused.is_some() {
                continue;
            }
            // Compare only connection handle identity. Names can be reused after disconnect.
            let at = guard.foreign.iter().position(|f| {
                f.actor == actor
                    && f.notify.len() == notify.len()
                    && f.notify.iter().zip(&notify).all(|(a, b)| a.ptr_eq(b))
            });
            let paths = if let Some(at) = at {
                &mut guard.foreign[at].paths
            } else {
                guard.foreign.push(ForeignPaths {
                    actor: actor.to_owned(),
                    paths: PathSet::default(),
                    notify: notify.clone(),
                });
                let Some(last) = guard.foreign.last_mut() else {
                    continue;
                };
                &mut last.paths
            };
            let count = u32::try_from(touched.len()).unwrap_or(u32::MAX);
            match guard.noted.checked_add(count) {
                Some(noted) if noted <= MAX_GESTURE_PATHS => {
                    paths.extend(touched);
                    guard.noted = noted;
                }
                // Past the cap: the whole map, which overlaps every path.
                _ => {
                    *paths = PathSet::default();
                    paths.insert("");
                    guard.noted = MAX_GESTURE_PATHS;
                }
            }
        }
    }

    /// Why a watched gesture was refused, the first time it is asked after the refusal; `None`
    /// otherwise. For a banner shown once.
    pub fn take_gesture_refusal(&mut self) -> Option<SceneSdkError> {
        self.gestures
            .values_mut()
            .find_map(|g| match &mut g.refused {
                Some((r, shown)) if !*shown => {
                    *shown = true;
                    Some(r.error())
                }
                _ => None,
            })
    }

    /// Whether an edit made with `gesture` must be checked once applied: Studio watches it and
    /// something else changed during it. Refuses at once a gesture already refused.
    pub(crate) fn begin_gesture(&self, gesture: Option<u64>) -> Result<bool, SceneSdkError> {
        let Some(guard) = gesture.and_then(|g| self.gestures.get(&g)) else {
            return Ok(false);
        };
        if let Some((refusal, _)) = &guard.refused {
            return Err(refusal.error());
        }
        Ok(!guard.foreign.is_empty())
    }

    /// Refuses gesture `gesture`'s edit, already applied, that touched what another actor
    /// changed during it; the caller takes it back. The gesture ends refused.
    pub(crate) fn check_gesture(
        &mut self,
        gesture: Option<u64>,
        touched: &[String],
    ) -> Result<(), SceneSdkError> {
        let Some(guard) = gesture.and_then(|g| self.gestures.get_mut(&g)) else {
            return Ok(());
        };
        // Named as the other actor changed it: the whole map, when that is what changed.
        let found = guard.foreign.iter().find_map(|change| {
            let reached = touched.iter().find(|p| change.paths.overlaps(p))?;
            let path = if change.paths.contains("") {
                ""
            } else {
                reached
            };
            Some((change, path))
        });
        let Some((change, path)) = found else {
            return Ok(());
        };
        // Only the first refusal comes here. Later frames return the stored
        // refusal in begin_gesture, independently of when the banner is read.
        for recipient in change.notify.iter().filter_map(std::sync::Weak::upgrade) {
            recipient.record(path);
        }
        let refusal = Refusal {
            path: path.to_owned(),
            by: change.actor.clone(),
        };
        let err = refusal.error();
        guard.refused = Some((refusal, false));
        Err(err)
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
        command: Box<dyn EditorCommand<D>>,
    ) -> Result<(), SceneSdkError> {
        self.execute_checked(doc, registry, prefabs, command, None)
    }

    /// [`Self::execute_boxed`], checking `gesture` when Studio watches it: an edit touching
    /// what another actor changed during it is taken back and refused.
    pub(crate) fn execute_checked(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        mut command: Box<dyn EditorCommand<D>>,
        gesture: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        let guarded = self.begin_gesture(gesture)?;
        let revision = self.next_revision()?;
        // A successful local edit gets its own checked revision as its ID.
        // Undo and redo only advance that clock, so IDs cannot be reused.
        let id = if self.local {
            revision
        } else {
            Self::take_entry_id()?
        };
        let was_broken = rules::already_broken([command.as_ref()], doc, registry, prefabs);
        command.apply(doc, registry, prefabs)?;
        if guarded && let Err(refused) = self.check_gesture(gesture, &command.touched()) {
            command.undo(doc, registry, prefabs)?;
            return Err(refused);
        }
        rules::keep(command.as_mut(), doc, registry, prefabs)?;
        self.record_applied(command, was_broken, revision, id);
        Ok(())
    }

    /// An ID for an entry about to be recorded with [`Self::record_applied`]. Taken before the
    /// change is made, so recording cannot fail after it.
    pub(crate) fn take_entry_id() -> Result<u64, SceneSdkError> {
        take_entry_id(&NEXT_ENTRY_ID)
    }

    /// The host installs a transient write refusal while lending the map back to
    /// the person. Dropping the lease or host invalidates the guard immediately.
    #[cfg(not(target_family = "wasm"))]
    pub fn set_lease_guard(&mut self, guard: Option<LeaseGuard>) {
        self.lease_guard = guard;
    }

    pub(crate) fn next_revision(&self) -> Result<u64, SceneSdkError> {
        #[cfg(not(target_family = "wasm"))]
        if let Some(guard) = &self.lease_guard
            && (guard.active)()
        {
            return Err(SceneSdkError::NothingToChange(guard.reason.clone()));
        }
        self.preview_revision()
    }

    pub(crate) fn preview_revision(&self) -> Result<u64, SceneSdkError> {
        self.revision
            .checked_add(1)
            .ok_or_else(|| SceneSdkError::Io("Scene revision exhausted".into()))
    }

    /// Increases on edits (including merged drags), undo and redo.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    fn note(&mut self, revision: u64, entry: u64, kind: ChangeKind) {
        self.note_moved(revision, entry, kind, Box::default());
    }

    fn note_moved(&mut self, revision: u64, entry: u64, kind: ChangeKind, moved: Box<[u64]>) {
        self.advance_revision(revision);
        if self.log.len() == LOG_LIMIT {
            self.log.pop_front();
            self.log_dropped = self.log_dropped.saturating_add(1);
        }
        self.log.push_back(Change {
            first_revision: revision,
            revision,
            actor: self.actor.clone(),
            entry,
            kind,
            moved,
        });
    }

    fn advance_revision(&mut self, revision: u64) {
        self.revision = revision;
        if !self.local {
            REVISION_HIGH_WATER.fetch_max(revision, Ordering::Relaxed);
        }
    }

    /// Records a drag frame merged into entry `entry` at `revision`: it extends the newest
    /// change when that is this entry's edit by this actor, otherwise it is a change of its own.
    fn note_merged(&mut self, revision: u64, entry: u64) {
        match self.log.back_mut() {
            Some(c) if c.kind == ChangeKind::Edit && c.entry == entry && c.actor == self.actor => {
                c.revision = revision;
                self.advance_revision(revision);
            }
            _ => self.note(revision, entry, ChangeKind::Edit),
        }
    }

    /// Records an applied `command` as entry `id`, or merges it into the newest entry (a drag),
    /// which keeps that entry's ID. `was_broken` is [`rules::already_broken`] before it.
    pub(crate) fn record_applied(
        &mut self,
        mut command: Box<dyn EditorCommand<D>>,
        was_broken: Vec<BrokenComponent>,
        revision: u64,
        id: u64,
    ) {
        if !self.redone.is_empty() {
            self.prune_redo(&command.touched());
        }

        // A drag only merges into an entry the same actor made (ADR-0014 (g)).
        let merged = match self.done.last_mut() {
            Some(top) if top.actor == self.actor => top.command.merge_with(command.as_any_mut()),
            _ => false,
        };

        if merged {
            let top = self.done.last().map_or(id, |e| e.id);
            // Merging changed an entry the saved state holds: that state is gone.
            if self
                .saved
                .as_ref()
                .is_some_and(|s| s.binary_search(&top).is_ok())
            {
                self.saved = None;
            }
            self.note_merged(revision, top);
        } else {
            self.done.push(Entry {
                id,
                actor: self.actor.clone(),
                command,
                was_broken,
            });
            self.note(revision, id, ChangeKind::Edit);
        }
    }

    /// Drops the redo entries a new edit makes unreachable: this actor's own, any that touch
    /// what the edit touches, and any that build on one dropped. One builds on another when it
    /// touched an overlapping path and was undone before it (so made after it); the entries a
    /// dropped one was built on stay.
    fn prune_redo(&mut self, touched: &[String]) {
        if self.redone.is_empty() {
            return;
        }
        let mut edit = PathSet::default();
        edit.extend(touched);
        let paths: Vec<Vec<String>> = self.redone.iter().map(|e| e.command.touched()).collect();
        let mut keep = vec![true; self.redone.len()];
        let mut dropped = Vec::new();
        for (k, e) in self.redone.iter().enumerate() {
            if e.actor == self.actor || edit.overlaps_any(&paths[k]) {
                keep[k] = false;
                dropped.push(k);
            }
        }
        while let Some(d) = dropped.pop() {
            let mut gone = PathSet::default();
            gone.extend(&paths[d]);
            for k in 0..d {
                if keep[k] && gone.overlaps_any(&paths[k]) {
                    keep[k] = false;
                    dropped.push(k);
                }
            }
        }
        let mut k = 0;
        self.redone.retain(|_| {
            k += 1;
            keep[k - 1]
        });
    }

    /// Undoes the most recent command (`Ctrl+Z`), returning its label if one existed.
    pub fn undo(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Option<String>, SceneSdkError> {
        let Some(id) = self.next_undo_id() else {
            return Ok(None);
        };
        match self.undo_entry(id, false, doc, registry, prefabs) {
            Ok(labels) => Ok(labels.into_iter().next()),
            Err(HistoryRefusal::Failed(e)) => Err(e),
            // The newest entry has no later entries, and it is live.
            Err(other) => Err(SceneSdkError::Io(other.to_string())),
        }
    }

    /// Redoes the most recently undone command (`Ctrl+Y`), returning its label if one existed.
    pub fn redo(
        &mut self,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Option<String>, SceneSdkError> {
        let Some(id) = self.next_redo_id() else {
            return Ok(None);
        };
        match self.redo_entry(id, false, doc, registry, prefabs) {
            Ok(labels) => Ok(labels.into_iter().next()),
            Err(HistoryRefusal::Failed(e)) => Err(e),
            // The most recently undone entry builds on nothing undone after it.
            Err(other) => Err(SceneSdkError::Io(other.to_string())),
        }
    }

    /// Undoes live entry `id` (ADR-0014 (g)), returning the labels undone, `id`'s first.
    ///
    /// Later live entries that touched an overlapping path depend on it (and so on, onward).
    /// Without `cascade` that is refused, listing them; with it they are undone first, newest
    /// first. Either way it is one change: the revision moves once, and if any command refuses,
    /// or an undo that leaves later entries in place breaks a rule between fields that was not
    /// broken before the entry ([`crate::rules`]), everything is put back.
    ///
    /// # Errors
    /// See [`HistoryRefusal`].
    pub fn undo_entry(
        &mut self,
        id: u64,
        cascade: bool,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Vec<String>, HistoryRefusal> {
        self.undo_checked(id, cascade, true, doc, registry, prefabs)
    }

    /// [`Self::undo_entry`], with the rules between fields checked only if `keep_rules`.
    fn undo_checked(
        &mut self,
        id: u64,
        cascade: bool,
        keep_rules: bool,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Vec<String>, HistoryRefusal> {
        let revision = self.next_revision().map_err(HistoryRefusal::Failed)?;
        let Some(at) = self.done.iter().position(|e| e.id == id) else {
            return Err(HistoryRefusal::NotFound { id });
        };
        // Positions in `done` to undo: `at` and every later entry building on the set.
        let mut set = vec![at];
        let mut touched = PathSet::default();
        touched.extend(&self.done[at].command.touched());
        for (k, later) in self.done.iter().enumerate().skip(at + 1) {
            let t = later.command.touched();
            if touched.overlaps_any(&t) {
                set.push(k);
                touched.extend(&t);
            }
        }
        if set.len() > 1 && !cascade {
            let dependents = set[1..].iter().map(|&k| self.done[k].reference()).collect();
            return Err(HistoryRefusal::Dependents { id, dependents });
        }
        // Newest first.
        let order: Vec<usize> = set.iter().rev().copied().collect();
        step_all(&mut self.done, &order, Step::Undo, doc, registry, prefabs)
            .map_err(HistoryRefusal::Failed)?;
        // Undoing everything since `id` gives back what was before it, whatever it held. Leaving
        // later entries in place makes one that never was, so it is judged as an edit is. But an
        // entry that repaired a component a file held broken may give that back, unless an
        // entry left in place touched the component too.
        if keep_rules && set.len() < self.done.len() - at {
            let mut left = PathSet::default();
            for (k, later) in self.done.iter().enumerate().skip(at + 1) {
                if !set.contains(&k) {
                    left.extend(&later.command.touched());
                }
            }
            let excused: Vec<BrokenComponent> = set
                .iter()
                .flat_map(|&k| self.done[k].was_broken.iter().cloned())
                .filter(|(id, component)| {
                    !left.overlaps(&crate::history_path::component(*id, component))
                })
                .collect();
            let entries = &mut self.done;
            keep_step(
                entries,
                &order,
                Step::Undo,
                &excused,
                doc,
                registry,
                prefabs,
            )
            .map_err(HistoryRefusal::Failed)?;
        }
        let moved = set[1..].iter().map(|&k| self.done[k].id).collect();
        let mut labels = Vec::new();
        for &k in set.iter().rev() {
            let entry = self.done.remove(k);
            labels.push(entry.command.label().to_owned());
            self.redone.push(entry);
        }
        // `id`'s label first: it was pushed last.
        labels.reverse();
        self.note_moved(revision, id, ChangeKind::Undo, moved);
        Ok(labels)
    }

    /// Reverts and discards a cancelled in-progress gesture entry `id` (`Esc` mid-drag),
    /// refusing if any later entry touched an overlapping path and never pushing the cancelled
    /// half-gesture onto the Redo stack.
    pub fn cancel_gesture_entry(
        &mut self,
        id: u64,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), HistoryRefusal> {
        // The gesture is taken back whatever others did meanwhile; validation reports the rest.
        let _ = self.undo_checked(id, false, false, doc, registry, prefabs)?;
        if self.redone.last().is_some_and(|e| e.id == id) {
            self.redone.pop();
        }
        Ok(())
    }

    /// Atomically reverts and discards all still-live gesture entries in `ids` (`Esc` mid-drag
    /// even when a non-overlapping foreign edit split the drag into multiple entries), refusing
    /// without mutating anything if any live entry outside `ids` depends on an entry in `ids`,
    /// ignoring entries already selectively undone by another actor, and never pushing cancelled
    /// entries onto `Redo`.
    pub fn cancel_gesture_entries(
        &mut self,
        ids: &[u64],
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<bool, HistoryRefusal> {
        let mut live_positions: Vec<(usize, u64)> = ids
            .iter()
            .filter_map(|&id| self.done.iter().position(|e| e.id == id).map(|at| (at, id)))
            .collect();
        live_positions.sort_unstable_by_key(|&(at, _)| at);
        live_positions.dedup_by_key(|&mut (at, _)| at);
        if live_positions.is_empty() {
            return Ok(false);
        }
        for &(at, id) in &live_positions {
            let mut touched = PathSet::default();
            touched.extend(&self.done[at].command.touched());
            let mut dependents = Vec::new();
            for later in self.done.iter().skip(at + 1) {
                let t = later.command.touched();
                if touched.overlaps_any(&t) {
                    touched.extend(&t);
                    if !ids.contains(&later.id) {
                        dependents.push(later.reference());
                    }
                }
            }
            if !dependents.is_empty() {
                return Err(HistoryRefusal::Dependents { id, dependents });
            }
        }
        let ordered_ids: Vec<u64> = live_positions.into_iter().map(|(_, id)| id).collect();
        for id in ordered_ids.into_iter().rev() {
            self.cancel_gesture_entry(id, doc, registry, prefabs)?;
        }
        Ok(true)
    }

    /// Redoes undone entry `id`, returning the labels redone, `id`'s first.
    ///
    /// Entries undone after it that it builds on (they touched an overlapping path, so they
    /// came before it) must come back first. Without `cascade` that is refused, listing them;
    /// with it they are redone first, in the order they come back. One change, all or nothing,
    /// refused if it breaks a rule between fields ([`crate::rules`]).
    ///
    /// # Errors
    /// See [`HistoryRefusal`].
    pub fn redo_entry(
        &mut self,
        id: u64,
        cascade: bool,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Vec<String>, HistoryRefusal> {
        let revision = self.next_revision().map_err(HistoryRefusal::Failed)?;
        let Some(at) = self.redone.iter().position(|e| e.id == id) else {
            return Err(HistoryRefusal::NotFound { id });
        };
        // Entries undone after `id` (later in `redone`) that it builds on, and those they
        // build on in turn.
        // Scanned in the order they were undone, so one undone after a needed entry that it
        // builds on is found too.
        let mut touched = PathSet::default();
        touched.extend(&self.redone[at].command.touched());
        let mut needed = Vec::new();
        for (k, later) in self.redone.iter().enumerate().skip(at + 1) {
            let t = later.command.touched();
            if touched.overlaps_any(&t) {
                needed.push(k);
                touched.extend(&t);
            }
        }
        // They come back the most recently undone first: the oldest edit first.
        needed.reverse();
        if !needed.is_empty() && !cascade {
            let dependents = needed.iter().map(|&k| self.redone[k].reference()).collect();
            return Err(HistoryRefusal::Dependents { id, dependents });
        }
        let with: Box<[u64]> = needed.iter().map(|&k| self.redone[k].id).collect();
        let order: Vec<usize> = needed.iter().copied().chain([at]).collect();
        // What is broken now, for undoing them again: it may differ from when they were made.
        let was_broken: Vec<_> = order
            .iter()
            .map(|&k| {
                let command = self.redone[k].command.as_ref();
                rules::already_broken([command], doc, registry, prefabs)
            })
            .collect();
        step_all(&mut self.redone, &order, Step::Redo, doc, registry, prefabs)
            .and_then(|()| {
                let entries = &mut self.redone;
                keep_step(entries, &order, Step::Redo, &[], doc, registry, prefabs)
            })
            .map_err(HistoryRefusal::Failed)?;
        for (&k, was_broken) in order.iter().zip(was_broken) {
            self.redone[k].was_broken = was_broken;
        }
        // Move them to `done` in the order they came back; remove from the back first.
        let mut moved: Vec<(usize, Entry<D>)> = Vec::new();
        let mut by_position = order.clone();
        by_position.sort_unstable_by(|a, b| b.cmp(a));
        for k in by_position {
            moved.push((k, self.redone.remove(k)));
        }
        let mut labels = Vec::new();
        for k in order {
            if let Some(i) = moved.iter().position(|(p, _)| *p == k) {
                let (_, entry) = moved.swap_remove(i);
                labels.push(entry.command.label().to_owned());
                self.done.push(entry);
            }
        }
        // `id`'s label first: it came back last.
        labels.rotate_right(1);
        self.note_moved(revision, id, ChangeKind::Redo, with);
        Ok(labels)
    }

    /// Marks the live entries as the saved state (`Ctrl+S`).
    pub fn mark_saved(&mut self) {
        let mut ids: Vec<u64> = self.done.iter().map(|e| e.id).collect();
        ids.sort_unstable();
        self.saved = Some(ids);
        self.saves = self.saves.saturating_add(1);
    }

    /// How many saves this history has recorded, by any actor: saves leave no change in
    /// [`Self::log`], so a reader that tracks what happened (the first-steps checklist) counts
    /// these instead.
    #[must_use]
    pub fn save_count(&self) -> u64 {
        self.saves
    }

    /// Returns `true` when the live entries are not those of the last `mark_saved()` call.
    pub fn is_dirty(&self) -> bool {
        self.saved.as_ref().is_none_or(|saved| {
            saved.len() != self.done.len()
                || self
                    .done
                    .iter()
                    .any(|e| saved.binary_search(&e.id).is_err())
        })
    }

    /// Makes the oldest live entry permanent: it can no longer be undone, and its effect stays.
    /// For private view histories only, which keep a bounded number of entries
    /// (`viewport::HISTORY_LIMIT`). A saved state that held it live keeps it as a base; one
    /// that came before it can no longer be reached.
    pub(crate) fn forget_oldest(&mut self) {
        debug_assert!(self.local, "only a private view history forgets entries");
        if self.done.is_empty() {
            return;
        }
        let id = self.done.remove(0).id;
        if let Some(saved) = &mut self.saved {
            match saved.binary_search(&id) {
                Ok(at) => {
                    saved.remove(at);
                }
                Err(_) => self.saved = None,
            }
        }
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

    /// Preview an undo or redo on a copy of the next command. The downcast
    /// hook requires a mutable borrow, but the stored command never leaves
    /// the history and neither the document nor its revision changes.
    pub(crate) fn next_command_copy<C: EditorCommand<D> + Copy + 'static>(
        &mut self,
        undo: bool,
    ) -> Option<C> {
        let entries = if undo {
            &mut self.done
        } else {
            &mut self.redone
        };
        entries
            .last_mut()?
            .command
            .as_any_mut()
            .downcast_ref::<C>()
            .copied()
    }

    /// The newest live entry `actor` made: what that actor's plain Undo means.
    pub fn newest_undo_by(&self, actor: &str) -> Option<u64> {
        self.done
            .iter()
            .rev()
            .find(|e| e.actor.as_deref() == Some(actor))
            .map(|e| e.id)
    }

    /// The most recently undone entry `actor` made: what that actor's plain Redo means.
    pub fn newest_redo_by(&self, actor: &str) -> Option<u64> {
        self.redone
            .iter()
            .rev()
            .find(|e| e.actor.as_deref() == Some(actor))
            .map(|e| e.id)
    }

    /// The live entries' ID, actor and label, oldest first, without working out their touched
    /// paths: cheap enough to read every frame.
    pub fn summaries(&self) -> Vec<EntryRef> {
        self.done.iter().map(Entry::reference).collect()
    }

    /// The undone entries' ID, actor and label, the next to redo last.
    pub fn redo_summaries(&self) -> Vec<EntryRef> {
        self.redone.iter().map(Entry::reference).collect()
    }

    /// The paths entry `id` touched, live or undone, working out only that entry's; `None` when
    /// no such entry is in the history.
    pub fn touched_of(&self, id: u64) -> Option<Vec<String>> {
        self.done
            .iter()
            .rev()
            .chain(self.redone.iter().rev())
            .find(|e| e.id == id)
            .map(|e| e.command.touched())
    }

    /// Where `paths` (what refused edits would change) meet what changed after revision `since`:
    /// the first overlap, oldest change first (within a cascade, the entry asked for first), as
    /// the narrower of the two paths in [`crate::history_path`]'s spelling. [`ConflictPath::Unknown`]
    /// rather than `Nowhere` when part of what changed can no longer be read, or `paths` holds
    /// more than [`MAX_GESTURE_PATHS`]. A diagnostic: detection stays document-level
    /// (ADR-0014 (d)).
    #[must_use]
    pub fn conflict_path(&self, since: u64, paths: &[String]) -> ConflictPath {
        if paths.is_empty() {
            return ConflictPath::Nowhere;
        }
        if !u32::try_from(paths.len()).is_ok_and(|n| n <= MAX_GESTURE_PATHS) {
            return ConflictPath::Unknown;
        }
        let mut refused = PathSet::default();
        refused.extend(paths);
        // Changes since `since` that left the log are unknown.
        let mut unknown = self.log_dropped > 0
            && self
                .log
                .front()
                .is_none_or(|c| c.first_revision > since.saturating_add(1));
        for c in self.log.iter().filter(|c| c.revision > since) {
            for entry in std::iter::once(c.entry).chain(c.moved.iter().copied()) {
                let Some(touched) = self.touched_of(entry) else {
                    unknown = true;
                    continue;
                };
                if let Some(t) = touched.into_iter().find(|t| refused.overlaps(t)) {
                    // The refused path it meets: under it (narrower) or over it.
                    let p = paths
                        .iter()
                        .find(|p| crate::history_path::overlaps(&t, p))
                        .filter(|p| p.len() > t.len());
                    return ConflictPath::At(p.cloned().unwrap_or(t));
                }
            }
        }
        if unknown {
            ConflictPath::Unknown
        } else {
            ConflictPath::Nowhere
        }
    }

    /// The changes made to the document, oldest first, at most [`LOG_LIMIT`].
    pub fn log(&self) -> impl DoubleEndedIterator<Item = &Change> + ExactSizeIterator {
        self.log.iter()
    }

    /// How many changes [`Self::log`] has dropped as it filled.
    pub fn log_dropped(&self) -> u64 {
        self.log_dropped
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

/// Which way a history entry is taken.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Undo,
    Redo,
}

impl Step {
    const fn back(self) -> Self {
        match self {
            Self::Undo => Self::Redo,
            Self::Redo => Self::Undo,
        }
    }

    fn take<D>(
        self,
        entry: &mut Entry<D>,
        doc: &mut D,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        match self {
            Self::Undo => entry.command.undo(doc, registry, prefabs),
            Self::Redo => entry.command.apply(doc, registry, prefabs),
        }
    }
}

/// Takes the entries at `order` one after another. If one refuses, those taken are put back.
fn step_all<D>(
    entries: &mut [Entry<D>],
    order: &[usize],
    step: Step,
    doc: &mut D,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<(), SceneSdkError> {
    for (taken, &k) in order.iter().enumerate() {
        if let Err(e) = step.take(&mut entries[k], doc, registry, prefabs) {
            for &back in order[..taken].iter().rev() {
                // These went the other way a moment ago.
                let _ = step.back().take(&mut entries[back], doc, registry, prefabs);
            }
            return Err(e);
        }
    }
    Ok(())
}

/// Puts back the entries at `order`, just taken, and refuses if taking them broke a rule
/// between fields that held before ([`rules`]), other than in a component `excused`.
fn keep_step<D>(
    entries: &mut [Entry<D>],
    order: &[usize],
    step: Step,
    excused: &[BrokenComponent],
    doc: &mut D,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<(), SceneSdkError> {
    let faults = |entries: &[Entry<D>], doc: &D| -> Vec<RuleFault> {
        order
            .iter()
            .flat_map(|&k| entries[k].command.rule_faults(doc, registry, prefabs))
            .collect()
    };
    let mut broken = faults(entries, doc);
    broken.retain(|fault| {
        let excuses = |(id, component): &BrokenComponent| {
            *id == fault.entity && *component == fault.component
        };
        fault.between && !excused.iter().any(excuses)
    });
    if broken.is_empty() {
        return Ok(());
    }
    let back: Vec<usize> = order.iter().rev().copied().collect();
    step_all(entries, &back, step.back(), doc, registry, prefabs)?;
    let known = faults(entries, doc);
    match rules::newly(broken, &known) {
        Some(error) => Err(error),
        None => step_all(entries, order, step, doc, registry, prefabs),
    }
}

impl<D> Entry<D> {
    fn reference(&self) -> EntryRef {
        EntryRef {
            id: self.id,
            actor: self.actor.as_deref().map(str::to_owned),
            label: self.command.label().to_owned(),
        }
    }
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

    /// A drag's frames merged into one entry are one change in the log, spanning the
    /// revisions they made, so a drag longer than the log does not push the changes before it
    /// out. Another actor's change, or an undo, ends the span.
    #[test]
    fn a_drag_is_one_change_in_the_log_however_long() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Log", 32);
        let mut history = UndoStack::new();
        history.set_actor("studio");
        let paint = |x, stroke| PaintTileCommand::single("Ground", IVec2::new(x, 0), 3, stroke);
        history
            .execute(&mut doc, &registry, &prefabs, paint(0, None))
            .unwrap();
        let before = history.revision();
        let frames = i32::try_from(LOG_LIMIT).unwrap() + 4;
        for x in 1..=frames {
            history
                .execute(&mut doc, &registry, &prefabs, paint(x, Some(7)))
                .unwrap();
        }
        assert_eq!(history.entries().len(), 2, "the drag is one entry");
        let log: Vec<Change> = history.log().cloned().collect();
        assert_eq!(log.len(), 2, "one change for the drag");
        assert_eq!(history.log_dropped(), 0, "nothing pushed out");
        let drag = &log[1];
        assert_eq!(
            (drag.first_revision, drag.revision, drag.kind),
            (before + 1, history.revision(), ChangeKind::Edit)
        );
        assert_eq!(
            history.revision() - before,
            u64::try_from(frames).unwrap(),
            "every frame still made a revision"
        );
        assert_eq!(log[0].first_revision, log[0].revision);

        // Undo ends the span; the same stroke after it is a change of its own.
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        history
            .execute(&mut doc, &registry, &prefabs, paint(1, Some(8)))
            .unwrap();
        history
            .execute(&mut doc, &registry, &prefabs, paint(2, Some(8)))
            .unwrap();
        // Another actor's frame never extends this actor's change.
        history.set_actor("stdio:agent");
        history
            .execute(&mut doc, &registry, &prefabs, paint(3, Some(8)))
            .unwrap();
        let kinds: Vec<(ChangeKind, u64, u64)> = history
            .log()
            .map(|c| (c.kind, c.first_revision, c.revision))
            .collect();
        let r = history.revision();
        assert_eq!(
            kinds[2..],
            [
                (ChangeKind::Undo, r - 3, r - 3),
                (ChangeKind::Edit, r - 2, r - 1),
                (ChangeKind::Edit, r, r),
            ]
        );
    }

    /// Selective undo (ADR-0014 (g)): an entry with no later overlapping entry is undone by
    /// its ID even when it is not the newest; one with dependents is refused, naming them,
    /// unless the cascade is asked for, which undoes them newest first as one change. Redo
    /// mirrors it, the saved state is judged by which entries are live, and a new edit clears
    /// only its own actor's redo.
    #[test]
    fn selective_undo_refuses_dependents_and_cascades_them() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Selective", 32);
        let mut history = UndoStack::new();
        let tile = |doc: &SceneDocument, x| doc.layer("Ground").unwrap().get_tile(IVec2::new(x, 0));
        let original = tile(&doc, 1);
        let paint = |history: &mut UndoStack, doc: &mut SceneDocument, actor, x, t| {
            history.set_actor(actor);
            history
                .execute(
                    doc,
                    &registry,
                    &prefabs,
                    PaintTileCommand::single("Ground", IVec2::new(x, 0), t, None),
                )
                .unwrap();
            history.next_undo_id().unwrap()
        };
        let a = paint(&mut history, &mut doc, "a", 1, 7);
        let b1 = paint(&mut history, &mut doc, "b", 2, 8);
        let b2 = paint(&mut history, &mut doc, "b", 1, 9);
        assert_eq!(history.newest_undo_by("a"), Some(a));

        // A's entry has a dependent: B's later paint of the same cell.
        let rev = history.revision();
        match history.undo_entry(a, false, &mut doc, &registry, &prefabs) {
            Err(HistoryRefusal::Dependents { id, dependents }) => {
                assert_eq!(id, a);
                assert_eq!(dependents.len(), 1);
                assert_eq!(
                    (dependents[0].id, dependents[0].actor.as_deref()),
                    (b2, Some("b"))
                );
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            (history.revision(), tile(&doc, 1)),
            (rev, 9),
            "nothing changed"
        );

        // B's first paint touched nothing later: undone though it is not the newest.
        history
            .undo_entry(b1, false, &mut doc, &registry, &prefabs)
            .unwrap();
        assert_eq!((tile(&doc, 2), tile(&doc, 1)), (0, 9));

        // The cascade undoes B's dependent paint, then A's, as one change.
        let rev = history.revision();
        let labels = history
            .undo_entry(a, true, &mut doc, &registry, &prefabs)
            .unwrap();
        assert_eq!(labels.len(), 2);
        assert_eq!(tile(&doc, 1), original);
        assert_eq!(history.revision(), rev + 1);
        assert!(
            !history.is_dirty(),
            "every entry undone: the saved (empty) state again"
        );
        let last = history.log().last().unwrap().clone();
        assert_eq!(
            (last.entry, last.kind, last.actor.as_deref()),
            (a, ChangeKind::Undo, Some("b"))
        );

        // B's dependent paint comes back only after A's.
        assert!(matches!(
            history.redo_entry(b2, false, &mut doc, &registry, &prefabs),
            Err(HistoryRefusal::Dependents { ref dependents, .. }) if dependents[0].id == a
        ));
        history
            .redo_entry(b2, true, &mut doc, &registry, &prefabs)
            .unwrap();
        assert_eq!(tile(&doc, 1), 9);
        assert!(history.is_dirty());
        history.mark_saved();
        assert!(!history.is_dirty());

        // A's new edit elsewhere leaves B's redo; B's own new edit clears it.
        assert_eq!(history.newest_redo_by("b"), Some(b1));
        paint(&mut history, &mut doc, "a", 5, 3);
        assert_eq!(
            history.newest_redo_by("b"),
            Some(b1),
            "another actor's redo stays"
        );
        paint(&mut history, &mut doc, "a", 2, 4);
        assert_eq!(
            history.newest_redo_by("b"),
            None,
            "a redo the edit touched goes"
        );
        assert!(matches!(
            history.undo_entry(b1, false, &mut doc, &registry, &prefabs),
            Err(HistoryRefusal::NotFound { .. })
        ));
    }

    /// A history that replaces another continues above every revision issued before it, so
    /// a revision read from the old one never names a state of the new one.
    #[test]
    fn a_continuing_history_starts_above_every_revision_before_it() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Continue", 32);
        let paint = |history: &mut UndoStack, doc: &mut SceneDocument, t| {
            history
                .execute(
                    doc,
                    &registry,
                    &prefabs,
                    PaintTileCommand::single("Ground", IVec2::new(0, 0), t, None),
                )
                .unwrap();
        };
        let mut old: UndoStack = UndoStack::new();
        for t in 1..4 {
            paint(&mut old, &mut doc, t);
        }
        let fresh: UndoStack = UndoStack::new().continuing();
        assert!(fresh.revision() > old.revision());
        assert!(!fresh.is_dirty(), "new() stays the saved baseline");
        assert!(
            UndoStack::<SceneDocument>::default()
                .continuing()
                .is_dirty()
        );
        let mut next: UndoStack = UndoStack::new().continuing();
        assert!(next.revision() > fresh.revision());
        paint(&mut next, &mut doc, 5);
        assert!(UndoStack::<SceneDocument>::new().continuing().revision() > next.revision());
    }

    #[test]
    fn rebinding_advances_revision_without_replacing_history() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Held", 32);
        let mut history = UndoStack::new().continuing();
        let origin = history.origin();
        history.set_actor("studio");
        for tile in [1, 2] {
            history
                .execute(
                    &mut doc,
                    &registry,
                    &prefabs,
                    PaintTileCommand::single("Ground", IVec2::ZERO, tile, None),
                )
                .unwrap();
            if tile == 1 {
                history.mark_saved();
            }
        }
        history.undo(&mut doc, &registry, &prefabs).unwrap();
        let undone = history.newest_redo_by("studio").unwrap();
        let kept = history.newest_undo_by("studio").unwrap();
        let other: UndoStack = UndoStack::new().continuing();
        let revision = history.rebind_revision().unwrap();
        assert!(revision > other.revision());
        assert_eq!(history.revision(), revision);
        assert_eq!(history.origin(), origin);
        assert_eq!(history.log().len(), 3);
        assert_eq!(history.newest_undo_by("studio"), Some(kept));
        assert_eq!(history.newest_redo_by("studio"), Some(undone));
        assert!(!history.is_dirty());
        history.redo(&mut doc, &registry, &prefabs).unwrap();
        assert!(history.is_dirty());
        assert_eq!(history.newest_undo_by("studio"), Some(undone));
        assert_eq!(
            history.log().next_back().unwrap().actor.as_deref(),
            Some("studio")
        );
    }

    #[test]
    fn exhausted_rebind_leaves_the_history_unchanged() {
        let mut history: UndoStack = UndoStack::new();
        let high_water = AtomicU64::new(u64::MAX - 1);
        assert_eq!(history.rebind_above(&high_water).unwrap(), u64::MAX);
        let mut other: UndoStack = UndoStack::new().continuing();
        let revision = other.revision();
        assert!(other.rebind_above(&high_water).is_err());
        assert_eq!(high_water.load(Ordering::Relaxed), u64::MAX);
        assert_eq!(other.revision(), revision);
        assert_eq!(other.origin(), revision);
    }

    #[test]
    fn gestures_stay_live_until_the_last_one_ends() {
        let mut history: UndoStack = UndoStack::new();
        assert!(!history.has_live_gesture());
        history.watch_gesture(1);
        history.watch_gesture(2);
        history.end_gesture(1);
        assert!(history.has_live_gesture());
        history.end_all_gestures();
        assert!(!history.has_live_gesture());
    }

    /// A new edit drops its actor's own redo and what builds on it, but not what that redo
    /// was built on: B's paint, undone after A's paint on top of it, stays redoable.
    #[test]
    fn a_dropped_redo_takes_only_what_builds_on_it() {
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Prune", 32);
        let mut history = UndoStack::new();
        let paint = |history: &mut UndoStack, doc: &mut SceneDocument, actor, x, t| {
            history.set_actor(actor);
            history
                .execute(
                    doc,
                    &registry,
                    &prefabs,
                    PaintTileCommand::single("Ground", IVec2::new(x, 0), t, None),
                )
                .unwrap();
            history.next_undo_id().unwrap()
        };
        let b = paint(&mut history, &mut doc, "b", 1, 7);
        let a = paint(&mut history, &mut doc, "a", 1, 8);
        history
            .undo_entry(a, false, &mut doc, &registry, &prefabs)
            .unwrap();
        history
            .undo_entry(b, false, &mut doc, &registry, &prefabs)
            .unwrap();
        // A's new edit elsewhere drops A's own redo; B's, which A's was built on, stays.
        paint(&mut history, &mut doc, "a", 9, 3);
        assert_eq!(history.newest_redo_by("a"), None);
        assert_eq!(history.newest_redo_by("b"), Some(b));

        // The other way round: B paints on top of A's, both undone; A's new edit drops A's
        // redo and B's, which builds on it.
        let a = paint(&mut history, &mut doc, "a", 4, 1);
        let b = paint(&mut history, &mut doc, "b", 4, 2);
        history
            .undo_entry(a, true, &mut doc, &registry, &prefabs)
            .unwrap();
        assert_eq!(history.newest_redo_by("b"), Some(b));
        paint(&mut history, &mut doc, "a", 12, 3);
        assert_eq!(history.newest_redo_by("b"), None);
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

#[cfg(test)]
mod gesture_notice_tests {
    use super::*;

    #[test]
    fn only_named_connections_see_one_notice_per_stop_and_history_is_bounded() {
        let mut stack = UndoStack::<SceneDocument>::new();
        let a = Arc::new(GestureNotices::default());
        let b = Arc::new(GestureNotices::default());
        let other = Arc::new(GestureNotices::default());
        let limit = u64::try_from(GestureNotices::LIMIT).unwrap();
        for id in 1..=limit + 2 {
            stack.watch_gesture(id);
            let touched = [format!("/entities/{id}")];
            // Identical banner text, different recipients.
            stack.note_foreign_for(
                "stdio:a and stdio:b",
                &["/unrelated".into()],
                std::slice::from_ref(&other),
            );
            stack.note_foreign_for("stdio:a and stdio:b", &touched, &[a.clone(), b.clone()]);
            assert!(stack.check_gesture(Some(id), &touched).is_err());
            assert!(stack.begin_gesture(Some(id)).is_err());
            assert!(stack.take_gesture_refusal().is_some());
            assert!(stack.take_gesture_refusal().is_none());
            stack.end_gesture(id);
        }
        let seen = a.recent();
        assert_eq!(seen.len(), GestureNotices::LIMIT);
        assert_eq!(seen[0], (3, "/entities/3".into()));
        assert_eq!(seen.last().unwrap().0, limit + 2);
        assert_eq!(seen, b.recent());
        assert!(other.recent().is_empty());
    }
}
