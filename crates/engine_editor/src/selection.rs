//! Multi-entity move/delete and rectangular tile stamps, all routed through the map's undo stack.
use std::any::Any;
use std::collections::BTreeSet;

use crate::state::{StudioState, extract_xy};
use engine_scene::{
    ComponentRegistry, EditorCommand, EntityRecord, PaintTileCommand, PrefabRegistry,
    SceneDocument, SceneEntityId, SceneLayerKind, SceneSdkError,
};
use glam::{IVec2, Vec2};
use serde_json::json;

struct GroupEdit {
    before: Vec<EntityRecord>,
    after: Vec<EntityRecord>,
    gesture: Option<u64>,
}
impl EditorCommand for GroupEdit {
    fn label(&self) -> &str {
        if self.after.is_empty() {
            "Delete selection"
        } else {
            "Move selection"
        }
    }
    fn apply(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        for item in &self.before {
            if !doc.entities.contains_key(&item.id) {
                return Err(SceneSdkError::UnknownEntity(item.id.0));
            }
        }
        if self.after.is_empty() {
            for item in &self.before {
                doc.entities.remove(&item.id);
            }
        } else {
            for item in &self.after {
                doc.entities.insert(item.id, item.clone());
            }
        }
        Ok(())
    }
    fn undo(
        &mut self,
        doc: &mut SceneDocument,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        for item in &self.before {
            doc.entities.insert(item.id, item.clone());
        }
        Ok(())
    }
    fn merge_with(&mut self, next: &mut dyn Any) -> bool {
        let Some(next) = next.downcast_mut::<Self>() else {
            return false;
        };
        if self.gesture.is_some() && self.gesture == next.gesture && self.after == next.before {
            self.after = std::mem::take(&mut next.after);
            true
        } else {
            false
        }
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Copied row-major cells, including empty cells. The upper-left cell is the paste anchor.
#[derive(Clone)]
pub struct TileStamp {
    pub size: IVec2,
    pub kind: SceneLayerKind,
    cells: Vec<i32>,
}

impl StudioState {
    /// Plain selection replaces the group. An extended selection toggles a single member.
    pub fn select_entity(&mut self, id: Option<SceneEntityId>, extend: bool) {
        let id = id.filter(|id| self.doc.entities.contains_key(id));
        if !extend || id.is_none() {
            self.secondary_selection.clear();
            self.selected_entity = id;
        } else if let Some(id) = id {
            if self.selected_entity == Some(id) {
                self.selected_entity = self.secondary_selection.pop_last();
            } else if !self.secondary_selection.remove(&id)
                && let Some(old) = self.selected_entity.replace(id)
            {
                self.secondary_selection.insert(old);
            }
        }
    }

    /// Sorted selected scene IDs, scoped to the active map.
    pub fn selected_entities(&self) -> BTreeSet<SceneEntityId> {
        self.selected_entity
            .iter()
            .chain(&self.secondary_selection)
            .copied()
            .filter(|id| self.doc.entities.contains_key(id))
            .collect()
    }

    pub(crate) fn edit_selection(
        &mut self,
        delta: Option<Vec2>,
        gesture: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        let mut before = Vec::new();
        let mut after = Vec::new();
        for id in self.selected_entities() {
            let record = self.doc.entities[&id].clone();
            if let Some(delta) = delta {
                let pos =
                    extract_xy(&record.resolve_components(&self.registry, &self.prefabs)?) + delta;
                let mut edited = record.clone();
                let tf = edited
                    .components
                    .entry("engine.transform".into())
                    .or_insert_with(|| json!({}));
                let fields = tf
                    .as_object_mut()
                    .ok_or_else(|| SceneSdkError::ValidationFailed {
                        component: "engine.transform".into(),
                        field: "xy".into(),
                        reason: "expected a transform object".into(),
                    })?;
                fields.insert("xy".into(), json!([pos.x, pos.y]));
                self.registry
                    .get("engine.transform")
                    .ok_or_else(|| SceneSdkError::UnknownComponent("engine.transform".into()))?
                    .validate_object(tf)?;
                after.push(edited);
            }
            before.push(record);
        }
        if before != after {
            self.undo.execute(
                &mut self.doc,
                &self.registry,
                &self.prefabs,
                GroupEdit {
                    before,
                    after,
                    gesture,
                },
            )?;
            self.refresh_validation();
        }
        Ok(())
    }

    /// Copy a rectangle (inclusive endpoints, either order) on the active layer. A stamp may
    /// contain up to 65,536 cells. Capturing an empty cell lets a stamp erase old tiles.
    pub fn copy_tile_stamp(&mut self, from: IVec2, to: IVec2) -> Result<(), SceneSdkError> {
        self.guard_not_playing("Copy tile stamp")?;
        let min = from.min(to);
        let span = (from.max(to).as_i64vec2() - min.as_i64vec2()) + 1;
        if span.x.saturating_mul(span.y) > 65_536 {
            return Err(SceneSdkError::Io(
                "Tile stamps support up to 65,536 cells".into(),
            ));
        }
        let size = span.as_ivec2();
        let layer = self
            .doc
            .layer(&self.active_layer)
            .ok_or_else(|| SceneSdkError::UnknownLayer(self.active_layer.clone()))?;
        let mut cells = Vec::with_capacity((size.x * size.y) as usize);
        for y in 0..size.y {
            for x in 0..size.x {
                cells.push(layer.get_tile(min + IVec2::new(x, y)));
            }
        }
        self.tile_stamp = Some(TileStamp {
            size,
            kind: layer.kind,
            cells,
        });
        self.stamp_enabled = true;
        self.active_tool = crate::StudioTool::Brush;
        Ok(())
    }

    pub fn paste_tile_stamp(
        &mut self,
        anchor: IVec2,
        group: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        self.guard_not_playing("Paste tile stamp")?;
        let name = self.active_layer.clone();
        self.guard_layer_writable(&name)?;
        let stamp = self
            .tile_stamp
            .as_ref()
            .ok_or_else(|| SceneSdkError::Io("Copy a tile rectangle first".into()))?;
        let layer = self
            .doc
            .layer(&name)
            .ok_or_else(|| SceneSdkError::UnknownLayer(name.clone()))?;
        if (layer.kind == SceneLayerKind::IntGrid) != (stamp.kind == SceneLayerKind::IntGrid) {
            return Err(SceneSdkError::Io(
                "Choose a layer with the copied stamp's tile encoding".into(),
            ));
        }
        let mut edits = Vec::new();
        for (i, &tile) in stamp.cells.iter().enumerate() {
            let o = IVec2::new(i as i32 % stamp.size.x, i as i32 / stamp.size.x);
            let p = anchor.checked_add(o).ok_or_else(|| {
                SceneSdkError::Io("Stamp extends outside the tile coordinate range".into())
            })?;
            if layer.get_tile(p) != tile {
                edits.push((p, tile));
            }
        }
        if !edits.is_empty() {
            self.undo.execute(
                &mut self.doc,
                &self.registry,
                &self.prefabs,
                PaintTileCommand::batch(name, edits, group),
            )?;
            self.refresh_validation();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_movement_coalesces_and_delete_restores_exact_records_in_one_undo() {
        let mut s = StudioState::new_with_sample();
        s.snap_to_grid = false;
        let a = s
            .place_prefab_at("npc.villager", Vec2::new(10., 10.))
            .unwrap();
        let b = s
            .place_prefab_at("npc.ranger", Vec2::new(30., 14.))
            .unwrap();
        let initial = s.doc.clone();
        s.select_entity(Some(a), false);
        s.select_entity(Some(b), true);
        let depth = s.undo.undo_len();
        s.move_entity_to(b, Vec2::new(33., 16.), Some(78)).unwrap();
        s.move_entity_to(b, Vec2::new(42., 17.), Some(78)).unwrap();
        assert_eq!(s.undo.undo_len(), depth + 1);
        assert_eq!(
            extract_xy(&s.resolve_effective_components(a).unwrap()),
            Vec2::new(22., 13.)
        );
        assert_eq!(
            extract_xy(&s.resolve_effective_components(b).unwrap()),
            Vec2::new(42., 17.)
        );
        let edited = s.doc.clone();
        s.undo().unwrap();
        assert_eq!(s.doc, initial);
        s.redo().unwrap();
        assert_eq!(s.doc, edited);
        s.delete_selected_entity().unwrap();
        assert!(!s.doc.entities.contains_key(&a) && !s.doc.entities.contains_key(&b));
        s.undo().unwrap();
        assert_eq!(s.doc, edited);
        s.select_entity(Some(a), false);
        s.select_entity(Some(b), true);
        s.select_entity(Some(b), true);
        assert_eq!(s.selected_entities(), BTreeSet::from([a]));
    }

    #[test]
    fn tile_stamps_preserve_empty_cells_offset_and_undo_for_held_drag() {
        let mut s = StudioState::new_with_sample();
        s.active_layer = "Ground".into();
        let layer = s.doc.layer_mut("Ground").unwrap();
        let source = IVec2::new(-200, -300);
        layer.set_tile(source, 9).unwrap();
        layer.set_tile(source + IVec2::Y, 7).unwrap();
        for x in 0..4 {
            for y in 0..2 {
                layer.set_tile(IVec2::new(400 + x, -300 + y), 4).unwrap();
            }
        }
        s.copy_tile_stamp(source + IVec2::ONE, source).unwrap();
        let original = s.doc.clone();
        for x in [400, 402] {
            s.paint_tile_at(IVec2::new(x, -300), Some(7)).unwrap();
        }
        for x in [400, 402] {
            let l = s.doc.layer("Ground").unwrap();
            assert_eq!(l.get_tile(IVec2::new(x, -300)), 9);
            assert_eq!(l.get_tile(IVec2::new(x + 1, -300)), 0);
            assert_eq!(l.get_tile(IVec2::new(x, -299)), 7);
        }
        s.undo().unwrap();
        assert_eq!(s.doc, original);
        s.layer_locked.insert("Ground".into(), true);
        assert!(s.paste_tile_stamp(IVec2::ZERO, None).is_err());
        assert_eq!(s.doc, original);
        assert!(s.copy_tile_stamp(IVec2::MIN, IVec2::MAX).is_err());
    }
}
