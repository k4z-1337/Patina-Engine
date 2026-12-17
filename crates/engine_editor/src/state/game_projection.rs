//! The game projects the world for drawing. Actors, commands and physics stay in logical pixels.
use super::{GAME_VIEW_PX, GridProjection, SceneEntityId, StudioState, extract_xy};
use engine_scene::starter;
use glam::{IVec2, Vec2};

/// One editable cell grid in logical world coordinates. A collision layer
/// can have a different origin and resolution from the visual tile layers.
#[derive(Clone, Copy)]
pub(crate) struct LayerGrid {
    pub(crate) origin: IVec2,
    pub(crate) cell_px: u32,
}

impl LayerGrid {
    pub(crate) fn size(self) -> f32 {
        // Convert pixel geometry only when addressing the f32 world.
        glam::UVec2::splat(self.cell_px).as_vec2().x
    }

    pub(crate) fn min(self, cell: IVec2) -> Vec2 {
        // Even i32::MIN * u32::MAX + i32::MIN fits in i64.
        (cell.as_i64vec2() * i64::from(self.cell_px) + self.origin.as_i64vec2()).as_vec2()
    }

    pub(crate) fn cell(self, position: Vec2) -> IVec2 {
        ((position - self.origin.as_vec2()) / self.size())
            .floor()
            .as_ivec2()
    }
}

pub(super) fn camera_target(
    projection: GridProjection,
    target: Vec2,
    bounds: Option<(Vec2, Vec2)>,
) -> Vec2 {
    let center =
        starter::game_camera_center(projection, target, bounds, GAME_VIEW_PX.as_vec2() * 0.5);
    projection.to_logical(center)
}

impl StudioState {
    /// Choose in scene ID order, just as the exported player does. An imported
    /// actor's position is its pivot. A starter position is the top of a cell.
    pub(super) fn diamond_actor(&self) -> Option<(SceneEntityId, Vec2, bool)> {
        let mut sprite = None;
        for (&id, record) in &self.doc.entities {
            let Ok(resolved) = record.resolve_components(&self.registry, &self.prefabs) else {
                continue;
            };
            if resolved.contains_key("sample.player_spawn") {
                return Some((id, extract_xy(&resolved), true));
            }
            // The solver owns fixed and dynamic bodies. Only an unbound
            // sprite or a kinematic body can take input. An omitted kind is
            // dynamic, as in RigidBody2d::default and the exported player.
            if sprite.is_none()
                && resolved.contains_key("engine.sprite_source")
                && resolved
                    .get(engine_scene::dynamics::BODY)
                    .is_none_or(|body| body["settings"]["kind"].as_str() == Some("kinematic"))
            {
                sprite = Some((id, extract_xy(&resolved), false));
            }
        }
        sprite
    }

    pub(super) fn diamond_camera_center(&self) -> Vec2 {
        let projection = GridProjection::Isometric2to1;
        let bounds = starter::game_bounds_px(&self.doc, projection);
        let target = match self.diamond_actor() {
            Some((_, pos, true)) => {
                pos + starter::game_foot_offset(projection, self.doc.tile_size.max(1) as f32)
            }
            Some((_, pivot, false)) => pivot,
            None => bounds
                .map(|(min, max)| (min + max) * 0.5)
                .or_else(|| {
                    let first = self.doc.entities.values().next()?;
                    let components = first
                        .resolve_components(&self.registry, &self.prefabs)
                        .ok()?;
                    Some(extract_xy(&components))
                })
                .unwrap_or(Vec2::ZERO),
        };
        camera_target(projection, target, bounds)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(super) fn install_diamond_collision(&self, session: &mut engine_scene::PreviewSession) {
        let entities = self
            .doc
            .entities
            .keys()
            .filter_map(|id| session.map.scene_to_ecs.get(id).copied())
            .collect::<Vec<_>>();
        engine_sprite::starter_play::install_starter_colliders(
            session.world_mut(),
            entities,
            self.doc.tile_size,
        );
        if let Some(layer) = self.doc.layer("Collision")
            && let Some(tiles) = self
                .doc
                .collision_tiles("Collision", |v| starter::collision_kind(layer, v))
        {
            session
                .world_mut()
                .spawn((engine_ecs::physics2d::TileCollider2d(std::sync::Arc::new(
                    tiles,
                )),));
        }
    }

    /// The keyboard cursor and pointer address the same cell, including layer offsets.
    pub(crate) fn cursor_cell_center(&self) -> Vec2 {
        let grid = self.grid_for(&self.active_layer);
        grid.min(self.cursor_tile) + Vec2::splat(grid.size() * 0.5)
    }

    pub(crate) fn grid_for(&self, name: &str) -> LayerGrid {
        let mut grid = LayerGrid {
            origin: IVec2::ZERO,
            cell_px: self.doc.tile_size.max(1),
        };
        let projection = self.game_projection();
        if let Some(layer) = self.doc.layer(name) {
            if projection == GridProjection::Isometric2to1 {
                grid.origin = IVec2::from(layer.px_offset);
            }
            grid.cell_px = starter::layer_cell_size(projection, layer, grid.cell_px).max(1);
        }
        grid
    }
}

#[cfg(not(target_family = "wasm"))]
impl super::LivePieRuntime {
    /// One clip clock for both drawing and picking. A corrupt clock cannot
    /// produce a wrapped offset into an animation.
    pub(crate) fn animation_ms(&self) -> u64 {
        match std::time::Duration::try_from_secs_f32(self.elapsed_secs)
            .ok()
            .and_then(|d| u64::try_from(d.as_millis()).ok())
        {
            Some(ms) => ms,
            None => {
                log::warn!(
                    "Invalid Play clock {}s, displaying the first frame",
                    self.elapsed_secs
                );
                0
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl StudioState {
    /// Supply the same temporary Inspector overrides and live positions the GPU
    /// sees. This short-lived snapshot needs entities only, never tile chunks.
    fn pick_displayed(&self, view_px: Vec2) -> Option<SceneEntityId> {
        let mut snapshot;
        let doc = if let Some(pie) = &self.pie {
            snapshot = engine_scene::SceneDocument::new_template("", self.doc.tile_size);
            snapshot.properties.clone_from(&self.doc.properties);
            for (&id, rec) in &self.doc.entities {
                let Ok(mut components) = self.resolve_effective_components(id) else {
                    continue;
                };
                if let Some(&entity) = pie.session.map.scene_to_ecs.get(&id)
                    && let Ok(transform) =
                        pie.session.world().get::<&engine_core::Transform>(entity)
                    && let Some(t) = components
                        .get_mut("engine.transform")
                        .and_then(serde_json::Value::as_object_mut)
                {
                    let transform = pie.display_transform(entity, *transform);
                    t.insert("xy".into(), serde_json::json!(transform.xy().to_array()));
                    t.insert(
                        "rotation_deg".into(),
                        serde_json::json!(transform.rotation_2d().to_degrees()),
                    );
                    t.insert(
                        "scale_xy".into(),
                        serde_json::json!(transform.scale.truncate().to_array()),
                    );
                }
                let mut record = rec.clone();
                record.components = components;
                snapshot.entities.insert(id, record);
            }
            &snapshot
        } else {
            &self.doc
        };
        let frames = self
            .pie
            .as_ref()
            .map(super::LivePieRuntime::sprite_frames)
            .unwrap_or_default();
        let elapsed = self
            .pie
            .as_ref()
            .map_or(0, super::LivePieRuntime::animation_ms);
        engine_sprite::project::pick_entity_at_frames(
            doc,
            &self.registry,
            &self.prefabs,
            self.validation_root().as_deref(),
            self.camera().projection,
            view_px,
            (elapsed, &frames),
        )
    }

    /// Pick at a logical world position with the same projected geometry as MCP.
    pub fn pick_entity_at(&self, world_pos: Vec2) -> Option<SceneEntityId> {
        self.pick_displayed(self.camera().projection.to_view(world_pos))
    }

    pub(crate) fn pick_lent_entity(
        &self,
        origin: u64,
        view_px: Vec2,
    ) -> Result<Option<SceneEntityId>, engine_scene::viewport::ViewError> {
        if self.undo.origin() == origin {
            return Ok(self.pick_displayed(view_px));
        }
        let tab = self
            .parked_maps
            .values()
            .find(|tab| tab.undo.origin() == origin)
            .ok_or_else(|| engine_scene::viewport::ViewError {
                code: "viewport_unavailable",
                path: "origin",
                expected: "the shared map still open".into(),
                got: origin.to_string(),
                hint: "Reconnect to the map Studio is sharing.",
            })?;
        Ok(engine_sprite::project::pick_entity_at(
            &tab.doc,
            &self.registry,
            &self.prefabs,
            self.files.project_root.as_deref(),
            tab.view.camera.projection,
            view_px,
        ))
    }
}
