//! Resolve authored tile selections once per scene, in stable scene ID order.
//! Export and both hosts' Problems lists use this same check, including for prefabs.
use super::{ExportIssue, OwnTileset};
use engine_material::{TileFilterTarget, TileSurfaceFilter};
use engine_scene::{SceneDocument, material::TILE_FILTER, preview, sprite_source::TILE_COMPONENT};
use serde_json::Value;
use std::collections::BTreeMap;

const UNBOUND_HINT: &str =
    "Add an Aseprite tilemap, target a painted layer with its own tileset, or remove the filter.";

pub(super) fn unbound_message(id: u64) -> String {
    format!("Scene entity {id} targets its own tilemap but has no Aseprite tilemap. {UNBOUND_HINT}")
}

pub(crate) struct TileFilters<'a> {
    doc: &'a SceneDocument,
    tilesets: &'a [OwnTileset],
    painted_owner: Option<u64>,
}

pub(crate) struct FilterIssue {
    pub scene_code: &'static str,
    pub field: &'static str,
    pub export: Box<ExportIssue>,
}

impl<'a> TileFilters<'a> {
    pub fn new(doc: &'a SceneDocument, tilesets: &'a [OwnTileset]) -> Self {
        Self {
            doc,
            tilesets,
            painted_owner: None,
        }
    }

    pub fn check(
        &mut self,
        id: u64,
        components: &BTreeMap<String, Value>,
    ) -> Result<(), FilterIssue> {
        let Some(value) = components.get(TILE_FILTER) else {
            return Ok(());
        };
        let issue =
            |scene_code, code, field, why: String, expected: String, got: String, hint: &str| {
                FilterIssue {
                    scene_code,
                    field,
                    export: ExportIssue::new(
                        code,
                        "scene",
                        format!("Scene entity {id} {why} {hint}"),
                        hint,
                    )
                    .at(id, TILE_FILTER)
                    .values(expected, got),
                }
            };
        let filter =
            <TileSurfaceFilter as serde::Deserialize>::deserialize(value).map_err(|e| {
                issue(
                    preview::TILE_FILTER_INVALID,
                    "export_tile_filter_invalid",
                    "target",
                    format!("has an invalid tile surface filter ({e})."),
                    "a tile selection targeting entity or painted_map".into(),
                    e.to_string(),
                    "Check the target, layer and integer tile ID in the Inspector.",
                )
            })?;
        if filter.tile_id < -1 {
            return Err(issue(
                preview::TILE_FILTER_INVALID,
                "export_tile_filter_invalid",
                "tile_id",
                format!("selects invalid tile ID {}.", filter.tile_id),
                "-1 or a nonnegative tile ID".into(),
                filter.tile_id.to_string(),
                "Use -1 for all tiles or enter a nonnegative ID.",
            ));
        }
        if filter.target == TileFilterTarget::Entity {
            if !components.contains_key(TILE_COMPONENT) {
                return Err(FilterIssue {
                    scene_code: preview::TILE_FILTER_UNBOUND,
                    field: "target",
                    export: ExportIssue::new(
                        "export_tile_filter_unbound",
                        "scene",
                        unbound_message(id),
                        UNBOUND_HINT,
                    )
                    .at(id, TILE_FILTER)
                    .values(TILE_COMPONENT, "no tilemap on this entity"),
                });
            }
            return Ok(());
        }
        // All layers with their own images share one tilemap in the player.
        if let Some(owner) = self.painted_owner {
            return Err(issue(
                preview::TILE_FILTER_DUPLICATE,
                "export_tile_filter_duplicate",
                "target",
                format!("targets the painted map already selected by entity {owner}."),
                "one painted_map filter per scene".into(),
                format!("entities {owner} and {id}"),
                "Keep only one painted_map filter, even across different layers.",
            ));
        }
        self.painted_owner = Some(id);
        let name = &filter.layer;
        let layer_issue = |scene_code, code, why, hint| {
            issue(
                scene_code,
                code,
                "layer",
                why,
                "a visible, painted layer with its own tileset".into(),
                format!("{name:?}"),
                hint,
            )
        };
        if name.trim().is_empty() {
            return Err(layer_issue(
                preview::TILE_FILTER_EMPTY_LAYER,
                "export_tile_filter_empty_layer",
                "targets the painted map without a layer name.".into(),
                "Enter the exact name of one layer with its own tileset.",
            ));
        }
        let Some(layer) = self.doc.layer(name) else {
            return Err(layer_issue(
                preview::TILE_FILTER_UNKNOWN_LAYER,
                "export_tile_filter_unknown_layer",
                format!("targets unknown painted layer {name:?}."),
                "Choose an existing layer with its own tileset.",
            ));
        };
        if engine_tilemap::starter::draws_with_starter_art(layer) {
            return Err(layer_issue(
                preview::TILE_FILTER_STARTER,
                "export_tile_filter_starter",
                format!(
                    "targets layer {name:?} without its own tileset. Starter art cannot be filtered."
                ),
                "Use Set tileset on a painted tile layer or select one with its own image.",
            ));
        }
        if !engine_tilemap::starter::draws_with_own_tileset(layer) {
            return Err(layer_issue(
                preview::TILE_FILTER_NOT_DRAWN,
                "export_tile_filter_not_drawn",
                format!("targets layer {name:?}, which draws no tiles."),
                "Choose a visible tile layer with painted cells outside the Collision layer.",
            ));
        }
        // Validation without a project has no image sizes. A failed read has its own
        // tileset problem. Export always has the complete, checked list at this point.
        if let Some(own) = self.tilesets.iter().find(|own| own.layer == *name)
            && let Ok(tile) = u64::try_from(filter.tile_id)
            && tile >= own.cells
        {
            let mut problem = issue(
                preview::TILE_FILTER_OUT_OF_RANGE,
                "export_tile_filter_out_of_range",
                "tile_id",
                format!(
                    "selects tile {tile} on layer {name:?}, whose image has {} cells.",
                    own.cells
                ),
                format!("-1 or a zero-based image cell below {}", own.cells),
                tile.to_string(),
                "Use the painted value minus one, or -1 for all tiles on this layer.",
            );
            problem.export = problem.export.asset(&own.path);
            return Err(problem);
        }
        Ok(())
    }
}
