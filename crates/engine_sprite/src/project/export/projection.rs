//! Projection constraints shared by Problems, Play and both export targets.
use super::{COMPONENT, DESTRUCTIBLE, ExportIssue, TILE_COMPONENT};
use engine_core::GridProjection;
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument, SceneSdkError, starter};

const PROPERTY: &str = "scene/properties/game_projection";
const VISUALS: [&str; 5] = [
    COMPONENT,
    TILE_COMPONENT,
    "sample.player_spawn",
    "sample.npc",
    "sample.prop",
];

pub(super) fn read_projection(doc: &SceneDocument) -> Result<GridProjection, Box<ExportIssue>> {
    doc.game_projection().map_err(|err| {
        ExportIssue::new(
            "scene.invalid_game_projection",
            PROPERTY,
            err.to_string(),
            "Set game_projection to orthogonal or isometric_2_to_1 in a current scene.",
        )
        .values(
            "orthogonal or isometric_2_to_1",
            doc.properties.get("game_projection").map_or_else(
                || format!("schema {}", doc.schema_version),
                ToString::to_string,
            ),
        )
    })
}

/// Validate the saved game camera and reject combinations that a client cannot
/// faithfully display. A temporary editor view never changes this decision.
pub fn check_projection(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<(), Box<ExportIssue>> {
    if let Err(err) = doc.require_2d() {
        let (code, expected, got) = match &err {
            SceneSdkError::Space(refused) => {
                (refused.code, refused.expected, refused.got.to_string())
            }
            other => ("scene_space_invalid", "a 2D scene", other.to_string()),
        };
        return Err(ExportIssue::new(
            code,
            "scene/properties/space",
            err.to_string(),
            "Export a 2D map. 3D maps cannot be played or exported yet.",
        )
        .values(expected, got));
    }
    let projection = read_projection(doc)?;
    if projection == GridProjection::Orthogonal {
        return Ok(());
    }
    for layer in &doc.tile_layers {
        if let Some(size) = layer.int_grid_size
            && size != doc.tile_size
            && engine_tilemap::starter::draws_with_starter_art(layer)
        {
            return Err(ExportIssue::new(
                "scene.isometric_starter_grid",
                format!("scene/tile_layers/{}/int_grid_size", layer.name),
                format!("Starter layer {} uses {size} px cells. The shared terrain atlas uses the map's {} px grid.", layer.name, doc.tile_size),
                "Assign a tileset to this layer or use the map grid for starter terrain.",
            ).values(doc.tile_size.to_string(),size.to_string()));
        }
    }
    if let Some(layer) = doc.layer("Collision")
        && doc
            .collision_tiles("Collision", |v| starter::collision_kind(layer, v))
            .is_none()
    {
        return Err(ExportIssue::new(
            "scene.isometric_collision",
            "scene/tile_layers/Collision",
            "The diamond map's Collision layer cannot be read by the player.",
            "Check the grid size, chunk bounds and cell count of the Collision layer.",
        )
        .values(
            "a valid tile or integer collision grid",
            "unreadable collision grid",
        ));
    }

    let mut first_spawn = None;
    for (&id, entry) in &doc.entities {
        let components = entry.resolve_components(registry, prefabs).map_err(|err| {
            ExportIssue::new(
                "export_prefab_resolution",
                "scene",
                err.to_string(),
                "Restore the prefab or update the entity's prefab reference.",
            )
            .at(id.0, "")
            .values(
                "a registered prefab",
                entry.prefab.as_deref().unwrap_or("unresolved"),
            )
        })?;
        let issue = |name: &str, reason: &str, hint: &str| {
            ExportIssue::new(
                "scene.isometric_unsupported",
                format!("scene/entities/{}/components/{name}", id.0),
                format!("Entity {} uses {name}. {reason}", id.0),
                hint,
            )
            .with_owner(id.0, name)
            .values("a supported diamond map component", name)
        };

        for (key, reason) in [
            ("engine.rig_2d", "Rig meshes require the top-down renderer."),
            (
                "engine.spline_terrain_2d",
                "Spline terrain meshes require the top-down renderer.",
            ),
            (
                DESTRUCTIBLE,
                "Destruction fragments have no diamond geometry in Studio.",
            ),
        ] {
            if components.contains_key(key) {
                return Err(issue(
                    key,
                    reason,
                    "Choose orthogonal for game_projection or replace this object with a sprite.",
                ));
            }
        }
        for (key, active) in [
            (
                "engine.sprite_mask",
                components
                    .get("engine.sprite_mask")
                    .is_some_and(|v| v["enabled"] != false),
            ),
            (
                "engine.sprite_mask_interaction",
                components
                    .get("engine.sprite_mask_interaction")
                    .is_some_and(|v| v.get("mode").is_some_and(|mode| mode != "none")),
            ),
        ] {
            if active {
                return Err(issue(
                    key,
                    "Studio cannot show a diamond sprite stencil.",
                    "Disable the mask and set its interaction to none, or choose orthogonal for game_projection.",
                ));
            }
        }
        let mut sources = VISUALS
            .into_iter()
            .filter(|key| components.contains_key(*key));
        if let Some(first) = sources.next()
            && let Some(other) = sources.next()
        {
            return Err(issue(
                other,
                &format!("The same entity already draws {first}."),
                "Keep one visual on this entity and move the other to a separate entity.",
            ));
        }
        if components.contains_key("sample.player_spawn")
            && let Some(first) = first_spawn.replace(id.0)
        {
            return Err(issue(
                "sample.player_spawn",
                &format!("The player already starts on entity {first}."),
                "Keep one player spawn. Use a character for any additional actors.",
            ));
        }
    }
    Ok(())
}
