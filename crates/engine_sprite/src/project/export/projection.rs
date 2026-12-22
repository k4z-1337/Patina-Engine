//! Projection constraints shared by Problems, Play and both export targets.
use super::{COMPONENT, DESTRUCTIBLE, ExportIssue, TILE_COMPONENT};
use engine_core::GridProjection;
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneSdkError, document::SpaceRefusal,
    starter,
};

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

fn space_issue(refused: &SpaceRefusal, field: &str) -> Box<ExportIssue> {
    ExportIssue::new(refused.code, field, refused.to_string(), refused.hint).values(
        refused.expected,
        // A string as itself, not in JSON quotes.
        refused
            .got
            .as_str()
            .map_or_else(|| refused.got.to_string(), str::to_owned),
    )
}

/// Why an entity's prefab could not be resolved: it is missing, or it is a 3D one.
pub(super) fn prefab_issue(
    err: &SceneSdkError,
    entity: u64,
    prefab: Option<&str>,
) -> Box<ExportIssue> {
    if let SceneSdkError::Space(refused) = err {
        return space_issue(refused, "scene").at(entity, "");
    }
    ExportIssue::new(
        "export_prefab_resolution",
        "scene",
        err.to_string(),
        "Restore the prefab or update the entity's prefab reference.",
    )
    .at(entity, "")
    .values("a registered prefab", prefab.unwrap_or("unresolved"))
}

/// Refuses a 3D map, which no player draws yet. Every host asks this before it looks for a
/// player, so the reason is the same whether one is installed or not.
///
/// # Errors
/// For a 3D map, or one whose space cannot be read.
pub fn check_space(doc: &SceneDocument) -> Result<(), Box<ExportIssue>> {
    doc.require_2d().map_err(|err| match &err {
        SceneSdkError::Space(refused) => space_issue(refused, &format!("scene{}", refused.path)),
        other => ExportIssue::new(
            "scene_space_invalid",
            "scene/properties/space",
            other.to_string(),
            "Use a 2D map.",
        ),
    })
}

/// Validate the saved game camera and reject combinations that a client cannot
/// faithfully display. A temporary editor view never changes this decision.
pub fn check_projection(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<(), Box<ExportIssue>> {
    check_space(doc)?;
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
        let components = entry
            .resolve_components(registry, prefabs)
            .map_err(|err| prefab_issue(&err, id.0, entry.prefab.as_deref()))?;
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
