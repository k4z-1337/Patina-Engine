//! Ordinary Save preserves the destination's schema. New documents, recovery copies and
//! reviewed upgrades use the current writer. Never change the open document to save a copy.

use super::{
    PREFAB_SCHEMA_VERSION, PrefabDocument, SCENE_SCHEMA_VERSION, SceneDocument, SceneEntityId,
    SceneSdkError, TILE_FILTER,
};
use crate::metadata::{GAME_PROJECTION, read_game_projection};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

// Read just the version, game projection and old targets. Skip all map tile data, and
// leave extensions with the same name elsewhere (e.g. a prefab's "entities") alone.
#[derive(Deserialize)]
struct SavedMap {
    #[serde(default = "unversioned_map")]
    schema_version: u32,
    #[serde(default)]
    properties: SavedProperties,
    #[serde(default)]
    entities: BTreeMap<SceneEntityId, SavedEntity>,
}

#[derive(Default, Deserialize)]
struct SavedProperties {
    #[serde(default, deserialize_with = "present_projection")]
    game_projection: Option<Value>,
}

// An explicit null is a conflicting value. Only a missing field selects the default.
fn present_projection<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(de).map(Some)
}

const fn unversioned_map() -> u32 {
    1
}

#[derive(Deserialize)]
struct SavedEntity {
    components: SavedComponents,
}

#[derive(Deserialize)]
struct SavedPrefab {
    schema_version: u32,
    #[serde(default)]
    components: SavedComponents,
}

#[derive(Default, Deserialize)]
struct SavedComponents {
    #[serde(rename = "engine.tile_surface_filter")]
    filter: Option<Value>,
}

// The default target was synthesized by the v1 reader. Keep an explicitly stored
// equivalent key, including in a sparse override. Never convert painted_map to entity.
fn old_filter(
    filter: Option<&mut Value>,
    prefab_instance: bool,
    original: Option<&SavedComponents>,
    found: u32,
    path: impl FnOnce() -> String,
) -> Result<(), SceneSdkError> {
    let Some(fields) = filter.and_then(Value::as_object_mut) else {
        return Ok(());
    };
    // A new sparse override inherits the prefab's target, which can be painted_map.
    // The legacy reader would pin it to entity on reopen, losing that inheritance.
    let target = fields.get("target");
    if (prefab_instance && target.is_none()) || target.is_some_and(|t| t == "painted_map") {
        return Err(SceneSdkError::UpgradeRequired {
            path: path(),
            found,
            required: 2,
        });
    }
    let Some(target) = target else {
        return Ok(());
    };
    if target != "entity" {
        return Err(SceneSdkError::ValidationFailed {
            component: TILE_FILTER.to_owned(),
            field: "target".to_owned(),
            reason: format!("Unknown target {target} at {}. Choose `entity`.", path()),
        });
    }
    if original
        .and_then(|o| o.filter.as_ref())
        .and_then(|f| f.get("target"))
        .is_none()
    {
        fields.remove("target");
    }
    Ok(())
}

/// Save As and direct SDK saves can have no recorded baseline. Check the destination
// that the writer actually reaches, including through a newly created parent directory.
// Use the same per-file limit as the upgrade inspector before parsing its schema.
#[cfg(not(target_family = "wasm"))]
fn previous<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Option<T>, SceneSdkError> {
    let destination =
        super::replacement_destination(path).map_err(|e| SceneSdkError::Io(e.to_string()))?;
    super::read_regular_text(&destination, engine_upgrade::fs::MAX_UPGRADE_FILE_BYTES)
        .map_err(|e| {
            SceneSdkError::Io(format!(
                "Cannot check {} before saving: {e}",
                path.display()
            ))
        })?
        .map(|text| serde_json::from_str(&text).map_err(SceneSdkError::from))
        .transpose()
}

impl SceneDocument {
    /// Serialize for a normal save over the map whose checked disk contents are `original`.
    /// Keep the destination version. Authoring the game projection requires version 3.
    /// A painted target or a filter override inheriting its target requires version 2.
    pub fn to_json_for_save(&self, original: &str) -> Result<String, SceneSdkError> {
        self.save_text(serde_json::from_str(original)?)
    }

    fn save_text(&self, original: SavedMap) -> Result<String, SceneSdkError> {
        let found = original.schema_version;
        let previous = original.properties.game_projection.as_ref();
        read_game_projection(found, previous)?;
        if found == SCENE_SCHEMA_VERSION {
            return self.to_json_pretty();
        }
        self.game_projection()?;
        // Never introduce a v3 property into an older map or silently discard it, even
        // when the author explicitly chose the default. Existing orthogonal keys survive.
        if let Some(value) = self.properties.get(GAME_PROJECTION.name)
            && Some(value) != previous
        {
            return Err(SceneSdkError::UpgradeRequired {
                path: format!("/properties/{}", GAME_PROJECTION.name),
                found,
                required: 3,
            });
        }
        let mut copy = self.clone();
        copy.schema_version = found;
        if found < 2 {
            for (id, record) in &mut copy.entities {
                old_filter(
                    record.components.get_mut(TILE_FILTER),
                    record.prefab.is_some(),
                    original.entities.get(id).map(|entity| &entity.components),
                    found,
                    || format!("/entities/{}/components/{TILE_FILTER}/target", id.0),
                )?;
            }
        }
        copy.to_json_pretty()
    }

    #[cfg(not(target_family = "wasm"))]
    pub(super) fn save_text_at(&self, path: &Path) -> Result<String, SceneSdkError> {
        match previous(path)? {
            Some(saved) => self.save_text(saved),
            None => self.to_json_pretty(),
        }
    }
}

impl PrefabDocument {
    /// As [`SceneDocument::to_json_for_save`] for an existing prefab.
    pub fn to_json_for_save(&self, original: &str) -> Result<String, SceneSdkError> {
        self.save_text(serde_json::from_str(original)?)
    }

    fn save_text(&self, original: SavedPrefab) -> Result<String, SceneSdkError> {
        if original.schema_version > PREFAB_SCHEMA_VERSION {
            return Err(SceneSdkError::UnsupportedSchemaVersion {
                found: original.schema_version,
                max_supported: PREFAB_SCHEMA_VERSION,
            });
        }
        if original.schema_version == PREFAB_SCHEMA_VERSION {
            return self.to_json_pretty();
        }
        let mut copy = self.clone();
        copy.schema_version = original.schema_version;
        old_filter(
            copy.components.get_mut(TILE_FILTER),
            false,
            Some(&original.components),
            original.schema_version,
            || format!("/components/{TILE_FILTER}/target"),
        )?;
        copy.to_json_pretty()
    }

    #[cfg(not(target_family = "wasm"))]
    pub(super) fn save_text_at(&self, path: &Path) -> Result<String, SceneSdkError> {
        match previous(path)? {
            Some(saved) => self.save_text(saved),
            None => self.to_json_pretty(),
        }
    }
}
