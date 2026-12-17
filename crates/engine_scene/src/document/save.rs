//! Ordinary Save preserves the destination's schema. New documents, recovery copies and
//! reviewed upgrades use the current writer. Never change the open document to save a copy.

use super::{
    PrefabDocument, SCENE_SCHEMA_VERSION, SceneDocument, SceneEntityId, SceneSdkError, TILE_FILTER,
};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

// Read just the version and the old targets. In particular, skip all map tile data, and
// leave extensions with the same name elsewhere (e.g. a prefab's "entities") alone.
#[derive(Deserialize)]
struct SavedMap {
    #[serde(default = "unversioned_map")]
    schema_version: u32,
    #[serde(default)]
    entities: BTreeMap<SceneEntityId, SavedEntity>,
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

fn old_version(found: u32) -> Result<bool, SceneSdkError> {
    if found > SCENE_SCHEMA_VERSION {
        return Err(SceneSdkError::UnsupportedSchemaVersion {
            found,
            max_supported: SCENE_SCHEMA_VERSION,
        });
    }
    Ok(found < 2)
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
    /// Existing versions 0 and 1 stay readable by the originating build. A painted target or
    /// a filter override inheriting its target requires a reviewed project upgrade first.
    pub fn to_json_for_save(&self, original: &str) -> Result<String, SceneSdkError> {
        self.save_text(serde_json::from_str(original)?)
    }

    fn save_text(&self, original: SavedMap) -> Result<String, SceneSdkError> {
        if !old_version(original.schema_version)? {
            return self.to_json_pretty();
        }
        let mut copy = self.clone();
        copy.schema_version = original.schema_version;
        for (id, record) in &mut copy.entities {
            old_filter(
                record.components.get_mut(TILE_FILTER),
                record.prefab.is_some(),
                original.entities.get(id).map(|entity| &entity.components),
                original.schema_version,
                || format!("/entities/{}/components/{TILE_FILTER}/target", id.0),
            )?;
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
        if !old_version(original.schema_version)? {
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
