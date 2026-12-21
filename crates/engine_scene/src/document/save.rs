//! Ordinary Save preserves the destination's schema. New documents, recovery copies and
//! reviewed upgrades use the current writer. Never change the open document to save a copy.

use super::space::{
    Owner, PREFAB_SPACE_VERSION, SCENE_SPACE_VERSION, check_reserved, read_prefab_space,
    read_scene_space, reserved,
};
use super::{
    PREFAB_SCHEMA_VERSION, PrefabDocument, SCENE_SCHEMA_VERSION, SceneDocument, SceneEntityId,
    SceneSdkError, TILE_FILTER,
};
use crate::metadata::{GAME_PROJECTION, read_game_projection};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

// Read the version, space, game projection and old targets. Skip all map tile data, and
// leave extensions with the same name elsewhere (e.g. a prefab's "entities") alone.
#[derive(Deserialize)]
struct SavedMap {
    #[serde(default = "unversioned_map", deserialize_with = "saved_version")]
    schema_version: u32,
    #[serde(default)]
    properties: SavedProperties,
    #[serde(default)]
    entities: BTreeMap<SceneEntityId, SavedEntity>,
}

#[derive(Default, Deserialize)]
struct SavedProperties {
    #[serde(default, deserialize_with = "present_value")]
    space: Option<Value>,
    #[serde(default, deserialize_with = "present_value")]
    game_projection: Option<Value>,
}

// An explicit null is a conflicting value. Only a missing field selects the default.
fn present_value<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(de).map(Some)
}

// Match engine_upgrade::version_field. An integer beyond the schema's width still
// identifies a future file. Never truncate it or mistake it for a malformed marker.
fn saved_version<'de, D: serde::Deserializer<'de>>(de: D) -> Result<u32, D::Error> {
    u64::deserialize(de).map(|v| u32::try_from(v).unwrap_or(u32::MAX))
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
    #[serde(deserialize_with = "saved_version")]
    schema_version: u32,
    #[serde(default, deserialize_with = "present_value")]
    space: Option<Value>,
    #[serde(default)]
    components: SavedComponents,
}

#[derive(Default)]
struct SavedComponents {
    filter: Option<Value>,
    conflict: Option<(&'static str, Value)>,
}

impl<'de> Deserialize<'de> for SavedComponents {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        // Inspect one record at a time. Keep just the two fields Save may need,
        // including nulls, until the destination's version is known.
        let mut fields = BTreeMap::<String, Value>::deserialize(de)?;
        Ok(Self {
            filter: fields.remove(TILE_FILTER),
            conflict: reserved(|key| fields.get(key)).map(|(k, v)| (k, v.clone())),
        })
    }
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
fn previous(path: &Path) -> Result<Option<String>, SceneSdkError> {
    let destination =
        super::replacement_destination(path).map_err(|e| SceneSdkError::Io(e.to_string()))?;
    super::read_regular_text(&destination, engine_upgrade::fs::MAX_UPGRADE_FILE_BYTES).map_err(
        |e| {
            SceneSdkError::Io(format!(
                "Cannot check {} before saving: {e}",
                path.display()
            ))
        },
    )
}

impl SceneDocument {
    // Direct serde callers can supply a raw legacy document. Let the real
    // reader migrate it in memory before adapting to the destination version.
    pub(super) fn current_for_save(&self) -> Result<Cow<'_, Self>, SceneSdkError> {
        if self.schema_version == SCENE_SCHEMA_VERSION {
            return Ok(Cow::Borrowed(self));
        }
        Self::from_json(&self.to_json_pretty()?).map(Cow::Owned)
    }

    /// Serialize for a normal save over the map whose checked disk contents are `original`.
    /// Keep the destination version. Authoring the game projection requires version 3.
    /// A painted target or a filter override inheriting its target requires version 2.
    pub fn to_json_for_save(&self, original: &str) -> Result<String, SceneSdkError> {
        self.save_text(Owner::Scene.saved(original)?)
    }

    fn save_text(&self, original: SavedMap) -> Result<String, SceneSdkError> {
        let found = original.schema_version;
        let marker = original.properties.space.as_ref();
        read_scene_space(found, marker)?;
        if found < SCENE_SPACE_VERSION {
            for (id, record) in &original.entities {
                if let Some((key, value)) = &record.components.conflict {
                    check_reserved(Some((key, value)), Some(&id.0.to_string()))?;
                }
            }
        }
        let current = self.current_for_save()?;
        current.space()?;
        Owner::Scene.same_marker(marker, current.properties.get("space"))?;
        let previous = original.properties.game_projection.as_ref();
        read_game_projection(found, previous)?;
        if found == SCENE_SCHEMA_VERSION {
            return current.to_json_pretty();
        }
        current.game_projection()?;
        // Never introduce a v3 property into an older map or silently discard it, even
        // when the author explicitly chose the default. Existing orthogonal keys survive.
        if found < 3
            && let Some(value) = current.properties.get(GAME_PROJECTION.name)
            && Some(value) != previous
        {
            return Err(SceneSdkError::UpgradeRequired {
                path: format!("/properties/{}", GAME_PROJECTION.name),
                found,
                required: 3,
            });
        }
        let mut copy = current.into_owned();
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
            Some(saved) => self.to_json_for_save(&saved),
            None => self.current_for_save()?.to_json_pretty(),
        }
    }
}

impl PrefabDocument {
    fn current_for_save(&self) -> Result<Cow<'_, Self>, SceneSdkError> {
        if self.schema_version == PREFAB_SCHEMA_VERSION {
            return Ok(Cow::Borrowed(self));
        }
        Self::from_json(&self.to_json_pretty()?).map(Cow::Owned)
    }

    /// As [`SceneDocument::to_json_for_save`] for an existing prefab.
    pub fn to_json_for_save(&self, original: &str) -> Result<String, SceneSdkError> {
        self.save_text(Owner::Prefab.saved(original)?)
    }

    fn save_text(&self, original: SavedPrefab) -> Result<String, SceneSdkError> {
        let found = original.schema_version;
        let marker = original.space.as_ref();
        read_prefab_space(found, marker)?;
        if found < PREFAB_SPACE_VERSION
            && let Some((key, value)) = &original.components.conflict
        {
            check_reserved(Some((key, value)), None)?;
        }
        let current = self.current_for_save()?;
        current.space()?;
        Owner::Prefab.same_marker(marker, current.extra.get("space"))?;
        if found == PREFAB_SCHEMA_VERSION {
            return current.to_json_pretty();
        }
        let mut copy = current.into_owned();
        copy.schema_version = found;
        if found < 2 {
            old_filter(
                copy.components.get_mut(TILE_FILTER),
                false,
                Some(&original.components),
                found,
                || format!("/components/{TILE_FILTER}/target"),
            )?;
        }
        copy.to_json_pretty()
    }

    #[cfg(not(target_family = "wasm"))]
    pub(super) fn save_text_at(&self, path: &Path) -> Result<String, SceneSdkError> {
        match previous(path)? {
            Some(saved) => self.to_json_for_save(&saved),
            None => self.current_for_save()?.to_json_pretty(),
        }
    }
}
