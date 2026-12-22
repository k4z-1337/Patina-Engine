//! Authored space is a file-format choice. Opening, reviewing and saving a document
//! must agree on it, even in hosts with no 3D renderer or component registrations.

use super::{
    PREFAB_SCHEMA_VERSION, PrefabDocument, SCENE_SCHEMA_VERSION, SceneDocument, SceneSdkError,
};
use crate::registry::{FieldDetail, FieldRefusal};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{DeserializeOwned, DeserializeSeed, Error as _, MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;

/// The coordinate space chosen when creating a scene or prefab.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Space {
    /// Existing 2D coordinates, including diamond-isometric maps.
    #[default]
    #[serde(rename = "2d")]
    TwoD,
    /// Three-dimensional world coordinates.
    #[serde(rename = "3d")]
    ThreeD,
}

impl std::fmt::Display for Space {
    /// As serialized: `2d` or `3d`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TwoD => "2d",
            Self::ThreeD => "3d",
        })
    }
}

/// A conflicting or malformed serialized field. Keep the JSON value for callers that
/// want to present or diagnose the refusal without parsing a human-readable message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, thiserror::Error)]
#[error("{code} at {path}. Expected {expected}, got {got}. {hint}")]
pub struct SpaceRefusal {
    /// Stable diagnostic code.
    pub code: &'static str,
    /// JSON pointer within the document.
    pub path: String,
    /// What the document version accepts.
    pub expected: &'static str,
    /// Original field value, or null for a proposed removal.
    pub got: Value,
    /// Action the caller can take without discarding data.
    pub hint: &'static str,
}

const LEGACY: &str = "legacy_space_conflict";

// These thresholds must stay fixed when later versions add other features.
pub(crate) const SCENE_SPACE_VERSION: u32 = 4;
pub(crate) const PREFAB_SPACE_VERSION: u32 = 3;

#[derive(Clone, Copy)]
pub(crate) enum Owner {
    Scene,
    Prefab,
}

// Check names as they are decoded, before a Value or BTreeMap could hide a
// collision. Open and Review keep the same tree. Save only needs the keys in
// the current object stack, so it never materializes the arrays of tile data.
// Serde accepts a positional array for a derived struct. Require objects
// at the document and metadata boundaries, even for Save's abbreviated reader.
// Arbitrary extension keys, including arrays named "properties", remain opaque.
#[derive(Clone, Copy)]
enum Shape {
    Scene,
    Entities,
    Object,
    Any,
}

#[derive(Clone, Copy)]
struct UniqueKeys<const KEEP: bool>(Shape);

impl<'de, const KEEP: bool> DeserializeSeed<'de> for UniqueKeys<KEEP> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Value, D::Error> {
        match self.0 {
            Shape::Any => de.deserialize_any(self),
            _ => de.deserialize_map(self),
        }
    }
}

impl<'de, const KEEP: bool> Visitor<'de> for UniqueKeys<KEEP> {
    type Value = Value;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Shape::Any => f.write_str("JSON with unique object keys"),
            _ => f.write_str("a JSON object with unique keys"),
        }
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
        let mut fields = serde_json::Map::new();
        while let Some(key) = map.next_key::<String>()? {
            match fields.entry(key) {
                serde_json::map::Entry::Vacant(slot) => {
                    let shape = match (self.0, slot.key().as_str()) {
                        (Shape::Scene, "properties") | (Shape::Entities, _) => Shape::Object,
                        (Shape::Scene, "entities") => Shape::Entities,
                        _ => Shape::Any,
                    };
                    let value = map.next_value_seed(Self(shape))?;
                    slot.insert(if KEEP { value } else { Value::Null });
                }
                serde_json::map::Entry::Occupied(slot) => {
                    return Err(M::Error::custom(format!(
                        "duplicate field `{}`",
                        slot.key()
                    )));
                }
            }
        }
        Ok(if KEEP {
            Value::Object(fields)
        } else {
            Value::Null
        })
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Value, S::Error> {
        let mut items = Vec::new();
        while let Some(value) = seq.next_element_seed(self)? {
            if KEEP {
                items.push(value);
            }
        }
        Ok(if KEEP {
            Value::Array(items)
        } else {
            Value::Null
        })
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E>(self, v: f64) -> Result<Value, E> {
        Ok(v.into())
    }
    fn visit_str<E>(self, v: &str) -> Result<Value, E> {
        Ok(if KEEP { v.into() } else { Value::Null })
    }
}

fn checked_json<const KEEP: bool>(owner: Owner, text: &str) -> serde_json::Result<Value> {
    let mut reader = serde_json::Deserializer::from_str(text);
    let shape = match owner {
        Owner::Scene => Shape::Scene,
        Owner::Prefab => Shape::Object,
    };
    let doc = UniqueKeys::<KEEP>(shape).deserialize(&mut reader)?;
    reader.end()?;
    Ok(doc)
}

impl Owner {
    // Only on a failed read. A newer writer can change the type of any
    // payload field. Read the version independently, wherever it appears.
    // The derived visitor rejects a repeated schema_version as ambiguous.
    fn future_version(self, text: &str) -> Option<u64> {
        #[derive(Deserialize)]
        struct Header {
            schema_version: u64,
        }
        if !text.trim_start().starts_with('{') {
            return None;
        }
        let header: Header = serde_json::from_str(text).ok()?;
        (header.schema_version > u64::from(self.current())).then_some(header.schema_version)
    }

    pub(crate) fn raw(self, text: &str) -> serde_json::Result<Value> {
        checked_json::<true>(self, text).or_else(|error| {
            // Open and the planner both refuse this header before any step,
            // advice or serialization. Never guess at a future payload.
            let version = self.future_version(text).ok_or(error)?;
            Ok(serde_json::json!({"schema_version":version}))
        })
    }

    pub(super) fn saved<T: DeserializeOwned>(self, text: &str) -> Result<T, SceneSdkError> {
        checked_json::<false>(self, text)
            .and_then(|_| serde_json::from_str(text))
            .map_err(|error| match self.future_version(text) {
                Some(version) => SceneSdkError::UnsupportedSchemaVersion {
                    found: u32::try_from(version).unwrap_or(u32::MAX),
                    max_supported: self.current(),
                },
                None => SceneSdkError::from(error),
            })
    }

    pub(super) fn parse(self, text: &str) -> Result<(u32, Value), SceneSdkError> {
        let mut raw = self.raw(text)?;
        let version = self.version(&raw).map_err(serde_json::Error::custom)?;
        self.check_source(version, &mut raw, text)?;
        Ok((version, raw))
    }

    pub(crate) fn check_source(
        self,
        version: u32,
        raw: &mut Value,
        text: &str,
    ) -> Result<(), SceneSdkError> {
        // Check future versions before looking at any authored fields. Keep the original
        // numeric value for both the diagnostic and the reviewed writer.
        if version <= self.current() {
            super::numbers::restore_floats(raw, text)?;
        }
        self.check_raw(version, raw)
    }

    pub(crate) fn version(self, doc: &Value) -> Result<u32, String> {
        if !doc.is_object() {
            return Err(match self {
                Self::Scene => "The map is not a JSON object.",
                Self::Prefab => "The prefab is not a JSON object.",
            }
            .into());
        }
        if matches!(self, Self::Prefab) && doc.get("schema_version").is_none() {
            return Err("The prefab has no `schema_version`.".into());
        }
        // Original maps without a version use schema 1.
        engine_upgrade::version_field(doc, "schema_version", 1)
    }

    pub(crate) const fn current(self) -> u32 {
        match self {
            Self::Scene => SCENE_SCHEMA_VERSION,
            Self::Prefab => PREFAB_SCHEMA_VERSION,
        }
    }

    const fn path(self) -> &'static str {
        match self {
            Self::Scene => "/properties/space",
            Self::Prefab => "/space",
        }
    }

    const fn legacy(self, version: u32) -> bool {
        version
            < match self {
                Self::Scene => SCENE_SPACE_VERSION,
                Self::Prefab => PREFAB_SPACE_VERSION,
            }
    }

    fn read(self, version: u32, value: Option<&Value>) -> Result<Space, SceneSdkError> {
        if version > self.current() {
            return Err(SceneSdkError::UnsupportedSchemaVersion {
                found: version,
                max_supported: self.current(),
            });
        }
        let Some(value) = value else {
            return Ok(Space::TwoD);
        };
        if value == "2d" {
            return Ok(Space::TwoD);
        }
        let (code, expected, hint) = if self.legacy(version) {
            (
                LEGACY,
                "an absent key or \"2d\"",
                "Move the conflicting key aside before upgrading. Older files are always 2D.",
            )
        } else if value == "3d" {
            return Ok(Space::ThreeD);
        } else {
            (
                match self {
                    Self::Scene => "scene_space_invalid",
                    Self::Prefab => "prefab_space_invalid",
                },
                "an absent key, \"2d\" or \"3d\"",
                "Restore the original space from a known good copy. A missing key means 2D.",
            )
        };
        Err(SceneSdkError::Space(Box::new(SpaceRefusal {
            code,
            path: self.path().into(),
            expected,
            got: value.clone(),
            hint,
        })))
    }

    /// Do not let a Save As or a stale draft add or strip even a default-valued marker.
    pub(super) fn same_marker(
        self,
        original: Option<&Value>,
        proposed: Option<&Value>,
    ) -> Result<(), SceneSdkError> {
        if original == proposed {
            return Ok(());
        }
        let (component, spec, detail) = match self {
            Self::Scene => (
                "scene.properties",
                &crate::metadata::SPACE,
                FieldDetail::SceneSpaceImmutable,
            ),
            Self::Prefab => (
                "prefab",
                &crate::metadata::PREFAB_SPACE,
                FieldDetail::PrefabSpaceImmutable,
            ),
        };
        Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
            component: component.into(),
            field: spec.name.into(),
            index: None,
            kind: spec.kind,
            detail,
            got: proposed.cloned().unwrap_or(Value::Null),
            cause: None,
        })))
    }

    /// Refuses a 3D document where only 2D ones can be edited or played.
    fn require_2d(self, space: Space) -> Result<(), SceneSdkError> {
        if space == Space::TwoD {
            return Ok(());
        }
        Err(SceneSdkError::Space(Box::new(SpaceRefusal {
            code: match self {
                Self::Scene => "scene_space_unsupported",
                Self::Prefab => "prefab_space_unsupported",
            },
            path: self.path().into(),
            expected: "an absent key or \"2d\"",
            got: Value::from("3d"),
            #[cfg(feature = "mesh3d")]
            hint: "Patina edits and plays 3D maps and prefabs, but does not export, pin or stream them yet. The file is unchanged. Use a 2D one here.",
            #[cfg(not(feature = "mesh3d"))]
            hint: "Patina edits 3D maps and prefabs, but does not play, export or stream them yet. The file is unchanged. Use a 2D one here.",
        })))
    }

    /// Check the original keys before any adjacent migration changes another field.
    pub(crate) fn check_raw(self, version: u32, doc: &Value) -> Result<(), SceneSdkError> {
        self.read(version, doc.pointer(self.path()))?;
        if self.legacy(version) {
            match self {
                Self::Scene => {
                    if let Some(entities) = doc.get("entities").and_then(Value::as_object) {
                        for (id, record) in entities {
                            if let Some(components) = record.get("components") {
                                check_reserved(reserved(|k| components.get(k)), Some(id))?;
                            }
                        }
                    }
                }
                Self::Prefab => {
                    if let Some(components) = doc.get("components") {
                        check_reserved(reserved(|k| components.get(k)), None)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Read the versioned `properties.space` marker without requiring component registration.
pub fn read_scene_space(version: u32, value: Option<&Value>) -> Result<Space, SceneSdkError> {
    Owner::Scene.read(version, value)
}

/// Read the versioned root `space` marker of a prefab.
pub fn read_prefab_space(version: u32, value: Option<&Value>) -> Result<Space, SceneSdkError> {
    Owner::Prefab.read(version, value)
}

// Only these exact paths changed meaning. A plugin's own scale_z, for example, is unrelated.
pub(super) fn reserved<'a>(
    get: impl Fn(&str) -> Option<&'a Value>,
) -> Option<(&'static str, &'a Value)> {
    if let Some(transform) = get("engine.transform") {
        if let Some(value) = transform.get("rotation_xyzw") {
            return Some(("engine.transform/rotation_xyzw", value));
        }
        if let Some(value) = transform.get("scale_z") {
            return Some(("engine.transform/scale_z", value));
        }
    }
    [
        "engine.camera3d",
        "engine.light3d",
        "engine.mesh3d",
        "engine.linear_motion3d",
        "engine.overlay2d",
    ]
    .into_iter()
    .find_map(|key| get(key).map(|v| (key, v)))
}

pub(super) fn check_reserved(
    conflict: Option<(&str, &Value)>,
    entity: Option<&str>,
) -> Result<(), SceneSdkError> {
    let Some((field, value)) = conflict else {
        return Ok(());
    };
    let path = match entity {
        Some(id) => {
            let key = id.replace('~', "~0").replace('/', "~1");
            format!("/entities/{key}/components/{field}")
        }
        None => format!("/components/{field}"),
    };
    Err(SceneSdkError::Space(Box::new(SpaceRefusal {
        code: LEGACY,
        path,
        expected: "no reserved field or component in this older version",
        got: value.clone(),
        hint: "Move this extension aside before upgrading. Add 3D data only to a new 3D document.",
    })))
}

impl SceneDocument {
    /// Create an empty 3D scene. The required tile-size slot is unused in this space.
    pub fn new_3d(name: impl Into<String>) -> Self {
        let mut doc = Self::new_template(name, 32);
        doc.tile_layers.clear();
        doc.properties.insert("space".into(), "3d".into());
        doc
    }

    /// Check even raw deserialized maps before treating a legacy extension as engine data.
    pub fn space(&self) -> Result<Space, SceneSdkError> {
        let space = read_scene_space(self.schema_version, self.properties.get("space"))?;
        if self.schema_version < SCENE_SPACE_VERSION {
            for (id, record) in &self.entities {
                if let Some(field) = reserved(|k| record.components.get(k)) {
                    check_reserved(Some(field), Some(&id.0.to_string()))?;
                }
            }
        }
        Ok(space)
    }

    /// Refuses a 3D scene with `scene_space_unsupported`. Every host that edits, plays or
    /// exports a scene resolves it as 2D until the 3D components exist, so each asks this
    /// first rather than reading 3D data as 2D.
    ///
    /// # Errors
    /// For a 3D scene, or as [`Self::space`].
    pub fn require_2d(&self) -> Result<(), SceneSdkError> {
        Owner::Scene.require_2d(self.space()?)
    }

    /// Refuses a scene that cannot stand in for an open one in `space`, as its crash-recovery
    /// copy does: a scene never changes space. A 3D one is refused in 2D as
    /// [`Self::require_2d`] refuses it, and a 2D one in 3D with `scene_space_mismatch`.
    ///
    /// # Errors
    /// For a scene of the other space, or as [`Self::space`].
    pub fn require_space(&self, space: Space) -> Result<(), SceneSdkError> {
        if space == Space::TwoD {
            return self.require_2d();
        }
        if self.space()? == space {
            return Ok(());
        }
        Err(SceneSdkError::Space(Box::new(SpaceRefusal {
            code: "scene_space_mismatch",
            path: Owner::Scene.path().into(),
            expected: "\"3d\"",
            got: Value::from("2d"),
            hint: "This is a 2D map, and the open one is 3D. A map's space is chosen when it is created. Open the 2D map on its own instead.",
        })))
    }

    /// The schema version a content fingerprint records for this scene. Version 4 only added
    /// the space, and a 2D scene plays as its version 3 equivalent did, so fingerprints taken
    /// before it still match. A 3D scene, or any other version, records its own.
    #[must_use]
    pub fn fingerprint_version(&self) -> u32 {
        if self.schema_version == SCENE_SPACE_VERSION && matches!(self.space(), Ok(Space::TwoD)) {
            SCENE_SPACE_VERSION - 1
        } else {
            self.schema_version
        }
    }
}

/// The authored content a replay fingerprint covers: `scene`, and `prefabs` in ID order, each
/// with its [`SceneDocument::fingerprint_version`]. Studio's pins and the MCP debugger's both
/// digest this, so a pin recorded before a version that changed no 2D gameplay still verifies.
///
/// # Errors
/// If a document cannot be written as JSON.
pub fn fingerprint_content(
    scene: &SceneDocument,
    prefabs: &crate::PrefabRegistry,
) -> Result<Value, SceneSdkError> {
    let json = SceneSdkError::Json;
    let mut authored = serde_json::to_value(scene).map_err(json)?;
    authored["schema_version"] = Value::from(scene.fingerprint_version());
    let prefabs = prefabs
        .iter()
        .map(|prefab| {
            // Before version 3 prefabs were read with serde_json's fast float parser, which can
            // land one step from a long decimal. Maps never were. Digest the numbers it gave.
            let text = serde_json::to_string(prefab).map_err(json)?;
            let mut value: Value = serde_json::from_str(&text).map_err(json)?;
            value["schema_version"] = Value::from(prefab.fingerprint_version());
            Ok(value)
        })
        .collect::<Result<Vec<_>, SceneSdkError>>()?;
    Ok(serde_json::json!({"scene": authored, "prefabs": prefabs}))
}

/// Refuses a 3D scene that holds tile layers: nothing in 3D reads or edits them, so they could
/// not be seen or removed in Patina.
pub(super) fn refuse_tile_layers(doc: &SceneDocument) -> Result<(), SceneSdkError> {
    if doc.tile_layers.is_empty() {
        return Ok(());
    }
    Err(SceneSdkError::Space(Box::new(SpaceRefusal {
        code: "space_unsupported",
        path: "/tile_layers".into(),
        expected: "no tile layers in a 3D map",
        got: Value::from(u64::try_from(doc.tile_layers.len()).unwrap_or(u64::MAX)),
        hint: "Tiles are for 2D maps. Remove tile_layers from the file, or keep them in a 2D map.",
    })))
}

impl PrefabDocument {
    /// Create an empty 3D prefab without adding implicit components.
    pub fn new_3d(
        prefab_id: impl Into<String>,
        display_name: impl Into<String>,
        category: impl Into<String>,
    ) -> Self {
        let mut prefab = Self::new(prefab_id, display_name, category);
        prefab.extra.insert("space".into(), "3d".into());
        prefab
    }

    /// Check the prefab's authored space without consulting the consuming scene.
    pub fn space(&self) -> Result<Space, SceneSdkError> {
        let space = read_prefab_space(self.schema_version, self.extra.get("space"))?;
        if self.schema_version < PREFAB_SPACE_VERSION {
            check_reserved(reserved(|k| self.components.get(k)), None)?;
        }
        Ok(space)
    }

    /// As [`SceneDocument::require_2d`], with `prefab_space_unsupported`.
    ///
    /// # Errors
    /// For a 3D prefab, or as [`Self::space`].
    pub fn require_2d(&self) -> Result<(), SceneSdkError> {
        Owner::Prefab.require_2d(self.space()?)
    }

    /// Refuses a prefab that a document in `space` cannot use: a prefab works only in documents
    /// of its own space. A 3D one in a 2D document is refused as [`Self::require_2d`] refuses
    /// it, and a 2D one in a 3D document with `prefab_space_mismatch`.
    ///
    /// # Errors
    /// For a prefab of the other space, or as [`Self::space`].
    pub fn require_space(&self, space: Space) -> Result<(), SceneSdkError> {
        if space == Space::TwoD {
            return self.require_2d();
        }
        if self.space()? == space {
            return Ok(());
        }
        Err(SceneSdkError::Space(Box::new(SpaceRefusal {
            code: "prefab_space_mismatch",
            path: Owner::Prefab.path().into(),
            expected: "\"3d\"",
            got: Value::from("2d"),
            hint: "A 3D scene takes only prefabs made for 3D, and a prefab's space is chosen when it is created. Use a 3D prefab here.",
        })))
    }

    /// As [`SceneDocument::fingerprint_version`], for the prefab version that added the space.
    #[must_use]
    pub fn fingerprint_version(&self) -> u32 {
        if self.schema_version == PREFAB_SPACE_VERSION && matches!(self.space(), Ok(Space::TwoD)) {
            PREFAB_SPACE_VERSION - 1
        } else {
            self.schema_version
        }
    }
}
