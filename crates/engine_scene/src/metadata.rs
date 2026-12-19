//! Registered scene-document properties shared by the streaming runtime and scene authoring.
use crate::{
    FieldKind, FieldSpec, SCENE_SCHEMA_VERSION, SceneDocument, SceneSdkError, registry::JsonField,
    viewport::GridProjection,
};
use serde_json::{Value, json};

pub const SCENE_ID: FieldSpec = FieldSpec {
    name: "scene_id",
    label: "Persistent scene ID",
    category: "Streaming",
    tooltip: "Stable save identity within the area. Assign before shipping to keep saves valid when a scene asset moves.",
    default_value: || Value::Null,
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "scene.properties.scene_id",
        schema: || json!({"type":"string","pattern":"\\S"}),
        validate: |v| {
            v.as_str()
                .filter(|id| !id.trim().is_empty())
                .map(|_| ())
                .ok_or_else(|| "expected a nonempty scene ID string".to_owned())
        },
    }),
};

const ORTHOGONAL: &str = "orthogonal";
const ISOMETRIC: &str = "isometric_2_to_1";

/// Authored projection shared by Play and exported games. The edit view has its own history.
pub const GAME_PROJECTION: FieldSpec = FieldSpec {
    name: "game_projection",
    label: "Game projection",
    category: "Map",
    tooltip: "Choose orthogonal (top down, the default) or isometric_2_to_1 (diamond isometric) for Play and export. The editor view can use either projection independently.",
    default_value: || json!(ORTHOGONAL),
    step: None,
    hidden: false,
    kind: FieldKind::Enum(&[ORTHOGONAL, ISOMETRIC]),
};

/// The v2 reader always played top down. Do not reinterpret a custom property with the
/// same name as a request for diamond projection on opening or upgrading an older map.
pub(crate) fn read_game_projection(
    version: u32,
    value: Option<&Value>,
) -> Result<GridProjection, SceneSdkError> {
    if version > SCENE_SCHEMA_VERSION {
        return Err(SceneSdkError::UnsupportedSchemaVersion {
            found: version,
            max_supported: SCENE_SCHEMA_VERSION,
        });
    }
    let Some(value) = value else {
        return Ok(GridProjection::Orthogonal);
    };
    match value.as_str() {
        Some(ORTHOGONAL) => Ok(GridProjection::Orthogonal),
        Some(ISOMETRIC) if version >= 3 => Ok(GridProjection::Isometric2to1),
        _ => Err(SceneSdkError::ValidationFailed {
            component: "scene.properties".into(),
            field: GAME_PROJECTION.name.into(),
            reason: if version < 3 {
                "Older maps play in `orthogonal`. Move the conflicting property to a different key before upgrading, then set the game projection in the upgraded map.".into()
            } else {
                "Expected the string `orthogonal` or `isometric_2_to_1`. Remove the property to use the default.".into()
            },
        }),
    }
}

pub const FIELDS: &[FieldSpec] = &[
    SCENE_ID,
    GAME_PROJECTION,
    crate::camera_shakes::PROPERTY,
    #[cfg(feature = "accessibility")]
    crate::menu_access::PROPERTY,
    #[cfg(feature = "accessibility")]
    crate::menu_cue_sounds::PROPERTY,
    #[cfg(feature = "terrain")]
    crate::terrain::PROPERTY,
    #[cfg(feature = "nav")]
    crate::navigation::PROPERTY,
    #[cfg(feature = "net")]
    crate::net::PROPERTY,
];

pub fn validate(field: &str, value: Option<&Value>) -> Result<(), SceneSdkError> {
    if field.trim().is_empty() {
        return Err(SceneSdkError::ValidationFailed {
            component: "scene.properties".into(),
            field: field.into(),
            reason: "expected a nonempty property name".into(),
        });
    }
    if let Some(value) = value
        && let Some(spec) = FIELDS.iter().find(|spec| spec.name == field)
    {
        spec.validate("scene.properties", value)?;
    }
    Ok(())
}

impl SceneDocument {
    /// Projection used by Play and exported games. An absent property selects top down.
    /// Reject unknown and conflicting values even when a host deserialized the scene directly.
    pub fn game_projection(&self) -> Result<GridProjection, SceneSdkError> {
        read_game_projection(
            self.schema_version,
            self.properties.get(GAME_PROJECTION.name),
        )
    }

    /// Validate the authored value and any layer references against this document.
    pub(crate) fn validate_property_edit(
        &self,
        field: &str,
        value: Option<&Value>,
    ) -> Result<(), SceneSdkError> {
        // Even no-op set/remove requests are invalid. A missing marker is a
        // deliberate representation for existing 2D documents.
        if field == "space" {
            return Err(SceneSdkError::Space(Box::new(
                crate::document::SpaceRefusal {
                    code: "scene_space_immutable",
                    path: "/properties/space".into(),
                    expected: "no space edit on an existing scene",
                    got: value.cloned().unwrap_or(Value::Null),
                    hint: "Choose the coordinate space when creating a new scene.",
                },
            )));
        }
        #[cfg(feature = "nav")]
        if field == crate::navigation::PROPERTY.name
            && let Some(value) = value
        {
            return crate::navigation::SceneNav::from_value(self, value)
                .map(|_| ())
                .map_err(|reason| SceneSdkError::ValidationFailed {
                    component: "scene.properties".into(),
                    field: field.into(),
                    reason,
                });
        }
        validate(field, value)
    }

    /// Stable for renamed assets with an authored scene_id. Older content uses its logical
    /// path in the manifest, before content hashing or cache busting.
    pub fn persistent_key<'a>(&'a self, logical_path: &'a str) -> Result<&'a str, SceneSdkError> {
        match self.properties.get("scene_id") {
            None => Ok(logical_path),
            Some(id) => {
                validate("scene_id", Some(id))?;
                Ok(id.as_str().expect("validated scene ID string"))
            }
        }
    }
}
