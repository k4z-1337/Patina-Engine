//! Registered scene-document properties shared by the streaming runtime and scene authoring.
use crate::{FieldKind, FieldSpec, SceneDocument, SceneSdkError, registry::JsonField};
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

pub const FIELDS: &[FieldSpec] = &[
    SCENE_ID,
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
    /// Validate the authored value and any layer references against this document.
    pub(crate) fn validate_property_edit(
        &self,
        field: &str,
        value: Option<&Value>,
    ) -> Result<(), SceneSdkError> {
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
