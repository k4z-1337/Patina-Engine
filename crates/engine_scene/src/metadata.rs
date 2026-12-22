//! Registered scene-document properties shared by the streaming runtime and scene authoring.
use crate::{
    ComponentDescriptor, FieldKind, FieldSpec, SCENE_SCHEMA_VERSION, SceneDocument, SceneSdkError,
    document::Space,
    registry::{EditPolicy, FieldDetail, FieldRefusal, JsonField, Spaces},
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
    ..FieldSpec::BASE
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
    ..FieldSpec::BASE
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

/// [`FIELDS`] described as a component's fields are, so the spaces a scene property is used in
/// ([`ComponentDescriptor::field_spaces`], [`ComponentDescriptor::kinds_3d`]) are declared,
/// published and checked the same way. It is not a registered component, and a scene may hold
/// other properties too. Every property is for 2D scenes except `scene_id`, which names the
/// scene in a save. `spaces` is [`Spaces::Any`] so that a property may be used in 3D at all.
pub const PROPERTIES: ComponentDescriptor = ComponentDescriptor {
    stable_id: "scene.properties",
    display_name: "Scene properties",
    category: "Scene",
    fields: FIELDS,
    field_spaces: &[
        (GAME_PROJECTION.name, Spaces::TwoD),
        (crate::camera_shakes::PROPERTY.name, Spaces::TwoD),
        #[cfg(feature = "accessibility")]
        (crate::menu_access::PROPERTY.name, Spaces::TwoD),
        #[cfg(feature = "accessibility")]
        (crate::menu_cue_sounds::PROPERTY.name, Spaces::TwoD),
        #[cfg(feature = "terrain")]
        (crate::terrain::PROPERTY.name, Spaces::TwoD),
        #[cfg(feature = "nav")]
        (crate::navigation::PROPERTY.name, Spaces::TwoD),
        #[cfg(feature = "net")]
        (crate::net::PROPERTY.name, Spaces::TwoD),
    ],
    ..ComponentDescriptor::BASE
};

/// The names of [`Space`]'s variants as serialized, in declaration order.
const SPACE_NAMES: &[&str] = &["2d", "3d"];

/// The scene's coordinate space ([`Space`]): chosen when the scene is created and never changed
/// by an edit ([`EditPolicy::CreationOnly`]). An absent property is `2d`.
pub const SPACE: FieldSpec = FieldSpec {
    name: "space",
    label: "Space",
    category: "Map",
    tooltip: "The coordinate space the scene was created in: 2d or 3d. Chosen when the scene is created; it cannot be changed afterwards.",
    default_value: || json!(Space::default()),
    kind: FieldKind::Enum(SPACE_NAMES),
    edit: EditPolicy::CreationOnly(FieldDetail::SceneSpaceImmutable),
    ..FieldSpec::BASE
};

/// A prefab's coordinate space ([`Space`]), its root `space` key: chosen when the prefab is
/// created and never changed ([`EditPolicy::CreationOnly`]). Prefab version 3 stores it, and a
/// save that would change it is refused; no prefab edit writes root keys.
pub const PREFAB_SPACE: FieldSpec = FieldSpec {
    name: "space",
    label: "Space",
    category: "Prefab",
    tooltip: "The coordinate space the prefab was created in: 2d or 3d. Chosen when the prefab is created; it cannot be changed afterwards.",
    default_value: || json!(Space::default()),
    kind: FieldKind::Enum(SPACE_NAMES),
    edit: EditPolicy::CreationOnly(FieldDetail::PrefabSpaceImmutable),
    ..FieldSpec::BASE
};

/// Scene properties the engine owns that are not yet published in [`FIELDS`]: their edit
/// policy is enforced on every edit, but they are not offered as properties to add and do not
/// appear in discovery. Scene version 4 stores [`SPACE`]; it moves into [`FIELDS`] once a host
/// can create a 3D scene.
pub const RESERVED: &[FieldSpec] = &[SPACE];

/// The scene properties chosen when a scene is created and never changed by an edit afterwards
/// ([`EditPolicy::CreationOnly`]), from [`FIELDS`] and [`RESERVED`], each with the detail its
/// refusal carries. A creator that copies outside data into properties checks these against
/// their specs, since no edit can repair one afterwards.
pub(crate) fn creation_only() -> impl Iterator<Item = (&'static FieldSpec, FieldDetail)> {
    FIELDS
        .iter()
        .chain(RESERVED)
        .filter_map(|spec| match spec.edit {
            EditPolicy::CreationOnly(detail) => Some((spec, detail)),
            EditPolicy::Editable => None,
        })
}

/// [`validate_in`] for a 2D scene.
///
/// # Errors
/// As [`validate_in`].
pub fn validate(field: &str, value: Option<&Value>) -> Result<(), SceneSdkError> {
    validate_in(Space::TwoD, field, value)
}

/// Checks a property's name and its value, if any, in a scene in `space`. A property
/// [`FIELDS`] does not list takes any value; removing one is always allowed here.
///
/// # Errors
/// For an empty name, or as [`ComponentDescriptor::validate_field_in`].
pub fn validate_in(space: Space, field: &str, value: Option<&Value>) -> Result<(), SceneSdkError> {
    if field.trim().is_empty() {
        return Err(SceneSdkError::ValidationFailed {
            component: "scene.properties".into(),
            field: field.into(),
            reason: "expected a nonempty property name".into(),
        });
    }
    if let Some(value) = value
        && PROPERTIES.field(field).is_some()
    {
        PROPERTIES.validate_field_in(space, field, value)?;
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

    /// Validate the authored value and any layer references against this document. A field
    /// whose spec is [`EditPolicy::CreationOnly`] refuses every set and remove, including one
    /// that changes nothing; a stored value still validates ([`validate`]).
    pub(crate) fn validate_property_edit(
        &self,
        field: &str,
        value: Option<&Value>,
    ) -> Result<(), SceneSdkError> {
        if let Some(spec) = FIELDS
            .iter()
            .chain(RESERVED)
            .find(|spec| spec.name == field)
            && let EditPolicy::CreationOnly(detail) = spec.edit
        {
            return Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
                component: "scene.properties".into(),
                field: spec.name.into(),
                index: None,
                kind: spec.kind,
                detail,
                got: value.cloned().unwrap_or(Value::Null),
                cause: None,
            })));
        }
        let space = self.space()?;
        #[cfg(feature = "nav")]
        if field == crate::navigation::PROPERTY.name
            && PROPERTIES.effective_field(space, field).is_some()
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
        validate_in(space, field, value)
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
