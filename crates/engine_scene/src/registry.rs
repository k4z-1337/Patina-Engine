//! Stable string-keyed component & property schema registry (`editor-sdk-v1` / `EDITOR_DESIGN.md` `S1`).

use std::collections::BTreeMap;

use engine_core::{Entity, GlobalTransform, Transform, Visibility, World};
use engine_ecs::Name;
use serde_json::{Value, json};
use thiserror::Error;

/// Errors raised by `ComponentRegistry`, `SceneDocument`, `UndoStack`, or `PreviewSession`.
#[derive(Debug, Error)]
pub enum SceneSdkError {
    /// Unregistered component stable ID.
    #[error("Unknown component `{0}`")]
    UnknownComponent(String),
    /// Unknown property name on a registered component.
    #[error("Unknown property `{field}` on component `{component}`")]
    UnknownField {
        /// Component stable ID.
        component: String,
        /// Property name.
        field: String,
    },
    /// Property value violated its `FieldSpec` type, range, or enum constraint.
    #[error("Invalid value for `{component}.{field}`: {reason}")]
    ValidationFailed {
        /// Component stable ID.
        component: String,
        /// Property name.
        field: String,
        /// Human-readable reason.
        reason: String,
    },
    /// Referenced `SceneEntityId` does not exist in `SceneDocument`.
    #[error("Scene entity {0} does not exist")]
    UnknownEntity(u64),
    /// Referenced prefab ID does not exist in `PrefabRegistry`.
    #[error("Prefab `{0}` is not registered")]
    UnknownPrefab(String),
    /// Referenced tile layer name does not exist in `SceneDocument`.
    #[error("Tile layer `{0}` does not exist")]
    UnknownLayer(String),
    /// Unsupported future `schema_version` in `*.scene.json`.
    #[error("Unsupported scene schema_version {found} (max supported: {max_supported})")]
    UnsupportedSchemaVersion {
        /// Version found in file.
        found: u32,
        /// Highest version supported by this build.
        max_supported: u32,
    },
    /// A field that cannot be written in the destination's version without a reviewed upgrade.
    #[error(
        "Cannot preserve painted_map or an inherited tile target at `{path}` in schema {found}. It requires schema {required}. The edits are still open. Undo the selection or explicitly choose entity, save other edits, then review and apply Project upgrade (MCP project_upgrade)."
    )]
    UpgradeRequired {
        /// JSON pointer to the field in the map or prefab.
        path: String,
        /// Schema version of the existing file.
        found: u32,
        /// First schema version that represents the field.
        required: u32,
    },
    /// The serialized destination exceeds the caller's limit. No file was written.
    #[error("The saved map needs {bytes} bytes, over the {limit} byte limit.")]
    MapSaveTooLarge {
        /// Size after adapting to the destination's schema.
        bytes: u64,
        /// Maximum bytes the saving host accepts.
        limit: u64,
    },
    /// The project's manifest was written by a newer Patina ([`crate::project::check_manifest_version`]).
    /// Nothing was opened or written.
    #[error("{0}")]
    NewerProject(String),
    /// JSON serialization/deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    /// Filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(String),
    /// A saved map or one of the files owned by its Files action needs attention.
    #[cfg(all(feature = "project-files", not(target_family = "wasm")))]
    #[error(transparent)]
    MapFile(Box<crate::file_ops::maps::MapFileIssue>),
    /// A new, sample or imported map would be written where a file or folder already is.
    /// Nothing was written; its stable code is [`Self::MAP_TARGET_EXISTS`].
    #[error("`{path}` already exists. Choose another name; nothing was written.")]
    MapTargetExists {
        /// Project-relative path of the target, as Studio derived it from the map's name.
        path: String,
    },
    /// An LDtk file gave a size or position that a Patina map cannot hold (a grid size past
    /// `i32::MAX`, or a sum of positions that overflows `i32`). Nothing was imported; its stable
    /// code is [`Self::LDTK_OUT_OF_RANGE`].
    #[error(
        "LDtk level `{level}`: {field} is out of range ({value}). Nothing was imported; move it nearer the origin or use a smaller grid size in LDtk."
    )]
    LdtkOutOfRange {
        /// The level's identifier.
        level: String,
        /// Where in the level, e.g. `layer Ground grid_size` or `layer Ground tile px`.
        field: String,
        /// The value or sum that did not fit.
        value: String,
    },
    /// Trash would discard edits that Undo File Action cannot restore.
    #[cfg(feature = "project-files")]
    #[error("Cannot trash `{path}` with unsaved edits. Save or discard the edits first.")]
    FileHasUnsavedEdits {
        /// Project-relative path of the dirty file.
        path: String,
        /// The file's category in the project explorer.
        kind: crate::project_files::ProjectItemKind,
    },
    /// A command that would change nothing refused, saying why; nothing was changed.
    #[error("{0}")]
    NothingToChange(String),
    /// Studio's gesture (a drag, a stroke, typing in a field) reached what another actor
    /// changed after it began: this edit and the rest of the gesture were refused, and the
    /// other change stays (ADR-0014 (d)).
    #[error(
        "{by} changed {what} while you were editing it, so your edit stopped there and kept their change. Start again to edit it."
    )]
    ChangedDuringGesture {
        /// The path the edit reached, in [`crate::history_path`]'s spelling (empty: the whole
        /// map).
        path: String,
        /// `path` for people.
        what: String,
        /// Who changed it.
        by: String,
    },
    /// A map's tile layer holds a chunk that is not [`crate::TILE_CHUNK_SIDE`] squared cells
    /// ([`crate::document::check_tile_chunks`], [`crate::TileLayerDoc::check_chunk_at`]); the
    /// layer is named. Nothing was opened, recovered or written.
    #[error("invalid tile chunk length in {0}")]
    TileChunkLength(String),
    /// A map whose script references a file operation must re-point could not be rewritten
    /// (`crate::file_ops`); nothing was changed.
    #[error("{reason}")]
    MapReference {
        /// Stable code, one of `crate::file_ops`'s `MAP_*` constants.
        code: &'static str,
        /// Project-relative path of the map.
        map: String,
        /// What was found and what to do about it.
        reason: String,
    },
    /// A prefab whose script reference a file operation must re-point could not be rewritten
    /// (`crate::file_ops`); nothing was changed.
    #[error("{reason}")]
    PrefabReference {
        /// Stable code, one of `crate::file_ops`'s `PREFAB_*` constants, or the shared
        /// `MAP_REFERENCE_NOT_LOCATED` / `MAP_WRITE_FAILED`.
        code: &'static str,
        /// Project-relative path of the prefab.
        prefab: String,
        /// What was found and what to do about it.
        reason: String,
    },
    /// A crash-recovery copy of a map or prefab whose script references a file operation must
    /// re-point could not be rewritten (`crate::file_ops`); nothing was changed.
    #[error("{reason}")]
    RecoveryReference {
        /// Stable code, one of `crate::file_ops`'s `RECOVERY_*` constants, or the shared
        /// `MAP_REFERENCE_NOT_LOCATED` / `MAP_WRITE_FAILED`.
        code: &'static str,
        /// Project-relative path of the recovery copy (`<file>.autosave.json`).
        recovery: String,
        /// What was found and what to do about it.
        reason: String,
    },
}

impl SceneSdkError {
    /// Stable code of [`Self::UpgradeRequired`].
    pub const UPGRADE_REQUIRED: &'static str = "upgrade_required";
    /// Stable code of [`Self::MapTargetExists`].
    pub const MAP_TARGET_EXISTS: &'static str = "scene_target_exists";
    /// Stable code of [`Self::LdtkOutOfRange`].
    pub const LDTK_OUT_OF_RANGE: &'static str = "ldtk_out_of_range";
}

/// Schema and semantic validation for a structured JSON property.
#[derive(Debug)]
pub struct JsonField {
    pub id: &'static str,
    pub schema: fn() -> Value,
    pub validate: fn(&Value) -> Result<(), String>,
}
impl PartialEq for JsonField {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

/// Widget & validation kind for an editable property in the Inspector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FieldKind {
    /// Floating-point number with optional inclusive `[min, max]` bounds.
    Float {
        /// Minimum allowed value.
        min: Option<f64>,
        /// Maximum allowed value.
        max: Option<f64>,
    },
    /// Signed integer with optional inclusive `[min, max]` bounds.
    Int {
        /// Minimum allowed value.
        min: Option<i64>,
        /// Maximum allowed value.
        max: Option<i64>,
    },
    /// Checkbox boolean.
    Bool,
    /// `[x, y]` float vector.
    Vec2,
    /// `[x, y]` integer grid vector.
    IVec2,
    /// `[r, g, b, a]` normalized colour picker.
    Color,
    /// Single-line string field.
    String,
    /// Multi-line text box (dialogue / notes).
    Text,
    /// Dropdown restricted to a static list of variant names.
    Enum(&'static [&'static str]),
    /// Asset picker filtered by asset category (`"image"`, `"audio"`, `"prefab"`, `"tilemap"`).
    Asset {
        /// Expected asset family slug.
        kind: &'static str,
    },
    /// Structured JSON value (array or key-value object, e.g. imported custom properties or tags).
    Json,
    ValidatedJson(&'static JsonField),
}

/// Inspector and validation metadata for one component field.
#[derive(Debug, Clone, Copy)]
pub struct FieldSpec {
    /// JSON key name on the serialized component object.
    pub name: &'static str,
    /// Friendly label shown in the Inspector.
    pub label: &'static str,
    /// Hover tooltip explaining what the property controls.
    pub tooltip: &'static str,
    /// Grouping section inside the Inspector (`"Transform"`, `"Movement"`, etc.).
    pub category: &'static str,
    /// Returns the default JSON value for "Reset to default".
    pub default_value: fn() -> Value,
    /// Optional UI drag/arrow increment step.
    pub step: Option<f64>,
    /// Hide from Simple Mode Inspector while keeping serialized compatibility.
    pub hidden: bool,
    /// Type and constraint specification.
    pub kind: FieldKind,
}

impl FieldSpec {
    /// Validates `val` against this `FieldSpec`'s type, range, and enum constraints.
    pub fn validate(&self, component_id: &str, val: &Value) -> Result<(), SceneSdkError> {
        let fail = |reason: String| {
            Err(SceneSdkError::ValidationFailed {
                component: component_id.to_owned(),
                field: self.name.to_owned(),
                reason,
            })
        };

        match self.kind {
            FieldKind::Float { min, max } => {
                let Some(num) = val.as_f64() else {
                    return fail("expected a number".into());
                };
                if !num.is_finite() {
                    return fail("number must be finite".into());
                }
                if let Some(lo) = min
                    && num < lo
                {
                    return fail(format!("value {num} is below minimum {lo}"));
                }
                if let Some(hi) = max
                    && num > hi
                {
                    return fail(format!("value {num} exceeds maximum {hi}"));
                }
                Ok(())
            }
            FieldKind::Int { min, max } => {
                let Some(num) = val.as_i64() else {
                    return fail("expected an integer".into());
                };
                if let Some(lo) = min
                    && num < lo
                {
                    return fail(format!("value {num} is below minimum {lo}"));
                }
                if let Some(hi) = max
                    && num > hi
                {
                    return fail(format!("value {num} exceeds maximum {hi}"));
                }
                Ok(())
            }
            FieldKind::Bool => {
                if val.is_boolean() {
                    Ok(())
                } else {
                    fail("expected a boolean".into())
                }
            }
            FieldKind::Vec2 => {
                let Some(arr) = val.as_array() else {
                    return fail("expected [x, y] float array".into());
                };
                if arr.len() == 2 && arr.iter().all(|v| v.as_f64().is_some()) {
                    Ok(())
                } else {
                    fail("expected exactly 2 finite numbers [x, y]".into())
                }
            }
            FieldKind::IVec2 => {
                let Some(arr) = val.as_array() else {
                    return fail("expected [x, y] integer array".into());
                };
                if arr.len() == 2 && arr.iter().all(|v| v.as_i64().is_some()) {
                    Ok(())
                } else {
                    fail("expected exactly 2 integers [x, y]".into())
                }
            }
            FieldKind::Color => {
                let Some(arr) = val.as_array() else {
                    return fail("expected [r, g, b, a] colour array".into());
                };
                if arr.len() == 4
                    && arr
                        .iter()
                        .all(|v| v.as_f64().is_some_and(|c| (0.0..=1.0).contains(&c)))
                {
                    Ok(())
                } else {
                    fail("expected 4 channels [r, g, b, a] in 0.0..=1.0".into())
                }
            }
            FieldKind::String | FieldKind::Text => {
                if val.is_string() {
                    Ok(())
                } else {
                    fail("expected a string".into())
                }
            }
            // An asset is a file inside the project (or none); a scene must not point a
            // read, a save or a delete at anything else.
            FieldKind::Asset { .. } => match val.as_str() {
                None => fail("expected a project-relative path string".into()),
                Some("") => Ok(()),
                Some(path) => match crate::project_path::validate_rel(path) {
                    Ok(()) => Ok(()),
                    Err(reason) => fail(reason),
                },
            },
            FieldKind::Enum(variants) => {
                let Some(s) = val.as_str() else {
                    return fail("expected an enum string".into());
                };
                if variants.contains(&s) {
                    Ok(())
                } else {
                    fail(format!("unknown variant `{s}` (allowed: {variants:?})"))
                }
            }
            FieldKind::Json => Ok(()),
            FieldKind::ValidatedJson(spec) => match (spec.validate)(val) {
                Ok(()) => Ok(()),
                Err(reason) => fail(reason),
            },
        }
    }
}

/// Registration entry describing how a component serializes, validates, and attaches to `hecs::World`.
#[derive(Clone, Copy)]
pub struct ComponentDescriptor {
    /// Permanent cross-process identifier (e.g. `"engine.transform"`). Never use `TypeId`.
    pub stable_id: &'static str,
    /// Friendly name shown in "Add Component" and Inspector headers.
    pub display_name: &'static str,
    /// Grouping category.
    pub category: &'static str,
    /// Ordered Inspector property specifications.
    pub fields: &'static [FieldSpec],
    /// Produces a complete default JSON object for this component.
    pub default_json: fn() -> Value,
    /// Reads the live component on `entity` in `world` into JSON, if attached.
    pub serialize_entity: fn(&World, Entity) -> Option<Value>,
    /// Attaches or updates the component on `entity` in `world` from a validated JSON object.
    pub apply_to_entity: fn(&mut World, Entity, &Value) -> Result<(), String>,
}

impl ComponentDescriptor {
    /// Looks up a `FieldSpec` by field name.
    pub fn field(&self, field_name: &str) -> Option<&FieldSpec> {
        self.fields.iter().find(|f| f.name == field_name)
    }

    /// Validates all properties in `obj` against `self.fields`.
    pub fn validate_object(&self, obj: &Value) -> Result<(), SceneSdkError> {
        let Some(map) = obj.as_object() else {
            return Err(SceneSdkError::ValidationFailed {
                component: self.stable_id.to_owned(),
                field: "<root>".to_owned(),
                reason: "component data must be a JSON object".into(),
            });
        };
        for (k, v) in map {
            let spec = self.field(k).ok_or_else(|| SceneSdkError::UnknownField {
                component: self.stable_id.to_owned(),
                field: k.clone(),
            })?;
            spec.validate(self.stable_id, v)?;
        }
        Ok(())
    }

    /// Validates `obj` ([`Self::validate_object`]) and attaches it to `entity` in `world`, as a
    /// scene loads it ([`crate::SceneDocument::instantiate`]): a value that validates but does not
    /// apply is a [`SceneSdkError::ValidationFailed`] on field `<apply>`. Applying only inserts
    /// into `world`, so a scratch world judges a value without touching anything else.
    pub fn attach(
        &self,
        world: &mut World,
        entity: Entity,
        obj: &Value,
    ) -> Result<(), SceneSdkError> {
        self.validate_object(obj)?;
        (self.apply_to_entity)(world, entity, obj).map_err(|reason| {
            SceneSdkError::ValidationFailed {
                component: self.stable_id.to_owned(),
                field: "<apply>".into(),
                reason,
            }
        })
    }
}

/// Registry of all engine and game components editable in the Inspector and serializable in `*.scene.json`.
#[derive(Default, Clone)]
pub struct ComponentRegistry {
    entries: BTreeMap<&'static str, ComponentDescriptor>,
}

impl ComponentRegistry {
    /// The transient viewport command vocabulary is common to every map.
    /// Keep it separate from components that can be attached and saved.
    #[must_use]
    pub fn viewport_ops_schema() -> Value {
        use crate::viewport::{GridProjection, MAX_OPS, ViewportOp};
        let id = |op: ViewportOp| json!(op)["op"].take();
        json!({"type":"array", "minItems":1, "maxItems":MAX_OPS, "items":{"oneOf":[
            {"type":"object","additionalProperties":false,
             "properties":{
                "op":{"const":id(ViewportOp::SetProjection { projection: GridProjection::Orthogonal })},
                "projection":{"enum":[GridProjection::Orthogonal,GridProjection::Isometric2to1]}
             }, "required":["op","projection"]},
            {"type":"object","additionalProperties":false,
             "properties":{"op":{"enum":[id(ViewportOp::Undo {}), id(ViewportOp::Redo {})]}},
             "required":["op"]}
        ]}})
    }

    /// Creates an empty `ComponentRegistry`.
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Creates a `ComponentRegistry` pre-populated with `engine.transform`, `engine.name`,
    /// `engine.visibility`, and `engine.ldtk_entity`.
    pub fn with_engine_defaults() -> Self {
        let mut reg = Self::new();
        reg.register(builtin_name_descriptor());
        #[cfg(feature = "sprite-source")]
        {
            reg.register(crate::sprite_source::descriptor());
            reg.register(crate::sprite_source::tile_descriptor());
        }
        #[cfg(feature = "materials")]
        {
            reg.register(crate::material::descriptor());
            reg.register(crate::material::tile_filter_descriptor());
        }
        reg.register(crate::collider::descriptor());
        #[cfg(feature = "animator")]
        reg.register(crate::animator::descriptor());
        #[cfg(feature = "dynamic-physics")]
        {
            reg.register(crate::dynamics::body());
            reg.register(crate::dynamics::joint());
        }
        #[cfg(feature = "destruction")]
        reg.register(crate::destruction::descriptor());
        reg.register(builtin_transform_descriptor());
        reg.register(builtin_visibility_descriptor());
        reg.register(crate::sorting_mask::render_layer_descriptor());
        reg.register(crate::sorting_mask::ysort_descriptor());
        reg.register(crate::sorting_mask::sorting_group_descriptor());
        reg.register(crate::sorting_mask::sprite_mask_descriptor());
        reg.register(crate::sorting_mask::sprite_mask_interaction_descriptor());
        reg.register(crate::ldtk::builtin_ldtk_entity_descriptor());
        reg.register(crate::localized_text::descriptor());
        reg.register(crate::proxy::descriptor());
        #[cfg(feature = "timeline")]
        reg.register(crate::timeline::descriptor());
        reg.register(crate::tween::descriptor());
        #[cfg(feature = "ai")]
        reg.register(crate::brain::descriptor());
        reg.register(crate::lights2d::point_descriptor());
        reg.register(crate::lights2d::spot_descriptor());
        reg.register(crate::particles::descriptor());
        reg.register(crate::audio_emitter::descriptor());
        reg.register(crate::rig2d::descriptor());
        reg.register(crate::spline_terrain::descriptor());
        reg
    }

    /// Registers a `ComponentDescriptor` under its `stable_id`.
    pub fn register(&mut self, descriptor: ComponentDescriptor) -> &mut Self {
        self.entries.insert(descriptor.stable_id, descriptor);
        self
    }

    /// Looks up a descriptor by `stable_id`.
    pub fn get(&self, stable_id: &str) -> Option<&ComponentDescriptor> {
        self.entries.get(stable_id)
    }

    /// Iterates all registered descriptors in deterministic `stable_id` order.
    pub fn iter(&self) -> impl Iterator<Item = &ComponentDescriptor> {
        self.entries.values()
    }

    /// Validates a single property edit `(component_id, field_name, value)`.
    pub fn validate_property(
        &self,
        component_id: &str,
        field_name: &str,
        value: &Value,
    ) -> Result<(), SceneSdkError> {
        let desc = self
            .get(component_id)
            .ok_or_else(|| SceneSdkError::UnknownComponent(component_id.to_owned()))?;
        let field = desc
            .field(field_name)
            .ok_or_else(|| SceneSdkError::UnknownField {
                component: component_id.to_owned(),
                field: field_name.to_owned(),
            })?;
        field.validate(component_id, value)
    }
}

// ---------------- Built-in Engine Component Descriptors ----------------

fn default_empty_name() -> Value {
    json!("Entity")
}
fn default_vec2_zero() -> Value {
    json!([0.0, 0.0])
}
fn default_f32_zero() -> Value {
    json!(0.0)
}
fn default_vec2_one() -> Value {
    json!([1.0, 1.0])
}
fn default_true() -> Value {
    json!(true)
}

static NAME_FIELDS: &[FieldSpec] = &[FieldSpec {
    name: "value",
    label: "Name",
    tooltip: "Display label shown in the scene hierarchy and inspector.",
    category: "Identity",
    default_value: default_empty_name,
    step: None,
    hidden: false,
    kind: FieldKind::String,
}];

fn builtin_name_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.name",
        display_name: "Name",
        category: "Core",
        fields: NAME_FIELDS,
        default_json: || json!({ "value": "Entity" }),
        serialize_entity: |world, entity| {
            world
                .get::<&Name>(entity)
                .ok()
                .map(|n| json!({ "value": n.0 }))
        },
        apply_to_entity: |world, entity, val| {
            let s = val
                .get("value")
                .and_then(Value::as_str)
                .unwrap_or("Entity")
                .to_owned();
            let _ = world.insert_one(entity, Name(s));
            Ok(())
        },
    }
}

static TRANSFORM_FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "xy",
        label: "Position (X, Y)",
        tooltip: "2D world coordinates in pixels/units.",
        category: "Transform",
        default_value: default_vec2_zero,
        step: Some(1.0),
        hidden: false,
        kind: FieldKind::Vec2,
    },
    FieldSpec {
        name: "z",
        label: "Depth / Z",
        tooltip: "3D depth coordinate preserved from day one for 2.5D & Phase 2 3D.",
        category: "Transform",
        default_value: default_f32_zero,
        step: Some(0.5),
        hidden: false,
        kind: FieldKind::Float {
            min: Some(-10_000.0),
            max: Some(10_000.0),
        },
    },
    FieldSpec {
        name: "rotation_deg",
        label: "Rotation (°)",
        tooltip: "Counter-clockwise Z rotation in degrees.",
        category: "Transform",
        default_value: default_f32_zero,
        step: Some(1.0),
        hidden: false,
        kind: FieldKind::Float {
            min: Some(-360.0),
            max: Some(360.0),
        },
    },
    FieldSpec {
        name: "scale_xy",
        label: "Scale (X, Y)",
        tooltip: "Local 2D scale multiplier.",
        category: "Transform",
        default_value: default_vec2_one,
        step: Some(0.25),
        hidden: false,
        kind: FieldKind::Vec2,
    },
];

/// Where an `engine.transform` value places its entity, pixels, as a running world places it:
/// `xy` rounded to the nearest `f32`, a missing coordinate `0`. Checks before Play that turn on
/// placement read it here, so they judge the position the game uses.
#[must_use]
pub fn transform_xy(val: &Value) -> [f32; 2] {
    val.get("xy")
        .and_then(Value::as_array)
        .map(|a| {
            // Rounds to the nearest f32 (beyond its range, to infinity), as Transform holds it.
            #[allow(clippy::cast_possible_truncation)]
            [
                a.first().and_then(Value::as_f64).unwrap_or(0.0) as f32,
                a.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
            ]
        })
        .unwrap_or([0.0, 0.0])
}

fn builtin_transform_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.transform",
        display_name: "Transform",
        category: "Spatial",
        fields: TRANSFORM_FIELDS,
        default_json: || {
            json!({
                "xy": [0.0, 0.0],
                "z": 0.0,
                "rotation_deg": 0.0,
                "scale_xy": [1.0, 1.0]
            })
        },
        serialize_entity: |world, entity| {
            let t = world.get::<&Transform>(entity).ok()?;
            Some(json!({
                "xy": [t.position.x, t.position.y],
                "z": t.position.z,
                "rotation_deg": t.rotation_2d().to_degrees(),
                "scale_xy": [t.scale.x, t.scale.y],
            }))
        },
        apply_to_entity: |world, entity, val| {
            let xy = transform_xy(val);
            let z = val.get("z").and_then(Value::as_f64).unwrap_or(0.0) as f32;
            let deg = val
                .get("rotation_deg")
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32;
            let scale = val
                .get("scale_xy")
                .and_then(Value::as_array)
                .map(|a| {
                    [
                        a.first().and_then(Value::as_f64).unwrap_or(1.0) as f32,
                        a.get(1).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                    ]
                })
                .unwrap_or([1.0, 1.0]);

            let mut tf = Transform::from_xyz(xy[0], xy[1], z).with_rotation_2d(deg.to_radians());
            tf.scale = glam::Vec3::new(scale[0], scale[1], 1.0);
            let _ = world.insert(entity, (tf, GlobalTransform::from(tf)));
            Ok(())
        },
    }
}

static VISIBILITY_FIELDS: &[FieldSpec] = &[FieldSpec {
    name: "visible",
    label: "Visible",
    tooltip: "Whether this entity is rendered.",
    category: "Rendering",
    default_value: default_true,
    step: None,
    hidden: false,
    kind: FieldKind::Bool,
}];

fn builtin_visibility_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.visibility",
        display_name: "Visibility",
        category: "Rendering",
        fields: VISIBILITY_FIELDS,
        default_json: || json!({ "visible": true }),
        serialize_entity: |world, entity| {
            world
                .get::<&Visibility>(entity)
                .ok()
                .map(|v| json!({ "visible": v.visible }))
        },
        apply_to_entity: |world, entity, val| {
            let vis = val.get("visible").and_then(Value::as_bool).unwrap_or(true);
            let _ = world.insert_one(entity, Visibility { visible: vis });
            Ok(())
        },
    }
}
