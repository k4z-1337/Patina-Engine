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
    /// A property value was refused for a typed reason: out of range, not representable as
    /// `f32`, not finite, not a unit quaternion, or an edit of a creation-only field such as a
    /// scene's `space` ([`FieldRefusal`], [`FieldDetail`]). For a numeric refusal its message
    /// is the one [`Self::ValidationFailed`] gave for the same refusal before.
    #[error("{0}")]
    FieldInvalid(Box<FieldRefusal>),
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
        "Cannot save `{path}` in schema {found}. It requires schema {required}. The edits are still open. Undo that change, save other edits, then review and apply Project upgrade (MCP project_upgrade)."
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
    /// An LDtk level field writes a scene property that is chosen when the scene is created and
    /// never changed by an edit afterwards ([`EditPolicy::CreationOnly`], such as `space`), with
    /// a value the property does not allow. No edit could repair it after import, so nothing was
    /// imported; its stable code is [`Self::LDTK_PROPERTY_INVALID`].
    #[error(
        "LDtk level `{}`: field `{}` sets the scene's creation-only `{}` property to {}, which it does not allow. Nothing was imported; rename the field in LDtk or give it an allowed value.",
        .0.level, .0.field, .0.field, .0.got
    )]
    LdtkPropertyInvalid(Box<LdtkPropertyRefusal>),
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
    /// A tile edit would write a layer the person locked in this map's Studio view
    /// ([`crate::viewport::layers::refuse_locked`]); nothing was changed. Its stable code is
    /// [`Self::LAYER_LOCKED`].
    #[error("Layer '{layer}' is locked — unlock it in the Layers panel before painting.")]
    LayerLocked {
        /// The locked layer's name.
        layer: String,
        /// Its index in scene order.
        index: u32,
    },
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
    /// Stable code of [`Self::LdtkPropertyInvalid`].
    pub const LDTK_PROPERTY_INVALID: &'static str = "ldtk_property_invalid";
    /// Stable code of [`Self::LayerLocked`].
    pub const LAYER_LOCKED: &'static str = "layer_locked";

    /// The component, field and axis a field refusal names: [`Self::FieldInvalid`], or the
    /// legacy [`Self::ValidationFailed`] (no axis). `None` for any other error.
    #[must_use]
    pub fn field_location(&self) -> Option<FieldLocation<'_>> {
        match self {
            Self::FieldInvalid(refusal) => Some(FieldLocation {
                component: &refusal.component,
                field: &refusal.field,
                index: refusal.index,
            }),
            Self::ValidationFailed {
                component, field, ..
            } => Some(FieldLocation {
                component,
                field,
                index: None,
            }),
            _ => None,
        }
    }

    /// The typed refusal of [`Self::FieldInvalid`], if this is one.
    #[must_use]
    pub fn field_refusal(&self) -> Option<&FieldRefusal> {
        match self {
            Self::FieldInvalid(refusal) => Some(refusal),
            _ => None,
        }
    }
}

/// Where a field refusal points ([`SceneSdkError::field_location`]). Built only by
/// `engine_scene`; more context may be added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FieldLocation<'a> {
    /// Component stable ID, or an op tag (`entities.move`) for an op-level refusal.
    pub component: &'a str,
    /// Property name, or the op's argument (`entities[j]`).
    pub field: &'a str,
    /// The axis (array item) refused, when the field is a vector.
    pub index: Option<u32>,
}

/// Why a field value or edit was refused. Each variant has a stable [`Self::code`]; parameters
/// are fixed-width. Serialized with the code as its `code` key. New codes may be added.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[serde(tag = "code", rename_all = "snake_case")]
#[non_exhaustive]
pub enum FieldDetail {
    /// Outside the field's inclusive bounds, which apply to every axis.
    OutOfRange {
        /// Inclusive minimum, if any.
        #[serde(skip_serializing_if = "Option::is_none")]
        min: Option<f64>,
        /// Inclusive maximum, if any.
        #[serde(skip_serializing_if = "Option::is_none")]
        max: Option<f64>,
    },
    /// Rounding the number to the nearest `f32` gives an infinity ([`f32_of`]): its magnitude
    /// is at least `2^128 - 2^103`.
    F32Overflow,
    /// A computed value (such as a moved position) is not finite. JSON input cannot hold one.
    NonFinite,
    /// The quaternion's squared norm, `((x*x + y*y) + z*z) + w*w` in `f64`, is not within
    /// `tolerance` of 1, checked on the value as given and, when `after_f32`, again once each
    /// component is rounded to `f32`. Never normalized for you.
    QuatNotUnit {
        /// The squared norm found.
        squared_norm: f64,
        /// [`crate::rotation::QUAT_UNIT_TOLERANCE`].
        tolerance: f64,
        /// Whether only the `f32`-rounded components failed.
        after_f32: bool,
    },
    /// A scene's `space` is chosen when the scene is created; no edit sets or removes it
    /// ([`EditPolicy::CreationOnly`] on [`crate::metadata::SPACE`]).
    SceneSpaceImmutable,
    /// A prefab's `space` is chosen when the prefab is created; no edit changes it
    /// ([`EditPolicy::CreationOnly`] on [`crate::metadata::PREFAB_SPACE`]). Defined for the
    /// prefab format that stores a space; nothing raises it yet.
    PrefabSpaceImmutable,
}

impl FieldDetail {
    /// Stable error code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::OutOfRange { .. } => "out_of_range",
            Self::F32Overflow => "f32_overflow",
            Self::NonFinite => "non_finite",
            Self::QuatNotUnit { .. } => "quat_not_unit",
            Self::SceneSpaceImmutable => "scene_space_immutable",
            Self::PrefabSpaceImmutable => "prefab_space_immutable",
        }
    }

    /// Whether this refuses any change to a creation-only field ([`EditPolicy::CreationOnly`]),
    /// whatever value was sent, rather than refusing the value itself.
    #[must_use]
    pub const fn is_creation_only(&self) -> bool {
        matches!(self, Self::SceneSpaceImmutable | Self::PrefabSpaceImmutable)
    }

    /// What to change to make the value accepted.
    #[must_use]
    pub const fn hint(&self) -> &'static str {
        match self {
            Self::OutOfRange { .. } => {
                "Send a number within the field's minimum and maximum (expected); the bounds apply to every axis."
            }
            Self::F32Overflow => {
                "Send a finite number whose magnitude fits an f32 (below about 3.4e38), with component.set or prefab_edit."
            }
            Self::NonFinite => {
                "The computed result is not a finite f32: use a smaller change or move the entity nearer the origin."
            }
            Self::QuatNotUnit { .. } => {
                "Send a unit quaternion [x, y, z, w] whose squared norm x²+y²+z²+w² is within 0.0001 of 1, as sent and once rounded to f32; Patina does not normalize it for you."
            }
            Self::SceneSpaceImmutable => {
                "Leave properties.space as it is: a scene's space is chosen when the scene is created. To work in another space, create a new scene."
            }
            Self::PrefabSpaceImmutable => {
                "Leave the prefab's space as it is: a prefab's space is chosen when the prefab is created. To use another space, create a new prefab."
            }
        }
    }

    /// The reason in words, as an error message ends.
    fn reason(&self, index: Option<u32>, got: &Value) -> String {
        let at = index.map_or_else(String::new, |k| format!("item {k}: "));
        let num = got
            .as_f64()
            .map_or_else(|| got.to_string(), |n| n.to_string());
        match *self {
            Self::OutOfRange { min, max } => match (min, got.as_f64()) {
                (Some(lo), Some(n)) if n < lo => format!("{at}value {num} is below minimum {lo}"),
                _ => format!(
                    "{at}value {num} exceeds maximum {}",
                    max.map_or_else(String::new, |hi| hi.to_string())
                ),
            },
            Self::F32Overflow => {
                format!("{at}value {got} does not fit in an f32 (it would round to infinity)")
            }
            Self::NonFinite => format!("{at}the computed value is not a finite f32"),
            Self::QuatNotUnit {
                squared_norm,
                tolerance,
                after_f32,
            } => format!(
                "quaternion {got} has squared norm {squared_norm}{}, expected 1 ± {tolerance}",
                if after_f32 {
                    " once rounded to f32"
                } else {
                    ""
                }
            ),
            Self::SceneSpaceImmutable => {
                "a scene's space is chosen when it is created and cannot be changed".to_owned()
            }
            Self::PrefabSpaceImmutable => {
                "a prefab's space is chosen when it is created and cannot be changed".to_owned()
            }
        }
    }
}

/// An LDtk level field refused because it writes a creation-only scene property with a value
/// the property does not allow ([`SceneSdkError::LdtkPropertyInvalid`]). Built only by
/// `engine_scene`; read its fields, and expect more to be added.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LdtkPropertyRefusal {
    /// The level's identifier.
    pub level: String,
    /// The level field's identifier, which is the property's name.
    pub field: String,
    /// The property's kind, which gives the values it allows.
    pub kind: FieldKind,
    /// The value the level field gave.
    pub got: Value,
}

/// A field value refused for a typed reason ([`SceneSdkError::FieldInvalid`]). Built only by
/// `engine_scene`; read its fields, and expect more to be added.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct FieldRefusal {
    /// Component stable ID, or an op tag (`entities.move`) for an op-level refusal.
    pub component: String,
    /// Property name, or the op's argument (`entities[j]`).
    pub field: String,
    /// The axis (array item) refused, when the field is a vector.
    pub index: Option<u32>,
    /// The kind the value was checked against, for its schema.
    pub kind: FieldKind,
    /// Why.
    pub detail: FieldDetail,
    /// The JSON refused: the item at `index` when there is one, else the whole value. For an
    /// op-level refusal, the argument `field` names (an entity ID for `entities[j]`).
    pub got: Value,
    /// For an op-level refusal of an entity's stored data (an `entities.move` of an entity
    /// whose own transform is refused): the stored field's own refusal, whose `detail`,
    /// `index` and `kind` this one repeats. `None` otherwise.
    pub cause: Option<Box<FieldRefusal>>,
}

impl std::fmt::Display for FieldRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Invalid value for `{}.{}`: ", self.component, self.field)?;
        match &self.cause {
            // The entity, then its stored field's own refusal: the words the legacy
            // `ValidationFailed` gave the same refusal.
            Some(cause) => {
                let entity = self
                    .got
                    .as_str()
                    .map_or_else(|| self.got.to_string(), str::to_owned);
                write!(f, "entity {entity}: {cause}")
            }
            None => f.write_str(&self.detail.reason(self.index, &self.got)),
        }
    }
}

impl std::error::Error for FieldRefusal {}

/// `v` rounded to the nearest `f32` (ties to even), or `None` when that rounding gives an
/// infinity: exactly when `|v| >= 2^128 - 2^103` (or `v` is not finite). `f32::MAX` and the
/// `f64` just below `2^128 - 2^103` round to `f32::MAX`.
#[must_use]
pub fn f32_of(v: f64) -> Option<f32> {
    // Rust's `as` rounds an f64 to the nearest f32, ties to even, and gives an infinity past
    // the f32 range; that infinity is what is refused here, so no value is silently changed.
    #[allow(clippy::cast_possible_truncation)]
    let narrowed = v as f32;
    narrowed.is_finite().then_some(narrowed)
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
    /// Floating-point number with optional inclusive `[min, max]` bounds, used as an `f32`: a
    /// number whose nearest `f32` is infinite is refused ([`f32_of`]).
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
    /// `[x, y]` float vector with no bounds, used as `f32`s ([`f32_of`]).
    Vec2,
    /// `[x, y]` float vector, used as `f32`s, with optional inclusive bounds that apply to
    /// every axis, checked on the number as sent.
    BoundedVec2 {
        /// Minimum allowed value of each axis.
        min: Option<f64>,
        /// Maximum allowed value of each axis.
        max: Option<f64>,
    },
    /// `[x, y, z]` float vector, used as `f32`s, with optional inclusive bounds that apply to
    /// every axis, checked on the number as sent.
    Vec3 {
        /// Minimum allowed value of each axis.
        min: Option<f64>,
        /// Maximum allowed value of each axis.
        max: Option<f64>,
    },
    /// `[x, y, z, w]` unit quaternion, used as `f32`s. Its squared norm,
    /// `((x*x + y*y) + z*z) + w*w` in `f64`, must be within
    /// [`crate::rotation::QUAT_UNIT_TOLERANCE`] of 1 as sent and once rounded to `f32`
    /// ([`crate::rotation::check_unit_quat`] on each); it is never normalized and its sign is
    /// kept.
    Quat,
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

/// Whether a field's value may change once its document exists. Published in the field's
/// schema and fingerprint; the shared command bus enforces it from the spec, never by comparing
/// field names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EditPolicy {
    /// Set, changed and removed by any edit that passes validation.
    Editable,
    /// Chosen when the document is created and never changed by an edit afterwards: every set or
    /// remove is refused as [`SceneSdkError::FieldInvalid`] with this detail, including one that
    /// changes nothing. The shared command bus enforces it on scene properties
    /// ([`crate::metadata::FIELDS`] and [`crate::metadata::RESERVED`]). On a component field it
    /// is neither enforced nor published yet (C1.4b): `component.set` and the Inspector accept
    /// the edit and `schema_describe` shows the field's kind alone.
    CreationOnly(FieldDetail),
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
    /// Whether edits may change the value after creation ([`EditPolicy`]).
    pub edit: EditPolicy,
}

impl FieldSpec {
    /// The defaults a field spec literal fills in with `..FieldSpec::BASE`: an untyped
    /// (`Json`) editable field with no name, label, tooltip, category, step or default. Every
    /// literal names its own `name` and `kind` and ends with `..FieldSpec::BASE`, so adding a
    /// member to `FieldSpec` never touches it.
    pub const BASE: FieldSpec = FieldSpec {
        name: "",
        label: "",
        tooltip: "",
        category: "",
        default_value: || Value::Null,
        step: None,
        hidden: false,
        kind: FieldKind::Json,
        edit: EditPolicy::Editable,
    };

    /// Validates `val` against this `FieldSpec`'s type, range, and enum constraints.
    pub fn validate(&self, component_id: &str, val: &Value) -> Result<(), SceneSdkError> {
        let invalid = |reason: String| SceneSdkError::ValidationFailed {
            component: component_id.to_owned(),
            field: self.name.to_owned(),
            reason,
        };
        let fail = |reason: String| Err(invalid(reason));
        let refuse = |index: Option<usize>, detail: FieldDetail| {
            let got = match index {
                Some(k) => val.get(k).cloned().unwrap_or(Value::Null),
                None => val.clone(),
            };
            Err(SceneSdkError::FieldInvalid(Box::new(FieldRefusal {
                component: component_id.to_owned(),
                field: self.name.to_owned(),
                // An axis of an array of at most four items.
                index: index.map(|k| u32::try_from(k).expect("axis below 4")),
                kind: self.kind,
                detail,
                got,
                cause: None,
            })))
        };
        // Range, then f32 representability, for the number at `index` (None: the whole value).
        let number = |index: Option<usize>, num: f64, min: Option<f64>, max: Option<f64>| {
            if min.is_some_and(|lo| num < lo) || max.is_some_and(|hi| num > hi) {
                return refuse(index, FieldDetail::OutOfRange { min, max });
            }
            if f32_of(num).is_none() {
                return refuse(index, FieldDetail::F32Overflow);
            }
            Ok(())
        };
        // Exactly `len` numbers, each in range and representable, first offender reported.
        let vector = |len: usize, shape: &str, min: Option<f64>, max: Option<f64>| {
            let nums = val
                .as_array()
                .filter(|a| a.len() == len)
                .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>());
            let Some(nums) = nums else {
                return Err(invalid(format!("expected exactly {len} numbers {shape}")));
            };
            for (k, &num) in nums.iter().enumerate() {
                number(Some(k), num, min, max)?;
            }
            Ok(nums)
        };

        match self.kind {
            FieldKind::Float { min, max } => {
                let Some(num) = val.as_f64() else {
                    return fail("expected a number".into());
                };
                if !num.is_finite() {
                    return fail("number must be finite".into());
                }
                number(None, num, min, max)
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
                let Some(nums) = (arr.len() == 2)
                    .then(|| arr.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>())
                    .flatten()
                else {
                    return fail("expected exactly 2 finite numbers [x, y]".into());
                };
                for (k, &num) in nums.iter().enumerate() {
                    number(Some(k), num, None, None)?;
                }
                Ok(())
            }
            FieldKind::BoundedVec2 { min, max } => vector(2, "[x, y]", min, max).map(drop),
            FieldKind::Vec3 { min, max } => vector(3, "[x, y, z]", min, max).map(drop),
            FieldKind::Quat => {
                let q = vector(4, "[x, y, z, w]", None, None)?;
                let q = [q[0], q[1], q[2], q[3]];
                // As sent, then as the runtime holds it; the sign is kept and nothing is
                // normalized.
                let narrowed = q.map(|c| f32_of(c).map_or(f64::INFINITY, f64::from));
                for (q, after_f32) in [(q, false), (narrowed, true)] {
                    match crate::rotation::check_unit_quat(q) {
                        Ok(_) => {}
                        Err(crate::rotation::RotationError::QuatNotUnit {
                            squared_norm,
                            tolerance,
                        }) => {
                            return refuse(
                                None,
                                FieldDetail::QuatNotUnit {
                                    squared_norm,
                                    tolerance,
                                    after_f32,
                                },
                            );
                        }
                        // Unreachable for JSON numbers, which are finite; refused all the same.
                        Err(other) => return fail(other.to_string()),
                    }
                }
                Ok(())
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
        use crate::viewport::{DiagnosticsMode, GridProjection, MAX_OPS, ViewportOp};
        let id = |op: ViewportOp| json!(op)["op"].take();
        json!({"type":"array", "minItems":1, "maxItems":MAX_OPS, "items":{"type":"object","oneOf":[
            {"additionalProperties":false,
             "properties":{
                "op":{"const":id(ViewportOp::SetProjection { projection: GridProjection::Orthogonal })},
                "projection":{"enum":[GridProjection::Orthogonal,GridProjection::Isometric2to1]}
             }, "required":["op","projection"]},
            {"additionalProperties":false,
             "properties":{"op":{"enum":[id(ViewportOp::Undo {}), id(ViewportOp::Redo {})]}},
             "required":["op"]},
            {"additionalProperties":false,
             "properties":{
                "op":{"const":id(ViewportOp::SetDiagnostics { mode: DiagnosticsMode::Off })},
                "mode":{"enum":[DiagnosticsMode::Off,DiagnosticsMode::Summary,DiagnosticsMode::Panel]}
             }, "required":["op","mode"]},
            {"additionalProperties":false,
             "properties":{
                "op":{"const":id(ViewportOp::Studio { controls: Default::default() })},
                "controls":{"type":"object","minProperties":1}
             }, "required":["op","controls"]}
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
    ..FieldSpec::BASE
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
        ..FieldSpec::BASE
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
        ..FieldSpec::BASE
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
        ..FieldSpec::BASE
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
        ..FieldSpec::BASE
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
    ..FieldSpec::BASE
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

#[cfg(test)]
mod field_kind_tests {
    //! The 3D-1 field kinds and typed refusals (C1.2, C1.3). Pure; run on native and on
    //! `wasm32-wasip1` under Wasmtime (`cargo test -p engine_scene --lib registry`).
    use super::*;

    fn spec(kind: FieldKind) -> FieldSpec {
        FieldSpec {
            name: "v",
            label: "V",
            tooltip: "",
            category: "Test",
            default_value: || Value::Null,
            step: None,
            hidden: false,
            kind,
            ..FieldSpec::BASE
        }
    }

    /// The typed refusal of `kind` for `val`, or a panic naming what was returned instead.
    fn refusal(kind: FieldKind, val: Value) -> FieldRefusal {
        match spec(kind).validate("fixture.c", &val) {
            Err(SceneSdkError::FieldInvalid(r)) => *r,
            other => panic!("{kind:?} {val}: expected FieldInvalid, got {other:?}"),
        }
    }

    fn ok(kind: FieldKind, val: Value) {
        assert!(
            spec(kind).validate("fixture.c", &val).is_ok(),
            "{kind:?} {val}"
        );
    }

    fn shape_refused(kind: FieldKind, val: Value) {
        assert!(
            matches!(
                spec(kind).validate("fixture.c", &val),
                Err(SceneSdkError::ValidationFailed { .. })
            ),
            "{kind:?} {val}"
        );
    }

    /// `2^128 - 2^103`, the smallest magnitude whose nearest `f32` is infinite.
    fn boundary() -> f64 {
        2f64.powi(128) - 2f64.powi(103)
    }

    const FLOAT: FieldKind = FieldKind::Float {
        min: None,
        max: None,
    };
    const BOUNDED: FieldKind = FieldKind::BoundedVec2 {
        min: Some(0.001),
        max: Some(10_000.0),
    };
    const VEC3: FieldKind = FieldKind::Vec3 {
        min: Some(-10_000.0),
        max: Some(10_000.0),
    };

    #[test]
    fn f32_of_refuses_exactly_what_rounds_to_infinity() {
        let b = boundary();
        let below = f64::from_bits(b.to_bits() - 1);
        assert_eq!(f32_of(f64::from(f32::MAX)), Some(f32::MAX));
        assert_eq!(f32_of(below), Some(f32::MAX));
        assert_eq!(f32_of(-below), Some(-f32::MAX));
        assert_eq!(f32_of(b), None);
        assert_eq!(f32_of(-b), None);
        assert_eq!(f32_of(1e39), None);
        assert_eq!(f32_of(f64::INFINITY), None);
        assert_eq!(f32_of(f64::NAN), None);
        assert_eq!(f32_of(0.1), Some(0.1));
        for kind in [FLOAT, FieldKind::Vec2] {
            let item = |n: f64| match kind {
                FieldKind::Vec2 => json!([0.0, n]),
                _ => json!(n),
            };
            ok(kind, item(f64::from(f32::MAX)));
            ok(kind, item(-below));
            let r = refusal(kind, item(b));
            assert_eq!(r.detail, FieldDetail::F32Overflow);
            assert_eq!(r.got, json!(b), "the original number");
            assert_eq!(r.index, (kind == FieldKind::Vec2).then_some(1));
        }
    }

    /// Range violations of every bounded float kind are `out_of_range`, and Float's message is
    /// exactly the one `ValidationFailed` gave.
    #[test]
    fn range_refusals_are_typed_and_keep_their_message() {
        let z = FieldKind::Float {
            min: Some(-10_000.0),
            max: Some(10_000.0),
        };
        let r = refusal(z, json!(20_000.0));
        assert_eq!(
            r.detail,
            FieldDetail::OutOfRange {
                min: Some(-10_000.0),
                max: Some(10_000.0)
            }
        );
        assert_eq!(r.index, None);
        let e = SceneSdkError::FieldInvalid(Box::new(r));
        assert_eq!(
            e.to_string(),
            "Invalid value for `fixture.c.v`: value 20000 exceeds maximum 10000"
        );
        assert_eq!(
            SceneSdkError::FieldInvalid(Box::new(refusal(z, json!(-10_000.5)))).to_string(),
            "Invalid value for `fixture.c.v`: value -10000.5 is below minimum -10000"
        );
        // Out of range wins over f32 overflow, so an old refusal keeps its code.
        assert!(matches!(
            refusal(z, json!(1e39)).detail,
            FieldDetail::OutOfRange { .. }
        ));
        let loc = e.field_location().unwrap();
        assert_eq!(
            (loc.component, loc.field, loc.index),
            ("fixture.c", "v", None)
        );
        assert_eq!(e.field_refusal().unwrap().detail.code(), "out_of_range");
    }

    /// Bounds are inclusive and apply to every axis; the first offending axis is named with
    /// the number as sent.
    #[test]
    fn bounded_vectors_check_each_axis_against_one_inclusive_range() {
        ok(BOUNDED, json!([0.001, 10_000.0]));
        ok(VEC3, json!([-10_000.0, 0, 10_000]));
        for (kind, val, index, got) in [
            (BOUNDED, json!([0.0005, 1.0]), 0, json!(0.0005)),
            (BOUNDED, json!([1.0, 10_000.5]), 1, json!(10_000.5)),
            (
                VEC3,
                json!([0.0, 0.0, 10_000.000_001]),
                2,
                json!(10_000.000_001),
            ),
            (VEC3, json!([20_000.0, -20_000.0, 0.0]), 0, json!(20_000.0)),
        ] {
            let r = refusal(kind, val.clone());
            assert_eq!(r.detail.code(), "out_of_range", "{val}");
            assert_eq!(r.index, Some(index), "{val}");
            assert_eq!(r.got, got, "{val}");
            assert_eq!(r.kind, kind);
            assert!(
                SceneSdkError::FieldInvalid(Box::new(r))
                    .to_string()
                    .contains(&format!("item {index}: value")),
                "{val}"
            );
        }
        let open = FieldKind::Vec3 {
            min: None,
            max: None,
        };
        ok(open, json!([1e30, -1e30, 0.0]));
        let r = refusal(open, json!([0.0, -1e39, 0.0]));
        assert_eq!((r.detail, r.index), (FieldDetail::F32Overflow, Some(1)));
        for bad in [
            json!([1.0]),
            json!([1.0, 2.0, 3.0, 4.0]),
            json!("x"),
            json!([1, "y", 2]),
        ] {
            shape_refused(VEC3, bad);
        }
        shape_refused(BOUNDED, json!([1.0, 2.0, 3.0]));
    }

    /// A quaternion is checked as sent and once rounded to f32, by its squared norm
    /// `((x*x + y*y) + z*z) + w*w` against QUAT_UNIT_TOLERANCE, with its sign kept and nothing
    /// normalized.
    #[test]
    fn quaternions_must_be_unit_before_and_after_f32_rounding() {
        let q = FieldKind::Quat;
        let detail = |val: Value| {
            let r = refusal(q, val.clone());
            assert_eq!(r.index, None, "{val}");
            assert_eq!(r.got, val, "{val}");
            assert_eq!(r.detail.code(), "quat_not_unit", "{val}");
            serde_json::to_value(r.detail).unwrap()
        };
        ok(q, json!([0.0, 0.0, 0.0, 1.0]));
        ok(q, json!([0.0, 0.0, 0.0, -1.0]));
        ok(q, json!([0.5, -0.5, 0.5, -0.5]));
        // Squared norms 1.0000800025 and 1.0000800016: inside as sent and once rounded.
        ok(q, json!([0.0, 0.0, -0.6, 0.800_05]));
        ok(q, json!([0.0, 0.0, 0.0, 1.000_04]));
        // 1.00008, 1.00009 and 1.0001 have norms within 1e-4 of 1, but squared norms
        // 1.0001600064, 1.0001800081 and 1.00020001: refused as sent, as is 1.0002.
        for (w, squared_norm) in [
            (1.000_08, 1.000_08 * 1.000_08),
            (1.000_09, 1.000_09 * 1.000_09),
            (1.0001, 1.0001 * 1.0001),
            (1.0002, 1.0002 * 1.0002),
        ] {
            assert_eq!(
                detail(json!([0.0, 0.0, 0.0, w])),
                json!({"code": "quat_not_unit", "squared_norm": squared_norm,
                    "tolerance": crate::rotation::QUAT_UNIT_TOLERANCE, "after_f32": false}),
                "{w}"
            );
        }
        // [0, 0, 0.5, 0.866083136] has squared norm 1.0000999984635945 as an f64, inside. Its
        // nearest f32s are 0.5 and 0.8660831451416016, whose squared norm is
        // 1.0001000142983685, outside: refused after_f32.
        let d = detail(json!([0.0, 0.0, 0.5, 0.866_083_136]));
        assert_eq!(d["after_f32"], true, "{d}");
        assert_eq!(d["squared_norm"], 1.000_100_014_298_368_5, "{d}");
        assert_eq!(
            SceneSdkError::FieldInvalid(Box::new(refusal(q, json!([0.0, 0.0, 0.0, 2.0]))))
                .to_string(),
            "Invalid value for `fixture.c.v`: quaternion [0.0,0.0,0.0,2.0] has squared norm 4, \
             expected 1 ± 0.0001"
        );
        let r = refusal(q, json!([1e39, 0.0, 0.0, 1.0]));
        assert_eq!((r.detail, r.index), (FieldDetail::F32Overflow, Some(0)));
        for bad in [
            json!([0.0, 0.0, 1.0]),
            json!([0, 0, 0, 1, 0]),
            json!({"w": 1}),
        ] {
            shape_refused(q, bad);
        }
    }

    #[test]
    fn details_serialize_with_their_code() {
        assert_eq!(
            serde_json::to_value(FieldDetail::OutOfRange {
                min: Some(0.001),
                max: None
            })
            .unwrap(),
            json!({"code": "out_of_range", "min": 0.001})
        );
        assert_eq!(
            serde_json::to_value(FieldDetail::F32Overflow).unwrap(),
            json!({"code": "f32_overflow"})
        );
        assert_eq!(
            serde_json::to_value(FieldDetail::NonFinite).unwrap(),
            json!({"code": "non_finite"})
        );
        assert_eq!(
            serde_json::to_value(FieldDetail::QuatNotUnit {
                squared_norm: 2.0,
                tolerance: 1e-4,
                after_f32: false
            })
            .unwrap(),
            json!({"code": "quat_not_unit", "squared_norm": 2.0, "tolerance": 1e-4, "after_f32": false})
        );
        let legacy = SceneSdkError::ValidationFailed {
            component: "c".into(),
            field: "f".into(),
            reason: "r".into(),
        };
        assert_eq!(legacy.field_location().unwrap().field, "f");
        assert!(legacy.field_refusal().is_none());
        assert!(SceneSdkError::UnknownEntity(1).field_location().is_none());
    }

    /// A creation-only detail serializes as its bare code. No registered component field and
    /// no published scene property is creation-only yet (component fields get the policy with
    /// the descriptor sweep, C1.4b); the reserved `space` specs are, and `FieldSpec::BASE`
    /// stays editable.
    #[test]
    fn creation_only_details_serialize_and_no_registered_field_is_creation_only() {
        for (detail, code) in [
            (FieldDetail::SceneSpaceImmutable, "scene_space_immutable"),
            (FieldDetail::PrefabSpaceImmutable, "prefab_space_immutable"),
        ] {
            assert_eq!(serde_json::to_value(detail).unwrap(), json!({"code": code}));
            assert_eq!(detail.code(), code);
            assert!(detail.is_creation_only());
            assert!(detail.hint().contains("create a new"), "{code}");
        }
        for detail in [
            FieldDetail::OutOfRange {
                min: None,
                max: None,
            },
            FieldDetail::F32Overflow,
            FieldDetail::NonFinite,
            FieldDetail::QuatNotUnit {
                squared_norm: 2.0,
                tolerance: 1e-4,
                after_f32: false,
            },
        ] {
            assert!(!detail.is_creation_only(), "{detail:?}");
        }
        assert_eq!(FieldSpec::BASE.edit, EditPolicy::Editable);
        let mut registry = ComponentRegistry::with_engine_defaults();
        crate::starter::register_starter_pack(&mut registry, &mut crate::PrefabRegistry::new());
        for c in registry.iter() {
            for field in c.fields {
                assert_eq!(
                    field.edit,
                    EditPolicy::Editable,
                    "{}.{}",
                    c.stable_id,
                    field.name
                );
            }
        }
        for field in crate::metadata::FIELDS {
            assert_eq!(
                field.edit,
                EditPolicy::Editable,
                "scene.properties.{}",
                field.name
            );
        }
        for field in crate::metadata::RESERVED {
            assert!(
                matches!(field.edit, EditPolicy::CreationOnly(d) if d.is_creation_only()),
                "{}",
                field.name
            );
        }
    }

    /// The constructed `f32-overflow-v3` fixture (a map at `xy` 1e39, a prefab at -1e39) still
    /// opens unchanged; validation refuses both positions with the f32_overflow code, and Play
    /// (instantiate) refuses the map entity's own position and then, once that is fixed, the
    /// prefab instance's (entity 2), each with its axis and the stored number.
    #[test]
    fn a_map_and_prefab_past_the_f32_range_open_and_are_refused_by_validation() {
        const MAP: &str = include_str!(
            "../../../testdata/upgrade/constructed/f32-overflow-v3/scenes/far.scene.json"
        );
        const PREFAB: &str = include_str!(
            "../../../testdata/upgrade/constructed/f32-overflow-v3/prefabs/far_beacon.prefab.json"
        );
        let registry = ComponentRegistry::with_engine_defaults();
        let doc = crate::SceneDocument::from_json(MAP).unwrap();
        let prefab = crate::PrefabDocument::from_json(PREFAB).unwrap();
        assert_eq!(
            doc.to_json_pretty().unwrap(),
            MAP,
            "opened without a rewrite"
        );
        assert_eq!(prefab.to_json_pretty().unwrap(), PREFAB);
        let transform = registry.get("engine.transform").unwrap();
        let own = &doc.entities[&crate::SceneEntityId(1)].components["engine.transform"];
        let r = match transform.validate_object(own) {
            Err(SceneSdkError::FieldInvalid(r)) => r,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            (r.field.as_str(), r.index, &r.got),
            ("xy", Some(0), &json!(1e39))
        );
        let r = match transform.validate_object(&prefab.components["engine.transform"]) {
            Err(SceneSdkError::FieldInvalid(r)) => r,
            other => panic!("{other:?}"),
        };
        assert_eq!((r.index, &r.got), (Some(1), &json!(-1e39)));
        let mut prefabs = crate::PrefabRegistry::new();
        prefabs.register(prefab);
        let problems = crate::preview::validate_scene(&doc, &registry, &prefabs, &[]);
        for id in [1, 2] {
            assert!(
                problems
                    .iter()
                    .any(|p| p.entity == Some(crate::SceneEntityId(id))
                        && p.code == Some("f32_overflow")
                        && p.message.contains("does not fit in an f32")),
                "entity {id}: {problems:?}"
            );
        }
        let played = |doc: &crate::SceneDocument| match doc.instantiate(
            &mut World::new(),
            &registry,
            &prefabs,
        ) {
            Err(SceneSdkError::FieldInvalid(r)) => *r,
            other => panic!("{:?}", other.map(|_| ())),
        };
        let r = played(&doc);
        assert_eq!(
            (r.detail, r.index, &r.got),
            (FieldDetail::F32Overflow, Some(0), &json!(1e39))
        );
        let mut fixed = doc.clone();
        fixed
            .entities
            .get_mut(&crate::SceneEntityId(1))
            .unwrap()
            .components
            .insert("engine.transform".into(), json!({"xy": [0.0, 0.0]}));
        let r = played(&fixed);
        assert_eq!(
            (r.detail, r.index, &r.got),
            (FieldDetail::F32Overflow, Some(1), &json!(-1e39))
        );
        assert_eq!(r.component, "engine.transform");
    }
}
