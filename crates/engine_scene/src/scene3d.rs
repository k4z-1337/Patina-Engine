//! The components of a 3D scene: camera, mesh, light and linear motion. Each stores what was
//! authored, including settings its mode leaves unused, and never reads a file.
//!
//! No scene can use them yet: every 2D document refuses them, and no host opens a 3D one.

use crate::registry::{
    ComponentDescriptor, FieldDetail, FieldKind, FieldSpec, MAX_POSITION_M, ResolvedRefusal, Spaces,
};
use engine_mesh::{
    Authored3dError, Authored3dProblem, AuthoredCamera3d, AuthoredLight3d, AuthoredMesh3d, Light3d,
    MSAA_SAMPLES_3D,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

/// Stable ID of the 3D camera.
pub const CAMERA: &str = "engine.camera3d";
/// Stable ID of the 3D mesh.
pub const MESH: &str = "engine.mesh3d";
/// Stable ID of the 3D light.
pub const LIGHT: &str = "engine.light3d";
/// Stable ID of the 3D linear motion.
pub const LINEAR_MOTION: &str = "engine.linear_motion3d";

/// The complete `engine.linear_motion3d` component: a straight move from where the entity
/// starts, by `delta_m`, over `duration_ticks`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AuthoredLinearMotion3d {
    /// The whole move, metres.
    pub delta_m: [f64; 3],
    /// How long it takes, in ticks of 1/60 second. At least 1.
    pub duration_ticks: u32,
}

impl Default for AuthoredLinearMotion3d {
    fn default() -> Self {
        Self {
            delta_m: [0.0; 3],
            duration_ticks: 60,
        }
    }
}

/// `T`'s default for the field `key`, as stored.
fn default_of<T: Default + Serialize>(key: &str) -> Value {
    json!(T::default())[key].take()
}

fn decode<T: DeserializeOwned>(val: &Value) -> Result<T, String> {
    serde_json::from_value(val.clone()).map_err(|e| e.to_string())
}

/// The same refusal as the registry words it.
fn refusal(error: Authored3dError) -> ResolvedRefusal {
    let detail = match error.problem {
        Authored3dProblem::F32Overflow => FieldDetail::F32Overflow,
        Authored3dProblem::OutOfRange { min, max } => FieldDetail::OutOfRange { min, max },
        Authored3dProblem::NotOneOf { allowed } => FieldDetail::NotOneOf { allowed },
        Authored3dProblem::OrderViolation {
            other,
            at_least,
            after_f32,
        } => FieldDetail::FieldOrderViolation {
            other,
            at_least,
            after_f32,
        },
        Authored3dProblem::NotUnit {
            squared_norm,
            tolerance,
            after_f32,
        } => FieldDetail::Vec3NotUnit {
            squared_norm,
            tolerance,
            after_f32,
        },
        Authored3dProblem::AlphaNotOpaque => FieldDetail::ColorAlphaNotOpaque,
        Authored3dProblem::RequiredInMode { mode_field, mode } => {
            FieldDetail::RequiredInMode { mode_field, mode }
        }
        Authored3dProblem::WrongExtension { expected } => FieldDetail::AssetExtension { expected },
        // `NonFinite`, and any reason added later without a code of its own.
        _ => FieldDetail::NonFinite,
    };
    ResolvedRefusal {
        field: error.field,
        index: error.index,
        detail,
    }
}

/// Runs `check` on the complete object `val`. The registry has checked each field already, so
/// one that does not decode is left for `apply_to_entity` to report.
fn check<T: DeserializeOwned>(
    val: &Value,
    check: impl FnOnce(T) -> Result<(), Authored3dError>,
) -> Result<(), ResolvedRefusal> {
    decode(val).map_or(Ok(()), |authored| check(authored).map_err(refusal))
}

const fn at_least(min: f64) -> FieldKind {
    FieldKind::Float {
        min: Some(min),
        max: None,
    }
}

const fn between(min: f64, max: f64) -> FieldKind {
    FieldKind::Float {
        min: Some(min),
        max: Some(max),
    }
}

/// A field whose default is its type's.
macro_rules! field {
    ($component:ty, $name:literal, $label:literal, $category:literal, $kind:expr, $step:expr, $tooltip:literal) => {
        FieldSpec {
            name: $name,
            label: $label,
            tooltip: $tooltip,
            category: $category,
            default_value: || default_of::<$component>($name),
            step: $step,
            kind: $kind,
            ..FieldSpec::BASE
        }
    };
}

static CAMERA_FIELDS: &[FieldSpec] = &[
    field!(
        AuthoredCamera3d,
        "active",
        "Active",
        "Camera",
        FieldKind::Bool,
        None,
        "Whether this camera can be chosen to show the scene."
    ),
    field!(
        AuthoredCamera3d,
        "order",
        "Order",
        "Camera",
        // Lossless: an i32 fits an i64.
        FieldKind::Int {
            min: Some(i32::MIN as i64),
            max: Some(i32::MAX as i64),
        },
        None,
        "Of several active cameras, the lowest order shows the scene; the lowest entity ID breaks a tie."
    ),
    field!(
        AuthoredCamera3d,
        "projection",
        "Projection",
        "Lens",
        FieldKind::Enum(&["perspective", "orthographic"]),
        None,
        "perspective makes distant things smaller; orthographic keeps their size."
    ),
    field!(
        AuthoredCamera3d,
        "fov_y_radians",
        "Field of view",
        "Lens",
        between(0.01, std::f64::consts::PI - 0.01),
        Some(0.01),
        "Vertical field of view in radians. Used while projection is perspective."
    ),
    field!(
        AuthoredCamera3d,
        "vertical_size",
        "View height",
        "Lens",
        at_least(0.0001),
        Some(0.5),
        "Height of the view in metres. Used while projection is orthographic."
    ),
    field!(
        AuthoredCamera3d,
        "near",
        "Near plane",
        "Lens",
        at_least(0.0001),
        Some(0.01),
        "Nothing nearer than this many metres is drawn."
    ),
    field!(
        AuthoredCamera3d,
        "far",
        "Far plane",
        "Lens",
        FieldKind::Float {
            min: None,
            max: None,
        },
        Some(1.0),
        "Nothing farther than this many metres is drawn. At least 0.001 more than near."
    ),
    field!(
        AuthoredCamera3d,
        "exposure",
        "Exposure",
        "Picture",
        between(0.0001, 64.0),
        Some(0.1),
        "Brightness multiplier, applied before tone mapping."
    ),
    field!(
        AuthoredCamera3d,
        "sky_mode",
        "Background",
        "Picture",
        FieldKind::Enum(&["procedural", "solid", "transparent"]),
        None,
        "What is drawn behind the scene: a procedural sky, solid_color, or nothing."
    ),
    field!(
        AuthoredCamera3d,
        "solid_color",
        "Background colour",
        "Picture",
        FieldKind::Color,
        None,
        "Used while sky_mode is solid."
    ),
    field!(
        AuthoredCamera3d,
        "resolution",
        "Resolution",
        "Picture",
        FieldKind::Enum(&["pixel_art", "native"]),
        None,
        "pixel_art draws at a low resolution and scales it up; native uses the window's own."
    ),
    field!(
        AuthoredCamera3d,
        "scale_factor",
        "Resolution scale",
        "Picture",
        between(0.25, 2.0),
        Some(0.05),
        "Multiplies the window's resolution. Used while resolution is native."
    ),
    field!(
        AuthoredCamera3d,
        "msaa_samples",
        "Edge smoothing samples",
        "Picture",
        FieldKind::IntOneOf(MSAA_SAMPLES_3D),
        None,
        "Samples per pixel: 1 for none, 4 for smoother edges. Used while resolution is native."
    ),
];

/// The 3D camera.
pub(crate) fn camera_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: CAMERA,
        display_name: "3D Camera",
        category: "3D",
        fields: CAMERA_FIELDS,
        default_json: || json!(AuthoredCamera3d::default()),
        serialize_entity: |world, entity| {
            let authored = world.get::<&AuthoredCamera3d>(entity).ok()?;
            Some(json!(*authored))
        },
        // The stored settings and the camera made from them, always replaced together.
        apply_to_entity: |world, entity, val| {
            let authored: AuthoredCamera3d = decode(val)?;
            let camera = authored.derive_camera().map_err(|e| e.to_string())?;
            let _ = world.insert(entity, (authored, camera));
            Ok(())
        },
        validate_resolved: Some(|val| {
            check(val, |camera: AuthoredCamera3d| {
                camera.derive_camera().map(drop)
            })
        }),
        spaces: Spaces::ThreeD,
        ..ComponentDescriptor::BASE
    }
}

static MESH_FIELDS: &[FieldSpec] = &[
    field!(
        AuthoredMesh3d,
        "source",
        "Shape",
        "Mesh",
        FieldKind::Enum(&["box", "plane", "sphere", "glb"]),
        None,
        "A built-in shape one metre across, sized by the entity's scale, or glb for a model file."
    ),
    field!(
        AuthoredMesh3d,
        "glb",
        "Model file",
        "Mesh",
        FieldKind::Asset { kind: "glb" },
        None,
        "A .glb model in the project. Required while source is glb, and kept otherwise."
    ),
    field!(
        AuthoredMesh3d,
        "tint",
        "Tint",
        "Mesh",
        FieldKind::Color,
        None,
        "Multiplies the material's colour."
    ),
    field!(
        AuthoredMesh3d,
        "cast_shadows",
        "Casts shadows",
        "Shadows",
        FieldKind::Bool,
        None,
        "Whether it casts shadows."
    ),
    field!(
        AuthoredMesh3d,
        "receive_shadows",
        "Receives shadows",
        "Shadows",
        FieldKind::Bool,
        None,
        "Whether shadows fall on it."
    ),
];

/// The 3D mesh.
pub(crate) fn mesh_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: MESH,
        display_name: "3D Mesh",
        category: "3D",
        fields: MESH_FIELDS,
        default_json: || json!(AuthoredMesh3d::default()),
        serialize_entity: |world, entity| {
            let authored = world.get::<&AuthoredMesh3d>(entity).ok()?;
            Some(json!(*authored))
        },
        // The renderer's mesh needs loaded assets, which the host that owns them resolves.
        apply_to_entity: |world, entity, val| {
            let authored: AuthoredMesh3d = decode(val)?;
            authored.validate().map_err(|e| e.to_string())?;
            let _ = world.insert_one(entity, authored);
            Ok(())
        },
        validate_resolved: Some(|val| check(val, |mesh: AuthoredMesh3d| mesh.validate())),
        spaces: Spaces::ThreeD,
        ..ComponentDescriptor::BASE
    }
}

static LIGHT_FIELDS: &[FieldSpec] = &[
    field!(
        AuthoredLight3d,
        "kind",
        "Kind",
        "Light",
        FieldKind::Enum(&["directional", "point", "spot"]),
        None,
        "directional lights everything from one side, like the sun; point shines all around; spot shines in a cone."
    ),
    field!(
        AuthoredLight3d,
        "color",
        "Colour",
        "Light",
        FieldKind::Color,
        None,
        "The light's colour. Its alpha must be 1."
    ),
    field!(
        AuthoredLight3d,
        "intensity",
        "Brightness",
        "Light",
        at_least(0.0),
        Some(0.1),
        "Linear brightness."
    ),
    field!(
        AuthoredLight3d,
        "radius_m",
        "Reach",
        "Light",
        at_least(0.001),
        Some(0.1),
        "How far the light reaches, in metres, fading evenly to nothing. Used by point and spot lights."
    ),
    field!(
        AuthoredLight3d,
        "direction",
        "Direction",
        "Light",
        FieldKind::UnitVec3,
        Some(0.05),
        "A direction of length 1, turned with the entity: toward the sun for a directional light, the way the light shines for a spot."
    ),
    field!(
        AuthoredLight3d,
        "inner_deg",
        "Inner angle",
        "Cone",
        between(0.0, 180.0),
        Some(1.0),
        "Degrees from the middle of a spot's cone to where it starts to fade."
    ),
    field!(
        AuthoredLight3d,
        "outer_deg",
        "Outer angle",
        "Cone",
        between(0.01, 180.0),
        Some(1.0),
        "Degrees from the middle of a spot's cone to its edge. At least inner_deg."
    ),
    field!(
        AuthoredLight3d,
        "shadows",
        "Casts shadows",
        "Light",
        FieldKind::Bool,
        None,
        "Whether a directional light casts shadows. Kept, but unused, on point and spot lights."
    ),
];

/// The 3D light.
pub(crate) fn light_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: LIGHT,
        display_name: "3D Light",
        category: "3D",
        fields: LIGHT_FIELDS,
        default_json: || json!(AuthoredLight3d::default()),
        serialize_entity: |world, entity| {
            let light = world.get::<&Light3d>(entity).ok()?;
            Some(json!(light.authored()))
        },
        apply_to_entity: |world, entity, val| {
            let light = Light3d::from_authored(decode(val)?).map_err(|e| e.to_string())?;
            let _ = world.insert_one(entity, light);
            Ok(())
        },
        validate_resolved: Some(|val| check(val, |light| Light3d::from_authored(light).map(drop))),
        spaces: Spaces::ThreeD,
        ..ComponentDescriptor::BASE
    }
}

static MOTION_FIELDS: &[FieldSpec] = &[
    field!(
        AuthoredLinearMotion3d,
        "delta_m",
        "Move by",
        "Motion",
        // The longest move between two places a 3D scene allows.
        FieldKind::Vec3 {
            min: Some(-2.0 * MAX_POSITION_M),
            max: Some(2.0 * MAX_POSITION_M),
        },
        Some(0.1),
        "The whole move from where the entity starts, in metres."
    ),
    field!(
        AuthoredLinearMotion3d,
        "duration_ticks",
        "Duration (ticks)",
        "Motion",
        // Lossless: a u32 fits an i64.
        FieldKind::Int {
            min: Some(1),
            max: Some(u32::MAX as i64),
        },
        None,
        "How long the move takes, in ticks of 1/60 second. The entity then stays at the end."
    ),
];

/// The 3D linear motion.
pub(crate) fn motion_descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: LINEAR_MOTION,
        display_name: "3D Linear Motion",
        category: "3D",
        fields: MOTION_FIELDS,
        default_json: || json!(AuthoredLinearMotion3d::default()),
        serialize_entity: |world, entity| {
            let authored = world.get::<&AuthoredLinearMotion3d>(entity).ok()?;
            Some(json!(*authored))
        },
        apply_to_entity: |world, entity, val| {
            let _ = world.insert_one(entity, decode::<AuthoredLinearMotion3d>(val)?);
            Ok(())
        },
        spaces: Spaces::ThreeD,
        ..ComponentDescriptor::BASE
    }
}
