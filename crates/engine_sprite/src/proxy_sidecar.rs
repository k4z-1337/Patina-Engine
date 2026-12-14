//! Proxy sidecar v1 (ADR-0007 L2 amendment; L2a addendum §2.3): the game-data file
//! `<kit>.lighting.json` that carries each sprite's reviewed light proxy, emissive rects, light
//! anchors and review rows. Every struct rejects unknown fields; numbers are `f64` in JSON and
//! are cast once to `f32` for [`LightProxy`].
//!
//! The sidecar stores no light colour, intensity, radius or bands: a light names a `kind` of the
//! game's preset table ([`PresetTable`]), and `import-r2` asserts and drops those fields.

use std::collections::BTreeMap;
use std::fmt;

use engine_assets::{Handle, ImageAsset};
use engine_render::lighting::{
    DEFAULT_PROXY_ALPHA_CUTOFF, ExitGroup, GableAxis, LightProxy, MAX_PROXY_PARTS, PartShape,
    ProxyError, ProxyPart, ReceiverMask,
};
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// The only sidecar version this tool reads and writes.
pub const SIDECAR_VERSION: u32 = 1;
/// The only unit: world px relative to the sprite's foot.
pub const UNITS: &str = "world_px";
/// The tool's own part cap, checked before `LightProxy::validate()` (= the engine's
/// [`MAX_PROXY_PARTS`]).
pub const MAX_PARTS: usize = MAX_PROXY_PARTS;

fn yes() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn one() -> f64 {
    1.0
}

fn half() -> f64 {
    0.5
}

/// A whole sidecar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sidecar {
    /// Always [`SIDECAR_VERSION`].
    pub version: u32,
    /// Always [`UNITS`].
    pub units: String,
    /// The file this sidecar was imported from, with its digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<SourceRef>,
    pub objects: BTreeMap<String, Object>,
}

/// A source file and its sha256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRef {
    pub file: String,
    pub sha256: String,
}

/// Fit class (ADR-0007 §4.2 templates).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    Building,
    Tree,
    Bush,
    SmallProp,
    Post,
    Character,
    Flat,
}

/// How the proxy was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fit {
    Auto,
    Reviewed,
    Override,
}

/// The receiver mode (`LitSurface`): reconstruct on the proxy, or flat on the ground.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Receiver {
    #[default]
    Proxy,
    Ground,
}

/// Gable ridge direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    #[default]
    Y,
    X,
}

impl From<Axis> for GableAxis {
    fn from(a: Axis) -> Self {
        match a {
            Axis::Y => GableAxis::Y,
            Axis::X => GableAxis::X,
        }
    }
}

/// One proxy part, world px relative to the foot (r2 part encoding; r2's `slab` is
/// `silhouette`). Common fields: `carve` (default false), `casts` (default true), `exit_group`
/// (a name, numbered per object in first-appearance order) and `role` (free text, never read).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum PartDesc {
    Box {
        min: [f64; 3],
        max: [f64; 3],
        #[serde(default)]
        carve: bool,
        #[serde(default = "yes", skip_serializing_if = "is_true")]
        casts: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
    },
    Gable {
        x0: f64,
        x1: f64,
        y0: f64,
        y1: f64,
        eave: f64,
        ridge: f64,
        #[serde(default)]
        axis: Axis,
        #[serde(default)]
        carve: bool,
        #[serde(default = "yes", skip_serializing_if = "is_true")]
        casts: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
    },
    Cylinder {
        center: [f64; 2],
        radii: [f64; 2],
        h: [f64; 2],
        #[serde(default)]
        carve: bool,
        #[serde(default = "yes", skip_serializing_if = "is_true")]
        casts: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
    },
    Ellipsoid {
        center: [f64; 3],
        radii: [f64; 3],
        #[serde(default)]
        carve: bool,
        #[serde(default = "yes", skip_serializing_if = "is_true")]
        casts: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
    },
    Capsule {
        center: [f64; 2],
        radius: f64,
        h: [f64; 2],
        #[serde(default)]
        carve: bool,
        #[serde(default = "yes", skip_serializing_if = "is_true")]
        casts: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
    },
    /// A thin slab, always carved (its `carve` must be true).
    Silhouette {
        plane_y: f64,
        thickness: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        alpha_cutoff: Option<f64>,
        x: [f64; 2],
        h: [f64; 2],
        #[serde(default = "yes")]
        carve: bool,
        #[serde(default = "yes", skip_serializing_if = "is_true")]
        casts: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
    },
}

/// The fields every part carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartFlags<'a> {
    pub carve: bool,
    pub casts: bool,
    pub exit_group: Option<&'a str>,
}

impl PartDesc {
    /// `carve`, `casts` and `exit_group` of any shape.
    pub fn flags(&self) -> PartFlags<'_> {
        let (carve, casts, g) = match self {
            Self::Box {
                carve,
                casts,
                exit_group,
                ..
            }
            | Self::Gable {
                carve,
                casts,
                exit_group,
                ..
            }
            | Self::Cylinder {
                carve,
                casts,
                exit_group,
                ..
            }
            | Self::Ellipsoid {
                carve,
                casts,
                exit_group,
                ..
            }
            | Self::Capsule {
                carve,
                casts,
                exit_group,
                ..
            }
            | Self::Silhouette {
                carve,
                casts,
                exit_group,
                ..
            } => (*carve, *casts, exit_group),
        };
        PartFlags {
            carve,
            casts,
            exit_group: g.as_deref(),
        }
    }

    /// Whether the sprite's alpha gates the part (silhouettes always).
    pub fn is_carved(&self) -> bool {
        matches!(self, Self::Silhouette { .. }) || self.flags().carve
    }

    /// The type name (r2 / v1 `type`).
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Box { .. } => "box",
            Self::Gable { .. } => "gable",
            Self::Cylinder { .. } => "cylinder",
            Self::Ellipsoid { .. } => "ellipsoid",
            Self::Capsule { .. } => "capsule",
            Self::Silhouette { .. } => "silhouette",
        }
    }

    /// The engine shape, every number cast once from `f64` to `f32`.
    pub fn shape(&self) -> PartShape {
        let f = |v: f64| v as f32;
        match *self {
            Self::Box { min, max, .. } => PartShape::Box {
                min: Vec3::new(f(min[0]), f(min[1]), f(min[2])),
                max: Vec3::new(f(max[0]), f(max[1]), f(max[2])),
            },
            Self::Gable {
                x0,
                x1,
                y0,
                y1,
                eave,
                ridge,
                axis,
                ..
            } => PartShape::Gable {
                min: Vec2::new(f(x0), f(y0)),
                max: Vec2::new(f(x1), f(y1)),
                eave: f(eave),
                ridge: f(ridge),
                axis: axis.into(),
            },
            Self::Cylinder {
                center, radii, h, ..
            } => PartShape::Cylinder {
                center: Vec2::new(f(center[0]), f(center[1])),
                radii: Vec2::new(f(radii[0]), f(radii[1])),
                h: [f(h[0]), f(h[1])],
            },
            Self::Ellipsoid { center, radii, .. } => PartShape::Ellipsoid {
                center: Vec3::new(f(center[0]), f(center[1]), f(center[2])),
                radii: Vec3::new(f(radii[0]), f(radii[1]), f(radii[2])),
            },
            Self::Capsule {
                center, radius, h, ..
            } => PartShape::Capsule {
                center: Vec2::new(f(center[0]), f(center[1])),
                radius: f(radius),
                h: [f(h[0]), f(h[1])],
            },
            Self::Silhouette {
                plane_y,
                thickness,
                alpha_cutoff,
                x,
                h,
                ..
            } => PartShape::Silhouette {
                plane_y: f(plane_y),
                thickness: f(thickness),
                x: [f(x[0]), f(x[1])],
                h: [f(h[0]), f(h[1])],
                alpha_cutoff: alpha_cutoff.map_or(DEFAULT_PROXY_ALPHA_CUTOFF, f),
            },
        }
    }

    /// Front edge (max ground Y) of the part's `H = 0` section in `f64`, `None` when the part
    /// does not touch the ground (reference `ground_footprint_front`).
    pub fn ground_front(&self) -> Option<f64> {
        match *self {
            Self::Box { min, max, .. } => (min[2] <= 0.0).then_some(max[1]),
            Self::Silhouette { plane_y, h, .. } => (h[0] <= 0.0).then_some(plane_y),
            Self::Gable { y1, .. } => Some(y1),
            Self::Cylinder {
                center, radii, h, ..
            } => (h[0] <= 0.0).then_some(center[1] + radii[1]),
            Self::Capsule {
                center, radius, h, ..
            } => (h[0] <= 0.0).then_some(center[1] + radius),
            Self::Ellipsoid { center, radii, .. } => {
                let (cz, rz) = (center[2], radii[2]);
                if cz - rz > 0.0 {
                    None
                } else {
                    let q = cz / rz;
                    Some(center[1] + radii[1] * (1.0 - q * q).max(0.0).sqrt())
                }
            }
        }
    }

    /// The X extent of the part's plan projection, for the contact footprint (reference
    /// `_contact`).
    pub fn footprint_x(&self) -> [f64; 2] {
        match *self {
            Self::Box { min, max, .. } => [min[0], max[0]],
            Self::Silhouette { x, .. } => x,
            Self::Gable { x0, x1, .. } => [x0, x1],
            Self::Cylinder { center, radii, .. } => [center[0] - radii[0], center[0] + radii[0]],
            Self::Capsule { center, radius, .. } => [center[0] - radius, center[0] + radius],
            Self::Ellipsoid { center, radii, .. } => [center[0] - radii[0], center[0] + radii[0]],
        }
    }
}

/// A light anchor: only the anchor, the preset kind and the halo flag. Colour, radius,
/// intensity and bands come from the game's preset of that kind and fail to parse here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LightAnchor {
    pub kind: String,
    /// `[X, Y, H]` world px relative to the foot (the `LightHeight` anchor).
    pub pos: [f64; 3],
    #[serde(default)]
    pub glow: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// An authored anchor that is not rendered (review data).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProposedLight {
    pub kind: String,
    pub pos: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Receiver mask: the parts of `group` reconstruct first inside the mask (ADR-0007 §5). `rule`
/// is the derivation rule (the fitting tool checks the rule); `path` is an R8 or greyscale PNG relative
/// to the sidecar, with the sprite image's size.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaskDesc {
    pub group: String,
    pub rule: String,
    pub path: String,
}

/// One authored art row: a row boundary in image texels (row r is the line between pixel rows
/// r − 1 and r) and how the author found it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtRow {
    pub row: i32,
    #[serde(default)]
    pub how: String,
}

/// The building rows check (iv) compares against. Required for `class: building`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtRows {
    pub wall_base: ArtRow,
    pub eave: ArtRow,
    pub apex: ArtRow,
    pub back_ridge: ArtRow,
}

/// One sprite's entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Object {
    /// Image path relative to the art root.
    pub image: String,
    /// sha256 of the image file; checked fail-closed.
    pub image_sha256: String,
    /// Crop to the `alpha > 0` bbox before anything else; pivot, rows and rects then refer to
    /// the cropped image.
    #[serde(default, skip_serializing_if = "is_false")]
    pub crop_to_bbox: bool,
    /// The kit index key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kit_name: Option<String>,
    /// The foot in image texels: the 1x pivot rule, or the HD registration when
    /// `texel_scale != 1`.
    pub pivot_px: [i32; 2],
    pub class: Class,
    pub fit: Fit,
    pub reviewed: bool,
    #[serde(default = "yes")]
    pub casts: bool,
    #[serde(default)]
    pub receiver: Receiver,
    /// Joins split sprites into one `LightGroup` (absent: one per instance).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_group: Option<String>,
    #[serde(default = "half")]
    pub wrap: f64,
    #[serde(default)]
    pub normal_strength: f64,
    /// Carving cutoff for non-silhouette parts (absent: `8.5 / 255`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha_cutoff: Option<f64>,
    #[serde(default = "one")]
    pub texel_scale: f64,
    pub proxy: Vec<PartDesc>,
    #[serde(default)]
    pub emissive_rects: Vec<[i32; 4]>,
    #[serde(default = "one")]
    pub emissive_strength: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_tint: Option<[u8; 3]>,
    #[serde(default)]
    pub lights: Vec<LightAnchor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub proposed_lights: Vec<ProposedLight>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receiver_mask: Option<MaskDesc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub art_rows: Option<ArtRows>,
    /// Excuses only the attachment check's 0.5 px front tolerance; never a part below the foot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachment_exception: Option<String>,
    /// Derived (`check --write-report`); never read back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screenfit: Option<serde_json::Value>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// One light kind of the game's preset table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub color: [u8; 3],
    pub radius: f64,
    pub intensity: f64,
    pub bands: u32,
}

/// `{kind: preset}`: game data (`--presets`).
pub type PresetTable = BTreeMap<String, Preset>;

/// Why a sidecar or one of its objects was rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum SidecarError {
    /// Not valid sidecar JSON (syntax, schema or an unknown field).
    Schema(String),
    /// `version` is not [`SIDECAR_VERSION`].
    Version(u32),
    /// `units` is not [`UNITS`].
    Units(String),
    /// More than [`MAX_PROXY_PARTS`] parts: the tool's own cap, checked before `validate()`.
    TooManyParts(usize),
    /// A silhouette part with `carve: false`.
    SilhouetteNotCarved { part: usize },
    /// The receiver mask names an exit group no part has.
    UnknownMaskGroup(String),
    /// `LightProxy::validate()` failed.
    Proxy(ProxyError),
}

impl SidecarError {
    /// The CLI exit code: 1 for a failed check, 2 for bad input.
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::Schema(_)
            | Self::Version(_)
            | Self::Units(_)
            | Self::SilhouetteNotCarved { .. } => 2,
            Self::TooManyParts(_) | Self::UnknownMaskGroup(_) | Self::Proxy(_) => 1,
        }
    }
}

impl fmt::Display for SidecarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schema(e) => write!(f, "sidecar schema: {e}"),
            Self::Version(v) => {
                write!(
                    f,
                    "sidecar version {v} (supported version {SIDECAR_VERSION})"
                )
            }
            Self::Units(u) => write!(f, "sidecar units {u:?} (must be {UNITS:?})"),
            Self::TooManyParts(n) => write!(f, "part cap: {n} parts (max {MAX_PARTS})"),
            Self::SilhouetteNotCarved { part } => {
                write!(
                    f,
                    "part {part}: a silhouette is always carved (carve must be true)"
                )
            }
            Self::UnknownMaskGroup(g) => {
                write!(f, "receiver mask group {g:?} is no part's exit group")
            }
            Self::Proxy(e) => write!(f, "validate(): {e}"),
        }
    }
}

impl std::error::Error for SidecarError {}

impl Sidecar {
    /// Parses and checks `version` and `units`.
    pub fn from_json(text: &str) -> Result<Self, SidecarError> {
        let s: Sidecar =
            serde_json::from_str(text).map_err(|e| SidecarError::Schema(e.to_string()))?;
        if s.version != SIDECAR_VERSION {
            return Err(SidecarError::Version(s.version));
        }
        if s.units != UNITS {
            return Err(SidecarError::Units(s.units));
        }
        for o in s.objects.values() {
            o.check_schema()?;
        }
        Ok(s)
    }

    /// Pretty JSON with a trailing newline; deterministic (sorted objects, fixed field order).
    pub fn to_json(&self) -> String {
        let mut s = serde_json::to_string_pretty(self).expect("a sidecar always serializes");
        s.push('\n');
        s
    }
}

impl Object {
    /// Schema rules serde cannot express: silhouettes are carved.
    pub fn check_schema(&self) -> Result<(), SidecarError> {
        for (i, p) in self.proxy.iter().enumerate() {
            if let PartDesc::Silhouette { carve: false, .. } = p {
                return Err(SidecarError::SilhouetteNotCarved { part: i });
            }
        }
        Ok(())
    }

    /// Exit-group names in first-appearance order: name `k` of the list is `ExitGroup(k)`.
    pub fn exit_group_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = Vec::new();
        for p in &self.proxy {
            if let Some(g) = p.flags().exit_group
                && !names.contains(&g)
            {
                names.push(g);
            }
        }
        names
    }

    /// The engine parts: shapes cast to `f32`, exit-group names numbered in first-appearance
    /// order. Checks the tool's own part cap first.
    pub fn proxy_parts(&self) -> Result<Vec<ProxyPart>, SidecarError> {
        if self.proxy.len() > MAX_PARTS {
            return Err(SidecarError::TooManyParts(self.proxy.len()));
        }
        self.check_schema()?;
        let names = self.exit_group_names();
        Ok(self
            .proxy
            .iter()
            .map(|p| {
                let fl = p.flags();
                ProxyPart {
                    shape: p.shape(),
                    carve: fl.carve,
                    casts: fl.casts,
                    exit_group: fl
                        .exit_group
                        .and_then(|g| names.iter().position(|n| *n == g))
                        .map(|k| ExitGroup(k as u8)),
                }
            })
            .collect())
    }

    /// The engine [`LightProxy`]; `mask_image` supplies the loaded receiver mask. Ends in
    /// [`LightProxy::validate`].
    pub fn to_light_proxy(
        &self,
        mask_image: impl FnOnce(&MaskDesc) -> Handle<ImageAsset>,
    ) -> Result<LightProxy, SidecarError> {
        let (mut proxy, group) = self.unbound_proxy()?;
        if let Some((desc, group)) = self.receiver_mask.as_ref().zip(group) {
            proxy.receiver_mask = Some(ReceiverMask::new(mask_image(desc), group));
        }
        Ok(proxy)
    }

    /// Validates all geometry and the mask split before requesting any dependent image.
    pub(crate) fn unbound_proxy(&self) -> Result<(LightProxy, Option<ExitGroup>), SidecarError> {
        let parts = self.proxy_parts()?;
        let proxy = LightProxy::new(parts)
            .with_casts(self.casts)
            .with_wrap(self.wrap as f32)
            .with_normal_strength(self.normal_strength as f32)
            .with_alpha_cutoff(
                self.alpha_cutoff
                    .map_or(DEFAULT_PROXY_ALPHA_CUTOFF, |v| v as f32),
            )
            .with_texel_scale(self.texel_scale as f32);
        proxy.validate().map_err(SidecarError::Proxy)?;
        let group = if let Some(m) = &self.receiver_mask {
            let k = self
                .exit_group_names()
                .iter()
                .position(|n| *n == m.group)
                .ok_or_else(|| SidecarError::UnknownMaskGroup(m.group.clone()))?;
            let group = ExitGroup(k as u8);
            if proxy.parts.iter().all(|p| p.exit_group == Some(group)) {
                return Err(SidecarError::Proxy(ProxyError::BadReceiverMask));
            }
            Some(group)
        } else {
            None
        };
        Ok((proxy, group))
    }

    /// The contact footprint the reference derives (LP `_contact`): the X extent of the
    /// casting, ground-touching parts; `None` when there is none (the sprite-bbox fallback).
    pub fn contact_x(&self) -> Option<[f64; 2]> {
        let mut xs: Option<[f64; 2]> = None;
        for p in &self.proxy {
            if !p.flags().casts || p.ground_front().is_none() {
                continue;
            }
            let [a, b] = p.footprint_x();
            xs = Some(match xs {
                None => [a.min(b), a.max(b)],
                Some([lo, hi]) => [lo.min(a).min(b), hi.max(a).max(b)],
            });
        }
        xs
    }
}

/// Parses a preset table (`{kind: {color, radius, intensity, bands}}`).
pub fn parse_presets(text: &str) -> Result<PresetTable, SidecarError> {
    serde_json::from_str(text).map_err(|e| SidecarError::Schema(format!("presets: {e}")))
}

/// Lighting sidecars (`*.lighting.json`, `*.proxy.json`) as an upgradeable project format.
/// Version 1 is the first; a later version adds its step here.
pub struct LightingSidecarFormat;

impl engine_upgrade::Format for LightingSidecarFormat {
    fn info(&self) -> engine_upgrade::FormatInfo {
        engine_upgrade::FormatInfo {
            id: "patina.lighting_sidecar",
            name: "Lighting sidecar",
            current: SIDECAR_VERSION,
        }
    }
    fn owns(&self, path: &str) -> bool {
        let lower = path.to_ascii_lowercase();
        lower.ends_with(".lighting.json") || lower.ends_with(".proxy.json")
    }
    /// Sidecars also live outside projects.
    fn marks_project(&self) -> bool {
        false
    }
    /// The sidecar reader requires `version`, so a sidecar without one is refused.
    fn version_of(&self, doc: &serde_json::Value) -> Result<u32, String> {
        if !doc.is_object() {
            return Err("The lighting sidecar is not a JSON object.".into());
        }
        if doc.get("version").is_none() {
            return Err("The lighting sidecar has no `version`.".into());
        }
        engine_upgrade::version_field(doc, "version", 0)
    }
    fn set_version(&self, doc: &mut serde_json::Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("version".into(), serde_json::json!(version));
        }
    }
    fn steps(&self) -> Vec<engine_upgrade::Step> {
        Vec::new()
    }
    /// The sidecar reader must accept the result; the text is the sidecar's own.
    fn finish(&self, doc: serde_json::Value) -> Result<String, String> {
        let text = serde_json::to_string(&doc).map_err(|e| e.to_string())?;
        Sidecar::from_json(&text)
            .map(|s| s.to_json())
            .map_err(|e| e.to_string())
    }
}
