//! Shared, undoable M7 3D renderer controls and live GPU runtime readback for Studio and MCP
//! (`#5507`).
//!
//! Exposes the resolution, quality, tone-mapping, shading, directional shadow, procedural sky,
//! analytical height-fog, and output-aperture post-effect parameters that `engine_render`
//! (`mesh3d` / M7) already executes internally, with identical names, defaults, bounds, dry-run,
//! and undo/redo semantics across Patina Studio and MCP `viewport.set_renderer_3d`.
//! Neither these transient viewport preview controls nor their history alter saved scene files.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{ViewError, ViewportOp, canonical_f64_bits, clean_neg_zero, studio::present};
use crate::{ComponentRegistry, registry::f32_of};

/// Minimum M7 native 3D render scale (`25%`).
pub const RENDERER_3D_MIN_SCALE_FACTOR: f64 = 0.25;
/// Maximum M7 native 3D render scale (`200%`).
pub const RENDERER_3D_MAX_SCALE_FACTOR: f64 = 2.0;
/// Allowed M7 native MSAA sample counts (`1×` or `4×`).
pub const RENDERER_3D_MSAA_SAMPLES: [u32; 2] = [1, 4];
/// Minimum camera exposure multiplier.
pub const RENDERER_3D_MIN_EXPOSURE: f64 = 0.0001;
/// Maximum camera exposure multiplier.
pub const RENDERER_3D_MAX_EXPOSURE: f64 = 64.0;
/// Allowed M4 directional shadow cascade counts (`1` or `2`).
pub const RENDERER_3D_SHADOW_CASCADES: [u32; 2] = [1, 2];
/// Minimum M4 square directional shadow cascade resolution in texels.
pub const RENDERER_3D_MIN_SHADOW_RESOLUTION: u32 = 256;
/// Maximum M4 square directional shadow cascade resolution in texels.
pub const RENDERER_3D_MAX_SHADOW_RESOLUTION: u32 = 2_048;
/// Minimum M4 directional shadow max distance in metres.
pub const RENDERER_3D_MIN_SHADOW_DISTANCE_M: f64 = 1.0;
/// Maximum M4 directional shadow max distance in metres.
pub const RENDERER_3D_MAX_SHADOW_DISTANCE_M: f64 = 10_000.0;

macro_rules! renderer_choices {
    ($(#[$meta:meta])* $name:ident { $first:ident => $default:literal $(, $id:ident => $text:literal)* $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(try_from = "String")]
        pub enum $name {
            #[default]
            #[serde(rename = $default)]
            $first,
            $( #[serde(rename = $text)] $id, )*
        }

        impl TryFrom<String> for $name {
            type Error = &'static str;
            fn try_from(value: String) -> Result<Self, Self::Error> {
                match value.as_str() {
                    $default => Ok(Self::$first),
                    $( $text => Ok(Self::$id), )*
                    _ => Err(concat!("expected ", $default, $( ", ", $text, )*)),
                }
            }
        }

        impl $name {
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    Self::$first => $default,
                    $( Self::$id => $text, )*
                }
            }

            fn schema() -> Value {
                json!({"enum": [$default, $($text),*]})
            }
        }
    };
}

renderer_choices! {
    /// M7 3D render target route (`engine_mesh::RenderResolution3d`).
    Renderer3dResolution {
        PixelArt => "pixel_art",
        Native => "native",
    }
}

renderer_choices! {
    /// Post-processing and look quality tier (`engine_render::LookQuality`).
    Renderer3dQuality {
        High => "high",
        Medium => "medium",
        Low => "low",
        Off => "off",
    }
}

renderer_choices! {
    /// 3D PBR & sky-dome tone-mapping curve (`engine_render::mesh3d::Tonemap3d`).
    Renderer3dTonemap {
        PbrNeutral => "pbr_neutral",
        AcesFitted => "aces_fitted",
        None => "none",
    }
}

renderer_choices! {
    /// Surface shading model preview mode (`engine_mesh::ShadingModel3d`).
    Renderer3dShading {
        Authored => "authored",
        Pbr => "pbr",
        StylizedBanded => "stylized_banded",
    }
}

fn check_bounded_f64(
    field: &'static str,
    path: &'static str,
    raw: f64,
    lo: f64,
    hi: f64,
    hint: &'static str,
) -> Result<f64, ViewError> {
    if !raw.is_finite() || !(lo..=hi).contains(&raw) || f32_of(raw).is_none() {
        return Err(ViewError {
            code: "invalid_renderer_3d",
            path,
            expected: format!("a finite number for {field} in [{lo}, {hi}]"),
            got: raw.to_string(),
            hint,
        });
    }
    Ok(clean_neg_zero(raw))
}

macro_rules! define_renderer3d_controls {
    ($(
        $(#[$meta:meta])*
        $name:ident : $ty:ty = $default:expr => $schema:expr, $eq_fn:ident
    ),+ $(,)?) => {
        /// Complete transient M7 3D renderer state for one map's viewport.
        #[derive(Clone, Copy, Debug, Serialize, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct Renderer3dState {
            $(
                $(#[$meta])*
                pub $name: $ty,
            )+
        }

        impl Default for Renderer3dState {
            fn default() -> Self {
                Self {
                    $( $name: $default, )+
                }
            }
        }

        impl PartialEq for Renderer3dState {
            fn eq(&self, other: &Self) -> bool {
                $( $eq_fn(&self.$name, &other.$name) )&&+
            }
        }

        impl Eq for Renderer3dState {}

        /// Partial update payload for [`ViewportOp::SetRenderer3d`].
        #[derive(Clone, Copy, Debug, Default, Serialize)]
        pub struct Renderer3dPatch {
            $(
                #[serde(skip_serializing_if = "Option::is_none")]
                pub $name: Option<$ty>,
            )+
            /// When `Some(true)`, resets every field to [`Renderer3dState::default()`] before
            /// applying any explicit overrides in the same patch.
            #[serde(skip_serializing_if = "Option::is_none")]
            pub reset_defaults: Option<bool>,
        }

        impl PartialEq for Renderer3dPatch {
            fn eq(&self, other: &Self) -> bool {
                $( opt_eq(&self.$name, &other.$name, $eq_fn) )&&+
                    && self.reset_defaults == other.reset_defaults
            }
        }

        impl Eq for Renderer3dPatch {}

        impl<'de> Deserialize<'de> for Renderer3dPatch {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Fields {
                    $(
                        #[serde(default, deserialize_with = "present")]
                        $name: Option<$ty>,
                    )+
                    #[serde(default, deserialize_with = "present")]
                    reset_defaults: Option<bool>,
                }

                struct Object;
                impl<'de> serde::de::Visitor<'de> for Object {
                    type Value = Renderer3dPatch;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("a named Renderer3dPatch object")
                    }

                    fn visit_map<M: serde::de::MapAccess<'de>>(
                        self,
                        map: M,
                    ) -> Result<Self::Value, M::Error> {
                        let fields =
                            Fields::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                        Ok(Renderer3dPatch {
                            $( $name: fields.$name, )+
                            reset_defaults: fields.reset_defaults,
                        })
                    }
                }
                d.deserialize_map(Object)
            }
        }

        /// Per-field reversible swap delta stored in `Viewport` undo history so independent 3D
        /// renderer edits only swap touched fields while continuous slider drags coalesce cleanly.
        #[derive(Clone, Copy, Debug, Default)]
        pub(crate) struct Renderer3dDelta {
            $( pub(crate) $name: Option<$ty>, )+
        }

        impl PartialEq for Renderer3dDelta {
            fn eq(&self, other: &Self) -> bool {
                $( opt_eq(&self.$name, &other.$name, $eq_fn) )&&+
            }
        }

        impl Eq for Renderer3dDelta {}

        impl Renderer3dDelta {
            #[must_use]
            pub(crate) fn is_empty(&self) -> bool {
                $( self.$name.is_none() )&&+
            }

            pub(crate) fn from_states(current: &Renderer3dState, target: &Renderer3dState) -> Self {
                Self {
                    $(
                        $name: (!$eq_fn(&current.$name, &target.$name)).then_some(target.$name),
                    )+
                }
            }

            pub(crate) fn swap(&mut self, current: &mut Renderer3dState) {
                $(
                    if let Some(field) = &mut self.$name {
                        std::mem::swap(field, &mut current.$name);
                    }
                )+
            }

            /// Preserves `self`'s initial pre-gesture inverse for already-touched fields while
            /// recording `newer`'s pre-step inverse for any field touched later in the same gesture.
            pub(crate) fn adopt_missing_inverses(&mut self, newer: &Self) {
                $(
                    if self.$name.is_none() {
                        self.$name = newer.$name;
                    }
                )+
            }
        }

        impl Renderer3dPatch {
            #[must_use]
            pub fn is_empty(&self) -> bool {
                $( self.$name.is_none() )&&+ && self.reset_defaults.is_none()
            }
        }

        impl ComponentRegistry {
            /// Authoritative JSON schema for [`Renderer3dPatch`] (`viewport.set_renderer_3d`),
            /// published on `viewport` reads so `Surface::Legacy` `tools/list` stays `+0 B`.
            #[must_use]
            pub fn renderer_3d_schema() -> Value {
                let mut fields = serde_json::Map::new();
                $( fields.insert(stringify!($name).into(), $schema); )+
                fields.insert("reset_defaults".into(), json!({"const": true}));
                json!({
                    "type": "object",
                    "additionalProperties": false,
                    "minProperties": 1,
                    "properties": fields,
                })
            }

            /// Full current `ViewportOp` array schema including `viewport.set_renderer_3d` (used by
            /// `schema::tools()` and `viewport {}`'s `ops_schema`, while `viewport_ops_schema()`
            /// preserves the legacy single-page `tools/list` byte budget).
            #[must_use]
            pub fn current_viewport_ops_schema() -> Value {
                let mut schema = Self::viewport_ops_schema();
                let id = |op: ViewportOp| json!(op)["op"].take();
                if let Some(items) = schema["items"]["oneOf"].as_array_mut() {
                    items.push(json!({
                        "additionalProperties": false,
                        "properties": {
                            "op": {"const": id(ViewportOp::SetRenderer3d { renderer: Renderer3dPatch::default() })},
                            "renderer": {"type": "object", "minProperties": 1}
                        },
                        "required": ["op", "renderer"]
                    }));
                }
                schema
            }
        }
    };
}

// Specific comparators for `define_renderer3d_controls!`.
fn eq_plain<T: PartialEq>(a: &T, b: &T) -> bool {
    a == b
}

const fn eq_f64(a: &f64, b: &f64) -> bool {
    canonical_f64_bits(*a) == canonical_f64_bits(*b)
}

fn opt_eq<T>(a: &Option<T>, b: &Option<T>, cmp: fn(&T, &T) -> bool) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => cmp(x, y),
        (None, None) => true,
        _ => false,
    }
}

fn eq_f64_fn(a: &f64, b: &f64) -> bool {
    eq_f64(a, b)
}

define_renderer3d_controls! {
    /// M7 render target route: `"pixel_art"` (`320×180` `SceneTarget`) or `"native"` (scaled output).
    resolution: Renderer3dResolution = Renderer3dResolution::PixelArt
        => Renderer3dResolution::schema(), eq_plain,
    /// Native render target resolution multiplier (`0.25..=2.0`, `1.0` = `100%`).
    scale_factor: f64 = 1.0
        => json!({"type": "number", "minimum": RENDERER_3D_MIN_SCALE_FACTOR, "maximum": RENDERER_3D_MAX_SCALE_FACTOR}), eq_f64_fn,
    /// Requested native multisample count (`1` or `4`; unsupported `4` falls back cleanly to `1`).
    msaa_samples: u32 = 1
        => json!({"type": "integer", "enum": [1, 4]}), eq_plain,
    /// Requested post-processing / look quality tier (`"off" | "low" | "medium" | "high"`).
    quality: Renderer3dQuality = Renderer3dQuality::High
        => Renderer3dQuality::schema(), eq_plain,
    /// Maximum post-processing quality tier permitted on OpenGL / WebGL2 fallback devices.
    gl_quality_cap: Renderer3dQuality = Renderer3dQuality::High
        => Renderer3dQuality::schema(), eq_plain,
    /// Tone-mapping operator for 3D PBR surfaces and procedural sky dome.
    tonemap: Renderer3dTonemap = Renderer3dTonemap::PbrNeutral
        => Renderer3dTonemap::schema(), eq_plain,
    /// Surface shading mode (`"authored"`, `"pbr"`, or `"stylized_banded"`).
    shading: Renderer3dShading = Renderer3dShading::Authored
        => Renderer3dShading::schema(), eq_plain,
    /// Overlay Studio's crisp vector 3D grid, bounds, and wireframe guides over the GPU render.
    wireframe_overlay: bool = true
        => json!({"type": "boolean"}), eq_plain,
    /// Linear camera exposure multiplier before tone mapping (`0.0001..=64.0`).
    exposure: f64 = 1.0
        => json!({"type": "number", "minimum": RENDERER_3D_MIN_EXPOSURE, "maximum": RENDERER_3D_MAX_EXPOSURE}), eq_f64_fn,
    /// Diurnal preview clock in hours (`0.0..=24.0`, `14.0` = afternoon sun).
    time_of_day_hours: f64 = 14.0
        => json!({"type": "number", "minimum": 0.0, "maximum": 24.0}), eq_f64_fn,
    /// Enable local 3D point/spot lights and emissive lamp scaling (`LookSettings::lights.enabled`).
    local_lights: bool = true
        => json!({"type": "boolean"}), eq_plain,
    /// Global intensity multiplier on local 3D lights (`0.0..=16.0`).
    local_light_intensity: f64 = 1.0
        => json!({"type": "number", "minimum": 0.0, "maximum": 16.0}), eq_f64_fn,
    /// Enable M4 stabilized directional cascaded shadow prepasses (`DirectionalShadowSettings3d::enabled`).
    shadows: bool = true
        => json!({"type": "boolean"}), eq_plain,
    /// Active directional shadow cascade count (`1` or `2`).
    shadow_cascades: u32 = 2
        => json!({"type": "integer", "enum": [1, 2]}), eq_plain,
    /// Per-cascade square shadow depth map resolution in texels (`256..=2048`).
    shadow_resolution: u32 = 1_024
        => json!({"type": "integer", "minimum": RENDERER_3D_MIN_SHADOW_RESOLUTION, "maximum": RENDERER_3D_MAX_SHADOW_RESOLUTION}), eq_plain,
    /// Maximum view-space directional shadow reach in metres (`1.0..=10000.0`).
    shadow_max_distance_m: f64 = 28.0
        => json!({"type": "number", "minimum": RENDERER_3D_MIN_SHADOW_DISTANCE_M, "maximum": RENDERER_3D_MAX_SHADOW_DISTANCE_M}), eq_f64_fn,
    /// Enable 9-tap `3×3` hardware comparison PCF shadow filtering (`false` = 1-tap crisp).
    shadow_pcf_3x3: bool = true
        => json!({"type": "boolean"}), eq_plain,
    /// Enable M6 procedural Rayleigh/Mie sky dome and night starfield (`SkyDomeSettings3d::enabled`).
    sky_dome: bool = true
        => json!({"type": "boolean"}), eq_plain,
    /// HDR radiance multiplier on analytical solar/lunar discs (`0.0..=64.0`).
    sky_sun_disc_intensity: f64 = 3.2
        => json!({"type": "number", "minimum": 0.0, "maximum": 64.0}), eq_f64_fn,
    /// Procedural night starfield radiance multiplier (`0.0..=16.0`).
    sky_star_intensity: f64 = 0.85
        => json!({"type": "number", "minimum": 0.0, "maximum": 16.0}), eq_f64_fn,
    /// Weather cloud cover (`0.0..=1.0`) attenuating solar glare/stars and desaturating sky.
    cloud_cover: f64 = 0.0
        => json!({"type": "number", "minimum": 0.0, "maximum": 1.0}), eq_f64_fn,
    /// Enable M6 analytical 3D exponential height fog (`HeightFogSettings3d::enabled`).
    height_fog: bool = true
        => json!({"type": "boolean"}), eq_plain,
    /// Normalized weather fog density (`0.0..=1.0`; `0.0` = clear with zero fog cost).
    fog_density: f64 = 0.0
        => json!({"type": "number", "minimum": 0.0, "maximum": 1.0}), eq_f64_fn,
    /// Maximum base fog extinction coefficient at `y = 0 m` (`0.0..=10.0`).
    fog_max_extinction: f64 = 0.045
        => json!({"type": "number", "minimum": 0.0, "maximum": 10.0}), eq_f64_fn,
    /// Exponential vertical fog falloff per metre (`0.0..=50.0`).
    fog_height_falloff_per_m: f64 = 0.18
        => json!({"type": "number", "minimum": 0.0, "maximum": 50.0}), eq_f64_fn,
    /// Fog-free near camera buffer in metres (`0.0..=10000.0`).
    fog_start_distance_m: f64 = 1.5
        => json!({"type": "number", "minimum": 0.0, "maximum": 10_000.0}), eq_f64_fn,
    /// Maximum fog opacity cap (`0.0..=1.0`).
    fog_max_opacity: f64 = 0.95
        => json!({"type": "number", "minimum": 0.0, "maximum": 1.0}), eq_f64_fn,
    /// Enable M7 output-aperture dual-filter bloom (`BloomSettings::enabled`, requires `quality: "high"`).
    bloom: bool = false
        => json!({"type": "boolean"}), eq_plain,
    /// Luma threshold above which bright/emissive pixels feed bloom (`0.0..=4.0`).
    bloom_threshold: f64 = 0.86
        => json!({"type": "number", "minimum": 0.0, "maximum": 4.0}), eq_f64_fn,
    /// Bloom composite intensity (`0.0..=8.0`).
    bloom_intensity: f64 = 0.35
        => json!({"type": "number", "minimum": 0.0, "maximum": 8.0}), eq_f64_fn,
    /// Enable M7 3D-LUT colour grading (`GradeSettings::enabled`, Meadow Day preview LUT, requires `quality >= "low"`).
    grade: bool = false
        => json!({"type": "boolean"}), eq_plain,
    /// 3D-LUT colour grade blend strength (`0.0..=1.0`).
    grade_strength: f64 = 1.0
        => json!({"type": "number", "minimum": 0.0, "maximum": 1.0}), eq_f64_fn,
    /// Enable output-aperture edge vignette (`VignetteSettings::enabled`, requires `quality >= "medium"`).
    vignette: bool = false
        => json!({"type": "boolean"}), eq_plain,
    /// Edge vignette opacity (`0.0..=1.0`).
    vignette_opacity: f64 = 0.35
        => json!({"type": "number", "minimum": 0.0, "maximum": 1.0}), eq_f64_fn,
}

impl Renderer3dPatch {
    /// Validates every supplied field against `engine_render`'s M7 contracts and returns the
    /// resulting [`Renderer3dState`]. Refuses out-of-range or unsupported values with structured
    /// `invalid_renderer_3d` [`ViewError`]s (never silently clamping or rounding).
    pub fn apply_to(&self, current: Renderer3dState) -> Result<Renderer3dState, ViewError> {
        let mut next = current;
        if let Some(reset) = self.reset_defaults {
            if !reset {
                return Err(ViewError {
                    code: "invalid_renderer_3d",
                    path: "ops[0].renderer.reset_defaults",
                    expected: "true".into(),
                    got: "false".into(),
                    hint: "Set reset_defaults to true to reset 3D renderer controls to their defaults, or omit it.",
                });
            }
            next = Renderer3dState::default();
        }
        if let Some(resolution) = self.resolution {
            next.resolution = resolution;
        }
        if let Some(scale_factor) = self.scale_factor {
            next.scale_factor = check_bounded_f64(
                "scale_factor",
                "ops[0].renderer.scale_factor",
                scale_factor,
                RENDERER_3D_MIN_SCALE_FACTOR,
                RENDERER_3D_MAX_SCALE_FACTOR,
                "Keep native 3D scale_factor within [0.25, 2.0] (25% to 200%).",
            )?;
        }
        if let Some(msaa_samples) = self.msaa_samples {
            if !RENDERER_3D_MSAA_SAMPLES.contains(&msaa_samples) {
                return Err(ViewError {
                    code: "invalid_renderer_3d",
                    path: "ops[0].renderer.msaa_samples",
                    expected: "1 or 4".into(),
                    got: msaa_samples.to_string(),
                    hint: "Request 1 or 4 msaa_samples; unsupported 4x MSAA falls back to 1x on the device.",
                });
            }
            next.msaa_samples = msaa_samples;
        }
        if let Some(quality) = self.quality {
            next.quality = quality;
        }
        if let Some(gl_quality_cap) = self.gl_quality_cap {
            next.gl_quality_cap = gl_quality_cap;
        }
        if let Some(tonemap) = self.tonemap {
            next.tonemap = tonemap;
        }
        if let Some(shading) = self.shading {
            next.shading = shading;
        }
        if let Some(wireframe_overlay) = self.wireframe_overlay {
            next.wireframe_overlay = wireframe_overlay;
        }
        if let Some(exposure) = self.exposure {
            next.exposure = check_bounded_f64(
                "exposure",
                "ops[0].renderer.exposure",
                exposure,
                RENDERER_3D_MIN_EXPOSURE,
                RENDERER_3D_MAX_EXPOSURE,
                "Keep 3D camera exposure within [0.0001, 64.0].",
            )?;
        }
        if let Some(hours) = self.time_of_day_hours {
            next.time_of_day_hours = check_bounded_f64(
                "time_of_day_hours",
                "ops[0].renderer.time_of_day_hours",
                hours,
                0.0,
                24.0,
                "Keep time_of_day_hours within [0.0, 24.0].",
            )?;
        }
        if let Some(local_lights) = self.local_lights {
            next.local_lights = local_lights;
        }
        if let Some(intensity) = self.local_light_intensity {
            next.local_light_intensity = check_bounded_f64(
                "local_light_intensity",
                "ops[0].renderer.local_light_intensity",
                intensity,
                0.0,
                16.0,
                "Keep local_light_intensity within [0.0, 16.0].",
            )?;
        }
        if let Some(shadows) = self.shadows {
            next.shadows = shadows;
        }
        if let Some(cascades) = self.shadow_cascades {
            if !RENDERER_3D_SHADOW_CASCADES.contains(&cascades) {
                return Err(ViewError {
                    code: "invalid_renderer_3d",
                    path: "ops[0].renderer.shadow_cascades",
                    expected: "1 or 2".into(),
                    got: cascades.to_string(),
                    hint: "Choose 1 or 2 directional shadow cascades, or set shadows to false.",
                });
            }
            next.shadow_cascades = cascades;
        }
        if let Some(res) = self.shadow_resolution {
            if !(RENDERER_3D_MIN_SHADOW_RESOLUTION..=RENDERER_3D_MAX_SHADOW_RESOLUTION)
                .contains(&res)
            {
                return Err(ViewError {
                    code: "invalid_renderer_3d",
                    path: "ops[0].renderer.shadow_resolution",
                    expected: format!(
                        "an integer in [{RENDERER_3D_MIN_SHADOW_RESOLUTION}, {RENDERER_3D_MAX_SHADOW_RESOLUTION}]"
                    ),
                    got: res.to_string(),
                    hint: "Keep shadow_resolution within [256, 2048] texels per cascade.",
                });
            }
            next.shadow_resolution = res;
        }
        if let Some(dist) = self.shadow_max_distance_m {
            next.shadow_max_distance_m = check_bounded_f64(
                "shadow_max_distance_m",
                "ops[0].renderer.shadow_max_distance_m",
                dist,
                RENDERER_3D_MIN_SHADOW_DISTANCE_M,
                RENDERER_3D_MAX_SHADOW_DISTANCE_M,
                "Keep shadow_max_distance_m within [1.0, 10000.0] metres.",
            )?;
        }
        if let Some(pcf) = self.shadow_pcf_3x3 {
            next.shadow_pcf_3x3 = pcf;
        }
        if let Some(sky_dome) = self.sky_dome {
            next.sky_dome = sky_dome;
        }
        if let Some(disc) = self.sky_sun_disc_intensity {
            next.sky_sun_disc_intensity = check_bounded_f64(
                "sky_sun_disc_intensity",
                "ops[0].renderer.sky_sun_disc_intensity",
                disc,
                0.0,
                64.0,
                "Keep sky_sun_disc_intensity within [0.0, 64.0].",
            )?;
        }
        if let Some(stars) = self.sky_star_intensity {
            next.sky_star_intensity = check_bounded_f64(
                "sky_star_intensity",
                "ops[0].renderer.sky_star_intensity",
                stars,
                0.0,
                16.0,
                "Keep sky_star_intensity within [0.0, 16.0].",
            )?;
        }
        if let Some(clouds) = self.cloud_cover {
            next.cloud_cover = check_bounded_f64(
                "cloud_cover",
                "ops[0].renderer.cloud_cover",
                clouds,
                0.0,
                1.0,
                "Keep cloud_cover within [0.0, 1.0].",
            )?;
        }
        if let Some(height_fog) = self.height_fog {
            next.height_fog = height_fog;
        }
        if let Some(fog_density) = self.fog_density {
            next.fog_density = check_bounded_f64(
                "fog_density",
                "ops[0].renderer.fog_density",
                fog_density,
                0.0,
                1.0,
                "Keep fog_density within [0.0, 1.0].",
            )?;
        }
        if let Some(ext) = self.fog_max_extinction {
            next.fog_max_extinction = check_bounded_f64(
                "fog_max_extinction",
                "ops[0].renderer.fog_max_extinction",
                ext,
                0.0,
                10.0,
                "Keep fog_max_extinction within [0.0, 10.0].",
            )?;
        }
        if let Some(falloff) = self.fog_height_falloff_per_m {
            next.fog_height_falloff_per_m = check_bounded_f64(
                "fog_height_falloff_per_m",
                "ops[0].renderer.fog_height_falloff_per_m",
                falloff,
                0.0,
                50.0,
                "Keep fog_height_falloff_per_m within [0.0, 50.0].",
            )?;
        }
        if let Some(start) = self.fog_start_distance_m {
            next.fog_start_distance_m = check_bounded_f64(
                "fog_start_distance_m",
                "ops[0].renderer.fog_start_distance_m",
                start,
                0.0,
                10_000.0,
                "Keep fog_start_distance_m within [0.0, 10000.0] metres.",
            )?;
        }
        if let Some(opacity) = self.fog_max_opacity {
            next.fog_max_opacity = check_bounded_f64(
                "fog_max_opacity",
                "ops[0].renderer.fog_max_opacity",
                opacity,
                0.0,
                1.0,
                "Keep fog_max_opacity within [0.0, 1.0].",
            )?;
        }
        if let Some(bloom) = self.bloom {
            next.bloom = bloom;
        }
        if let Some(threshold) = self.bloom_threshold {
            next.bloom_threshold = check_bounded_f64(
                "bloom_threshold",
                "ops[0].renderer.bloom_threshold",
                threshold,
                0.0,
                4.0,
                "Keep bloom_threshold within [0.0, 4.0].",
            )?;
        }
        if let Some(intensity) = self.bloom_intensity {
            next.bloom_intensity = check_bounded_f64(
                "bloom_intensity",
                "ops[0].renderer.bloom_intensity",
                intensity,
                0.0,
                8.0,
                "Keep bloom_intensity within [0.0, 8.0].",
            )?;
        }
        if let Some(grade) = self.grade {
            next.grade = grade;
        }
        if let Some(strength) = self.grade_strength {
            next.grade_strength = check_bounded_f64(
                "grade_strength",
                "ops[0].renderer.grade_strength",
                strength,
                0.0,
                1.0,
                "Keep grade_strength within [0.0, 1.0].",
            )?;
        }
        if let Some(vignette) = self.vignette {
            next.vignette = vignette;
        }
        if let Some(opacity) = self.vignette_opacity {
            next.vignette_opacity = check_bounded_f64(
                "vignette_opacity",
                "ops[0].renderer.vignette_opacity",
                opacity,
                0.0,
                1.0,
                "Keep vignette_opacity within [0.0, 1.0].",
            )?;
        }
        Ok(next)
    }
}

/// Fixed-width live GPU M7 runtime status published by Studio's embedded 3D renderer to both
/// Studio's **3D Renderer** HUD/popover and MCP `display.studio.viewport.renderer_3d_status`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Renderer3dRuntimeStatus {
    /// Whether Studio's embedded M7 3D GPU renderer rendered the latest 3D viewport or `.glb` frame.
    pub active: bool,
    /// Active surface kind (`"viewport_3d"`, `"glb_inspector"`, or `None` when 2D owns the canvas).
    pub surface: Option<&'static str>,
    /// Active `wgpu` backend name (`"vulkan"`, `"gl"`, `"dx12"`, `"metal"`, etc.).
    pub backend: Option<&'static str>,
    /// Destination external texture dimensions `[width, height]` in physical pixels.
    pub output_size_px: [u32; 2],
    /// Logical pixel-art scene dimensions (`[320, 180]` in `"pixel_art"`).
    pub logical_size_px: [u32; 2],
    /// Scaled physical 3D intermediate dimensions (`[0, 0]` in `"pixel_art"`, `[w, h]` in `"native"`).
    pub native_size_px: [u32; 2],
    /// Whether the scaled native 3D target resampled into the output-sized post target.
    pub native_resampled: bool,
    /// Requested native scale factor (`1.0` in `"pixel_art"`).
    pub requested_scale: f32,
    /// Requested sample count (`1` or `4`) before device negotiation.
    pub requested_msaa_samples: u32,
    /// Actual sample count (`1` or `4`) used on the device.
    pub effective_msaa_samples: u32,
    /// Device 4× MSAA colour-resolve support (`PostTarget::FORMAT`).
    pub msaa4_color_resolve: bool,
    /// Device 4× MSAA depth support (`Depth24Plus`).
    pub msaa4_depth: bool,
    /// Stable fallback code (`"msaa4_color_unsupported"` | `"msaa4_depth_unsupported"`) when
    /// `requested_msaa_samples == 4` fell back to `1`.
    pub msaa_fallback: Option<&'static str>,
    /// Stable `NativeTargetError` code when a native target request exceeded device limits.
    pub native_target_error: Option<&'static str>,
    /// Device `max_texture_dimension_2d`.
    pub max_texture_dimension_2d: u32,
    /// Submesh instances drawn after frustum culling.
    pub drawn_submeshes: u32,
    /// Submesh instances culled by `Frustum3d`.
    pub culled_submeshes: u32,
    /// Total GPU draw calls recorded by the 3D frame.
    pub draw_calls: u32,
    /// Active directional shadow cascade passes (`0`, `1`, or `2`).
    pub shadow_passes: u32,
    /// Resident directional shadow atlas VRAM bytes (`u64`, serialized on wire as decimal string).
    pub shadow_atlas_bytes: u64,
    /// Whether the procedural Rayleigh/Mie sky dome drew this frame.
    pub sky_drawn: bool,
    /// Effective normalized `[0.0..=1.0]` height-fog density active this frame.
    pub active_fog_density: f32,
    /// Whether output-aperture bloom executed this frame.
    pub bloom_active: bool,
    /// Active bloom pyramid levels (`0` when bloom is inactive).
    pub bloom_levels: u32,
    /// Whether 3D-LUT colour grading executed this frame.
    pub grade_active: bool,
    /// Whether edge vignette executed this frame.
    pub vignette_active: bool,
}

impl Renderer3dRuntimeStatus {
    /// Converts into MCP wire JSON (`u64` values encoded as decimal strings).
    #[must_use]
    pub fn wire(&self) -> Value {
        json!({
            "active": self.active,
            "surface": self.surface,
            "backend": self.backend,
            "output_size_px": self.output_size_px,
            "logical_size_px": self.logical_size_px,
            "native_size_px": self.native_size_px,
            "native_resampled": self.native_resampled,
            "requested_scale": self.requested_scale,
            "requested_msaa_samples": self.requested_msaa_samples,
            "effective_msaa_samples": self.effective_msaa_samples,
            "msaa4_support": {
                "color_resolve": self.msaa4_color_resolve,
                "depth": self.msaa4_depth,
            },
            "msaa_fallback": self.msaa_fallback,
            "native_target_error": self.native_target_error,
            "max_texture_dimension_2d": self.max_texture_dimension_2d,
            "drawn_submeshes": self.drawn_submeshes,
            "culled_submeshes": self.culled_submeshes,
            "draw_calls": self.draw_calls,
            "shadow_passes": self.shadow_passes,
            "shadow_atlas_bytes": self.shadow_atlas_bytes.to_string(),
            "sky_drawn": self.sky_drawn,
            "active_fog_density": self.active_fog_density,
            "bloom_active": self.bloom_active,
            "bloom_levels": self.bloom_levels,
            "grade_active": self.grade_active,
            "vignette_active": self.vignette_active,
        })
    }
}
