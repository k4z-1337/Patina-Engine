//! Flat, resolved camera settings. Only this owner retains every inactive
//! choice. Rebuild the runtime camera after an edit, never the reverse.

use crate::{Camera3d, Projection3d, RenderResolution3d, SkyMode3d};
use engine_core::Color;
use serde::de::{MapAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::fmt;

impl Camera3d {
    /// The editor view is independent of game lens edits and always starts at
    /// the native aperture with one sample. Keep its other defaults in lockstep
    /// with the v1 authored camera.
    #[must_use]
    pub fn editor() -> Self {
        Self {
            resolution: RenderResolution3d::Native {
                scale_factor: 1.0,
                msaa_samples: 1,
            },
            ..Self::default()
        }
    }
}

// Serde also accepts {"perspective": null} for a unit variant. Here every
// selector must be a string, just like its reflected enum.
macro_rules! choices {
    ($doc:literal, $name:ident { $($kind:ident => $value:literal),+ }) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(try_from = "String")]
        pub enum $name {
            $(#[serde(rename = $value)] $kind,)+
        }

        impl TryFrom<String> for $name {
            type Error = &'static str;

            fn try_from(value: String) -> Result<Self, Self::Error> {
                match value.as_str() {
                    $($value => Ok(Self::$kind),)+
                    _ => Err(concat!("invalid ", stringify!($name), " selection")),
                }
            }
        }
    };
}

choices!("Projection selected by the camera.", AuthoredProjection3d {
    Perspective => "perspective", Orthographic => "orthographic"
});
choices!("Camera background mode.", AuthoredSkyMode3d {
    Procedural => "procedural", Solid => "solid", Transparent => "transparent"
});
choices!("Requested render target.", AuthoredResolution3d {
    PixelArt => "pixel_art", Native => "native"
});

/// The complete authored `engine.camera3d` after resolving defaults and overrides.
/// Deserialization checks shape. Call [`Self::derive_camera`] to validate before use.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AuthoredCamera3d {
    pub active: bool,
    pub order: i32,
    pub projection: AuthoredProjection3d,
    pub fov_y_radians: f64,
    /// Orthographic height in metres.
    pub vertical_size: f64,
    pub near: f64,
    pub far: f64,
    /// Linear multiplier before tone mapping.
    pub exposure: f64,
    pub sky_mode: AuthoredSkyMode3d,
    /// Straight-alpha sRGB RGBA.
    pub solid_color: [f64; 4],
    pub resolution: AuthoredResolution3d,
    pub scale_factor: f64,
    pub msaa_samples: u32,
}

impl Default for AuthoredCamera3d {
    fn default() -> Self {
        Self {
            active: true,
            order: 0,
            projection: AuthoredProjection3d::Perspective,
            fov_y_radians: 50_f64.to_radians(),
            vertical_size: 10.0,
            near: 0.1,
            far: 250.0,
            exposure: 1.0,
            sky_mode: AuthoredSkyMode3d::Procedural,
            solid_color: [0.0, 0.0, 0.0, 1.0],
            resolution: AuthoredResolution3d::PixelArt,
            scale_factor: 1.0,
            msaa_samples: 1,
        }
    }
}

impl<'de> Deserialize<'de> for AuthoredCamera3d {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        // A derived struct alone would accept positional arrays. Enter through
        // deserialize_map so only named, unique fields reach the typed decoder.
        #[derive(Deserialize)]
        #[serde(remote = "AuthoredCamera3d", deny_unknown_fields)]
        struct Fields {
            active: bool,
            order: i32,
            projection: AuthoredProjection3d,
            fov_y_radians: f64,
            vertical_size: f64,
            near: f64,
            far: f64,
            exposure: f64,
            sky_mode: AuthoredSkyMode3d,
            solid_color: [f64; 4],
            resolution: AuthoredResolution3d,
            scale_factor: f64,
            msaa_samples: u32,
        }

        struct Object;
        impl<'de> Visitor<'de> for Object {
            type Value = AuthoredCamera3d;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a resolved engine.camera3d object")
            }
            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                Fields::deserialize(MapAccessDeserializer::new(map))
            }
        }
        d.deserialize_map(Object)
    }
}

/// A camera validation failure. `index` identifies an offending colour channel.
#[derive(Debug, Clone, PartialEq, Serialize, thiserror::Error)]
#[error("{code} at engine.camera3d.{field}. Expected {expected}, got {got}. {hint}")]
pub struct Camera3dError {
    pub code: &'static str,
    pub field: &'static str,
    pub index: Option<u32>,
    pub expected: String,
    pub got: Value,
    pub hint: &'static str,
}

fn number(
    field: &'static str,
    index: Option<u32>,
    raw: f64,
    min: Option<f64>,
    max: Option<f64>,
) -> Result<f32, Camera3dError> {
    let error = |code, expected, hint| Camera3dError {
        code,
        field,
        index,
        expected,
        got: if raw.is_finite() {
            raw.into()
        } else {
            raw.to_string().into()
        },
        hint,
    };
    if !raw.is_finite() {
        return Err(error(
            "non_finite",
            "a finite number".into(),
            "Set a finite camera value.",
        ));
    }
    let range_error = || {
        let expected = match (min, max) {
            (Some(lo), Some(hi)) => format!("[{lo}, {hi}]"),
            (Some(lo), None) => format!("at least {lo}"),
            (None, Some(hi)) => format!("at most {hi}"),
            (None, None) => "a finite number".into(),
        };
        error(
            "out_of_range",
            expected,
            "Choose a value within the camera field's range.",
        )
    };
    if min.is_some_and(|lo| raw < lo) || max.is_some_and(|hi| raw > hi) {
        return Err(range_error());
    }
    // Match the reflected scalar rule. Round to nearest f32, ties to even.
    // Reject infinities after conversion, including the first overflowing tie.
    // The bounds here are small constants and use the same rounding.
    #[allow(clippy::cast_possible_truncation)]
    let round = |n: f64| n as f32;
    let value = round(raw);
    if !value.is_finite() {
        return Err(error(
            "f32_overflow",
            "a finite f32".into(),
            "Reduce the camera value's magnitude.",
        ));
    }
    if min.is_some_and(|lo| value < round(lo)) || max.is_some_and(|hi| value > round(hi)) {
        return Err(range_error());
    }
    Ok(value)
}

impl AuthoredCamera3d {
    /// Check all settings, including the inactive projection, colour and resolution.
    pub fn validate(&self) -> Result<(), Camera3dError> {
        self.derive_camera().map(drop)
    }

    /// Derive the runtime camera from one complete, validated owner.
    pub fn derive_camera(&self) -> Result<Camera3d, Camera3dError> {
        let fov_y_radians = number(
            "fov_y_radians",
            None,
            self.fov_y_radians,
            Some(0.01),
            Some(std::f64::consts::PI - 0.01),
        )?;
        let vertical_size = number(
            "vertical_size",
            None,
            self.vertical_size,
            Some(0.0001),
            None,
        )?;
        let near = number("near", None, self.near, Some(0.0001), None)?;
        let far = number("far", None, self.far, None, None)?;
        let exposure = number("exposure", None, self.exposure, Some(0.0001), Some(64.0))?;
        let channel =
            |index, value| number("solid_color", Some(index), value, Some(0.0), Some(1.0));
        let [r, g, b, a] = self.solid_color;
        let color = Color::rgba(
            channel(0, r)?,
            channel(1, g)?,
            channel(2, b)?,
            channel(3, a)?,
        );
        let scale_factor = number(
            "scale_factor",
            None,
            self.scale_factor,
            Some(0.25),
            Some(2.0),
        )?;
        if !matches!(self.msaa_samples, 1 | 4) {
            return Err(Camera3dError {
                code: "out_of_range",
                field: "msaa_samples",
                index: None,
                expected: "1 or 4".into(),
                got: self.msaa_samples.into(),
                hint: "Set msaa_samples to 1 or 4, including in pixel_art mode.",
            });
        }
        if self.far < self.near + 0.001 || far <= near {
            return Err(Camera3dError {
                code: "field_order_violation",
                field: "far",
                index: None,
                expected: format!(
                    "far >= near + 0.001 and far > near after f32 rounding (near = {})",
                    self.near
                ),
                got: self.far.into(),
                hint: "Increase far or reduce near so the clip planes remain distinct.",
            });
        }

        let perspective = Projection3d::Perspective {
            fov_y_radians,
            near,
            far,
        };
        let orthographic = Projection3d::Orthographic {
            vertical_size,
            near,
            far,
        };
        // n*f/(n-f) can overflow f32 even for two finite, ordered planes.
        // Depth is aspect-independent. Check the real matrix in both modes.
        if !perspective.matrix(1.0).is_finite() || !orthographic.matrix(1.0).is_finite() {
            return Err(Camera3dError {
                code: "f32_overflow",
                field: "far",
                index: None,
                expected: format!("finite projection coefficients for near = {}", self.near),
                got: self.far.into(),
                hint: "Reduce near or move the clip planes farther apart.",
            });
        }
        Ok(Camera3d {
            active: self.active,
            order: self.order,
            projection: match self.projection {
                AuthoredProjection3d::Perspective => perspective,
                AuthoredProjection3d::Orthographic => orthographic,
            },
            exposure,
            sky_mode: match self.sky_mode {
                AuthoredSkyMode3d::Procedural => SkyMode3d::ProceduralAtmosphere,
                AuthoredSkyMode3d::Solid => SkyMode3d::SolidColor(color),
                AuthoredSkyMode3d::Transparent => SkyMode3d::Transparent,
            },
            resolution: match self.resolution {
                AuthoredResolution3d::PixelArt => RenderResolution3d::PixelArtSceneTarget,
                AuthoredResolution3d::Native => RenderResolution3d::Native {
                    scale_factor,
                    msaa_samples: self.msaa_samples,
                },
            },
        })
    }

    /// Replace the runtime view only if the entire candidate succeeds.
    pub fn apply_to(&self, camera: &mut Camera3d) -> Result<(), Camera3dError> {
        *camera = self.derive_camera()?;
        Ok(())
    }
}
