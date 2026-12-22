//! The camera as a scene stores it. It keeps every setting, including those its modes leave
//! unused, so switching a mode back restores them. The runtime [`Camera3d`] is always derived
//! from it, never the reverse.

use crate::authored::{Authored3dError, Authored3dProblem, refused, scalar};
use crate::{Camera3d, Projection3d, RenderResolution3d, SkyMode3d};
use engine_core::Color;
use serde::{Deserialize, Serialize};

/// The sample counts a native render target may ask for.
pub const MSAA_SAMPLES_3D: &[i64] = &[1, 4];

/// The least distance between a camera's `near` and `far` planes, in metres.
pub const MIN_CLIP_GAP_M: f64 = 0.001;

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

/// Projection a camera uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredProjection3d {
    /// `fov_y_radians` applies.
    Perspective,
    /// `vertical_size` applies.
    Orthographic,
}

/// What a camera draws behind the scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredSkyMode3d {
    /// The procedural sky.
    Procedural,
    /// `solid_color`.
    Solid,
    /// Nothing.
    Transparent,
}

/// The render target a camera asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthoredResolution3d {
    /// The low-resolution pixel-art target.
    PixelArt,
    /// The window's own resolution; `scale_factor` and `msaa_samples` apply.
    Native,
}

/// The complete `engine.camera3d` component. Decoding fills a missing field with its default
/// and checks only shape: [`Self::derive_camera`] checks the values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AuthoredCamera3d {
    /// Whether the camera can be chosen to render.
    pub active: bool,
    /// Lower is chosen first.
    pub order: i32,
    /// Projection.
    pub projection: AuthoredProjection3d,
    /// Vertical field of view, radians.
    pub fov_y_radians: f64,
    /// Orthographic height, metres.
    pub vertical_size: f64,
    /// Near clip distance, metres.
    pub near: f64,
    /// Far clip distance, metres.
    pub far: f64,
    /// Linear multiplier before tone mapping.
    pub exposure: f64,
    /// Background.
    pub sky_mode: AuthoredSkyMode3d,
    /// Straight-alpha sRGB RGBA.
    pub solid_color: [f64; 4],
    /// Render target.
    pub resolution: AuthoredResolution3d,
    /// Native resolution multiplier.
    pub scale_factor: f64,
    /// Native samples per pixel, one of [`MSAA_SAMPLES_3D`].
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

impl AuthoredCamera3d {
    /// The runtime camera these settings describe. Settings the modes leave unused are checked
    /// all the same, so switching a mode never uncovers a bad value.
    ///
    /// # Errors
    /// The first setting refused, in declaration order, then the clip planes together.
    pub fn derive_camera(&self) -> Result<Camera3d, Authored3dError> {
        let fov_y_radians = scalar(
            "fov_y_radians",
            None,
            self.fov_y_radians,
            Some(0.01),
            Some(std::f64::consts::PI - 0.01),
        )?;
        let vertical_size = scalar(
            "vertical_size",
            None,
            self.vertical_size,
            Some(0.0001),
            None,
        )?;
        let near = scalar("near", None, self.near, Some(0.0001), None)?;
        let far = scalar("far", None, self.far, None, None)?;
        let exposure = scalar("exposure", None, self.exposure, Some(0.0001), Some(64.0))?;
        let channel =
            |index, value| scalar("solid_color", Some(index), value, Some(0.0), Some(1.0));
        let [r, g, b, a] = self.solid_color;
        let color = Color::rgba(
            channel(0, r)?,
            channel(1, g)?,
            channel(2, b)?,
            channel(3, a)?,
        );
        let scale_factor = scalar(
            "scale_factor",
            None,
            self.scale_factor,
            Some(0.25),
            Some(2.0),
        )?;
        if !MSAA_SAMPLES_3D.contains(&i64::from(self.msaa_samples)) {
            return Err(refused(
                "msaa_samples",
                None,
                Authored3dProblem::NotOneOf {
                    allowed: MSAA_SAMPLES_3D,
                },
            ));
        }
        // From 2^43 on the gap is lost in the sum, so ask for the next number above `near`.
        let at_least = (self.near + MIN_CLIP_GAP_M).max(self.near.next_up());
        let raw_order = self.far < at_least;
        if raw_order || far <= near {
            return Err(refused(
                "far",
                None,
                Authored3dProblem::OrderViolation {
                    other: "near",
                    at_least,
                    after_f32: !raw_order,
                },
            ));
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
        // near * far / (near - far) can overflow for two finite, ordered planes. The depth
        // terms do not depend on the aspect ratio, so one matrix of each kind settles it.
        if !perspective.matrix(1.0).is_finite() || !orthographic.matrix(1.0).is_finite() {
            return Err(refused("far", None, Authored3dProblem::F32Overflow));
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
}
