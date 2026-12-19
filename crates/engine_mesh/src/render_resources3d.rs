//! Resolved render inputs for an authored 3D world. The digest covers the
//! effective settings, independent of renderer types and Rust memory layout.

use crate::{DirectionalShadowConfig3d, ShadowCascadeCount3d, SkyDomeSettings3d, SkyMode3d};
use engine_core::{digest::sha256_hex, world_space::PixelsPerMeter};
use std::convert::Infallible;

/// Directional shadow settings before device allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuthoredShadows3d {
    pub enabled: bool,
    pub config: DirectionalShadowConfig3d,
}

/// Linear RGB, independent of the camera backdrop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuthoredSkyLight3d {
    pub sky: [f32; 3],
    pub ground: [f32; 3],
    pub intensity: f32,
}

/// The lighting parameters read by the mesh extractor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuthoredLighting3d {
    pub max_gain: f32,
    pub wrap: f32,
    pub sun_bands: u32,
    pub exposure: f32,
}

/// The same immutable value drives installation and capture evidence. V1
/// explicitly excludes a reference rig, height fog, environment and clock.
/// Option tags for the two absent effects are part of the byte contract.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuthoredRenderResources3d {
    shadows: AuthoredShadows3d,
    sky_dome: Option<SkyDomeSettings3d>,
    sky_light: AuthoredSkyLight3d,
    lamp_scale: f32,
    lighting: AuthoredLighting3d,
    light_reference: Option<Infallible>,
    pixels_per_meter: PixelsPerMeter,
    viewport_clear: [f32; 4],
    height_fog: Option<Infallible>,
    clock_phase: f32,
}

impl AuthoredRenderResources3d {
    /// Resolve the shared settings for the selected camera. The camera itself
    /// retains the aperture clear colour and transparency.
    pub fn v1(sky_mode: SkyMode3d) -> Self {
        Self {
            shadows: AuthoredShadows3d {
                enabled: true,
                config: DirectionalShadowConfig3d::default(),
            },
            sky_dome: match sky_mode {
                SkyMode3d::ProceduralAtmosphere => Some(SkyDomeSettings3d::default()),
                SkyMode3d::SolidColor(_) | SkyMode3d::Transparent => None,
            },
            sky_light: AuthoredSkyLight3d {
                sky: [0.18, 0.20, 0.24],
                ground: [0.06, 0.05, 0.04],
                intensity: 1.0,
            },
            lamp_scale: 1.0,
            lighting: AuthoredLighting3d {
                max_gain: 4.0,
                wrap: 0.5,
                sun_bands: 3,
                exposure: 1.0,
            },
            light_reference: None,
            pixels_per_meter: PixelsPerMeter::DEFAULT,
            viewport_clear: [0.0, 0.0, 0.0, 1.0],
            height_fog: None,
            clock_phase: 0.0,
        }
    }

    pub const fn version(&self) -> u32 {
        1
    }
    pub const fn shadows(&self) -> AuthoredShadows3d {
        self.shadows
    }
    pub const fn sky_dome(&self) -> Option<SkyDomeSettings3d> {
        self.sky_dome
    }
    pub const fn sky_light(&self) -> AuthoredSkyLight3d {
        self.sky_light
    }
    pub const fn lamp_scale(&self) -> f32 {
        self.lamp_scale
    }
    pub const fn lighting(&self) -> AuthoredLighting3d {
        self.lighting
    }
    pub const fn has_light_reference(&self) -> bool {
        self.light_reference.is_some()
    }
    pub const fn pixels_per_meter(&self) -> PixelsPerMeter {
        self.pixels_per_meter
    }
    pub const fn meters_per_pixel(&self) -> f32 {
        self.pixels_per_meter.meters_per_pixel()
    }
    pub const fn viewport_clear(&self) -> [f32; 4] {
        self.viewport_clear
    }
    pub const fn has_height_fog(&self) -> bool {
        self.height_fog.is_some()
    }
    pub const fn clock_phase(&self) -> f32 {
        self.clock_phase
    }

    /// V1 uses declaration order, one-byte switches and option tags, and
    /// little-endian 32-bit numbers. All floating zeroes encode as +0.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        fn floats(out: &mut Vec<u8>, values: &[f32]) {
            for &value in values {
                let bits = if value == 0.0 { 0 } else { value.to_bits() };
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }

        let mut out = b"patina.render3d/1\0".to_vec();
        out.push(u8::from(self.shadows.enabled));
        let cfg = self.shadows.config;
        let cascades: u32 = match cfg.cascades {
            ShadowCascadeCount3d::One => 1,
            ShadowCascadeCount3d::Two => 2,
        };
        out.extend_from_slice(&cascades.to_le_bytes());
        out.extend_from_slice(&cfg.cascade_resolution.to_le_bytes());
        floats(
            &mut out,
            &[
                cfg.max_distance,
                cfg.split_lambda,
                cfg.depth_padding,
                cfg.z_snap_quantum,
                cfg.normal_bias_texels,
                cfg.receiver_depth_bias_m,
            ],
        );
        out.extend_from_slice(&cfg.constant_depth_bias.to_le_bytes());
        floats(&mut out, &[cfg.slope_depth_bias]);
        out.push(u8::from(cfg.pcf_3x3));

        out.push(u8::from(self.sky_dome.is_some()));
        if let Some(dome) = self.sky_dome {
            out.push(u8::from(dome.enabled));
            floats(
                &mut out,
                &[
                    dome.horizon_blend_power,
                    dome.horizon_glow_strength,
                    dome.sun_disc_cos_inner,
                    dome.sun_disc_cos_outer,
                    dome.sun_disc_intensity,
                    dome.star_intensity,
                    dome.cloud_desaturation,
                    dome.horizon_fog_blend,
                ],
            );
        }
        floats(&mut out, &self.sky_light.sky);
        floats(&mut out, &self.sky_light.ground);
        floats(
            &mut out,
            &[
                self.sky_light.intensity,
                self.lamp_scale,
                self.lighting.max_gain,
                self.lighting.wrap,
            ],
        );
        out.extend_from_slice(&self.lighting.sun_bands.to_le_bytes());
        floats(&mut out, &[self.lighting.exposure]);
        out.push(u8::from(self.has_light_reference()));
        floats(&mut out, &[self.meters_per_pixel()]);
        floats(&mut out, &self.viewport_clear);
        out.push(u8::from(self.has_height_fog()));
        floats(&mut out, &[self.clock_phase]);
        out
    }

    /// Lowercase SHA-256 over the full versioned input.
    pub fn sha256(&self) -> String {
        sha256_hex(&self.canonical_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_zero_and_changes_in_resolved_defaults() {
        let mut settings = AuthoredRenderResources3d::v1(SkyMode3d::ProceduralAtmosphere);
        let bytes = settings.canonical_bytes();
        settings.viewport_clear[2] = -0.0;
        settings.clock_phase = -0.0;
        assert_eq!(settings.canonical_bytes(), bytes);
        settings.shadows.config.normal_bias_texels = 0.0;
        assert_ne!(settings.canonical_bytes(), bytes);
    }
}
