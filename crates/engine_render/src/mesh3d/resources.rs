//! Translate the shared mesh settings before extracting an authored scene.

use super::DirectionalShadowSettings3d;
use crate::{LightReference, LightingSettings, LookSettings, SkyLight};
use engine_core::{
    Color, Environment, RenderOrderContract3d, Resources, ViewportConfig, WorldClock,
};
use engine_mesh::{AuthoredRenderResources3d, HeightFogSettings3d, SkyDomeSettings3d};

/// Replace the previous scene's settings in the source world. Call this for
/// each selected camera change, before extracting either the viewport or 3D
/// scene. Keep the viewport layout and the host's unrelated resources intact.
pub fn apply_authored_render_resources_3d(
    resources: &mut Resources,
    settings: &AuthoredRenderResources3d,
) {
    let shadows = settings.shadows();
    resources.insert(DirectionalShadowSettings3d {
        enabled: shadows.enabled,
        config: shadows.config,
    });
    if let Some(dome) = settings.sky_dome() {
        resources.insert(dome);
    } else {
        resources.remove::<SkyDomeSettings3d>();
    }

    let sky = settings.sky_light();
    resources
        .insert(SkyLight::new(sky.sky.into(), sky.ground.into()).with_intensity(sky.intensity));
    let lighting = settings.lighting();
    let mut look = LookSettings::default();
    look.lights.intensity = settings.lamp_scale();
    look.lighting.max_gain = lighting.max_gain;
    look.lighting.wrap = lighting.wrap;
    look.lighting.sun_bands = lighting.sun_bands;
    look.lighting.exposure = lighting.exposure;
    resources.insert(look);
    // Lighting is resolved through LookSettings. Stale standalone overrides,
    // reference rigs and clocks must not influence this scene or its helpers.
    resources.remove::<LightingSettings>();
    resources.remove::<LightReference>();
    resources.remove::<HeightFogSettings3d>();
    resources.remove::<Environment>();
    resources.remove::<WorldClock>();
    resources.remove::<super::Tonemap3d>();

    resources.insert(settings.pixels_per_meter());
    let [r, g, b, a] = settings.viewport_clear();
    resources
        .get_or_insert_default::<ViewportConfig>()
        .clear_color = Color::rgba(r, g, b, a);
    resources.insert(RenderOrderContract3d);
    resources.insert(*settings);
}
