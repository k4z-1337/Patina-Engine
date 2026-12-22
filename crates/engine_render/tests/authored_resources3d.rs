#![cfg(feature = "mesh3d")]
//! Exercise source resources and extraction without a graphics device.

use engine_core::{
    Color, Environment, RenderOrderContract3d, RenderOrderKey3d, Resources, Transform,
    ViewportConfig, World, WorldClock, world_space::PixelsPerMeter,
};
use engine_mesh::{
    AuthoredRenderResources3d, Camera3d, HeightFogSettings3d, SkyDomeSettings3d, SkyMode3d,
};
use engine_render::{
    DirectionalLight, LightReference, LightingSettings, LookSettings, SkyLight,
    mesh3d::{
        DirectionalShadowSettings3d, ExtractedScene3d, apply_authored_render_resources_3d,
        extract_mesh3d,
    },
};
use glam::{UVec2, Vec3};

fn sky() -> SkyLight {
    SkyLight::new(Vec3::new(0.18, 0.20, 0.24), Vec3::new(0.06, 0.05, 0.04))
}

#[test]
fn install_replaces_scene_settings_and_preserves_host_layout() {
    let mut res = Resources::new();
    let viewport = ViewportConfig {
        internal_size: UVec2::new(512, 288),
        reduced_motion: true,
        clear_color: Color::rgb(1.0, 0.0, 0.0),
        ..Default::default()
    };
    res.insert(viewport.clone());
    res.insert(PixelsPerMeter::new(128).unwrap());
    res.insert(DirectionalShadowSettings3d::disabled());
    res.insert(SkyDomeSettings3d::disabled());
    res.insert(SkyLight::default());
    res.insert(LightReference::new(
        &DirectionalLight::new(Vec3::Z),
        SkyLight::default(),
    ));
    res.insert(HeightFogSettings3d::default());
    res.insert(Environment::default());
    res.insert(WorldClock::default());
    res.insert(LightingSettings::default());
    let mut look = LookSettings::default();
    look.lights.intensity = 0.25;
    look.lighting.exposure = 2.0;
    look.lighting.enabled = true;
    look.bloom.enabled = true;
    res.insert(look);

    let settings = AuthoredRenderResources3d::v1(SkyMode3d::ProceduralAtmosphere);
    apply_authored_render_resources_3d(&mut res, &settings);
    assert!(res.contains::<RenderOrderContract3d>());
    assert_eq!(res.get::<AuthoredRenderResources3d>(), Some(&settings));
    assert_eq!(
        res.get::<DirectionalShadowSettings3d>(),
        Some(&DirectionalShadowSettings3d::default())
    );
    assert_eq!(
        res.get::<SkyDomeSettings3d>(),
        Some(&SkyDomeSettings3d::default())
    );
    assert_eq!(res.get::<SkyLight>(), Some(&sky()));
    assert_eq!(res.get::<LookSettings>(), Some(&LookSettings::default()));
    assert_eq!(
        res.get::<LookSettings>().unwrap().lighting,
        LightingSettings::default()
    );
    assert_eq!(
        res.get::<PixelsPerMeter>(),
        Some(&PixelsPerMeter::default())
    );
    assert_eq!(
        res.get::<ViewportConfig>(),
        Some(&ViewportConfig {
            clear_color: Color::BLACK,
            ..viewport
        })
    );
    assert!(!res.contains::<LightingSettings>());
    assert!(!res.contains::<LightReference>());
    assert!(!res.contains::<Environment>());
    assert!(!res.contains::<WorldClock>());
    assert!(!res.contains::<HeightFogSettings3d>());
}

#[test]
fn repeated_camera_switches_refresh_the_extracted_rig_dome_and_aperture() {
    let mut world = World::new();
    let entity = world.spawn((
        Camera3d::default(),
        Transform::IDENTITY,
        RenderOrderKey3d::root(1),
    ));
    let mut res = Resources::new();
    let mut render = Resources::new();
    let solid = Color::rgba(0.5, 0.25, 0.125, 1.0);
    let procedural = SkyMode3d::ProceduralAtmosphere;
    for mode in [
        procedural,
        SkyMode3d::SolidColor(solid),
        procedural,
        SkyMode3d::Transparent,
        procedural,
    ] {
        world.get::<&mut Camera3d>(entity).unwrap().sky_mode = mode;
        let settings = AuthoredRenderResources3d::v1(mode);
        apply_authored_render_resources_3d(&mut res, &settings);
        extract_mesh3d(&world, &res, &mut render);
        let scene = render.get::<ExtractedScene3d>().unwrap();
        assert_eq!(scene.camera.camera.sky_mode, mode);
        assert_eq!(
            scene.shadow_settings,
            Some(DirectionalShadowSettings3d::default())
        );
        let lighting = LightingSettings::default();
        let rig = &scene.lights;
        assert_eq!(rig.sky, sky());
        assert_eq!(rig.lamp_scale, LookSettings::default().lights.intensity);
        assert_eq!(rig.max_gain, lighting.max_gain);
        assert_eq!(rig.ref_wrap, lighting.wrap);
        assert_eq!(rig.ref_sun_bands, lighting.sun_bands);
        assert!(!rig.has_reference);
        assert_eq!(rig.rig_exposure, 1.0);
        assert_eq!(rig.stylized_e_ref_up, Vec3::ONE);
        let atmosphere = scene.atmosphere;
        assert_eq!(atmosphere.env_cloud_cover, None);
        assert_eq!(atmosphere.env_fog_density, None);
        assert_eq!(atmosphere.height_fog, None);
        assert_eq!(atmosphere.clock_phase_radians, 0.0);
        let bars = res.get::<ViewportConfig>().unwrap().clear_color;
        assert_eq!(bars, Color::BLACK);
        let aperture = scene.resolve_clear_color(bars);
        if mode == procedural {
            assert_eq!(atmosphere.sky_dome, Some(SkyDomeSettings3d::default()));
            assert_eq!(aperture.a, 1.0);
            assert_ne!(aperture, bars);
        } else {
            assert_eq!(atmosphere.sky_dome, None);
            assert_eq!(
                aperture,
                if mode == SkyMode3d::Transparent {
                    Color::rgba(0.0, 0.0, 0.0, 0.0)
                } else {
                    solid
                }
            );
        }
    }
}
