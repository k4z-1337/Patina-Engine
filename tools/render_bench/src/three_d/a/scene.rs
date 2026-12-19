//! The only conversions from shared, GPU-independent fixture data to A's public ECS inputs:
//! a `World` of `Camera3d`, `Mesh3d`, light entities and the `Resources` a game inserts.
use crate::input::{Fixture, Item, Light};
use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::world_space::{self, PixelsPerMeter};
use engine_core::{
    Color, Entity, Environment, Resources, ScalingMode, ViewportConfig, WeatherState, World,
    WorldClock, WorldTime,
};
use engine_mesh::{
    AlphaMode3d, Camera3d, HeightFogSettings3d, Mesh3d, Projection3d, SkyDomeSettings3d, SkyMode3d,
    StandardMaterial3d, linear_channel_to_srgb,
};
use engine_render::lighting::{LightReference, LightingSettings, SpotLight};
use engine_render::mesh3d::{DirectionalShadowSettings3d, yup_meters_to_ground_light};
use engine_render::{
    BloomSettings, DirectionalLight, FogSettings, LightSettings, LookQuality, LookSettings,
    PointLight2d, SkyLight,
};
use glam::{UVec2, Vec3};

/// The M6 09:30 courtyard pair. Every other input is an unshadowed control.
pub fn courtyard_reference(f: &Fixture) -> bool {
    matches!(f.name.as_str(), "fog" | "clear")
}

/// `gpu_3d_m6.rs` clears the reference courtyard to this sRGB colour under its sky dome.
const REFERENCE_CLEAR: [u8; 3] = [14, 18, 26];

pub struct Built {
    pub world: World,
    pub res: Resources,
    pub camera: Entity,
    pub clear: Color,
    /// Distinct material assets after merging identical fixture materials.
    pub materials: u32,
}

pub fn validate(f: &Fixture) -> Result<(), String> {
    let normal_bytes = u64::try_from(f.normal_map.len()).map_err(|_| "normal map too large")?;
    let expected = if courtyard_reference(f) {
        32_u64 * 32 * 4
    } else {
        0
    };
    if normal_bytes != expected {
        return Err(format!(
            "expected {expected} normal-map bytes, got {normal_bytes}"
        ));
    }
    let meshes = u32::try_from(f.meshes.len()).map_err(|_| "too many fixture meshes")?;
    if let Some(item) = f.items.iter().find(|item| item.mesh >= meshes) {
        return Err(format!(
            "item {} refers to missing mesh {}",
            item.id, item.mesh
        ));
    }
    for item in &f.items {
        u8::try_from(item.bands).map_err(|_| format!("item {} band count exceeds u8", item.id))?;
    }
    Ok(())
}

/// Linear fixture RGB back to the sRGB `Color` A's public types are authored in. A decodes
/// it again with `srgb_channel_to_linear`, so the effective linear value round-trips.
fn srgb(linear: [f32; 3], alpha: f32) -> Color {
    let [r, g, b] = linear.map(linear_channel_to_srgb);
    Color::rgba(r, g, b, alpha)
}

/// The fixture fields a material is made of. Placement, identity and shadow casting differ
/// per entity, never per material, so they are normalised away before merging.
fn material_key(item: &Item) -> Item {
    Item {
        id: 0,
        mesh: 0,
        translation: [0.0; 3],
        rotation: [0.0; 4],
        scale: [1.0; 3],
        cast_shadow: false,
        ..*item
    }
}

fn material(
    item: &Item,
    normal: Option<&Handle<ImageAsset>>,
) -> Result<StandardMaterial3d, String> {
    let base = srgb(item.color, item.opacity);
    let mut m = if item.unlit {
        StandardMaterial3d {
            base_color: base,
            unlit: true,
            ..StandardMaterial3d::default()
        }
    } else if item.bands > 0 {
        let bands = u8::try_from(item.bands).map_err(|_| "band count exceeds u8")?;
        StandardMaterial3d::stylized_banded(base, bands, item.wrap, item.rim_strength)
    } else {
        StandardMaterial3d::pbr(base, item.roughness)
    };
    m.metallic = item.metallic;
    m.roughness = item.roughness;
    if item.opacity < 1.0 {
        m.alpha_mode = AlphaMode3d::Blend;
    }
    // The fixture stores emission after the intensity multiplier. Split out the peak as A's
    // linear intensity so the remaining colour stays within sRGB's unit range.
    let peak = item.emissive.into_iter().fold(0.0_f32, f32::max);
    if peak > 0.0 {
        m.emissive = srgb(item.emissive.map(|c| c / peak), 1.0);
        m.emissive_intensity = peak;
    }
    if item.normal_strength > 0.0 {
        let handle = normal.ok_or_else(|| format!("missing normal map on item {}", item.id))?;
        m.normal_texture = Some(handle.clone());
        m.normal_scale = item.normal_strength;
    }
    Ok(m)
}

fn camera(f: &Fixture, clear: Color) -> Camera3d {
    let projection = match f.ortho_height {
        Some(vertical_size) => Projection3d::Orthographic {
            vertical_size,
            near: f.near,
            far: f.far,
        },
        None => Projection3d::Perspective {
            fov_y_radians: f.fov_y,
            near: f.near,
            far: f.far,
        },
    };
    Camera3d {
        projection,
        sky_mode: SkyMode3d::SolidColor(clear),
        exposure: 1.0,
        ..Camera3d::default()
    }
}

fn spawn_light(world: &mut World, light: &Light) {
    let ppm = PixelsPerMeter::DEFAULT;
    let (tf, lh) = yup_meters_to_ground_light(Vec3::from_array(light.position), ppm);
    let color = srgb(light.color, 1.0);
    let radius = light.radius * ppm.as_f32();
    if light.spot {
        let mut spot = SpotLight::new(color, radius, world_space::yup_to_xyh(Vec3::NEG_Y));
        spot.inner_deg = 15.0;
        spot.outer_deg = 32.0;
        spot.intensity = light.intensity;
        spot.bands = light.bands;
        world.spawn((tf, lh, spot));
    } else {
        world.spawn((
            tf,
            lh,
            PointLight2d::new(color, radius)
                .with_intensity(light.intensity)
                .with_bands(light.bands),
        ));
    }
}

/// Resources for the controls: black, unlit sky, no ambient, fog, sky dome or shadows.
fn control_resources(res: &mut Resources) {
    res.insert(SkyLight {
        sky: Vec3::ZERO,
        ground_bounce: Vec3::ZERO,
        intensity: 0.0,
    });
    res.insert(LookSettings::default());
}

/// `gpu_3d_m6.rs` build_m6_golden_courtyard and configure_m6_panel, panel index 4 (09:30).
/// The pair differs only in weather fog density. The 2D post fog stays on, as in M6, so the
/// 3D route must suppress it.
fn reference_resources(res: &mut Resources, f: &Fixture) {
    let fog = f.name == "fog";
    res.insert(
        DirectionalShadowSettings3d::two_cascades()
            .with_resolution(512)
            .with_max_distance(22.0),
    );
    res.insert(SkyDomeSettings3d::default().with_star_intensity(1.35));
    res.insert(
        HeightFogSettings3d::default()
            .with_max_extinction(0.115)
            .with_base_height_m(0.75)
            .with_height_falloff_per_m(0.20)
            .with_start_distance_m(3.4),
    );
    res.insert(SkyLight {
        sky: Vec3::new(0.32, 0.54, 0.92),
        ground_bounce: Vec3::new(0.13, 0.12, 0.11),
        intensity: 0.72,
    });
    res.insert(LightReference {
        sun_direction: world_space::yup_to_xyh(Vec3::from_array(f.sun_dir).normalize()),
        sun_color: Vec3::new(1.0, 0.95, 0.88),
        sun_intensity: 1.25,
        sky: SkyLight {
            sky: Vec3::new(0.30, 0.52, 0.90),
            ground_bounce: Vec3::new(0.12, 0.10, 0.09),
            intensity: 0.60,
        },
    });
    let mut weather = WeatherState::CLEAR;
    weather.fog_density = if fog { 0.85 } else { 0.0 };
    weather.cloud_cover = 0.22;
    let clock = WorldClock::new(WorldTime::from_hour(0, 9.5));
    res.insert(Environment::new(clock.snapshot(), weather));
    res.insert(LookSettings {
        quality: LookQuality::High,
        lighting: LightingSettings {
            enabled: true,
            ..LightingSettings::default()
        },
        lights: LightSettings {
            enabled: true,
            intensity: 1.0,
        },
        fog: FogSettings {
            enabled: true,
            color: Color::from_rgba8(60, 250, 110, 255),
            opacity: 0.55,
            ..FogSettings::default()
        },
        bloom: BloomSettings {
            enabled: true,
            threshold: 0.84,
            intensity: 2.10,
            levels: 3,
            ..BloomSettings::default()
        },
        ..LookSettings::default()
    });
}

pub fn build(f: &Fixture) -> Result<Built, String> {
    validate(f)?;
    let reference = courtyard_reference(f);
    let clear = if reference {
        let [r, g, b] = REFERENCE_CLEAR;
        Color::from_rgba8(r, g, b, 255)
    } else {
        Color::from_rgba8(0, 0, 0, 255)
    };
    let mut assets = AssetServer::new("");
    let normal = reference.then(|| {
        assets.insert(ImageAsset {
            width: 32,
            height: 32,
            rgba8: f.normal_map.clone(),
        })
    });
    let meshes: Vec<_> = f.meshes.iter().map(|m| assets.insert(m.clone())).collect();
    let mut world = World::new();
    let camera = world.spawn((camera(f, clear), f.camera_transform()));
    if f.sun_intensity > 0.0 {
        world.spawn((DirectionalLight {
            direction: world_space::yup_to_xyh(Vec3::from_array(f.sun_dir)),
            color: Vec3::from_array(f.sun_color),
            intensity: f.sun_intensity,
            shadows: reference,
        },));
    }
    let mut merged: Vec<(Item, Handle<StandardMaterial3d>)> = Vec::new();
    for item in &f.items {
        let key = material_key(item);
        let handle = match merged.iter().find(|(k, _)| *k == key) {
            Some((_, handle)) => handle.clone(),
            None => {
                let handle = assets.insert(material(item, normal.as_ref())?);
                merged.push((key, handle.clone()));
                handle
            }
        };
        let mesh = usize::try_from(item.mesh)
            .ok()
            .and_then(|i| meshes.get(i))
            .ok_or_else(|| format!("item {} refers to missing mesh {}", item.id, item.mesh))?;
        let mut component = Mesh3d::single(mesh.clone(), handle);
        component.cast_shadows = item.cast_shadow;
        world.spawn((
            engine_core::Transform {
                position: Vec3::from_array(item.translation),
                rotation: glam::Quat::from_array(item.rotation),
                scale: Vec3::from_array(item.scale),
            },
            component,
        ));
    }
    // Spawn order sets entity IDs, which A uses to order local lights. Keep source order.
    for light in &f.lights {
        spawn_light(&mut world, light);
    }
    let mut res = Resources::new();
    res.insert(ViewportConfig {
        internal_size: UVec2::new(f.width, f.height),
        scaling_mode: ScalingMode::Letterbox,
        scene_density: 1,
        clear_color: clear,
        ..ViewportConfig::default()
    });
    res.insert(assets);
    if reference {
        reference_resources(&mut res, f);
    } else {
        control_resources(&mut res);
    }
    Ok(Built {
        world,
        res,
        camera,
        clear,
        materials: u32::try_from(merged.len()).map_err(|_| "material count overflow")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixture_colours_round_trip_through_public_srgb_inputs() {
        for name in ["flat", "lit", "fog", "lights48"] {
            let f = crate::input::build(name, 0).unwrap();
            for item in &f.items {
                let c = srgb(item.color, item.opacity);
                let back = [c.r, c.g, c.b].map(engine_mesh::srgb_channel_to_linear);
                for (a, b) in back.iter().zip(item.color) {
                    assert!((a - b).abs() < 2e-6, "{name} item {}: {a} vs {b}", item.id);
                }
                assert_eq!(c.a, item.opacity);
            }
        }
    }

    #[test]
    fn materials_merge_only_identical_inputs_and_keep_every_item() {
        let grid = build(&crate::input::build("grid", 0).unwrap()).unwrap();
        // One shared blue box material plus the black backdrop.
        assert_eq!(grid.materials, 2);
        let objects = build(&crate::input::build("objects65", 0).unwrap()).unwrap();
        // The 65th object is red and therefore its own material.
        assert_eq!(objects.materials, 2);
        assert_eq!(objects.world.query::<&Mesh3d>().iter().count(), 65);
        let fog = build(&crate::input::build("fog", 0).unwrap()).unwrap();
        assert!(fog.materials > 2);
    }

    #[test]
    fn lights_keep_source_order_and_positions() {
        let f = crate::input::build("lights48", 0).unwrap();
        let built = build(&f).unwrap();
        let mut lights: Vec<_> = built
            .world
            .query::<(
                Entity,
                &engine_core::Transform,
                &engine_render::lighting::LightHeight,
                &PointLight2d,
            )>()
            .iter()
            .map(|(e, tf, lh, light)| (e.to_bits().get(), *tf, *lh, *light))
            .collect();
        lights.sort_by_key(|l| l.0);
        assert_eq!(lights.len(), 48);
        let ppm = PixelsPerMeter::DEFAULT;
        for ((_, tf, lh, light), source) in lights.iter().zip(&f.lights) {
            let pos =
                ppm.xyh_to_yup_meters(lh.center(glam::Vec2::new(tf.position.x, tf.position.y)));
            assert_eq!(pos.to_array(), source.position);
            assert_eq!(light.intensity, source.intensity);
            assert_eq!(light.bands, source.bands);
        }
        // The equidistant pair: red before blue.
        assert!(lights[39].3.color.r > lights[39].3.color.b);
        assert!(lights[40].3.color.b > lights[40].3.color.r);
    }

    #[test]
    fn emission_splits_into_colour_and_intensity() {
        let f = crate::input::build("fog", 0).unwrap();
        let core = f.items.iter().find(|i| i.emissive[0] > 0.0).unwrap();
        let m = material(core, None).unwrap();
        let lin = [m.emissive.r, m.emissive.g, m.emissive.b]
            .map(|c| engine_mesh::srgb_channel_to_linear(c) * m.emissive_intensity);
        for (a, b) in lin.iter().zip(core.emissive) {
            assert!((a - b).abs() < 1e-5);
        }
        assert!(m.unlit);
    }
}
