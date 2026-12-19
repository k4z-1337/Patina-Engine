//! The only conversions from shared, GPU-independent fixture data to B's public API.
use crate::input::{Fixture, Item};
use engine_gpu::GpuError;
use engine_gpu_3d::{
    AlphaMode3d, Camera3d, DirectionalLight3d, DrawItem3d, Fog3dSettings, InstancedBatch3d,
    MAX_OBJECTS_3D, MAX_POINT_LIGHTS_3D, Material3d, MaterialTexturesHandle3d, MeshData3d,
    MeshHandle3d, MeshInstance3d, PbrTextureSet, PointLight3d, ProjectionMode3d, Scene3d,
    ShIrradianceL2, SkyAtmosphere3d, SpotLight3d, TonemapMode, Transform3dOverride, Vertex3d,
};
use engine_mesh::{HeightFogSettings3d, MeshAsset, compute_base_fog_inscatter_linear};
use glam::{Mat4, Quat, Vec3};

pub(super) fn courtyard_reference(f: &Fixture) -> bool {
    matches!(f.name.as_str(), "fog" | "clear")
}

/// Never fold differing materials or orientations into a single instance batch. Only
/// this fixture groups boxes. In particular the 65-object test must actually offer 65.
fn split_items(f: &Fixture) -> Result<(&[Item], &[Item]), String> {
    if f.name == "grid" {
        let (backdrop, boxes) = f.items.split_last().ok_or("empty grid")?;
        if boxes.len() != 1024 {
            return Err("grid needs 1024 boxes followed by its backdrop".into());
        }
        Ok((std::slice::from_ref(backdrop), boxes))
    } else {
        Ok((&f.items, &[]))
    }
}

pub(super) fn validate(f: &Fixture) -> Result<(), String> {
    let (regular, batch) = split_items(f)?;
    let slots = u32::try_from(regular.len())
        .ok()
        .and_then(|n| n.checked_add(u32::from(!batch.is_empty())))
        .ok_or("object slot count overflow")?;
    if slots > MAX_OBJECTS_3D && !(f.name == "objects65" && slots == 65) {
        return Err(format!(
            "lean object table holds {MAX_OBJECTS_3D} slots, got {slots}"
        ));
    }
    if let Some(first) = batch.first()
        && (first.rotation != Quat::IDENTITY.to_array()
            || batch.iter().any(|item| {
                *item
                    != Item {
                        id: item.id,
                        translation: item.translation,
                        ..*first
                    }
            }))
    {
        return Err("grid batch differs by more than stable ID and position".into());
    }
    let lights = u32::try_from(f.lights.len()).map_err(|_| "light count overflow")?;
    if lights > MAX_POINT_LIGHTS_3D && !(f.name == "lights48" && lights == 48) {
        return Err(format!(
            "lean local light table holds {MAX_POINT_LIGHTS_3D}, got {lights}"
        ));
    }
    // B packs all points, then spots. Reject any implicit reordering of the shared list.
    if f.lights.windows(2).any(|p| p[0].spot && !p[1].spot) {
        return Err("point light after a spotlight would change source order".into());
    }
    let normal_bytes = u64::try_from(f.normal_map.len()).map_err(|_| "normal map too large")?;
    let expected_normal_bytes = if courtyard_reference(f) {
        32_u64 * 32 * 4
    } else {
        0
    };
    if normal_bytes != expected_normal_bytes {
        return Err(format!(
            "expected {expected_normal_bytes} normal-map bytes, got {normal_bytes}"
        ));
    }
    Ok(())
}

pub(super) fn mesh_data(mesh: &MeshAsset) -> Result<MeshData3d, GpuError> {
    let invalid = |detail| GpuError::InvalidDescriptor {
        field: "benchmark.mesh",
        detail,
    };
    let count =
        u32::try_from(mesh.indices.len()).map_err(|_| invalid("too many indices".into()))?;
    if !matches!(mesh.submeshes.as_slice(), [s] if s.first_index == 0 && s.index_count == count && s.base_vertex == 0 && s.material_slot == 0)
    {
        return Err(invalid(
            "expected one complete triangle list with base vertex and material slot zero".into(),
        ));
    }
    mesh.validate().map_err(|e| invalid(e.to_string()))?;
    if mesh.vertices.iter().any(|v| v.color0 != [1.0; 4]) {
        return Err(invalid(
            "lean rigid vertices have no colour attribute".into(),
        ));
    }
    Ok(MeshData3d {
        vertices: mesh
            .vertices
            .iter()
            .map(|v| Vertex3d {
                position: v.position,
                normal: v.normal,
                uv: v.uv0,
                tangent: v.tangent,
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            })
            .collect(),
        indices: mesh.indices.to_u32_vec(),
    })
}

pub(super) fn stone_textures(f: &Fixture) -> PbrTextureSet {
    PbrTextureSet {
        width: 32,
        height: 32,
        normal_rgba8: f.normal_map.clone(),
        albedo_rgba8: vec![255; f.normal_map.len()],
        orm_rgba8: vec![255; f.normal_map.len()], // use_orm_maps is false
    }
}

fn material(item: &Item, normal: Option<MaterialTexturesHandle3d>) -> Result<Material3d, String> {
    let mut mat = if item.unlit {
        Material3d::unlit(item.color)
    } else if item.bands > 0 {
        Material3d::stylized_banded(item.color, item.bands, item.wrap, item.rim_strength)
    } else {
        Material3d::pbr(item.color, item.metallic, item.roughness)
    };
    mat.metallic = item.metallic;
    mat.roughness = item.roughness;
    mat.opacity = item.opacity;
    if item.opacity < 1.0 {
        mat.alpha_mode = AlphaMode3d::Blend;
    }
    mat.emissive_or_rim = item.emissive;
    if item.normal_strength > 0.0 {
        let handle = normal.ok_or_else(|| format!("missing normal map on item {}", item.id))?;
        mat = mat.with_textures(handle, 1.0, item.normal_strength, false);
    }
    Ok(mat)
}

pub(super) fn environment(f: &Fixture) -> Scene3d {
    let mut scene = Scene3d {
        sun: DirectionalLight3d {
            direction_to_light: f.sun_dir,
            color: f.sun_color,
            intensity: f.sun_intensity,
            ..DirectionalLight3d::default()
        },
        sky_horizon: [0.0; 3],
        sky_zenith: [0.0; 3],
        ground_ambient: [0.0; 3],
        custom_sh_irradiance: Some(ShIrradianceL2 {
            coeffs: [[0.0; 4]; 9],
        }),
        exposure: 1.0,
        global_lamp_scale: 1.0,
        tonemap_mode: if f.items.iter().all(|i| i.unlit) {
            TonemapMode::None
        } else {
            TonemapMode::PbrNeutral
        },
        ..Scene3d::default()
    };
    if courtyard_reference(f) {
        reference_environment(&mut scene, f.name == "fog");
    }
    scene
}

// The M6 pair changes only fog density. Reproduce the hemispherical lighting polynomial
// exactly with B's constant and Y terms. Its procedural sky and shadows remain distinct.
fn reference_environment(s: &mut Scene3d, fog: bool) {
    let sky = Vec3::new(0.32, 0.54, 0.92);
    let ground = Vec3::new(0.13, 0.12, 0.11);
    let intensity = 0.72;
    let mut sh = ShIrradianceL2 {
        coeffs: [[0.0; 4]; 9],
    };
    sh.coeffs[0] = ((sky + ground) * (0.5 * intensity)).extend(0.0).to_array();
    sh.coeffs[1] = ((sky - ground) * (0.5 * intensity)).extend(0.0).to_array();
    s.custom_sh_irradiance = Some(sh);
    s.sun.csm_max_distance = 22.0;
    let dir = s.sun.normalized_direction();
    s.sky_atmosphere = SkyAtmosphere3d {
        enabled: true,
        sun_elevation_rad: dir.y.asin(),
        sun_azimuth_rad: dir.x.atan2(dir.z),
        sun_disk_intensity: 3.2,
        sun_disk_cos_radius: 0.99935,
        cloud_coverage: 0.22,
        star_intensity: 1.35,
        zenith_tint: (sky * intensity).to_array(),
        horizon_tint: (ground.lerp(sky, 0.55) * intensity).to_array(),
        ground_color: (ground * intensity).to_array(),
        ..SkyAtmosphere3d::from_time_of_day(9.5, 0.0)
    };
    let cfg = HeightFogSettings3d::default()
        .with_max_extinction(0.115)
        .with_base_height_m(0.75)
        .with_height_falloff_per_m(0.20)
        .with_start_distance_m(3.4);
    s.fog = Fog3dSettings {
        enabled: true,
        density: cfg.max_extinction * if fog { 0.85 } else { 0.0 },
        start_distance: cfg.start_distance_m,
        height_base_world: f64::from(cfg.base_height_m),
        height_falloff: cfg.height_falloff_per_m,
        max_opacity: cfg.max_opacity,
        color: compute_base_fog_inscatter_linear(&cfg, sky, ground, intensity).to_array(),
        sun_inscatter_color: s.sun.color.map(|c| c * s.sun.intensity),
        sun_inscatter_strength: cfg.inscatter_sun_strength,
    };
    s.bloom_threshold = 0.84;
    s.bloom_intensity = 2.10;
}

fn mesh_handle(meshes: &[MeshHandle3d], item: &Item) -> Result<MeshHandle3d, String> {
    usize::try_from(item.mesh)
        .ok()
        .and_then(|i| meshes.get(i))
        .copied()
        .ok_or_else(|| format!("item {} refers to missing mesh {}", item.id, item.mesh))
}

pub(super) fn camera(f: &Fixture) -> (Camera3d, ProjectionMode3d) {
    let camera = Camera3d {
        position_world: f.eye.map(f64::from),
        target_world: f.target.map(f64::from),
        up: Vec3::Y.to_array(),
        fov_y_radians: f.fov_y,
        near: f.near,
        far: f.far,
    };
    let projection = match f.ortho_height {
        Some(vertical_size) => ProjectionMode3d::Orthographic { vertical_size },
        None => ProjectionMode3d::Perspective,
    };
    (camera, projection)
}

pub(super) fn populate(
    s: &mut Scene3d,
    f: &Fixture,
    meshes: &[MeshHandle3d],
    normal: Option<MaterialTexturesHandle3d>,
) -> Result<(), String> {
    (s.camera, s.projection) = camera(f);
    s.point_lights.clear();
    s.spot_lights.clear();
    for light in &f.lights {
        if light.spot {
            s.spot_lights.push(SpotLight3d {
                position_world: light.position.map(f64::from),
                direction: Vec3::NEG_Y.to_array(),
                color: light.color,
                intensity: light.intensity,
                range: light.radius,
                inner_angle_rad: 15_f32.to_radians(),
                outer_angle_rad: 32_f32.to_radians(),
                ..SpotLight3d::default()
            });
        } else {
            s.point_lights.push(PointLight3d {
                position_world: light.position.map(f64::from),
                color: light.color,
                intensity: light.intensity,
                radius: light.radius,
                ..PointLight3d::default()
            });
        }
    }
    let (regular, batch) = split_items(f)?;
    s.items.clear();
    s.item_transforms.clear();
    for item in regular {
        s.items.push(DrawItem3d {
            mesh: mesh_handle(meshes, item)?,
            position_world: item.translation.map(f64::from),
            scale: item.scale,
            rotation_y_radians: 0.0,
            material: material(item, normal)?,
            casts_shadow: item.cast_shadow,
            skin_joint_base: None,
        });
        // Use the exact authored linear basis, including the mirrored fin. B supplies
        // translation separately in camera-relative coordinates.
        let basis = Mat4::from_scale_rotation_translation(
            Vec3::from_array(item.scale),
            Quat::from_array(item.rotation),
            Vec3::ZERO,
        );
        s.item_transforms
            .push(Some(Transform3dOverride::from_world_matrix_cols(
                &basis.to_cols_array_2d(),
            )));
    }
    if let Some(first) = batch.first() {
        let mut instances = s
            .instanced_batches
            .pop()
            .map(|prev| prev.instances)
            .unwrap_or_default();
        instances.clear();
        instances.extend(batch.iter().map(|item| MeshInstance3d {
            position_world: item.translation.map(f64::from),
            scale: item.scale,
            ..MeshInstance3d::default()
        }));
        s.instanced_batches.push(InstancedBatch3d {
            mesh: mesh_handle(meshes, first)?,
            material: material(first, normal)?,
            casts_shadow: first.cast_shadow,
            instances,
        });
    }
    Ok(())
}
