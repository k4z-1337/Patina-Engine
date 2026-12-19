//! Canonical little-endian input, independent of ABI, pointer width, GPU buffer
//! padding, asset handles, and the renderer's index packing.
use super::Fixture;
use engine_core::digest::sha256_hex;
use engine_mesh::{Camera3d, Projection3d};
use glam::{Mat4, Quat, Vec3};

#[derive(Default)]
struct Bytes(Vec<u8>);

impl Bytes {
    fn count(&mut self, n: usize) -> Result<(), String> {
        let count = u64::try_from(n).map_err(|_| "input length exceeds u64")?;
        self.0.extend(count.to_le_bytes());
        Ok(())
    }

    fn blob(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.count(bytes.len())?;
        self.0.extend_from_slice(bytes);
        Ok(())
    }

    fn integers(&mut self, fields: &[u32]) {
        for word in fields {
            self.0.extend(word.to_le_bytes());
        }
    }

    fn floats(&mut self, fields: &[f32]) -> Result<(), String> {
        for field in fields {
            if !field.is_finite() {
                return Err("non-finite fixture component".into());
            }
            self.0.extend(field.to_le_bytes());
        }
        Ok(())
    }

    // These are requests. Each adapter reports what it actually rendered separately.
    fn profile(&mut self, f: &Fixture) -> Result<(), String> {
        self.integers(&[f.width, f.height, 1, 1]); // pixel density, samples
        self.floats(&[1.0, 1.0])?; // exposure, lamp scale
        self.blob(if f.items.iter().all(|m| m.unlit) {
            b"unlit"
        } else {
            b"pbr-neutral"
        })?;
        if !matches!(f.name.as_str(), "fog" | "clear") {
            return self.blob(b"Rgba8Unorm/sRGB/black ambient/no effects");
        }
        // gpu_3d_m6.rs, panel index 4. The clear variant changes only density.
        self.blob(b"Rgba8UnormSrgb/M6/high")?;
        self.0.extend([14, 18, 26, 255]); // clear colour (sRGB)
        self.integers(&[32, 32, 4]); // carved stone, RGBA8
        self.floats(&[9.5, 0.22, 1.35])?; // hour, cloud cover, star intensity
        self.floats(&[0.32, 0.54, 0.92, 0.13, 0.12, 0.11, 0.72])?; // sky, ground, intensity
        self.floats(&[1.0, 0.95, 0.88, 1.25])?; // reference sun, in the live sun direction
        self.floats(&[0.30, 0.52, 0.90, 0.12, 0.10, 0.09, 0.60])?; // reference sky
        let density = if f.name == "fog" { 0.85 } else { 0.0 };
        self.floats(&[density, 0.115, 0.75, 0.20, 3.4])?; // density, extinction, base, falloff, start
        self.integers(&[2, 512, 3]); // cascades, resolution, PCF width
        self.floats(&[22.0])?; // shadow distance
        self.integers(&[3]); // bloom levels
        self.floats(&[0.84, 2.10]) // bloom threshold, intensity
    }
}

pub(super) fn compute(f: &Fixture) -> Result<String, String> {
    let mut b = Bytes::default();
    b.blob(b"patina/lean3d/v1/RH/Y-up/metres/CCW/linear/depth0..1/60Hz")?;
    b.blob(f.name.as_bytes())?;
    b.0.extend(f.tick.to_le_bytes());
    b.profile(f)?;
    b.floats(&f.eye)?;
    b.floats(&f.target)?;
    b.floats(&[f.fov_y, f.near, f.far])?;
    let (near, far) = (f.near, f.far);
    let projection = match f.ortho_height {
        Some(vertical_size) => {
            b.0.push(1);
            b.floats(&[vertical_size])?;
            Projection3d::Orthographic {
                vertical_size,
                near,
                far,
            }
        }
        None => {
            b.0.push(0);
            Projection3d::Perspective {
                fov_y_radians: f.fov_y,
                near,
                far,
            }
        }
    };
    let dim = |n: u32| {
        u16::try_from(n)
            .ok()
            .filter(|&v| v > 0)
            .map(f32::from)
            .ok_or("fixture dimension outside 1..=65535")
    };
    let aspect = dim(f.width)? / dim(f.height)?;
    b.floats(&Camera3d::view_matrix(&f.camera_transform()).to_cols_array())?;
    b.floats(&projection.matrix(aspect).to_cols_array())?;
    b.count(f.meshes.len())?;
    for mesh in &f.meshes {
        mesh.validate()
            .map_err(|e| format!("invalid fixture geometry: {e:?}"))?;
        b.count(mesh.vertices.len())?;
        for v in &mesh.vertices {
            b.floats(&v.position)?;
            b.floats(&v.normal)?;
            b.floats(&v.uv0)?;
            b.floats(&v.tangent)?;
            b.floats(&v.color0)?;
        }
        b.count(mesh.indices.len())?;
        for i in 0..mesh.indices.len() {
            let index = mesh.indices.get_u32(i).ok_or("missing fixture index")?;
            b.integers(&[index]);
        }
        b.count(mesh.submeshes.len())?;
        for sub in &mesh.submeshes {
            b.integers(&[sub.first_index, sub.index_count]);
            b.0.extend(sub.base_vertex.to_le_bytes());
            b.count(sub.material_slot)?;
            b.floats(&sub.aabb.min.to_array())?;
            b.floats(&sub.aabb.max.to_array())?;
        }
        b.floats(&mesh.aabb.min.to_array())?;
        b.floats(&mesh.aabb.max.to_array())?;
        b.floats(&mesh.bounding_sphere.center.to_array())?;
        b.floats(&[mesh.bounding_sphere.radius])?;
    }
    b.0.extend(f.triangles.to_le_bytes());
    b.count(f.items.len())?;
    for item in &f.items {
        b.integers(&[item.id, item.mesh]);
        b.floats(&item.translation)?;
        b.floats(&item.rotation)?;
        b.floats(&item.scale)?;
        let model = Mat4::from_scale_rotation_translation(
            Vec3::from_array(item.scale),
            Quat::from_array(item.rotation),
            Vec3::from_array(item.translation),
        );
        b.floats(&model.to_cols_array())?;
        b.floats(&item.color)?;
        b.floats(&[
            item.opacity,
            item.metallic,
            item.roughness,
            item.normal_strength,
        ])?;
        b.floats(&item.emissive)?;
        b.integers(&[item.bands]);
        b.floats(&[item.wrap, item.rim_strength])?;
        b.0.extend([u8::from(item.unlit), u8::from(item.cast_shadow)]);
    }
    b.floats(&f.sun_dir)?;
    b.floats(&f.sun_color)?;
    b.floats(&[f.sun_intensity])?;
    b.count(f.lights.len())?;
    for (id, lamp) in f.lights.iter().enumerate() {
        b.count(id)?;
        b.floats(&lamp.position)?;
        b.floats(&lamp.color)?;
        b.floats(&[lamp.radius, lamp.intensity])?;
        b.integers(&[lamp.bands]);
        b.0.push(u8::from(lamp.spot));
        if lamp.spot {
            b.floats(&[0.0, -1.0, 0.0, 15.0, 32.0])?;
        }
    }
    b.blob(&f.normal_map)?;
    Ok(sha256_hex(&b.0))
}
