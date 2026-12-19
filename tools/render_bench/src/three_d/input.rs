//! Common benchmark inputs, independent of either renderer. Ordered right-handed,
//! Y-up metres, xyzw rotations, linear RGB. Mesh indices are zero-based. Object
//! IDs start at one. Local lights keep source order, including the M5 tie.
use engine_core::Transform;
use engine_mesh::{MeshAsset, box_mesh, plane, srgb_channel_to_linear};
use glam::{Mat3, Quat, Vec2, Vec3};

mod courtyard;
mod digest;
#[cfg(test)]
mod tests;

#[derive(Clone, Debug)]
pub struct Fixture {
    pub name: String,
    pub tick: u64,
    pub width: u32,
    pub height: u32,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_y: f32,
    pub ortho_height: Option<f32>,
    pub near: f32,
    pub far: f32,
    pub meshes: Vec<MeshAsset>,
    pub items: Vec<Item>,
    pub lights: Vec<Light>,
    pub sun_dir: [f32; 3],
    pub sun_color: [f32; 3],
    pub sun_intensity: f32,
    pub normal_map: Vec<u8>,
    pub triangles: u64,
    pub digest: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Item {
    pub id: u32,
    pub mesh: u32,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub color: [f32; 3],
    pub opacity: f32,
    pub unlit: bool,
    pub metallic: f32,
    pub roughness: f32,
    /// Linear emission after the material intensity multiplier.
    pub emissive: [f32; 3],
    pub normal_strength: f32,
    pub bands: u32,
    pub wrap: f32,
    pub rim_strength: f32,
    pub cast_shadow: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    /// Only the M6 overhead lamp uses a cone, pointing down with 15°/32° angles.
    pub spot: bool,
    pub bands: u32,
}

fn linear(rgb: [u8; 3]) -> [f32; 3] {
    rgb.map(|v| srgb_channel_to_linear(f32::from(v) / 255.0))
}

impl Light {
    fn point(position: [f32; 3], rgb: [u8; 3], radius: f32, intensity: f32) -> Self {
        Self {
            position,
            color: linear(rgb),
            intensity,
            radius,
            spot: false,
            bands: 4,
        }
    }
}

impl Item {
    fn new(mesh: u32, translation: [f32; 3], color: [f32; 3]) -> Self {
        Self {
            id: 0, // Assigned once the fixture order is final.
            mesh,
            translation,
            rotation: Quat::IDENTITY.to_array(),
            scale: [1.0; 3],
            color,
            opacity: 1.0,
            unlit: false,
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            normal_strength: 0.0,
            bands: 0,
            wrap: 0.0,
            rim_strength: 0.0,
            cast_shadow: false,
        }
    }
}

pub fn build(name: &str, tick: u64) -> Result<Fixture, String> {
    let mut f = Fixture {
        name: name.to_owned(),
        tick,
        width: 320,
        height: 180,
        eye: [0.0, 2.35, 6.20],
        target: [0.0, 1.35, -3.20],
        fov_y: 44.0_f32.to_radians(),
        ortho_height: None,
        near: 0.2,
        far: 80.0,
        meshes: Vec::new(),
        items: Vec::new(),
        lights: Vec::new(),
        sun_dir: Vec3::Y.to_array(),
        sun_color: [0.0; 3],
        sun_intensity: 0.0,
        normal_map: Vec::new(),
        triangles: 0,
        digest: String::new(),
    };
    match name {
        "flat" | "lit" | "motion" | "fog" | "clear" => courtyard::populate(&mut f)?,
        "grid" => f.boxes(1024),
        "objects64" | "objects65" => {
            f.boxes(64);
            if name == "objects65" {
                f.items.push(Item {
                    unlit: true,
                    ..Item::new(0, [0.0; 3], [1.0, 0.0, 0.0])
                });
            }
        }
        "lights48" => f.light_capacity(),
        _ => return Err(format!("unknown 3D fixture {name:?}")),
    }
    if name == "motion" {
        // Piecewise linear path at 60 Hz, exactly 5 s including both endpoints.
        let t = u16::try_from(tick)
            .ok()
            .filter(|&t| t <= 300)
            .ok_or("motion requires a tick in 0..=300")?;
        let offset = match t {
            0..=75 => f32::from(t),
            76..=225 => 150.0 - f32::from(t),
            _ => f32::from(t) - 300.0,
        } / 300.0;
        f.eye[0] = offset;
        f.target[0] = offset;
    }
    if matches!(name, "flat" | "lit" | "grid" | "motion") {
        f.backdrop()?;
    }
    for (index, item) in f.items.iter_mut().enumerate() {
        item.id = u32::try_from(index)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or("too many fixture items")?;
    }
    f.triangles = f.items.iter().try_fold(0_u64, |sum, item| {
        let mesh = f
            .meshes
            .get(usize::try_from(item.mesh).map_err(|_| "mesh index overflow")?)
            .ok_or("missing fixture mesh")?;
        let count = u64::try_from(mesh.indices.triangle_count()).map_err(|_| "mesh too large")?;
        sum.checked_add(count)
            .ok_or("fixture triangle count overflow")
    })?;
    f.digest = digest::compute(&f)?;
    Ok(f)
}

impl Fixture {
    /// Match the M5/M6 fixture's rotation construction without Euler conversion.
    pub fn camera_transform(&self) -> Transform {
        let position = Vec3::from_array(self.eye);
        let forward = (Vec3::from_array(self.target) - position).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let rotation = Quat::from_mat3(&Mat3::from_cols(right, up, -forward)).normalize();
        Transform {
            position,
            rotation,
            scale: Vec3::ONE,
        }
    }

    fn backdrop(&mut self) -> Result<(), String> {
        let camera = self.camera_transform();
        let center = camera.position + camera.rotation * (Vec3::NEG_Z * 55.0);
        let rotation = camera.rotation * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let mesh = u32::try_from(self.meshes.len()).map_err(|_| "too many fixture meshes")?;
        self.meshes.push(plane(Vec2::new(100.0, 64.0)));
        self.items.push(Item {
            rotation: rotation.to_array(),
            unlit: true,
            ..Item::new(mesh, center.to_array(), [0.0; 3])
        });
        Ok(())
    }

    fn boxes(&mut self, count: u16) {
        self.width = 1280;
        self.height = 720;
        self.eye = [0.0, 0.0, 8.0];
        self.target = [0.0; 3];
        self.ortho_height = Some(9.0);
        self.meshes.push(box_mesh(Vec3::new(0.30, 0.18, 0.20)));
        for index in 0..count {
            let x = (f32::from(index % 32) - 15.5) * 0.425;
            let y = (15.5 - f32::from(index / 32)) * 0.225;
            self.items.push(Item {
                unlit: true,
                ..Item::new(0, [x, y, 0.0], [0.25, 0.5, 0.75])
            });
        }
    }

    // gpu_3d_m5.rs::build_capped_world. Preserve all candidates, in spawn order.
    fn light_capacity(&mut self) {
        self.width = 240;
        self.height = 160;
        self.eye = [0.0, 4.0, 2.0];
        self.target = [0.0, 0.0, -7.0];
        self.fov_y = 50.0_f32.to_radians();
        self.far = 30.0;
        self.meshes.push(plane(Vec2::new(16.0, 26.0)));
        self.items.push(Item {
            roughness: 0.80,
            ..Item::new(0, [0.0, 0.0, -9.0], [1.0; 3])
        });
        for k in 0_u8..8 {
            self.lights.push(Light::point(
                [0.0, 1.0, 12.0 + f32::from(k)],
                [255; 3],
                0.8,
                1.0,
            ));
        }
        for k in 0_u8..31 {
            let x = (f32::from(k % 6) - 2.5) * 0.45;
            let z = -1.5 - f32::from(k / 6) * 0.65;
            self.lights
                .push(Light::point([x, 0.75, z], [120; 3], 0.4, 0.25));
        }
        self.lights
            .push(Light::point([-2.2, 0.85, -8.5], [255, 40, 40], 1.6, 1.6));
        self.lights
            .push(Light::point([2.2, 0.85, -8.5], [40, 90, 255], 1.6, 1.6));
        for k in 0_u8..7 {
            let i = f32::from(k);
            self.lights.push(Light::point(
                [(i - 3.0) * 0.5, 0.9, -12.0 - i * 0.4],
                [255; 3],
                0.6,
                0.5,
            ));
        }
    }
}
