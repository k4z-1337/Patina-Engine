//! Deterministic procedural 3D meshes with outward CCW winding, unit normals, and
//! orthogonal glTF 2.0-standard tangent frames (`tangent.xyz` + handedness sign `tangent.w`).

use bytemuck::{Pod, Zeroable};
use engine_gpu::{VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode};
use glam::Vec3;

/// Packed 56-byte 3D mesh vertex (`position`, `normal`, `uv`, `tangent`, `joints_packed`, `weights`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct Vertex3d {
    /// Local-space 3D position (`@location(0)`).
    pub position: [f32; 3],
    /// Outward unit surface normal (`@location(1)`).
    pub normal: [f32; 3],
    /// Texture coordinates (`@location(2)`).
    pub uv: [f32; 2],
    /// Unit tangent along `+U` (`xyz`) and bitangent handedness sign (`w`: `+1.0` or `-1.0`, `@location(4)`).
    pub tangent: [f32; 4],
    /// Four 8-bit joint indices packed as `j0 | (j1<<8) | (j2<<16) | (j3<<24)` (`@location(5)`).
    pub joints_packed: u32,
    /// Four normalized skinning weights (`Unorm8x4`, `[255, 0, 0, 0]` for rigid meshes, `@location(6)`).
    pub weights: [u8; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Vertex3d>() == 56);
};

impl Vertex3d {
    /// Returns the `engine_gpu` vertex buffer layout for [`Vertex3d`].
    #[must_use]
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 56,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    offset: 32,
                    shader_location: 4,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 5,
                    format: VertexFormat::Uint32,
                },
                VertexAttribute {
                    offset: 52,
                    shader_location: 6,
                    format: VertexFormat::Unorm8x4,
                },
            ],
        }
    }
}

/// CPU-side indexed 3D mesh data ready to upload into [`crate::Renderer3d`].
#[derive(Debug, Clone, PartialEq)]
pub struct MeshData3d {
    /// Interleaved 56-byte vertices.
    pub vertices: Vec<Vertex3d>,
    /// Counter-clockwise outward triangle list indices (`u32`).
    pub indices: Vec<u32>,
}

impl MeshData3d {
    /// Computes a tight conservative local-space bounding sphere `(center, radius)` enclosing all vertices.
    ///
    /// Evaluates min/max bounds and radius in `f64` (`DVec3`) so large finite coordinates
    /// (`> 1e19`) never overflow `f32` squared distance to `+Inf`.
    #[must_use]
    pub fn bounding_sphere(&self) -> ([f32; 3], f32) {
        compute_vertices_bounding_sphere_3d(&self.vertices)
    }
}

/// Evaluates a conservative `(center, radius)` local bounding sphere over `vertices` in `f64`,
/// skipping any non-finite vertex positions and clamping extreme spans cleanly to finite `f32`.
#[must_use]
pub fn compute_vertices_bounding_sphere_3d(vertices: &[Vertex3d]) -> ([f32; 3], f32) {
    if vertices.is_empty() {
        return ([0.0, 0.0, 0.0], 0.0);
    }
    let mut min_p = glam::DVec3::splat(f64::INFINITY);
    let mut max_p = glam::DVec3::splat(f64::NEG_INFINITY);
    let mut any_finite = false;
    for v in vertices {
        if v.position.iter().all(|c| c.is_finite()) {
            let p = glam::DVec3::new(
                f64::from(v.position[0]),
                f64::from(v.position[1]),
                f64::from(v.position[2]),
            );
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            any_finite = true;
        }
    }
    if !any_finite {
        return ([0.0, 0.0, 0.0], 0.0);
    }
    let center = min_p * 0.5 + max_p * 0.5;
    let mut radius_sq = 0.0_f64;
    for v in vertices {
        if v.position.iter().all(|c| c.is_finite()) {
            let p = glam::DVec3::new(
                f64::from(v.position[0]),
                f64::from(v.position[1]),
                f64::from(v.position[2]),
            );
            radius_sq = radius_sq.max((p - center).length_squared());
        }
    }
    let radius = radius_sq.sqrt().clamp(0.0, f64::from(f32::MAX));
    #[allow(clippy::cast_possible_truncation)]
    (
        [
            center.x.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
            center.y.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
            center.z.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32,
        ],
        radius as f32,
    )
}

/// Generates a smooth UV sphere centered at the origin with outward CCW triangles and exact tangents.
#[must_use]
pub fn generate_uv_sphere(radius: f32, segments: u32, rings: u32) -> MeshData3d {
    let segments = segments.clamp(6, 128);
    let rings = rings.clamp(4, 96);
    let r = if radius.is_finite() {
        radius.clamp(0.01, 1.0e12)
    } else {
        0.5
    };

    let stride = segments + 1;
    let mut vertices =
        Vec::with_capacity(usize::try_from((rings + 1).saturating_mul(stride)).unwrap_or(0));
    let mut indices = Vec::with_capacity(
        usize::try_from(rings.saturating_mul(segments).saturating_mul(6)).unwrap_or(0),
    );

    let seg_f = f64::from(segments);
    let ring_f = f64::from(rings);
    for ring in 0..=rings {
        let v = f64::from(ring) / ring_f;
        let phi = v * std::f64::consts::PI;
        let sin_phi = phi.sin();
        let cos_phi = phi.cos();
        for seg in 0..=segments {
            let u = f64::from(seg) / seg_f;
            let theta = u * std::f64::consts::TAU;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            let nx = crate::camera3d::f64_to_f32_camera_rel(sin_phi * cos_t);
            let ny = crate::camera3d::f64_to_f32_camera_rel(cos_phi);
            let nz = crate::camera3d::f64_to_f32_camera_rel(sin_phi * sin_t);
            // dP/dtheta = (-sin(theta), 0, cos(theta)) — unit length & strictly orthogonal to N!
            let tx = crate::camera3d::f64_to_f32_camera_rel(-sin_t);
            let tz = crate::camera3d::f64_to_f32_camera_rel(cos_t);
            vertices.push(Vertex3d {
                position: [nx * r, ny * r, nz * r],
                normal: [nx, ny, nz],
                uv: [
                    crate::camera3d::f64_to_f32_camera_rel(u),
                    crate::camera3d::f64_to_f32_camera_rel(v),
                ],
                tangent: [tx, 0.0, tz, 1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            });
        }
    }

    for ring in 0..rings {
        for seg in 0..segments {
            let a = ring * stride + seg;
            let b = (ring + 1) * stride + seg;
            let c = ring * stride + seg + 1;
            let d = (ring + 1) * stride + seg + 1;
            if ring > 0 {
                indices.extend_from_slice(&[a, c, b]);
            }
            if ring + 1 < rings {
                indices.extend_from_slice(&[c, d, b]);
            }
        }
    }

    MeshData3d { vertices, indices }
}

fn quad_tangent(corners: &[[f32; 3]; 4], normal: [f32; 3]) -> [f32; 4] {
    let n = Vec3::from_array(normal).normalize_or(Vec3::Y);
    let c0 = Vec3::from_array(corners[0]);
    let c1 = Vec3::from_array(corners[1]);
    let c3 = Vec3::from_array(corners[3]);
    let t = (c1 - c0).normalize_or(Vec3::X);
    let b_expected = (c0 - c3).normalize_or(Vec3::Z);
    let sign = if n.cross(t).dot(b_expected) >= 0.0 {
        1.0
    } else {
        -1.0
    };
    [t.x, t.y, t.z, sign]
}

/// Generates a hard-edged 24-vertex box centered at the origin with outward CCW faces and exact tangents.
#[must_use]
pub fn generate_box(half_extents: [f32; 3]) -> MeshData3d {
    let clean_ext = |v: f32| -> f32 {
        if v.is_finite() {
            v.clamp(0.01, 1.0e12)
        } else {
            0.5
        }
    };
    let hx = clean_ext(half_extents[0]);
    let hy = clean_ext(half_extents[1]);
    let hz = clean_ext(half_extents[2]);

    let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
        // +Z front
        (
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
            [0.0, 0.0, 1.0],
        ),
        // -Z back
        (
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
            [0.0, 0.0, -1.0],
        ),
        // +X right
        (
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
            [1.0, 0.0, 0.0],
        ),
        // -X left
        (
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
            [-1.0, 0.0, 0.0],
        ),
        // +Y top
        (
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
            [0.0, 1.0, 0.0],
        ),
        // -Y bottom
        (
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
            [0.0, -1.0, 0.0],
        ),
    ];

    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (face_idx, (corners, normal)) in faces.iter().enumerate() {
        let tangent = quad_tangent(corners, *normal);
        let base = u32::try_from(face_idx * 4).unwrap_or(0);
        for (corner, uv) in corners.iter().zip(uvs.iter()) {
            vertices.push(Vertex3d {
                position: *corner,
                normal: *normal,
                uv: *uv,
                tangent,
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    MeshData3d { vertices, indices }
}

/// Generates a horizontal XZ ground plane at `y = 0` facing `+Y` with outward CCW winding and tangents.
#[must_use]
pub fn generate_ground_plane(half_x: f32, half_z: f32) -> MeshData3d {
    let hx = if half_x.is_finite() {
        half_x.clamp(0.1, 1.0e6)
    } else {
        1.0
    };
    let hz = if half_z.is_finite() {
        half_z.clamp(0.1, 1.0e6)
    } else {
        1.0
    };
    let n = [0.0, 1.0, 0.0];
    let corners = [
        [-hx, 0.0, hz],
        [hx, 0.0, hz],
        [hx, 0.0, -hz],
        [-hx, 0.0, -hz],
    ];
    let tangent = quad_tangent(&corners, n);
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let vertices = corners
        .iter()
        .zip(uvs.iter())
        .map(|(&position, &uv)| Vertex3d {
            position,
            normal: n,
            uv,
            tangent,
            joints_packed: 0,
            weights: [255, 0, 0, 0],
        })
        .collect();
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData3d { vertices, indices }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_outward_ccw_and_orthonormal_tangents(mesh: &MeshData3d, label: &str) {
        assert!(!mesh.indices.is_empty());
        assert_eq!(mesh.indices.len() % 3, 0);
        for (vi, v) in mesh.vertices.iter().enumerate() {
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!(
                (n.length() - 1.0).abs() < 1e-4,
                "{label}[{vi}]: normal not unit length: {}",
                n.length()
            );
            assert!(
                (t.length() - 1.0).abs() < 1e-4,
                "{label}[{vi}]: tangent not unit length: {}",
                t.length()
            );
            assert!(
                n.dot(t).abs() < 1e-4,
                "{label}[{vi}]: tangent not orthogonal to normal (dot={})",
                n.dot(t)
            );
            assert!(
                (v.tangent[3].abs() - 1.0).abs() < 1e-5,
                "{label}[{vi}]: invalid tangent handedness {}",
                v.tangent[3]
            );
        }
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v0 = mesh.vertices[usize::try_from(tri[0]).unwrap()];
            let v1 = mesh.vertices[usize::try_from(tri[1]).unwrap()];
            let v2 = mesh.vertices[usize::try_from(tri[2]).unwrap()];
            let p0 = Vec3::from_array(v0.position);
            let p1 = Vec3::from_array(v1.position);
            let p2 = Vec3::from_array(v2.position);
            let face_n = (p1 - p0).cross(p2 - p0);
            let avg_n = (Vec3::from_array(v0.normal)
                + Vec3::from_array(v1.normal)
                + Vec3::from_array(v2.normal))
            .normalize();
            assert!(
                face_n.dot(avg_n) > 0.0,
                "{label}: triangle {:?} has inward winding (dot={})",
                tri,
                face_n.dot(avg_n)
            );
        }
    }

    #[test]
    fn all_procedural_meshes_have_outward_ccw_winding_and_orthonormal_tangents() {
        assert_outward_ccw_and_orthonormal_tangents(&generate_uv_sphere(1.0, 24, 16), "uv_sphere");
        assert_outward_ccw_and_orthonormal_tangents(&generate_box([1.0, 0.5, 0.75]), "box");
        assert_outward_ccw_and_orthonormal_tangents(
            &generate_ground_plane(6.0, 6.0),
            "ground_plane",
        );
    }
}
