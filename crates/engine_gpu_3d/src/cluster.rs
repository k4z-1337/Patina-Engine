//! Clustered Forward+ 3D froxel light culling (`8 x 4 x 8 = 256` view-space clusters).
//!
//! Each cluster holds a 32-bit occupancy bitmask covering up to [`MAX_POINT_LIGHTS_3D`] local
//! point lights, packed into `64 x vec4<u32>` (`1,024` bytes) so the exact same GPU layout
//! works as:
//! - `var<storage, read_write>` populated by [`CLUSTER_CULL_COMPUTE_WGSL`] on `Tier1WebGpuCore+`
//! - `var<uniform>` populated by [`assign_clusters_cpu`] on `Tier0WebGl2Compat`

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

use crate::{Camera3d, ProjectionMode3d};

/// Horizontal cluster grid subdivisions across the screen.
pub const CLUSTER_X: u32 = 8;
/// Vertical cluster grid subdivisions across the screen.
pub const CLUSTER_Y: u32 = 4;
/// Logarithmic view-depth cluster slices between `near` and `far`.
pub const CLUSTER_Z: u32 = 8;
/// Total view-space froxel clusters (`8 * 4 * 8 = 256`).
pub const CLUSTER_COUNT: u32 = CLUSTER_X * CLUSTER_Y * CLUSTER_Z;
/// Number of `vec4<u32>` elements storing all 256 cluster bitmasks (`64`).
pub const CLUSTER_PACKED_VEC4S: u32 = CLUSTER_COUNT / 4;
/// Maximum active local point lights tracked in each cluster's 32-bit mask.
pub const MAX_POINT_LIGHTS_3D: u32 = 32;

/// Single local point or spot light uploaded to GPU (`64` bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PointLightGpu3d {
    /// `xyz` = camera-relative position, `w` = light radius/range.
    pub rel_pos_radius: [f32; 4],
    /// `xyz` = linear RGB color, `w` = linear radiant intensity.
    pub color_intensity: [f32; 4],
    /// `xyz` = unit spotlight beam direction, `w` = `cos(outer_angle)` (or `-2.0` for point light).
    pub spot_dir_cos_outer: [f32; 4],
    /// `x` = `1.0 / max(cos_inner - cos_outer, 1e-4)` for spotlight (else `0.0`), `y` = `cos_inner`.
    pub spot_params: [f32; 4],
}

impl Default for PointLightGpu3d {
    fn default() -> Self {
        Self {
            rel_pos_radius: [0.0, 0.0, 0.0, 0.0],
            color_intensity: [0.0, 0.0, 0.0, 0.0],
            spot_dir_cos_outer: [0.0, -1.0, 0.0, -2.0],
            spot_params: [0.0, -2.0, 0.0, 0.0],
        }
    }
}

impl PointLightGpu3d {
    /// Packs an omnidirectional point light entry, sanitizing non-finite or negative parameters.
    #[must_use]
    pub fn point(rel_pos: [f32; 3], radius: f32, color: [f32; 3], intensity: f32) -> Self {
        let f_pos = |v: f32| if v.is_finite() { v } else { 0.0 };
        let f_col = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        let clean_r = if radius.is_finite() {
            radius.max(0.05)
        } else {
            0.05
        };
        let clean_i = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        Self {
            rel_pos_radius: [
                f_pos(rel_pos[0]),
                f_pos(rel_pos[1]),
                f_pos(rel_pos[2]),
                clean_r,
            ],
            color_intensity: [f_col(color[0]), f_col(color[1]), f_col(color[2]), clean_i],
            spot_dir_cos_outer: [0.0, -1.0, 0.0, -2.0],
            spot_params: [0.0, -2.0, 0.0, 0.0],
        }
    }

    /// Packs a directional cone spotlight entry with smooth Hermite inner/outer penumbra.
    #[must_use]
    pub fn spot(
        rel_pos: [f32; 3],
        direction: [f32; 3],
        range: f32,
        color: [f32; 3],
        intensity: f32,
        inner_angle_rad: f32,
        outer_angle_rad: f32,
    ) -> Self {
        let f_pos = |v: f32| if v.is_finite() { v } else { 0.0 };
        let f_col = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        let dir = if direction.iter().all(|c| c.is_finite()) {
            let dv = glam::DVec3::new(
                f64::from(direction[0]),
                f64::from(direction[1]),
                f64::from(direction[2]),
            );
            let len = dv.length();
            if len.is_finite() && len > 1e-12 {
                let dn = dv / len;
                #[allow(clippy::cast_possible_truncation)]
                Vec3::new(dn.x as f32, dn.y as f32, dn.z as f32)
            } else {
                Vec3::NEG_Y
            }
        } else {
            Vec3::NEG_Y
        };
        let outer = if outer_angle_rad.is_finite() {
            outer_angle_rad.clamp(0.02, 1.55)
        } else {
            0.5
        };
        let inner = if inner_angle_rad.is_finite() {
            inner_angle_rad.clamp(0.01, outer)
        } else {
            (outer * 0.5).max(0.01)
        };
        let clean_range = if range.is_finite() {
            range.max(0.05)
        } else {
            0.05
        };
        let clean_intensity = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            0.0
        };
        let cos_outer = outer.cos();
        let cos_inner = inner.cos();
        let inv_span = 1.0 / (cos_inner - cos_outer).max(1e-4);
        Self {
            rel_pos_radius: [
                f_pos(rel_pos[0]),
                f_pos(rel_pos[1]),
                f_pos(rel_pos[2]),
                clean_range,
            ],
            color_intensity: [
                f_col(color[0]),
                f_col(color[1]),
                f_col(color[2]),
                clean_intensity,
            ],
            spot_dir_cos_outer: [dir.x, dir.y, dir.z, cos_outer],
            spot_params: [inv_span, cos_inner, 0.0, 0.0],
        }
    }
}

/// Fixed-size GPU local light table (`32 * 64 = 2,048` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PointLightTable3d {
    /// Active light entries (`0..point_light_count` are live).
    pub items: [PointLightGpu3d; 32],
}

/// Packed 256-cluster occupancy bitmasks (`64 x vec4<u32> = 1,024` bytes).
///
/// Using `vec4<u32>` satisfies WGSL uniform array 16-byte stride requirements so the identical
/// buffer layout works as `var<uniform>` on Tier0 and `var<storage, read_write>` on Tier1+.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct ClusterMasks3d {
    /// 4 consecutive cluster `u32` light bitmasks per `vec4<u32>`.
    pub packed: [[u32; 4]; 64],
}

impl Default for ClusterMasks3d {
    fn default() -> Self {
        Self {
            packed: [[0; 4]; 64],
        }
    }
}

impl ClusterMasks3d {
    /// Reads the 32-bit light bitmask for `cluster_idx` (`0..256`).
    #[must_use]
    pub fn mask_at(&self, cluster_idx: u32) -> u32 {
        let word = usize::try_from(cluster_idx >> 2).unwrap_or(0);
        let lane = usize::try_from(cluster_idx & 3).unwrap_or(0);
        self.packed.get(word).map_or(0, |v| v[lane])
    }

    /// Writes the 32-bit light bitmask for `cluster_idx` (`0..256`).
    pub fn set_mask(&mut self, cluster_idx: u32, mask: u32) {
        if let Ok(word) = usize::try_from(cluster_idx >> 2)
            && let Some(slot) = self.packed.get_mut(word)
        {
            let lane = usize::try_from(cluster_idx & 3).unwrap_or(0);
            slot[lane] = mask;
        }
    }

    /// Counts how many clusters contain at least one assigned point light.
    #[must_use]
    pub fn non_empty_clusters(&self) -> u32 {
        let mut count = 0u32;
        for vec in &self.packed {
            for &mask in vec {
                if mask != 0 {
                    count += 1;
                }
            }
        }
        count
    }
}

/// Uniform parameters consumed by [`CLUSTER_CULL_COMPUTE_WGSL`] (96 bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ClusterCullUniform3d {
    /// Camera-relative right-handed view matrix.
    pub view: [[f32; 4]; 4],
    /// `x = near`, `y = far`, `z = tan_half_fov_x`, `w = tan_half_fov_y`.
    pub frustum: [f32; 4],
    /// `x = point_light_count`, `y = CLUSTER_X`, `z = CLUSTER_Y`, `w = CLUSTER_Z`.
    pub counts: [u32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<PointLightGpu3d>() == 64);
    assert!(std::mem::size_of::<PointLightTable3d>() == 2048);
    assert!(std::mem::size_of::<ClusterMasks3d>() == 1024);
    assert!(std::mem::size_of::<ClusterCullUniform3d>() == 96);
};

/// Computes the flat cluster index `0..256` from `(cx, cy, cz)` (clamping out-of-range coordinates).
#[must_use]
pub const fn cluster_index(cx: u32, cy: u32, cz: u32) -> u32 {
    let cx_c = if cx < CLUSTER_X { cx } else { CLUSTER_X - 1 };
    let cy_c = if cy < CLUSTER_Y { cy } else { CLUSTER_Y - 1 };
    let cz_c = if cz < CLUSTER_Z { cz } else { CLUSTER_Z - 1 };
    cz_c * (CLUSTER_X * CLUSTER_Y) + cy_c * CLUSTER_X + cx_c
}

/// Computes the exact view-space conservative AABB `(min, max)` for perspective cluster `(cx, cy, cz)`.
#[must_use]
pub fn cluster_view_aabb(
    cx: u32,
    cy: u32,
    cz: u32,
    near: f32,
    far: f32,
    tan_half_fov_x: f32,
    tan_half_fov_y: f32,
) -> (Vec3, Vec3) {
    cluster_view_aabb_with_mode(cx, cy, cz, 0, [near, far, tan_half_fov_x, tan_half_fov_y])
}

/// Computes the exact view/isometry-space conservative AABB `(min, max)` for cluster `(cx, cy, cz)`
/// across `mode_code` (`0 = Perspective`, `1 = Orthographic`, `2 = Oblique2p5d`).
#[must_use]
pub fn cluster_view_aabb_with_mode(
    cx: u32,
    cy: u32,
    cz: u32,
    mode_code: u32,
    frustum: [f32; 4],
) -> (Vec3, Vec3) {
    let [near, far, param_x, param_y] = frustum;
    let inv_x = 1.0 / f64::from(CLUSTER_X);
    let inv_y = 1.0 / f64::from(CLUSTER_Y);
    let inv_z = 1.0 / f64::from(CLUSTER_Z);

    let cx_f = f64::from(cx.min(CLUSTER_X - 1));
    let cy_f = f64::from(cy.min(CLUSTER_Y - 1));
    let cz_f = f64::from(cz.min(CLUSTER_Z - 1));

    let ndc_x0 = 2.0 * (cx_f * inv_x) - 1.0;
    let ndc_x1 = 2.0 * ((cx_f + 1.0) * inv_x) - 1.0;
    // Screen Y runs top-to-bottom (`v = 0` top -> `ndc_y = +1`, `v = 1` bottom -> `ndc_y = -1`).
    let ndc_y_top = 1.0 - 2.0 * (cy_f * inv_y);
    let ndc_y_bot = 1.0 - 2.0 * ((cy_f + 1.0) * inv_y);

    let near_f64 = if near.is_finite() && near > 1e-6 {
        f64::from(near)
    } else {
        1e-3
    };
    let far_f64 = if far.is_finite() && f64::from(far) > near_f64 {
        f64::from(far)
    } else {
        near_f64 + 1e-3
    };
    let px = if param_x.is_finite() {
        f64::from(param_x).abs()
    } else {
        0.0
    };
    let py = if param_y.is_finite() {
        f64::from(param_y).abs()
    } else {
        0.0
    };
    let clamp_f32 = |v: f64| -> f32 {
        if !v.is_finite() {
            return 0.0;
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
        }
    };

    if mode_code == 0 {
        let log_ratio = far_f64.ln() - near_f64.ln();
        let z_near = near_f64 * ((cz_f * inv_z) * log_ratio).exp();
        let z_far = near_f64 * (((cz_f + 1.0) * inv_z) * log_ratio).exp();

        let x_near_0 = ndc_x0 * px * z_near;
        let x_near_1 = ndc_x1 * px * z_near;
        let x_far_0 = ndc_x0 * px * z_far;
        let x_far_1 = ndc_x1 * px * z_far;

        let y_near_bot = ndc_y_bot * py * z_near;
        let y_near_top = ndc_y_top * py * z_near;
        let y_far_bot = ndc_y_bot * py * z_far;
        let y_far_top = ndc_y_top * py * z_far;

        let a = Vec3::new(
            clamp_f32(x_near_0.min(x_far_0)),
            clamp_f32(y_near_bot.min(y_far_bot)),
            clamp_f32(-z_far),
        );
        let b = Vec3::new(
            clamp_f32(x_near_1.max(x_far_1)),
            clamp_f32(y_near_top.max(y_far_top)),
            clamp_f32(-z_near),
        );
        (a.min(b), a.max(b))
    } else if mode_code == 1 {
        let log_ratio = far_f64.ln() - near_f64.ln();
        let z_near = near_f64 * ((cz_f * inv_z) * log_ratio).exp();
        let z_far = near_f64 * (((cz_f + 1.0) * inv_z) * log_ratio).exp();
        let a = Vec3::new(
            clamp_f32(ndc_x0 * px),
            clamp_f32(ndc_y_bot * py),
            clamp_f32(-z_far),
        );
        let b = Vec3::new(
            clamp_f32(ndc_x1 * px),
            clamp_f32(ndc_y_top * py),
            clamp_f32(-z_near),
        );
        (a.min(b), a.max(b))
    } else {
        let z_near = far_f64 * (cz_f * inv_z);
        let z_far = far_f64 * ((cz_f + 1.0) * inv_z);
        let a = Vec3::new(
            clamp_f32(ndc_x0 * px),
            clamp_f32(ndc_y_bot * py),
            clamp_f32(-z_far),
        );
        let b = Vec3::new(
            clamp_f32(ndc_x1 * px),
            clamp_f32(ndc_y_top * py),
            clamp_f32(-z_near),
        );
        (a.min(b), a.max(b))
    }
}

/// Pure-Rust CPU cluster assignment matching [`CLUSTER_CULL_COMPUTE_WGSL`] algebraically for perspective cameras.
///
/// Used directly on `Tier0WebGl2Compat` (where compute/storage are unavailable) and as the
/// golden reference for GPU compute cluster verification on `Tier1+`.
#[must_use]
pub fn assign_clusters_cpu(
    view: Mat4,
    near: f32,
    far: f32,
    tan_half_fov_x: f32,
    tan_half_fov_y: f32,
    lights: &[PointLightGpu3d],
) -> ClusterMasks3d {
    assign_clusters_cpu_raw(view, [near, far, tan_half_fov_x, tan_half_fov_y], 0, lights)
}

/// Pure-Rust CPU cluster assignment matching [`CLUSTER_CULL_COMPUTE_WGSL`] algebraically across all
/// [`ProjectionMode3d`] variants (`Perspective`, `Orthographic`, and `Oblique2p5d`).
#[must_use]
pub fn assign_clusters_cpu_with_projection(
    camera: &Camera3d,
    aspect: f32,
    mode: ProjectionMode3d,
    lights: &[PointLightGpu3d],
) -> ClusterMasks3d {
    let (cull_view, frustum, mode_code) = camera.cluster_cull_inputs_with_projection(aspect, mode);
    assign_clusters_cpu_raw(cull_view, frustum, mode_code, lights)
}

fn assign_clusters_cpu_raw(
    view: Mat4,
    frustum: [f32; 4],
    mode_code: u32,
    lights: &[PointLightGpu3d],
) -> ClusterMasks3d {
    let [near, far, param_x, param_y] = frustum;
    let mut out = ClusterMasks3d::default();
    let depth_valid = if mode_code >= 2 {
        near.is_finite() && far.is_finite() && far > 0.0
    } else {
        near.is_finite() && far.is_finite() && near > 0.0 && far > near
    };
    if !view.is_finite()
        || !depth_valid
        || !param_x.is_finite()
        || !param_y.is_finite()
        || param_x <= 0.0
        || param_y <= 0.0
    {
        return out;
    }
    let active = lights
        .len()
        .min(usize::try_from(MAX_POINT_LIGHTS_3D).unwrap_or(32));

    let mut view_spheres = Vec::with_capacity(active);
    for light in &lights[..active] {
        let rel = Vec3::new(
            light.rel_pos_radius[0],
            light.rel_pos_radius[1],
            light.rel_pos_radius[2],
        );
        let raw_r = light.rel_pos_radius[3];
        if !rel.is_finite() || !raw_r.is_finite() || raw_r <= 0.0 {
            view_spheres.push((Vec3::ZERO, 0.0));
            continue;
        }
        let radius = raw_r.max(0.0);
        let view_pos = (view * Vec4::new(rel.x, rel.y, rel.z, 1.0)).truncate();
        if !view_pos.is_finite() {
            view_spheres.push((Vec3::ZERO, 0.0));
            continue;
        }
        view_spheres.push((view_pos, radius));
    }

    for cz in 0..CLUSTER_Z {
        for cy in 0..CLUSTER_Y {
            for cx in 0..CLUSTER_X {
                let (aabb_min, aabb_max) =
                    cluster_view_aabb_with_mode(cx, cy, cz, mode_code, frustum);
                if !aabb_min.is_finite() || !aabb_max.is_finite() || !aabb_min.cmple(aabb_max).all()
                {
                    continue;
                }
                let mut mask = 0u32;
                for (i, &(center, radius)) in view_spheres.iter().enumerate() {
                    if radius <= 0.0 || !center.is_finite() {
                        continue;
                    }
                    let closest = center.clamp(aabb_min, aabb_max);
                    let dx = f64::from(center.x) - f64::from(closest.x);
                    let dy = f64::from(center.y) - f64::from(closest.y);
                    let dz = f64::from(center.z) - f64::from(closest.z);
                    let r_d = f64::from(radius);
                    if dx * dx + dy * dy + dz * dz <= r_d * r_d {
                        let bit = u32::try_from(i).unwrap_or(0);
                        mask |= 1u32 << bit;
                    }
                }
                out.set_mask(cluster_index(cx, cy, cz), mask);
            }
        }
    }
    out
}

/// WGSL `@compute @workgroup_size(64)` froxel light culler for `Tier1WebGpuCore+`.
///
/// Dispatched as `dispatch(1, 1, 1)` (64 invocations); lane `tid` computes the 4 cluster masks
/// for `cluster_idx = tid * 4 + 0..4` with zero atomics or race conditions.
pub const CLUSTER_CULL_COMPUTE_WGSL: &str = r#"
struct ClusterCullUniform3d {
    view: mat4x4<f32>,
    frustum: vec4<f32>,
    counts: vec4<u32>,
};

struct PointLightGpu3d {
    rel_pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    spot_dir_cos_outer: vec4<f32>,
    spot_params: vec4<f32>,
};

struct PointLightTable3d {
    items: array<PointLightGpu3d, 32>,
};

struct ClusterMasks3d {
    packed: array<vec4<u32>, 64>,
};

@group(0) @binding(0) var<uniform> cull_params: ClusterCullUniform3d;
@group(0) @binding(1) var<uniform> light_table: PointLightTable3d;
@group(0) @binding(2) var<storage, read_write> out_clusters: ClusterMasks3d;

fn cull_single_cluster(cluster_idx: u32) -> u32 {
    let grid_x = cull_params.counts.y;
    let grid_y = cull_params.counts.z;
    let grid_z = cull_params.counts.w;
    let plane_count = grid_x * grid_y;

    let cz = cluster_idx / plane_count;
    let rem = cluster_idx - cz * plane_count;
    let cy = rem / grid_x;
    let cx = rem - cy * grid_x;

    let proj_mode = cull_params.counts.x >> 16u;
    let light_count = min(cull_params.counts.x & 0xFFFFu, 32u);

    let near_p = cull_params.frustum.x;
    let far_p = cull_params.frustum.y;
    let param_x = cull_params.frustum.z;
    let param_y = cull_params.frustum.w;

    let inv_x = 1.0 / f32(grid_x);
    let inv_y = 1.0 / f32(grid_y);
    let inv_z = 1.0 / f32(grid_z);

    let ndc_x0 = 2.0 * (f32(cx) * inv_x) - 1.0;
    let ndc_x1 = 2.0 * (f32(cx + 1u) * inv_x) - 1.0;
    let ndc_y_top = 1.0 - 2.0 * (f32(cy) * inv_y);
    let ndc_y_bot = 1.0 - 2.0 * (f32(cy + 1u) * inv_y);

    var aabb_min: vec3<f32>;
    var aabb_max: vec3<f32>;
    if (proj_mode == 0u) {
        let ratio = far_p / max(near_p, 1e-4);
        let z_near = near_p * pow(ratio, f32(cz) * inv_z);
        let z_far = near_p * pow(ratio, f32(cz + 1u) * inv_z);

        let x_near_0 = ndc_x0 * param_x * z_near;
        let x_near_1 = ndc_x1 * param_x * z_near;
        let x_far_0 = ndc_x0 * param_x * z_far;
        let x_far_1 = ndc_x1 * param_x * z_far;

        let y_near_bot = ndc_y_bot * param_y * z_near;
        let y_near_top = ndc_y_top * param_y * z_near;
        let y_far_bot = ndc_y_bot * param_y * z_far;
        let y_far_top = ndc_y_top * param_y * z_far;

        aabb_min = vec3<f32>(min(x_near_0, x_far_0), min(y_near_bot, y_far_bot), -z_far);
        aabb_max = vec3<f32>(max(x_near_1, x_far_1), max(y_near_top, y_far_top), -z_near);
    } else if (proj_mode == 1u) {
        let ratio = far_p / max(near_p, 1e-4);
        let z_near = near_p * pow(ratio, f32(cz) * inv_z);
        let z_far = near_p * pow(ratio, f32(cz + 1u) * inv_z);
        aabb_min = vec3<f32>(ndc_x0 * param_x, ndc_y_bot * param_y, -z_far);
        aabb_max = vec3<f32>(ndc_x1 * param_x, ndc_y_top * param_y, -z_near);
    } else {
        let z_near = far_p * (f32(cz) * inv_z);
        let z_far = far_p * (f32(cz + 1u) * inv_z);
        aabb_min = vec3<f32>(ndc_x0 * param_x, ndc_y_bot * param_y, -z_far);
        aabb_max = vec3<f32>(ndc_x1 * param_x, ndc_y_top * param_y, -z_near);
    }

    var mask: u32 = 0u;
    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        let lp = light_table.items[i].rel_pos_radius;
        let radius = max(lp.w, 0.0);
        let radius_sq = radius * radius;
        if (radius_sq > 0.0) {
            let center = (cull_params.view * vec4<f32>(lp.xyz, 1.0)).xyz;
            let closest = clamp(center, aabb_min, aabb_max);
            let delta = center - closest;
            if (dot(delta, delta) <= radius_sq) {
                mask = mask | (1u << i);
            }
        }
    }
    return mask;
}

@compute @workgroup_size(64, 1, 1)
fn cs_cluster_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= 64u) {
        return;
    }
    let base = tid * 4u;
    let m0 = cull_single_cluster(base + 0u);
    let m1 = cull_single_cluster(base + 1u);
    let m2 = cull_single_cluster(base + 2u);
    let m3 = cull_single_cluster(base + 3u);
    out_clusters.packed[tid] = vec4<u32>(m0, m1, m2, m3);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera3d::Camera3d;

    #[test]
    fn cpu_cluster_assignment_separates_left_and_right_local_lights() {
        let cam = Camera3d::default();
        let view = cam.view_matrix_camera_relative();
        let (tan_x, tan_y) = cam.frustum_tangents(16.0 / 9.0);
        let (near, far) = cam.safe_clip_planes();

        let left_rel = cam.relative_position([-2.2, 1.0, 0.0]);
        let right_rel = cam.relative_position([2.2, 1.0, 0.0]);
        let lights = [
            PointLightGpu3d::point(
                [left_rel.x, left_rel.y, left_rel.z],
                1.4,
                [1.0, 0.4, 0.2],
                4.0,
            ),
            PointLightGpu3d::point(
                [right_rel.x, right_rel.y, right_rel.z],
                1.4,
                [0.2, 0.8, 1.0],
                4.0,
            ),
        ];

        let masks = assign_clusters_cpu(view, near, far, tan_x, tan_y, &lights);
        let mut left_only = 0u32;
        let mut right_only = 0u32;
        let mut empty = 0u32;
        for idx in 0..CLUSTER_COUNT {
            match masks.mask_at(idx) {
                0 => empty += 1,
                1 => left_only += 1,
                2 => right_only += 1,
                _ => {}
            }
        }
        assert!(
            left_only > 0,
            "expected clusters assigned exclusively to left light"
        );
        assert!(
            right_only > 0,
            "expected clusters assigned exclusively to right light"
        );
        assert!(
            empty > 100,
            "expected most distant clusters to remain culled empty, got {empty}"
        );
    }
}
