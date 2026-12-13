//! Dual-tier GPU compute + CPU fallback frustum and Hierarchical-Z (Hi-Z) occlusion culling
//! for `engine_gpu_3d`.
//!
//! - On `Tier1WebGpuCore+` (with `has_compute && has_storage_buffers && has_indirect_draw`):
//!   - Optionally renders a lightweight `64x64` opaque linear-depth prepass and dispatches
//!     [`HIZ_BUILD_COMPUTE_WGSL`] across 7 mip levels (`64x64 -> 1x1`, `5,461` `f32` max-depth
//!     texels) into a flat GPU storage pyramid.
//!   - Dispatches [`FRUSTUM_CULL_COMPUTE_WGSL`] (`@compute @workgroup_size(64)`) to perform
//!     6-plane frustum culling plus optional conservative Hi-Z occlusion culling and write
//!     [`IndirectBatch3d`] (`128 x DrawIndexedIndirectArgs`: 64 Forward+ + 64 CelOutline)
//!     directly into a GPU `STORAGE | INDIRECT` buffer consumed by `draw_indexed_indirect`.
//! - On `Tier0WebGl2Compat`: executes the bit-exact CPU reference [`cull_objects_cpu`] (and
//!   [`cull_objects_with_hiz_cpu`] when supplied a [`HiZPyramid3d`]) without indirect draw calls.

use bytemuck::{Pod, Zeroable};
use engine_gpu::DrawIndexedIndirectArgs;
use glam::{Mat4, Vec3, Vec4};

/// Maximum cullable draw items matching [`crate::MAX_OBJECTS_3D`].
pub const MAX_CULL_OBJECTS_3D: u32 = 64;

/// Square base dimension (level 0) of the Hi-Z occlusion depth pyramid in texels (`64x64`).
pub const HIZ_BASE_DIM: u32 = 64;

/// Number of mip levels in the `64x64 -> 1x1` Hi-Z depth pyramid (`64, 32, 16, 8, 4, 2, 1`).
pub const HIZ_LEVEL_COUNT: u32 = 7;

/// Total `f32` texels across all 7 mip levels (`4096 + 1024 + 256 + 64 + 16 + 4 + 1`).
pub const HIZ_TOTAL_TEXELS: u32 = 5461;

/// Byte size (`u64`) of the flat GPU Hi-Z storage buffer (`5,461 * 4 = 21,844` bytes).
pub const HIZ_BUFFER_SIZE_BYTES: u64 = (HIZ_TOTAL_TEXELS as u64) * 4;

/// Starting element offset for each Hi-Z pyramid mip level `0..7`.
pub const HIZ_LEVEL_OFFSETS: [u32; 7] = [0, 4096, 5120, 5376, 5440, 5456, 5460];

/// Square texel dimension for each Hi-Z pyramid mip level `0..7`.
pub const HIZ_LEVEL_DIMS: [u32; 7] = [64, 32, 16, 8, 4, 2, 1];

/// Default conservative normalized linear depth bias (`0.002` of `far`) preventing self-occlusion.
pub const DEFAULT_HIZ_DEPTH_BIAS: f32 = 0.002;

/// Six inward-facing unit camera frustum planes extracted from a `[0, 1]` Z `view_proj` matrix.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct FrustumPlanes3d {
    /// Normalized planes `[nx, ny, nz, d]` where `dot(n, p) + d >= 0` is inside the frustum.
    pub planes: [[f32; 4]; 6],
}

impl FrustumPlanes3d {
    /// Extracts normalized Gribb-Hartmann frustum planes from a camera-relative `proj * view`
    /// matrix using WebGPU `[0, 1]` clip-space depth.
    #[must_use]
    pub fn from_view_proj(vp: Mat4) -> Self {
        let to_dvec4 = |v: Vec4| -> glam::DVec4 {
            glam::DVec4::new(
                f64::from(v.x),
                f64::from(v.y),
                f64::from(v.z),
                f64::from(v.w),
            )
        };
        let r0 = to_dvec4(vp.row(0));
        let r1 = to_dvec4(vp.row(1));
        let r2 = to_dvec4(vp.row(2));
        let r3 = to_dvec4(vp.row(3));

        let raw = [
            r3 + r0, // Left:   x + w >= 0
            r3 - r0, // Right:  w - x >= 0
            r3 + r1, // Bottom: y + w >= 0
            r3 - r1, // Top:    w - y >= 0
            r2,      // Near:   z >= 0 (WebGPU [0, 1] depth)
            r3 - r2, // Far:    w - z >= 0
        ];
        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };
        let mut planes = [[0.0f32; 4]; 6];
        for (dst, p) in planes.iter_mut().zip(raw.iter()) {
            let n_len = glam::DVec3::new(p.x, p.y, p.z).length();
            *dst = if p.is_finite() && n_len.is_finite() && n_len > 1e-12 {
                let norm = *p / n_len;
                [
                    clamp_f32(norm.x),
                    clamp_f32(norm.y),
                    clamp_f32(norm.z),
                    clamp_f32(norm.w),
                ]
            } else {
                [0.0, 1.0, 0.0, 0.0]
            };
        }
        Self { planes }
    }

    /// Tests whether a camera-relative bounding sphere `(center, radius)` intersects this frustum.
    #[must_use]
    pub fn sphere_visible(&self, center: [f32; 3], radius: f32) -> bool {
        if !radius.is_finite() || !center.iter().all(|v| v.is_finite()) {
            return false;
        }
        let r = f64::from(radius.max(0.0));
        let cx = f64::from(center[0]);
        let cy = f64::from(center[1]);
        let cz = f64::from(center[2]);
        for p in &self.planes {
            let signed_dist = f64::from(p[0]) * cx
                + f64::from(p[1]) * cy
                + f64::from(p[2]) * cz
                + f64::from(p[3]);
            if !signed_dist.is_finite() || signed_dist < -r {
                return false;
            }
        }
        true
    }
}

/// Per-frame frustum + optional Hi-Z occlusion culling uniform (`192` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FrustumCullUniform3d {
    /// Six normalized frustum planes (`[nx, ny, nz, d]`).
    pub planes: [[f32; 4]; 6],
    /// Camera-relative right-handed view matrix (column-major).
    pub view: [[f32; 4]; 4],
    /// Perspective projection & clip parameters `[P00, P11, near, far]`.
    pub proj_params: [f32; 4],
    /// Number of active submitted items (`<= 64`).
    pub item_count: u32,
    /// `1` when conservative Hi-Z occlusion culling is enabled, `0` for frustum-only.
    pub hiz_enabled: u32,
    /// Conservative normalized linear depth bias (`0.002` default) preventing self-occlusion.
    pub hiz_bias: f32,
    /// Explicit alignment padding.
    pub _pad0: u32,
}

/// Per-mip Hi-Z pyramid construction uniform (`32` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct HiZBuildUniform3d {
    /// Source mip square dimension in texels (`64` down to `2`).
    pub src_dim: u32,
    /// Destination mip square dimension in texels (`64` down to `1`).
    pub dst_dim: u32,
    /// Starting element offset of the source mip in `hiz_pyramid`.
    pub src_offset: u32,
    /// Starting element offset of the destination mip in `hiz_pyramid`.
    pub dst_offset: u32,
    /// `1` for base mip 0 extraction from `prepass_tex`, `0` for 2x2 max downsampling.
    pub is_base_level: u32,
    /// Explicit alignment padding.
    pub _pad0: u32,
    /// Explicit alignment padding.
    pub _pad1: u32,
    /// Explicit alignment padding.
    pub _pad2: u32,
}

/// Per-object bounding sphere and indirect draw metadata (`32` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CullObjectGpu3d {
    /// `xyz` = camera-relative bounding sphere center, `w` = conservative world-space radius.
    pub sphere_center_radius: [f32; 4],
    /// Mesh triangle index count for `DrawIndexedIndirectArgs::index_count`.
    pub index_count: u32,
    /// `1` if this object also draws in `CelOutline3dFeature`, `0` otherwise.
    pub has_outline: u32,
    /// Explicit alignment padding.
    pub _pad0: u32,
    /// Explicit alignment padding.
    pub _pad1: u32,
}

/// Fixed-capacity object cull metadata table (`64 * 32 = 2,048` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CullObjectTable3d {
    /// Per-draw object bounding spheres and index counts.
    pub items: [CullObjectGpu3d; 64],
}

impl Default for CullObjectTable3d {
    fn default() -> Self {
        Self {
            items: [CullObjectGpu3d::default(); 64],
        }
    }
}

/// Output indirect draw arguments written by GPU `@compute` frustum culling (or CPU fallback).
///
/// Layout: `forward[0..64]` at byte offsets `0..1280` (20 bytes each), followed by
/// `outline[0..64]` at byte offsets `1280..2560` (`2,560` bytes total).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct IndirectBatch3d {
    /// Forward+ opaque indirect draw arguments (1 slot per object `0..64`).
    pub forward: [DrawIndexedIndirectArgs; 64],
    /// Cel inverted-hull outline indirect draw arguments (1 slot per object `0..64`).
    pub outline: [DrawIndexedIndirectArgs; 64],
}

impl Default for IndirectBatch3d {
    fn default() -> Self {
        Self {
            forward: [DrawIndexedIndirectArgs::default(); 64],
            outline: [DrawIndexedIndirectArgs::default(); 64],
        }
    }
}

impl IndirectBatch3d {
    /// Byte offset (`u64`) of Forward+ indirect draw slot `item_index` (`item_index * 20`).
    #[must_use]
    pub const fn forward_offset_bytes(item_index: u32) -> u64 {
        (item_index as u64) * 20
    }

    /// Byte offset (`u64`) of CelOutline indirect draw slot `item_index` (`(64 + item_index) * 20`).
    #[must_use]
    pub const fn outline_offset_bytes(item_index: u32) -> u64 {
        ((MAX_CULL_OBJECTS_3D as u64) + (item_index as u64)) * 20
    }

    /// Counts how many items in `0..active_count` survived frustum culling (`instance_count > 0`).
    #[must_use]
    pub fn visible_forward_count(&self, active_count: usize) -> u32 {
        let cap = active_count.min(self.forward.len());
        u32::try_from(
            self.forward[..cap]
                .iter()
                .filter(|args| args.instance_count > 0)
                .count(),
        )
        .unwrap_or(0)
    }
}

const _: () = {
    assert!(std::mem::size_of::<FrustumCullUniform3d>() == 192);
    assert!(std::mem::size_of::<HiZBuildUniform3d>() == 32);
    assert!(std::mem::size_of::<CullObjectGpu3d>() == 32);
    assert!(std::mem::size_of::<CullObjectTable3d>() == 2048);
    assert!(std::mem::size_of::<IndirectBatch3d>() == 2560);
};

#[inline]
fn uv_to_hiz_coord(uv: f32, dim: u32) -> u32 {
    let clamped = uv.clamp(0.0, 1.0);
    let dim_f = f32::from(u16::try_from(dim.min(HIZ_BASE_DIM)).unwrap_or(1));
    let scaled = (clamped * dim_f).floor();
    // Proof of bound: clamped in [0.0, 1.0] and dim_f in [1.0, 64.0], so scaled is an
    // exact integer in [0.0, 64.0], strictly within u32 range without sign loss or truncation.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = scaled as u32;
    idx.min(dim.saturating_sub(1))
}

/// CPU mirror of the 7-level `64x64 -> 1x1` Hierarchical-Z max-depth pyramid (`5,461` `f32`s).
///
/// Each texel stores the conservative maximum normalized linear view depth (`z_view / far`,
/// clamped to `[0.0, 1.0]`, where `1.0` represents sky / unoccluded far plane).
#[derive(Debug, Clone, PartialEq)]
pub struct HiZPyramid3d {
    /// Flat pyramid texel array matching `HIZ_LEVEL_OFFSETS` (`len == 5461`).
    pub data: Vec<f32>,
}

impl Default for HiZPyramid3d {
    fn default() -> Self {
        Self {
            data: vec![1.0; usize::try_from(HIZ_TOTAL_TEXELS).unwrap_or(5461)],
        }
    }
}

impl HiZPyramid3d {
    /// Builds a 7-level max-depth Hi-Z pyramid from a `64x64` `Rgba8Unorm` linear-depth prepass
    /// image (matching `SSAO_PREPASS_WGSL`, where `B` = high byte and `A` = low byte of `d_norm`).
    ///
    /// Returns `Err` if `rgba8.len() != 64 * 64 * 4`.
    pub fn build_from_packed_depth_64x64(rgba8: &[u8]) -> Result<Self, &'static str> {
        let base_texels = usize::try_from(HIZ_BASE_DIM * HIZ_BASE_DIM).unwrap_or(4096);
        let expected_bytes = base_texels.saturating_mul(4);
        if rgba8.len() != expected_bytes {
            return Err("Hi-Z base prepass must be exactly 64x64 RGBA8 (16,384 bytes)");
        }
        let mut level0 = vec![1.0f32; base_texels];
        for (dst, px) in level0.iter_mut().zip(rgba8.as_chunks::<4>().0.iter()) {
            let d_hi = f32::from(px[2]) / 255.0;
            let d_lo = f32::from(px[3]) / 255.0;
            *dst = (d_hi + d_lo / 255.0).min(1.0);
        }
        Self::build_from_base_depths(&level0)
    }

    /// Builds a 7-level conservative max-depth Hi-Z pyramid from `64x64` normalized linear depths.
    ///
    /// Returns `Err` if `level0.len() != 4096`.
    pub fn build_from_base_depths(level0: &[f32]) -> Result<Self, &'static str> {
        let base_texels = usize::try_from(HIZ_BASE_DIM * HIZ_BASE_DIM).unwrap_or(4096);
        if level0.len() != base_texels {
            return Err("Hi-Z level 0 must contain exactly 64x64 = 4,096 depth values");
        }
        let total = usize::try_from(HIZ_TOTAL_TEXELS).unwrap_or(5461);
        let mut data = vec![1.0f32; total];
        for (dst, &src) in data[..base_texels].iter_mut().zip(level0.iter()) {
            *dst = if src.is_finite() {
                src.clamp(0.0, 1.0)
            } else {
                1.0
            };
        }

        for level in 1..usize::try_from(HIZ_LEVEL_COUNT).unwrap_or(7) {
            let src_dim = usize::try_from(HIZ_LEVEL_DIMS[level - 1]).unwrap_or(1);
            let dst_dim = usize::try_from(HIZ_LEVEL_DIMS[level]).unwrap_or(1);
            let src_off = usize::try_from(HIZ_LEVEL_OFFSETS[level - 1]).unwrap_or(0);
            let dst_off = usize::try_from(HIZ_LEVEL_OFFSETS[level]).unwrap_or(0);
            for y in 0..dst_dim {
                let sy = y * 2;
                let sy1 = (sy + 1).min(src_dim - 1);
                for x in 0..dst_dim {
                    let sx = x * 2;
                    let sx1 = (sx + 1).min(src_dim - 1);
                    let d00 = data[src_off + sy * src_dim + sx];
                    let d10 = data[src_off + sy * src_dim + sx1];
                    let d01 = data[src_off + sy1 * src_dim + sx];
                    let d11 = data[src_off + sy1 * src_dim + sx1];
                    data[dst_off + y * dst_dim + x] = d00.max(d10).max(d01.max(d11));
                }
            }
        }
        Ok(Self { data })
    }

    /// Reads the stored conservative maximum normalized depth at `(mip, x, y)`.
    #[must_use]
    pub fn sample(&self, mip: u32, x: u32, y: u32) -> f32 {
        let m = usize::try_from(mip.min(HIZ_LEVEL_COUNT - 1)).unwrap_or(0);
        let dim = HIZ_LEVEL_DIMS[m];
        let cx = x.min(dim - 1);
        let cy = y.min(dim - 1);
        let idx = usize::try_from(HIZ_LEVEL_OFFSETS[m] + cy * dim + cx).unwrap_or(0);
        let raw = self.data.get(idx).copied().unwrap_or(1.0);
        if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Tests whether a camera-relative bounding sphere `(center_rel, radius)` is conservatively
    /// occluded by this `64x64` max-depth Hi-Z pyramid.
    ///
    /// Matches the Hi-Z test inside [`FRUSTUM_CULL_COMPUTE_WGSL`] identically.
    #[must_use]
    pub fn sphere_occluded(
        &self,
        center_rel: [f32; 3],
        radius: f32,
        view: Mat4,
        proj_params: [f32; 4],
        hiz_bias: f32,
    ) -> bool {
        if !center_rel.iter().all(|c| c.is_finite())
            || !radius.is_finite()
            || !proj_params.iter().all(|p| p.is_finite())
        {
            return false;
        }
        let r = f64::from(radius.max(0.0));
        let view_c = view.transform_point3(Vec3::from_array(center_rel));
        if !view_c.is_finite() {
            return false;
        }
        let cz = f64::from(-view_c.z);
        let near = f64::from(proj_params[2].max(0.01));
        let far = f64::from(proj_params[3]).max(near + 0.5);
        let z_near = cz - r;
        if z_near <= near * 1.15 {
            return false;
        }

        let p00 = f64::from(proj_params[0]);
        let p11 = f64::from(proj_params[1]);
        if p00 <= 0.0 || p11 <= 0.0 {
            return false;
        }

        let cx = f64::from(view_c.x);
        let len_xz_sq = cx * cx + cz * cz;
        let t_x = (len_xz_sq - r * r).max(1e-12).sqrt();
        let d_left = cz * t_x + r * cx;
        let d_right = cz * t_x - r * cx;
        let ndc_min_x = if d_left > 1e-6 && d_left.is_finite() {
            let v = ((cx * t_x - r * cz) / d_left) * p00;
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                -1.0
            }
        } else {
            -1.0
        };
        let ndc_max_x = if d_right > 1e-6 && d_right.is_finite() {
            let v = ((cx * t_x + r * cz) / d_right) * p00;
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };

        let cy = f64::from(view_c.y);
        let len_yz_sq = cy * cy + cz * cz;
        let t_y = (len_yz_sq - r * r).max(1e-12).sqrt();
        let d_bot = cz * t_y + r * cy;
        let d_top = cz * t_y - r * cy;
        let ndc_min_y = if d_bot > 1e-6 && d_bot.is_finite() {
            let v = ((cy * t_y - r * cz) / d_bot) * p11;
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                -1.0
            }
        } else {
            -1.0
        };
        let ndc_max_y = if d_top > 1e-6 && d_top.is_finite() {
            let v = ((cy * t_y + r * cz) / d_top) * p11;
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };

        let half_texel = 0.5 / 64.0_f64;
        #[allow(clippy::cast_possible_truncation)]
        let u_min = (ndc_min_x * 0.5 + 0.5 - half_texel).clamp(0.0, 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let u_max = (ndc_max_x * 0.5 + 0.5 + half_texel).clamp(0.0, 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let v_min = (0.5 - ndc_max_y * 0.5 - half_texel).clamp(0.0, 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let v_max = (0.5 - ndc_min_y * 0.5 + half_texel).clamp(0.0, 1.0) as f32;

        let mut chosen_mip = HIZ_LEVEL_COUNT - 1;
        let mut x0 = 0u32;
        let mut x1 = 0u32;
        let mut y0 = 0u32;
        let mut y1 = 0u32;
        for m in 0..HIZ_LEVEL_COUNT {
            let dim = HIZ_BASE_DIM >> m;
            x0 = uv_to_hiz_coord(u_min, dim);
            x1 = uv_to_hiz_coord(u_max, dim);
            y0 = uv_to_hiz_coord(v_min, dim);
            y1 = uv_to_hiz_coord(v_max, dim);
            chosen_mip = m;
            if x1.saturating_sub(x0) <= 1 && y1.saturating_sub(y0) <= 1 {
                break;
            }
        }

        let d00 = self.sample(chosen_mip, x0, y0);
        let d10 = self.sample(chosen_mip, x1, y0);
        let d01 = self.sample(chosen_mip, x0, y1);
        let d11 = self.sample(chosen_mip, x1, y1);
        let max_hiz = f64::from(d00.max(d10).max(d01.max(d11)));
        let sphere_near_norm = z_near / far;
        let bias = if hiz_bias.is_finite() {
            f64::from(hiz_bias.max(0.0))
        } else {
            0.0
        };
        sphere_near_norm.is_finite() && sphere_near_norm > max_hiz + bias
    }
}

/// Transforms a local-space mesh bounding sphere `(center, radius)` by `model` (with extra margin
/// for skinned meshes whose bone animation can bend beyond the rest-pose bounding sphere).
#[must_use]
pub fn world_bounding_sphere_from_model(
    local_center: [f32; 3],
    local_radius: f32,
    model: Mat4,
    is_skinned: bool,
) -> [f32; 4] {
    let f0 = |v: f32| if v.is_finite() { v } else { 0.0 };
    let f0_d = |v: f32| if v.is_finite() { f64::from(v) } else { 0.0 };
    let clamp_f32 = |v: f64| -> f32 {
        if v.is_finite() {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        } else {
            0.0
        }
    };
    let clean_local_center = glam::DVec3::new(
        f0_d(local_center[0]),
        f0_d(local_center[1]),
        f0_d(local_center[2]),
    );
    let clean_radius = if local_radius.is_finite() {
        local_radius.clamp(0.01, 1.0e30)
    } else {
        0.01
    };
    let to_dvec4 = |v: glam::Vec4| glam::DVec4::new(f0_d(v.x), f0_d(v.y), f0_d(v.z), f0_d(v.w));
    let model_d = glam::DMat4::from_cols(
        to_dvec4(model.x_axis),
        to_dvec4(model.y_axis),
        to_dvec4(model.z_axis),
        to_dvec4(model.w_axis),
    );
    let raw_wc = model_d.transform_point3(clean_local_center);
    let world_center = [
        clamp_f32(raw_wc.x),
        clamp_f32(raw_wc.y),
        clamp_f32(raw_wc.z),
    ];

    let to_dvec3 =
        |v: Vec3| glam::DVec3::new(f64::from(f0(v.x)), f64::from(f0(v.y)), f64::from(f0(v.z)));
    let c0 = to_dvec3(model.x_axis.truncate());
    let c1 = to_dvec3(model.y_axis.truncate());
    let c2 = to_dvec3(model.z_axis.truncate());
    let c0_sq = c0.length_squared();
    let c1_sq = c1.length_squared();
    let c2_sq = c2.length_squared();
    let sx = c0_sq.sqrt();
    let sy = c1_sq.sqrt();
    let sz = c2_sq.sqrt();
    let d01 = c0.dot(c1).abs();
    let d02 = c0.dot(c2).abs();
    let d12 = c1.dot(c2).abs();
    let max_sq = c0_sq.max(c1_sq).max(c2_sq);
    // Preserve exact `sx.max(sy).max(sz)` on orthogonal TRS transforms while strictly
    // upper-bounding `||M||_2 = sqrt(lambda_max(M^T M))` on sheared `Linear3x3` transforms via
    // Gershgorin's circle bound on the symmetric Gram matrix `M^T M` in `f64`.
    let max_scale = if d01 + d02 + d12 <= 1e-6 * max_sq {
        sx.max(sy).max(sz)
    } else {
        let r0 = c0_sq + d01 + d02;
        let r1 = c1_sq + d01 + d12;
        let r2 = c2_sq + d02 + d12;
        r0.max(r1).max(r2).sqrt()
    };
    // Skinned meshes can sway/bend around their joints; add a conservative 1.35x radius safety margin.
    let margin = if is_skinned { 1.35_f64 } else { 1.02_f64 };
    let r_d = f64::from(clean_radius) * max_scale * margin;
    #[allow(clippy::cast_possible_truncation)]
    let world_radius = if r_d.is_finite() {
        r_d.clamp(0.0, f64::from(f32::MAX)) as f32
    } else {
        0.0
    };
    [
        world_center[0],
        world_center[1],
        world_center[2],
        world_radius,
    ]
}

/// Computes a conservative world-space bounding sphere `[cx, cy, cz, radius]` enclosing a
/// linear-blend-skinned mesh across all palette joints referenced by `skin_joint_mask`
/// (`bit j` corresponds to `skin_palette_joints[min(skin_joint_base + j, 63)]`), handling
/// arbitrary glTF root-motion translations, rotations, and bone scales accurately on both CPU and
/// `@compute` frustum/Hi-Z culling paths.
#[must_use]
pub fn world_bounding_sphere_skinned(
    local_center: [f32; 3],
    local_radius: f32,
    model: Mat4,
    skin_palette_joints: &[[[f32; 4]; 4]; 64],
    skin_joint_base: u32,
    skin_joint_mask: u64,
) -> [f32; 4] {
    if skin_joint_mask == 0 {
        return world_bounding_sphere_from_model(local_center, local_radius, model, true);
    }
    let mut min_p = glam::DVec3::splat(f64::INFINITY);
    let mut max_p = glam::DVec3::splat(f64::NEG_INFINITY);
    let mut spheres = [[0.0_f64; 4]; 64];
    let mut count = 0usize;
    let mut rem = skin_joint_mask;
    while rem != 0 {
        let local_j = rem.trailing_zeros();
        rem &= rem - 1;
        let pal_idx = usize::try_from(skin_joint_base.saturating_add(local_j).min(63)).unwrap_or(0);
        let j_mat = Mat4::from_cols_array_2d(&skin_palette_joints[pal_idx]);
        let s = world_bounding_sphere_from_model(local_center, local_radius, model * j_mat, false);
        let c = glam::DVec3::new(f64::from(s[0]), f64::from(s[1]), f64::from(s[2]));
        let r = f64::from(s[3]).max(0.0);
        if c.is_finite() && r.is_finite() {
            min_p = min_p.min(c - glam::DVec3::splat(r));
            max_p = max_p.max(c + glam::DVec3::splat(r));
            spheres[count] = [c.x, c.y, c.z, r];
            count += 1;
        }
    }
    if count == 0 || !min_p.is_finite() || !max_p.is_finite() {
        return world_bounding_sphere_from_model(local_center, local_radius, model, true);
    }
    let center_d = 0.5 * (min_p + max_p);
    let mut radius_d = 0.0_f64;
    for &[cx, cy, cz, r] in &spheres[..count] {
        let d = (glam::DVec3::new(cx, cy, cz) - center_d).length() + r;
        if d.is_finite() && d > radius_d {
            radius_d = d;
        }
    }
    let clamp_f32 = |v: f64| -> f32 {
        if v.is_finite() {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        } else {
            0.0
        }
    };
    [
        clamp_f32(center_d.x),
        clamp_f32(center_d.y),
        clamp_f32(center_d.z),
        clamp_f32(radius_d.max(0.0)),
    ]
}

/// Bit-exact CPU reference frustum culling matching [`FRUSTUM_CULL_COMPUTE_WGSL`] with Hi-Z disabled.
#[must_use]
pub fn cull_objects_cpu(
    frustum: &FrustumPlanes3d,
    table: &CullObjectTable3d,
    item_count: u32,
) -> IndirectBatch3d {
    cull_objects_with_hiz_cpu(
        frustum,
        table,
        item_count,
        None,
        Mat4::IDENTITY,
        [1.0, 1.0, 0.1, 100.0],
        DEFAULT_HIZ_DEPTH_BIAS,
    )
}

/// Bit-exact CPU reference frustum + optional conservative Hi-Z occlusion culling matching
/// [`FRUSTUM_CULL_COMPUTE_WGSL`].
#[must_use]
pub fn cull_objects_with_hiz_cpu(
    frustum: &FrustumPlanes3d,
    table: &CullObjectTable3d,
    item_count: u32,
    hiz: Option<&HiZPyramid3d>,
    view: Mat4,
    proj_params: [f32; 4],
    hiz_bias: f32,
) -> IndirectBatch3d {
    let mut out = IndirectBatch3d::default();
    let active = usize::try_from(item_count.min(MAX_CULL_OBJECTS_3D)).unwrap_or(0);
    for idx in 0..active {
        let obj = table.items[idx];
        let center = [
            obj.sphere_center_radius[0],
            obj.sphere_center_radius[1],
            obj.sphere_center_radius[2],
        ];
        let radius = obj.sphere_center_radius[3];
        let mut visible = frustum.sphere_visible(center, radius);
        if visible
            && let Some(pyramid) = hiz
            && pyramid.sphere_occluded(center, radius, view, proj_params, hiz_bias)
        {
            visible = false;
        }
        let fwd_instances = u32::from(visible);
        let out_instances = u32::from(visible && obj.has_outline != 0);
        out.forward[idx] = DrawIndexedIndirectArgs {
            index_count: obj.index_count,
            instance_count: fwd_instances,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
        out.outline[idx] = DrawIndexedIndirectArgs {
            index_count: obj.index_count,
            instance_count: out_instances,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        };
    }
    out
}

/// `Tier1WebGpuCore+` `@compute` shader that builds the 7-level `64x64 -> 1x1` conservative
/// max-depth Hi-Z storage pyramid (`5,461` `f32` texels) from the `64x64` packed linear-depth
/// prepass texture (`SSAO_PREPASS_WGSL`).
pub const HIZ_BUILD_COMPUTE_WGSL: &str = r#"
struct HiZBuildUniform3d {
    src_dim: u32,
    dst_dim: u32,
    src_offset: u32,
    dst_offset: u32,
    is_base_level: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> hiz_u: HiZBuildUniform3d;
@group(0) @binding(1) var prepass_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> hiz_pyramid: array<f32, 5461>;

@compute @workgroup_size(8, 8, 1)
fn cs_hiz_build(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hiz_u.dst_dim || gid.y >= hiz_u.dst_dim) {
        return;
    }
    var max_d: f32 = 1.0;
    if (hiz_u.is_base_level != 0u) {
        let texel = textureLoad(prepass_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
        max_d = min(texel.b + texel.a / 255.0, 1.0);
    } else {
        let sx = gid.x * 2u;
        let sy = gid.y * 2u;
        let sdim = hiz_u.src_dim;
        let sx1 = min(sx + 1u, sdim - 1u);
        let sy1 = min(sy + 1u, sdim - 1u);
        let base = hiz_u.src_offset;
        let d00 = hiz_pyramid[base + sy * sdim + sx];
        let d10 = hiz_pyramid[base + sy * sdim + sx1];
        let d01 = hiz_pyramid[base + sy1 * sdim + sx];
        let d11 = hiz_pyramid[base + sy1 * sdim + sx1];
        max_d = max(max(d00, d10), max(d01, d11));
    }
    hiz_pyramid[hiz_u.dst_offset + gid.y * hiz_u.dst_dim + gid.x] = max_d;
}
"#;

/// `Tier1WebGpuCore+` `@compute` frustum + optional conservative Hi-Z occlusion culling shader
/// writing [`IndirectBatch3d`] (`128 x DrawIndexedIndirectArgs`) directly for `draw_indexed_indirect`.
pub const FRUSTUM_CULL_COMPUTE_WGSL: &str = r#"
struct FrustumCullUniform3d {
    planes: array<vec4<f32>, 6>,
    view: mat4x4<f32>,
    proj_params: vec4<f32>,
    item_count: u32,
    hiz_enabled: u32,
    hiz_bias: f32,
    _pad0: u32,
};

struct CullObjectGpu3d {
    sphere_center_radius: vec4<f32>,
    index_count: u32,
    has_outline: u32,
    _pad0: u32,
    _pad1: u32,
};

struct CullObjectTable3d {
    items: array<CullObjectGpu3d, 64>,
};

struct DrawIndexedIndirectArgsGpu {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct IndirectBatch3d {
    forward: array<DrawIndexedIndirectArgsGpu, 64>,
    outline: array<DrawIndexedIndirectArgsGpu, 64>,
};

@group(0) @binding(0) var<uniform> cull_u: FrustumCullUniform3d;
@group(0) @binding(1) var<uniform> cull_objects: CullObjectTable3d;
@group(0) @binding(2) var<storage, read_write> indirect: IndirectBatch3d;
@group(0) @binding(3) var<storage, read> hiz_pyramid: array<f32, 5461>;

fn hiz_level_offset(mip: u32) -> u32 {
    switch mip {
        case 0u: { return 0u; }
        case 1u: { return 4096u; }
        case 2u: { return 5120u; }
        case 3u: { return 5376u; }
        case 4u: { return 5440u; }
        case 5u: { return 5456u; }
        default: { return 5460u; }
    }
}

fn sphere_occluded_hiz(center_rel: vec3<f32>, radius: f32) -> bool {
    let view_c = (cull_u.view * vec4<f32>(center_rel, 1.0)).xyz;
    let cz = -view_c.z;
    let near_plane = max(cull_u.proj_params.z, 0.01);
    let far_plane = max(cull_u.proj_params.w, near_plane + 0.5);
    let z_near = cz - radius;
    if (z_near <= near_plane * 1.15) {
        return false;
    }

    let p00 = cull_u.proj_params.x;
    let p11 = cull_u.proj_params.y;

    let cx = view_c.x;
    let len_xz_sq = cx * cx + cz * cz;
    let t_x = sqrt(max(len_xz_sq - radius * radius, 1e-12));
    let d_left = cz * t_x + radius * cx;
    let d_right = cz * t_x - radius * cx;
    var ndc_min_x: f32 = -1.0;
    if (d_left > 1e-6) {
        ndc_min_x = clamp(((cx * t_x - radius * cz) / d_left) * p00, -1.0, 1.0);
    }
    var ndc_max_x: f32 = 1.0;
    if (d_right > 1e-6) {
        ndc_max_x = clamp(((cx * t_x + radius * cz) / d_right) * p00, -1.0, 1.0);
    }

    let cy = view_c.y;
    let len_yz_sq = cy * cy + cz * cz;
    let t_y = sqrt(max(len_yz_sq - radius * radius, 1e-12));
    let d_bot = cz * t_y + radius * cy;
    let d_top = cz * t_y - radius * cy;
    var ndc_min_y: f32 = -1.0;
    if (d_bot > 1e-6) {
        ndc_min_y = clamp(((cy * t_y - radius * cz) / d_bot) * p11, -1.0, 1.0);
    }
    var ndc_max_y: f32 = 1.0;
    if (d_top > 1e-6) {
        ndc_max_y = clamp(((cy * t_y + radius * cz) / d_top) * p11, -1.0, 1.0);
    }

    let half_texel = 0.5 / 64.0;
    let u_min = clamp(ndc_min_x * 0.5 + 0.5 - half_texel, 0.0, 1.0);
    let u_max = clamp(ndc_max_x * 0.5 + 0.5 + half_texel, 0.0, 1.0);
    let v_min = clamp(0.5 - ndc_max_y * 0.5 - half_texel, 0.0, 1.0);
    let v_max = clamp(0.5 - ndc_min_y * 0.5 + half_texel, 0.0, 1.0);

    var chosen_mip: u32 = 6u;
    var x0: u32 = 0u;
    var x1: u32 = 0u;
    var y0: u32 = 0u;
    var y1: u32 = 0u;
    for (var m: u32 = 0u; m < 7u; m = m + 1u) {
        let dim = 64u >> m;
        let dim_f = f32(dim);
        let max_idx = dim - 1u;
        x0 = min(u32(floor(u_min * dim_f)), max_idx);
        x1 = min(u32(floor(u_max * dim_f)), max_idx);
        y0 = min(u32(floor(v_min * dim_f)), max_idx);
        y1 = min(u32(floor(v_max * dim_f)), max_idx);
        chosen_mip = m;
        if ((x1 - x0) <= 1u && (y1 - y0) <= 1u) {
            break;
        }
    }

    let mip_dim = 64u >> chosen_mip;
    let mip_off = hiz_level_offset(chosen_mip);
    let d00 = hiz_pyramid[mip_off + y0 * mip_dim + x0];
    let d10 = hiz_pyramid[mip_off + y0 * mip_dim + x1];
    let d01 = hiz_pyramid[mip_off + y1 * mip_dim + x0];
    let d11 = hiz_pyramid[mip_off + y1 * mip_dim + x1];
    let max_hiz = max(max(d00, d10), max(d01, d11));
    let sphere_near_norm = z_near / far_plane;
    return sphere_near_norm > max_hiz + max(cull_u.hiz_bias, 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn cs_frustum_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= 64u) {
        return;
    }

    var fwd_args: DrawIndexedIndirectArgsGpu;
    fwd_args.index_count = 0u;
    fwd_args.instance_count = 0u;
    fwd_args.first_index = 0u;
    fwd_args.base_vertex = 0;
    fwd_args.first_instance = 0u;

    var out_args = fwd_args;

    if (idx < cull_u.item_count) {
        let obj = cull_objects.items[idx];
        let c = obj.sphere_center_radius.xyz;
        let r = max(obj.sphere_center_radius.w, 0.0);
        var visible = true;
        for (var p: u32 = 0u; p < 6u; p = p + 1u) {
            let pl = cull_u.planes[p];
            let dist = dot(pl.xyz, c) + pl.w;
            if (dist < -r) {
                visible = false;
            }
        }
        if (visible && cull_u.hiz_enabled != 0u) {
            if (sphere_occluded_hiz(c, r)) {
                visible = false;
            }
        }
        fwd_args.index_count = obj.index_count;
        fwd_args.instance_count = select(0u, 1u, visible);
        out_args.index_count = obj.index_count;
        out_args.instance_count = select(0u, 1u, visible && obj.has_outline != 0u);
    }

    indirect.forward[idx] = fwd_args;
    indirect.outline[idx] = out_args;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera3d::Camera3d;

    #[test]
    fn frustum_culling_accepts_center_and_rejects_behind_left_right_and_beyond_far() {
        let cam = Camera3d {
            position_world: [0.0, 2.0, 6.0],
            target_world: [0.0, 0.5, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.2,
            far: 40.0,
        };
        let vp = cam.view_proj_camera_relative(16.0 / 9.0);
        let frustum = FrustumPlanes3d::from_view_proj(vp);

        let mut table = CullObjectTable3d::default();
        // 0: center target (camera-relative ~ (0, -1.5, -6)) -> visible, with outline
        let center_rel = cam.relative_position([0.0, 0.5, 0.0]);
        table.items[0] = CullObjectGpu3d {
            sphere_center_radius: [center_rel.x, center_rel.y, center_rel.z, 1.0],
            index_count: 36,
            has_outline: 1,
            _pad0: 0,
            _pad1: 0,
        };
        // 1: behind camera (+Z world) -> culled!
        let behind_rel = cam.relative_position([0.0, 2.0, 12.0]);
        table.items[1] = CullObjectGpu3d {
            sphere_center_radius: [behind_rel.x, behind_rel.y, behind_rel.z, 1.0],
            index_count: 36,
            has_outline: 1,
            _pad0: 0,
            _pad1: 0,
        };
        // 2: far off to the right (+25 m X) -> culled!
        let right_rel = cam.relative_position([25.0, 1.0, 0.0]);
        table.items[2] = CullObjectGpu3d {
            sphere_center_radius: [right_rel.x, right_rel.y, right_rel.z, 1.0],
            index_count: 72,
            has_outline: 0,
            _pad0: 0,
            _pad1: 0,
        };
        // 3: beyond far plane (-60 m Z) -> culled!
        let far_rel = cam.relative_position([0.0, 0.5, -60.0]);
        table.items[3] = CullObjectGpu3d {
            sphere_center_radius: [far_rel.x, far_rel.y, far_rel.z, 1.0],
            index_count: 48,
            has_outline: 0,
            _pad0: 0,
            _pad1: 0,
        };

        let batch = cull_objects_cpu(&frustum, &table, 4);
        assert_eq!(batch.forward[0].instance_count, 1);
        assert_eq!(batch.outline[0].instance_count, 1);
        assert_eq!(batch.forward[0].index_count, 36);

        assert_eq!(batch.forward[1].instance_count, 0);
        assert_eq!(batch.outline[1].instance_count, 0);
        assert_eq!(batch.forward[2].instance_count, 0);
        assert_eq!(batch.forward[3].instance_count, 0);
        assert_eq!(batch.visible_forward_count(4), 1);
    }

    #[test]
    fn hiz_pyramid_max_mip_chain_and_conservative_occlusion_work_without_self_culling() {
        assert!(HiZPyramid3d::build_from_packed_depth_64x64(&[0u8; 16]).is_err());
        assert!(HiZPyramid3d::build_from_base_depths(&[1.0; 10]).is_err());

        let cam = Camera3d {
            position_world: [0.0, 1.5, 6.0],
            target_world: [0.0, 1.5, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 45.0_f32.to_radians(),
            near: 0.2,
            far: 50.0,
        };
        let aspect = 16.0 / 9.0;
        let view = cam.view_matrix_camera_relative();
        let vp = cam.view_proj_camera_relative(aspect);
        let frustum = FrustumPlanes3d::from_view_proj(vp);
        let (tan_x, tan_y) = cam.frustum_tangents(aspect);
        let (near, far) = cam.safe_clip_planes();
        let proj_params = [1.0 / tan_x, 1.0 / tan_y, near, far];

        // Paint a synthetic solid occluder wall covering the center band u in [16..48), v in [8..56)
        // at linear depth 5.8 m (d_norm = 5.8 / 50.0 = 0.116), surrounded by sky (1.0).
        let mut level0 = vec![1.0f32; 64 * 64];
        let wall_d = 5.8 / far;
        for y in 8..56 {
            for x in 16..48 {
                level0[y * 64 + x] = wall_d;
            }
        }
        let hiz = HiZPyramid3d::build_from_base_depths(&level0).expect("valid 64x64 depth");
        assert_eq!(hiz.data.len(), 5461);
        // Root level 6 covers both wall and sky -> max must be 1.0.
        assert!((hiz.sample(6, 0, 0) - 1.0).abs() < 1e-6);
        // Interior of wall at mip 2 (16x16, wall covers x in 4..12, y in 2..14) must equal wall_d.
        assert!((hiz.sample(2, 8, 8) - wall_d).abs() < 1e-6);

        let mut table = CullObjectTable3d::default();
        // 0: wall itself at z = 0 (z_center = 6.0, R = 2.8) -> z_near = 3.2 < 5.8 -> NEVER self-culls!
        let wall_rel = cam.relative_position([0.0, 1.5, 0.0]);
        table.items[0] = CullObjectGpu3d {
            sphere_center_radius: [wall_rel.x, wall_rel.y, wall_rel.z, 2.8],
            index_count: 36,
            has_outline: 0,
            _pad0: 0,
            _pad1: 0,
        };
        // 1: hidden sphere behind wall at z = -4.0 (z_center = 10.0, R = 0.85, z_near = 9.15 > 5.8) -> OCCLUDED!
        let hidden_rel = cam.relative_position([0.0, 1.5, -4.0]);
        table.items[1] = CullObjectGpu3d {
            sphere_center_radius: [hidden_rel.x, hidden_rel.y, hidden_rel.z, 0.85],
            index_count: 144,
            has_outline: 1,
            _pad0: 0,
            _pad1: 0,
        };
        // 2: peeking sphere off to the right at x = +4.0, z = -4.0 -> projects into sky (1.0) -> VISIBLE!
        let peek_rel = cam.relative_position([4.0, 1.5, -4.0]);
        table.items[2] = CullObjectGpu3d {
            sphere_center_radius: [peek_rel.x, peek_rel.y, peek_rel.z, 0.85],
            index_count: 144,
            has_outline: 1,
            _pad0: 0,
            _pad1: 0,
        };
        // 3: near-plane overlapping sphere in front of camera -> NEVER occluded!
        let near_rel = cam.relative_position([0.0, 1.5, 5.5]);
        table.items[3] = CullObjectGpu3d {
            sphere_center_radius: [near_rel.x, near_rel.y, near_rel.z, 0.6],
            index_count: 36,
            has_outline: 0,
            _pad0: 0,
            _pad1: 0,
        };

        let batch = cull_objects_with_hiz_cpu(
            &frustum,
            &table,
            4,
            Some(&hiz),
            view,
            proj_params,
            DEFAULT_HIZ_DEPTH_BIAS,
        );
        assert_eq!(
            batch.forward[0].instance_count, 1,
            "wall must never self-cull"
        );
        assert_eq!(
            batch.forward[1].instance_count, 0,
            "hidden sphere must be Hi-Z occluded"
        );
        assert_eq!(
            batch.outline[1].instance_count, 0,
            "hidden sphere outline must also be culled"
        );
        assert_eq!(
            batch.forward[2].instance_count, 1,
            "peeking sphere must stay visible"
        );
        assert_eq!(
            batch.outline[2].instance_count, 1,
            "peeking sphere outline must stay visible"
        );
        assert_eq!(
            batch.forward[3].instance_count, 1,
            "near-plane sphere must never be culled"
        );
        assert_eq!(batch.visible_forward_count(4), 3);
    }

    #[test]
    fn sheared_linear3x3_bounding_sphere_upper_bounds_operator_norm_without_altering_orthogonal_trs()
     {
        // Orthogonal TRS matrix must preserve exact 0-ULP bounding sphere radius.
        let ortho = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 3.5, 1.25),
            glam::Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.4, 0.25),
            Vec3::new(4.0, -2.0, 9.0),
        );
        let ortho_sphere = world_bounding_sphere_from_model([0.0, 0.0, 0.0], 1.0, ortho, false);
        let expected_ortho_max = ortho
            .x_axis
            .truncate()
            .length()
            .max(ortho.y_axis.truncate().length())
            .max(ortho.z_axis.truncate().length());
        assert_eq!(
            ortho_sphere[3].to_bits(),
            (expected_ortho_max * 1.02_f32).to_bits()
        );

        // Sheared 3x3 basis whose column lengths are all 1.0 (`1.0`, `hypot(0.8,0.6)=1.0`, `hypot(0.8,0.6)=1.0`),
        // yet maps unit local vector `(1, 1, 1) / sqrt(3)` to `[2.6, 0.6, 0.6] / sqrt(3)` of length `1.57903`!
        let sheared = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.8, 0.6, 0.0, 0.0),
            Vec4::new(0.8, 0.0, 0.6, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0),
        );
        let local_pt = Vec3::splat(1.0 / 3.0_f32.sqrt());
        assert!((local_pt.length() - 1.0).abs() < 1e-6);
        let world_pt = sheared.transform_point3(local_pt);
        let true_dist = world_pt.length();
        let sh_sphere = world_bounding_sphere_from_model([0.0, 0.0, 0.0], 1.0, sheared, false);
        assert!(
            sh_sphere[3] >= true_dist,
            "sheared Linear3x3 bounding sphere radius {} underestimated true transformed corner distance {}",
            sh_sphere[3],
            true_dist
        );
    }
}
