//! Lazy GPU Object/Instance-ID Picking Buffer (`OBJECT_ID_3D_WGSL`) and Screen-Space 3D Entity
//! Selection Silhouette Outline Pass (`SELECTION_OUTLINE_3D_WGSL`) for [`crate::Renderer3d`].
//!
//! - **Zero overhead when unused:** `SelectionOutline3dSettings::default()` has `enabled = false`;
//!   no extra textures, pipelines, or passes are allocated until either a selection outline is
//!   active or [`crate::Renderer3d::render_object_id_buffer`] /
//!   [`crate::Renderer3d::pick_object_at_pixel`] is called.
//! - **Pixel-exact GPU picking across deformed & instanced geometry:** honors GPU skeletal
//!   skinning, dynamic morph targets, hardware instancing (preserving original pre-cull instance
//!   indices up to `65,535` per batch), and `Material3d::double_sided` cleanly across WebGPU,
//!   Vulkan, GL, and WebGL2 (`GLSL ES 3.00`, packed into standard `Rgba8Unorm`).
//! - **Crisp Studio & gameplay silhouette outlines:** draws a smooth configurable-width outline
//!   (plus optional subtle interior highlight tint) around any set of selected `DrawItem3d` items
//!   and/or `InstancedBatch3d` batches, leaving unselected pixels bit-identically untouched.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::debris3d::PieceKey;

/// Result decoded from a pixel of the GPU `object_id_tex` buffer via [`decode_object_id_rgba8`]
/// or [`crate::Renderer3d::pick_object_at_pixel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuObjectPick3d {
    /// Hit a regular [`crate::DrawItem3d`] at `item_index` (`0..64`) in `Scene3d::items`.
    Item {
        /// Zero-based index into `Scene3d::items`.
        item_index: u32,
    },
    /// Hit a hardware-instanced mesh instance inside `Scene3d::instanced_batches[batch_index]`.
    Instance {
        /// Zero-based index into `Scene3d::instanced_batches` (`0..64`).
        batch_index: u32,
        /// Original pre-cull zero-based index into `batch.instances` (`0..65_536`).
        instance_index: u32,
    },
    /// Hit a hardware-instanced 3D destruction debris chunk prepared by [`crate::DebrisBatchPool3d`].
    ///
    /// Pass this pick to [`crate::DebrisBatchPool3d::resolve_gpu_pick`] (or
    /// `pool.accepted_piece_key(admitted_index)`) to obtain `Some(PieceKey)` for authoritative
    /// structural/rubble chunks or `None` for local cosmetic shards.
    Debris {
        /// Zero-based debris draw bucket index (`(material_slot << 1) | lod`, `0..16`).
        bucket_index: u32,
        /// Admitted chunk index inside [`crate::DebrisBatchPool3d`] (`0..2_048`).
        admitted_index: u32,
    },
}

impl GpuObjectPick3d {
    /// Returns `true` when this pixel hit belongs to a 3D destruction debris chunk.
    #[must_use]
    pub const fn is_debris(&self) -> bool {
        matches!(self, Self::Debris { .. })
    }
}

/// Studio / gameplay 3D selection silhouette outline settings on [`crate::Scene3d`].
///
/// Defaults to `enabled: false` (zero GPU allocations or passes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionOutline3dSettings {
    /// Master enable switch (`false` by default).
    pub enabled: bool,
    /// Zero-based indices into `Scene3d::items` (`0..64`) to highlight with a selection silhouette.
    pub selected_items: Vec<u32>,
    /// Zero-based indices into `Scene3d::instanced_batches` (`0..64`) to highlight as whole batches.
    pub selected_batches: Vec<u32>,
    /// Specific `(batch_index, instance_index)` pairs in `Scene3d::instanced_batches` to highlight
    /// individually without outlining sibling instances in the same batch.
    #[serde(default)]
    pub selected_instances: Vec<(u32, u32)>,
    /// Authoritative 3D destruction [`PieceKey`]s (`{ structure: u64, piece: u32 }`) to highlight
    /// individually with a Studio selection silhouette.
    #[serde(default)]
    pub selected_piece_keys: Vec<PieceKey>,
    /// Owning destructible `structure: u64` IDs whose authoritative 3D structural/rubble chunks
    /// should all be highlighted together.
    #[serde(default)]
    pub selected_structures: Vec<u64>,
    /// Screen-space outline RGBA color (default vibrant Studio orange `[1.0, 0.62, 0.10, 1.0]`).
    pub outline_color: [f32; 4],
    /// Outline thickness in viewport pixels (`1.0..=5.0`, default `2.0`).
    pub outline_width_px: f32,
    /// Optional subtle interior highlight RGBA tint over selected surfaces (`alpha = 0.0` = outline only).
    pub fill_tint: [f32; 4],
}

impl Default for SelectionOutline3dSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            selected_items: Vec::new(),
            selected_batches: Vec::new(),
            selected_instances: Vec::new(),
            selected_piece_keys: Vec::new(),
            selected_structures: Vec::new(),
            outline_color: [1.0, 0.62, 0.10, 1.0],
            outline_width_px: 2.0,
            fill_tint: [1.0, 0.65, 0.15, 0.12],
        }
    }
}

impl SelectionOutline3dSettings {
    /// Creates an enabled selection outline targeting `selected_items` in vibrant Studio orange.
    #[must_use]
    pub fn items(selected_items: Vec<u32>) -> Self {
        Self {
            enabled: true,
            selected_items,
            ..Self::default()
        }
    }

    /// Creates an enabled selection outline targeting `selected_batches`.
    #[must_use]
    pub fn batches(selected_batches: Vec<u32>) -> Self {
        Self {
            enabled: true,
            selected_batches,
            ..Self::default()
        }
    }

    /// Creates an enabled selection outline targeting specific `(batch_index, instance_index)` pairs.
    #[must_use]
    pub fn instances(selected_instances: Vec<(u32, u32)>) -> Self {
        Self {
            enabled: true,
            selected_instances,
            ..Self::default()
        }
    }

    /// Creates an enabled selection outline targeting specific 3D destruction [`PieceKey`]s.
    #[must_use]
    pub fn piece_keys(selected_piece_keys: Vec<PieceKey>) -> Self {
        Self {
            enabled: true,
            selected_piece_keys,
            ..Self::default()
        }
    }

    /// Creates an enabled selection outline targeting all authoritative chunks of `selected_structures`.
    #[must_use]
    pub fn structures(selected_structures: Vec<u64>) -> Self {
        Self {
            enabled: true,
            selected_structures,
            ..Self::default()
        }
    }

    /// Returns `true` when the selection outline pass should execute this frame.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled
            && (!self.selected_items.is_empty()
                || !self.selected_batches.is_empty()
                || !self.selected_instances.is_empty()
                || !self.selected_piece_keys.is_empty()
                || !self.selected_structures.is_empty())
    }

    /// Returns `true` when `(batch_index, instance_index)` is individually selected via
    /// [`Self::selected_instances`].
    #[must_use]
    pub fn is_instance_selected(&self, batch_index: u32, instance_index: u32) -> bool {
        self.enabled
            && self
                .selected_instances
                .contains(&(batch_index, instance_index))
    }

    /// Returns `true` when at least one [`PieceKey`] or `structure` filter is active.
    #[must_use]
    pub fn has_debris_selection(&self) -> bool {
        self.enabled
            && (!self.selected_piece_keys.is_empty() || !self.selected_structures.is_empty())
    }

    /// Returns `true` when `key` (`Some(PieceKey)` on authoritative structural/rubble chunks;
    /// `None` on local cosmetic shards) matches [`Self::selected_piece_keys`] or
    /// [`Self::selected_structures`].
    #[must_use]
    pub fn is_piece_key_selected(&self, key: Option<PieceKey>) -> bool {
        if !self.has_debris_selection() {
            return false;
        }
        let Some(k) = key else {
            return false;
        };
        self.selected_piece_keys.contains(&k) || self.selected_structures.contains(&k.structure)
    }

    /// Packs the selected item & batch indices into the 16-byte GPU bitmask uniform.
    #[must_use]
    pub fn to_id_pass_uniform(&self) -> ObjectIdPassUniform3d {
        let mut item_lo = 0u32;
        let mut item_hi = 0u32;
        if self.enabled {
            for &idx in &self.selected_items {
                if idx < 32 {
                    item_lo |= 1u32 << idx;
                } else if idx < 64 {
                    item_hi |= 1u32 << (idx - 32);
                }
            }
        }
        let mut batch_lo = 0u32;
        let mut batch_hi = 0u32;
        if self.enabled {
            for &idx in &self.selected_batches {
                if idx < 32 {
                    batch_lo |= 1u32 << idx;
                } else if idx < 64 {
                    batch_hi |= 1u32 << (idx - 32);
                }
            }
        }
        ObjectIdPassUniform3d {
            selected_item_lo: item_lo,
            selected_item_hi: item_hi,
            selected_batch_lo: batch_lo,
            selected_batch_hi: batch_hi,
        }
    }

    /// Packs outline color, width, and interior tint into the 48-byte composite uniform.
    #[must_use]
    pub fn to_outline_uniform(&self, width: u32, height: u32) -> SelectionOutlineUniform3d {
        // Positive u32 pixel counts round cleanly through f64 -> f32 without u16::MAX truncation.
        #[allow(clippy::cast_possible_truncation)]
        let wf = (f64::from(width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let hf = (f64::from(height.max(1)) as f32).max(1.0);
        let clean_width = if self.outline_width_px.is_finite() {
            self.outline_width_px.clamp(1.0, 5.0)
        } else {
            2.0
        };
        let clean_unit = |v: f32, fallback: f32| -> f32 {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                fallback
            }
        };
        let def = Self::default();
        SelectionOutlineUniform3d {
            inv_wh_width_pad: [1.0 / wf, 1.0 / hf, clean_width, 0.0],
            outline_color: [
                clean_unit(self.outline_color[0], def.outline_color[0]),
                clean_unit(self.outline_color[1], def.outline_color[1]),
                clean_unit(self.outline_color[2], def.outline_color[2]),
                clean_unit(self.outline_color[3], def.outline_color[3]),
            ],
            fill_tint: [
                clean_unit(self.fill_tint[0], def.fill_tint[0]),
                clean_unit(self.fill_tint[1], def.fill_tint[1]),
                clean_unit(self.fill_tint[2], def.fill_tint[2]),
                clean_unit(self.fill_tint[3], def.fill_tint[3]),
            ],
        }
    }

    /// Deterministic cross-width `u64` FNV-1a state digest.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let u = self.to_id_pass_uniform();
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &[u8::from(self.enabled)]);
        mix(&mut h, bytemuck::bytes_of(&u));
        for v in self
            .outline_color
            .iter()
            .chain(self.fill_tint.iter())
            .chain(std::iter::once(&self.outline_width_px))
        {
            let bits = if v.is_nan() {
                0x7fc0_0000_u32
            } else if *v == 0.0 {
                0_u32
            } else {
                v.to_bits()
            };
            mix(&mut h, &bits.to_le_bytes());
        }
        mix(
            &mut h,
            &u64::try_from(self.selected_items.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for &item in &self.selected_items {
            mix(&mut h, &item.to_le_bytes());
        }
        mix(
            &mut h,
            &u64::try_from(self.selected_batches.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for &batch in &self.selected_batches {
            mix(&mut h, &batch.to_le_bytes());
        }
        mix(
            &mut h,
            &u64::try_from(self.selected_instances.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for &(b, i) in &self.selected_instances {
            mix(&mut h, &b.to_le_bytes());
            mix(&mut h, &i.to_le_bytes());
        }
        mix(
            &mut h,
            &u64::try_from(self.selected_piece_keys.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for k in &self.selected_piece_keys {
            mix(&mut h, &k.structure.to_le_bytes());
            mix(&mut h, &k.piece.to_le_bytes());
        }
        mix(
            &mut h,
            &u64::try_from(self.selected_structures.len())
                .unwrap_or(0)
                .to_le_bytes(),
        );
        for &s in &self.selected_structures {
            mix(&mut h, &s.to_le_bytes());
        }
        h
    }
}

/// Uniform carrying 64-bit selection masks for [`OBJECT_ID_3D_WGSL`] (`16` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct ObjectIdPassUniform3d {
    /// Bitmask for selected `DrawItem3d` indices `0..32`.
    pub selected_item_lo: u32,
    /// Bitmask for selected `DrawItem3d` indices `32..64`.
    pub selected_item_hi: u32,
    /// Bitmask for selected `InstancedBatch3d` indices `0..32`.
    pub selected_batch_lo: u32,
    /// Bitmask for selected `InstancedBatch3d` indices `32..64`.
    pub selected_batch_hi: u32,
}

/// Uniform for the screen-space selection silhouette outline composite pass (`48` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SelectionOutlineUniform3d {
    /// `[1.0 / width, 1.0 / height, outline_width_px, 0.0]`.
    pub inv_wh_width_pad: [f32; 4],
    /// Outline RGBA color (`[r, g, b, a]`).
    pub outline_color: [f32; 4],
    /// Interior highlight tint RGBA (`[r, g, b, a]`).
    pub fill_tint: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ObjectIdPassUniform3d>() == 16);
    assert!(std::mem::size_of::<SelectionOutlineUniform3d>() == 48);
};

/// Encodes a regular `DrawItem3d` (`item_index` in `0..64`) + selection flag into `Rgba8Unorm` bytes.
#[must_use]
pub fn encode_item_id_rgba8(item_index: u32, selected: bool) -> [u8; 4] {
    let r = u8::try_from(item_index.min(63) + 1).unwrap_or(64);
    [r, 0, 0, if selected { 255 } else { 128 }]
}

/// Encodes a hardware-instanced mesh (`batch_index` in `0..64`, `instance_index` in `0..65_536`)
/// + selection flag into `Rgba8Unorm` bytes.
#[must_use]
pub fn encode_instance_id_rgba8(batch_index: u32, instance_index: u32, selected: bool) -> [u8; 4] {
    let r = u8::try_from(128 + batch_index.min(63)).unwrap_or(191);
    let inst = instance_index.min(65_535);
    let g = u8::try_from(inst & 0xFF).unwrap_or(0);
    let b = u8::try_from((inst >> 8) & 0xFF).unwrap_or(0);
    [r, g, b, if selected { 255 } else { 128 }]
}

/// Encodes a hardware-instanced 3D destruction debris chunk (`bucket_index` in `0..63`,
/// `admitted_index` in `0..65_536`) into `Rgba8Unorm` bytes (`R = 192..=254`, unselected `A = 128`).
#[must_use]
pub fn encode_debris_id_rgba8(bucket_index: u32, admitted_index: u32) -> [u8; 4] {
    encode_debris_id_rgba8_with_selection(bucket_index, admitted_index, false)
}

/// Encodes a hardware-instanced 3D destruction debris chunk (`bucket_index` in `0..63`,
/// `admitted_index` in `0..65_536`) + selection flag into `Rgba8Unorm` bytes (`R = 192..=254`).
#[must_use]
pub fn encode_debris_id_rgba8_with_selection(
    bucket_index: u32,
    admitted_index: u32,
    selected: bool,
) -> [u8; 4] {
    let r = u8::try_from(192 + bucket_index.min(62)).unwrap_or(254);
    let inst = admitted_index.min(65_535);
    let g = u8::try_from(inst & 0xFF).unwrap_or(0);
    let b = u8::try_from((inst >> 8) & 0xFF).unwrap_or(0);
    [r, g, b, if selected { 255 } else { 128 }]
}

/// Decodes an `Rgba8Unorm` pixel read back from `object_id_tex` into a [`GpuObjectPick3d`]
/// (`None` for empty background / sky `[0, 0, 0, 0]`).
#[must_use]
pub fn decode_object_id_rgba8(px: [u8; 4]) -> Option<GpuObjectPick3d> {
    if px[0] == 0 || px[0] == 255 || (65..128).contains(&px[0]) || px[3] < 64 {
        return None;
    }
    if px[0] < 128 {
        Some(GpuObjectPick3d::Item {
            item_index: u32::from(px[0] - 1),
        })
    } else if px[0] < 192 {
        let batch_index = u32::from(px[0] - 128);
        let instance_index = u32::from(px[1]) | (u32::from(px[2]) << 8);
        Some(GpuObjectPick3d::Instance {
            batch_index,
            instance_index,
        })
    } else {
        let bucket_index = u32::from(px[0] - 192);
        let admitted_index = u32::from(px[1]) | (u32::from(px[2]) << 8);
        Some(GpuObjectPick3d::Debris {
            bucket_index,
            admitted_index,
        })
    }
}

macro_rules! object_id_3d_wgsl {
    ($preamble:expr, $mat_bindings:expr, $mat_sampler:expr) => {
        concat!(
            $preamble,
            r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

struct ObjectIdPassUniform3d {
    selected_item_lo: u32,
    selected_item_hi: u32,
    selected_batch_lo: u32,
    selected_batch_hi: u32,
};

struct ObjectUniform3d {
    model: mat4x4<f32>,
    normal_c0_metallic: vec4<f32>,
    normal_c1_roughness: vec4<f32>,
    normal_c2_checker: vec4<f32>,
    base_color_tonemap: vec4<f32>,
    emissive_style: vec4<f32>,
    cel_params: vec4<f32>,
    outline_color_pad: vec4<f32>,
    texture_slots: vec4<u32>,
    uv_normal_params: vec4<f32>,
    pbr_ext: vec4<f32>,
    triplanar_phase_sharp: vec4<f32>,
};

struct ObjectTable3d {
    items: array<ObjectUniform3d, 64>,
};

struct SkinPalette3d {
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var<uniform> id_u: ObjectIdPassUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;
"#,
            $mat_bindings,
            r#"

struct IdVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) encoded_rgba: vec4<f32>,
    @location(1) rel_world_pos: vec3<f32>,
    @location(2) world_normal: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) object_index: u32,
    @location(5) clip_zw: vec2<f32>,
};

fn eval_id_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-4);
    let wn = weights / w_sum;
    let j0 = min(base + (joints_packed & 255u), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 255u), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 255u), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 255u), 63u);
    return skin_palette.joints[j0] * wn.x
         + skin_palette.joints[j1] * wn.y
         + skin_palette.joints[j2] * wn.z
         + skin_palette.joints[j3] * wn.w;
}

fn bit_is_set(lo: u32, hi: u32, idx: u32) -> bool {
    if (idx < 32u) {
        return (lo & (1u << idx)) != 0u;
    }
    if (idx < 64u) {
        return (hi & (1u << (idx - 32u))) != 0u;
    }
    return false;
}

@vertex
fn vs_object_id(
    @location(0) position: vec3<f32>,
    @location(1) pick_batch_id: u32,
    @location(2) pick_inst_id: u32,
    @location(3) object_index: u32,
    @location(4) normal: vec3<f32>,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
    @location(12) uv: vec2<f32>,
) -> IdVsOut {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_id_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    let skin_rot = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);

    var active_model = obj.model;
    var nmat = mat3x3<f32>(
        obj.normal_c0_metallic.xyz,
        obj.normal_c1_roughness.xyz,
        obj.normal_c2_checker.xyz,
    );
    var encoded = vec4<f32>(0.0);
    if (inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(inst_c0, inst_c1, inst_c2, inst_c3);
        let c0 = inst_c0.xyz;
        let c1 = inst_c1.xyz;
        let c2 = inst_c2.xyz;
        let cof0 = cross(c1, c2);
        let cof1 = cross(c2, c0);
        let cof2 = cross(c0, c1);
        let det_inst = dot(c0, cof0);
        let inv_det = select(1.0, 1.0 / det_inst, abs(det_inst) > 1e-8);
        nmat = mat3x3<f32>(cof0 * inv_det, cof1 * inv_det, cof2 * inv_det);
        let b_idx = min(pick_batch_id, 126u);
        let i_idx = min(pick_inst_id, 65535u);
        let sel = (inst_tint.w > 1.5) || bit_is_set(id_u.selected_batch_lo, id_u.selected_batch_hi, b_idx);
        let a_val = select(128.0 / 255.0, 1.0, sel);
        encoded = vec4<f32>(
            f32(128u + b_idx) / 255.0,
            f32(i_idx & 255u) / 255.0,
            f32((i_idx >> 8u) & 255u) / 255.0,
            a_val,
        );
    } else {
        let sel = bit_is_set(id_u.selected_item_lo, id_u.selected_item_hi, idx);
        let a_val = select(128.0 / 255.0, 1.0, sel);
        encoded = vec4<f32>(f32(idx + 1u) / 255.0, 0.0, 0.0, a_val);
    }

    let rel_world = active_model * (skin_mat * vec4<f32>(position, 1.0));
    let raw_n = nmat * (skin_rot * normal);
    let safe_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(raw_n), dot(raw_n, raw_n) > 1e-12);
    var out: IdVsOut;
    out.clip_pos = frame.view_proj * rel_world;
    out.encoded_rgba = encoded;
    out.rel_world_pos = rel_world.xyz;
    out.world_normal = safe_n;
    out.uv = uv;
    out.object_index = idx;
    out.clip_zw = vec2<f32>(out.clip_pos.z, out.clip_pos.w);
    return out;
}
"#,
            $mat_sampler,
            r#"
fn eval_id_alpha_cutout_passes(in: IdVsOut) -> bool {
    let obj = objects.items[in.object_index];
    let cutoff_milli = obj.texture_slots.w & 0xFFFFu;
    if (cutoff_milli > 0u) {
        let uv_scale_xy = vec2<f32>(obj.uv_normal_params.x, obj.uv_normal_params.z);
        let tex_uv = in.uv * uv_scale_xy + obj.cel_params.yz;
        var raw_a = sample_id_cutout_albedo_lod0(tex_uv, obj.texture_slots.x);
        let tri_scale = obj.pbr_ext.z;
        if (tri_scale > 0.0001) {
            let n_geom = normalize(in.world_normal);
            let tri_p = in.rel_world_pos * tri_scale + obj.triplanar_phase_sharp.xyz;
            let sharpness = clamp(obj.triplanar_phase_sharp.w, 1.0, 16.0);
            let bw_raw = pow(max(abs(n_geom), vec3<f32>(1e-4)), vec3<f32>(sharpness));
            let bw = bw_raw / max(bw_raw.x + bw_raw.y + bw_raw.z, 1e-4);
            raw_a = sample_id_cutout_albedo_lod0(tri_p.zy, obj.texture_slots.x) * bw.x
                + sample_id_cutout_albedo_lod0(tri_p.xz, obj.texture_slots.x) * bw.y
                + sample_id_cutout_albedo_lod0(tri_p.xy, obj.texture_slots.x) * bw.z;
        }
        let base_alpha = clamp(raw_a * obj.outline_color_pad.w, 0.0, 1.0);
        if (base_alpha < f32(cutoff_milli) * 0.001) {
            return false;
        }
    }
    return true;
}

@fragment
fn fs_object_id(in: IdVsOut) -> @location(0) vec4<f32> {
    if (!eval_id_alpha_cutout_passes(in)) {
        discard;
    }
    return in.encoded_rgba;
}

struct ObjectIdDepthFragOut {
    @location(0) encoded_id: vec4<f32>,
    @location(1) packed_depth: vec4<f32>,
};

@fragment
fn fs_object_id_and_depth(in: IdVsOut) -> ObjectIdDepthFragOut {
    if (!eval_id_alpha_cutout_passes(in)) {
        discard;
    }
    let w_safe = select(in.clip_zw.y, 1.0, abs(in.clip_zw.y) < 1e-12);
    let z_ndc = clamp(in.clip_zw.x / w_safe, 0.0, 1.0);
    let z_u24 = u32(clamp(floor(z_ndc * 16777215.0 + 0.5), 0.0, 16777215.0));
    let b0 = f32(z_u24 & 255u) / 255.0;
    let b1 = f32((z_u24 >> 8u) & 255u) / 255.0;
    let b2 = f32((z_u24 >> 16u) & 255u) / 255.0;
    var out: ObjectIdDepthFragOut;
    out.encoded_id = in.encoded_rgba;
    out.packed_depth = vec4<f32>(b0, b1, b2, 1.0);
    return out;
}
"#
        )
    };
}

/// GPU Object/Instance-ID + selection mask shader using bounded `@group(2)` material maps
/// (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
///
/// Honors GPU skeletal skinning, dynamic morph targets, hardware instancing (preserving original
/// pre-cull `pick_batch_id` & `pick_inst_id`), `AlphaMode3d::Mask` alpha-cutout discard (with UV
/// transform & triplanar projection), and `Material3d::double_sided`.
pub const OBJECT_ID_3D_WGSL: &str = object_id_3d_wgsl!(
    "",
    "@group(2) @binding(0) var albedo_tex: texture_2d<f32>;\n@group(2) @binding(1) var normal_tex: texture_2d<f32>;\n@group(2) @binding(2) var orm_tex: texture_2d<f32>;\n@group(2) @binding(3) var mat_sampler: sampler;\n@group(2) @binding(4) var emissive_tex: texture_2d<f32>;",
    r#"
fn sample_id_cutout_albedo_lod0(uv: vec2<f32>, _slot: u32) -> f32 {
    return textureSampleLevel(albedo_tex, mat_sampler, uv, 0.0).a;
}
"#
);

/// GPU Object/Instance-ID + selection mask shader using native `binding_array` (`Tier3NativeModern`).
pub const OBJECT_ID_BINDING_ARRAY_3D_WGSL: &str = object_id_3d_wgsl!(
    "enable wgpu_binding_array;\n",
    "@group(2) @binding(0) var mat_textures: binding_array<texture_2d<f32>, 32>;\n@group(2) @binding(1) var mat_sampler: sampler;",
    r#"
fn sample_id_cutout_albedo_lod0(uv: vec2<f32>, slot: u32) -> f32 {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).a;
}
"#
);

/// Screen-space 3D entity selection silhouette outline shader (`ShaderTier::WebGl2Compat`,
/// GLSL ES 3.00 clean).
///
/// Samples `object_id_tex` with nearest filtering across 8 radial neighbors at `outline_width_px`
/// so selected meshes get a crisp silhouette border (and optional subtle interior highlight tint)
/// while all non-outline / non-selected pixels pass through `ldr_tex` bit-identically.
pub const SELECTION_OUTLINE_3D_WGSL: &str = r#"
struct SelectionOutlineUniform3d {
    inv_wh_width_pad: vec4<f32>,
    outline_color: vec4<f32>,
    fill_tint: vec4<f32>,
};

@group(0) @binding(0) var ldr_tex: texture_2d<f32>;
@group(0) @binding(1) var object_id_tex: texture_2d<f32>;
@group(0) @binding(2) var nearest_samp: sampler;
@group(0) @binding(3) var<uniform> sel_u: SelectionOutlineUniform3d;

struct SelVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_selection_outline(@builtin(vertex_index) vid: u32) -> SelVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: SelVsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fn is_selected_at(uv: vec2<f32>) -> f32 {
    let clamped = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let id_px = textureSampleLevel(object_id_tex, nearest_samp, clamped, 0.0);
    return select(0.0, 1.0, id_px.a > 0.75);
}

fn sel_srgb_to_linear_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn sel_encode_output(srgb_rgba: vec4<f32>) -> vec4<f32> {
    if (sel_u.inv_wh_width_pad.w > 0.5) {
        return vec4<f32>(
            sel_srgb_to_linear_channel(srgb_rgba.r),
            sel_srgb_to_linear_channel(srgb_rgba.g),
            sel_srgb_to_linear_channel(srgb_rgba.b),
            srgb_rgba.a,
        );
    }
    return srgb_rgba;
}

fn eval_selection_outline_srgb(in: SelVsOut) -> vec4<f32> {
    let base = textureSampleLevel(ldr_tex, nearest_samp, in.uv, 0.0);
    let center_sel = is_selected_at(in.uv);
    let step = sel_u.inv_wh_width_pad.xy * sel_u.inv_wh_width_pad.z;
    let diag = step * 0.70710678;

    let n0 = is_selected_at(in.uv + vec2<f32>( step.x,  0.0));
    let n1 = is_selected_at(in.uv + vec2<f32>(-step.x,  0.0));
    let n2 = is_selected_at(in.uv + vec2<f32>( 0.0,  step.y));
    let n3 = is_selected_at(in.uv + vec2<f32>( 0.0, -step.y));
    let n4 = is_selected_at(in.uv + vec2<f32>( diag.x,  diag.y));
    let n5 = is_selected_at(in.uv + vec2<f32>(-diag.x,  diag.y));
    let n6 = is_selected_at(in.uv + vec2<f32>( diag.x, -diag.y));
    let n7 = is_selected_at(in.uv + vec2<f32>(-diag.x, -diag.y));
    let any_neighbor = max(max(max(n0, n1), max(n2, n3)), max(max(n4, n5), max(n6, n7)));

    if (center_sel < 0.5 && any_neighbor > 0.5) {
        let out_a = clamp(sel_u.outline_color.a, 0.0, 1.0);
        let rgb = mix(base.rgb, sel_u.outline_color.rgb, out_a);
        return vec4<f32>(rgb, base.a);
    }
    if (center_sel > 0.5 && sel_u.fill_tint.a > 0.001) {
        let tint_a = clamp(sel_u.fill_tint.a, 0.0, 1.0);
        let rgb = mix(base.rgb, sel_u.fill_tint.rgb, tint_a);
        return vec4<f32>(rgb, base.a);
    }
    return base;
}

@fragment
fn fs_selection_outline(in: SelVsOut) -> @location(0) vec4<f32> {
    return sel_encode_output(eval_selection_outline_srgb(in));
}

@fragment
fn fs_selection_outline_srgb_target(in: SelVsOut) -> @location(0) vec4<f32> {
    let srgb_rgba = eval_selection_outline_srgb(in);
    return vec4<f32>(
        sel_srgb_to_linear_channel(srgb_rgba.r),
        sel_srgb_to_linear_channel(srgb_rgba.g),
        sel_srgb_to_linear_channel(srgb_rgba.b),
        srgb_rgba.a,
    );
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_id_rgba8_encode_decode_roundtrips_items_instances_and_bitmasks() {
        assert_eq!(decode_object_id_rgba8([0, 0, 0, 0]), None);
        assert_eq!(decode_object_id_rgba8([0, 12, 34, 255]), None);

        for item_idx in [0u32, 1, 7, 31, 32, 63] {
            for sel in [false, true] {
                let px = encode_item_id_rgba8(item_idx, sel);
                assert_eq!(
                    decode_object_id_rgba8(px),
                    Some(GpuObjectPick3d::Item {
                        item_index: item_idx
                    })
                );
                assert_eq!(px[3] > 200, sel);
            }
        }
        for (batch_idx, inst_idx) in [(0u32, 0u32), (0, 47), (5, 1024), (63, 65_535)] {
            for sel in [false, true] {
                let px = encode_instance_id_rgba8(batch_idx, inst_idx, sel);
                assert_eq!(
                    decode_object_id_rgba8(px),
                    Some(GpuObjectPick3d::Instance {
                        batch_index: batch_idx,
                        instance_index: inst_idx
                    })
                );
                assert_eq!(px[3] > 200, sel);
            }
        }
        for bucket_idx in 0u32..16u32 {
            for admitted_idx in [0u32, 1, 255, 256, 1023, 2047] {
                for sel in [false, true] {
                    let px = encode_debris_id_rgba8_with_selection(bucket_idx, admitted_idx, sel);
                    let decoded = decode_object_id_rgba8(px).expect("debris ID decodes");
                    assert!(decoded.is_debris());
                    assert_eq!(px[3] > 200, sel);
                    assert_eq!(
                        decoded,
                        GpuObjectPick3d::Debris {
                            bucket_index: bucket_idx,
                            admitted_index: admitted_idx,
                        }
                    );
                }
            }
        }

        let mut s = SelectionOutline3dSettings::items(vec![0, 5, 33, 63]);
        s.selected_batches = vec![1, 40];
        assert!(s.is_active());
        let u = s.to_id_pass_uniform();
        assert_eq!(u.selected_item_lo, (1u32 << 0) | (1u32 << 5));
        assert_eq!(u.selected_item_hi, (1u32 << 1) | (1u32 << 31));
        assert_eq!(u.selected_batch_lo, 1u32 << 1);
        assert_eq!(u.selected_batch_hi, 1u32 << 8);
        assert_ne!(
            s.state_digest_u64(),
            SelectionOutline3dSettings::default().state_digest_u64()
        );

        let pk = PieceKey::new(0x0001_0000_0000_0009, 42);
        let pk_other = PieceKey::new(0x0002_0000_0000_0009, 42);
        let s_pk = SelectionOutline3dSettings::piece_keys(vec![pk]);
        assert!(s_pk.is_active());
        assert!(s_pk.is_piece_key_selected(Some(pk)));
        assert!(!s_pk.is_piece_key_selected(Some(pk_other)));
        assert!(!s_pk.is_piece_key_selected(None));

        let s_struct = SelectionOutline3dSettings::structures(vec![pk_other.structure]);
        assert!(s_struct.is_active());
        assert!(s_struct.is_piece_key_selected(Some(pk_other)));
        assert!(!s_struct.is_piece_key_selected(Some(pk)));
        assert_ne!(s_pk.state_digest_u64(), s_struct.state_digest_u64());

        let s_inst = SelectionOutline3dSettings::instances(vec![(2, 17)]);
        assert!(s_inst.is_active());
        assert!(s_inst.is_instance_selected(2, 17));
        assert!(!s_inst.is_instance_selected(2, 18));
    }
}
