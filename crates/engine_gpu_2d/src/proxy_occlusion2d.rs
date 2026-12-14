//! GPU 2.5D `ProxyMask2dPass` (`R8Unorm`, `BlendComponent::MAX`) and `OcclusionMap2dPass`
//! (`Rgba8Unorm` `1/16`-px height + `16`-bit caster group ID, `Depth16Unorm` strict
//! `CompareOp::Greater` tie-breaking) achieving `ADR-0007` §4 &
//! `engine_render::lighting::{gpu_proxy, occlusion_pass}` parity across WebGPU, WebGL2,
//! Vulkan, and OpenGL (`#![forbid(unsafe_code)]`, pointer-width clean, `+100 km` invariant).

use std::collections::{BTreeMap, HashMap};

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindGroupLayoutHandle, BindingKind, BindingResource, BlendComponent,
    BlendFactor, BlendMode, BlendOperation, BlendState, BufferDesc, BufferHandle, BufferUsage,
    ClearColor, ColorAttachment, ColorTargetState, CompareOp, CullMode, DepthAttachment, DepthBias,
    DepthState, FilterMode, FrameEncoder, GpuDevice, GpuError, GpuTier, LoadOp, PrimitiveTopology,
    RenderPassDesc, RenderPipelineDesc, RenderPipelineHandle, SamplerDesc, SamplerHandle,
    ShaderDesc, ShaderHandle, ShaderStages, StoreOp, TextureDesc, TextureFormat, TextureHandle,
    TextureUsage, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::encode_copies::{EncodeCopies, EncodeSet};
use crate::light_proxy2d::{
    GableAxis2d, LightProxy2d, LightingSettings2d, PartShape2d, ProxyPart2d, luma709_2d,
    part_aabb_2d,
};
use crate::lighting_25d::{
    ContactGeometry2d, IRect2d, LightGroup2d, LitMode2d, LitSurface2d, contact_from_footprint_2d,
    footprint_x_2d, occlusion_map_rect_2d, part_cutoff_2d,
};
use crate::look2d::LookQuality2d;
use crate::oblique::{
    ExpandedObliqueMeshBatch2d, GpuObliqueVertex2d, ObliqueMeshInput2d,
    expand_oblique_mesh_inputs_2d,
};
use crate::shadow2d::{OpaqueBounds2d, ShadowSettings2d, pillow_ellipse_rows_2d};
use crate::sort_key::RenderLayer2d;
use crate::world_space::shadow_offset_per_height_2d;

/// Maximum `ProxyInstance2d` records drawn in a single pass invocation (`65,536` parts = `8 MiB`).
pub const MAX_PROXY_INSTANCES_2D: usize = 65_536;

/// Maximum contact-ellipse row quads drawn in a single `ProxyMask2dPass` invocation.
pub const MAX_PROXY_CONTACT_QUADS_2D: usize = 65_536;

/// Reserved 16-bit occlusion-map caster group ID for oblique 2.5D meshes (`0` = empty background,
/// `1..=0xfffe` = dense sprite/light-group IDs).
pub const OBLIQUE_MESH_CASTER_GROUP_2D: u16 = 0xffff;

/// Up to two shadow-casting directional lights `(stable_id, shadow_offset_per_height)` ranked by
/// descending Rec. 709 energy (`engine_render::lighting::gpu_proxy::ShadowLights` parity).
pub type ShadowLights2d = [Option<(u64, [f32; 2])>; 2];

/// Extracted directional light candidate for [`select_shadow_lights_2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExtractedDirectionalLight2d {
    /// Deterministic entity/light ID (breaks equal-energy ties in favor of smaller `stable_id`).
    pub stable_id: u64,
    /// Direction vector **toward** the light in `(X, Y, H)` lighting space.
    pub direction: [f32; 3],
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Linear light intensity.
    pub intensity: f32,
    /// Eligible to cast directional shadows.
    pub shadows: bool,
}

/// Selects up to two shadow-casting directional lights ranked by Rec. 709 energy
/// `luma709_2d(color) * intensity`, clamping minimum shadow elevation and quantizing shadow angle
/// (`engine_render::lighting::gpu_proxy::shadow_lights` parity).
#[must_use]
pub fn select_shadow_lights_2d(
    directionals: &[ExtractedDirectionalLight2d],
    settings: &LightingSettings2d,
) -> ShadowLights2d {
    let mut sorted: Vec<ExtractedDirectionalLight2d> = directionals.to_vec();
    sorted.sort_by_key(|l| l.stable_id);

    let mut ranked: ShadowLights2d = [None, None];
    let mut scores = [f64::NEG_INFINITY; 2];
    let elevation = if settings.min_shadow_elevation_deg.is_finite() {
        settings.min_shadow_elevation_deg.clamp(0.01, 90.0)
    } else {
        50.0
    };
    let limit = if (elevation - 90.0).abs() <= f32::EPSILON {
        0.0_f64
    } else {
        1.0 / f64::from(elevation).to_radians().tan()
    };
    let step_rad = if settings.shadow_step_deg.is_finite() && settings.shadow_step_deg > 0.0 {
        Some(f64::from(settings.shadow_step_deg).to_radians())
    } else {
        None
    };

    for light in &sorted {
        if !light.shadows || !light.intensity.is_finite() || light.intensity <= 0.0 {
            continue;
        }
        let Some(raw_d) = shadow_offset_per_height_2d(light.direction) else {
            continue;
        };
        let energy = f64::from(luma709_2d(light.color)) * f64::from(light.intensity);
        if !energy.is_finite() || energy <= 0.0 || energy <= scores[1] {
            continue;
        }
        let mut dx = f64::from(raw_d[0]);
        let mut dy = f64::from(raw_d[1]);
        let len = dx.hypot(dy);
        if len > 0.0 {
            if let Some(step) = step_rad {
                let angle = (dy.atan2(dx) / step).round() * step;
                let clamped_len = len.min(limit);
                dx = angle.cos() * clamped_len;
                dy = angle.sin() * clamped_len;
            } else if len > limit {
                let scale = limit / len;
                dx *= scale;
                dy *= scale;
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let d = [dx as f32, dy as f32];
        let slot = if energy > scores[0] {
            ranked[1] = ranked[0];
            scores[1] = scores[0];
            0
        } else {
            1
        };
        scores[slot] = energy;
        ranked[slot] = Some((light.stable_id, d));
    }
    ranked
}

/// Reduced-motion directional shadow direction cache (`engine_render::lighting::gpu_proxy::ShadowDirections` parity).
///
/// When `reduced_motion_period` is `Some(period)`, live light intensities still select which sun or
/// moon wins, while each light's projected shadow offset `d` remains frozen for that period.
#[derive(Debug, Default, Clone)]
pub struct ShadowDirections2d {
    period: Option<i64>,
    frozen: HashMap<u64, [f32; 2]>,
}

impl ShadowDirections2d {
    /// Selects up to two active shadow-casting lights, applying `reduced_motion_period` direction
    /// freezing when active.
    pub fn select(
        &mut self,
        directionals: Option<&[ExtractedDirectionalLight2d]>,
        settings: &LightingSettings2d,
        reduced_motion_period: Option<i64>,
    ) -> ShadowLights2d {
        if self.period != reduced_motion_period || directionals.is_none() {
            self.frozen.clear();
            self.period = reduced_motion_period;
        }
        let Some(dirs) = directionals else {
            return [None; 2];
        };
        let mut lights = select_shadow_lights_2d(dirs, settings);
        if reduced_motion_period.is_some() {
            self.frozen
                .retain(|&id, _| dirs.iter().any(|l| l.stable_id == id));
            for (id, d) in lights.iter_mut().flatten() {
                *d = *self.frozen.entry(*id).or_insert(*d);
            }
        }
        lights
    }
}

/// Fits an asymmetric [`IRect2d`] occlusion map within `max_texture_dim` by binary-searching a
/// `[0.0, 1.0]` scale on `offset` (raising effective light elevation) when needed
/// (`engine_render::lighting::occlusion_pass::fit_map` parity).
///
/// Returns `Some((rect, effective_offset, elevation_adjusted))` or `None` if even a vertical ray
/// (`offset = [0, 0]`) exceeds `max_texture_dim` or `view` is empty.
#[must_use]
pub fn fit_occlusion_map_2d(
    view: IRect2d,
    receiver_height: f64,
    offset: [f32; 2],
    max_texture_dim: u32,
) -> Option<(IRect2d, [f32; 2], bool)> {
    if max_texture_dim == 0
        || !receiver_height.is_finite()
        || !offset[0].is_finite()
        || !offset[1].is_finite()
    {
        return None;
    }
    let clean_height = receiver_height.max(0.0);
    let at = |scale: f32| {
        occlusion_map_rect_2d([offset[0] * scale, offset[1] * scale], clean_height, view)
    };
    let fits = |r: IRect2d| {
        let w = i64::from(r.x1) - i64::from(r.x0);
        let h = i64::from(r.y1) - i64::from(r.y0);
        w > 0 && h > 0 && w <= i64::from(max_texture_dim) && h <= i64::from(max_texture_dim)
    };
    let full = at(1.0);
    if fits(full) {
        return Some((full, offset, false));
    }
    if !fits(at(0.0)) {
        return None;
    }
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..24 {
        let mid = (lo + hi) * 0.5;
        if fits(at(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some((at(lo), [offset[0] * lo, offset[1] * lo], true))
}

/// Disjoint caster group namespace (`LightGroup2d(u32)` vs standalone entity `stable_id: u64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CasterGroupKey2d {
    /// Explicit shared multi-sprite group key ([`LightGroup2d`]).
    Group(u32),
    /// Per-entity `stable_id` for standalone sprites.
    Entity(u64),
}

/// Assigns deterministic dense 16-bit occlusion-map group IDs (`1..=0xfffe`; `0` = empty,
/// `0xffff` = oblique mesh reserved, excess keys beyond `0xfffe` stay `0` rather than wrapping).
#[must_use]
pub fn assign_dense_caster_groups_2d(
    keys: impl IntoIterator<Item = CasterGroupKey2d>,
) -> BTreeMap<CasterGroupKey2d, u16> {
    let mut map = BTreeMap::new();
    for k in keys {
        map.insert(k, 0_u16);
    }
    for (i, val) in map.values_mut().take(0xfffe).enumerate() {
        *val = u16::try_from(i + 1).unwrap_or(0xfffe);
    }
    map
}

/// Builds the 2-part implicit proxy fallback (`Silhouette` carved slab + foot `Ellipsoid`) for a
/// sprite with a legacy `ShadowCaster` and no explicit [`LightProxy2d`]
/// (`engine_render::lighting::gpu_proxy::implicit_parts` parity).
#[must_use]
pub fn implicit_proxy_parts_2d(
    bounds: OpaqueBounds2d,
    pivot_px: [f32; 2],
    alpha_cutoff: f32,
) -> [ProxyPart2d; 2] {
    #[allow(clippy::cast_precision_loss)]
    let min_x = bounds.min_px[0] as f32;
    #[allow(clippy::cast_precision_loss)]
    let min_y = bounds.min_px[1] as f32;
    #[allow(clippy::cast_precision_loss)]
    let max_x = bounds.max_px[0] as f32;
    #[allow(clippy::cast_precision_loss)]
    let max_y = bounds.max_px[1] as f32;

    let x0 = min_x - pivot_px[0];
    let x1 = max_x - pivot_px[0];
    let sole = (pivot_px[1] - max_y).max(0.0);
    let top = (pivot_px[1] - min_y).max(sole + 1.0);
    let radius = ((x1 - x0) * 0.25).max(0.5);
    [
        ProxyPart2d::new(PartShape2d::Silhouette {
            plane_y: 0.0,
            thickness: 1.0,
            x: [x0, x1],
            h: [sole, top],
            alpha_cutoff,
        }),
        ProxyPart2d::new(PartShape2d::Ellipsoid {
            center: [(x0 + x1) * 0.5, -0.5, sole + 0.5],
            radii: [radius, 0.5, 0.5],
        }),
    ]
}

/// `128`-byte (`8 × vec4<f32>`) per-part GPU vertex-instance payload shared by [`ProxyMask2dPass`]
/// and [`OcclusionMap2dPass`] (`engine_render::lighting::gpu_proxy::Instance` byte-layout parity).
///
/// `bounds` and `foot_scale[0..2]` are stored relative to the pass's `f64` world origin so
/// `+100,000`-px world coordinates preserve sub-pixel `f32` precision identically to `(0, 0)`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ProxyInstance2d {
    /// Origin-relative `[min_x, min_y, max_x, max_y]` conservative swept world-pixel AABB.
    pub bounds: [f32; 4],
    /// `[rel_foot_x, rel_foot_y, scale_x, scale_y]`.
    pub foot_scale: [f32; 4],
    /// `[-offset_x * scale_y / scale_x, -offset_y, bias_or_depth_range, carve_cutoff_or_neg1]`.
    pub ray_bias: [f32; 4],
    /// Shape parameters `a.xyz` + shape tag `a.w` (`0=Box/Silhouette, 1=Gable, 2=Cylinder, 3=Ellipsoid, 4=Capsule`).
    pub a: [f32; 4],
    /// Shape parameters `b.xyz` + `f32::from(group_u16)` in `b.w`.
    pub b: [f32; 4],
    /// Gable roof plane coefficients `[k, c0, c1, axis_is_x]` rounded from `f64` (`[0; 4]` otherwise).
    pub roof: [f32; 4],
    /// Source sprite rectangle `[x, y, width, height]` in texture texels.
    pub source: [f32; 4],
    /// `[unflipped_pivot_x, unflipped_pivot_y, texel_scale, palette_row]`.
    pub art: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ProxyInstance2d>() == 128);
};

impl ProxyInstance2d {
    /// Vertex buffer layout (`stride = 128`, `VertexStepMode::Instance`, `@location(0..=7)` `Float32x4`).
    #[must_use]
    pub fn vertex_layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 128,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 0,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 1,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 2,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 48,
                    shader_location: 3,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 64,
                    shader_location: 4,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 80,
                    shader_location: 5,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 96,
                    shader_location: 6,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 112,
                    shader_location: 7,
                },
            ],
        }
    }

    /// Packs `shape` into `[a, b, roof]` (`b[3] = 0.0`), computing Gable roof slopes in `f64`
    /// (`engine_render::lighting::gpu_proxy::Instance::shape_words` bit-exact parity).
    #[must_use]
    pub fn shape_words(shape: &PartShape2d) -> [[f32; 4]; 3] {
        let mut roof = [0.0_f32; 4];
        let (a, b) = match *shape {
            PartShape2d::Box { min, max } => {
                ([min[0], min[1], min[2], 0.0], [max[0], max[1], max[2], 0.0])
            }
            PartShape2d::Silhouette {
                plane_y,
                thickness,
                x,
                h,
                ..
            } => {
                #[allow(clippy::cast_possible_truncation)]
                let y0 = (f64::from(plane_y) - f64::from(thickness)) as f32;
                ([x[0], y0, h[0], 0.0], [x[1], plane_y, h[1], 0.0])
            }
            PartShape2d::Gable {
                min,
                max,
                eave,
                ridge,
                axis,
            } => {
                let idx = usize::from(axis == GableAxis2d::X);
                let (lo, hi) = (f64::from(min[idx]), f64::from(max[idx]));
                let half = (hi - lo) * 0.5;
                let center = (hi + lo) * 0.5;
                let k = if half.abs() > 1e-12 {
                    (f64::from(ridge) - f64::from(eave)) / half
                } else {
                    0.0
                };
                #[allow(clippy::cast_possible_truncation)]
                {
                    roof = [
                        k as f32,
                        (f64::from(ridge) + k * center) as f32,
                        (f64::from(ridge) - k * center) as f32,
                        if idx == 1 { 1.0 } else { 0.0 },
                    ];
                }
                ([min[0], min[1], 0.0, 1.0], [max[0], max[1], ridge, 0.0])
            }
            PartShape2d::Cylinder { center, radii, h } => (
                [center[0], center[1], h[0], 2.0],
                [radii[0], radii[1], h[1], 0.0],
            ),
            PartShape2d::Ellipsoid { center, radii } => (
                [center[0], center[1], center[2], 3.0],
                [radii[0], radii[1], radii[2], 0.0],
            ),
            PartShape2d::Capsule { center, radius, h } => (
                [center[0], center[1], h[0], 4.0],
                [radius, radius, h[1], 0.0],
            ),
        };
        [a, b, roof]
    }
}

/// `32`-byte (`2 × vec4<f32>`) per-row contact-ellipse instance drawn into [`ProxyMask2dPass`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ProxyContactInstance2d {
    /// Origin-relative `[x, y, width, height]` in world pixels.
    pub rect: [f32; 4],
    /// `[alpha, 0, 0, 0]`.
    pub alpha_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ProxyContactInstance2d>() == 32);
};

impl ProxyContactInstance2d {
    fn vertex_layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 32,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 0,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 1,
                },
            ],
        }
    }
}

/// `32`-byte (`2 × vec4`) uniform binding (`@group(0) @binding(0)`) for [`PROXY_OCCLUSION_RGBA_2D_WGSL`]
/// and [`PROXY_OCCLUSION_PALETTE_2D_WGSL`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ProxyViewUniform2d {
    /// `[scene_zoom, art_zoom, 2.0 / target_w, 2.0 / target_h]`.
    pub zoom_inv_target: [f32; 4],
    /// `[origin_rem_x, origin_rem_y, density, 0]`.
    pub grid_meta: [i32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ProxyViewUniform2d>() == 32);
};

/// Sprite texture source for a 2.5D shadow/occlusion caster.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProxySpriteSource2d {
    /// Direct RGBA8 sprite texture (`textureLoad(..., 0).a`).
    Rgba {
        /// Resident `Rgba8Unorm` / `Rgba8UnormSrgb` texture handle (`TextureUsage::SAMPLED`).
        texture: TextureHandle,
    },
    /// Indexed `R8Unorm` slot texture + `Rgba8Unorm` palette strip (`palette_row`).
    IndexedPalette {
        /// Resident `R8Unorm` index texture handle (`TextureUsage::SAMPLED`).
        index_texture: TextureHandle,
        /// Resident `Rgba8Unorm` / `Rgba8UnormSrgb` palette texture handle (`TextureUsage::SAMPLED`).
        palette_texture: TextureHandle,
        /// Palette strip row index (`0`-based).
        palette_row: u32,
    },
}

/// Input sprite caster/receiver descriptor for [`ProxyMask2dPass`] and [`OcclusionMap2dPass`].
#[derive(Debug, Clone)]
pub struct ProxyCasterInput2d {
    /// Deterministic entity/sprite ID (controls tie-breaking order in `OcclusionMap2dPass`).
    pub stable_id: u64,
    /// Optional shared multi-sprite group key ([`LightGroup2d`]).
    pub group_key: Option<LightGroup2d>,
    /// RGBA or indexed-palette GPU texture source (used when any casting part is carved).
    pub source: ProxySpriteSource2d,
    /// Source frame `[x, y, width, height]` in texture texels.
    pub source_rect: [u32; 4],
    /// `f64` world-space pivot/foot translation `[x, y]` in world pixels (`+100 km`-safe).
    pub translation_world: [f64; 2],
    /// Positive texel scale `[linear.x_axis.x, linear.y_axis.y]` (`1.0, 1.0` default).
    pub scale_xy: [f32; 2],
    /// Off-diagonal rotation component `linear.x_axis.y` (casters with `!= 0.0` are skipped,
    /// while foliage sway shear in `linear.y_axis.x` is intentionally ignored!).
    pub rotation_x_y: f32,
    /// Unflipped authored pivot `[px, py]` in source-frame texels.
    pub pivot_px: [f32; 2],
    /// Horizontal mirror flag (negates proxy X scale while keeping authored `pivot_px` in `art.xy`).
    pub flip_x: bool,
    /// Vertical mirror flag (`true` skips 2.5D proxy casting, matching `engine_render::lighting::occlusion_pass`).
    pub flip_y: bool,
    /// Sprite tint alpha (`<= 0.0` skips casting and contact ellipses).
    pub tint_alpha: f32,
    /// Explicit convex 3D [`LightProxy2d`] (`None` falls back to `implicit_caster` if present).
    pub proxy: Option<LightProxy2d>,
    /// Legacy `(OpaqueBounds2d, alpha_cutoff)` fallback expanded via [`implicit_proxy_parts_2d`]
    /// when `proxy` is `None`.
    pub implicit_caster: Option<(OpaqueBounds2d, f32)>,
    /// Receiver surface settings (drives `receiver_height` calculation for `fit_occlusion_map_2d`).
    pub surface: LitSurface2d,
    /// Render layer (for `LitMode2d::resolve`).
    pub layer: RenderLayer2d,
    /// Emit ground contact-occlusion Pillow ellipse rows into [`ProxyMask2dPass`].
    pub contact: bool,
}

impl ProxyCasterInput2d {
    /// Convenience constructor for an unrotated, unflipped `1x`-scale RGBA sprite with an explicit
    /// [`LightProxy2d`] at whole or sub-pixel `foot_world`.
    #[must_use]
    pub fn rgba_proxy(
        stable_id: u64,
        texture: TextureHandle,
        size_px: [u32; 2],
        pivot_px: [f32; 2],
        foot_world: [f64; 2],
        proxy: LightProxy2d,
    ) -> Self {
        Self {
            stable_id,
            group_key: None,
            source: ProxySpriteSource2d::Rgba { texture },
            source_rect: [0, 0, size_px[0], size_px[1]],
            translation_world: foot_world,
            scale_xy: [1.0, 1.0],
            rotation_x_y: 0.0,
            pivot_px,
            flip_x: false,
            flip_y: false,
            tint_alpha: 1.0,
            proxy: Some(proxy),
            implicit_caster: None,
            surface: LitSurface2d::default(),
            layer: RenderLayer2d::ACTORS,
            contact: true,
        }
    }
}

/// Shared `ShaderTier::WebGl2Compat` (GLSL ES 3.00 clean) WGSL source for RGBA `ProxyMask2dPass`
/// (`vs_proxy` + `fs_proxy_mask`), contact ellipses (`vs_contact` + `fs_contact`), and
/// `OcclusionMap2dPass` (`vs_proxy` + `fs_occlusion`).
pub const PROXY_OCCLUSION_RGBA_2D_WGSL: &str = r#"
struct ProxyViewUniform2d {
    zoom_inv_target: vec4<f32>,
    grid_meta: vec4<i32>,
};

@group(0) @binding(0) var<uniform> proxy_view: ProxyViewUniform2d;
@group(1) @binding(0) var sprite_texture: texture_2d<f32>;

struct ProxyInstance {
    @location(0) bounds: vec4<f32>,
    @location(1) foot_scale: vec4<f32>,
    @location(2) ray_bias: vec4<f32>,
    @location(3) a: vec4<f32>,
    @location(4) b: vec4<f32>,
    @location(5) roof: vec4<f32>,
    @location(6) source: vec4<f32>,
    @location(7) art: vec4<f32>,
};

struct ProxyVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) foot_scale: vec4<f32>,
    @location(1) @interpolate(flat) ray_bias: vec4<f32>,
    @location(2) @interpolate(flat) a: vec4<f32>,
    @location(3) @interpolate(flat) b: vec4<f32>,
    @location(4) @interpolate(flat) roof: vec4<f32>,
    @location(5) @interpolate(flat) source: vec4<f32>,
    @location(6) @interpolate(flat) art: vec4<f32>,
    @location(7) target_px: vec2<f32>,
};

fn intersect_iv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(max(a.x, b.x), min(a.y, b.y));
}

fn slab_iv(o: f32, d: f32, lo: f32, hi: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o >= lo && o <= hi) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let entry = (lo - o) / d;
    let exit_t = (hi - o) / d;
    return vec2<f32>(min(entry, exit_t), max(entry, exit_t));
}

fn halfspace_iv(o: f32, d: f32, c: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o <= c) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let t = (c - o) / d;
    if (d > 0.0) {
        return vec2<f32>(-1.0e30, t);
    }
    return vec2<f32>(t, 1.0e30);
}

fn quadratic_iv(a: f32, b: f32, c: f32) -> vec2<f32> {
    let disc = b * b - 4.0 * a * c;
    if (disc < 0.0) {
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s) / (2.0 * a);
}

fn ellipsoid_iv(o: vec3<f32>, d: vec3<f32>, center: vec3<f32>, radii: vec3<f32>) -> vec2<f32> {
    let p = (o - center) / radii;
    let v = d / radii;
    return quadratic_iv(dot(v, v), 2.0 * dot(p, v), dot(p, p) - 1.0);
}

fn cylinder_iv(o: vec3<f32>, d: vec3<f32>, center: vec2<f32>, radii: vec2<f32>, h: vec2<f32>) -> vec2<f32> {
    let p = (o.xy - center) / radii;
    let v = d.xy / radii;
    let a = dot(v, v);
    let c = dot(p, p) - 1.0;
    let caps = slab_iv(o.z, d.z, h.x, h.y);
    if (a <= 1.0e-12) {
        if (c <= 0.0) {
            return caps;
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    return intersect_iv(caps, quadratic_iv(a, 2.0 * dot(p, v), c));
}

fn shape_interval(o: vec3<f32>, d: vec3<f32>, a: vec4<f32>, b: vec4<f32>, roof: vec4<f32>) -> vec2<f32> {
    let tag = i32(floor(a.w + 0.5));
    if (tag == 0 || tag == 1) {
        var t = intersect_iv(slab_iv(o.x, d.x, a.x, b.x), slab_iv(o.y, d.y, a.y, b.y));
        t = intersect_iv(t, slab_iv(o.z, d.z, a.z, b.z));
        if (tag == 1) {
            var axis_o = o.x;
            var axis_d = d.x;
            if (roof.w >= 0.5) {
                axis_o = o.y;
                axis_d = d.y;
            }
            t = intersect_iv(t, halfspace_iv(roof.x * axis_o + o.z, roof.x * axis_d + d.z, roof.y));
            t = intersect_iv(t, halfspace_iv(-roof.x * axis_o + o.z, -roof.x * axis_d + d.z, roof.z));
        }
        return t;
    }
    if (tag == 2) {
        return cylinder_iv(o, d, a.xy, b.xy, vec2<f32>(a.z, b.z));
    }
    if (tag == 3) {
        return ellipsoid_iv(o, d, a.xyz, b.xyz);
    }
    let neck = b.z - b.x;
    let cap = intersect_iv(
        ellipsoid_iv(o, d, vec3<f32>(a.xy, neck), vec3<f32>(b.x)),
        halfspace_iv(-o.z, -d.z, -max(neck, a.z)),
    );
    if (neck <= a.z) {
        return cap;
    }
    let body = cylinder_iv(o, d, a.xy, vec2<f32>(b.x, b.x), vec2<f32>(a.z, neck));
    if (cap.x > cap.y) {
        return body;
    }
    if (body.x > body.y) {
        return cap;
    }
    return vec2<f32>(min(cap.x, body.x), max(cap.y, body.y));
}

fn shadow_div_euclid(a: i32, b: i32) -> i32 {
    let d = max(b, 1);
    let q = a / d;
    if (a - q * d < 0) {
        return q - 1;
    }
    return q;
}

@vertex
fn vs_proxy(@builtin(vertex_index) idx: u32, p: ProxyInstance) -> ProxyVertex {
    let corner = vec2<f32>(f32(idx & 1u), f32((idx >> 1u) & 1u));
    let rel_world = mix(p.bounds.xy, p.bounds.zw, corner);
    let scene_zoom = max(proxy_view.zoom_inv_target.x, 1.0);
    let target_px = rel_world * scene_zoom;
    let ndc_x = target_px.x * proxy_view.zoom_inv_target.z - 1.0;
    let ndc_y = 1.0 - target_px.y * proxy_view.zoom_inv_target.w;

    var out: ProxyVertex;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.foot_scale = p.foot_scale;
    out.ray_bias = p.ray_bias;
    out.a = p.a;
    out.b = p.b;
    out.roof = p.roof;
    out.source = p.source;
    out.art = p.art;
    out.target_px = target_px;
    return out;
}

fn proxy_ray_origin(p: ProxyVertex) -> vec3<f32> {
    let rel_target = vec2<i32>(floor(p.target_px));
    let d = max(proxy_view.grid_meta.z, 1);
    let art_x = shadow_div_euclid(proxy_view.grid_meta.x + rel_target.x, d);
    let art_y = shadow_div_euclid(proxy_view.grid_meta.y + rel_target.y, d);
    let art_zoom = max(proxy_view.zoom_inv_target.y, 1.0);
    let rel_world = (vec2<f32>(f32(art_x), f32(art_y)) + vec2<f32>(0.5, 0.5)) / art_zoom;
    return vec3<f32>((rel_world - p.foot_scale.xy) / p.foot_scale.zw, 0.0);
}

fn chord_texel(p: ProxyVertex, point: vec3<f32>) -> vec2<i32> {
    let local_pt = vec2<f32>(point.x, point.y - point.z);
    return vec2<i32>(floor(p.art.xy + local_pt / max(p.art.z, 1.0e-4)));
}

fn covers_frame(texel: vec2<i32>, p: ProxyVertex) -> bool {
    return texel.x >= 0 && texel.y >= 0 && texel.x < i32(p.source.z) && texel.y < i32(p.source.w);
}

fn proxy_chord(p: ProxyVertex, o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let t = shape_interval(o, d, p.a, p.b, p.roof);
    return vec2<f32>(max(t.x, 0.0), t.y);
}

fn height_rgba(p: ProxyVertex, o: vec3<f32>, d: vec3<f32>, t: vec2<f32>) -> f32 {
    if (t.y < t.x) {
        return -1.0;
    }
    if (p.ray_bias.w < 0.0) {
        return t.y;
    }
    let src_origin = vec2<i32>(i32(p.source.x), i32(p.source.y));
    for (var i: i32 = 7; i >= 0; i = i - 1) {
        let h = t.x + (t.y - t.x) * ((f32(i) + 0.5) / 8.0);
        let texel = chord_texel(p, o + d * h);
        if (covers_frame(texel, p)) {
            let alpha = textureLoad(sprite_texture, src_origin + texel, 0).a;
            if (alpha > p.ray_bias.w) {
                return h;
            }
        }
    }
    return -1.0;
}

@fragment
fn fs_proxy_mask(p: ProxyVertex) -> @location(0) vec4<f32> {
    let o = proxy_ray_origin(p);
    let d = vec3<f32>(p.ray_bias.xy, 1.0);
    let h = height_rgba(p, o, d, proxy_chord(p, o, d));
    if (h * p.foot_scale.w <= p.ray_bias.z) {
        discard;
    }
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}

struct MapFragment {
    @location(0) packed: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_occlusion(p: ProxyVertex) -> MapFragment {
    let o = proxy_ray_origin(p);
    let d = vec3<f32>(p.ray_bias.xy, 1.0);
    let local_height = height_rgba(p, o, d, proxy_chord(p, o, d));
    let z = local_height * p.foot_scale.w;
    if (z <= 0.0) {
        discard;
    }
    let word = u32(clamp(floor(z * 16.0 + 0.5), 0.0, 65535.0));
    let id = u32(clamp(floor(p.b.w + 0.5), 0.0, 65535.0));
    var out: MapFragment;
    out.packed = vec4<f32>(
        f32(word & 255u) / 255.0,
        f32((word >> 8u) & 255u) / 255.0,
        f32(id & 255u) / 255.0,
        f32((id >> 8u) & 255u) / 255.0,
    );
    out.depth = clamp(z / max(p.ray_bias.z, 1.0), 1.0 / 65535.0, 1.0);
    return out;
}

struct ContactInstance {
    @location(0) rect: vec4<f32>,
    @location(1) alpha_pad: vec4<f32>,
};

struct ContactVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) alpha: f32,
};

@vertex
fn vs_contact(@builtin(vertex_index) idx: u32, c: ContactInstance) -> ContactVertex {
    let corner = vec2<f32>(f32(idx & 1u), f32((idx >> 1u) & 1u));
    let rel_world = c.rect.xy + c.rect.zw * corner;
    let scene_zoom = max(proxy_view.zoom_inv_target.x, 1.0);
    let target_px = rel_world * scene_zoom;
    let ndc_x = target_px.x * proxy_view.zoom_inv_target.z - 1.0;
    let ndc_y = 1.0 - target_px.y * proxy_view.zoom_inv_target.w;

    var out: ContactVertex;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.alpha = clamp(c.alpha_pad.x, 0.0, 1.0);
    return out;
}

@fragment
fn fs_contact(in: ContactVertex) -> @location(0) vec4<f32> {
    if (in.alpha <= 0.0) {
        discard;
    }
    return vec4<f32>(in.alpha, in.alpha, in.alpha, in.alpha);
}
"#;

/// Indexed-palette (`R8Unorm` slot + `Rgba8Unorm` palette strip) `ShaderTier::WebGl2Compat`
/// WGSL source for `ProxyMask2dPass` (`fs_proxy_palette`) and `OcclusionMap2dPass`
/// (`fs_occlusion_palette`).
pub const PROXY_OCCLUSION_PALETTE_2D_WGSL: &str = r#"
struct ProxyViewUniform2d {
    zoom_inv_target: vec4<f32>,
    grid_meta: vec4<i32>,
};

@group(0) @binding(0) var<uniform> proxy_view: ProxyViewUniform2d;
@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var palette_texture: texture_2d<f32>;

struct ProxyInstance {
    @location(0) bounds: vec4<f32>,
    @location(1) foot_scale: vec4<f32>,
    @location(2) ray_bias: vec4<f32>,
    @location(3) a: vec4<f32>,
    @location(4) b: vec4<f32>,
    @location(5) roof: vec4<f32>,
    @location(6) source: vec4<f32>,
    @location(7) art: vec4<f32>,
};

struct ProxyVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) foot_scale: vec4<f32>,
    @location(1) @interpolate(flat) ray_bias: vec4<f32>,
    @location(2) @interpolate(flat) a: vec4<f32>,
    @location(3) @interpolate(flat) b: vec4<f32>,
    @location(4) @interpolate(flat) roof: vec4<f32>,
    @location(5) @interpolate(flat) source: vec4<f32>,
    @location(6) @interpolate(flat) art: vec4<f32>,
    @location(7) target_px: vec2<f32>,
};

fn intersect_iv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(max(a.x, b.x), min(a.y, b.y));
}

fn slab_iv(o: f32, d: f32, lo: f32, hi: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o >= lo && o <= hi) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let entry = (lo - o) / d;
    let exit_t = (hi - o) / d;
    return vec2<f32>(min(entry, exit_t), max(entry, exit_t));
}

fn halfspace_iv(o: f32, d: f32, c: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o <= c) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let t = (c - o) / d;
    if (d > 0.0) {
        return vec2<f32>(-1.0e30, t);
    }
    return vec2<f32>(t, 1.0e30);
}

fn quadratic_iv(a: f32, b: f32, c: f32) -> vec2<f32> {
    let disc = b * b - 4.0 * a * c;
    if (disc < 0.0) {
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s) / (2.0 * a);
}

fn ellipsoid_iv(o: vec3<f32>, d: vec3<f32>, center: vec3<f32>, radii: vec3<f32>) -> vec2<f32> {
    let p = (o - center) / radii;
    let v = d / radii;
    return quadratic_iv(dot(v, v), 2.0 * dot(p, v), dot(p, p) - 1.0);
}

fn cylinder_iv(o: vec3<f32>, d: vec3<f32>, center: vec2<f32>, radii: vec2<f32>, h: vec2<f32>) -> vec2<f32> {
    let p = (o.xy - center) / radii;
    let v = d.xy / radii;
    let a = dot(v, v);
    let c = dot(p, p) - 1.0;
    let caps = slab_iv(o.z, d.z, h.x, h.y);
    if (a <= 1.0e-12) {
        if (c <= 0.0) {
            return caps;
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    return intersect_iv(caps, quadratic_iv(a, 2.0 * dot(p, v), c));
}

fn shape_interval(o: vec3<f32>, d: vec3<f32>, a: vec4<f32>, b: vec4<f32>, roof: vec4<f32>) -> vec2<f32> {
    let tag = i32(floor(a.w + 0.5));
    if (tag == 0 || tag == 1) {
        var t = intersect_iv(slab_iv(o.x, d.x, a.x, b.x), slab_iv(o.y, d.y, a.y, b.y));
        t = intersect_iv(t, slab_iv(o.z, d.z, a.z, b.z));
        if (tag == 1) {
            var axis_o = o.x;
            var axis_d = d.x;
            if (roof.w >= 0.5) {
                axis_o = o.y;
                axis_d = d.y;
            }
            t = intersect_iv(t, halfspace_iv(roof.x * axis_o + o.z, roof.x * axis_d + d.z, roof.y));
            t = intersect_iv(t, halfspace_iv(-roof.x * axis_o + o.z, -roof.x * axis_d + d.z, roof.z));
        }
        return t;
    }
    if (tag == 2) {
        return cylinder_iv(o, d, a.xy, b.xy, vec2<f32>(a.z, b.z));
    }
    if (tag == 3) {
        return ellipsoid_iv(o, d, a.xyz, b.xyz);
    }
    let neck = b.z - b.x;
    let cap = intersect_iv(
        ellipsoid_iv(o, d, vec3<f32>(a.xy, neck), vec3<f32>(b.x)),
        halfspace_iv(-o.z, -d.z, -max(neck, a.z)),
    );
    if (neck <= a.z) {
        return cap;
    }
    let body = cylinder_iv(o, d, a.xy, vec2<f32>(b.x, b.x), vec2<f32>(a.z, neck));
    if (cap.x > cap.y) {
        return body;
    }
    if (body.x > body.y) {
        return cap;
    }
    return vec2<f32>(min(cap.x, body.x), max(cap.y, body.y));
}

fn shadow_div_euclid(a: i32, b: i32) -> i32 {
    let d = max(b, 1);
    let q = a / d;
    if (a - q * d < 0) {
        return q - 1;
    }
    return q;
}

@vertex
fn vs_proxy(@builtin(vertex_index) idx: u32, p: ProxyInstance) -> ProxyVertex {
    let corner = vec2<f32>(f32(idx & 1u), f32((idx >> 1u) & 1u));
    let rel_world = mix(p.bounds.xy, p.bounds.zw, corner);
    let scene_zoom = max(proxy_view.zoom_inv_target.x, 1.0);
    let target_px = rel_world * scene_zoom;
    let ndc_x = target_px.x * proxy_view.zoom_inv_target.z - 1.0;
    let ndc_y = 1.0 - target_px.y * proxy_view.zoom_inv_target.w;

    var out: ProxyVertex;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.5, 1.0);
    out.foot_scale = p.foot_scale;
    out.ray_bias = p.ray_bias;
    out.a = p.a;
    out.b = p.b;
    out.roof = p.roof;
    out.source = p.source;
    out.art = p.art;
    out.target_px = target_px;
    return out;
}

fn proxy_ray_origin(p: ProxyVertex) -> vec3<f32> {
    let rel_target = vec2<i32>(floor(p.target_px));
    let d = max(proxy_view.grid_meta.z, 1);
    let art_x = shadow_div_euclid(proxy_view.grid_meta.x + rel_target.x, d);
    let art_y = shadow_div_euclid(proxy_view.grid_meta.y + rel_target.y, d);
    let art_zoom = max(proxy_view.zoom_inv_target.y, 1.0);
    let rel_world = (vec2<f32>(f32(art_x), f32(art_y)) + vec2<f32>(0.5, 0.5)) / art_zoom;
    return vec3<f32>((rel_world - p.foot_scale.xy) / p.foot_scale.zw, 0.0);
}

fn chord_texel(p: ProxyVertex, point: vec3<f32>) -> vec2<i32> {
    let local_pt = vec2<f32>(point.x, point.y - point.z);
    return vec2<i32>(floor(p.art.xy + local_pt / max(p.art.z, 1.0e-4)));
}

fn covers_frame(texel: vec2<i32>, p: ProxyVertex) -> bool {
    return texel.x >= 0 && texel.y >= 0 && texel.x < i32(p.source.z) && texel.y < i32(p.source.w);
}

fn proxy_chord(p: ProxyVertex, o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let t = shape_interval(o, d, p.a, p.b, p.roof);
    return vec2<f32>(max(t.x, 0.0), t.y);
}

fn height_palette(p: ProxyVertex, o: vec3<f32>, d: vec3<f32>, t: vec2<f32>) -> f32 {
    if (t.y < t.x) {
        return -1.0;
    }
    if (p.ray_bias.w < 0.0) {
        return t.y;
    }
    let pal_dims = vec2<i32>(textureDimensions(palette_texture));
    let max_x = max(pal_dims.x - 1, 0);
    let max_y = max(pal_dims.y - 1, 0);
    let row = clamp(i32(floor(p.art.w + 0.5)), 0, max_y);
    let src_origin = vec2<i32>(i32(p.source.x), i32(p.source.y));
    for (var i: i32 = 7; i >= 0; i = i - 1) {
        let h = t.x + (t.y - t.x) * ((f32(i) + 0.5) / 8.0);
        let texel = chord_texel(p, o + d * h);
        if (covers_frame(texel, p)) {
            let slot = textureLoad(sprite_texture, src_origin + texel, 0).r;
            let col = clamp(i32(floor(slot * 255.0 + 0.5)), 0, max_x);
            let alpha = textureLoad(palette_texture, vec2<i32>(col, row), 0).a;
            if (alpha > p.ray_bias.w) {
                return h;
            }
        }
    }
    return -1.0;
}

@fragment
fn fs_proxy_palette(p: ProxyVertex) -> @location(0) vec4<f32> {
    let o = proxy_ray_origin(p);
    let d = vec3<f32>(p.ray_bias.xy, 1.0);
    let h = height_palette(p, o, d, proxy_chord(p, o, d));
    if (h * p.foot_scale.w <= p.ray_bias.z) {
        discard;
    }
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}

struct MapFragment {
    @location(0) packed: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_occlusion_palette(p: ProxyVertex) -> MapFragment {
    let o = proxy_ray_origin(p);
    let d = vec3<f32>(p.ray_bias.xy, 1.0);
    let local_height = height_palette(p, o, d, proxy_chord(p, o, d));
    let z = local_height * p.foot_scale.w;
    if (z <= 0.0) {
        discard;
    }
    let word = u32(clamp(floor(z * 16.0 + 0.5), 0.0, 65535.0));
    let id = u32(clamp(floor(p.b.w + 0.5), 0.0, 65535.0));
    var out: MapFragment;
    out.packed = vec4<f32>(
        f32(word & 255u) / 255.0,
        f32((word >> 8u) & 255u) / 255.0,
        f32(id & 255u) / 255.0,
        f32((id >> 8u) & 255u) / 255.0,
    );
    out.depth = clamp(z / max(p.ray_bias.z, 1.0), 1.0 / 65535.0, 1.0);
    return out;
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProxyBatchRun2d {
    source: ProxySpriteSource2d,
    start: u32,
    count: u32,
}

#[inline]
fn overlaps_f64(a_min: [f64; 2], a_max: [f64; 2], b_min: [f64; 2], b_max: [f64; 2]) -> bool {
    a_max[0] > b_min[0] && a_min[0] < b_max[0] && a_max[1] > b_min[1] && a_min[1] < b_max[1]
}

#[allow(clippy::too_many_arguments)]
fn append_caster_instances_2d(
    caster: &ProxyCasterInput2d,
    parts: &[ProxyPart2d],
    proxy_alpha_cutoff: f32,
    proxy_texel_scale: f32,
    group_id: u16,
    offset: Option<[f32; 2]>,
    bias_or_depth_range: f32,
    shadow_settings: &ShadowSettings2d,
    emit_contacts: bool,
    contact_alpha_mul: f32,
    world_origin_f64: [f64; 2],
    view_min_f64: [f64; 2],
    view_max_f64: [f64; 2],
    art_zoom: u32,
    instances: &mut Vec<ProxyInstance2d>,
    batches: &mut Vec<ProxyBatchRun2d>,
    contacts: &mut Vec<ProxyContactInstance2d>,
    casters_accepted: &mut u32,
    parts_culled: &mut u32,
) {
    if caster.flip_y
        || caster.rotation_x_y != 0.0
        || !caster.tint_alpha.is_finite()
        || caster.tint_alpha <= 0.0
    {
        return;
    }
    let [tx_x, tx_y] = caster.scale_xy;
    if !(tx_x.is_finite() && tx_y.is_finite() && tx_x > 0.0 && tx_y > 0.0) {
        return;
    }
    if !(caster.translation_world[0].is_finite() && caster.translation_world[1].is_finite()) {
        return;
    }
    if !(caster.pivot_px[0].is_finite() && caster.pivot_px[1].is_finite()) {
        return;
    }
    let density = if proxy_texel_scale.is_finite() && proxy_texel_scale > 0.0 {
        proxy_texel_scale
    } else {
        1.0
    };
    let scale_x = (tx_x / density) * if caster.flip_x { -1.0 } else { 1.0 };
    let scale_y = tx_y / density;
    if !(scale_x.is_finite() && scale_y.is_finite()) || scale_x == 0.0 || scale_y <= 0.0 {
        return;
    }

    #[allow(clippy::cast_precision_loss)]
    let rect_w_f = caster.source_rect[2] as f32;
    let eff_pivot_x = if caster.flip_x {
        rect_w_f - caster.pivot_px[0]
    } else {
        caster.pivot_px[0]
    };
    let pivot_off_x = f64::from(tx_x) * f64::from(eff_pivot_x);
    let pivot_off_y = f64::from(tx_y) * f64::from(caster.pivot_px[1]);
    let zoom_f64 = f64::from(art_zoom.max(1));
    let snapped_origin_x =
        ((caster.translation_world[0] - pivot_off_x) * zoom_f64 + 0.5).floor() / zoom_f64;
    let snapped_origin_y =
        ((caster.translation_world[1] - pivot_off_y) * zoom_f64 + 0.5).floor() / zoom_f64;
    let foot_world = [
        snapped_origin_x + pivot_off_x,
        snapped_origin_y + pivot_off_y,
    ];
    if !(foot_world[0].is_finite() && foot_world[1].is_finite()) {
        return;
    }
    *casters_accepted = casters_accepted.saturating_add(1);

    if emit_contacts
        && caster.contact
        && contact_alpha_mul > 0.0
        && let Some(geom) = ContactGeometry2d::from_shadow_settings(shadow_settings)
        && let Some((lo, hi)) = footprint_x_2d(parts)
    {
        let (x0, x1) = (lo * f64::from(scale_x), hi * f64::from(scale_x));
        let span_min = x0.min(x1);
        let span_max = x0.max(x1);
        let width_est = (span_max - span_min).round_ties_even() + f64::from(geom.pad);
        if (1.0..=16_384.0).contains(&width_est) && geom.height <= 16_384 {
            // Compute contact placement relative to `world_origin_f64` when whole-integer so
            // `+100,000` world coordinates never overflow `i32`!
            let base_i_x = world_origin_f64[0].floor();
            let base_i_y = world_origin_f64[1].floor();
            let rel_foot_x = (foot_world[0] - base_i_x + 0.5).floor();
            let rel_foot_y = (foot_world[1] - base_i_y + 0.5).floor();
            if rel_foot_x.abs() < 2_146_000_000.0 && rel_foot_y.abs() < 2_146_000_000.0 {
                #[allow(clippy::cast_possible_truncation)]
                let rel_foot_i32 = [rel_foot_x as i32, rel_foot_y as i32];
                let spec = contact_from_footprint_2d((span_min, span_max), rel_foot_i32, &geom);
                let c_min = [
                    base_i_x + f64::from(spec.left),
                    base_i_y + f64::from(spec.top),
                ];
                let c_max = [
                    c_min[0] + f64::from(spec.width),
                    c_min[1] + f64::from(spec.height),
                ];
                if overlaps_f64(c_min, c_max, view_min_f64, view_max_f64) {
                    let row_alpha =
                        (contact_alpha_mul * caster.tint_alpha.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    for (row_idx, (l, r)) in pillow_ellipse_rows_2d(spec.width, spec.height)
                        .into_iter()
                        .enumerate()
                    {
                        if contacts.len() >= MAX_PROXY_CONTACT_QUADS_2D {
                            break;
                        }
                        let Ok(row_u32) = u32::try_from(row_idx) else {
                            continue;
                        };
                        let qx = (c_min[0] + f64::from(l)) - world_origin_f64[0];
                        let qy = (c_min[1] + f64::from(row_u32)) - world_origin_f64[1];
                        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                        contacts.push(ProxyContactInstance2d {
                            rect: [
                                qx as f32,
                                qy as f32,
                                (r.saturating_sub(l).saturating_add(1)) as f32,
                                1.0,
                            ],
                            alpha_pad: [row_alpha, 0.0, 0.0, 0.0],
                        });
                    }
                }
            }
        }
    }

    let Some(off) = offset else {
        return;
    };
    let palette_row_f = match caster.source {
        ProxySpriteSource2d::Rgba { .. } => 0.0,
        ProxySpriteSource2d::IndexedPalette { palette_row, .. } => {
            #[allow(clippy::cast_precision_loss)]
            {
                palette_row as f32
            }
        }
    };
    #[allow(clippy::cast_possible_truncation)]
    let rel_foot = [
        (foot_world[0] - world_origin_f64[0]) as f32,
        (foot_world[1] - world_origin_f64[1]) as f32,
    ];
    #[allow(clippy::cast_precision_loss)]
    let source_f = [
        caster.source_rect[0] as f32,
        caster.source_rect[1] as f32,
        caster.source_rect[2] as f32,
        caster.source_rect[3] as f32,
    ];

    for part in parts.iter().filter(|p| p.casts) {
        if instances.len() >= MAX_PROXY_INSTANCES_2D {
            break;
        }
        if crate::light_proxy2d::validate_part_shape_2d(&part.shape, 0).is_err() {
            continue;
        }
        let (a_box, b_box) = part_aabb_2d(&part.shape);
        let lx0 = a_box[0] * f64::from(scale_x);
        let lx1 = b_box[0] * f64::from(scale_x);
        let ly0 = a_box[1] * f64::from(scale_y);
        let ly1 = b_box[1] * f64::from(scale_y);
        let sx0 = f64::from(off[0]) * (a_box[2] * f64::from(scale_y));
        let sx1 = f64::from(off[0]) * (b_box[2] * f64::from(scale_y));
        let sy0 = f64::from(off[1]) * (a_box[2] * f64::from(scale_y));
        let sy1 = f64::from(off[1]) * (b_box[2] * f64::from(scale_y));

        let world_min = [
            foot_world[0] + lx0.min(lx1) + sx0.min(sx1) - 1.0,
            foot_world[1] + ly0.min(ly1) + sy0.min(sy1) - 1.0,
        ];
        let world_max = [
            foot_world[0] + lx0.max(lx1) + sx0.max(sx1) + 1.0,
            foot_world[1] + ly0.max(ly1) + sy0.max(sy1) + 1.0,
        ];
        if !overlaps_f64(world_min, world_max, view_min_f64, view_max_f64) {
            *parts_culled = parts_culled.saturating_add(1);
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let rel_bounds = [
            (world_min[0] - world_origin_f64[0]) as f32,
            (world_min[1] - world_origin_f64[1]) as f32,
            (world_max[0] - world_origin_f64[0]) as f32,
            (world_max[1] - world_origin_f64[1]) as f32,
        ];
        let [shape_a, mut shape_b, shape_roof] = ProxyInstance2d::shape_words(&part.shape);
        shape_b[3] = f32::from(group_id);
        let carve_cutoff = if part.is_carved() {
            part_cutoff_2d(part, proxy_alpha_cutoff)
        } else {
            -1.0
        };
        let Ok(idx_u32) = u32::try_from(instances.len()) else {
            break;
        };
        instances.push(ProxyInstance2d {
            bounds: rel_bounds,
            foot_scale: [rel_foot[0], rel_foot[1], scale_x, scale_y],
            ray_bias: [
                -off[0] * scale_y / scale_x,
                -off[1],
                bias_or_depth_range,
                carve_cutoff,
            ],
            a: shape_a,
            b: shape_b,
            roof: shape_roof,
            source: source_f,
            art: [
                caster.pivot_px[0],
                caster.pivot_px[1],
                density,
                palette_row_f,
            ],
        });
        match batches.last_mut() {
            Some(last) if last.source == caster.source => {
                last.count = last.count.saturating_add(1);
            }
            _ => batches.push(ProxyBatchRun2d {
                source: caster.source,
                start: idx_u32,
                count: 1,
            }),
        }
    }
}

fn max_blend_mode_2d() -> BlendMode {
    let comp = BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Max,
    };
    BlendMode::Custom(BlendState {
        color: comp,
        alpha: comp,
    })
}

/// Telemetry returned by [`ProxyMask2dPass::encode`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyMaskStats2d {
    /// Accepted shadow/contact casters.
    pub casters: u32,
    /// Proxy part instances emitted.
    pub part_instances: u32,
    /// Proxy parts culled outside the target view.
    pub parts_culled: u32,
    /// Contact-ellipse row quads emitted.
    pub contact_quads: u32,
    /// GPU draw calls issued.
    pub draw_calls: u32,
}

/// Frame parameters for [`ProxyMask2dPass::encode`].
#[derive(Debug, Clone, Copy)]
pub struct ProxyMaskFrame2d<'a> {
    /// Target `R8Unorm` mask dimensions `[width, height]` in texels (`>= 1`).
    pub target_size: [u32; 2],
    /// Top-left target texel origin `[x, y]` in `scene_zoom` texels (`i64` for `+100 km` invariance).
    pub target_origin_texels: [i64; 2],
    /// Integer art zoom (`>= 1`, `1` default).
    pub art_zoom: u32,
    /// Integer scene density (`>= 1`, `1` default; `scene_zoom = art_zoom * density`).
    pub density: u32,
    /// Active directional shadow offset `Some([dx, dy])` (`LightingTier2d::ProxyMask`) or `None`
    /// for contacts-only sky-AO (`LightingTier2d::Lit`).
    pub direction: Option<[f32; 2]>,
    /// Contact alpha multiplier (`1.0` in `LightingTier2d::Lit` where `LitPass` applies `ao.strength`;
    /// `shadow_settings.contact_strength` in `LightingTier2d::ProxyMask`).
    pub contact_strength: f32,
    /// Shadow depth bias in world pixels (`15.0 / 32.0` default).
    pub shadow_bias_px: f32,
    /// Contact ellipse geometry settings.
    pub shadow_settings: &'a ShadowSettings2d,
    /// Input 2.5D casters.
    pub casters: &'a [ProxyCasterInput2d],
}

/// The mask one [`ProxyMask2dPass`] encode draws into, with the uniform and instance buffers it
/// writes.
#[derive(Debug)]
struct ProxyMaskSet2d {
    mask_tex: TextureHandle,
    mask_size: [u32; 2],
    view_ubo: BufferHandle,
    view_bg: BindGroupHandle,
    proxy_vbo: BufferHandle,
    proxy_vbo_cap: usize,
    contact_vbo: BufferHandle,
    contact_vbo_cap: usize,
}

impl ProxyMaskSet2d {
    const INITIAL_CAP: usize = 16;

    fn create(
        gpu: &mut GpuDevice,
        view_bgl: BindGroupLayoutHandle,
        width: u32,
        height: u32,
    ) -> Result<Self, GpuError> {
        gpu.run_transactional(|gpu| {
            let mask_tex = gpu.create_texture(&TextureDesc {
                label: "proxy_mask_2d_r8".to_owned(),
                width,
                height,
                format: TextureFormat::R8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?;
            let view_ubo = gpu.create_buffer(&BufferDesc {
                label: "proxy_mask_2d_view_ubo".to_owned(),
                size_bytes: std::mem::size_of::<ProxyViewUniform2d>() as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            let view_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "proxy_mask_2d_view_bg".to_owned(),
                layout: view_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: view_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })?;
            let proxy_vbo = gpu.create_buffer(&BufferDesc {
                label: "proxy_mask_2d_vbo".to_owned(),
                size_bytes: (Self::INITIAL_CAP * std::mem::size_of::<ProxyInstance2d>()) as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            let contact_vbo = gpu.create_buffer(&BufferDesc {
                label: "proxy_mask_2d_contact_vbo".to_owned(),
                size_bytes: (Self::INITIAL_CAP * std::mem::size_of::<ProxyContactInstance2d>())
                    as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            Ok(Self {
                mask_tex,
                mask_size: [width, height],
                view_ubo,
                view_bg,
                proxy_vbo,
                proxy_vbo_cap: Self::INITIAL_CAP,
                contact_vbo,
                contact_vbo_cap: Self::INITIAL_CAP,
            })
        })
    }
}

impl EncodeSet for ProxyMaskSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_bind_group(self.view_bg);
        let _ = gpu.destroy_buffer(self.view_ubo);
        let _ = gpu.destroy_buffer(self.proxy_vbo);
        let _ = gpu.destroy_buffer(self.contact_vbo);
        let _ = gpu.destroy_texture(self.mask_tex);
    }
}

/// Standalone GPU `R8Unorm` (`BlendComponent::MAX`) 2.5D analytic proxy shadow & contact-ellipse pass
/// (`ADR-0007` §4 `ProxyMaskPass` parity).
#[derive(Debug)]
pub struct ProxyMask2dPass {
    /// The mask, uniform and instance buffers the next encode draws with.
    set: ProxyMaskSet2d,
    /// Copies of `set` for encodes that overlap an open encoder's.
    copies: EncodeCopies<ProxyMaskSet2d>,
    view_bgl: BindGroupLayoutHandle,
    rgba_bgl: BindGroupLayoutHandle,
    palette_bgl: BindGroupLayoutHandle,
    rgba_shader: ShaderHandle,
    palette_shader: ShaderHandle,
    rgba_pipe: RenderPipelineHandle,
    palette_pipe: RenderPipelineHandle,
    contact_pipe: RenderPipelineHandle,
    instances: Vec<ProxyInstance2d>,
    batches: Vec<ProxyBatchRun2d>,
    contacts: Vec<ProxyContactInstance2d>,
}

impl ProxyMask2dPass {
    /// Creates a [`ProxyMask2dPass`] with initial `R8Unorm` mask dimensions `width × height`,
    /// rolling back all GPU allocations via [`GpuDevice::run_transactional`] on error.
    pub fn new(gpu: &mut GpuDevice, width: u32, height: u32) -> Result<Self, GpuError> {
        let w = width.max(1);
        let h = height.max(1);
        gpu.run_transactional(|gpu| Self::new_inner(gpu, w, h))
    }

    fn new_inner(gpu: &mut GpuDevice, width: u32, height: u32) -> Result<Self, GpuError> {
        let view_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "proxy_mask_2d_view_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let rgba_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "proxy_mask_2d_rgba_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Texture2dUnfilterable,
                array_count: None,
            }],
        })?;
        let palette_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "proxy_mask_2d_palette_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        })?;
        let rgba_shader = gpu.create_shader(&ShaderDesc {
            label: "proxy_occlusion_rgba_2d".to_owned(),
            wgsl: PROXY_OCCLUSION_RGBA_2D_WGSL.to_owned(),
        })?;
        let palette_shader = gpu.create_shader(&ShaderDesc {
            label: "proxy_occlusion_palette_2d".to_owned(),
            wgsl: PROXY_OCCLUSION_PALETTE_2D_WGSL.to_owned(),
        })?;
        let max_target = vec![ColorTargetState {
            format: TextureFormat::R8Unorm,
            blend: max_blend_mode_2d(),
        }];
        let rgba_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "proxy_mask_2d_rgba_pipe".to_owned(),
            shader: rgba_shader,
            vertex_entry: "vs_proxy".to_owned(),
            fragment_entry: Some("fs_proxy_mask".to_owned()),
            bind_group_layouts: vec![view_bgl, rgba_bgl],
            vertex_buffers: vec![ProxyInstance2d::vertex_layout()],
            color_targets: max_target.clone(),
            topology: PrimitiveTopology::TriangleStrip,
            cull_mode: CullMode::None,
            ..RenderPipelineDesc::default()
        })?;
        let palette_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "proxy_mask_2d_palette_pipe".to_owned(),
            shader: palette_shader,
            vertex_entry: "vs_proxy".to_owned(),
            fragment_entry: Some("fs_proxy_palette".to_owned()),
            bind_group_layouts: vec![view_bgl, palette_bgl],
            vertex_buffers: vec![ProxyInstance2d::vertex_layout()],
            color_targets: max_target.clone(),
            topology: PrimitiveTopology::TriangleStrip,
            cull_mode: CullMode::None,
            ..RenderPipelineDesc::default()
        })?;
        let contact_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "proxy_mask_2d_contact_pipe".to_owned(),
            shader: rgba_shader,
            vertex_entry: "vs_contact".to_owned(),
            fragment_entry: Some("fs_contact".to_owned()),
            bind_group_layouts: vec![view_bgl],
            vertex_buffers: vec![ProxyContactInstance2d::vertex_layout()],
            color_targets: max_target,
            topology: PrimitiveTopology::TriangleStrip,
            cull_mode: CullMode::None,
            ..RenderPipelineDesc::default()
        })?;

        let set = ProxyMaskSet2d::create(gpu, view_bgl, width, height)?;
        let init_cap = ProxyMaskSet2d::INITIAL_CAP;

        Ok(Self {
            set,
            copies: EncodeCopies::default(),
            view_bgl,
            rgba_bgl,
            palette_bgl,
            rgba_shader,
            palette_shader,
            rgba_pipe,
            palette_pipe,
            contact_pipe,
            instances: Vec::with_capacity(init_cap),
            batches: Vec::new(),
            contacts: Vec::with_capacity(init_cap),
        })
    }

    /// Active `R8Unorm` shadow/contact mask texture handle.
    #[must_use]
    pub const fn mask_texture(&self) -> TextureHandle {
        self.set.mask_tex
    }

    /// Current `[width, height]` of [`Self::mask_texture`].
    #[must_use]
    pub const fn mask_size(&self) -> [u32; 2] {
        self.set.mask_size
    }

    /// Prepares and encodes the `R8Unorm` `BlendComponent::MAX` proxy-mask and/or contact-ellipse
    /// render pass into `encoder`.
    pub fn encode(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        frame: &ProxyMaskFrame2d<'_>,
    ) -> Result<ProxyMaskStats2d, GpuError> {
        let target_w = frame.target_size[0].max(1);
        let target_h = frame.target_size[1].max(1);
        // An open encoder that recorded with the current set gets to keep it.
        let view_bgl = self.view_bgl;
        self.copies.claim(gpu, encoder, &mut self.set, |gpu| {
            ProxyMaskSet2d::create(gpu, view_bgl, target_w, target_h)
        })?;
        if self.set.mask_size != [target_w, target_h] {
            let new_tex = gpu.create_texture(&TextureDesc {
                label: "proxy_mask_2d_r8".to_owned(),
                width: target_w,
                height: target_h,
                format: TextureFormat::R8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?;
            let old = std::mem::replace(&mut self.set.mask_tex, new_tex);
            let _ = gpu.destroy_texture(old);
            self.set.mask_size = [target_w, target_h];
        }

        let art_zoom = frame.art_zoom.max(1);
        let density = frame.density.max(1);
        let density_i64 = i64::from(density);
        let scene_zoom_u64 = u64::from(art_zoom) * u64::from(density);
        #[allow(clippy::cast_precision_loss)]
        let scene_zoom_f = scene_zoom_u64 as f32;
        #[allow(clippy::cast_precision_loss)]
        let art_zoom_f = art_zoom as f32;

        let q_x = frame.target_origin_texels[0].div_euclid(density_i64);
        let q_y = frame.target_origin_texels[1].div_euclid(density_i64);
        let rem_x =
            i32::try_from(frame.target_origin_texels[0].rem_euclid(density_i64)).unwrap_or(0);
        let rem_y =
            i32::try_from(frame.target_origin_texels[1].rem_euclid(density_i64)).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let world_origin_f64 = [
            (q_x as f64) / f64::from(art_zoom),
            (q_y as f64) / f64::from(art_zoom),
        ];
        #[allow(clippy::cast_precision_loss)]
        let view_min_f64 = [
            (frame.target_origin_texels[0] as f64) / (scene_zoom_u64 as f64),
            (frame.target_origin_texels[1] as f64) / (scene_zoom_u64 as f64),
        ];
        #[allow(clippy::cast_precision_loss)]
        let view_max_f64 = [
            view_min_f64[0] + f64::from(target_w) / (scene_zoom_u64 as f64),
            view_min_f64[1] + f64::from(target_h) / (scene_zoom_u64 as f64),
        ];

        #[allow(clippy::cast_precision_loss)]
        let view_uniform = ProxyViewUniform2d {
            zoom_inv_target: [
                scene_zoom_f,
                art_zoom_f,
                2.0 / (target_w as f32),
                2.0 / (target_h as f32),
            ],
            grid_meta: [rem_x, rem_y, i32::try_from(density).unwrap_or(i32::MAX), 0],
        };
        gpu.write_buffer(self.set.view_ubo, 0, bytemuck::bytes_of(&view_uniform))?;

        self.instances.clear();
        self.batches.clear();
        self.contacts.clear();

        let mut stats = ProxyMaskStats2d::default();
        let contact_mul = if frame.contact_strength.is_finite() {
            frame.contact_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bias = if frame.shadow_bias_px.is_finite() {
            frame.shadow_bias_px
        } else {
            15.0 / 32.0
        };

        let clean_dir = frame
            .direction
            .filter(|d| d[0].is_finite() && d[1].is_finite());

        for caster in frame.casters {
            if let Some(proxy) = &caster.proxy {
                let eff_dir = if proxy.casts { clean_dir } else { None };
                append_caster_instances_2d(
                    caster,
                    &proxy.parts,
                    proxy.alpha_cutoff,
                    proxy.texel_scale,
                    0,
                    eff_dir,
                    bias,
                    frame.shadow_settings,
                    true,
                    contact_mul,
                    world_origin_f64,
                    view_min_f64,
                    view_max_f64,
                    art_zoom,
                    &mut self.instances,
                    &mut self.batches,
                    &mut self.contacts,
                    &mut stats.casters,
                    &mut stats.parts_culled,
                );
            } else if let Some((bounds, cutoff)) = caster.implicit_caster {
                let implicit = implicit_proxy_parts_2d(bounds, caster.pivot_px, cutoff);
                append_caster_instances_2d(
                    caster,
                    &implicit,
                    cutoff,
                    1.0,
                    0,
                    frame.direction,
                    bias,
                    frame.shadow_settings,
                    true,
                    contact_mul,
                    world_origin_f64,
                    view_min_f64,
                    view_max_f64,
                    art_zoom,
                    &mut self.instances,
                    &mut self.batches,
                    &mut self.contacts,
                    &mut stats.casters,
                    &mut stats.parts_culled,
                );
            }
        }

        if self.instances.len() > self.set.proxy_vbo_cap {
            let new_cap = self.instances.len().next_power_of_two();
            let new_buf = gpu.create_buffer(&BufferDesc {
                label: "proxy_mask_2d_vbo".to_owned(),
                size_bytes: (new_cap * std::mem::size_of::<ProxyInstance2d>()) as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            let old = std::mem::replace(&mut self.set.proxy_vbo, new_buf);
            let _ = gpu.destroy_buffer(old);
            self.set.proxy_vbo_cap = new_cap;
        }
        if !self.instances.is_empty() {
            gpu.write_buffer(self.set.proxy_vbo, 0, bytemuck::cast_slice(&self.instances))?;
        }

        if self.contacts.len() > self.set.contact_vbo_cap {
            let new_cap = self.contacts.len().next_power_of_two();
            let new_buf = gpu.create_buffer(&BufferDesc {
                label: "proxy_mask_2d_contact_vbo".to_owned(),
                size_bytes: (new_cap * std::mem::size_of::<ProxyContactInstance2d>()) as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            let old = std::mem::replace(&mut self.set.contact_vbo, new_buf);
            let _ = gpu.destroy_buffer(old);
            self.set.contact_vbo_cap = new_cap;
        }
        if !self.contacts.is_empty() {
            gpu.write_buffer(
                self.set.contact_vbo,
                0,
                bytemuck::cast_slice(&self.contacts),
            )?;
        }

        let mut temp_bgs: Vec<BindGroupHandle> = Vec::with_capacity(self.batches.len());
        let mut prepared_batches: Vec<(bool, BindGroupHandle, u32, u32)> =
            Vec::with_capacity(self.batches.len());
        for run in &self.batches {
            let (is_palette, bg_res) = match run.source {
                ProxySpriteSource2d::Rgba { texture } => (
                    false,
                    gpu.create_bind_group(&BindGroupDesc {
                        label: "proxy_mask_2d_rgba_tex_bg".to_owned(),
                        layout: self.rgba_bgl,
                        entries: vec![BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(texture),
                        }],
                    }),
                ),
                ProxySpriteSource2d::IndexedPalette {
                    index_texture,
                    palette_texture,
                    ..
                } => (
                    true,
                    gpu.create_bind_group(&BindGroupDesc {
                        label: "proxy_mask_2d_pal_tex_bg".to_owned(),
                        layout: self.palette_bgl,
                        entries: vec![
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Texture(index_texture),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Texture(palette_texture),
                            },
                        ],
                    }),
                ),
            };
            match bg_res {
                Ok(bg) => {
                    temp_bgs.push(bg);
                    prepared_batches.push((is_palette, bg, run.start, run.count));
                }
                Err(err) => {
                    for b in temp_bgs {
                        let _ = gpu.destroy_bind_group(b);
                    }
                    return Err(err);
                }
            }
        }

        let view_bg = self.set.view_bg;
        let rgba_pipe = self.rgba_pipe;
        let palette_pipe = self.palette_pipe;
        let contact_pipe = self.contact_pipe;
        let proxy_vbo = self.set.proxy_vbo;
        let contact_vbo = self.set.contact_vbo;
        let contact_count = u32::try_from(self.contacts.len()).unwrap_or(0);
        let mut draws = 0_u32;

        let pass_res = encoder.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "world2d_proxy_mask".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    self.set.mask_tex,
                    ClearColor::TRANSPARENT,
                )],
                depth_attachment: None,
            },
            |rp| {
                for &(is_palette, tex_bg, start, count) in &prepared_batches {
                    rp.set_pipeline(if is_palette { palette_pipe } else { rgba_pipe })?;
                    rp.set_bind_group(0, view_bg)?;
                    rp.set_bind_group(1, tex_bg)?;
                    rp.set_vertex_buffer(0, proxy_vbo)?;
                    rp.draw(0..4, start..start + count);
                    draws = draws.saturating_add(1);
                }
                if contact_count > 0 {
                    rp.set_pipeline(contact_pipe)?;
                    rp.set_bind_group(0, view_bg)?;
                    rp.set_vertex_buffer(0, contact_vbo)?;
                    rp.draw(0..4, 0..contact_count);
                    draws = draws.saturating_add(1);
                }
                Ok(())
            },
        );

        for bg in temp_bgs {
            let _ = gpu.destroy_bind_group(bg);
        }
        pass_res?;

        stats.part_instances = u32::try_from(self.instances.len()).unwrap_or(0);
        stats.contact_quads = contact_count;
        stats.draw_calls = draws;
        Ok(stats)
    }

    /// Destroys all GPU resources owned by this [`ProxyMask2dPass`].
    pub fn destroy(mut self, gpu: &mut GpuDevice) {
        self.copies.destroy(gpu);
        self.set.destroy(gpu);
        let _ = gpu.destroy_render_pipeline(self.rgba_pipe);
        let _ = gpu.destroy_render_pipeline(self.palette_pipe);
        let _ = gpu.destroy_render_pipeline(self.contact_pipe);
        let _ = gpu.destroy_shader(self.rgba_shader);
        let _ = gpu.destroy_shader(self.palette_shader);
        let _ = gpu.destroy_bind_group_layout(self.view_bgl);
        let _ = gpu.destroy_bind_group_layout(self.rgba_bgl);
        let _ = gpu.destroy_bind_group_layout(self.palette_bgl);
    }
}

// ============================================================================
// OcclusionMap2dPass (Rgba8Unorm [z_lo, z_hi, id_lo, id_hi] + Depth16Unorm `>`)
// ============================================================================

/// Active GPU directional height-and-group occlusion map metadata produced by [`OcclusionMap2dPass`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuOcclusionMapEntry2d {
    /// World-pixel integer map bounds (`1` texel = `1` world art pixel).
    pub rect: IRect2d,
    /// Effective shadow offset per unit height `[dx, dy]` (after any `fit_occlusion_map_2d` clamp).
    pub offset: [f32; 2],
    /// `stable_id` of the directional light owning this map.
    pub light_id: u64,
    /// `Rgba8Unorm` texture handle (`[z_lo, z_hi, id_lo, id_hi]`).
    pub texture: TextureHandle,
    /// Maximum world casting height `depth_range` (`>= 1.0`) used to normalize `Depth16Unorm`.
    pub depth_range: f32,
}

/// Telemetry returned by [`OcclusionMap2dPass::prepare_and_encode`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OcclusionPassStats2d {
    /// Number of active occlusion maps rendered (`0..=2`).
    pub active_maps: u32,
    /// Number of maps whose effective elevation was raised to fit `max_texture_dimension_2d`.
    pub elevation_adjustments: u32,
    /// Number of maps skipped because even a vertical ray exceeded `max_texture_dimension_2d`.
    pub oversized_maps: u32,
    /// Total `ProxyInstance2d` records rendered across active maps.
    pub part_instances: u32,
    /// Total `GpuObliqueVertex2d` vertices rendered across active maps (`0xffff` group ID).
    pub oblique_mesh_vertices: u32,
    /// Total GPU draw calls issued across active maps.
    pub draw_calls: u32,
}

/// WGSL shader casting `56`-byte [`GpuObliqueVertex2d`] 2.5D triangles into [`OcclusionMap2dPass`]
/// (`Rgba8Unorm` `1/16`-px height + `0xffff` [`OBLIQUE_MESH_CASTER_GROUP_2D`], `Depth16Unorm`
/// `CompareOp::Greater`, `ShaderTier::WebGl2Compat` GLSL ES 3.00 clean).
pub const OBLIQUE_MESH_SHADOW_CASTER_2D_WGSL: &str = r#"
struct ObliqueShadowCam2d {
    mesh_camera: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_cam: ObliqueShadowCam2d;
@group(1) @binding(0) var mesh_tex: texture_2d<f32>;
@group(1) @binding(1) var mesh_samp: sampler;

struct ObliqueCasterVsIn {
    @location(0) xyh: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) cutoff: f32,
    @location(4) normal: vec3<f32>,
    @location(5) mesh_index: u32,
};

struct ObliqueCasterVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) @interpolate(flat) cutoff: f32,
    @location(3) xyh: vec3<f32>,
};

@vertex
fn vs_oblique_mesh_caster(in: ObliqueCasterVsIn) -> ObliqueCasterVsOut {
    var out: ObliqueCasterVsOut;
    out.clip_pos = shadow_cam.mesh_camera * vec4<f32>(in.xyh, 1.0);
    out.uv = in.uv;
    out.tint = in.tint;
    out.cutoff = in.cutoff;
    out.xyh = in.xyh;
    return out;
}

struct ObliqueCasterFsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_oblique_mesh_caster(in: ObliqueCasterVsOut) -> ObliqueCasterFsOut {
    let rgba = textureSample(mesh_tex, mesh_samp, in.uv) * in.tint;
    if (rgba.a <= in.cutoff) {
        discard;
    }
    let h_q = u32(clamp(floor(in.xyh.z * 16.0 + 0.5), 0.0, 65535.0));
    let r = f32(h_q & 255u) / 255.0;
    let g = f32((h_q >> 8u) & 255u) / 255.0;
    let depth = max(clamp(in.clip_pos.z, 0.0, 1.0), 1.0 / 65535.0);
    return ObliqueCasterFsOut(vec4<f32>(r, g, 1.0, 1.0), depth);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ObliqueShadowCamUniform2d {
    mesh_camera: [[f32; 4]; 4],
}

/// Frame parameters for [`OcclusionMap2dPass::prepare_and_encode`].
#[derive(Debug, Clone, Copy)]
pub struct OcclusionFrame2d<'a> {
    /// World-pixel view rectangle (`IRect2d::new(floor(vmin.x), floor(vmin.y), ceil(vmax.x), ceil(vmax.y))`).
    pub view_rect: IRect2d,
    /// Integer art zoom (`>= 1`, `1` default).
    pub art_zoom: u32,
    /// Active look quality (`Medium` -> `1` map; `High` -> up to `2` maps on WebGPU/Vulkan, `1` on WebGL2/GL).
    pub quality: LookQuality2d,
    /// Up to two ranked shadow lights from [`select_shadow_lights_2d`] / [`ShadowDirections2d::select`].
    pub lights: ShadowLights2d,
    /// Optional additional oblique 2.5D mesh height bound (`max_hi_z` across visible oblique meshes).
    pub extra_receiver_and_caster_height: f32,
    /// Lighting settings (`LitMode2d::resolve`).
    pub lighting_settings: &'a LightingSettings2d,
    /// Shadow settings.
    pub shadow_settings: &'a ShadowSettings2d,
    /// Input 2.5D sprite casters & receivers.
    pub sprites: &'a [ProxyCasterInput2d],
    /// Optional 2.5D oblique mesh shadow casters (`0xffff` [`OBLIQUE_MESH_CASTER_GROUP_2D`]).
    pub oblique_meshes: &'a [ObliqueMeshInput2d],
}

#[derive(Debug)]
struct OcclusionMapSlot2d {
    entry: GpuOcclusionMapEntry2d,
    size: [u32; 2],
    view_ubo: BufferHandle,
    view_bg: BindGroupHandle,
    vbo: BufferHandle,
    vbo_cap: usize,
    instances: Vec<ProxyInstance2d>,
    batches: Vec<ProxyBatchRun2d>,
    mesh_cam_ubo: BufferHandle,
    mesh_cam_bg: BindGroupHandle,
    mesh_vbo: BufferHandle,
    mesh_vbo_cap: usize,
    mesh_verts: Vec<GpuObliqueVertex2d>,
    mesh_batches: Vec<ExpandedObliqueMeshBatch2d>,
}

#[derive(Debug, Clone, Copy)]
struct DepthPoolEntry2d {
    size: [u32; 2],
    texture: TextureHandle,
}

/// The maps one [`OcclusionMap2dPass`] encode draws, with their buffers and depth attachments.
#[derive(Debug, Default)]
struct OcclusionMapsSet2d {
    maps: Vec<OcclusionMapSlot2d>,
    depth_pool: Vec<DepthPoolEntry2d>,
}

impl OcclusionMapsSet2d {
    fn texture_bytes(&self) -> u64 {
        let color_bytes: u64 = self
            .maps
            .iter()
            .map(|m| u64::from(m.size[0]) * u64::from(m.size[1]) * 4)
            .sum();
        let depth_bytes: u64 = self
            .depth_pool
            .iter()
            .map(|d| u64::from(d.size[0]) * u64::from(d.size[1]) * 2)
            .sum();
        color_bytes + depth_bytes
    }
}

impl EncodeSet for OcclusionMapsSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        for m in self.maps {
            let _ = gpu.destroy_bind_group(m.view_bg);
            let _ = gpu.destroy_buffer(m.view_ubo);
            let _ = gpu.destroy_buffer(m.vbo);
            let _ = gpu.destroy_bind_group(m.mesh_cam_bg);
            let _ = gpu.destroy_buffer(m.mesh_cam_ubo);
            let _ = gpu.destroy_buffer(m.mesh_vbo);
            let _ = gpu.destroy_texture(m.entry.texture);
        }
        for d in self.depth_pool {
            let _ = gpu.destroy_texture(d.texture);
        }
    }
}

/// Standalone GPU `Rgba8Unorm` + `Depth16Unorm` (`CompareOp::Greater`) 2.5D height & group
/// occlusion-map pass (`ADR-0007` §4 `OcclusionPass` parity).
#[derive(Debug)]
pub struct OcclusionMap2dPass {
    view_bgl: BindGroupLayoutHandle,
    rgba_bgl: BindGroupLayoutHandle,
    palette_bgl: BindGroupLayoutHandle,
    mesh_cam_bgl: BindGroupLayoutHandle,
    mesh_tex_bgl: BindGroupLayoutHandle,
    nearest_sampler: SamplerHandle,
    white_1x1_tex: TextureHandle,
    white_1x1_bg: BindGroupHandle,
    rgba_shader: ShaderHandle,
    palette_shader: ShaderHandle,
    mesh_caster_shader: ShaderHandle,
    rgba_pipe: RenderPipelineHandle,
    palette_pipe: RenderPipelineHandle,
    mesh_caster_pipe: RenderPipelineHandle,
    /// The maps and depth attachments the next encode draws with.
    set: OcclusionMapsSet2d,
    /// Copies of `set` for encodes that overlap an open encoder's.
    copies: EncodeCopies<OcclusionMapsSet2d>,
    active: usize,
    groups: BTreeMap<CasterGroupKey2d, u16>,
    elevation_adjustments: u32,
    oversized_maps: u32,
}

impl OcclusionMap2dPass {
    /// Creates an [`OcclusionMap2dPass`] with zero pre-allocated map attachments (allocated lazily
    /// when directional shadow lights are active), rolling back cleanly via [`GpuDevice::run_transactional`].
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        gpu.run_transactional(Self::new_inner)
    }

    fn new_inner(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let view_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "occlusion_map_2d_view_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let rgba_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "occlusion_map_2d_rgba_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Texture2dUnfilterable,
                array_count: None,
            }],
        })?;
        let palette_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "occlusion_map_2d_palette_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        })?;
        let rgba_shader = gpu.create_shader(&ShaderDesc {
            label: "proxy_occlusion_rgba_2d".to_owned(),
            wgsl: PROXY_OCCLUSION_RGBA_2D_WGSL.to_owned(),
        })?;
        let palette_shader = gpu.create_shader(&ShaderDesc {
            label: "proxy_occlusion_palette_2d".to_owned(),
            wgsl: PROXY_OCCLUSION_PALETTE_2D_WGSL.to_owned(),
        })?;
        let color_targets = vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::Opaque,
        }];
        let depth = Some(DepthState {
            format: TextureFormat::Depth16Unorm,
            depth_write: true,
            depth_compare: CompareOp::Greater,
            bias: DepthBias::default(),
        });
        let rgba_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "occlusion_map_2d_rgba_pipe".to_owned(),
            shader: rgba_shader,
            vertex_entry: "vs_proxy".to_owned(),
            fragment_entry: Some("fs_occlusion".to_owned()),
            bind_group_layouts: vec![view_bgl, rgba_bgl],
            vertex_buffers: vec![ProxyInstance2d::vertex_layout()],
            color_targets: color_targets.clone(),
            depth,
            topology: PrimitiveTopology::TriangleStrip,
            cull_mode: CullMode::None,
            ..RenderPipelineDesc::default()
        })?;
        let palette_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "occlusion_map_2d_palette_pipe".to_owned(),
            shader: palette_shader,
            vertex_entry: "vs_proxy".to_owned(),
            fragment_entry: Some("fs_occlusion_palette".to_owned()),
            bind_group_layouts: vec![view_bgl, palette_bgl],
            vertex_buffers: vec![ProxyInstance2d::vertex_layout()],
            color_targets: color_targets.clone(),
            depth,
            topology: PrimitiveTopology::TriangleStrip,
            cull_mode: CullMode::None,
            ..RenderPipelineDesc::default()
        })?;
        let mesh_cam_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "occlusion_map_2d_mesh_cam_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let mesh_tex_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "occlusion_map_2d_mesh_tex_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
            ],
        })?;
        let nearest_sampler = gpu.create_sampler(&SamplerDesc {
            label: "occlusion_map_2d_nearest_sampler".to_owned(),
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_w: AddressMode::ClampToEdge,
            compare: None,
        })?;
        let white_1x1_tex = gpu.create_texture(&TextureDesc {
            label: "occlusion_map_2d_white_1x1".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(white_1x1_tex, &[255, 255, 255, 255])?;
        let white_1x1_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "occlusion_map_2d_white_bg".to_owned(),
            layout: mesh_tex_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(white_1x1_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(nearest_sampler),
                },
            ],
        })?;
        let mesh_caster_shader = gpu.create_shader(&ShaderDesc {
            label: "oblique_mesh_shadow_caster_2d".to_owned(),
            wgsl: OBLIQUE_MESH_SHADOW_CASTER_2D_WGSL.to_owned(),
        })?;
        let mesh_caster_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "occlusion_map_2d_mesh_caster_pipe".to_owned(),
            shader: mesh_caster_shader,
            vertex_entry: "vs_oblique_mesh_caster".to_owned(),
            fragment_entry: Some("fs_oblique_mesh_caster".to_owned()),
            bind_group_layouts: vec![mesh_cam_bgl, mesh_tex_bgl],
            vertex_buffers: vec![GpuObliqueVertex2d::vertex_layout()],
            color_targets,
            depth,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            ..RenderPipelineDesc::default()
        })?;

        Ok(Self {
            view_bgl,
            rgba_bgl,
            palette_bgl,
            mesh_cam_bgl,
            mesh_tex_bgl,
            nearest_sampler,
            white_1x1_tex,
            white_1x1_bg,
            rgba_shader,
            palette_shader,
            mesh_caster_shader,
            rgba_pipe,
            palette_pipe,
            mesh_caster_pipe,
            set: OcclusionMapsSet2d::default(),
            copies: EncodeCopies::default(),
            active: 0,
            groups: BTreeMap::new(),
            elevation_adjustments: 0,
            oversized_maps: 0,
        })
    }

    /// Number of active directional occlusion maps prepared in the most recent frame (`0..=2`).
    #[must_use]
    pub const fn active_map_count(&self) -> usize {
        self.active
    }

    /// Metadata and GPU texture handle for active map `index` (`0` or `1`).
    #[must_use]
    pub fn map_entry(&self, index: usize) -> Option<&GpuOcclusionMapEntry2d> {
        self.set
            .maps
            .get(..self.active)?
            .get(index)
            .map(|m| &m.entry)
    }

    /// Dense 16-bit group ID assigned to `key` in the most recent frame (`None` if not a caster).
    #[must_use]
    pub fn group_id_of(&self, key: CasterGroupKey2d) -> Option<u16> {
        self.groups.get(&key).copied()
    }

    /// Total GPU texture memory (`u64` bytes) currently held by pooled color (`4` B/px) and
    /// `Depth16Unorm` (`2` B/px) attachments.
    #[must_use]
    pub fn texture_bytes(&self) -> u64 {
        std::iter::once(&self.set)
            .chain(self.copies.sets())
            .map(OcclusionMapsSet2d::texture_bytes)
            .sum()
    }

    /// Prepares dense 16-bit caster group IDs, sorts casters deterministically by `stable_id`,
    /// fits up to 2 world-snapped maps, and encodes the `Rgba8Unorm` + `Depth16Unorm`
    /// (`CompareOp::Greater`) render passes into `encoder`.
    pub fn prepare_and_encode(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        frame: &OcclusionFrame2d<'_>,
    ) -> Result<OcclusionPassStats2d, GpuError> {
        self.active = 0;
        self.groups.clear();
        self.elevation_adjustments = 0;
        self.oversized_maps = 0;

        if frame.lights[0].is_none()
            || matches!(frame.quality, LookQuality2d::Off | LookQuality2d::Low)
        {
            return Ok(OcclusionPassStats2d::default());
        }

        let vmin_f64 = [f64::from(frame.view_rect.x0), f64::from(frame.view_rect.y0)];
        let vmax_f64 = [f64::from(frame.view_rect.x1), f64::from(frame.view_rect.y1)];
        let extra_h = if frame.extra_receiver_and_caster_height.is_finite()
            && frame.extra_receiver_and_caster_height > 0.0
        {
            frame.extra_receiver_and_caster_height
        } else {
            0.0
        };
        let mut receiver_height = f64::from(extra_h);
        let mut depth_range = 1.0_f32.max(extra_h);
        let mut has_valid_oblique_mesh = false;
        for m in frame.oblique_meshes {
            let Some((lo, hi)) = m.world_bounds_f64() else {
                continue;
            };
            has_valid_oblique_mesh = true;
            let top_h = hi[2].max(0.0);
            let screen_min = [lo[0], lo[1] - hi[2]];
            let screen_max = [hi[0], hi[1] - lo[2]];
            if overlaps_f64(screen_min, screen_max, vmin_f64, vmax_f64) {
                receiver_height = receiver_height.max(top_h);
            }
            #[allow(clippy::cast_possible_truncation)]
            let top_f32 = top_h.min(f64::from(f32::MAX)) as f32;
            depth_range = depth_range.max(top_f32);
        }

        struct ResolvedCaster<'a> {
            input: &'a ProxyCasterInput2d,
            key: CasterGroupKey2d,
            implicit: Option<[ProxyPart2d; 2]>,
            alpha_cutoff: f32,
            texel_scale: f32,
        }
        let mut casters: Vec<ResolvedCaster<'_>> = Vec::new();

        for sp in frame.sprites {
            let scale_y = if sp.scale_xy[1].is_finite() && sp.scale_xy[1] > 0.0 {
                sp.scale_xy[1]
            } else {
                continue;
            };
            let scale_x = if sp.scale_xy[0].is_finite() && sp.scale_xy[0] > 0.0 {
                sp.scale_xy[0]
            } else {
                continue;
            };
            let has_proxy = sp.proxy.is_some();
            let mode = sp
                .surface
                .mode
                .resolve(sp.layer, has_proxy, frame.lighting_settings);
            let max_part_h = sp.proxy.as_ref().map_or(0.0_f32, |p| {
                let ts = if p.texel_scale.is_finite() && p.texel_scale > 0.0 {
                    p.texel_scale
                } else {
                    1.0
                };
                p.parts
                    .iter()
                    .map(|part| {
                        #[allow(clippy::cast_possible_truncation)]
                        let top = part_aabb_2d(&part.shape).1[2] as f32;
                        top * scale_y / ts
                    })
                    .fold(0.0_f32, f32::max)
            });

            // Conservative world AABB of the sprite quad for visible receiver height tracking:
            #[allow(clippy::cast_precision_loss)]
            let quad_w = f64::from(sp.source_rect[2]) * f64::from(scale_x);
            #[allow(clippy::cast_precision_loss)]
            let quad_h = f64::from(sp.source_rect[3]) * f64::from(scale_y);
            let spr_min = [
                sp.translation_world[0] - quad_w,
                sp.translation_world[1] - quad_h,
            ];
            let spr_max = [
                sp.translation_world[0] + quad_w,
                sp.translation_world[1] + quad_h,
            ];
            if overlaps_f64(spr_min, spr_max, vmin_f64, vmax_f64) {
                let recv_h = match mode {
                    LitMode2d::Ground => sp.surface.base_height.max(0.0),
                    LitMode2d::Card | LitMode2d::Proxy | LitMode2d::Absolute => {
                        (sp.pivot_px[1].max(0.0) * scale_y).max(max_part_h)
                    }
                    LitMode2d::Auto | LitMode2d::Unlit => 0.0,
                };
                if recv_h.is_finite() {
                    receiver_height = receiver_height.max(f64::from(recv_h));
                }
            }

            let (implicit, alpha_cutoff, texel_scale) = if let Some(proxy) = &sp.proxy {
                if !proxy.casts || !proxy.parts.iter().any(|p| p.casts) {
                    continue;
                }
                depth_range = depth_range.max(max_part_h);
                (None, proxy.alpha_cutoff, proxy.texel_scale)
            } else if let Some((bounds, cutoff)) = sp.implicit_caster {
                let parts = implicit_proxy_parts_2d(bounds, sp.pivot_px, cutoff);
                for part in &parts {
                    #[allow(clippy::cast_possible_truncation)]
                    let top = part_aabb_2d(&part.shape).1[2] as f32;
                    depth_range = depth_range.max(top * scale_y);
                }
                (Some(parts), cutoff, 1.0)
            } else {
                continue;
            };

            let key = sp
                .group_key
                .map_or(CasterGroupKey2d::Entity(sp.stable_id), |g| {
                    CasterGroupKey2d::Group(g.0)
                });
            self.groups.insert(key, 0);
            casters.push(ResolvedCaster {
                input: sp,
                key,
                implicit,
                alpha_cutoff,
                texel_scale,
            });
        }

        if casters.is_empty() && !has_valid_oblique_mesh && extra_h <= 0.0 {
            return Ok(OcclusionPassStats2d::default());
        }

        for (i, val) in self.groups.values_mut().take(0xfffe).enumerate() {
            *val = u16::try_from(i + 1).unwrap_or(0xfffe);
        }
        casters.sort_by_key(|c| c.input.stable_id);

        let is_tier0 = gpu.capabilities().tier == GpuTier::Tier0WebGl2Compat;
        let max_maps = if frame.quality == LookQuality2d::High && !is_tier0 {
            2
        } else {
            1
        };
        let max_tex_dim = gpu.capabilities().max_texture_dimension_2d;
        let art_zoom = frame.art_zoom.max(1);

        // An open encoder that recorded with the current maps gets to keep them.
        self.copies.claim(gpu, encoder, &mut self.set, |_| {
            Ok(OcclusionMapsSet2d::default())
        })?;
        for (light_id, d) in frame.lights.into_iter().take(max_maps).flatten() {
            let Some((rect, eff_offset, adjusted)) =
                fit_occlusion_map_2d(frame.view_rect, receiver_height, d, max_tex_dim)
            else {
                self.oversized_maps = self.oversized_maps.saturating_add(1);
                continue;
            };
            self.elevation_adjustments = self
                .elevation_adjustments
                .saturating_add(u32::from(adjusted));
            let w = rect.width().max(1);
            let h = rect.height().max(1);

            if self.active == self.set.maps.len() {
                let slot = self.create_map_slot(gpu, rect, eff_offset, light_id, depth_range)?;
                self.set.maps.push(slot);
            }
            let slot = &mut self.set.maps[self.active];
            if slot.size != [w, h] {
                let new_tex = gpu.create_texture(&TextureDesc {
                    label: "proxy_height_group_map_2d".to_owned(),
                    width: w,
                    height: h,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT
                        | TextureUsage::SAMPLED
                        | TextureUsage::COPY_SRC,
                    ..TextureDesc::default()
                })?;
                let old = std::mem::replace(&mut slot.entry.texture, new_tex);
                let _ = gpu.destroy_texture(old);
                slot.size = [w, h];
            }
            slot.entry.rect = rect;
            slot.entry.offset = eff_offset;
            slot.entry.light_id = light_id;
            slot.entry.depth_range = depth_range;

            // 1 texel = 1 world art pixel (`scene_zoom = 1, art_zoom = 1, density = 1`),
            // origin-shifted by `(rect.x0, rect.y0)` in `f64`.
            #[allow(clippy::cast_precision_loss)]
            let view_uniform = ProxyViewUniform2d {
                zoom_inv_target: [1.0, 1.0, 2.0 / (w as f32), 2.0 / (h as f32)],
                grid_meta: [0, 0, 1, 0],
            };
            gpu.write_buffer(slot.view_ubo, 0, bytemuck::bytes_of(&view_uniform))?;

            slot.instances.clear();
            slot.batches.clear();
            let world_origin_f64 = [f64::from(rect.x0), f64::from(rect.y0)];
            let map_min_f64 = [f64::from(rect.x0), f64::from(rect.y0)];
            let map_max_f64 = [f64::from(rect.x1), f64::from(rect.y1)];
            let mut dummy_contacts = Vec::new();
            let mut dummy_casters = 0_u32;
            let mut dummy_culled = 0_u32;

            for c in &casters {
                let gid = self.groups.get(&c.key).copied().unwrap_or(0);
                if gid == 0 {
                    continue;
                }
                let parts_slice: &[ProxyPart2d] = match (&c.input.proxy, &c.implicit) {
                    (Some(p), _) => &p.parts,
                    (None, Some(imp)) => imp.as_slice(),
                    (None, None) => continue,
                };
                append_caster_instances_2d(
                    c.input,
                    parts_slice,
                    c.alpha_cutoff,
                    c.texel_scale,
                    gid,
                    Some(eff_offset),
                    depth_range,
                    frame.shadow_settings,
                    false,
                    0.0,
                    world_origin_f64,
                    map_min_f64,
                    map_max_f64,
                    art_zoom,
                    &mut slot.instances,
                    &mut slot.batches,
                    &mut dummy_contacts,
                    &mut dummy_casters,
                    &mut dummy_culled,
                );
            }

            if slot.instances.len() > slot.vbo_cap {
                let new_cap = slot.instances.len().next_power_of_two();
                let new_buf = gpu.create_buffer(&BufferDesc {
                    label: "occlusion_map_2d_vbo".to_owned(),
                    size_bytes: (new_cap * std::mem::size_of::<ProxyInstance2d>()) as u64,
                    usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
                })?;
                let old = std::mem::replace(&mut slot.vbo, new_buf);
                let _ = gpu.destroy_buffer(old);
                slot.vbo_cap = new_cap;
            }
            if !slot.instances.is_empty() {
                gpu.write_buffer(slot.vbo, 0, bytemuck::cast_slice(&slot.instances))?;
            }

            // Light-space orthographic shear `mesh_camera` for `0xffff` oblique 2.5D mesh shadow casters,
            // origin-shifted by `(rect.x0, rect.y0)` in `f64` for `+100 km` `0-LSB` invariance:
            slot.mesh_verts.clear();
            slot.mesh_batches.clear();
            if has_valid_oblique_mesh {
                #[allow(clippy::cast_precision_loss)]
                let sx = 2.0 / (w as f32);
                #[allow(clippy::cast_precision_loss)]
                let sy = -2.0 / (h as f32);
                let inv_depth = 1.0 / depth_range.max(1.0);
                let shadow_cam = ObliqueShadowCamUniform2d {
                    mesh_camera: [
                        [sx, 0.0, 0.0, 0.0],
                        [0.0, sy, 0.0, 0.0],
                        [eff_offset[0] * sx, eff_offset[1] * sy, inv_depth, 0.0],
                        [-1.0, 1.0, 0.0, 1.0],
                    ],
                };
                gpu.write_buffer(slot.mesh_cam_ubo, 0, bytemuck::bytes_of(&shadow_cam))?;
                let mut dummy_infos = Vec::new();
                expand_oblique_mesh_inputs_2d(
                    world_origin_f64,
                    frame.oblique_meshes,
                    true,
                    &mut slot.mesh_verts,
                    &mut slot.mesh_batches,
                    &mut dummy_infos,
                );
                if slot.mesh_verts.len() > slot.mesh_vbo_cap {
                    let new_cap = slot.mesh_verts.len().next_power_of_two();
                    let new_buf = gpu.create_buffer(&BufferDesc {
                        label: "occlusion_map_2d_mesh_vbo".to_owned(),
                        size_bytes: (new_cap * std::mem::size_of::<GpuObliqueVertex2d>()) as u64,
                        usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
                    })?;
                    let old = std::mem::replace(&mut slot.mesh_vbo, new_buf);
                    let _ = gpu.destroy_buffer(old);
                    slot.mesh_vbo_cap = new_cap;
                }
                if !slot.mesh_verts.is_empty() {
                    gpu.write_buffer(slot.mesh_vbo, 0, bytemuck::cast_slice(&slot.mesh_verts))?;
                }
            }
            self.active += 1;
        }

        // Reconcile render-only Depth16Unorm pool for the active map sizes:
        let active_sizes: Vec<[u32; 2]> = self.set.maps[..self.active]
            .iter()
            .map(|m| m.size)
            .collect();
        let mut stale_depths = Vec::new();
        self.set.depth_pool.retain(|d| {
            if active_sizes.contains(&d.size) {
                true
            } else {
                stale_depths.push(d.texture);
                false
            }
        });
        for tex in stale_depths {
            let _ = gpu.destroy_texture(tex);
        }
        for sz in &active_sizes {
            if !self.set.depth_pool.iter().any(|d| d.size == *sz) {
                let depth_tex = gpu.create_texture(&TextureDesc {
                    label: "occlusion_map_2d_depth16".to_owned(),
                    width: sz[0],
                    height: sz[1],
                    format: TextureFormat::Depth16Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                })?;
                self.set.depth_pool.push(DepthPoolEntry2d {
                    size: *sz,
                    texture: depth_tex,
                });
            }
        }

        let mut total_instances = 0_u32;
        let mut total_mesh_verts = 0_u32;
        let mut total_draws = 0_u32;
        let rgba_pipe = self.rgba_pipe;
        let palette_pipe = self.palette_pipe;
        let mesh_caster_pipe = self.mesh_caster_pipe;
        let white_1x1_bg = self.white_1x1_bg;

        for map_idx in 0..self.active {
            let slot_size = self.set.maps[map_idx].size;
            let color_tex = self.set.maps[map_idx].entry.texture;
            let view_bg = self.set.maps[map_idx].view_bg;
            let vbo = self.set.maps[map_idx].vbo;
            let mesh_cam_bg = self.set.maps[map_idx].mesh_cam_bg;
            let mesh_vbo = self.set.maps[map_idx].mesh_vbo;
            let depth_tex = self
                .set
                .depth_pool
                .iter()
                .find(|d| d.size == slot_size)
                .map(|d| d.texture)
                .ok_or_else(|| GpuError::InvalidDescriptor {
                    field: "occlusion_depth",
                    detail: "missing pooled Depth16Unorm attachment".to_owned(),
                })?;

            total_instances = total_instances
                .saturating_add(u32::try_from(self.set.maps[map_idx].instances.len()).unwrap_or(0));
            total_mesh_verts = total_mesh_verts.saturating_add(
                u32::try_from(self.set.maps[map_idx].mesh_verts.len()).unwrap_or(0),
            );

            let mut temp_bgs: Vec<BindGroupHandle> = Vec::with_capacity(
                self.set.maps[map_idx].batches.len() + self.set.maps[map_idx].mesh_batches.len(),
            );
            let mut prepared_meshes: Vec<(BindGroupHandle, std::ops::Range<u32>)> =
                Vec::with_capacity(self.set.maps[map_idx].mesh_batches.len());
            for mb in &self.set.maps[map_idx].mesh_batches {
                let bg = if let Some(tex) = mb.texture {
                    match gpu.create_bind_group(&BindGroupDesc {
                        label: "occlusion_map_2d_mesh_tex_bg".to_owned(),
                        layout: self.mesh_tex_bgl,
                        entries: vec![
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Texture(tex),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Sampler(self.nearest_sampler),
                            },
                        ],
                    }) {
                        Ok(bg) => {
                            temp_bgs.push(bg);
                            bg
                        }
                        Err(err) => {
                            for b in temp_bgs {
                                let _ = gpu.destroy_bind_group(b);
                            }
                            return Err(err);
                        }
                    }
                } else {
                    white_1x1_bg
                };
                prepared_meshes.push((bg, mb.range.clone()));
            }
            let mut prepared: Vec<(bool, BindGroupHandle, u32, u32)> =
                Vec::with_capacity(self.set.maps[map_idx].batches.len());
            for run in &self.set.maps[map_idx].batches {
                let (is_pal, bg_res) = match run.source {
                    ProxySpriteSource2d::Rgba { texture } => (
                        false,
                        gpu.create_bind_group(&BindGroupDesc {
                            label: "occlusion_map_2d_rgba_bg".to_owned(),
                            layout: self.rgba_bgl,
                            entries: vec![BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Texture(texture),
                            }],
                        }),
                    ),
                    ProxySpriteSource2d::IndexedPalette {
                        index_texture,
                        palette_texture,
                        ..
                    } => (
                        true,
                        gpu.create_bind_group(&BindGroupDesc {
                            label: "occlusion_map_2d_pal_bg".to_owned(),
                            layout: self.palette_bgl,
                            entries: vec![
                                BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::Texture(index_texture),
                                },
                                BindGroupEntry {
                                    binding: 1,
                                    resource: BindingResource::Texture(palette_texture),
                                },
                            ],
                        }),
                    ),
                };
                match bg_res {
                    Ok(bg) => {
                        temp_bgs.push(bg);
                        prepared.push((is_pal, bg, run.start, run.count));
                    }
                    Err(err) => {
                        for b in temp_bgs {
                            let _ = gpu.destroy_bind_group(b);
                        }
                        return Err(err);
                    }
                }
            }

            let pass_res = encoder.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "world2d_proxy_occlusion".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        color_tex,
                        ClearColor::TRANSPARENT,
                    )],
                    depth_attachment: Some(DepthAttachment {
                        texture: depth_tex,
                        load: LoadOp::Clear(0.0),
                        store: StoreOp::Discard,
                        stencil: None,
                    }),
                },
                |rp| {
                    // Draw oblique 2.5D mesh shadow casters FIRST (`0xffff` group ID), so equal-height
                    // ties under strict `CompareOp::Greater` retain `0xffff` (`engine_render::lighting::occlusion_pass` parity):
                    if !prepared_meshes.is_empty() {
                        rp.set_pipeline(mesh_caster_pipe)?;
                        rp.set_bind_group(0, mesh_cam_bg)?;
                        rp.set_vertex_buffer(0, mesh_vbo)?;
                        for (tex_bg, range) in &prepared_meshes {
                            rp.set_bind_group(1, *tex_bg)?;
                            rp.draw(range.clone(), 0..1);
                            total_draws = total_draws.saturating_add(1);
                        }
                    }
                    for &(is_pal, tex_bg, start, count) in &prepared {
                        rp.set_pipeline(if is_pal { palette_pipe } else { rgba_pipe })?;
                        rp.set_bind_group(0, view_bg)?;
                        rp.set_bind_group(1, tex_bg)?;
                        rp.set_vertex_buffer(0, vbo)?;
                        rp.draw(0..4, start..start + count);
                        total_draws = total_draws.saturating_add(1);
                    }
                    Ok(())
                },
            );
            for bg in temp_bgs {
                let _ = gpu.destroy_bind_group(bg);
            }
            pass_res?;
        }

        Ok(OcclusionPassStats2d {
            active_maps: u32::try_from(self.active).unwrap_or(0),
            elevation_adjustments: self.elevation_adjustments,
            oversized_maps: self.oversized_maps,
            part_instances: total_instances,
            oblique_mesh_vertices: total_mesh_verts,
            draw_calls: total_draws,
        })
    }

    fn create_map_slot(
        &self,
        gpu: &mut GpuDevice,
        rect: IRect2d,
        offset: [f32; 2],
        light_id: u64,
        depth_range: f32,
    ) -> Result<OcclusionMapSlot2d, GpuError> {
        let w = rect.width().max(1);
        let h = rect.height().max(1);
        let view_bgl = self.view_bgl;
        let mesh_cam_bgl = self.mesh_cam_bgl;
        gpu.run_transactional(|gpu| {
            let texture = gpu.create_texture(&TextureDesc {
                label: "proxy_height_group_map_2d".to_owned(),
                width: w,
                height: h,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?;
            let view_ubo = gpu.create_buffer(&BufferDesc {
                label: "occlusion_map_2d_view_ubo".to_owned(),
                size_bytes: std::mem::size_of::<ProxyViewUniform2d>() as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            let view_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "occlusion_map_2d_view_bg".to_owned(),
                layout: view_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: view_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })?;
            let init_cap = 16_usize;
            let vbo = gpu.create_buffer(&BufferDesc {
                label: "occlusion_map_2d_vbo".to_owned(),
                size_bytes: (init_cap * std::mem::size_of::<ProxyInstance2d>()) as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            let mesh_cam_ubo = gpu.create_buffer(&BufferDesc {
                label: "occlusion_map_2d_mesh_cam_ubo".to_owned(),
                size_bytes: std::mem::size_of::<ObliqueShadowCamUniform2d>() as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            let mesh_cam_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "occlusion_map_2d_mesh_cam_bg".to_owned(),
                layout: mesh_cam_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: mesh_cam_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            })?;
            let init_mesh_cap = 32_usize;
            let mesh_vbo = gpu.create_buffer(&BufferDesc {
                label: "occlusion_map_2d_mesh_vbo".to_owned(),
                size_bytes: (init_mesh_cap * std::mem::size_of::<GpuObliqueVertex2d>()) as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            Ok(OcclusionMapSlot2d {
                entry: GpuOcclusionMapEntry2d {
                    rect,
                    offset,
                    light_id,
                    texture,
                    depth_range,
                },
                size: [w, h],
                view_ubo,
                view_bg,
                vbo,
                vbo_cap: init_cap,
                instances: Vec::with_capacity(init_cap),
                batches: Vec::new(),
                mesh_cam_ubo,
                mesh_cam_bg,
                mesh_vbo,
                mesh_vbo_cap: init_mesh_cap,
                mesh_verts: Vec::with_capacity(init_mesh_cap),
                mesh_batches: Vec::new(),
            })
        })
    }

    /// Destroys all GPU resources owned by this [`OcclusionMap2dPass`].
    pub fn destroy(mut self, gpu: &mut GpuDevice) {
        self.copies.destroy(gpu);
        std::mem::take(&mut self.set).destroy(gpu);
        let _ = gpu.destroy_render_pipeline(self.rgba_pipe);
        let _ = gpu.destroy_render_pipeline(self.palette_pipe);
        let _ = gpu.destroy_render_pipeline(self.mesh_caster_pipe);
        let _ = gpu.destroy_shader(self.rgba_shader);
        let _ = gpu.destroy_shader(self.palette_shader);
        let _ = gpu.destroy_shader(self.mesh_caster_shader);
        let _ = gpu.destroy_bind_group(self.white_1x1_bg);
        let _ = gpu.destroy_texture(self.white_1x1_tex);
        let _ = gpu.destroy_sampler(self.nearest_sampler);
        let _ = gpu.destroy_bind_group_layout(self.view_bgl);
        let _ = gpu.destroy_bind_group_layout(self.rgba_bgl);
        let _ = gpu.destroy_bind_group_layout(self.palette_bgl);
        let _ = gpu.destroy_bind_group_layout(self.mesh_cam_bgl);
        let _ = gpu.destroy_bind_group_layout(self.mesh_tex_bgl);
    }
}

/// Unpacks a `4`-byte `[z_lo, z_hi, id_lo, id_hi]` GPU occlusion-map texel into
/// `(zq_px, group_id_u16)` (`zq_px = f32(u16::from_le_bytes([z_lo, z_hi])) / 16.0`).
#[inline]
#[must_use]
pub fn unpack_occlusion_texel_rgba8_2d(rgba: [u8; 4]) -> (f32, u16) {
    let z_bits = u16::from_le_bytes([rgba[0], rgba[1]]);
    let group_id = u16::from_le_bytes([rgba[2], rgba[3]]);
    (f32::from(z_bits) / 16.0, group_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world_space::light_direction_2d;

    #[cfg(feature = "naga-validate")]
    #[test]
    fn proxy_and_occlusion_wgsl_validate_for_webgl2_glsl_es300_contract() {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };

        let rgba_contract = ShaderContract {
            name: "proxy_occlusion_rgba_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: PROXY_OCCLUSION_RGBA_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_proxy"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_proxy_mask"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_occlusion"),
                EntryPointSpec::new(ShaderStage::Vertex, "vs_contact"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_contact"),
            ],
            ..ShaderContract::default()
        };
        let rgba_report = validate_contract(&rgba_contract).unwrap();
        assert_eq!(
            rgba_report
                .structs
                .get("ProxyViewUniform2d")
                .map(|l| l.size_bytes),
            Some(32)
        );

        let pal_contract = ShaderContract {
            name: "proxy_occlusion_palette_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: PROXY_OCCLUSION_PALETTE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_proxy"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_proxy_palette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_occlusion_palette"),
            ],
            ..ShaderContract::default()
        };
        validate_contract(&pal_contract).unwrap();

        let mesh_caster_contract = ShaderContract {
            name: "oblique_mesh_shadow_caster_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: OBLIQUE_MESH_SHADOW_CASTER_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_oblique_mesh_caster"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_oblique_mesh_caster"),
            ],
            ..ShaderContract::default()
        };
        validate_contract(&mesh_caster_contract).unwrap();
    }

    #[test]
    fn fit_occlusion_map_raises_elevation_only_to_fit_world_grid() {
        let view = IRect2d::new(-64, -20, 32, 44);
        let (full, d, clamped) = fit_occlusion_map_2d(view, 20.0, [-1.0, 0.5], 128).unwrap();
        assert_eq!(full, IRect2d::new(-84, -20, 32, 74));
        assert_eq!(d, [-1.0, 0.5]);
        assert!(!clamped);

        let (small, d_clamped, clamped2) =
            fit_occlusion_map_2d(view, 20.0, [-1.0, 0.5], 105).unwrap();
        assert_eq!(small.width(), 105);
        assert!((d_clamped[0] - (-d_clamped[1] * 2.0)).abs() < 1e-6);
        assert!(clamped2);
        assert!(fit_occlusion_map_2d(view, 60.0, [0.0, 0.0], 105).is_none());
    }

    #[test]
    fn shadow_lights_selection_ranks_energy_breaks_ties_by_id_and_freezes_reduced_motion() {
        let settings = LightingSettings2d {
            enabled: true,
            min_shadow_elevation_deg: 50.0,
            shadow_step_deg: 5.0,
            ..LightingSettings2d::default()
        };
        let sun_a = ExtractedDirectionalLight2d {
            stable_id: 20,
            direction: light_direction_2d(240.0, 60.0),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            shadows: true,
        };
        let sun_b_tie = ExtractedDirectionalLight2d {
            stable_id: 10,
            direction: light_direction_2d(120.0, 60.0),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            shadows: true,
        };
        let moon_weak = ExtractedDirectionalLight2d {
            stable_id: 1,
            direction: light_direction_2d(180.0, 55.0),
            color: [0.5, 0.5, 1.0],
            intensity: 0.2,
            shadows: true,
        };
        // Unsorted input still breaks equal-energy tie in favor of smaller stable_id (10 before 20)!
        let ranked = select_shadow_lights_2d(&[sun_a, moon_weak, sun_b_tie], &settings);
        assert_eq!(ranked[0].unwrap().0, 10);
        assert_eq!(ranked[1].unwrap().0, 20);

        let mut dirs = ShadowDirections2d::default();
        let initial = dirs.select(Some(&[sun_b_tie]), &settings, Some(7));
        let moved = ExtractedDirectionalLight2d {
            direction: light_direction_2d(200.0, 55.0),
            ..sun_b_tie
        };
        let frozen = dirs.select(Some(&[moved]), &settings, Some(7));
        assert_eq!(
            initial, frozen,
            "same reduced-motion period must keep frozen shadow direction"
        );
        let unfrozen = dirs.select(Some(&[moved]), &settings, Some(8));
        assert_ne!(
            initial, unfrozen,
            "new period must refresh shadow direction"
        );
    }

    #[test]
    fn shape_words_and_implicit_proxy_parts_match_origin_main() {
        let gable = PartShape2d::Gable {
            min: [-10.0, -4.0],
            max: [10.0, 0.0],
            eave: 6.0,
            ridge: 16.0,
            axis: GableAxis2d::Y,
        };
        let [a, b, roof] = ProxyInstance2d::shape_words(&gable);
        assert_eq!(a, [-10.0, -4.0, 0.0, 1.0]);
        assert_eq!(b, [10.0, 0.0, 16.0, 0.0]);
        assert_eq!(roof, [1.0, 16.0, 16.0, 0.0]);

        let imp = implicit_proxy_parts_2d(
            OpaqueBounds2d {
                min_px: [2, 4],
                max_px: [14, 28],
            },
            [8.0, 28.0],
            0.05,
        );
        assert!(imp[0].is_carved());
        assert!(!imp[1].is_carved());
    }
}
