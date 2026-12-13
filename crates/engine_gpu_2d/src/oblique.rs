//! 2.5D textured `(X, Y, H)` `ObliqueMesh2d` & `YSort2d` / `LightProxy2d` per-pixel depth
//! integration (`ADR-0008` + `engine_render::oblique` parity, WebGL2 `GLSL ES 3.00` and WebGPU
//! portable, `+100,000 km` camera-relative precision, zero GPU cost when unused).

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode, BufferDesc, BufferHandle,
    BufferRingDesc, BufferUsage, ColorTargetState, CompareOp, CullMode, DepthState,
    DynamicBufferRing, GpuDevice, GpuError, PrimitiveTopology, RenderPipelineDesc,
    RenderPipelineHandle, ShaderDesc, ShaderHandle, ShaderStages, TextureDesc, TextureFormat,
    TextureHandle, TextureSlotHandle, TextureUsage, VertexAttribute, VertexBufferLayout,
    VertexFormat, VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::camera::{Camera2d, Camera2dUniform, mul_mat4_vec4_2d};
use crate::light_proxy2d::{GableAxis2d, LightProxy2d, PartShape2d, reconstruct_proxy_2d};
use crate::renderer::Sprite2d;
use crate::sort_key::{RenderLayer2d, YSort2d};
use crate::world_space::to_plane_2d;

/// Maximum expanded `ObliqueMesh2d` triangle vertices emitted per frame (`32,768`).
pub const MAX_OBLIQUE_VERTICES_2D: u32 = 32_768;

/// Maximum distinct [`LightProxy2d`] definitions uploaded to the oblique sprite depth pass per
/// frame (`32 * 8 * 3 * 16 = 12,288` bytes `<= 16,384` WebGL2 uniform-buffer limit).
pub const MAX_OBLIQUE_PROXIES_2D: u32 = 32;

/// One local `(X, Y, H)` vertex of an [`ObliqueGeometry2d`] (`engine_render::oblique::ObliqueVertex` parity).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ObliqueVertex2d {
    /// Local lighting-space position `[X, Y, H]` in world pixels.
    pub position: [f32; 3],
    /// Texture UV `[u, v]`.
    pub uv: [f32; 2],
    /// Per-vertex RGBA multiplier `[r, g, b, a]`.
    pub tint: [f32; 4],
}

impl ObliqueVertex2d {
    /// Creates an [`ObliqueVertex2d`] with opaque white tint (`[1.0; 4]`).
    #[must_use]
    pub const fn new(position: [f32; 3], uv: [f32; 2]) -> Self {
        Self {
            position,
            uv,
            tint: [1.0, 1.0, 1.0, 1.0],
        }
    }

    /// Creates an [`ObliqueVertex2d`] with explicit `tint`.
    #[must_use]
    pub const fn with_tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }
}

/// Structured validation error returned by [`ObliqueGeometry2d::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObliqueGeometryError2d {
    /// Index buffer is empty, not a multiple of `3`, or exceeds `u32::MAX`.
    EmptyOrNonTriangularIndices {
        /// Supplied index count (`u64` fixed-width).
        index_count: u64,
    },
    /// Triangle index exceeds `vertices.len()`.
    IndexOutOfBounds {
        /// Offending triangle index.
        index: u32,
        /// Available vertex count.
        vertex_count: u32,
    },
    /// Vertex contains `NaN` or `±Inf` in `position`, `uv`, or `tint`.
    NonFiniteVertex {
        /// Zero-based vertex index.
        vertex_index: u32,
    },
}

impl fmt::Display for ObliqueGeometryError2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyOrNonTriangularIndices { index_count } => write!(
                f,
                "expected non-empty triangle index list divisible by 3, got {index_count}"
            ),
            Self::IndexOutOfBounds {
                index,
                vertex_count,
            } => write!(
                f,
                "oblique triangle index {index} outside vertex array of length {vertex_count}"
            ),
            Self::NonFiniteVertex { vertex_index } => {
                write!(f, "non-finite oblique vertex at index {vertex_index}")
            }
        }
    }
}

impl std::error::Error for ObliqueGeometryError2d {}

/// Validated indexed `(X, Y, H)` triangle mesh geometry (`engine_render::oblique::ObliqueGeometry` parity).
#[derive(Debug, Clone, PartialEq)]
pub struct ObliqueGeometry2d {
    min: [f32; 3],
    max: [f32; 3],
    vertices: Box<[ObliqueVertex2d]>,
    indices: Box<[u32]>,
}

impl ObliqueGeometry2d {
    /// Validates `vertices` and `indices`, computing the indexed `(X, Y, H)` AABB `(min, max)`.
    pub fn new(
        vertices: Vec<ObliqueVertex2d>,
        indices: Vec<u32>,
    ) -> Result<Self, ObliqueGeometryError2d> {
        let idx_u64 = u64::try_from(indices.len()).unwrap_or(u64::MAX);
        if indices.is_empty()
            || !indices.len().is_multiple_of(3)
            || u32::try_from(indices.len()).is_err()
        {
            return Err(ObliqueGeometryError2d::EmptyOrNonTriangularIndices {
                index_count: idx_u64,
            });
        }
        let v_count_u32 = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
        for (vi, v) in vertices.iter().enumerate() {
            let finite = v.position.iter().all(|x| x.is_finite())
                && v.uv.iter().all(|x| x.is_finite())
                && v.tint.iter().all(|x| x.is_finite());
            if !finite {
                return Err(ObliqueGeometryError2d::NonFiniteVertex {
                    vertex_index: u32::try_from(vi).unwrap_or(u32::MAX),
                });
            }
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for &idx in &indices {
            let Ok(iu) = usize::try_from(idx) else {
                return Err(ObliqueGeometryError2d::IndexOutOfBounds {
                    index: idx,
                    vertex_count: v_count_u32,
                });
            };
            let Some(v) = vertices.get(iu) else {
                return Err(ObliqueGeometryError2d::IndexOutOfBounds {
                    index: idx,
                    vertex_count: v_count_u32,
                });
            };
            for ax in 0..3 {
                min[ax] = min[ax].min(v.position[ax]);
                max[ax] = max[ax].max(v.position[ax]);
            }
        }
        Ok(Self {
            min,
            max,
            vertices: vertices.into_boxed_slice(),
            indices: indices.into_boxed_slice(),
        })
    }

    /// Convenience 2-triangle quad `[p0, p1, p2, p3]` (`[0, 1, 2, 0, 2, 3]`).
    pub fn quad(
        positions: [[f32; 3]; 4],
        uvs: [[f32; 2]; 4],
        tint: [f32; 4],
    ) -> Result<Self, ObliqueGeometryError2d> {
        let verts = vec![
            ObliqueVertex2d::new(positions[0], uvs[0]).with_tint(tint),
            ObliqueVertex2d::new(positions[1], uvs[1]).with_tint(tint),
            ObliqueVertex2d::new(positions[2], uvs[2]).with_tint(tint),
            ObliqueVertex2d::new(positions[3], uvs[3]).with_tint(tint),
        ];
        Self::new(verts, vec![0, 1, 2, 0, 2, 3])
    }

    /// Minimum `[X, Y, H]` corner across indexed vertices.
    #[must_use]
    pub const fn min(&self) -> [f32; 3] {
        self.min
    }

    /// Maximum `[X, Y, H]` corner across indexed vertices.
    #[must_use]
    pub const fn max(&self) -> [f32; 3] {
        self.max
    }

    /// Vertex slice.
    #[must_use]
    pub fn vertices(&self) -> &[ObliqueVertex2d] {
        &self.vertices
    }

    /// Triangle index slice (`len % 3 == 0`).
    #[must_use]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }
}

/// Opaque or alpha-cutout 2.5D `(X, Y, H)` mesh instance rendered in 2D world space
/// (`engine_render::oblique::ObliqueMesh2d` parity).
///
/// Ground layers (`< RenderLayer2d::ACTORS`) paint first without writing depth; `ObliqueMesh2d`
/// triangles Z-buffer against one another (`Y + H`), and crossing actor sprites
/// (`>= RenderLayer2d::ACTORS`) compare their reconstructed `(Y + H)` depth per pixel.
#[derive(Debug, Clone, PartialEq)]
pub struct ObliqueMesh2d {
    /// Shared validated `(X, Y, H)` triangle geometry.
    pub geometry: Arc<ObliqueGeometry2d>,
    /// Optional RGBA8 texture slot (`None` binds the lazy `1×1` opaque white texture).
    pub texture: Option<TextureSlotHandle>,
    /// 2D ground-plane translation `[tx, ty]` in world pixels.
    pub translation_px: [f32; 2],
    /// 2D ground-plane rotation in radians (around `+H`, screen-clockwise).
    pub rotation_rad: f32,
    /// 2D ground-plane scale `[sx, sy]`.
    pub scale: [f32; 2],
    /// Constant world-pixel height added to scaled vertex `H` (`0.0` default).
    pub base_height: f32,
    /// Multiplier on local vertex `position[2]` (`1.0` default).
    pub height_scale: f32,
    /// Cutout threshold: fragments with `(tex.a * tint.a) <= alpha_cutoff` discard (`0.5` default).
    pub alpha_cutoff: f32,
    /// Deterministic draw-order ID.
    pub stable_id: u64,
}

impl ObliqueMesh2d {
    /// Creates an [`ObliqueMesh2d`] with identity ground transform, `base_height = 0.0`,
    /// `height_scale = 1.0`, and `alpha_cutoff = 0.5`.
    #[must_use]
    pub fn new(geometry: Arc<ObliqueGeometry2d>, texture: Option<TextureSlotHandle>) -> Self {
        Self {
            geometry,
            texture,
            translation_px: [0.0, 0.0],
            rotation_rad: 0.0,
            scale: [1.0, 1.0],
            base_height: 0.0,
            height_scale: 1.0,
            alpha_cutoff: 0.5,
            stable_id: 0,
        }
    }

    /// Sets 2D ground-plane `translation_px`.
    #[must_use]
    pub const fn with_translation(mut self, translation_px: [f32; 2]) -> Self {
        self.translation_px = translation_px;
        self
    }

    /// Sets 2D ground-plane `rotation_rad`.
    #[must_use]
    pub const fn with_rotation_rad(mut self, rotation_rad: f32) -> Self {
        self.rotation_rad = rotation_rad;
        self
    }

    /// Sets 2D ground-plane `scale`.
    #[must_use]
    pub const fn with_scale(mut self, scale: [f32; 2]) -> Self {
        self.scale = scale;
        self
    }

    /// Sets `base_height` added to vertex `H`.
    #[must_use]
    pub const fn with_base_height(mut self, base_height: f32) -> Self {
        self.base_height = base_height;
        self
    }

    /// Sets `height_scale` multiplying local vertex `H`.
    #[must_use]
    pub const fn with_height_scale(mut self, height_scale: f32) -> Self {
        self.height_scale = height_scale;
        self
    }

    /// Sets strict cutout threshold (`rgba.a <= alpha_cutoff` discards).
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.alpha_cutoff = alpha_cutoff;
        self
    }

    /// Sets deterministic `stable_id`.
    #[must_use]
    pub const fn with_stable_id(mut self, stable_id: u64) -> Self {
        self.stable_id = stable_id;
        self
    }

    /// Transforms a local `(X, Y, H)` vertex into world `(X, Y, H)` in `f64`, returning `None` if
    /// any transform parameter or result is non-finite.
    #[must_use]
    pub fn transform_vertex_f64(&self, local_xyh: [f32; 3]) -> Option<[f64; 3]> {
        if !self.translation_px[0].is_finite()
            || !self.translation_px[1].is_finite()
            || !self.rotation_rad.is_finite()
            || !self.scale[0].is_finite()
            || !self.scale[1].is_finite()
            || !self.base_height.is_finite()
            || !self.height_scale.is_finite()
            || !self.alpha_cutoff.is_finite()
        {
            return None;
        }
        let sx = f64::from(local_xyh[0]) * f64::from(self.scale[0]);
        let sy = f64::from(local_xyh[1]) * f64::from(self.scale[1]);
        let (sin_r, cos_r) = f64::from(self.rotation_rad).sin_cos();
        let wx = f64::from(self.translation_px[0]) + (sx * cos_r - sy * sin_r);
        let wy = f64::from(self.translation_px[1]) + (sx * sin_r + sy * cos_r);
        let wh =
            f64::from(self.base_height) + f64::from(local_xyh[2]) * f64::from(self.height_scale);
        (wx.is_finite() && wy.is_finite() && wh.is_finite()).then_some([wx, wy, wh])
    }

    /// Computes world `(X, Y, H)` AABB `(min, max)`, or `None` if any transform parameter overflows.
    #[must_use]
    pub fn world_bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &x in &[self.geometry.min[0], self.geometry.max[0]] {
            for &y in &[self.geometry.min[1], self.geometry.max[1]] {
                for &h in &[self.geometry.min[2], self.geometry.max[2]] {
                    let p = self.transform_vertex_f64([x, y, h])?;
                    for ax in 0..3 {
                        lo[ax] = lo[ax].min(p[ax]);
                        hi[ax] = hi[ax].max(p[ax]);
                    }
                }
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let min = [lo[0] as f32, lo[1] as f32, lo[2] as f32];
        #[allow(clippy::cast_possible_truncation)]
        let max = [hi[0] as f32, hi[1] as f32, hi[2] as f32];
        (min.iter().all(|v| v.is_finite()) && max.iter().all(|v| v.is_finite()))
            .then_some((min, max))
    }
}

/// Sprite submission for [`crate::Renderer2d::render_with_oblique`] pairing a [`Sprite2d`] with an
/// optional raised-ground `base_height`, explicit `foot_px` override, and convex [`LightProxy2d`]
/// for per-pixel `(Y + H)` depth testing against [`ObliqueMesh2d`] geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct ObliqueSprite2d {
    /// Base 2D sprite (layer, blend, UV, rotation, sway shear, tint, `ysort`, `stable_id`).
    pub sprite: Sprite2d,
    /// Ground elevation `H` beneath the sprite's foot (`0.0` default; e.g. standing on a bridge deck).
    pub base_height: f32,
    /// Optional explicit world-plane foot `[fx, fy]` (`None` uses `[pos.x + 0.5*size.x, sort_y + ysort.foot_offset_y]`).
    pub foot_px: Option<[f32; 2]>,
    /// Optional 3D convex stand-in reconstructing per-texel height `H` above the foot.
    pub proxy: Option<LightProxy2d>,
}

impl From<Sprite2d> for ObliqueSprite2d {
    fn from(sprite: Sprite2d) -> Self {
        Self::new(sprite)
    }
}

impl ObliqueSprite2d {
    /// Wraps `sprite` with `base_height = 0.0` and upright card height reconstruction.
    #[must_use]
    pub const fn new(sprite: Sprite2d) -> Self {
        Self {
            sprite,
            base_height: 0.0,
            foot_px: None,
            proxy: None,
        }
    }

    /// Sets raised-floor `base_height` in world pixels.
    #[must_use]
    pub const fn with_base_height(mut self, base_height: f32) -> Self {
        self.base_height = base_height;
        self
    }

    /// Overrides the world-plane ground contact foot `[fx, fy]`.
    #[must_use]
    pub const fn with_foot_px(mut self, foot_px: [f32; 2]) -> Self {
        self.foot_px = Some(foot_px);
        self
    }

    /// Attaches a convex [`LightProxy2d`] for 3D height reconstruction (`invalid` proxies gracefully
    /// fall back to upright card height per `ADR-0007` §3).
    #[must_use]
    pub fn with_proxy(mut self, proxy: LightProxy2d) -> Self {
        self.proxy = Some(proxy);
        self
    }

    /// Sets [`YSort2d`] on the inner sprite.
    #[must_use]
    pub const fn with_ysort(mut self, ysort: YSort2d) -> Self {
        self.sprite.ysort = Some(ysort);
        self
    }

    /// Resolved 2D world-plane foot `[fx, fy]` in `f64`.
    #[must_use]
    pub fn resolved_foot_f64(&self) -> [f64; 2] {
        if let Some(fp) = self.foot_px
            && fp[0].is_finite()
            && fp[1].is_finite()
        {
            return [f64::from(fp[0]), f64::from(fp[1])];
        }
        let fx = f64::from(self.sprite.pos_px[0]) + 0.5 * f64::from(self.sprite.size_px[0]);
        let fy_off = self.sprite.ysort.map_or(0.0, |ys| {
            if ys.foot_offset_y.is_finite() {
                f64::from(ys.foot_offset_y)
            } else {
                0.0
            }
        });
        let base_y = if self.sprite.sort_y.is_finite() {
            f64::from(self.sprite.sort_y)
        } else {
            f64::from(self.sprite.pos_px[1]) + f64::from(self.sprite.size_px[1])
        };
        [fx, base_y + fy_off]
    }
}

/// Expanded `56`-byte GPU vertex for [`OBLIQUE_MESH_2D_WGSL`] (`engine_render::oblique::pass` layout).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GpuObliqueVertex2d {
    /// Camera-relative `[X - origin_x, Y - origin_y, H]` in world pixels.
    pub xyh: [f32; 3],
    /// Texture UV `[u, v]`.
    pub uv: [f32; 2],
    /// Vertex RGBA tint.
    pub tint: [f32; 4],
    /// Strict alpha cutoff (`rgba.a <= cutoff` discards).
    pub cutoff: f32,
    /// Outward flat triangle normal oriented toward `+Y + +H`.
    pub normal: [f32; 3],
    /// Deterministic mesh draw index.
    pub mesh_index: u32,
}

const _: () = {
    assert!(std::mem::size_of::<GpuObliqueVertex2d>() == 56);
};

impl GpuObliqueVertex2d {
    /// `56`-byte vertex buffer layout (`@location(0)` `xyh`, `@location(1)` `uv`, `@location(2)`
    /// `tint`, `@location(3)` `cutoff`, `@location(4)` `normal`, `@location(5)` `mesh_index`).
    #[must_use]
    pub fn vertex_layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 56,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 12,
                    shader_location: 1,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x4,
                    offset: 20,
                    shader_location: 2,
                },
                VertexAttribute {
                    format: VertexFormat::Float32,
                    offset: 36,
                    shader_location: 3,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x3,
                    offset: 40,
                    shader_location: 4,
                },
                VertexAttribute {
                    format: VertexFormat::Uint32,
                    offset: 52,
                    shader_location: 5,
                },
            ],
        }
    }
}

/// `+100 km`-safe `f64` 2.5D oblique mesh submission for [`crate::OcclusionMap2dPass`] (`0xffff`
/// directional shadow casting) and [`crate::Lit2dPass`] (`Absolute`-mode lit mesh shading &
/// `(Y + H)` Z-buffered sprite crossing).
#[derive(Debug, Clone, PartialEq)]
pub struct ObliqueMeshInput2d {
    /// Deterministic entity/mesh ID (breaks draw-order ties and determines `mesh_index`).
    pub stable_id: u64,
    /// Validated `(X, Y, H)` triangle geometry.
    pub geometry: Arc<ObliqueGeometry2d>,
    /// Optional `Rgba8Unorm` GPU texture handle (`None` binds a `1×1` opaque white texture).
    pub texture: Option<TextureHandle>,
    /// `f64` world-space ground-plane translation `[tx, ty]` in world pixels (`+100 km`-safe).
    pub translation_world: [f64; 2],
    /// Ground-plane rotation in radians around `+H`.
    pub rotation_rad: f32,
    /// Ground-plane `[sx, sy]` scale (`[1.0, 1.0]` default).
    pub scale: [f32; 2],
    /// Constant world-pixel height added to scaled vertex `H` (`0.0` default).
    pub base_height: f32,
    /// Multiplier on local vertex `position[2]` (`1.0` default).
    pub height_scale: f32,
    /// Cutout threshold (`rgba.a <= alpha_cutoff` discards; `0.5` default).
    pub alpha_cutoff: f32,
    /// Optional directional wrap override (`None` uses [`crate::LightingSettings2d::wrap`]).
    pub wrap_override: Option<f32>,
    /// Hardware face culling for forward lit drawing (`CullMode::None` default; shadow casting
    /// always uses `CullMode::None` per `engine_render::oblique`).
    pub cull_mode: CullMode,
}

impl ObliqueMeshInput2d {
    /// Creates an [`ObliqueMeshInput2d`] with identity transform, `alpha_cutoff = 0.5`, and `CullMode::None`.
    #[must_use]
    pub fn new(
        stable_id: u64,
        geometry: Arc<ObliqueGeometry2d>,
        texture: Option<TextureHandle>,
    ) -> Self {
        Self {
            stable_id,
            geometry,
            texture,
            translation_world: [0.0, 0.0],
            rotation_rad: 0.0,
            scale: [1.0, 1.0],
            base_height: 0.0,
            height_scale: 1.0,
            alpha_cutoff: 0.5,
            wrap_override: None,
            cull_mode: CullMode::None,
        }
    }

    /// Sets `f64` world-space `translation_world` (`[tx, ty]` in world pixels).
    #[must_use]
    pub const fn with_translation_world(mut self, translation_world: [f64; 2]) -> Self {
        self.translation_world = translation_world;
        self
    }

    /// Sets ground-plane `rotation_rad`.
    #[must_use]
    pub const fn with_rotation_rad(mut self, rotation_rad: f32) -> Self {
        self.rotation_rad = rotation_rad;
        self
    }

    /// Sets ground-plane `scale`.
    #[must_use]
    pub const fn with_scale(mut self, scale: [f32; 2]) -> Self {
        self.scale = scale;
        self
    }

    /// Sets `base_height` added to vertex `H`.
    #[must_use]
    pub const fn with_base_height(mut self, base_height: f32) -> Self {
        self.base_height = base_height;
        self
    }

    /// Sets `height_scale` multiplying local vertex `H`.
    #[must_use]
    pub const fn with_height_scale(mut self, height_scale: f32) -> Self {
        self.height_scale = height_scale;
        self
    }

    /// Sets cutout threshold (`rgba.a <= alpha_cutoff` discards).
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.alpha_cutoff = alpha_cutoff;
        self
    }

    /// Overrides directional wrap `w` for this mesh.
    #[must_use]
    pub const fn with_wrap(mut self, wrap: f32) -> Self {
        self.wrap_override = Some(wrap);
        self
    }

    /// Sets forward-pass hardware `CullMode`.
    #[must_use]
    pub const fn with_cull_mode(mut self, cull_mode: CullMode) -> Self {
        self.cull_mode = cull_mode;
        self
    }

    /// Transforms a local `(X, Y, H)` vertex into world `(X, Y, H)` in `f64`.
    #[must_use]
    pub fn transform_vertex_world_f64(&self, local_xyh: [f32; 3]) -> Option<[f64; 3]> {
        if !self.translation_world[0].is_finite()
            || !self.translation_world[1].is_finite()
            || !self.rotation_rad.is_finite()
            || !self.scale[0].is_finite()
            || !self.scale[1].is_finite()
            || !self.base_height.is_finite()
            || !self.height_scale.is_finite()
            || !self.alpha_cutoff.is_finite()
        {
            return None;
        }
        let sx = f64::from(local_xyh[0]) * f64::from(self.scale[0]);
        let sy = f64::from(local_xyh[1]) * f64::from(self.scale[1]);
        let (sin_r, cos_r) = f64::from(self.rotation_rad).sin_cos();
        let wx = self.translation_world[0] + (sx * cos_r - sy * sin_r);
        let wy = self.translation_world[1] + (sx * sin_r + sy * cos_r);
        let wh =
            f64::from(self.base_height) + f64::from(local_xyh[2]) * f64::from(self.height_scale);
        (wx.is_finite() && wy.is_finite() && wh.is_finite()).then_some([wx, wy, wh])
    }

    /// Computes world `(X, Y, H)` AABB `(min, max)` in `f64` (`+100 km`-safe).
    #[must_use]
    pub fn world_bounds_f64(&self) -> Option<([f64; 3], [f64; 3])> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &x in &[self.geometry.min[0], self.geometry.max[0]] {
            for &y in &[self.geometry.min[1], self.geometry.max[1]] {
                for &h in &[self.geometry.min[2], self.geometry.max[2]] {
                    let p = self.transform_vertex_world_f64([x, y, h])?;
                    for ax in 0..3 {
                        lo[ax] = lo[ax].min(p[ax]);
                        hi[ax] = hi[ax].max(p[ax]);
                    }
                }
            }
        }
        (lo.iter().all(|v| v.is_finite()) && hi.iter().all(|v| v.is_finite())).then_some((lo, hi))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ExpandedObliqueMeshBatch2d {
    pub texture: Option<TextureHandle>,
    pub cull_mode: CullMode,
    pub range: Range<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ExpandedObliqueMeshInfo2d {
    pub rel_bounds: ([f32; 3], [f32; 3]),
    pub wrap_override: Option<f32>,
}

pub(crate) fn expand_oblique_mesh_inputs_2d(
    world_origin_f64: [f64; 2],
    meshes: &[ObliqueMeshInput2d],
    force_double_sided: bool,
    out_verts: &mut Vec<GpuObliqueVertex2d>,
    out_batches: &mut Vec<ExpandedObliqueMeshBatch2d>,
    out_infos: &mut Vec<ExpandedObliqueMeshInfo2d>,
) -> u32 {
    out_verts.clear();
    out_batches.clear();
    out_infos.clear();
    if meshes.is_empty() {
        return 0;
    }
    let mut order: Vec<(u64, usize)> = meshes
        .iter()
        .enumerate()
        .map(|(i, m)| (m.stable_id, i))
        .collect();
    order.sort_by_key(|&(id, i)| (id, i));

    let max_verts = usize::try_from(MAX_OBLIQUE_VERTICES_2D).unwrap_or(32_768);
    let mut drawn_meshes = 0_u32;
    for (_, idx) in order {
        let m = &meshes[idx];
        let Some((lo_f64, hi_f64)) = m.world_bounds_f64() else {
            continue;
        };
        #[allow(clippy::cast_possible_truncation)]
        let rel_lo = [
            (lo_f64[0] - world_origin_f64[0]) as f32,
            (lo_f64[1] - world_origin_f64[1]) as f32,
            lo_f64[2] as f32,
        ];
        #[allow(clippy::cast_possible_truncation)]
        let rel_hi = [
            (hi_f64[0] - world_origin_f64[0]) as f32,
            (hi_f64[1] - world_origin_f64[1]) as f32,
            hi_f64[2] as f32,
        ];
        if !rel_lo.iter().all(|v| v.is_finite()) || !rel_hi.iter().all(|v| v.is_finite()) {
            continue;
        }
        let tri_indices = m.geometry.indices();
        if out_verts.len().saturating_add(tri_indices.len()) > max_verts {
            break;
        }
        let Ok(start_u32) = u32::try_from(out_verts.len()) else {
            break;
        };
        let verts = m.geometry.vertices();
        let cutoff = if m.alpha_cutoff.is_finite() {
            m.alpha_cutoff.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let mut valid_mesh = true;
        for tri in tri_indices.as_chunks::<3>().0 {
            let (Some(v0), Some(v1), Some(v2)) = (
                verts.get(usize::try_from(tri[0]).unwrap_or(usize::MAX)),
                verts.get(usize::try_from(tri[1]).unwrap_or(usize::MAX)),
                verts.get(usize::try_from(tri[2]).unwrap_or(usize::MAX)),
            ) else {
                valid_mesh = false;
                break;
            };
            let (Some(w0), Some(w1), Some(w2)) = (
                m.transform_vertex_world_f64(v0.position),
                m.transform_vertex_world_f64(v1.position),
                m.transform_vertex_world_f64(v2.position),
            ) else {
                valid_mesh = false;
                break;
            };
            let e1 = [w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]];
            let e2 = [w2[0] - w0[0], w2[1] - w0[1], w2[2] - w0[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let nlen = (cx * cx + cy * cy + cz * cz).sqrt();
            #[allow(clippy::cast_possible_truncation)]
            let mut n = if nlen.is_finite() && nlen > 1e-12 {
                [(cx / nlen) as f32, (cy / nlen) as f32, (cz / nlen) as f32]
            } else {
                [0.0, 0.0, 1.0]
            };
            if n[1] + n[2] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            for (sv, w) in [(v0, w0), (v1, w1), (v2, w2)] {
                #[allow(clippy::cast_possible_truncation)]
                let xyh_rel = [
                    (w[0] - world_origin_f64[0]) as f32,
                    (w[1] - world_origin_f64[1]) as f32,
                    w[2] as f32,
                ];
                if !xyh_rel.iter().all(|v| v.is_finite()) {
                    valid_mesh = false;
                    break;
                }
                out_verts.push(GpuObliqueVertex2d {
                    xyh: xyh_rel,
                    uv: sv.uv,
                    tint: sv.tint,
                    cutoff,
                    normal: n,
                    mesh_index: drawn_meshes,
                });
            }
            if !valid_mesh {
                break;
            }
        }
        let Ok(end_u32) = u32::try_from(out_verts.len()) else {
            break;
        };
        if !valid_mesh || end_u32 <= start_u32 {
            out_verts.truncate(usize::try_from(start_u32).unwrap_or(0));
            continue;
        }
        out_infos.push(ExpandedObliqueMeshInfo2d {
            rel_bounds: (rel_lo, rel_hi),
            wrap_override: m.wrap_override,
        });
        drawn_meshes = drawn_meshes.saturating_add(1);
        let eff_cull = if force_double_sided {
            CullMode::None
        } else {
            m.cull_mode
        };
        if let Some(last) = out_batches.last_mut()
            && last.texture == m.texture
            && last.cull_mode == eff_cull
            && last.range.end == start_u32
        {
            last.range.end = end_u32;
        } else {
            out_batches.push(ExpandedObliqueMeshBatch2d {
                texture: m.texture,
                cull_mode: eff_cull,
                range: start_u32..end_u32,
            });
        }
    }
    drawn_meshes
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ObliqueMeshCamUniformGpu {
    view_proj_oblique: [[f32; 4]; 4],
}

/// Expanded `96`-byte per-instance GPU payload for crossing sprites in [`OBLIQUE_SPRITE_2D_WGSL`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuObliqueSpriteInstance2d {
    pub pos_size_rel: [f32; 4], // [pos_x - ox, pos_y - oy, size_x, size_y]
    pub uv_rect: [f32; 4],
    pub tint: [f32; 4],
    pub rot_pivot_shear: [f32; 4], // [rotation_rad, eff_pivot_u, eff_pivot_v, sway_shear_x]
    pub foot_base: [f32; 4],       // [foot_x - ox, foot_y - oy, base_height, flip_x_sign]
    pub proxy_params: [f32; 4], // [inv_texel_scale, texel_scale, proxy_base_f32, proxy_count_f32]
}

const _: () = {
    assert!(std::mem::size_of::<GpuObliqueSpriteInstance2d>() == 96);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ObliqueSpriteCamUniformGpu {
    inv_size_and_pad: [f32; 4], // [inv_w, inv_h, 0.0, 0.0]
    oblique_dz_wz: [f32; 4],    // [dz, wz_rel, 0.0, 0.0]
}

const PROXY_BANK_VEC4S: usize = (MAX_OBLIQUE_PROXIES_2D as usize) * 8 * 3; // 768 vec4<f32> = 12,288 B

/// Portable WGSL shader for 2.5D textured `(X, Y, H)` [`ObliqueMesh2d`] (`ShaderTier::WebGl2Compat`
/// GLSL ES 3.00 and WebGPU clean).
pub const OBLIQUE_MESH_2D_WGSL: &str = r#"
struct ObliqueMeshCamera2d {
    view_proj_oblique: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> oblique_cam: ObliqueMeshCamera2d;
@group(1) @binding(0) var mesh_tex: texture_2d<f32>;
@group(1) @binding(1) var mesh_samp: sampler;

struct ObliqueMeshVsIn {
    @location(0) xyh: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) cutoff: f32,
    @location(4) normal: vec3<f32>,
    @location(5) mesh_index: u32,
};

struct ObliqueMeshVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) @interpolate(flat) cutoff: f32,
    @location(3) xyh: vec3<f32>,
    @location(4) @interpolate(flat) normal: vec3<f32>,
    @location(5) @interpolate(flat) mesh_index: u32,
};

@vertex
fn vs_oblique_mesh(in: ObliqueMeshVsIn) -> ObliqueMeshVsOut {
    var out: ObliqueMeshVsOut;
    out.clip_pos = oblique_cam.view_proj_oblique * vec4<f32>(in.xyh, 1.0);
    out.uv = in.uv;
    out.tint = in.tint;
    out.cutoff = in.cutoff;
    out.xyh = in.xyh;
    out.normal = in.normal;
    out.mesh_index = in.mesh_index;
    return out;
}

@fragment
fn fs_oblique_mesh(in: ObliqueMeshVsOut) -> @location(0) vec4<f32> {
    let rgba = textureSample(mesh_tex, mesh_samp, in.uv) * in.tint;
    if (rgba.a <= in.cutoff) {
        discard;
    }
    return vec4<f32>(rgba.rgb, 1.0);
}
"#;

/// Portable WGSL shader for crossing `YSort2d` / [`LightProxy2d`] sprites writing per-pixel
/// `@builtin(frag_depth)` (`Y + H`) against [`ObliqueMesh2d`] (`ShaderTier::WebGl2Compat` clean).
pub const OBLIQUE_SPRITE_2D_WGSL: &str = r#"
struct ObliqueSpriteCamera2d {
    inv_size_and_pad: vec4<f32>,
    oblique_dz_wz: vec4<f32>,
};

struct ObliqueProxyBank2d {
    data: array<vec4<f32>, 768>,
};

@group(0) @binding(0) var<uniform> ob_cam: ObliqueSpriteCamera2d;
@group(0) @binding(1) var<uniform> ob_proxies: ObliqueProxyBank2d;
@group(1) @binding(0) var sprite_tex: texture_2d<f32>;
@group(1) @binding(1) var sprite_samp: sampler;

struct ObliqueSpriteVsIn {
    @builtin(vertex_index) vid: u32,
    @location(0) pos_size_rel: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) rot_pivot_shear: vec4<f32>,
    @location(4) foot_base: vec4<f32>,
    @location(5) proxy_params: vec4<f32>,
};

struct ObliqueSpriteVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) rel_world: vec2<f32>,
    @location(3) @interpolate(flat) foot_base: vec4<f32>,
    @location(4) @interpolate(flat) proxy_scale: vec2<f32>,
    @location(5) @interpolate(flat) proxy_meta: vec2<i32>,
};

@vertex
fn vs_oblique_sprite(in: ObliqueSpriteVsIn) -> ObliqueSpriteVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let c = corners[in.vid];
    let size = in.pos_size_rel.zw;
    let pivot_uv = in.rot_pivot_shear.yz;
    let pivot_rel = in.pos_size_rel.xy + size * pivot_uv;
    let local = (c - pivot_uv) * size;
    let sheared_x = local.x + in.rot_pivot_shear.w * local.y;
    let angle = in.rot_pivot_shear.x;
    let ca = cos(angle);
    let sa = sin(angle);
    let rotated = vec2<f32>(sheared_x * ca - local.y * sa, sheared_x * sa + local.y * ca);
    let rel_world = pivot_rel + rotated;
    let ndc = vec2<f32>(
        rel_world.x * ob_cam.inv_size_and_pad.x * 2.0 - 1.0,
        1.0 - rel_world.y * ob_cam.inv_size_and_pad.y * 2.0,
    );

    var out: ObliqueSpriteVsOut;
    out.clip_pos = vec4<f32>(ndc, 0.5, 1.0);
    out.uv = mix(in.uv_rect.xy, in.uv_rect.zw, c);
    out.tint = in.tint;
    out.rel_world = rel_world;
    out.foot_base = in.foot_base;
    out.proxy_scale = in.proxy_params.xy;
    out.proxy_meta = vec2<i32>(i32(in.proxy_params.z), i32(in.proxy_params.w));
    return out;
}

fn ray_part_exit_2d(base: i32, sx: f32, sy: f32) -> f32 {
    let hdr = ob_proxies.data[base];
    let p0 = ob_proxies.data[base + 1];
    let p1 = ob_proxies.data[base + 2];
    let kind = i32(hdr.x + 0.5);

    // 1 = Box / Silhouette: p0 = [x0, y0, h0, _], p1 = [x1, y1, h1, _]
    if (kind == 1) {
        if (sx < p0.x || sx > p1.x) {
            return -1.0;
        }
        let t0 = max(p0.y - sy, p0.z);
        let t1 = min(p1.y - sy, p1.z);
        if (t0 <= t1 && t1 >= max(t0, 0.0)) {
            return t1;
        }
        return -1.0;
    }

    // 2 = Gable: hdr.y = axis (0 = Y, 1 = X), hdr.z = kf, hdr.w = ridge;
    // p0 = [x0, y0, c_front, c_back], p1 = [x1, y1, 0.0, 0.0]
    if (kind == 2) {
        if (sx < p0.x || sx > p1.x) {
            return -1.0;
        }
        var t0 = max(p0.y - sy, 0.0);
        var t1 = min(p1.y - sy, hdr.w);
        let kf = hdr.z;
        if (hdr.y < 0.5) {
            t1 = min(t1, p0.z - kf * sx);
            t1 = min(t1, p0.w + kf * sx);
        } else {
            t1 = min(t1, (p0.z - kf * sy) / (1.0 + kf));
            let denom = 1.0 - kf;
            let num = p0.w + kf * sy;
            if (denom > 1.0e-7) {
                t1 = min(t1, num / denom);
            } else if (denom < -1.0e-7) {
                t0 = max(t0, num / denom);
            } else if (num < 0.0) {
                return -1.0;
            }
        }
        if (t0 <= t1 && t1 >= max(t0, 0.0)) {
            return t1;
        }
        return -1.0;
    }

    // 3 = Cylinder: p0 = [cx, cy, rx, ry], p1 = [h0, h1, 0.0, 0.0]
    if (kind == 3) {
        let ox = (sx - p0.x) / p0.z;
        let disc_x = 1.0 - ox * ox;
        if (disc_x < 0.0) {
            return -1.0;
        }
        let oy = (sy - p0.y) / p0.w;
        let dy = 1.0 / p0.w;
        let s = sqrt(max(disc_x, 0.0));
        let t0 = max((-oy - s) / dy, p1.x);
        let t1 = min((-oy + s) / dy, p1.y);
        if (t0 <= t1 && t1 >= max(t0, 0.0)) {
            return t1;
        }
        return -1.0;
    }

    // 4 = Ellipsoid: p0 = [cx, cy, ch, 0.0], p1 = [rx, ry, rh, 0.0]
    if (kind == 4) {
        let ox = (sx - p0.x) / p1.x;
        let oy = (sy - p0.y) / p1.y;
        let oz = -p0.z / p1.z;
        let dy = 1.0 / p1.y;
        let dz = 1.0 / p1.z;
        let a = dy * dy + dz * dz;
        let b = 2.0 * (oy * dy + oz * dz);
        let cc = ox * ox + oy * oy + oz * oz - 1.0;
        let disc = b * b - 4.0 * a * cc;
        if (disc < 0.0) {
            return -1.0;
        }
        let s = sqrt(max(disc, 0.0));
        let t0 = (-b - s) / (2.0 * a);
        let t1 = (-b + s) / (2.0 * a);
        if (t1 >= max(t0, 0.0)) {
            return t1;
        }
        return -1.0;
    }

    // 5 = Capsule: p0 = [cx, cy, r, af], p1 = [h0, lo, has_cyl, 0.0]
    if (kind == 5) {
        let r = p0.z;
        let af = p0.w;
        let ox = (sx - p0.x) / r;
        let oy = (sy - p0.y) / r;
        let oz = -af / r;
        let inv_r = 1.0 / r;
        let a = 2.0 * inv_r * inv_r;
        let b = 2.0 * (oy * inv_r + oz * inv_r);
        let cc = ox * ox + oy * oy + oz * oz - 1.0;
        let disc = b * b - 4.0 * a * cc;
        var best = -1.0;
        if (disc >= 0.0) {
            let s = sqrt(max(disc, 0.0));
            let t0s = max((-b - s) / (2.0 * a), p1.y);
            let t1s = (-b + s) / (2.0 * a);
            if (t0s <= t1s && t1s >= max(t0s, 0.0)) {
                best = t1s;
            }
        }
        if (p1.z > 0.5) {
            let disc_c = 1.0 - ox * ox;
            if (disc_c >= 0.0) {
                let sc = sqrt(max(disc_c, 0.0));
                let t0c = max((-oy - sc) / inv_r, p1.x);
                let t1c = min((-oy + sc) / inv_r, af);
                if (t0c <= t1c && t1c >= max(t0c, 0.0)) {
                    best = max(best, t1c);
                }
            }
        }
        return best;
    }

    return -1.0;
}

struct ObliqueSpriteFsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_oblique_sprite(in: ObliqueSpriteVsOut) -> ObliqueSpriteFsOut {
    let texel = textureSample(sprite_tex, sprite_samp, in.uv);
    let col = texel * in.tint;
    if (col.a <= 0.0) {
        discard;
    }

    var h_local = max(0.0, in.foot_base.y - in.rel_world.y);
    let part_count = in.proxy_meta.y;
    if (part_count > 0) {
        let inv_scale = in.proxy_scale.x;
        let sx = (in.rel_world.x - in.foot_base.x) * in.foot_base.w * inv_scale;
        let sy = (in.rel_world.y - in.foot_base.y) * inv_scale;
        var best = -1.0;
        for (var pi: i32 = 0; pi < 8; pi = pi + 1) {
            if (pi >= part_count) {
                break;
            }
            let t1 = ray_part_exit_2d(in.proxy_meta.x + pi * 3, sx, sy);
            if (t1 > best) {
                best = t1;
            }
        }
        if (best >= 0.0) {
            h_local = best * in.proxy_scale.y;
        }
    }

    let h = in.foot_base.z + h_local;
    let depth = clamp(
        (in.rel_world.y + 2.0 * h) * ob_cam.oblique_dz_wz.x + ob_cam.oblique_dz_wz.y,
        0.0,
        1.0,
    );
    var out: ObliqueSpriteFsOut;
    out.color = col;
    out.depth = depth;
    return out;
}
"#;

pub(crate) fn pack_proxy_part_vec4s(shape: &PartShape2d) -> [[f32; 4]; 3] {
    match *shape {
        PartShape2d::Box { min, max } => [
            [1.0, 0.0, 0.0, 0.0],
            [min[0], min[1], min[2], 0.0],
            [max[0], max[1], max[2], 0.0],
        ],
        PartShape2d::Silhouette {
            plane_y,
            thickness,
            x,
            h,
            ..
        } => {
            #[allow(clippy::cast_possible_truncation)]
            let y0 = (f64::from(plane_y) - f64::from(thickness)) as f32;
            [
                [1.0, 0.0, 0.0, 0.0],
                [x[0], y0, h[0], 0.0],
                [x[1], plane_y, h[1], 0.0],
            ]
        }
        PartShape2d::Gable {
            min,
            max,
            eave,
            ridge,
            axis,
        } => {
            let (x0d, y0d, x1d, y1d) = (
                f64::from(min[0]),
                f64::from(min[1]),
                f64::from(max[0]),
                f64::from(max[1]),
            );
            let (e, r) = (f64::from(eave), f64::from(ridge));
            let (c, half, axis_f) = match axis {
                GableAxis2d::Y => ((x0d + x1d) * 0.5, ((x1d - x0d) * 0.5).max(1e-9), 0.0_f32),
                GableAxis2d::X => ((y0d + y1d) * 0.5, ((y1d - y0d) * 0.5).max(1e-9), 1.0_f32),
            };
            let k = (r - e) / half;
            #[allow(clippy::cast_possible_truncation)]
            let (kf, c_front, c_back) = (k as f32, (r + k * c) as f32, (r - k * c) as f32);
            [
                [2.0, axis_f, kf, ridge],
                [min[0], min[1], c_front, c_back],
                [max[0], max[1], 0.0, 0.0],
            ]
        }
        PartShape2d::Cylinder { center, radii, h } => [
            [3.0, 0.0, 0.0, 0.0],
            [center[0], center[1], radii[0], radii[1]],
            [h[0], h[1], 0.0, 0.0],
        ],
        PartShape2d::Ellipsoid { center, radii } => [
            [4.0, 0.0, 0.0, 0.0],
            [center[0], center[1], center[2], 0.0],
            [radii[0], radii[1], radii[2], 0.0],
        ],
        PartShape2d::Capsule { center, radius, h } => {
            let a = f64::from(h[1]) - f64::from(radius);
            let h0 = f64::from(h[0]);
            #[allow(clippy::cast_possible_truncation)]
            let (af, lo) = (a as f32, a.max(h0) as f32);
            let has_cyl = if a > h0 { 1.0 } else { 0.0 };
            [
                [5.0, 0.0, 0.0, 0.0],
                [center[0], center[1], radius, af],
                [h[0], lo, has_cyl, 0.0],
            ]
        }
    }
}

/// Expands `meshes` (sorted deterministically by `stable_id`) into camera-relative
/// [`GpuObliqueVertex2d`] triangles and `(Option<TextureSlotHandle>, Range<u32>)` draw batches.
pub(crate) fn expand_oblique_meshes_2d(
    cam_u: Camera2dUniform,
    meshes: &[ObliqueMesh2d],
    out_verts: &mut Vec<GpuObliqueVertex2d>,
    out_batches: &mut Vec<(Option<TextureSlotHandle>, Range<u32>)>,
) -> u32 {
    out_verts.clear();
    out_batches.clear();
    if meshes.is_empty() {
        return 0;
    }
    let ox = f64::from(cam_u.origin_inv_size[0]);
    let oy = f64::from(cam_u.origin_inv_size[1]);
    let mut order: Vec<(u64, usize)> = meshes
        .iter()
        .enumerate()
        .map(|(i, m)| (m.stable_id, i))
        .collect();
    order.sort_by_key(|&(id, i)| (id, i));

    let max_verts = usize::try_from(MAX_OBLIQUE_VERTICES_2D).unwrap_or(32_768);
    let mut drawn_meshes = 0u32;
    for (_, idx) in order {
        let m = &meshes[idx];
        if m.world_bounds().is_none() {
            continue;
        }
        let tri_indices = m.geometry.indices();
        if out_verts.len().saturating_add(tri_indices.len()) > max_verts {
            break;
        }
        let Ok(start_u32) = u32::try_from(out_verts.len()) else {
            break;
        };
        let verts = m.geometry.vertices();
        let mut valid_mesh = true;
        for tri in tri_indices.as_chunks::<3>().0 {
            let (Some(v0), Some(v1), Some(v2)) = (
                verts.get(usize::try_from(tri[0]).unwrap_or(usize::MAX)),
                verts.get(usize::try_from(tri[1]).unwrap_or(usize::MAX)),
                verts.get(usize::try_from(tri[2]).unwrap_or(usize::MAX)),
            ) else {
                valid_mesh = false;
                break;
            };
            let (Some(w0), Some(w1), Some(w2)) = (
                m.transform_vertex_f64(v0.position),
                m.transform_vertex_f64(v1.position),
                m.transform_vertex_f64(v2.position),
            ) else {
                valid_mesh = false;
                break;
            };
            let e1 = [w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]];
            let e2 = [w2[0] - w0[0], w2[1] - w0[1], w2[2] - w0[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            let nlen = (cx * cx + cy * cy + cz * cz).sqrt();
            #[allow(clippy::cast_possible_truncation)]
            let mut n = if nlen > 1e-12 {
                [(cx / nlen) as f32, (cy / nlen) as f32, (cz / nlen) as f32]
            } else {
                [0.0, 0.0, 1.0]
            };
            if n[1] + n[2] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
            let cutoff = if m.alpha_cutoff.is_finite() {
                m.alpha_cutoff.clamp(0.0, 1.0)
            } else {
                0.0
            };
            #[allow(clippy::cast_possible_truncation)]
            let rels = [
                [(w0[0] - ox) as f32, (w0[1] - oy) as f32, w0[2] as f32],
                [(w1[0] - ox) as f32, (w1[1] - oy) as f32, w1[2] as f32],
                [(w2[0] - ox) as f32, (w2[1] - oy) as f32, w2[2] as f32],
            ];
            if !rels.iter().all(|r| r.iter().all(|c| c.is_finite())) {
                continue;
            }
            for (sv, xyh_rel) in [(v0, rels[0]), (v1, rels[1]), (v2, rels[2])] {
                out_verts.push(GpuObliqueVertex2d {
                    xyh: xyh_rel,
                    uv: sv.uv,
                    tint: sv.tint,
                    cutoff,
                    normal: n,
                    mesh_index: drawn_meshes,
                });
            }
        }
        let Ok(end_u32) = u32::try_from(out_verts.len()) else {
            break;
        };
        if !valid_mesh || end_u32 <= start_u32 {
            out_verts.truncate(usize::try_from(start_u32).unwrap_or(0));
            continue;
        }
        drawn_meshes = drawn_meshes.saturating_add(1);
        if let Some((last_tex, last_range)) = out_batches.last_mut()
            && *last_tex == m.texture
            && last_range.end == start_u32
        {
            last_range.end = end_u32;
        } else {
            out_batches.push((m.texture, start_u32..end_u32));
        }
    }
    drawn_meshes
}

/// Lazy GPU pipelines & dynamic buffer rings for [`crate::Renderer2d::render_with_oblique`].
/// Allocated only when `!oblique_meshes.is_empty()`, preserving strict zero GPU cost when unused.
pub(crate) struct Oblique2dResources {
    pub depth_tex: TextureHandle,
    pub white_tex: TextureHandle,
    pub white_bg: BindGroupHandle,
    pub tex_bgl: BindGroupLayoutHandle,
    pub mesh_cam_ubo: BufferHandle,
    pub mesh_cam_bgl: BindGroupLayoutHandle,
    pub mesh_cam_bg: BindGroupHandle,
    pub mesh_shader: ShaderHandle,
    pub mesh_pipe: RenderPipelineHandle,
    pub mesh_ring: DynamicBufferRing,
    pub sprite_cam_ubo: BufferHandle,
    pub proxy_bank_ubo: BufferHandle,
    pub sprite_cam_bgl: BindGroupLayoutHandle,
    pub sprite_cam_bg: BindGroupHandle,
    pub sprite_shader: ShaderHandle,
    pub sprite_pipes: [RenderPipelineHandle; 4], // Opaque, AlphaBlend, Additive, PremultipliedAlpha
    pub sprite_ring: DynamicBufferRing,
    pub tex_bgs: BTreeMap<u32, BindGroupHandle>,
}

impl Oblique2dResources {
    pub(crate) fn new(
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        nearest_sampler: engine_gpu::SamplerHandle,
    ) -> Result<Self, GpuError> {
        let depth_tex = gpu.create_texture(&TextureDesc {
            label: "renderer2d_oblique_depth".to_owned(),
            width: width.max(1),
            height: height.max(1),
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })?;

        let white_tex = match gpu.create_texture(&TextureDesc {
            label: "renderer2d_oblique_white_1x1".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        }) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };
        if let Err(e) = gpu.write_texture_2d(white_tex, &[255, 255, 255, 255]) {
            let _ = gpu.destroy_texture(white_tex);
            let _ = gpu.destroy_texture(depth_tex);
            return Err(e);
        }

        let tex_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "renderer2d_oblique_tex_bgl".to_owned(),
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
        }) {
            Ok(bgl) => bgl,
            Err(e) => {
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let white_bg = match gpu.create_bind_group(&BindGroupDesc {
            label: "renderer2d_oblique_white_bg".to_owned(),
            layout: tex_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(white_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(nearest_sampler),
                },
            ],
        }) {
            Ok(bg) => bg,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let mesh_cam_ubo = match gpu.create_buffer(&BufferDesc {
            label: "renderer2d_oblique_mesh_cam_ubo".to_owned(),
            size_bytes: u64::try_from(std::mem::size_of::<ObliqueMeshCamUniformGpu>())
                .unwrap_or(64),
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        }) {
            Ok(b) => b,
            Err(e) => {
                let _ = gpu.destroy_bind_group(white_bg);
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let mesh_cam_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "renderer2d_oblique_mesh_cam_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        }) {
            Ok(bgl) => bgl,
            Err(e) => {
                let _ = gpu.destroy_buffer(mesh_cam_ubo);
                let _ = gpu.destroy_bind_group(white_bg);
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let mesh_cam_bg = match gpu.create_bind_group(&BindGroupDesc {
            label: "renderer2d_oblique_mesh_cam_bg".to_owned(),
            layout: mesh_cam_bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: mesh_cam_ubo,
                    offset: 0,
                    size: None,
                },
            }],
        }) {
            Ok(bg) => bg,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(mesh_cam_bgl);
                let _ = gpu.destroy_buffer(mesh_cam_ubo);
                let _ = gpu.destroy_bind_group(white_bg);
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let mesh_shader = match gpu.create_shader(&ShaderDesc {
            label: "renderer2d_oblique_mesh_wgsl".to_owned(),
            wgsl: OBLIQUE_MESH_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.destroy_bind_group(mesh_cam_bg);
                let _ = gpu.destroy_bind_group_layout(mesh_cam_bgl);
                let _ = gpu.destroy_buffer(mesh_cam_ubo);
                let _ = gpu.destroy_bind_group(white_bg);
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let mesh_vbl = GpuObliqueVertex2d::vertex_layout();

        let mesh_pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_oblique_mesh_pipe".to_owned(),
            shader: mesh_shader,
            vertex_entry: "vs_oblique_mesh".to_owned(),
            fragment_entry: Some("fs_oblique_mesh".to_owned()),
            bind_group_layouts: vec![mesh_cam_bgl, tex_bgl],
            vertex_buffers: vec![mesh_vbl],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24PlusStencil8,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                bias: Default::default(),
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(mesh_shader);
                let _ = gpu.destroy_bind_group(mesh_cam_bg);
                let _ = gpu.destroy_bind_group_layout(mesh_cam_bgl);
                let _ = gpu.destroy_buffer(mesh_cam_ubo);
                let _ = gpu.destroy_bind_group(white_bg);
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let mesh_ring = match DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "renderer2d_oblique_mesh_ring".to_owned(),
                frames_in_flight: 2,
                bytes_per_frame: u64::from(MAX_OBLIQUE_VERTICES_2D) * 56 + 512,
                usage: BufferUsage::VERTEX,
            },
        ) {
            Ok(r) => r,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(mesh_pipe);
                let _ = gpu.destroy_shader(mesh_shader);
                let _ = gpu.destroy_bind_group(mesh_cam_bg);
                let _ = gpu.destroy_bind_group_layout(mesh_cam_bgl);
                let _ = gpu.destroy_buffer(mesh_cam_ubo);
                let _ = gpu.destroy_bind_group(white_bg);
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        let mut opt_sp_cam_ubo = None;
        let mut opt_proxy_ubo = None;
        let mut opt_sp_bgl = None;
        let mut opt_sp_bg = None;
        let mut opt_sp_shader = None;
        let mut opt_sp_opaque = None;
        let mut opt_sp_alpha = None;
        let mut opt_sp_add = None;
        let mut opt_sp_premul = None;

        let sp_res: Result<DynamicBufferRing, GpuError> = (|| {
            let sprite_cam_ubo = gpu.create_buffer(&BufferDesc {
                label: "renderer2d_oblique_sprite_cam_ubo".to_owned(),
                size_bytes: u64::try_from(std::mem::size_of::<ObliqueSpriteCamUniformGpu>())
                    .unwrap_or(32),
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            opt_sp_cam_ubo = Some(sprite_cam_ubo);

            let proxy_bank_ubo = gpu.create_buffer(&BufferDesc {
                label: "renderer2d_oblique_proxy_bank_ubo".to_owned(),
                size_bytes: u64::try_from(PROXY_BANK_VEC4S * 16).unwrap_or(12_288),
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            opt_proxy_ubo = Some(proxy_bank_ubo);

            let sprite_cam_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "renderer2d_oblique_sprite_cam_bgl".to_owned(),
                entries: vec![
                    BindGroupLayoutEntry {
                        binding: 0,
                        visibility: ShaderStages::VERTEX_FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 1,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            })?;
            opt_sp_bgl = Some(sprite_cam_bgl);

            let sprite_cam_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "renderer2d_oblique_sprite_cam_bg".to_owned(),
                layout: sprite_cam_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: sprite_cam_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: proxy_bank_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })?;
            opt_sp_bg = Some(sprite_cam_bg);

            let sprite_shader = gpu.create_shader(&ShaderDesc {
                label: "renderer2d_oblique_sprite_wgsl".to_owned(),
                wgsl: OBLIQUE_SPRITE_2D_WGSL.to_owned(),
            })?;
            opt_sp_shader = Some(sprite_shader);

            let sprite_vbl = VertexBufferLayout {
                array_stride: 96,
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
                ],
            };

            let make_sp_pipe = |gpu: &mut GpuDevice,
                                label: &str,
                                blend: BlendMode|
             -> Result<RenderPipelineHandle, GpuError> {
                gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: label.to_owned(),
                    shader: sprite_shader,
                    vertex_entry: "vs_oblique_sprite".to_owned(),
                    fragment_entry: Some("fs_oblique_sprite".to_owned()),
                    bind_group_layouts: vec![sprite_cam_bgl, tex_bgl],
                    vertex_buffers: vec![sprite_vbl.clone()],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend,
                    }],
                    depth: Some(DepthState {
                        format: TextureFormat::Depth24PlusStencil8,
                        depth_write: false,
                        depth_compare: CompareOp::LessEqual,
                        bias: Default::default(),
                    }),
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })
            };

            opt_sp_opaque = Some(make_sp_pipe(
                gpu,
                "renderer2d_oblique_sprite_opaque",
                BlendMode::Opaque,
            )?);
            opt_sp_alpha = Some(make_sp_pipe(
                gpu,
                "renderer2d_oblique_sprite_alpha",
                BlendMode::AlphaBlend,
            )?);
            opt_sp_add = Some(make_sp_pipe(
                gpu,
                "renderer2d_oblique_sprite_add",
                BlendMode::Additive,
            )?);
            opt_sp_premul = Some(make_sp_pipe(
                gpu,
                "renderer2d_oblique_sprite_premul",
                BlendMode::PremultipliedAlpha,
            )?);

            DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "renderer2d_oblique_sprite_ring".to_owned(),
                    frames_in_flight: 2,
                    bytes_per_frame: 4096 * 96 + 512,
                    usage: BufferUsage::VERTEX,
                },
            )
        })();

        let sprite_ring = match sp_res {
            Ok(r) => r,
            Err(e) => {
                for p in [opt_sp_premul, opt_sp_add, opt_sp_alpha, opt_sp_opaque]
                    .into_iter()
                    .flatten()
                {
                    let _ = gpu.destroy_render_pipeline(p);
                }
                if let Some(s) = opt_sp_shader {
                    let _ = gpu.destroy_shader(s);
                }
                if let Some(bg) = opt_sp_bg {
                    let _ = gpu.destroy_bind_group(bg);
                }
                if let Some(bgl) = opt_sp_bgl {
                    let _ = gpu.destroy_bind_group_layout(bgl);
                }
                if let Some(b) = opt_proxy_ubo {
                    let _ = gpu.destroy_buffer(b);
                }
                if let Some(b) = opt_sp_cam_ubo {
                    let _ = gpu.destroy_buffer(b);
                }
                let _ = mesh_ring.destroy(gpu);
                let _ = gpu.destroy_render_pipeline(mesh_pipe);
                let _ = gpu.destroy_shader(mesh_shader);
                let _ = gpu.destroy_bind_group(mesh_cam_bg);
                let _ = gpu.destroy_bind_group_layout(mesh_cam_bgl);
                let _ = gpu.destroy_buffer(mesh_cam_ubo);
                let _ = gpu.destroy_bind_group(white_bg);
                let _ = gpu.destroy_bind_group_layout(tex_bgl);
                let _ = gpu.destroy_texture(white_tex);
                let _ = gpu.destroy_texture(depth_tex);
                return Err(e);
            }
        };

        Ok(Self {
            depth_tex,
            white_tex,
            white_bg,
            tex_bgl,
            mesh_cam_ubo,
            mesh_cam_bgl,
            mesh_cam_bg,
            mesh_shader,
            mesh_pipe,
            mesh_ring,
            sprite_cam_ubo: opt_sp_cam_ubo.expect("created"),
            proxy_bank_ubo: opt_proxy_ubo.expect("created"),
            sprite_cam_bgl: opt_sp_bgl.expect("created"),
            sprite_cam_bg: opt_sp_bg.expect("created"),
            sprite_shader: opt_sp_shader.expect("created"),
            sprite_pipes: [
                opt_sp_opaque.expect("created"),
                opt_sp_alpha.expect("created"),
                opt_sp_add.expect("created"),
                opt_sp_premul.expect("created"),
            ],
            sprite_ring,
            tex_bgs: BTreeMap::new(),
        })
    }

    pub(crate) fn ensure_slot_bg(
        &mut self,
        gpu: &mut GpuDevice,
        slot_idx: u32,
        tex: TextureHandle,
        nearest_sampler: engine_gpu::SamplerHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        if let Some(&bg) = self.tex_bgs.get(&slot_idx) {
            return Ok(bg);
        }
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: format!("renderer2d_oblique_slot_{slot_idx}_bg"),
            layout: self.tex_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(nearest_sampler),
                },
            ],
        })?;
        self.tex_bgs.insert(slot_idx, bg);
        Ok(bg)
    }

    pub(crate) fn invalidate_slot(
        &mut self,
        gpu: &mut GpuDevice,
        slot_idx: u32,
    ) -> Result<(), GpuError> {
        if let Some(bg) = self.tex_bgs.remove(&slot_idx) {
            gpu.destroy_bind_group(bg)?;
        }
        Ok(())
    }

    pub(crate) fn resize(
        &mut self,
        gpu: &mut GpuDevice,
        new_w: u32,
        new_h: u32,
    ) -> Result<(), GpuError> {
        let new_depth = gpu.create_texture(&TextureDesc {
            label: "renderer2d_oblique_depth".to_owned(),
            width: new_w.max(1),
            height: new_h.max(1),
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })?;
        let old_depth = std::mem::replace(&mut self.depth_tex, new_depth);
        gpu.destroy_texture(old_depth)
    }

    pub(crate) fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for (_, bg) in std::mem::take(&mut self.tex_bgs) {
            gpu.destroy_bind_group(bg)?;
        }
        self.sprite_ring.destroy(gpu)?;
        for p in self.sprite_pipes {
            gpu.destroy_render_pipeline(p)?;
        }
        gpu.destroy_shader(self.sprite_shader)?;
        gpu.destroy_bind_group(self.sprite_cam_bg)?;
        gpu.destroy_bind_group_layout(self.sprite_cam_bgl)?;
        gpu.destroy_buffer(self.proxy_bank_ubo)?;
        gpu.destroy_buffer(self.sprite_cam_ubo)?;
        self.mesh_ring.destroy(gpu)?;
        gpu.destroy_render_pipeline(self.mesh_pipe)?;
        gpu.destroy_shader(self.mesh_shader)?;
        gpu.destroy_bind_group(self.mesh_cam_bg)?;
        gpu.destroy_bind_group_layout(self.mesh_cam_bgl)?;
        gpu.destroy_buffer(self.mesh_cam_ubo)?;
        gpu.destroy_bind_group(self.white_bg)?;
        gpu.destroy_bind_group_layout(self.tex_bgl)?;
        gpu.destroy_texture(self.white_tex)?;
        gpu.destroy_texture(self.depth_tex)?;
        Ok(())
    }

    pub(crate) fn write_frame_uniforms(
        &self,
        gpu: &mut GpuDevice,
        cam_u: Camera2dUniform,
        proxy_bank: &[[f32; 4]],
    ) -> Result<(), GpuError> {
        let mesh_cam = ObliqueMeshCamUniformGpu {
            view_proj_oblique: cam_u.view_proj_oblique_camera_relative(),
        };
        gpu.write_buffer(self.mesh_cam_ubo, 0, bytemuck::bytes_of(&mesh_cam))?;
        let [dz, wz_rel] = cam_u.oblique_depth_camera_relative();
        let sp_cam = ObliqueSpriteCamUniformGpu {
            inv_size_and_pad: [cam_u.origin_inv_size[2], cam_u.origin_inv_size[3], 0.0, 0.0],
            oblique_dz_wz: [dz, wz_rel, 0.0, 0.0],
        };
        gpu.write_buffer(self.sprite_cam_ubo, 0, bytemuck::bytes_of(&sp_cam))?;
        if !proxy_bank.is_empty() {
            gpu.write_buffer(self.proxy_bank_ubo, 0, bytemuck::cast_slice(proxy_bank))?;
        }
        Ok(())
    }
}

/// Pure-Rust CPU reference rasterizer for 2.5D [`ObliqueMesh2d`] + [`ObliqueSprite2d`] depth
/// testing (`ADR-0008` `(Y + H)` `LessEqual` parity, `+100,000 km` `f64` camera-relative).
#[allow(clippy::too_many_arguments)]
pub fn rasterize_oblique_scene_cpu_2d<'a, F>(
    camera: &Camera2d,
    clear_rgba8: [u8; 4],
    meshes: &[ObliqueMesh2d],
    sprites: &[ObliqueSprite2d],
    mut resolve_texture: F,
    out_rgba8: &mut [u8],
    width: u32,
    height: u32,
) where
    F: FnMut(TextureSlotHandle) -> Option<(u32, u32, &'a [u8])>,
{
    let Ok(px_count) = usize::try_from(u64::from(width) * u64::from(height)) else {
        return;
    };
    let Some(need_bytes) = px_count.checked_mul(4) else {
        return;
    };
    if width == 0 || height == 0 || out_rgba8.len() < need_bytes {
        return;
    }
    for px in out_rgba8[..need_bytes].as_chunks_mut::<4>().0 {
        *px = clear_rgba8;
    }
    let mut depth_buf = vec![1.0_f32; px_count];
    let cam_u = camera.to_uniform();
    let ox = f64::from(cam_u.origin_inv_size[0]);
    let oy = f64::from(cam_u.origin_inv_size[1]);
    let inv_w = f64::from(cam_u.origin_inv_size[2]);
    let inv_h = f64::from(cam_u.origin_inv_size[3]);
    let view_w = if inv_w > 0.0 { 1.0 / inv_w } else { 1.0 };
    let view_h = if inv_h > 0.0 { 1.0 / inv_h } else { 1.0 };
    let [dz, wz_rel] = cam_u.oblique_depth_camera_relative();
    let vp_rel = cam_u.view_proj_oblique_camera_relative();

    let sample_nearest = |tex: Option<(u32, u32, &[u8])>, u: f32, v: f32| -> [f32; 4] {
        let Some((tw, th, bytes)) = tex else {
            return [1.0, 1.0, 1.0, 1.0];
        };
        if tw == 0 || th == 0 {
            return [0.0; 4];
        }
        #[allow(clippy::cast_precision_loss)]
        let uf = u.clamp(0.0, 1.0) * (tw as f32);
        #[allow(clippy::cast_precision_loss)]
        let vf = v.clamp(0.0, 1.0) * (th as f32);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let tx = (uf.floor() as u32).min(tw - 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ty = (vf.floor() as u32).min(th - 1);
        let idx = usize::try_from((u64::from(ty) * u64::from(tw) + u64::from(tx)) * 4).unwrap_or(0);
        if idx + 3 < bytes.len() {
            [
                f32::from(bytes[idx]) / 255.0,
                f32::from(bytes[idx + 1]) / 255.0,
                f32::from(bytes[idx + 2]) / 255.0,
                f32::from(bytes[idx + 3]) / 255.0,
            ]
        } else {
            [0.0; 4]
        }
    };

    let blend_into = |dst: &mut [u8; 4], src: [f32; 4], mode: BlendMode| {
        let dr = f32::from(dst[0]) / 255.0;
        let dg = f32::from(dst[1]) / 255.0;
        let db = f32::from(dst[2]) / 255.0;
        let da = f32::from(dst[3]) / 255.0;
        let (or, og, ob, oa) = match mode {
            BlendMode::Opaque => (src[0], src[1], src[2], src[3]),
            BlendMode::Additive => (
                (dr + src[0] * src[3]).min(1.0),
                (dg + src[1] * src[3]).min(1.0),
                (db + src[2] * src[3]).min(1.0),
                (da + src[3]).min(1.0),
            ),
            BlendMode::PremultipliedAlpha => {
                let sa = src[3].clamp(0.0, 1.0);
                let inv = 1.0 - sa;
                (
                    (src[0] + dr * inv).min(1.0),
                    (src[1] + dg * inv).min(1.0),
                    (src[2] + db * inv).min(1.0),
                    (sa + da * inv).min(1.0),
                )
            }
            _ => {
                let sa = src[3].clamp(0.0, 1.0);
                (
                    src[0] * sa + dr * (1.0 - sa),
                    src[1] * sa + dg * (1.0 - sa),
                    src[2] * sa + db * (1.0 - sa),
                    sa + da * (1.0 - sa),
                )
            }
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            dst[0] = (or.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            dst[1] = (og.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            dst[2] = (ob.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
            dst[3] = (oa.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8;
        }
    };

    // Sort sprites deterministically via the shared `SortKey2d` + `SortingGroup2d` resolver,
    // honoring explicit `ObliqueSprite2d::foot_px` overrides identically to GPU `render_oblique`.
    let effective_sprites: Vec<Sprite2d> = sprites
        .iter()
        .map(|os| {
            let mut sp = os.sprite;
            if let Some(fp) = os.foot_px
                && fp[0].is_finite()
                && fp[1].is_finite()
            {
                sp.sort_y = fp[1];
                if let Some(mut ys) = sp.ysort {
                    ys.foot_offset_y = 0.0;
                    sp.ysort = Some(ys);
                }
            }
            sp
        })
        .collect();
    let anchors =
        crate::renderer::collect_shared_group_anchors_2d(effective_sprites.iter().enumerate());
    let mut ground_sprites: Vec<(crate::sort_key::SortKey2d, u64, usize, &ObliqueSprite2d)> =
        Vec::new();
    let mut actor_sprites: Vec<(crate::sort_key::SortKey2d, u64, usize, &ObliqueSprite2d)> =
        Vec::new();
    let mut ui_sprites: Vec<(crate::sort_key::SortKey2d, u64, usize, &ObliqueSprite2d)> =
        Vec::new();
    for (seq, os) in sprites.iter().enumerate() {
        let key =
            crate::renderer::resolve_sprite_sort_key_2d(&effective_sprites[seq], seq, &anchors);
        let rl = key.outer_layer();
        if rl >= RenderLayer2d::UI {
            ui_sprites.push((key, os.sprite.stable_id, seq, os));
        } else if rl < RenderLayer2d::ACTORS || meshes.is_empty() {
            ground_sprites.push((key, os.sprite.stable_id, seq, os));
        } else {
            actor_sprites.push((key, os.sprite.stable_id, seq, os));
        }
    }
    ground_sprites.sort_unstable_by_key(|&(k, id, s, _)| (k, id, s));
    actor_sprites.sort_unstable_by_key(|&(k, id, s, _)| (k, id, s));
    ui_sprites.sort_unstable_by_key(|&(k, id, s, _)| (k, id, s));

    let draw_sprite_cpu = |os: &ObliqueSprite2d,
                           test_depth: bool,
                           resolve_tex: &mut F,
                           out_buf: &mut [u8],
                           z_buf: &mut [f32]| {
        let sp = &os.sprite;
        if !sp.pos_px[0].is_finite()
            || !sp.pos_px[1].is_finite()
            || !sp.size_px[0].is_finite()
            || !sp.size_px[1].is_finite()
            || sp.size_px[0] <= 0.0
            || sp.size_px[1] <= 0.0
        {
            return;
        }
        let Some((tw, th, tbytes)) = resolve_tex(sp.texture) else {
            return;
        };
        let eff_piv = sp.effective_pivot_uv();
        let rel_pos_x = f64::from(sp.pos_px[0]) - ox;
        let rel_pos_y = f64::from(sp.pos_px[1]) - oy;
        let sw = f64::from(sp.size_px[0]);
        let sh = f64::from(sp.size_px[1]);
        let piv_x = rel_pos_x + f64::from(eff_piv[0]) * sw;
        let piv_y = rel_pos_y + f64::from(eff_piv[1]) * sh;
        let rot = if sp.rotation_rad.is_finite() {
            f64::from(sp.rotation_rad)
        } else {
            0.0
        };
        let (sin_a, cos_a) = rot.sin_cos();
        let shear = if sp.sway_shear_x.is_finite() {
            f64::from(sp.sway_shear_x)
        } else {
            0.0
        };
        let (mut u0, mut u1) = (sp.uv_rect[0], sp.uv_rect[2]);
        let (mut v0, mut v1) = (sp.uv_rect[1], sp.uv_rect[3]);
        if sp.flip_x {
            std::mem::swap(&mut u0, &mut u1);
        }
        if sp.flip_y {
            std::mem::swap(&mut v0, &mut v1);
        }
        let foot = os.resolved_foot_f64();
        let foot_rel = [foot[0] - ox, foot[1] - oy];
        let valid_proxy = os.proxy.as_ref().filter(|p| p.validate().is_ok());
        let base_h = if os.base_height.is_finite() {
            os.base_height
        } else {
            0.0
        };
        let clean_tint = [
            if sp.tint[0].is_finite() {
                sp.tint[0].max(0.0)
            } else {
                0.0
            },
            if sp.tint[1].is_finite() {
                sp.tint[1].max(0.0)
            } else {
                0.0
            },
            if sp.tint[2].is_finite() {
                sp.tint[2].max(0.0)
            } else {
                0.0
            },
            if sp.tint[3].is_finite() {
                sp.tint[3].clamp(0.0, 1.0)
            } else {
                0.0
            },
        ];
        if clean_tint[3] <= 0.0 {
            return;
        }

        for py in 0..height {
            let rel_wy = (f64::from(py) + 0.5) * view_h / f64::from(height);
            for px in 0..width {
                let rel_wx = (f64::from(px) + 0.5) * view_w / f64::from(width);
                let dx = rel_wx - piv_x;
                let dy = rel_wy - piv_y;
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                let lx = rx - shear * ry;
                let ly = ry;
                let cu = lx / sw + f64::from(eff_piv[0]);
                let cv = ly / sh + f64::from(eff_piv[1]);
                if !(0.0..1.0).contains(&cu) || !(0.0..1.0).contains(&cv) {
                    continue;
                }
                #[allow(clippy::cast_possible_truncation)]
                let u = u0 + (u1 - u0) * (cu as f32);
                #[allow(clippy::cast_possible_truncation)]
                let v = v0 + (v1 - v0) * (cv as f32);
                let texel = sample_nearest(Some((tw, th, tbytes)), u, v);
                let col = [
                    texel[0] * clean_tint[0],
                    texel[1] * clean_tint[1],
                    texel[2] * clean_tint[2],
                    texel[3] * clean_tint[3],
                ];
                if !col[3].is_finite() || col[3] <= 0.0 {
                    continue;
                }
                let p_idx =
                    usize::try_from(u64::from(py) * u64::from(width) + u64::from(px)).unwrap_or(0);
                if test_depth {
                    #[allow(clippy::cast_possible_truncation)]
                    let mut h_local = ((foot_rel[1] - rel_wy).max(0.0)) as f32;
                    if let Some(proxy) = valid_proxy {
                        let flip_sign = if sp.flip_x { -1.0 } else { 1.0 };
                        let inv_ts = 1.0 / proxy.texel_scale;
                        #[allow(clippy::cast_possible_truncation)]
                        let sx = ((rel_wx - foot_rel[0]) as f32) * flip_sign * inv_ts;
                        #[allow(clippy::cast_possible_truncation)]
                        let sy = ((rel_wy - foot_rel[1]) as f32) * inv_ts;
                        let rec = reconstruct_proxy_2d(&proxy.parts, false, None, sx, sy);
                        if rec.part.is_some() && rec.h.is_finite() {
                            h_local = rec.h * proxy.texel_scale;
                        }
                    }
                    let h = base_h + h_local;
                    #[allow(clippy::cast_possible_truncation)]
                    let raw_d = ((rel_wy as f32) + 2.0 * h) * dz + wz_rel;
                    if !raw_d.is_finite() {
                        continue;
                    }
                    let d = raw_d.clamp(0.0, 1.0);
                    if d > z_buf[p_idx] {
                        continue;
                    }
                }
                let dst: &mut [u8; 4] = (&mut out_buf[p_idx * 4..p_idx * 4 + 4])
                    .try_into()
                    .expect("4-byte pixel");
                blend_into(dst, col, sp.blend);
            }
        }
    };

    // 1. Ground sprites (no depth test/write).
    for &(_, _, _, os) in &ground_sprites {
        draw_sprite_cpu(os, false, &mut resolve_texture, out_rgba8, &mut depth_buf);
    }

    // 2. ObliqueMesh2d triangles (depth write + LessEqual).
    if !meshes.is_empty() {
        let mut verts = Vec::new();
        let mut batches = Vec::new();
        expand_oblique_meshes_2d(cam_u, meshes, &mut verts, &mut batches);
        for (tex_opt, range) in batches {
            let resolved = tex_opt.and_then(&mut resolve_texture);
            let s = usize::try_from(range.start).unwrap_or(0);
            let e = usize::try_from(range.end).unwrap_or(0);
            for tri in verts[s..e].as_chunks::<3>().0 {
                let p0 = to_plane_2d(tri[0].xyh);
                let p1 = to_plane_2d(tri[1].xyh);
                let p2 = to_plane_2d(tri[2].xyh);
                let c0 =
                    mul_mat4_vec4_2d(vp_rel, [tri[0].xyh[0], tri[0].xyh[1], tri[0].xyh[2], 1.0]);
                let c1 =
                    mul_mat4_vec4_2d(vp_rel, [tri[1].xyh[0], tri[1].xyh[1], tri[1].xyh[2], 1.0]);
                let c2 =
                    mul_mat4_vec4_2d(vp_rel, [tri[2].xyh[0], tri[2].xyh[1], tri[2].xyh[2], 1.0]);
                let area = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]);
                if area.abs() <= 1e-7 {
                    continue;
                }
                let inv_area = 1.0 / area;
                for py in 0..height {
                    #[allow(clippy::cast_possible_truncation)]
                    let wy = ((f64::from(py) + 0.5) * view_h / f64::from(height)) as f32;
                    for px in 0..width {
                        #[allow(clippy::cast_possible_truncation)]
                        let wx = ((f64::from(px) + 0.5) * view_w / f64::from(width)) as f32;
                        let w0 =
                            ((p1[0] - wx) * (p2[1] - wy) - (p1[1] - wy) * (p2[0] - wx)) * inv_area;
                        let w1 =
                            ((p2[0] - wx) * (p0[1] - wy) - (p2[1] - wy) * (p0[0] - wx)) * inv_area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                            continue;
                        }
                        let depth = (w0 * c0[2] + w1 * c1[2] + w2 * c2[2]).clamp(0.0, 1.0);
                        let p_idx =
                            usize::try_from(u64::from(py) * u64::from(width) + u64::from(px))
                                .unwrap_or(0);
                        if depth > depth_buf[p_idx] {
                            continue;
                        }
                        let u = w0 * tri[0].uv[0] + w1 * tri[1].uv[0] + w2 * tri[2].uv[0];
                        let v = w0 * tri[0].uv[1] + w1 * tri[1].uv[1] + w2 * tri[2].uv[1];
                        let texel = sample_nearest(resolved, u, v);
                        let tint = [
                            w0 * tri[0].tint[0] + w1 * tri[1].tint[0] + w2 * tri[2].tint[0],
                            w0 * tri[0].tint[1] + w1 * tri[1].tint[1] + w2 * tri[2].tint[1],
                            w0 * tri[0].tint[2] + w1 * tri[1].tint[2] + w2 * tri[2].tint[2],
                            w0 * tri[0].tint[3] + w1 * tri[1].tint[3] + w2 * tri[2].tint[3],
                        ];
                        let rgba = [
                            texel[0] * tint[0],
                            texel[1] * tint[1],
                            texel[2] * tint[2],
                            texel[3] * tint[3],
                        ];
                        if rgba[3] <= tri[0].cutoff {
                            continue;
                        }
                        depth_buf[p_idx] = depth;
                        let dst: &mut [u8; 4] = (&mut out_rgba8[p_idx * 4..p_idx * 4 + 4])
                            .try_into()
                            .expect("4-byte pixel");
                        blend_into(dst, [rgba[0], rgba[1], rgba[2], 1.0], BlendMode::Opaque);
                    }
                }
            }
        }
    }

    // 3. Crossing actor sprites (depth test LessEqual, no depth write).
    for &(_, _, _, os) in &actor_sprites {
        draw_sprite_cpu(os, true, &mut resolve_texture, out_rgba8, &mut depth_buf);
    }

    // 4. UI overlay sprites (no depth test/write).
    for &(_, _, _, os) in &ui_sprites {
        draw_sprite_cpu(os, false, &mut resolve_texture, out_rgba8, &mut depth_buf);
    }
}
