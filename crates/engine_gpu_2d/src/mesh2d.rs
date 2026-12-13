//! Textured and vertex-colored 2D triangle meshes, curved tapered sword-slash / dash ribbon
//! trails, radial UI arc gauges, and deterministic glowing lightning/beam arcs.
//!
//! - **Zero overhead when unused:** lazy `Mesh2dResources` allocates zero GPU buffers, textures,
//!   or pipelines until at least one [`Mesh2d`] is submitted via
//!   [`crate::Renderer2d::render_scene_2d_complete`].
//! - **World & UI integration:** meshes below `Layer2d::UI` render in the world color pass (so
//!   dynamic 2D lighting, planar 2D water reflections, screen-space distortions, and 2D bloom
//!   interact with them naturally); meshes on `Layer2d::UI` and above composite unlit and crisp
//!   on top.
//! - **Cross-tier portable:** [`MESH_2D_WGSL`] validates as `ShaderTier::WebGl2Compat`
//!   (GLSL ES 3.00 clean, 3 vertex attributes, 2 varyings).

use bytemuck::{Pod, Zeroable};
use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::sort_key::Layer2d;

/// Maximum 2D mesh vertices uploaded in a single frame (`512 KiB` VBO).
pub const MAX_MESH_VERTICES_2D: u32 = 16_384;

/// Maximum 2D mesh indices uploaded in a single frame (`192 KiB` IBO).
pub const MAX_MESH_INDICES_2D: u32 = 49_152;

/// One vertex of a 2D textured / vertex-colored triangle mesh (`32` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Vertex2d {
    /// World-space position `(x, y)` in logical scene pixels.
    pub pos_px: [f32; 2],
    /// Texture coordinates `(u, v)` in `[0.0, 1.0]`.
    pub uv: [f32; 2],
    /// Per-vertex RGBA color multiplier `[r, g, b, a]`.
    pub color: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<Vertex2d>() == 32);
};

/// Arbitrary textured or vertex-colored 2D triangle mesh submitted to [`crate::Renderer2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mesh2d {
    /// Indexed vertex buffer.
    pub vertices: Vec<Vertex2d>,
    /// Triangle index list (`3` indices per triangle).
    pub indices: Vec<u32>,
    /// Optional texture slot (`None` uses a 1×1 opaque white texture for pure vertex colors).
    pub texture: Option<TextureSlotHandle>,
    /// Alpha or additive blend mode (`BlendMode::Additive` feeds 2D Bloom cleanly).
    pub blend: BlendMode,
    /// Render layer (`Layer2d::UI` and above stay unlit/crisp on top of lighting/water/FX).
    pub layer: Layer2d,
    /// Painter sort Y coordinate within `layer`.
    pub sort_y: f32,
    /// Optional render-target pixel scissor rectangle `[x, y, width, height]` (`None` = full viewport).
    pub clip_rect_px: Option<[u32; 4]>,
    /// Deterministic tie-breaker ID.
    pub stable_id: u64,
}

impl Default for Mesh2d {
    fn default() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
            texture: None,
            blend: BlendMode::AlphaBlend,
            layer: Layer2d::ACTORS,
            sort_y: 0.0,
            clip_rect_px: None,
            stable_id: 0,
        }
    }
}

impl Mesh2d {
    /// Builds a filled convex/star-shaped polygon mesh around its centroid with uniform `color`.
    #[must_use]
    pub fn solid_polygon(points_px: &[[f32; 2]], color: [f32; 4], layer: Layer2d) -> Self {
        if points_px.len() < 3 {
            return Self {
                layer,
                ..Self::default()
            };
        }
        let clean_coord = |v: f32| -> f32 {
            if v.is_finite() {
                v.clamp(-1.0e30, 1.0e30)
            } else {
                0.0
            }
        };
        let clean_col = color.map(|c| {
            if c.is_finite() {
                c.clamp(0.0, 16.0)
            } else {
                0.0
            }
        });
        let mut cx = 0.0_f64;
        let mut cy = 0.0_f64;
        for &[x, y] in points_px {
            cx += f64::from(clean_coord(x));
            cy += f64::from(clean_coord(y));
        }
        let n_u32 = u32::try_from(points_px.len()).unwrap_or(1);
        let inv_n = 1.0 / f64::from(n_u32);
        #[allow(clippy::cast_possible_truncation)]
        let center = [(cx * inv_n) as f32, (cy * inv_n) as f32];

        let mut vertices = Vec::with_capacity(points_px.len() + 1);
        vertices.push(Vertex2d {
            pos_px: center,
            uv: [0.5, 0.5],
            color: clean_col,
        });
        for &[x, y] in points_px {
            vertices.push(Vertex2d {
                pos_px: [clean_coord(x), clean_coord(y)],
                uv: [0.5, 0.5],
                color: clean_col,
            });
        }
        let mut indices = Vec::with_capacity(points_px.len() * 3);
        for i in 0..n_u32 {
            let next = if i + 1 < n_u32 { i + 1 } else { 0 };
            indices.extend_from_slice(&[0, 1 + i, 1 + next]);
        }
        Self {
            vertices,
            indices,
            texture: None,
            blend: BlendMode::AlphaBlend,
            layer,
            sort_y: center[1],
            clip_rect_px: None,
            stable_id: 0,
        }
    }

    /// Builds a free-form 4-corner deformed textured quad (e.g., Spine/Live2D mesh deformation,
    /// flags, sails, or perspective-warped sprites).
    ///
    /// `corners_px`, `uvs`, and `colors` are ordered `[top-left, top-right, bottom-right, bottom-left]`.
    #[must_use]
    pub fn textured_quad_deformed(
        corners_px: [[f32; 2]; 4],
        uvs: [[f32; 2]; 4],
        colors: [[f32; 4]; 4],
        texture: TextureSlotHandle,
        layer: Layer2d,
    ) -> Self {
        let clean_f = |v: f32| -> f32 { if v.is_finite() { v } else { 0.0 } };
        let clean_c = |v: f32| -> f32 {
            if v.is_finite() {
                v.clamp(0.0, 16.0)
            } else {
                0.0
            }
        };
        let vertices: Vec<Vertex2d> = (0..4)
            .map(|i| Vertex2d {
                pos_px: corners_px[i].map(clean_f),
                uv: uvs[i].map(clean_f),
                color: colors[i].map(clean_c),
            })
            .collect();
        let mean_y = (f64::from(vertices[0].pos_px[1])
            + f64::from(vertices[1].pos_px[1])
            + f64::from(vertices[2].pos_px[1])
            + f64::from(vertices[3].pos_px[1]))
            * 0.25;
        #[allow(clippy::cast_possible_truncation)]
        let sort_y = mean_y.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
        Self {
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
            texture: Some(texture),
            blend: BlendMode::AlphaBlend,
            layer,
            sort_y,
            clip_rect_px: None,
            stable_id: 0,
        }
    }

    /// Builds a smooth curved radial ring / circular gauge arc (ideal for HUD stamina/cooldown wheels).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn radial_arc_gauge(
        center_px: [f32; 2],
        inner_radius_px: f32,
        outer_radius_px: f32,
        start_rad: f32,
        end_rad: f32,
        segments: u32,
        start_color: [f32; 4],
        end_color: [f32; 4],
        layer: Layer2d,
    ) -> Self {
        let segs = segments.clamp(3, 128);
        let cx = if center_px[0].is_finite() {
            f64::from(center_px[0].clamp(-1.0e30, 1.0e30))
        } else {
            0.0
        };
        let cy = if center_px[1].is_finite() {
            f64::from(center_px[1].clamp(-1.0e30, 1.0e30))
        } else {
            0.0
        };
        let r_in = if inner_radius_px.is_finite() {
            f64::from(inner_radius_px.clamp(0.0, 1.0e30))
        } else {
            0.0
        };
        let r_out = if outer_radius_px.is_finite() {
            f64::from(outer_radius_px).clamp(r_in + 0.5, 1.0e30 + 0.5)
        } else {
            r_in + 0.5
        };
        let s_rad = if start_rad.is_finite() {
            f64::from(start_rad)
        } else {
            0.0
        };
        let e_rad = if end_rad.is_finite() {
            f64::from(end_rad)
        } else {
            s_rad
        };
        let mut vertices = Vec::with_capacity(usize::try_from((segs + 1) * 2).unwrap_or(0));
        let mut indices = Vec::with_capacity(usize::try_from(segs * 6).unwrap_or(0));
        let segs_f64 = f64::from(segs);
        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };

        for i in 0..=segs {
            let td = f64::from(i) / segs_f64;
            #[allow(clippy::cast_possible_truncation)]
            let t = td as f32;
            let ang = ((1.0 - td) * s_rad + td * e_rad).rem_euclid(std::f64::consts::TAU);
            let (sa, ca) = ang.sin_cos();
            let col = lerp_rgba(start_color, end_color, t);
            vertices.push(Vertex2d {
                pos_px: [clamp_f32(cx + ca * r_in), clamp_f32(cy + sa * r_in)],
                uv: [t, 1.0],
                color: col,
            });
            vertices.push(Vertex2d {
                pos_px: [clamp_f32(cx + ca * r_out), clamp_f32(cy + sa * r_out)],
                uv: [t, 0.0],
                color: col,
            });
            if i < segs {
                let b = i * 2;
                indices.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
            }
        }
        Self {
            vertices,
            indices,
            texture: None,
            blend: BlendMode::AlphaBlend,
            layer,
            sort_y: clamp_f32(cy),
            clip_rect_px: None,
            stable_id: 0,
        }
    }

    /// Assigns an optional hardware scissor clip rectangle `[x, y, width, height]` in target pixels.
    #[must_use]
    pub const fn with_clip_rect(mut self, clip_rect_px: Option<[u32; 4]>) -> Self {
        self.clip_rect_px = clip_rect_px;
        self
    }

    /// Number of complete triangles in this mesh.
    #[must_use]
    pub fn triangle_count(&self) -> u32 {
        u32::try_from(self.indices.len() / 3).unwrap_or(u32::MAX)
    }

    /// Deterministic cross-width `u64` FNV-1a state digest.
    ///
    /// Canonicalizes `-0.0 -> +0.0` and quiet `NaN -> 0x7fc0_0000` in explicit little-endian bytes
    /// and includes all `Mesh2d` fields (`vertices`, `indices`, `texture`, `blend`, `layer`,
    /// `sort_y`, `clip_rect_px`, and `stable_id`).
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let canon_f32 = |v: f32| -> [u8; 4] {
            let bits = if v == 0.0 {
                0u32
            } else if v.is_nan() {
                0x7fc0_0000u32
            } else {
                v.to_bits()
            };
            bits.to_le_bytes()
        };
        let v_len = u64::try_from(self.vertices.len()).unwrap_or(0);
        let i_len = u64::try_from(self.indices.len()).unwrap_or(0);
        mix(&mut h, &v_len.to_le_bytes());
        mix(&mut h, &i_len.to_le_bytes());
        for v in &self.vertices {
            for f in [
                v.pos_px[0],
                v.pos_px[1],
                v.uv[0],
                v.uv[1],
                v.color[0],
                v.color[1],
                v.color[2],
                v.color[3],
            ] {
                mix(&mut h, &canon_f32(f));
            }
        }
        for &idx in &self.indices {
            mix(&mut h, &idx.to_le_bytes());
        }
        match self.texture {
            Some(tex) => {
                mix(&mut h, &[1u8]);
                mix(&mut h, &tex.index().to_le_bytes());
                mix(&mut h, &tex.generation().to_le_bytes());
            }
            None => mix(&mut h, &[0u8]),
        }
        match self.blend {
            BlendMode::Opaque => mix(&mut h, &[0u8]),
            BlendMode::AlphaBlend => mix(&mut h, &[1u8]),
            BlendMode::PremultipliedAlpha => mix(&mut h, &[2u8]),
            BlendMode::Additive => mix(&mut h, &[3u8]),
            BlendMode::Custom(bs) => {
                mix(
                    &mut h,
                    &[
                        255u8,
                        bs.color.src_factor as u8,
                        bs.color.dst_factor as u8,
                        bs.color.operation as u8,
                        bs.alpha.src_factor as u8,
                        bs.alpha.dst_factor as u8,
                        bs.alpha.operation as u8,
                    ],
                );
            }
            _ => mix(&mut h, &[254u8]),
        }
        mix(&mut h, &self.layer.0.to_le_bytes());
        mix(&mut h, &canon_f32(self.sort_y));
        match self.clip_rect_px {
            Some(r) => {
                mix(&mut h, &[1u8]);
                for c in r {
                    mix(&mut h, &c.to_le_bytes());
                }
            }
            None => mix(&mut h, &[0u8]),
        }
        mix(&mut h, &self.stable_id.to_le_bytes());
        h
    }
}

/// Curved, tapered, UV-mapped 2D ribbon trail builder (sword slash arcs, dash smears, comet tails, scarves).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RibbonTrail2d {
    /// Ordered polyline control points from tail (`0`) to head (`len - 1`) in world pixels.
    pub points_px: Vec<[f32; 2]>,
    /// Full ribbon width in pixels at the tail (`t = 0.0`).
    pub tail_width_px: f32,
    /// Full ribbon width in pixels at the head (`t = 1.0`).
    pub head_width_px: f32,
    /// RGBA color at the tail (`t = 0.0`).
    pub tail_color: [f32; 4],
    /// RGBA color at the head (`t = 1.0`).
    pub head_color: [f32; 4],
    /// Horizontal UV offset scrolled along the trail length.
    pub uv_scroll_x: f32,
    /// Horizontal UV tiling repeats from tail to head.
    pub uv_repeat_x: f32,
    /// Optional texture slot (`None` = smooth vertex-colored energy ribbon).
    pub texture: Option<TextureSlotHandle>,
    /// Blend mode (`BlendMode::Additive` recommended for glowing sword slashes & spells).
    pub blend: BlendMode,
    /// Render layer.
    pub layer: Layer2d,
    /// Painter sort Y coordinate.
    pub sort_y: f32,
    /// Deterministic tie-breaker ID.
    pub stable_id: u64,
}

impl Default for RibbonTrail2d {
    fn default() -> Self {
        Self {
            points_px: Vec::new(),
            tail_width_px: 1.0,
            head_width_px: 10.0,
            tail_color: [0.25, 0.75, 1.0, 0.0],
            head_color: [0.95, 0.98, 1.0, 1.0],
            uv_scroll_x: 0.0,
            uv_repeat_x: 1.0,
            texture: None,
            blend: BlendMode::Additive,
            layer: Layer2d::FX,
            sort_y: 0.0,
            stable_id: 0,
        }
    }
}

impl RibbonTrail2d {
    /// Extrudes this polyline into an indexed [`Mesh2d`] with smooth arc-length UV parameterization,
    /// miter-clamped perpendicular normals, width tapering, and RGBA gradient interpolation.
    #[must_use]
    pub fn build_mesh(&self) -> Mesh2d {
        let pts_f64: Vec<[f64; 2]> = self
            .points_px
            .iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .map(|p| {
                [
                    f64::from(p[0]).clamp(f64::from(f32::MIN) * 0.5, f64::from(f32::MAX) * 0.5),
                    f64::from(p[1]).clamp(f64::from(f32::MIN) * 0.5, f64::from(f32::MAX) * 0.5),
                ]
            })
            .collect();
        self.build_mesh_from_f64_points(&pts_f64)
    }

    fn build_mesh_from_f64_points(&self, pts: &[[f64; 2]]) -> Mesh2d {
        let clean_sort_y = if self.sort_y.is_finite() {
            self.sort_y
        } else {
            0.0
        };
        let n = pts.len();
        if n < 2 {
            return Mesh2d {
                texture: self.texture,
                blend: self.blend,
                layer: self.layer,
                sort_y: clean_sort_y,
                stable_id: self.stable_id,
                ..Mesh2d::default()
            };
        }

        // Compute cumulative arc length in f64 so large spans never overflow f32 squares.
        let mut cum_len = Vec::with_capacity(n);
        cum_len.push(0.0_f64);
        let mut total_len = 0.0_f64;
        for i in 1..n {
            let dx = pts[i][0] - pts[i - 1][0];
            let dy = pts[i][1] - pts[i - 1][1];
            let seg = dx.hypot(dy);
            if seg.is_finite() {
                total_len += seg;
            }
            cum_len.push(total_len);
        }
        let inv_total = if total_len.is_finite() && total_len > 1e-4 {
            1.0 / total_len
        } else {
            0.0
        };

        let mut vertices = Vec::with_capacity(n * 2);
        let mut indices = Vec::with_capacity((n - 1) * 6);

        for (i, (&p_d, &dist_i)) in pts.iter().zip(cum_len.iter()).enumerate() {
            let dir = if i == 0 {
                norm2_f64(pts[1][0] - p_d[0], pts[1][1] - p_d[1])
            } else if i + 1 == n {
                norm2_f64(p_d[0] - pts[i - 1][0], p_d[1] - pts[i - 1][1])
            } else {
                let d0 = norm2_f64(p_d[0] - pts[i - 1][0], p_d[1] - pts[i - 1][1]);
                let d1 = norm2_f64(pts[i + 1][0] - p_d[0], pts[i + 1][1] - p_d[1]);
                let avg = [d0[0] + d1[0], d0[1] + d1[1]];
                if f64::from(avg[0]).hypot(f64::from(avg[1])) > 1e-3 {
                    norm2(avg)
                } else {
                    d1
                }
            };
            let perp = [-dir[1], dir[0]];
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let t = if inv_total > 0.0 {
                ((dist_i * inv_total).clamp(0.0, 1.0)) as f32
            } else {
                let iu = u64::try_from(i).unwrap_or(0);
                let nu = u64::try_from(n - 1).unwrap_or(1).max(1);
                ((iu as f64 / nu as f64).clamp(0.0, 1.0)) as f32
            };
            let clean_f =
                |v: f32, fallback: f32| -> f32 { if v.is_finite() { v } else { fallback } };
            let tw = clean_f(self.tail_width_px, 1.0).clamp(0.0, 1.0e6);
            let hw = clean_f(self.head_width_px, 1.0).clamp(0.0, 1.0e6);
            let half_w = f64::from(0.5 * (tw + (hw - tw) * t).max(0.0));
            let clean_rgba = |c: [f32; 4]| -> [f32; 4] {
                [
                    clean_f(c[0], 0.0),
                    clean_f(c[1], 0.0),
                    clean_f(c[2], 0.0),
                    clean_f(c[3], 1.0),
                ]
            };
            let col = lerp_rgba(clean_rgba(self.tail_color), clean_rgba(self.head_color), t);
            let uv_rep = clean_f(self.uv_repeat_x, 1.0).clamp(-1.0e6, 1.0e6);
            let uv_scr = clean_f(self.uv_scroll_x, 0.0).clamp(-1.0e6, 1.0e6);
            let u = t * uv_rep + uv_scr;

            let px_d = f64::from(perp[0]) * half_w;
            let py_d = f64::from(perp[1]) * half_w;
            #[allow(clippy::cast_possible_truncation)]
            let pos0 = [
                clean_f((p_d[0] - px_d) as f32, 0.0),
                clean_f((p_d[1] - py_d) as f32, 0.0),
            ];
            #[allow(clippy::cast_possible_truncation)]
            let pos1 = [
                clean_f((p_d[0] + px_d) as f32, 0.0),
                clean_f((p_d[1] + py_d) as f32, 0.0),
            ];

            vertices.push(Vertex2d {
                pos_px: pos0,
                uv: [u, 0.0],
                color: col,
            });
            vertices.push(Vertex2d {
                pos_px: pos1,
                uv: [u, 1.0],
                color: col,
            });

            if i + 1 < n {
                let b = u32::try_from(i * 2).unwrap_or(0);
                indices.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
            }
        }

        Mesh2d {
            vertices,
            indices,
            texture: self.texture,
            blend: self.blend,
            layer: self.layer,
            sort_y: clean_sort_y,
            clip_rect_px: None,
            stable_id: self.stable_id,
        }
    }
}

/// Deterministic seeded jagged 2D lightning / electric magic beam builder (`Xorshift64*`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightningArc2d {
    /// World-space start anchor `(x, y)` in logical pixels.
    pub start_px: [f32; 2],
    /// World-space end anchor `(x, y)` in logical pixels.
    pub end_px: [f32; 2],
    /// Number of jagged segments along the bolt (`2..=64`).
    pub segments: u32,
    /// Peak perpendicular electric jaggedness in pixels (tapers smoothly to `0` at both ends).
    pub jitter_px: f32,
    /// Bright inner core thickness in pixels.
    pub core_width_px: f32,
    /// Soft outer electric aura thickness in pixels.
    pub glow_width_px: f32,
    /// Inner hot core RGBA color.
    pub core_color: [f32; 4],
    /// Outer electric aura RGBA color.
    pub glow_color: [f32; 4],
    /// Deterministic `u64` seed (change each tick/frame for crackling animated bolts).
    pub seed: u64,
    /// Render layer.
    pub layer: Layer2d,
    /// Painter sort Y coordinate.
    pub sort_y: f32,
    /// Deterministic tie-breaker ID.
    pub stable_id: u64,
}

impl Default for LightningArc2d {
    fn default() -> Self {
        Self {
            start_px: [0.0, 0.0],
            end_px: [64.0, 0.0],
            segments: 14,
            jitter_px: 8.0,
            core_width_px: 2.0,
            glow_width_px: 7.5,
            core_color: [0.96, 0.99, 1.0, 1.0],
            glow_color: [0.22, 0.65, 1.0, 0.55],
            seed: 0x1164_7b39_a0c2_d4f1,
            layer: Layer2d::FX,
            sort_y: 0.0,
            stable_id: 0,
        }
    }
}

impl LightningArc2d {
    /// Generates a combined outer-glow + hot-core `BlendMode::Additive` [`Mesh2d`] bolt in 1 draw call.
    #[must_use]
    pub fn build_mesh(&self) -> Mesh2d {
        let clean_sort_y = if self.sort_y.is_finite() {
            self.sort_y
        } else {
            0.0
        };
        let segs = self.segments.clamp(2, 64);
        let sx = if self.start_px[0].is_finite() {
            f64::from(self.start_px[0])
        } else {
            0.0
        };
        let sy = if self.start_px[1].is_finite() {
            f64::from(self.start_px[1])
        } else {
            0.0
        };
        let ex = if self.end_px[0].is_finite() {
            f64::from(self.end_px[0])
        } else {
            0.0
        };
        let ey = if self.end_px[1].is_finite() {
            f64::from(self.end_px[1])
        } else {
            0.0
        };
        let dir = norm2_f64(ex - sx, ey - sy);
        let perp = [-dir[1], dir[0]];

        let mut rng = if self.seed == 0 { 1 } else { self.seed };
        let next_signed = |state: &mut u64| -> f32 {
            let mut x = *state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *state = x;
            let prod = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let top24 = u32::try_from(prod >> 40).unwrap_or(0);
            #[allow(clippy::cast_precision_loss)]
            let u = (top24 as f32) * (1.0 / 16_777_216.0);
            u * 2.0 - 1.0
        };

        let segs_f = f32::from(u16::try_from(segs).unwrap_or(2));
        let mut pts = Vec::with_capacity(usize::try_from(segs + 1).unwrap_or(3));
        let jit = if self.jitter_px.is_finite() {
            self.jitter_px
        } else {
            0.0
        };
        for i in 0..=segs {
            let t = f32::from(u16::try_from(i).unwrap_or(0)) / segs_f;
            let td = f64::from(t);
            let env = (t * std::f32::consts::PI).sin();
            let offset = if i == 0 || i == segs {
                0.0
            } else {
                f64::from(next_signed(&mut rng) * jit * env)
            };
            let px = ((1.0 - td) * sx + td * ex + f64::from(perp[0]) * offset)
                .clamp(f64::from(f32::MIN) * 0.5, f64::from(f32::MAX) * 0.5);
            let py = ((1.0 - td) * sy + td * ey + f64::from(perp[1]) * offset)
                .clamp(f64::from(f32::MIN) * 0.5, f64::from(f32::MAX) * 0.5);
            pts.push([px, py]);
        }

        let glow = RibbonTrail2d {
            points_px: Vec::new(),
            tail_width_px: self.glow_width_px,
            head_width_px: self.glow_width_px,
            tail_color: self.glow_color,
            head_color: self.glow_color,
            blend: BlendMode::Additive,
            layer: self.layer,
            sort_y: clean_sort_y,
            stable_id: self.stable_id,
            ..RibbonTrail2d::default()
        }
        .build_mesh_from_f64_points(&pts);

        let core = RibbonTrail2d {
            points_px: Vec::new(),
            tail_width_px: self.core_width_px,
            head_width_px: self.core_width_px,
            tail_color: self.core_color,
            head_color: self.core_color,
            blend: BlendMode::Additive,
            layer: self.layer,
            sort_y: clean_sort_y,
            stable_id: self.stable_id,
            ..RibbonTrail2d::default()
        }
        .build_mesh_from_f64_points(&pts);

        let base_v = u32::try_from(glow.vertices.len()).unwrap_or(0);
        let mut vertices = glow.vertices;
        vertices.extend_from_slice(&core.vertices);
        let mut indices = glow.indices;
        indices.extend(core.indices.into_iter().map(|i| i + base_v));

        Mesh2d {
            vertices,
            indices,
            texture: None,
            blend: BlendMode::Additive,
            layer: self.layer,
            sort_y: clean_sort_y,
            clip_rect_px: None,
            stable_id: self.stable_id,
        }
    }
}

#[inline]
fn norm2(v: [f32; 2]) -> [f32; 2] {
    norm2_f64(f64::from(v[0]), f64::from(v[1]))
}

#[inline]
fn norm2_f64(vx: f64, vy: f64) -> [f32; 2] {
    if !vx.is_finite() || !vy.is_finite() {
        return [1.0, 0.0];
    }
    let len = vx.hypot(vy);
    if len.is_finite() && len > 1e-5 {
        #[allow(clippy::cast_possible_truncation)]
        [(vx / len) as f32, (vy / len) as f32]
    } else {
        [1.0, 0.0]
    }
}

#[inline]
fn lerp_rgba(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let td = if t.is_finite() {
        f64::from(t.clamp(0.0, 1.0))
    } else {
        0.0
    };
    let clean = |c: f32| -> f64 {
        if c.is_finite() {
            f64::from(c.clamp(0.0, 16.0))
        } else {
            0.0
        }
    };
    [0, 1, 2, 3].map(|k| {
        #[allow(clippy::cast_possible_truncation)]
        {
            ((1.0 - td) * clean(a[k]) + td * clean(b[k])) as f32
        }
    })
}

/// Textured & vertex-colored 2D triangle-mesh / ribbon-trail shader (`ShaderTier::WebGl2Compat`,
/// GLSL ES 3.00 clean, 3 vertex attributes, 2 inter-stage varyings).
pub const MESH_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var mesh_tex: texture_2d<f32>;
@group(1) @binding(1) var mesh_samp: sampler;

struct MeshVsIn {
    @location(0) pos_px: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct MeshVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: MeshVsIn) -> MeshVsOut {
    let screen_uv = (in.pos_px - camera.origin_inv_size.xy) * camera.origin_inv_size.zw;
    let ndc_x = screen_uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - screen_uv.y * 2.0;

    var out: MeshVsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: MeshVsOut) -> @location(0) vec4<f32> {
    let texel = textureSample(mesh_tex, mesh_samp, in.uv);
    return texel * in.color;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ribbon_trail_lightning_arc_and_radial_gauge_build_valid_deterministic_meshes() {
        let mut trail = RibbonTrail2d {
            points_px: vec![[10.0, 20.0], [30.0, 15.0], [50.0, 25.0], [70.0, 20.0]],
            tail_width_px: 2.0,
            head_width_px: 12.0,
            ..RibbonTrail2d::default()
        };
        let m0 = trail.build_mesh();
        assert_eq!(m0.vertices.len(), 8);
        assert_eq!(m0.triangle_count(), 6);
        assert_eq!(m0.state_digest_u64(), trail.build_mesh().state_digest_u64());
        // Tail UV starts at 0.0, head UV reaches 1.0.
        assert!((m0.vertices[0].uv[0] - 0.0).abs() < 1e-5);
        assert!((m0.vertices[7].uv[0] - 1.0).abs() < 1e-5);

        trail.uv_scroll_x = 0.25;
        assert_ne!(m0.state_digest_u64(), trail.build_mesh().state_digest_u64());

        let bolt0 = LightningArc2d {
            start_px: [20.0, 45.0],
            end_px: [140.0, 45.0],
            segments: 12,
            seed: 42,
            ..LightningArc2d::default()
        };
        let bmesh0 = bolt0.build_mesh();
        assert_eq!(bmesh0.triangle_count(), 12 * 2 * 2); // 12 segs * 2 tris * (glow + core)
        assert_eq!(
            bmesh0.state_digest_u64(),
            bolt0.build_mesh().state_digest_u64()
        );

        let mut bolt1 = bolt0;
        bolt1.seed = 43;
        assert_ne!(
            bmesh0.state_digest_u64(),
            bolt1.build_mesh().state_digest_u64()
        );

        let gauge = Mesh2d::radial_arc_gauge(
            [80.0, 45.0],
            14.0,
            20.0,
            0.0,
            std::f32::consts::PI,
            16,
            [0.2, 0.9, 0.4, 1.0],
            [1.0, 0.85, 0.1, 1.0],
            Layer2d::UI,
        );
        assert_eq!(gauge.triangle_count(), 32);

        let poly = Mesh2d::solid_polygon(
            &[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            [1.0, 0.0, 0.0, 1.0],
            Layer2d::ACTORS,
        );
        assert_eq!(poly.triangle_count(), 4);
    }
}
