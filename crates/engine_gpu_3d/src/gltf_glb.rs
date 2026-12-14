//! Zero-dependency hardened glTF 2.0 `.glb` v2 binary parser and encoder.
//!
//! Enforces explicit `u64` size/offset policy caps (pointer-width clean per `AGENTS.md` Rule #10),
//! rejects malformed, truncated, or overflowing untrusted binaries cleanly without panicking,
//! and imports/exports standard glTF 2.0 meshes, tangents (with automatic fallback generation),
//! PBR materials, skeletons (`skins` + `inverseBindMatrices`), and TRS/SLERP keyframe animations.

use std::fmt;

use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::geometry::{MeshData3d, Vertex3d};
use crate::morph::{MAX_MORPH_TARGETS_3D, MorphMesh3d, MorphTarget3d};
use crate::renderer3d::{AlphaMode3d, Material3d, ShadingStyle3d};
use crate::skinning::{
    AnimationClip3d, Joint3d, JointChannel3d, JointTransform3d, MAX_JOINTS_3D, Skeleton3d,
    pack_joint_indices, pack_joint_weights,
};
use crate::textures::PbrTextureSet;

/// Explicit policy cap on total `.glb` input byte length (`64 MiB`).
pub const MAX_GLB_BYTES: u64 = 64 * 1024 * 1024;
/// Explicit policy cap on `.glb` JSON chunk byte length (`8 MiB`).
pub const MAX_GLB_JSON_BYTES: u64 = 8 * 1024 * 1024;
/// Explicit policy cap on primitives across all meshes per `.glb` file.
pub const MAX_GLB_PRIMITIVES: u32 = 512;
/// Explicit policy cap on vertices per imported primitive.
pub const MAX_GLB_VERTICES: u32 = 250_000;
/// Explicit policy cap on cumulative vertices across all primitives per `.glb` file.
pub const MAX_GLB_TOTAL_VERTICES: u32 = 250_000;
/// Explicit policy cap on indices per imported primitive.
pub const MAX_GLB_INDICES: u32 = 1_000_000;
/// Explicit policy cap on cumulative indices across all primitives per `.glb` file.
pub const MAX_GLB_TOTAL_INDICES: u32 = 1_000_000;
/// Explicit policy cap on embedded images per `.glb` file.
pub const MAX_GLB_IMAGES: u32 = 64;
/// Explicit policy cap on decoded embedded image width/height (`2048` px).
pub const MAX_GLB_IMAGE_DIM: u32 = 2048;
/// Explicit policy cap on decoded RGBA8 bytes per embedded image (`16 MiB`).
pub const MAX_GLB_IMAGE_BYTES: u64 = 16 * 1024 * 1024;
/// Explicit policy cap on cumulative decoded RGBA8 bytes across all embedded images (`64 MiB`).
pub const MAX_GLB_TOTAL_IMAGE_BYTES: u64 = 64 * 1024 * 1024;
/// Explicit policy cap on cumulative morph delta vectors (`POSITION` + `NORMAL` + `TANGENT`) per `.glb` (`1,000,000`).
pub const MAX_GLB_TOTAL_MORPH_DELTAS: u64 = 1_000_000;
/// Explicit policy cap on scene graph nodes per `.glb` file.
pub const MAX_GLB_NODES: u32 = 4096;
/// Explicit policy cap on scene node hierarchy nesting depth (prevents stack exhaustion).
pub const MAX_GLB_SCENE_DEPTH: u32 = 64;
/// Explicit policy cap on expanded scene instances emitted by [`GlbAsset3d::resolve_scene_instances`].
pub const MAX_GLB_SCENE_INSTANCES: u32 = 4096;
/// Explicit policy cap on animation clips per `.glb` file.
pub const MAX_GLB_ANIMATIONS: u32 = 64;
/// Explicit policy cap on sampler channels per animation clip.
pub const MAX_GLB_ANIM_CHANNELS: u32 = 512;
/// Explicit policy cap on keyframes per animation sampler channel.
pub const MAX_GLB_ANIM_KEYFRAMES: u32 = 65_536;
/// Explicit policy cap on cumulative animation keyframes across all clips and channels per `.glb` file.
pub const MAX_GLB_TOTAL_ANIM_KEYFRAMES: u64 = 262_144;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_BYTE: u32 = 5120;
const COMP_UNSIGNED_BYTE: u32 = 5121;
const COMP_SHORT: u32 = 5122;
const COMP_UNSIGNED_SHORT: u32 = 5123;
const COMP_UNSIGNED_INT: u32 = 5125;
const COMP_FLOAT: u32 = 5126;

/// Structured error returned by [`parse_glb`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GlbError {
    /// Input exceeded an explicit `u64` policy limit.
    TooLarge {
        /// Policy context label.
        context: &'static str,
        /// Actual size encountered.
        actual: u64,
        /// Enforced policy limit.
        limit: u64,
    },
    /// `.glb` 12-byte header magic, version, or length was invalid.
    InvalidHeader {
        /// Diagnostic detail.
        detail: String,
    },
    /// A JSON or BIN chunk header/length was truncated or invalid.
    InvalidChunk {
        /// Diagnostic detail.
        detail: String,
    },
    /// JSON chunk failed to parse as glTF 2.0 schema.
    InvalidJson {
        /// Diagnostic detail.
        detail: String,
    },
    /// BufferView or accessor byte range exceeded available binary payload (`u64` checked).
    OutOfBounds {
        /// Failing field/accessor context.
        context: &'static str,
        /// Requested byte end offset.
        requested: u64,
        /// Available binary chunk bytes.
        available: u64,
    },
    /// Valid glTF 2.0 construct not supported by this lean importer (e.g. non-triangle mode).
    UnsupportedFormat {
        /// Diagnostic detail.
        detail: String,
    },
}

impl fmt::Display for GlbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                context,
                actual,
                limit,
            } => write!(f, "glb `{context}` size {actual} exceeds cap {limit}"),
            Self::InvalidHeader { detail } => write!(f, "invalid glb header: {detail}"),
            Self::InvalidChunk { detail } => write!(f, "invalid glb chunk: {detail}"),
            Self::InvalidJson { detail } => write!(f, "invalid glb json: {detail}"),
            Self::OutOfBounds {
                context,
                requested,
                available,
            } => write!(
                f,
                "glb `{context}` out of bounds: requested {requested} > available {available}"
            ),
            Self::UnsupportedFormat { detail } => write!(f, "unsupported glb format: {detail}"),
        }
    }
}

impl std::error::Error for GlbError {}

/// Decoded RGBA8 image extracted from an embedded `.glb` `bufferView` PNG chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlbImageRgba8 {
    /// Optional image debug name.
    pub name: String,
    /// Decoded pixel width (`1..=MAX_GLB_IMAGE_DIM`).
    pub width: u32,
    /// Decoded pixel height (`1..=MAX_GLB_IMAGE_DIM`).
    pub height: u32,
    /// Tightly packed row-major RGBA8 pixel buffer (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
}

/// Indices into [`GlbAsset3d::images`] referenced by one glTF 2.0 material.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GlbMaterialTextures3d {
    /// `pbrMetallicRoughness.baseColorTexture` image index.
    pub base_color_image: Option<u32>,
    /// `normalTexture` image index.
    pub normal_image: Option<u32>,
    /// `pbrMetallicRoughness.metallicRoughnessTexture` image index (`G = roughness`, `B = metallic`).
    pub metallic_roughness_image: Option<u32>,
    /// `occlusionTexture` image index (`R = ambient occlusion`).
    pub occlusion_image: Option<u32>,
    /// `emissiveTexture` image index (`RGB` sRGB emissive map).
    pub emissive_image: Option<u32>,
}

/// One imported primitive mesh paired with its parsed PBR material and embedded texture indices.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbPrimitive3d {
    /// Mesh/primitive debug name.
    pub name: String,
    /// Zero-based glTF `meshes` array index owning this primitive.
    pub mesh_index: u32,
    /// Parsed triangle mesh with outward normals, UVs, tangents, and optional skin weights.
    pub mesh: MeshData3d,
    /// Parsed PBR material factors (including `double_sided`, `alpha_mode`, `opacity`).
    pub material: Material3d,
    /// Image indices into [`GlbAsset3d::images`] referenced by this primitive's material.
    pub textures: GlbMaterialTextures3d,
    /// Whether the glTF 2.0 material sets `doubleSided: true` (mirrored on `material.double_sided`).
    pub double_sided: bool,
    /// Optional parsed glTF 2.0 morph targets (`primitive.targets`, capped at [`MAX_MORPH_TARGETS_3D`]).
    pub morph_targets: Vec<MorphTarget3d>,
    /// Optional default glTF 2.0 morph weights (`mesh.weights`).
    pub morph_weights: Vec<f32>,
}

impl GlbPrimitive3d {
    /// Builds a [`MorphMesh3d`] from this primitive's base mesh, morph targets, and default weights.
    #[must_use]
    pub fn to_morph_mesh(&self) -> MorphMesh3d {
        let mut weights = self.morph_weights.clone();
        weights.resize(self.morph_targets.len(), 0.0);
        MorphMesh3d {
            base_mesh: self.mesh.clone(),
            targets: self.morph_targets.clone(),
            default_weights: weights,
        }
    }
}

/// One parsed scene-graph node from the glTF 2.0 `nodes` array.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbNode3d {
    /// Node debug name.
    pub name: String,
    /// Zero-based child node indices in [`GlbAsset3d::nodes`].
    pub children: Vec<u32>,
    /// Optional zero-based glTF `meshes` index attached to this node.
    pub mesh_index: Option<u32>,
    /// Optional zero-based glTF `skins` index attached to this node.
    pub skin_index: Option<u32>,
    /// Column-major local-to-parent 4×4 matrix (from explicit `matrix` or composed `T * R * S`).
    pub local_matrix: [[f32; 4]; 4],
}

/// One resolved mesh-primitive instance produced by evaluating a glTF 2.0 node hierarchy.
#[derive(Debug, Clone, PartialEq)]
pub struct GlbSceneInstance3d {
    /// Source node index in [`GlbAsset3d::nodes`].
    pub node_index: u32,
    /// Source node name.
    pub node_name: String,
    /// Index into [`GlbAsset3d::primitives`].
    pub primitive_index: u32,
    /// Optional skin index attached to the node.
    pub skin_index: Option<u32>,
    /// Composed root-to-world column-major 4×4 matrix (`parent_world * local_matrix`).
    pub world_matrix: [[f32; 4]; 4],
    /// Decomposed world translation `[x, y, z]`.
    pub translation: [f32; 3],
    /// Decomposed unit world rotation quaternion `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// Decomposed world scale `[sx, sy, sz]`.
    pub scale: [f32; 3],
    /// `true` when `world_matrix` reverses 3D triangle winding (`det(M_3x3) < 0.0` -> `FrontFace::Cw`).
    pub is_mirrored_winding: bool,
}

/// Returns `true` when `world_matrix` reverses 3D triangle orientation (`det(M_3x3) < 0.0`),
/// matching `engine_mesh::vertex::is_mirrored_winding` (`ADR-0010` §3.2: requires `FrontFace::Cw`
/// and negated tangent handedness `tangent.w * -1.0`).
#[must_use]
#[inline]
pub fn is_mirrored_winding(world_matrix: [[f32; 4]; 4]) -> bool {
    let mut max_abs = 0.0_f64;
    for col in world_matrix.iter().take(3) {
        for &v in col.iter().take(3) {
            if !v.is_finite() {
                return false;
            }
            max_abs = max_abs.max(f64::from(v).abs());
        }
    }
    if max_abs <= 0.0 {
        return false;
    }
    let s = |c: usize, r: usize| f64::from(world_matrix[c][r]) / max_abs;
    let c0 = glam::DVec3::new(s(0, 0), s(0, 1), s(0, 2));
    let c1 = glam::DVec3::new(s(1, 0), s(1, 1), s(1, 2));
    let c2 = glam::DVec3::new(s(2, 0), s(2, 1), s(2, 2));
    let det = glam::DMat3::from_cols(c0, c1, c2).determinant();
    det.is_finite() && det < 0.0
}

/// Result of importing a glTF 2.0 `.glb` binary asset via [`parse_glb`].
#[derive(Debug, Clone, PartialEq)]
pub struct GlbAsset3d {
    /// Imported mesh primitives.
    pub primitives: Vec<GlbPrimitive3d>,
    /// Decoded embedded RGBA8 images (PNG chunks from the `.glb` BIN payload).
    pub images: Vec<GlbImageRgba8>,
    /// Parsed glTF 2.0 scene-graph nodes with local TRS/matrix transforms and children.
    pub nodes: Vec<GlbNode3d>,
    /// Root node indices for the active glTF 2.0 scene (or parentless roots when `scenes` is omitted).
    pub scene_roots: Vec<u32>,
    /// Optional parsed skeleton (first `skins[0]` entry when present).
    pub skeleton: Option<Skeleton3d>,
    /// Parsed keyframe animation clips referencing `skeleton`.
    pub animations: Vec<AnimationClip3d>,
}

impl GlbAsset3d {
    /// Builds a ready-to-upload [`PbrTextureSet`] (Albedo + Normal + ORM) from the decoded
    /// embedded PNG images referenced by `primitives[prim_index]`, returning `None` if that
    /// primitive references no embedded images.
    #[must_use]
    pub fn build_pbr_texture_set(&self, prim_index: usize) -> Option<PbrTextureSet> {
        let prim = self.primitives.get(prim_index)?;
        let tex = prim.textures;
        let fetch_valid_img = |idx: Option<u32>| -> Result<Option<&GlbImageRgba8>, ()> {
            let Some(raw_idx) = idx else {
                return Ok(None);
            };
            let i = usize::try_from(raw_idx).map_err(|_| ())?;
            let img = self.images.get(i).ok_or(())?;
            if img.width == 0
                || img.height == 0
                || img.width > MAX_GLB_IMAGE_DIM
                || img.height > MAX_GLB_IMAGE_DIM
            {
                return Err(());
            }
            let expected = u64::from(img.width)
                .checked_mul(u64::from(img.height))
                .and_then(|px| px.checked_mul(4))
                .ok_or(())?;
            if u64::try_from(img.rgba8.len()).ok() != Some(expected) {
                return Err(());
            }
            Ok(Some(img))
        };
        let alb_img = fetch_valid_img(tex.base_color_image).ok()?;
        let nrm_img = fetch_valid_img(tex.normal_image).ok()?;
        let mr_img = fetch_valid_img(tex.metallic_roughness_image).ok()?;
        let occ_img = fetch_valid_img(tex.occlusion_image).ok()?;

        let anchor = alb_img.or(nrm_img).or(mr_img).or(occ_img)?;
        let width = anchor.width;
        let height = anchor.height;
        let pixel_count = usize::try_from(u64::from(width).checked_mul(u64::from(height))?).ok()?;
        let byte_len = pixel_count.checked_mul(4)?;

        let resample = |img: &GlbImageRgba8| -> Vec<u8> {
            if img.width == width && img.height == height {
                return img.rgba8.clone();
            }
            let mut out = vec![0u8; byte_len];
            for y in 0..height {
                let sy = u32::try_from((u64::from(y) * u64::from(img.height)) / u64::from(height))
                    .unwrap_or(0)
                    .min(img.height.saturating_sub(1));
                for x in 0..width {
                    let sx =
                        u32::try_from((u64::from(x) * u64::from(img.width)) / u64::from(width))
                            .unwrap_or(0)
                            .min(img.width.saturating_sub(1));
                    let s_idx =
                        usize::try_from((u64::from(sy) * u64::from(img.width) + u64::from(sx)) * 4)
                            .unwrap_or(0);
                    let d_idx =
                        usize::try_from((u64::from(y) * u64::from(width) + u64::from(x)) * 4)
                            .unwrap_or(0);
                    out[d_idx..d_idx + 4].copy_from_slice(&img.rgba8[s_idx..s_idx + 4]);
                }
            }
            out
        };

        let albedo_rgba8 = alb_img.map_or_else(|| vec![255u8; byte_len], resample);
        let normal_rgba8 = nrm_img.map_or_else(
            || {
                let mut flat = vec![0u8; byte_len];
                for px in flat.as_chunks_mut::<4>().0 {
                    px.copy_from_slice(&[128, 128, 255, 255]);
                }
                flat
            },
            resample,
        );

        let mr_buf = mr_img.map(resample);
        let occ_buf = occ_img.map(resample);
        let mut orm_rgba8 = vec![255u8; byte_len];
        for i in 0..pixel_count {
            let b = i * 4;
            let o = occ_buf.as_ref().map_or(255, |buf| buf[b]);
            let r = mr_buf.as_ref().map_or(255, |buf| buf[b + 1]);
            let m = mr_buf.as_ref().map_or(255, |buf| buf[b + 2]);
            orm_rgba8[b] = o;
            orm_rgba8[b + 1] = r;
            orm_rgba8[b + 2] = m;
            orm_rgba8[b + 3] = 255;
        }

        Some(PbrTextureSet {
            width,
            height,
            albedo_rgba8,
            normal_rgba8,
            orm_rgba8,
        })
    }

    /// Returns the validated embedded RGBA8 `emissiveTexture` image for `primitives[prim_index]`,
    /// or `None` if no valid `emissiveTexture` is bound.
    #[must_use]
    pub fn build_emissive_image(&self, prim_index: usize) -> Option<&GlbImageRgba8> {
        let prim = self.primitives.get(prim_index)?;
        let raw_idx = prim.textures.emissive_image?;
        let i = usize::try_from(raw_idx).ok()?;
        let img = self.images.get(i)?;
        if img.width == 0
            || img.height == 0
            || img.width > MAX_GLB_IMAGE_DIM
            || img.height > MAX_GLB_IMAGE_DIM
        {
            return None;
        }
        let expected = u64::from(img.width)
            .checked_mul(u64::from(img.height))
            .and_then(|px| px.checked_mul(4))?;
        if u64::try_from(img.rgba8.len()).ok() != Some(expected) {
            return None;
        }
        Some(img)
    }

    /// Evaluates the glTF 2.0 scene node hierarchy starting from [`Self::scene_roots`], composing
    /// parent-to-child transforms into world-space [`GlbSceneInstance3d`] placements.
    ///
    /// Guards against cyclic node graphs, excessive recursion depth (`MAX_GLB_SCENE_DEPTH`), and
    /// exponential acyclic DAG instance amplification (`MAX_GLB_SCENE_INSTANCES`).
    pub fn resolve_scene_instances(&self) -> Result<Vec<GlbSceneInstance3d>, GlbError> {
        let mut out = Vec::new();
        let mut ancestors = Vec::new();
        let mut visited_nodes: u32 = 0;
        for &root_idx in &self.scene_roots {
            self.visit_scene_node(
                root_idx,
                Mat4::IDENTITY,
                0,
                &mut ancestors,
                &mut visited_nodes,
                &mut out,
            )?;
        }
        Ok(out)
    }

    fn visit_scene_node(
        &self,
        node_idx: u32,
        parent_world: Mat4,
        depth: u32,
        ancestors: &mut Vec<u32>,
        visited_nodes: &mut u32,
        out: &mut Vec<GlbSceneInstance3d>,
    ) -> Result<(), GlbError> {
        if depth > MAX_GLB_SCENE_DEPTH {
            return Err(GlbError::TooLarge {
                context: "glb_scene_depth",
                actual: u64::from(depth),
                limit: u64::from(MAX_GLB_SCENE_DEPTH),
            });
        }
        if ancestors.contains(&node_idx) {
            return Err(GlbError::InvalidJson {
                detail: format!("cyclic glTF node hierarchy involving node {node_idx}"),
            });
        }
        let max_visits = MAX_GLB_NODES.saturating_mul(4);
        *visited_nodes = visited_nodes.saturating_add(1);
        if *visited_nodes > max_visits {
            return Err(GlbError::TooLarge {
                context: "glb_scene_node_visits",
                actual: u64::from(*visited_nodes),
                limit: u64::from(max_visits),
            });
        }
        let n_usize = usize::try_from(node_idx).unwrap_or(usize::MAX);
        let node = self.nodes.get(n_usize).ok_or(GlbError::OutOfBounds {
            context: "scene_node_index",
            requested: u64::from(node_idx),
            available: u64::try_from(self.nodes.len()).unwrap_or(0),
        })?;
        let local = Mat4::from_cols_array_2d(&node.local_matrix);
        let raw_world = parent_world * local;
        let world = if raw_world.is_finite() {
            raw_world
        } else {
            Mat4::IDENTITY
        };

        if let Some(mesh_idx) = node.mesh_index {
            let world_cols = world.to_cols_array_2d();
            let mirrored = is_mirrored_winding(world_cols);
            let (scale, rotation, translation) = decompose_world_trs_safe(world);
            for (prim_i, prim) in self.primitives.iter().enumerate() {
                if prim.mesh_index == mesh_idx {
                    let next_count = u64::try_from(out.len())
                        .unwrap_or(u64::MAX)
                        .saturating_add(1);
                    if next_count > u64::from(MAX_GLB_SCENE_INSTANCES) {
                        return Err(GlbError::TooLarge {
                            context: "glb_scene_instances",
                            actual: next_count,
                            limit: u64::from(MAX_GLB_SCENE_INSTANCES),
                        });
                    }
                    out.push(GlbSceneInstance3d {
                        node_index: node_idx,
                        node_name: node.name.clone(),
                        primitive_index: u32::try_from(prim_i).unwrap_or(0),
                        skin_index: node.skin_index,
                        world_matrix: world_cols,
                        translation,
                        rotation,
                        scale,
                        is_mirrored_winding: mirrored,
                    });
                }
            }
        }

        ancestors.push(node_idx);
        for &child_idx in &node.children {
            self.visit_scene_node(
                child_idx,
                world,
                depth.saturating_add(1),
                ancestors,
                visited_nodes,
                out,
            )?;
        }
        ancestors.pop();
        Ok(())
    }
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfRoot {
    asset: GltfAssetMeta,
    #[serde(
        default,
        rename = "extensionsUsed",
        skip_serializing_if = "Vec::is_empty"
    )]
    extensions_used: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scene: Option<u32>,
    #[serde(default)]
    scenes: Vec<GltfScene>,
    #[serde(default)]
    buffers: Vec<GltfBuffer>,
    #[serde(default, rename = "bufferViews")]
    buffer_views: Vec<GltfBufferView>,
    #[serde(default)]
    accessors: Vec<GltfAccessor>,
    #[serde(default)]
    images: Vec<GltfImage>,
    #[serde(default)]
    textures: Vec<GltfTexture>,
    #[serde(default)]
    materials: Vec<GltfMaterial>,
    #[serde(default)]
    meshes: Vec<GltfMesh>,
    #[serde(default)]
    nodes: Vec<GltfNode>,
    #[serde(default)]
    skins: Vec<GltfSkin>,
    #[serde(default)]
    animations: Vec<GltfAnimation>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfScene {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default)]
    nodes: Vec<u32>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfImage {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "bufferView")]
    buffer_view: Option<u32>,
    #[serde(default, rename = "mimeType")]
    mime_type: Option<String>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfTexture {
    #[serde(default)]
    source: Option<u32>,
}

#[derive(Debug, Default, Clone, Copy, Deserialize, Serialize)]
struct GltfKhrTextureTransform {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    offset: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scale: Option<[f32; 2]>,
}

#[derive(Debug, Default, Clone, Copy, Deserialize, Serialize)]
struct GltfTextureInfoExtensions {
    #[serde(
        default,
        rename = "KHR_texture_transform",
        skip_serializing_if = "Option::is_none"
    )]
    khr_texture_transform: Option<GltfKhrTextureTransform>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfTextureInfo {
    index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extensions: Option<GltfTextureInfoExtensions>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfNormalTextureInfo {
    index: u32,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extensions: Option<GltfTextureInfoExtensions>,
}

#[derive(Debug, Default, Clone, Copy, Deserialize, Serialize)]
struct GltfKhrMaterialsUnlit {}

#[derive(Debug, Default, Clone, Copy, Deserialize, Serialize)]
struct GltfMaterialExtensions {
    #[serde(
        default,
        rename = "KHR_materials_unlit",
        skip_serializing_if = "Option::is_none"
    )]
    khr_materials_unlit: Option<GltfKhrMaterialsUnlit>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfAssetMeta {
    version: String,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfBuffer {
    #[serde(rename = "byteLength")]
    byte_length: u64,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfBufferView {
    #[serde(default)]
    buffer: u32,
    #[serde(default, rename = "byteOffset")]
    byte_offset: u64,
    #[serde(rename = "byteLength")]
    byte_length: u64,
    #[serde(default, rename = "byteStride")]
    byte_stride: Option<u64>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfAccessor {
    #[serde(default, rename = "bufferView")]
    buffer_view: Option<u32>,
    #[serde(default, rename = "byteOffset")]
    byte_offset: u64,
    #[serde(rename = "componentType")]
    component_type: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    normalized: bool,
    count: u32,
    #[serde(rename = "type")]
    accessor_type: String,
    #[serde(default)]
    min: Option<Vec<f32>>,
    #[serde(default)]
    max: Option<Vec<f32>>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfMaterial {
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "pbrMetallicRoughness")]
    pbr_metallic_roughness: Option<GltfPbrMr>,
    #[serde(default, rename = "normalTexture")]
    normal_texture: Option<GltfNormalTextureInfo>,
    #[serde(default, rename = "occlusionTexture")]
    occlusion_texture: Option<GltfTextureInfo>,
    #[serde(
        default,
        rename = "emissiveTexture",
        skip_serializing_if = "Option::is_none"
    )]
    emissive_texture: Option<GltfTextureInfo>,
    #[serde(default, rename = "emissiveFactor")]
    emissive_factor: Option<[f32; 3]>,
    #[serde(default, rename = "alphaMode")]
    alpha_mode: Option<String>,
    #[serde(default, rename = "alphaCutoff")]
    alpha_cutoff: Option<f32>,
    #[serde(default, rename = "doubleSided")]
    double_sided: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extensions: Option<GltfMaterialExtensions>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfPbrMr {
    #[serde(default, rename = "baseColorFactor")]
    base_color_factor: Option<[f32; 4]>,
    #[serde(default, rename = "baseColorTexture")]
    base_color_texture: Option<GltfTextureInfo>,
    #[serde(default, rename = "metallicFactor")]
    metallic_factor: Option<f32>,
    #[serde(default, rename = "roughnessFactor")]
    roughness_factor: Option<f32>,
    #[serde(default, rename = "metallicRoughnessTexture")]
    metallic_roughness_texture: Option<GltfTextureInfo>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfMeshExtras {
    #[serde(default, rename = "targetNames", skip_serializing_if = "Vec::is_empty")]
    target_names: Vec<String>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfMesh {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    primitives: Vec<GltfPrimitive>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    weights: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extras: Option<GltfMeshExtras>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfPrimitive {
    attributes: std::collections::BTreeMap<String, u32>,
    #[serde(default)]
    indices: Option<u32>,
    #[serde(default)]
    material: Option<u32>,
    #[serde(default)]
    mode: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    targets: Vec<std::collections::BTreeMap<String, u32>>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfNode {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    children: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mesh: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    skin: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    matrix: Option<[f32; 16]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    translation: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rotation: Option<[f32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scale: Option<[f32; 3]>,
}

fn safe_norm_quat_glb(q: [f32; 4]) -> Quat {
    if !q.iter().all(|v| v.is_finite()) {
        return Quat::IDENTITY;
    }
    let max_abs = f64::from(q[0])
        .abs()
        .max(f64::from(q[1]).abs())
        .max(f64::from(q[2]).abs())
        .max(f64::from(q[3]).abs());
    if max_abs <= 0.0 {
        return Quat::IDENTITY;
    }
    let (sx, sy, sz, sw) = (
        f64::from(q[0]) / max_abs,
        f64::from(q[1]) / max_abs,
        f64::from(q[2]) / max_abs,
        f64::from(q[3]) / max_abs,
    );
    let len = (sx * sx + sy * sy + sz * sz + sw * sw).sqrt();
    if len.is_finite() && len > 0.0 {
        #[allow(clippy::cast_possible_truncation)]
        let out = Quat::from_xyzw(
            (sx / len) as f32,
            (sy / len) as f32,
            (sz / len) as f32,
            (sw / len) as f32,
        );
        if out.is_finite() { out } else { Quat::IDENTITY }
    } else {
        Quat::IDENTITY
    }
}

fn decompose_world_trs_safe(world: Mat4) -> ([f32; 3], [f32; 4], [f32; 3]) {
    if !world.is_finite() {
        return ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
    }
    let col_len_f64 =
        |v: glam::Vec4| -> f64 { f64::from(v.x).hypot(f64::from(v.y)).hypot(f64::from(v.z)) };
    let lx = col_len_f64(world.x_axis);
    let ly = col_len_f64(world.y_axis);
    let lz = col_len_f64(world.z_axis);
    let affine_row3 = world.x_axis.w.abs() < 1e-4
        && world.y_axis.w.abs() < 1e-4
        && world.z_axis.w.abs() < 1e-4
        && (world.w_axis.w - 1.0).abs() < 1e-4;
    let det = world.determinant();
    if affine_row3
        && (1e-6..=1.0e12).contains(&lx)
        && (1e-6..=1.0e12).contains(&ly)
        && (1e-6..=1.0e12).contains(&lz)
        && det.is_finite()
        && det.abs() > 1e-8
    {
        let (s, r, t) = world.to_scale_rotation_translation();
        let q = safe_norm_quat_glb(r.to_array());
        if s.is_finite() && t.is_finite() {
            return (s.to_array(), q.to_array(), t.to_array());
        }
    }

    let t = [
        if world.w_axis.x.is_finite() {
            world.w_axis.x
        } else {
            0.0
        },
        if world.w_axis.y.is_finite() {
            world.w_axis.y
        } else {
            0.0
        },
        if world.w_axis.z.is_finite() {
            world.w_axis.z
        } else {
            0.0
        },
    ];
    #[allow(clippy::cast_possible_truncation)]
    let mut sx = if lx.is_finite() {
        (lx.clamp(0.0, f64::from(f32::MAX))) as f32
    } else {
        1.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let sy = if ly.is_finite() {
        (ly.clamp(0.0, f64::from(f32::MAX))) as f32
    } else {
        1.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let sz = if lz.is_finite() {
        (lz.clamp(0.0, f64::from(f32::MAX))) as f32
    } else {
        1.0
    };

    let q = if lx > 1e-30 && ly > 1e-30 && lz > 1e-30 {
        #[allow(clippy::cast_possible_truncation)]
        let mut cx = Vec3::new(
            (f64::from(world.x_axis.x) / lx) as f32,
            (f64::from(world.x_axis.y) / lx) as f32,
            (f64::from(world.x_axis.z) / lx) as f32,
        );
        #[allow(clippy::cast_possible_truncation)]
        let cy = Vec3::new(
            (f64::from(world.y_axis.x) / ly) as f32,
            (f64::from(world.y_axis.y) / ly) as f32,
            (f64::from(world.y_axis.z) / ly) as f32,
        );
        #[allow(clippy::cast_possible_truncation)]
        let cz = Vec3::new(
            (f64::from(world.z_axis.x) / lz) as f32,
            (f64::from(world.z_axis.y) / lz) as f32,
            (f64::from(world.z_axis.z) / lz) as f32,
        );
        let rot3 = glam::Mat3::from_cols(cx, cy, cz);
        let det3 = rot3.determinant();
        let clean_rot3 = if det3.is_finite() && det3 < -1e-6 {
            sx = -sx;
            cx = -cx;
            glam::Mat3::from_cols(cx, cy, cz)
        } else {
            rot3
        };
        if clean_rot3.is_finite() && clean_rot3.determinant().abs() > 1e-4 {
            safe_norm_quat_glb(Quat::from_mat3(&clean_rot3).to_array())
        } else {
            Quat::IDENTITY
        }
    } else {
        Quat::IDENTITY
    };
    ([sx, sy, sz], q.to_array(), t)
}

impl GltfNode {
    fn local_mat4(&self) -> Mat4 {
        if let Some(m) = self.matrix {
            let mat = Mat4::from_cols_array(&m);
            return if mat.is_finite() { mat } else { Mat4::IDENTITY };
        }
        let raw_t = self.translation.unwrap_or([0.0, 0.0, 0.0]);
        let t = Vec3::from_array(raw_t.map(|v| if v.is_finite() { v } else { 0.0 }));
        let r = safe_norm_quat_glb(self.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]));
        let raw_s = self.scale.unwrap_or([1.0, 1.0, 1.0]);
        let s = Vec3::from_array(raw_s.map(|v| if v.is_finite() { v } else { 1.0 }));
        let mat = Mat4::from_scale_rotation_translation(s, r, t);
        if mat.is_finite() { mat } else { Mat4::IDENTITY }
    }
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfSkin {
    #[serde(default, rename = "inverseBindMatrices")]
    inverse_bind_matrices: Option<u32>,
    #[serde(default)]
    joints: Vec<u32>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfAnimation {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    channels: Vec<GltfAnimChannel>,
    #[serde(default)]
    samplers: Vec<GltfAnimSampler>,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfAnimChannel {
    sampler: u32,
    target: GltfAnimTarget,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfAnimTarget {
    #[serde(default)]
    node: Option<u32>,
    path: String,
}

#[derive(Debug, Default, Deserialize, Serialize)]
struct GltfAnimSampler {
    input: u32,
    output: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    interpolation: Option<String>,
}

fn compute_vec3_min_max(iter: impl Iterator<Item = [f32; 3]>) -> Option<(Vec<f32>, Vec<f32>)> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for p in iter {
        any = true;
        for c in 0..3 {
            let v = if p[c].is_finite() { p[c] } else { 0.0 };
            min[c] = min[c].min(v);
            max[c] = max[c].max(v);
        }
    }
    any.then(|| (min.to_vec(), max.to_vec()))
}

fn read_rotation_quats_glb(slice: &AccessorSlice<'_>) -> Result<Vec<[f32; 4]>, GlbError> {
    let count = usize::try_from(slice.count).map_err(|_| GlbError::OutOfBounds {
        context: "rotation_quat_count",
        requested: u64::from(slice.count),
        available: u64::try_from(slice.data.len()).unwrap_or(0),
    })?;
    let elem_slice = |i: usize, width: usize| -> Result<&[u8], GlbError> {
        let b = i.checked_mul(slice.stride).ok_or(GlbError::OutOfBounds {
            context: "rotation_quat_offset",
            requested: u64::MAX,
            available: u64::try_from(slice.data.len()).unwrap_or(0),
        })?;
        let end = b.checked_add(width).ok_or(GlbError::OutOfBounds {
            context: "rotation_quat_end",
            requested: u64::MAX,
            available: u64::try_from(slice.data.len()).unwrap_or(0),
        })?;
        slice.data.get(b..end).ok_or(GlbError::OutOfBounds {
            context: "rotation_quat_slice",
            requested: u64::try_from(end).unwrap_or(u64::MAX),
            available: u64::try_from(slice.data.len()).unwrap_or(0),
        })
    };
    let mut out = Vec::with_capacity(count);
    match (slice.component_type, slice.normalized) {
        (COMP_FLOAT, false) => {
            for q in read_vec_f32::<4>(slice)? {
                out.push(safe_norm_quat_glb(q).to_array());
            }
        }
        (COMP_BYTE, true) => {
            for i in 0..count {
                let bytes = elem_slice(i, 4)?;
                let q = [
                    (f32::from(i8::from_le_bytes([bytes[0]])) / 127.0).max(-1.0),
                    (f32::from(i8::from_le_bytes([bytes[1]])) / 127.0).max(-1.0),
                    (f32::from(i8::from_le_bytes([bytes[2]])) / 127.0).max(-1.0),
                    (f32::from(i8::from_le_bytes([bytes[3]])) / 127.0).max(-1.0),
                ];
                out.push(safe_norm_quat_glb(q).to_array());
            }
        }
        (COMP_UNSIGNED_BYTE, true) => {
            for i in 0..count {
                let bytes = elem_slice(i, 4)?;
                let q = [
                    f32::from(bytes[0]) / 255.0,
                    f32::from(bytes[1]) / 255.0,
                    f32::from(bytes[2]) / 255.0,
                    f32::from(bytes[3]) / 255.0,
                ];
                out.push(safe_norm_quat_glb(q).to_array());
            }
        }
        (COMP_SHORT, true) => {
            for i in 0..count {
                let bytes = elem_slice(i, 8)?;
                let c0 = i16::from_le_bytes([bytes[0], bytes[1]]);
                let c1 = i16::from_le_bytes([bytes[2], bytes[3]]);
                let c2 = i16::from_le_bytes([bytes[4], bytes[5]]);
                let c3 = i16::from_le_bytes([bytes[6], bytes[7]]);
                let q = [
                    (f32::from(c0) / 32_767.0).max(-1.0),
                    (f32::from(c1) / 32_767.0).max(-1.0),
                    (f32::from(c2) / 32_767.0).max(-1.0),
                    (f32::from(c3) / 32_767.0).max(-1.0),
                ];
                out.push(safe_norm_quat_glb(q).to_array());
            }
        }
        (COMP_UNSIGNED_SHORT, true) => {
            for i in 0..count {
                let bytes = elem_slice(i, 8)?;
                let c0 = u16::from_le_bytes([bytes[0], bytes[1]]);
                let c1 = u16::from_le_bytes([bytes[2], bytes[3]]);
                let c2 = u16::from_le_bytes([bytes[4], bytes[5]]);
                let c3 = u16::from_le_bytes([bytes[6], bytes[7]]);
                let q = [
                    f32::from(c0) / 65_535.0,
                    f32::from(c1) / 65_535.0,
                    f32::from(c2) / 65_535.0,
                    f32::from(c3) / 65_535.0,
                ];
                out.push(safe_norm_quat_glb(q).to_array());
            }
        }
        (other, norm) => {
            return Err(GlbError::UnsupportedFormat {
                detail: format!(
                    "unsupported animation rotation componentType {other} (normalized={norm})"
                ),
            });
        }
    }
    Ok(out)
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, GlbError> {
    let slice =
        bytes
            .get(offset..offset.saturating_add(4))
            .ok_or_else(|| GlbError::InvalidHeader {
                detail: format!("unexpected EOF reading u32 at offset {offset}"),
            })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn accessor_components(ty: &str) -> Result<u64, GlbError> {
    match ty {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT4" => Ok(16),
        other => Err(GlbError::UnsupportedFormat {
            detail: format!("unsupported glTF accessor type `{other}`"),
        }),
    }
}

fn component_byte_size(comp: u32) -> Result<u64, GlbError> {
    match comp {
        COMP_BYTE | COMP_UNSIGNED_BYTE => Ok(1),
        COMP_SHORT | COMP_UNSIGNED_SHORT => Ok(2),
        COMP_UNSIGNED_INT | COMP_FLOAT => Ok(4),
        other => Err(GlbError::UnsupportedFormat {
            detail: format!("unsupported glTF componentType {other}"),
        }),
    }
}

struct AccessorSlice<'a> {
    data: &'a [u8],
    stride: usize,
    count: u32,
    component_type: u32,
    normalized: bool,
}

fn resolve_accessor<'a>(
    root: &GltfRoot,
    bin: &'a [u8],
    accessor_idx: u32,
    expected_type: &str,
) -> Result<AccessorSlice<'a>, GlbError> {
    let idx = usize::try_from(accessor_idx).map_err(|_| GlbError::OutOfBounds {
        context: "accessor_index",
        requested: u64::from(accessor_idx),
        available: u64::try_from(root.accessors.len()).unwrap_or(0),
    })?;
    let acc = root.accessors.get(idx).ok_or(GlbError::OutOfBounds {
        context: "accessor_index",
        requested: u64::from(accessor_idx),
        available: u64::try_from(root.accessors.len()).unwrap_or(0),
    })?;
    if acc.accessor_type != expected_type {
        return Err(GlbError::UnsupportedFormat {
            detail: format!(
                "accessor {accessor_idx} expected `{expected_type}`, got `{}`",
                acc.accessor_type
            ),
        });
    }
    let bv_idx = acc.buffer_view.ok_or_else(|| GlbError::UnsupportedFormat {
        detail: format!("sparse/bufferless accessor {accessor_idx} is not supported"),
    })?;
    let bv_usize = usize::try_from(bv_idx).map_err(|_| GlbError::OutOfBounds {
        context: "buffer_view_index",
        requested: u64::from(bv_idx),
        available: u64::try_from(root.buffer_views.len()).unwrap_or(0),
    })?;
    let bv = root
        .buffer_views
        .get(bv_usize)
        .ok_or(GlbError::OutOfBounds {
            context: "buffer_view_index",
            requested: u64::from(bv_idx),
            available: u64::try_from(root.buffer_views.len()).unwrap_or(0),
        })?;
    if bv.buffer != 0 {
        return Err(GlbError::UnsupportedFormat {
            detail: "only embedded GLB BIN chunk (buffer 0) is supported".to_owned(),
        });
    }

    let comp_bytes = component_byte_size(acc.component_type)?;
    let num_comps = accessor_components(&acc.accessor_type)?;
    let elem_bytes = comp_bytes
        .checked_mul(num_comps)
        .ok_or(GlbError::OutOfBounds {
            context: "accessor_elem_bytes",
            requested: u64::MAX,
            available: u64::try_from(bin.len()).unwrap_or(0),
        })?;
    let stride_u64 = bv.byte_stride.unwrap_or(elem_bytes);
    if stride_u64 < elem_bytes {
        return Err(GlbError::InvalidChunk {
            detail: format!("bufferView {bv_idx} stride {stride_u64} < element size {elem_bytes}"),
        });
    }

    let bin_len = u64::try_from(bin.len()).unwrap_or(0);
    let bv_end = bv
        .byte_offset
        .checked_add(bv.byte_length)
        .ok_or(GlbError::OutOfBounds {
            context: "buffer_view_end",
            requested: u64::MAX,
            available: bin_len,
        })?;
    if bv_end > bin_len {
        return Err(GlbError::OutOfBounds {
            context: "buffer_view_end",
            requested: bv_end,
            available: bin_len,
        });
    }

    let start_u64 = bv
        .byte_offset
        .checked_add(acc.byte_offset)
        .ok_or(GlbError::OutOfBounds {
            context: "accessor_start",
            requested: u64::MAX,
            available: bin_len,
        })?;
    let span_u64 = if acc.count == 0 {
        0
    } else {
        u64::from(acc.count - 1)
            .checked_mul(stride_u64)
            .and_then(|s| s.checked_add(elem_bytes))
            .ok_or(GlbError::OutOfBounds {
                context: "accessor_span",
                requested: u64::MAX,
                available: bv_end,
            })?
    };
    let end_u64 = start_u64
        .checked_add(span_u64)
        .ok_or(GlbError::OutOfBounds {
            context: "accessor_end",
            requested: u64::MAX,
            available: bv_end,
        })?;
    if end_u64 > bv_end {
        return Err(GlbError::OutOfBounds {
            context: "accessor_end",
            requested: end_u64,
            available: bv_end,
        });
    }

    let start = usize::try_from(start_u64).map_err(|_| GlbError::OutOfBounds {
        context: "accessor_start_usize",
        requested: start_u64,
        available: bin_len,
    })?;
    let end = usize::try_from(end_u64).map_err(|_| GlbError::OutOfBounds {
        context: "accessor_end_usize",
        requested: end_u64,
        available: bin_len,
    })?;
    let stride = usize::try_from(stride_u64).map_err(|_| GlbError::OutOfBounds {
        context: "accessor_stride_usize",
        requested: stride_u64,
        available: bin_len,
    })?;

    Ok(AccessorSlice {
        data: &bin[start..end],
        stride,
        count: acc.count,
        component_type: acc.component_type,
        normalized: acc.normalized,
    })
}

fn read_f32_le(slice: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([slice[off], slice[off + 1], slice[off + 2], slice[off + 3]])
}

fn read_vec_f32<const N: usize>(slice: &AccessorSlice<'_>) -> Result<Vec<[f32; N]>, GlbError> {
    if slice.component_type != COMP_FLOAT {
        return Err(GlbError::UnsupportedFormat {
            detail: format!(
                "expected FLOAT componentType (5126), got {}",
                slice.component_type
            ),
        });
    }
    let count = usize::try_from(slice.count).unwrap_or(0);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * slice.stride;
        let mut arr = [0.0f32; N];
        for (c, dst) in arr.iter_mut().enumerate() {
            *dst = read_f32_le(slice.data, base + c * 4);
        }
        out.push(arr);
    }
    Ok(out)
}

fn read_scalars_f32(slice: &AccessorSlice<'_>) -> Result<Vec<f32>, GlbError> {
    Ok(read_vec_f32::<1>(slice)?
        .into_iter()
        .map(|v| v[0])
        .collect())
}

fn read_indices(slice: &AccessorSlice<'_>) -> Result<Vec<u32>, GlbError> {
    if slice.count > MAX_GLB_INDICES {
        return Err(GlbError::TooLarge {
            context: "indices",
            actual: u64::from(slice.count),
            limit: u64::from(MAX_GLB_INDICES),
        });
    }
    let count = usize::try_from(slice.count).unwrap_or(0);
    let mut out = Vec::with_capacity(count);
    match slice.component_type {
        COMP_UNSIGNED_BYTE => {
            for i in 0..count {
                out.push(u32::from(slice.data[i * slice.stride]));
            }
        }
        COMP_UNSIGNED_SHORT => {
            for i in 0..count {
                let b = i * slice.stride;
                out.push(u32::from(u16::from_le_bytes([
                    slice.data[b],
                    slice.data[b + 1],
                ])));
            }
        }
        COMP_UNSIGNED_INT => {
            for i in 0..count {
                let b = i * slice.stride;
                out.push(u32::from_le_bytes([
                    slice.data[b],
                    slice.data[b + 1],
                    slice.data[b + 2],
                    slice.data[b + 3],
                ]));
            }
        }
        other => {
            return Err(GlbError::UnsupportedFormat {
                detail: format!("unsupported index componentType {other}"),
            });
        }
    }
    Ok(out)
}

fn resolve_buffer_view<'a>(
    root: &GltfRoot,
    bin: &'a [u8],
    bv_idx: u32,
) -> Result<&'a [u8], GlbError> {
    let bv_usize = usize::try_from(bv_idx).map_err(|_| GlbError::OutOfBounds {
        context: "buffer_view_index",
        requested: u64::from(bv_idx),
        available: u64::try_from(root.buffer_views.len()).unwrap_or(0),
    })?;
    let bv = root
        .buffer_views
        .get(bv_usize)
        .ok_or(GlbError::OutOfBounds {
            context: "buffer_view_index",
            requested: u64::from(bv_idx),
            available: u64::try_from(root.buffer_views.len()).unwrap_or(0),
        })?;
    if bv.buffer != 0 {
        return Err(GlbError::UnsupportedFormat {
            detail: "only embedded GLB BIN chunk (buffer 0) is supported".to_owned(),
        });
    }
    let bin_len = u64::try_from(bin.len()).unwrap_or(0);
    let bv_end = bv
        .byte_offset
        .checked_add(bv.byte_length)
        .ok_or(GlbError::OutOfBounds {
            context: "buffer_view_end",
            requested: u64::MAX,
            available: bin_len,
        })?;
    if bv_end > bin_len {
        return Err(GlbError::OutOfBounds {
            context: "buffer_view_end",
            requested: bv_end,
            available: bin_len,
        });
    }
    let start = usize::try_from(bv.byte_offset).map_err(|_| GlbError::OutOfBounds {
        context: "buffer_view_start_usize",
        requested: bv.byte_offset,
        available: bin_len,
    })?;
    let end = usize::try_from(bv_end).map_err(|_| GlbError::OutOfBounds {
        context: "buffer_view_end_usize",
        requested: bv_end,
        available: bin_len,
    })?;
    Ok(&bin[start..end])
}

fn decode_embedded_png(name: String, raw_png: &[u8]) -> Result<GlbImageRgba8, GlbError> {
    let limits = png::Limits {
        bytes: usize::try_from(MAX_GLB_IMAGE_BYTES).unwrap_or(16 * 1024 * 1024),
    };
    let mut decoder = png::Decoder::new_with_limits(std::io::Cursor::new(raw_png), limits);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| GlbError::InvalidChunk {
        detail: format!("embedded PNG `{name}` header decode failed: {e}"),
    })?;
    let info = reader.info();
    let width = info.width;
    let height = info.height;
    if width == 0 || height == 0 {
        return Err(GlbError::InvalidChunk {
            detail: format!("embedded PNG `{name}` has zero dimensions ({width}x{height})"),
        });
    }
    if width > MAX_GLB_IMAGE_DIM || height > MAX_GLB_IMAGE_DIM {
        return Err(GlbError::TooLarge {
            context: "glb_image_dim",
            actual: u64::from(width.max(height)),
            limit: u64::from(MAX_GLB_IMAGE_DIM),
        });
    }
    let rgba_bytes_u64 = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .ok_or(GlbError::TooLarge {
            context: "glb_image_bytes",
            actual: u64::MAX,
            limit: MAX_GLB_IMAGE_BYTES,
        })?;
    if rgba_bytes_u64 > MAX_GLB_IMAGE_BYTES {
        return Err(GlbError::TooLarge {
            context: "glb_image_bytes",
            actual: rgba_bytes_u64,
            limit: MAX_GLB_IMAGE_BYTES,
        });
    }

    let raw_buf_len = reader.output_buffer_size().ok_or(GlbError::TooLarge {
        context: "glb_png_output_size",
        actual: u64::MAX,
        limit: MAX_GLB_IMAGE_BYTES,
    })?;
    if u64::try_from(raw_buf_len).unwrap_or(u64::MAX) > MAX_GLB_IMAGE_BYTES {
        return Err(GlbError::TooLarge {
            context: "glb_png_output_size",
            actual: u64::try_from(raw_buf_len).unwrap_or(u64::MAX),
            limit: MAX_GLB_IMAGE_BYTES,
        });
    }
    let mut raw = vec![0u8; raw_buf_len];
    let frame = reader
        .next_frame(&mut raw)
        .map_err(|e| GlbError::InvalidChunk {
            detail: format!("embedded PNG `{name}` pixel decode failed: {e}"),
        })?;
    if frame.width != width || frame.height != height {
        return Err(GlbError::InvalidChunk {
            detail: format!(
                "embedded PNG `{name}` frame dimensions {}x{} != header {width}x{height}",
                frame.width, frame.height
            ),
        });
    }
    let src = &raw[..frame.buffer_size()];
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height)).unwrap_or(0);
    let mut rgba8 = Vec::with_capacity(pixel_count.saturating_mul(4));
    match frame.color_type {
        png::ColorType::Rgba => {
            rgba8.extend_from_slice(src);
        }
        png::ColorType::Rgb => {
            for px in src.as_chunks::<3>().0 {
                rgba8.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
        png::ColorType::Grayscale => {
            for &g in src {
                rgba8.extend_from_slice(&[g, g, g, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for px in src.as_chunks::<2>().0 {
                rgba8.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
        }
        other => {
            return Err(GlbError::UnsupportedFormat {
                detail: format!("embedded PNG `{name}` unsupported color type {other:?}"),
            });
        }
    }
    if u64::try_from(rgba8.len()).ok() != Some(rgba_bytes_u64) {
        return Err(GlbError::InvalidChunk {
            detail: format!(
                "embedded PNG `{name}` decoded byte count {} != expected {rgba_bytes_u64}",
                rgba8.len()
            ),
        });
    }
    Ok(GlbImageRgba8 {
        name,
        width,
        height,
        rgba8,
    })
}

fn try_encode_rgba8_to_png(width: u32, height: u32, rgba8: &[u8]) -> Option<Vec<u8>> {
    if width == 0 || height == 0 || width > MAX_GLB_IMAGE_DIM || height > MAX_GLB_IMAGE_DIM {
        return None;
    }
    let expected = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))?;
    if u64::try_from(rgba8.len()).ok() != Some(expected) {
        return None;
    }
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().ok()?;
        writer.write_image_data(rgba8).ok()?;
    }
    Some(out)
}

fn fallback_tangent_for_normal(normal: [f32; 3]) -> [f32; 4] {
    let n = if normal.iter().all(|c| c.is_finite()) {
        let max_abs = normal[0].abs().max(normal[1].abs()).max(normal[2].abs());
        if max_abs > 0.0 {
            let inv = 1.0 / f64::from(max_abs);
            let dv = glam::DVec3::new(
                f64::from(normal[0]) * inv,
                f64::from(normal[1]) * inv,
                f64::from(normal[2]) * inv,
            );
            let len = dv.length();
            if len.is_finite() && len > 0.0 {
                (dv / len).as_vec3()
            } else {
                Vec3::Y
            }
        } else {
            Vec3::Y
        }
    } else {
        Vec3::Y
    };
    let ref_axis = if n.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let t = ref_axis.cross(n).normalize_or(Vec3::X);
    [t.x, t.y, t.z, 1.0]
}

/// Parses a glTF 2.0 `.glb` v2 binary buffer into meshes, PBR materials, skeleton, and animations.
pub fn parse_glb(bytes: &[u8]) -> Result<GlbAsset3d, GlbError> {
    let total_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if total_len > MAX_GLB_BYTES {
        return Err(GlbError::TooLarge {
            context: "glb_file",
            actual: total_len,
            limit: MAX_GLB_BYTES,
        });
    }
    if bytes.len() < 12 {
        return Err(GlbError::InvalidHeader {
            detail: format!("file too small ({} bytes < 12)", bytes.len()),
        });
    }
    let magic = read_u32_le(bytes, 0)?;
    if magic != GLB_MAGIC {
        return Err(GlbError::InvalidHeader {
            detail: format!("bad GLB magic {magic:#010x} (expected {GLB_MAGIC:#010x})"),
        });
    }
    let version = read_u32_le(bytes, 4)?;
    if version != GLB_VERSION {
        return Err(GlbError::InvalidHeader {
            detail: format!("unsupported GLB version {version} (expected {GLB_VERSION})"),
        });
    }
    let declared_len = u64::from(read_u32_le(bytes, 8)?);
    if declared_len < 12 || declared_len > total_len {
        return Err(GlbError::InvalidHeader {
            detail: format!("declared length {declared_len} invalid for {total_len}-byte buffer"),
        });
    }

    let mut cursor = 12usize;
    let mut json_bytes: Option<&[u8]> = None;
    let mut bin_bytes: &[u8] = &[];
    let declared_usize = usize::try_from(declared_len).map_err(|_| GlbError::TooLarge {
        context: "glb_declared_len",
        actual: declared_len,
        limit: MAX_GLB_BYTES,
    })?;

    while cursor < declared_usize {
        if cursor.saturating_add(8) > declared_usize {
            return Err(GlbError::InvalidChunk {
                detail: format!("truncated chunk header at byte {cursor}"),
            });
        }
        let chunk_len = u64::from(read_u32_le(bytes, cursor)?);
        let chunk_type = read_u32_le(bytes, cursor + 4)?;
        let data_start = cursor + 8;
        let data_end_u64 = u64::try_from(data_start)
            .unwrap_or(u64::MAX)
            .checked_add(chunk_len)
            .ok_or(GlbError::OutOfBounds {
                context: "chunk_end",
                requested: u64::MAX,
                available: declared_len,
            })?;
        if data_end_u64 > declared_len {
            return Err(GlbError::OutOfBounds {
                context: "chunk_end",
                requested: data_end_u64,
                available: declared_len,
            });
        }
        let data_end = usize::try_from(data_end_u64).map_err(|_| GlbError::OutOfBounds {
            context: "chunk_end_usize",
            requested: data_end_u64,
            available: declared_len,
        })?;
        let chunk_slice = &bytes[data_start..data_end];
        match chunk_type {
            CHUNK_JSON => {
                if chunk_len > MAX_GLB_JSON_BYTES {
                    return Err(GlbError::TooLarge {
                        context: "json_chunk",
                        actual: chunk_len,
                        limit: MAX_GLB_JSON_BYTES,
                    });
                }
                if json_bytes.is_none() {
                    json_bytes = Some(chunk_slice);
                }
            }
            CHUNK_BIN if bin_bytes.is_empty() => {
                bin_bytes = chunk_slice;
            }
            _ => {
                // Unknown glTF chunk types are skipped safely per glTF 2.0 spec §4.4.
            }
        }
        cursor = data_end;
    }

    let json_raw = json_bytes.ok_or_else(|| GlbError::InvalidChunk {
        detail: "missing mandatory JSON chunk".to_owned(),
    })?;
    let root: GltfRoot = serde_json::from_slice(json_raw).map_err(|e| GlbError::InvalidJson {
        detail: e.to_string(),
    })?;
    if !root.asset.version.starts_with("2.") {
        return Err(GlbError::UnsupportedFormat {
            detail: format!("unsupported glTF asset.version `{}`", root.asset.version),
        });
    }

    // Parse embedded PNG images (enforcing explicit count/dimension/byte policy caps)
    if u32::try_from(root.images.len()).unwrap_or(u32::MAX) > MAX_GLB_IMAGES {
        return Err(GlbError::TooLarge {
            context: "glb_images",
            actual: u64::try_from(root.images.len()).unwrap_or(u64::MAX),
            limit: u64::from(MAX_GLB_IMAGES),
        });
    }
    let mut images = Vec::with_capacity(root.images.len());
    let mut cumulative_image_bytes: u64 = 0;
    for (img_i, img) in root.images.iter().enumerate() {
        let img_name = img
            .name
            .clone()
            .unwrap_or_else(|| format!("glb_image_{img_i}"));
        let bv_idx = img.buffer_view.ok_or_else(|| GlbError::UnsupportedFormat {
            detail: format!(
                "image `{img_name}` uses external URI; only embedded bufferView PNGs are supported"
            ),
        })?;
        if let Some(mime) = &img.mime_type
            && mime != "image/png"
        {
            return Err(GlbError::UnsupportedFormat {
                detail: format!(
                    "image `{img_name}` mimeType `{mime}` unsupported (only image/png)"
                ),
            });
        }
        let raw_img = resolve_buffer_view(&root, bin_bytes, bv_idx)?;
        let decoded = decode_embedded_png(img_name, raw_img)?;
        cumulative_image_bytes = cumulative_image_bytes
            .saturating_add(u64::try_from(decoded.rgba8.len()).unwrap_or(u64::MAX));
        if cumulative_image_bytes > MAX_GLB_TOTAL_IMAGE_BYTES {
            return Err(GlbError::TooLarge {
                context: "glb_total_image_bytes",
                actual: cumulative_image_bytes,
                limit: MAX_GLB_TOTAL_IMAGE_BYTES,
            });
        }
        images.push(decoded);
    }

    let resolve_tex_image = |tex_idx: u32| -> Result<Option<u32>, GlbError> {
        let t_usize = usize::try_from(tex_idx).unwrap_or(usize::MAX);
        let tex = root.textures.get(t_usize).ok_or(GlbError::OutOfBounds {
            context: "texture_index",
            requested: u64::from(tex_idx),
            available: u64::try_from(root.textures.len()).unwrap_or(0),
        })?;
        if let Some(src) = tex.source
            && usize::try_from(src).unwrap_or(usize::MAX) >= images.len()
        {
            return Err(GlbError::OutOfBounds {
                context: "texture_source_image",
                requested: u64::from(src),
                available: u64::try_from(images.len()).unwrap_or(0),
            });
        }
        Ok(tex.source)
    };

    // Parse meshes & primitives (enforcing both per-primitive and cumulative asset budgets)
    let mut primitives = Vec::new();
    let mut cumulative_vertices: u64 = 0;
    let mut cumulative_indices: u64 = 0;
    let mut cumulative_morph_deltas: u64 = 0;
    let check_attr_vcount = |s_count: u32,
                             expected_count: u32,
                             context: &'static str|
     -> Result<(), GlbError> {
        if s_count > MAX_GLB_VERTICES {
            return Err(GlbError::TooLarge {
                context,
                actual: u64::from(s_count),
                limit: u64::from(MAX_GLB_VERTICES),
            });
        }
        if s_count != expected_count {
            return Err(GlbError::InvalidJson {
                detail: format!(
                    "primitive attribute `{context}` count {s_count} != POSITION count {expected_count}"
                ),
            });
        }
        Ok(())
    };
    for (mesh_i, mesh) in root.meshes.iter().enumerate() {
        let base_name = mesh
            .name
            .clone()
            .unwrap_or_else(|| format!("glb_mesh_{mesh_i}"));
        for (prim_i, prim) in mesh.primitives.iter().enumerate() {
            let next_prim_count = u64::try_from(primitives.len())
                .unwrap_or(u64::MAX)
                .saturating_add(1);
            if next_prim_count > u64::from(MAX_GLB_PRIMITIVES) {
                return Err(GlbError::TooLarge {
                    context: "primitives",
                    actual: next_prim_count,
                    limit: u64::from(MAX_GLB_PRIMITIVES),
                });
            }
            if let Some(mode) = prim.mode
                && mode != 4
            {
                return Err(GlbError::UnsupportedFormat {
                    detail: format!(
                        "primitive `{base_name}[{prim_i}]` mode {mode} != TRIANGLES(4)"
                    ),
                });
            }
            let pos_idx =
                *prim
                    .attributes
                    .get("POSITION")
                    .ok_or_else(|| GlbError::InvalidJson {
                        detail: format!("primitive `{base_name}[{prim_i}]` missing POSITION"),
                    })?;
            let pos_slice = resolve_accessor(&root, bin_bytes, pos_idx, "VEC3")?;
            if pos_slice.count > MAX_GLB_VERTICES {
                return Err(GlbError::TooLarge {
                    context: "vertices",
                    actual: u64::from(pos_slice.count),
                    limit: u64::from(MAX_GLB_VERTICES),
                });
            }
            cumulative_vertices = cumulative_vertices.saturating_add(u64::from(pos_slice.count));
            if cumulative_vertices > u64::from(MAX_GLB_TOTAL_VERTICES) {
                return Err(GlbError::TooLarge {
                    context: "total_vertices",
                    actual: cumulative_vertices,
                    limit: u64::from(MAX_GLB_TOTAL_VERTICES),
                });
            }
            let positions = read_vec_f32::<3>(&pos_slice)?;
            let vcount = positions.len();

            let normals = if let Some(&n_idx) = prim.attributes.get("NORMAL") {
                let s = resolve_accessor(&root, bin_bytes, n_idx, "VEC3")?;
                check_attr_vcount(s.count, pos_slice.count, "normals")?;
                read_vec_f32::<3>(&s)?
            } else {
                vec![[0.0, 1.0, 0.0]; vcount]
            };

            let uvs = if let Some(&uv_idx) = prim.attributes.get("TEXCOORD_0") {
                let s = resolve_accessor(&root, bin_bytes, uv_idx, "VEC2")?;
                check_attr_vcount(s.count, pos_slice.count, "texcoords")?;
                match (s.component_type, s.normalized) {
                    (COMP_FLOAT, false) => read_vec_f32::<2>(&s)?,
                    (COMP_UNSIGNED_BYTE, true) => {
                        let mut out = Vec::with_capacity(vcount);
                        for i in 0..usize::try_from(s.count).unwrap_or(0) {
                            let b = i * s.stride;
                            out.push([
                                f32::from(s.data[b]) / 255.0,
                                f32::from(s.data[b + 1]) / 255.0,
                            ]);
                        }
                        out
                    }
                    (COMP_UNSIGNED_SHORT, true) => {
                        let mut out = Vec::with_capacity(vcount);
                        for i in 0..usize::try_from(s.count).unwrap_or(0) {
                            let b = i * s.stride;
                            let u0 = u16::from_le_bytes([s.data[b], s.data[b + 1]]);
                            let v0 = u16::from_le_bytes([s.data[b + 2], s.data[b + 3]]);
                            out.push([f32::from(u0) / 65_535.0, f32::from(v0) / 65_535.0]);
                        }
                        out
                    }
                    (other, norm) => {
                        return Err(GlbError::UnsupportedFormat {
                            detail: format!(
                                "unsupported TEXCOORD_0 componentType {other} (normalized={norm})"
                            ),
                        });
                    }
                }
            } else {
                vec![[0.0, 0.0]; vcount]
            };

            let tangents = if let Some(&t_idx) = prim.attributes.get("TANGENT") {
                let s = resolve_accessor(&root, bin_bytes, t_idx, "VEC4")?;
                check_attr_vcount(s.count, pos_slice.count, "tangents")?;
                read_vec_f32::<4>(&s)?
            } else {
                normals
                    .iter()
                    .map(|&n| fallback_tangent_for_normal(n))
                    .collect()
            };

            let weights: Vec<[u8; 4]> = if let Some(&w_idx) = prim.attributes.get("WEIGHTS_0") {
                let s = resolve_accessor(&root, bin_bytes, w_idx, "VEC4")?;
                check_attr_vcount(s.count, pos_slice.count, "weights")?;
                let mut out = Vec::with_capacity(vcount);
                match (s.component_type, s.normalized) {
                    (COMP_FLOAT, false) => {
                        for w in read_vec_f32::<4>(&s)? {
                            out.push(pack_joint_weights(w));
                        }
                    }
                    (COMP_UNSIGNED_BYTE, true) => {
                        for i in 0..usize::try_from(s.count).unwrap_or(0) {
                            let b = i * s.stride;
                            out.push(pack_joint_weights([
                                f32::from(s.data[b]) / 255.0,
                                f32::from(s.data[b + 1]) / 255.0,
                                f32::from(s.data[b + 2]) / 255.0,
                                f32::from(s.data[b + 3]) / 255.0,
                            ]));
                        }
                    }
                    (COMP_UNSIGNED_SHORT, true) => {
                        for i in 0..usize::try_from(s.count).unwrap_or(0) {
                            let b = i * s.stride;
                            let w0 = u16::from_le_bytes([s.data[b], s.data[b + 1]]);
                            let w1 = u16::from_le_bytes([s.data[b + 2], s.data[b + 3]]);
                            let w2 = u16::from_le_bytes([s.data[b + 4], s.data[b + 5]]);
                            let w3 = u16::from_le_bytes([s.data[b + 6], s.data[b + 7]]);
                            out.push(pack_joint_weights([
                                f32::from(w0) / 65_535.0,
                                f32::from(w1) / 65_535.0,
                                f32::from(w2) / 65_535.0,
                                f32::from(w3) / 65_535.0,
                            ]));
                        }
                    }
                    (other, norm) => {
                        return Err(GlbError::UnsupportedFormat {
                            detail: format!(
                                "unsupported WEIGHTS_0 componentType {other} (normalized={norm})"
                            ),
                        });
                    }
                }
                out
            } else {
                vec![[255, 0, 0, 0]; vcount]
            };

            let mesh_i_u32 = u32::try_from(mesh_i).unwrap_or(u32::MAX);
            let active_skin_joint_count: Option<u32> = if root.skins.is_empty() {
                None
            } else {
                let skin_idx = root
                    .nodes
                    .iter()
                    .find_map(|n| (n.mesh == Some(mesh_i_u32)).then_some(n.skin).flatten())
                    .unwrap_or(0);
                let skin = root
                    .skins
                    .get(usize::try_from(skin_idx).unwrap_or(usize::MAX))
                    .ok_or(GlbError::OutOfBounds {
                        context: "node_skin_index",
                        requested: u64::from(skin_idx),
                        available: u64::try_from(root.skins.len()).unwrap_or(0),
                    })?;
                Some(u32::try_from(skin.joints.len()).unwrap_or(0))
            };

            let joints_packed: Vec<u32> = if let Some(&j_idx) = prim.attributes.get("JOINTS_0") {
                let s = resolve_accessor(&root, bin_bytes, j_idx, "VEC4")?;
                check_attr_vcount(s.count, pos_slice.count, "joints")?;
                let mut out = Vec::with_capacity(vcount);
                let max_j = MAX_JOINTS_3D - 1;
                for i in 0..usize::try_from(s.count).unwrap_or(0) {
                    let b = i * s.stride;
                    let mut j = match s.component_type {
                        COMP_UNSIGNED_BYTE => [
                            u32::from(s.data[b]),
                            u32::from(s.data[b + 1]),
                            u32::from(s.data[b + 2]),
                            u32::from(s.data[b + 3]),
                        ],
                        COMP_UNSIGNED_SHORT => [
                            u32::from(u16::from_le_bytes([s.data[b], s.data[b + 1]])),
                            u32::from(u16::from_le_bytes([s.data[b + 2], s.data[b + 3]])),
                            u32::from(u16::from_le_bytes([s.data[b + 4], s.data[b + 5]])),
                            u32::from(u16::from_le_bytes([s.data[b + 6], s.data[b + 7]])),
                        ],
                        other => {
                            return Err(GlbError::UnsupportedFormat {
                                detail: format!("unsupported JOINTS_0 componentType {other}"),
                            });
                        }
                    };
                    let vw = weights.get(i).copied().unwrap_or([255, 0, 0, 0]);
                    for k in 0..4 {
                        if vw[k] == 0 {
                            if j[k] > max_j
                                || active_skin_joint_count.is_some_and(|avail| j[k] >= avail)
                            {
                                j[k] = 0;
                            }
                        } else if let Some(avail) = active_skin_joint_count
                            && j[k] >= avail
                        {
                            return Err(GlbError::OutOfBounds {
                                context: "skin_joint_index",
                                requested: u64::from(j[k]),
                                available: u64::from(avail),
                            });
                        }
                    }
                    let clamp_u8 = |v: u32| u8::try_from(v.min(max_j)).unwrap_or(0);
                    out.push(pack_joint_indices(
                        clamp_u8(j[0]),
                        clamp_u8(j[1]),
                        clamp_u8(j[2]),
                        clamp_u8(j[3]),
                    ));
                }
                out
            } else {
                vec![0u32; vcount]
            };

            let mut vertices = Vec::with_capacity(vcount);
            for (i, &position) in positions.iter().enumerate() {
                vertices.push(Vertex3d {
                    position,
                    normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                    tangent: tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]),
                    joints_packed: joints_packed.get(i).copied().unwrap_or(0),
                    weights: weights.get(i).copied().unwrap_or([255, 0, 0, 0]),
                });
            }

            let indices = if let Some(idx_acc) = prim.indices {
                let s = resolve_accessor(&root, bin_bytes, idx_acc, "SCALAR")?;
                cumulative_indices = cumulative_indices.saturating_add(u64::from(s.count));
                if cumulative_indices > u64::from(MAX_GLB_TOTAL_INDICES) {
                    return Err(GlbError::TooLarge {
                        context: "total_indices",
                        actual: cumulative_indices,
                        limit: u64::from(MAX_GLB_TOTAL_INDICES),
                    });
                }
                let parsed = read_indices(&s)?;
                let vcount_u32 = u32::try_from(vcount).unwrap_or(u32::MAX);
                if let Some(&bad) = parsed.iter().find(|&&i| i >= vcount_u32) {
                    return Err(GlbError::OutOfBounds {
                        context: "primitive_index",
                        requested: u64::from(bad),
                        available: u64::from(vcount_u32),
                    });
                }
                parsed
            } else {
                cumulative_indices =
                    cumulative_indices.saturating_add(u64::try_from(vcount).unwrap_or(u64::MAX));
                if cumulative_indices > u64::from(MAX_GLB_TOTAL_INDICES) {
                    return Err(GlbError::TooLarge {
                        context: "total_indices",
                        actual: cumulative_indices,
                        limit: u64::from(MAX_GLB_TOTAL_INDICES),
                    });
                }
                (0..u32::try_from(vcount).unwrap_or(0)).collect()
            };

            let clean_non_neg =
                |v: f32, default: f32| -> f32 { if v.is_finite() { v.max(0.0) } else { default } };
            let clean_unit = |v: f32, default: f32| -> f32 {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    default
                }
            };

            let resolved_gm = match prim.material {
                Some(mat_idx) => {
                    let m_usize = usize::try_from(mat_idx).unwrap_or(usize::MAX);
                    let gm = root.materials.get(m_usize).ok_or(GlbError::OutOfBounds {
                        context: "material_index",
                        requested: u64::from(mat_idx),
                        available: u64::try_from(root.materials.len()).unwrap_or(0),
                    })?;
                    Some(gm)
                }
                None => None,
            };

            let (material, textures, double_sided) = if let Some(gm) = resolved_gm {
                let pbr = gm.pbr_metallic_roughness.as_ref();
                let base_rgba = pbr
                    .and_then(|p| p.base_color_factor)
                    .unwrap_or([0.8, 0.8, 0.8, 1.0]);
                let base = [
                    clean_non_neg(base_rgba[0], 0.8),
                    clean_non_neg(base_rgba[1], 0.8),
                    clean_non_neg(base_rgba[2], 0.8),
                ];
                let metallic = clean_unit(pbr.and_then(|p| p.metallic_factor).unwrap_or(0.0), 0.0);
                let roughness =
                    clean_unit(pbr.and_then(|p| p.roughness_factor).unwrap_or(0.5), 0.5);
                let mut mat = Material3d::pbr(base, metallic, roughness);
                mat.opacity = clean_unit(base_rgba[3], 1.0);
                mat.alpha_mode = match gm.alpha_mode.as_deref() {
                    None | Some("OPAQUE") => AlphaMode3d::Opaque,
                    Some("MASK") => AlphaMode3d::Mask {
                        cutoff: clean_unit(gm.alpha_cutoff.unwrap_or(0.5), 0.5),
                    },
                    Some("BLEND") => AlphaMode3d::Blend,
                    Some(other) => {
                        return Err(GlbError::UnsupportedFormat {
                            detail: format!("unsupported glTF alphaMode `{other}`"),
                        });
                    }
                };
                if let Some(em) = gm.emissive_factor {
                    mat.emissive_or_rim = [
                        clean_non_neg(em[0], 0.0),
                        clean_non_neg(em[1], 0.0),
                        clean_non_neg(em[2], 0.0),
                    ];
                }
                let base_color_image = match pbr.and_then(|p| p.base_color_texture.as_ref()) {
                    Some(info) => resolve_tex_image(info.index)?,
                    None => None,
                };
                let metallic_roughness_image =
                    match pbr.and_then(|p| p.metallic_roughness_texture.as_ref()) {
                        Some(info) => resolve_tex_image(info.index)?,
                        None => None,
                    };
                let normal_image = match gm.normal_texture.as_ref() {
                    Some(info) => {
                        if let Some(scale) = info.scale {
                            mat.normal_strength = if scale.is_finite() {
                                scale.clamp(0.0, 16.0)
                            } else {
                                1.0
                            };
                        } else {
                            mat.normal_strength = 1.0;
                        }
                        resolve_tex_image(info.index)?
                    }
                    None => None,
                };
                let occlusion_image = match gm.occlusion_texture.as_ref() {
                    Some(info) => resolve_tex_image(info.index)?,
                    None => None,
                };
                let emissive_image = match gm.emissive_texture.as_ref() {
                    Some(info) => resolve_tex_image(info.index)?,
                    None => None,
                };
                if metallic_roughness_image.is_some() || occlusion_image.is_some() {
                    mat.use_orm_maps = true;
                }
                if gm
                    .extensions
                    .as_ref()
                    .and_then(|ext| ext.khr_materials_unlit)
                    .is_some()
                {
                    mat.style = ShadingStyle3d::Unlit;
                }
                let uv_xf = pbr
                    .and_then(|p| p.base_color_texture.as_ref())
                    .and_then(|t| t.extensions.as_ref())
                    .and_then(|e| e.khr_texture_transform)
                    .or_else(|| {
                        gm.emissive_texture
                            .as_ref()
                            .and_then(|t| t.extensions.as_ref())
                            .and_then(|e| e.khr_texture_transform)
                    })
                    .or_else(|| {
                        gm.normal_texture
                            .as_ref()
                            .and_then(|t| t.extensions.as_ref())
                            .and_then(|e| e.khr_texture_transform)
                    })
                    .or_else(|| {
                        pbr.and_then(|p| p.metallic_roughness_texture.as_ref())
                            .and_then(|t| t.extensions.as_ref())
                            .and_then(|e| e.khr_texture_transform)
                    })
                    .or_else(|| {
                        gm.occlusion_texture
                            .as_ref()
                            .and_then(|t| t.extensions.as_ref())
                            .and_then(|e| e.khr_texture_transform)
                    });
                if let Some(xf) = uv_xf {
                    let raw_off = xf.offset.unwrap_or([0.0, 0.0]);
                    let clean_off = [
                        if raw_off[0].is_finite() {
                            raw_off[0]
                        } else {
                            0.0
                        },
                        if raw_off[1].is_finite() {
                            raw_off[1]
                        } else {
                            0.0
                        },
                    ];
                    let raw_sc = xf.scale.unwrap_or([1.0, 1.0]);
                    let clean_sc = [
                        if raw_sc[0].is_finite() {
                            raw_sc[0]
                        } else {
                            1.0
                        },
                        if raw_sc[1].is_finite() {
                            raw_sc[1]
                        } else {
                            1.0
                        },
                    ];
                    mat.uv_offset = clean_off;
                    if (clean_sc[0] - 1.0).abs() > 1e-6 || (clean_sc[1] - 1.0).abs() > 1e-6 {
                        mat.uv_scale = clean_sc[0].abs().max(0.01);
                        mat.uv_scale_xy = Some(clean_sc);
                    }
                }
                let ds = gm.double_sided.unwrap_or(false);
                mat.double_sided = ds;
                (
                    mat,
                    GlbMaterialTextures3d {
                        base_color_image,
                        normal_image,
                        metallic_roughness_image,
                        occlusion_image,
                        emissive_image,
                    },
                    ds,
                )
            } else {
                (
                    Material3d::pbr([0.8, 0.8, 0.8], 0.0, 0.5),
                    GlbMaterialTextures3d::default(),
                    false,
                )
            };

            // Parse optional glTF 2.0 morph targets (POSITION / NORMAL / TANGENT deltas).
            if u32::try_from(prim.targets.len()).unwrap_or(u32::MAX) > MAX_MORPH_TARGETS_3D {
                return Err(GlbError::TooLarge {
                    context: "morph_targets",
                    actual: u64::try_from(prim.targets.len()).unwrap_or(u64::MAX),
                    limit: u64::from(MAX_MORPH_TARGETS_3D),
                });
            }
            let target_names = mesh
                .extras
                .as_ref()
                .map(|ex| ex.target_names.as_slice())
                .unwrap_or(&[]);
            let mut morph_targets = Vec::with_capacity(prim.targets.len());
            for (t_i, target_map) in prim.targets.iter().enumerate() {
                let target_name = target_names
                    .get(t_i)
                    .cloned()
                    .unwrap_or_else(|| format!("target_{t_i}"));
                let position_deltas = if let Some(&acc_idx) = target_map.get("POSITION") {
                    let s = resolve_accessor(&root, bin_bytes, acc_idx, "VEC3")?;
                    if usize::try_from(s.count).ok() != Some(vcount) {
                        return Err(GlbError::InvalidJson {
                            detail: format!(
                                "morph target {t_i} POSITION delta count {} != vertex count {vcount}",
                                s.count
                            ),
                        });
                    }
                    cumulative_morph_deltas =
                        cumulative_morph_deltas.saturating_add(u64::from(s.count));
                    if cumulative_morph_deltas > MAX_GLB_TOTAL_MORPH_DELTAS {
                        return Err(GlbError::TooLarge {
                            context: "total_morph_deltas",
                            actual: cumulative_morph_deltas,
                            limit: MAX_GLB_TOTAL_MORPH_DELTAS,
                        });
                    }
                    read_vec_f32::<3>(&s)?
                } else {
                    Vec::new()
                };
                let normal_deltas = if let Some(&acc_idx) = target_map.get("NORMAL") {
                    let s = resolve_accessor(&root, bin_bytes, acc_idx, "VEC3")?;
                    if usize::try_from(s.count).ok() != Some(vcount) {
                        return Err(GlbError::InvalidJson {
                            detail: format!(
                                "morph target {t_i} NORMAL delta count {} != vertex count {vcount}",
                                s.count
                            ),
                        });
                    }
                    cumulative_morph_deltas =
                        cumulative_morph_deltas.saturating_add(u64::from(s.count));
                    if cumulative_morph_deltas > MAX_GLB_TOTAL_MORPH_DELTAS {
                        return Err(GlbError::TooLarge {
                            context: "total_morph_deltas",
                            actual: cumulative_morph_deltas,
                            limit: MAX_GLB_TOTAL_MORPH_DELTAS,
                        });
                    }
                    read_vec_f32::<3>(&s)?
                } else {
                    Vec::new()
                };
                let tangent_deltas = if let Some(&acc_idx) = target_map.get("TANGENT") {
                    let s = resolve_accessor(&root, bin_bytes, acc_idx, "VEC3")?;
                    if usize::try_from(s.count).ok() != Some(vcount) {
                        return Err(GlbError::InvalidJson {
                            detail: format!(
                                "morph target {t_i} TANGENT delta count {} != vertex count {vcount}",
                                s.count
                            ),
                        });
                    }
                    cumulative_morph_deltas =
                        cumulative_morph_deltas.saturating_add(u64::from(s.count));
                    if cumulative_morph_deltas > MAX_GLB_TOTAL_MORPH_DELTAS {
                        return Err(GlbError::TooLarge {
                            context: "total_morph_deltas",
                            actual: cumulative_morph_deltas,
                            limit: MAX_GLB_TOTAL_MORPH_DELTAS,
                        });
                    }
                    read_vec_f32::<3>(&s)?
                } else {
                    Vec::new()
                };
                morph_targets.push(MorphTarget3d {
                    name: target_name,
                    position_deltas,
                    normal_deltas,
                    tangent_deltas,
                });
            }
            let mut morph_weights = mesh.weights.clone();
            if !morph_targets.is_empty() {
                morph_weights.resize(morph_targets.len(), 0.0);
            } else {
                morph_weights.clear();
            }

            primitives.push(GlbPrimitive3d {
                name: format!("{base_name}_{prim_i}"),
                mesh_index: u32::try_from(mesh_i).unwrap_or(0),
                mesh: MeshData3d { vertices, indices },
                material,
                textures,
                double_sided,
                morph_targets,
                morph_weights,
            });
        }
    }
    for p in &primitives {
        if !p.mesh.indices.len().is_multiple_of(3) {
            return Err(GlbError::InvalidJson {
                detail: format!(
                    "TRIANGLES primitive `{}` index count {} is not a multiple of 3",
                    p.name,
                    p.mesh.indices.len()
                ),
            });
        }
    }

    // Parse glTF 2.0 scene-graph nodes & active scene root list (enforcing explicit node cap).
    if u32::try_from(root.nodes.len()).unwrap_or(u32::MAX) > MAX_GLB_NODES {
        return Err(GlbError::TooLarge {
            context: "glb_nodes",
            actual: u64::try_from(root.nodes.len()).unwrap_or(u64::MAX),
            limit: u64::from(MAX_GLB_NODES),
        });
    }
    let mesh_count_u32 = u32::try_from(root.meshes.len()).unwrap_or(0);
    let skin_count_u32 = u32::try_from(root.skins.len()).unwrap_or(0);
    let node_count_u32 = u32::try_from(root.nodes.len()).unwrap_or(0);
    let mut has_parent = vec![false; root.nodes.len()];
    let mut parsed_nodes = Vec::with_capacity(root.nodes.len());
    for (n_i, node) in root.nodes.iter().enumerate() {
        if let Some(m_idx) = node.mesh
            && m_idx >= mesh_count_u32
        {
            return Err(GlbError::OutOfBounds {
                context: "node_mesh_index",
                requested: u64::from(m_idx),
                available: u64::from(mesh_count_u32),
            });
        }
        if let Some(s_idx) = node.skin
            && s_idx >= skin_count_u32
        {
            return Err(GlbError::OutOfBounds {
                context: "node_skin_index",
                requested: u64::from(s_idx),
                available: u64::from(skin_count_u32),
            });
        }
        for &c_idx in &node.children {
            if c_idx >= node_count_u32 {
                return Err(GlbError::OutOfBounds {
                    context: "node_child_index",
                    requested: u64::from(c_idx),
                    available: u64::from(node_count_u32),
                });
            }
            if let Ok(c_u) = usize::try_from(c_idx) {
                has_parent[c_u] = true;
            }
        }
        parsed_nodes.push(GlbNode3d {
            name: node.name.clone().unwrap_or_else(|| format!("node_{n_i}")),
            children: node.children.clone(),
            mesh_index: node.mesh,
            skin_index: node.skin,
            local_matrix: node.local_mat4().to_cols_array_2d(),
        });
    }
    let scene_roots = if !root.scenes.is_empty() {
        let active_scene_idx = root.scene.unwrap_or(0);
        let active_scene = root
            .scenes
            .get(usize::try_from(active_scene_idx).unwrap_or(usize::MAX))
            .ok_or(GlbError::OutOfBounds {
                context: "scene_index",
                requested: u64::from(active_scene_idx),
                available: u64::try_from(root.scenes.len()).unwrap_or(0),
            })?;
        for &r_idx in &active_scene.nodes {
            if r_idx >= node_count_u32 {
                return Err(GlbError::OutOfBounds {
                    context: "scene_root_node",
                    requested: u64::from(r_idx),
                    available: u64::from(node_count_u32),
                });
            }
        }
        active_scene.nodes.clone()
    } else {
        has_parent
            .iter()
            .enumerate()
            .filter(|&(_, &is_child)| !is_child)
            .map(|(i, _)| u32::try_from(i).unwrap_or(0))
            .collect()
    };

    // Parse optional first skeleton + node -> joint mapping
    let mut node_to_joint = std::collections::BTreeMap::<u32, u32>::new();
    let skeleton = if let Some(skin) = root.skins.first() {
        if u32::try_from(skin.joints.len()).unwrap_or(u32::MAX) > MAX_JOINTS_3D {
            return Err(GlbError::TooLarge {
                context: "skin_joints",
                actual: u64::try_from(skin.joints.len()).unwrap_or(u64::MAX),
                limit: u64::from(MAX_JOINTS_3D),
            });
        }
        for (j_i, &node_id) in skin.joints.iter().enumerate() {
            node_to_joint.insert(node_id, u32::try_from(j_i).unwrap_or(0));
        }

        // Build parent map from node.children
        let mut node_parent = std::collections::BTreeMap::<u32, u32>::new();
        for (p_i, node) in root.nodes.iter().enumerate() {
            let p_u32 = u32::try_from(p_i).unwrap_or(0);
            for &child in &node.children {
                node_parent.insert(child, p_u32);
            }
        }

        let ibms: Vec<[[f32; 4]; 4]> = if let Some(ibm_acc) = skin.inverse_bind_matrices {
            let s = resolve_accessor(&root, bin_bytes, ibm_acc, "MAT4")?;
            if s.count > MAX_JOINTS_3D {
                return Err(GlbError::TooLarge {
                    context: "skin_ibms",
                    actual: u64::from(s.count),
                    limit: u64::from(MAX_JOINTS_3D),
                });
            }
            if usize::try_from(s.count).unwrap_or(0) < skin.joints.len() {
                return Err(GlbError::InvalidJson {
                    detail: format!(
                        "skin inverseBindMatrices count {} is less than joints count {}",
                        s.count,
                        skin.joints.len()
                    ),
                });
            }
            read_vec_f32::<16>(&s)?
                .into_iter()
                .map(|m| Mat4::from_cols_array(&m).to_cols_array_2d())
                .collect()
        } else {
            vec![Mat4::IDENTITY.to_cols_array_2d(); skin.joints.len()]
        };

        let mut joints = Vec::with_capacity(skin.joints.len());
        for (j_i, &node_id) in skin.joints.iter().enumerate() {
            let node_usize = usize::try_from(node_id).unwrap_or(usize::MAX);
            let node = root.nodes.get(node_usize).ok_or(GlbError::OutOfBounds {
                context: "skin_joint_node",
                requested: u64::from(node_id),
                available: u64::try_from(root.nodes.len()).unwrap_or(0),
            })?;
            let parent_joint = node_parent
                .get(&node_id)
                .and_then(|p_node| node_to_joint.get(p_node).copied());
            let rest_local = if node.matrix.is_some()
                && node.translation.is_none()
                && node.rotation.is_none()
                && node.scale.is_none()
            {
                let (scale, rotation, translation) = decompose_world_trs_safe(node.local_mat4());
                JointTransform3d {
                    translation,
                    rotation,
                    scale,
                }
            } else {
                let raw_t = node.translation.unwrap_or([0.0, 0.0, 0.0]);
                let raw_r = node.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]);
                let raw_s = node.scale.unwrap_or([1.0, 1.0, 1.0]);
                JointTransform3d {
                    translation: [
                        if raw_t[0].is_finite() { raw_t[0] } else { 0.0 },
                        if raw_t[1].is_finite() { raw_t[1] } else { 0.0 },
                        if raw_t[2].is_finite() { raw_t[2] } else { 0.0 },
                    ],
                    rotation: safe_norm_quat_glb(raw_r).to_array(),
                    scale: [
                        if raw_s[0].is_finite() { raw_s[0] } else { 1.0 },
                        if raw_s[1].is_finite() { raw_s[1] } else { 1.0 },
                        if raw_s[2].is_finite() { raw_s[2] } else { 1.0 },
                    ],
                }
            };
            joints.push(Joint3d {
                name: node.name.clone().unwrap_or_else(|| format!("joint_{j_i}")),
                parent: parent_joint,
                rest_local,
                inverse_bind_matrix: ibms
                    .get(j_i)
                    .copied()
                    .unwrap_or_else(|| Mat4::IDENTITY.to_cols_array_2d()),
            });
        }
        Some(Skeleton3d { joints })
    } else {
        None
    };

    // Parse animations referencing mapped skeleton joints
    let anim_count_u64 = u64::try_from(root.animations.len()).unwrap_or(u64::MAX);
    if anim_count_u64 > u64::from(MAX_GLB_ANIMATIONS) {
        return Err(GlbError::TooLarge {
            context: "glb_animations",
            actual: anim_count_u64,
            limit: u64::from(MAX_GLB_ANIMATIONS),
        });
    }
    let mut cumulative_anim_keyframes: u64 = 0;
    let mut animations = Vec::new();
    for (anim_i, anim) in root.animations.iter().enumerate() {
        let ch_count_u64 = u64::try_from(anim.channels.len()).unwrap_or(u64::MAX);
        if ch_count_u64 > u64::from(MAX_GLB_ANIM_CHANNELS) {
            return Err(GlbError::TooLarge {
                context: "animation_channels",
                actual: ch_count_u64,
                limit: u64::from(MAX_GLB_ANIM_CHANNELS),
            });
        }
        let mut by_joint = std::collections::BTreeMap::<u32, JointChannel3d>::new();
        let mut duration = 0.0f32;
        for ch in &anim.channels {
            let Some(node_id) = ch.target.node else {
                continue;
            };
            let Some(&joint_index) = node_to_joint.get(&node_id) else {
                continue;
            };
            let sampler_usize = usize::try_from(ch.sampler).unwrap_or(usize::MAX);
            let sampler = anim
                .samplers
                .get(sampler_usize)
                .ok_or(GlbError::OutOfBounds {
                    context: "animation_sampler",
                    requested: u64::from(ch.sampler),
                    available: u64::try_from(anim.samplers.len()).unwrap_or(0),
                })?;
            let times_slice = resolve_accessor(&root, bin_bytes, sampler.input, "SCALAR")?;
            if times_slice.count > MAX_GLB_ANIM_KEYFRAMES {
                return Err(GlbError::TooLarge {
                    context: "animation_keyframes",
                    actual: u64::from(times_slice.count),
                    limit: u64::from(MAX_GLB_ANIM_KEYFRAMES),
                });
            }
            cumulative_anim_keyframes =
                cumulative_anim_keyframes.saturating_add(u64::from(times_slice.count));
            if cumulative_anim_keyframes > MAX_GLB_TOTAL_ANIM_KEYFRAMES {
                return Err(GlbError::TooLarge {
                    context: "total_animation_keyframes",
                    actual: cumulative_anim_keyframes,
                    limit: MAX_GLB_TOTAL_ANIM_KEYFRAMES,
                });
            }
            let times = read_scalars_f32(&times_slice)?;
            for &ts in &times {
                if ts.is_finite() && ts > duration {
                    duration = ts;
                }
            }
            let (interp, is_cubicspline) = match sampler.interpolation.as_deref() {
                None | Some("LINEAR") => (crate::skinning::TrackInterpolation3d::Linear, false),
                Some("STEP") => (crate::skinning::TrackInterpolation3d::Step, false),
                Some("CUBICSPLINE") => (crate::skinning::TrackInterpolation3d::Linear, true),
                Some(other) => {
                    return Err(GlbError::UnsupportedFormat {
                        detail: format!("unsupported animation interpolation `{other}`"),
                    });
                }
            };
            let max_out_count = if is_cubicspline {
                MAX_GLB_ANIM_KEYFRAMES.saturating_mul(3)
            } else {
                MAX_GLB_ANIM_KEYFRAMES
            };
            let expected_out_len = if is_cubicspline {
                times.len().saturating_mul(3)
            } else {
                times.len()
            };
            let entry = by_joint
                .entry(joint_index)
                .or_insert_with(|| JointChannel3d {
                    joint_index,
                    ..JointChannel3d::default()
                });
            match ch.target.path.as_str() {
                "translation" => {
                    let s = resolve_accessor(&root, bin_bytes, sampler.output, "VEC3")?;
                    if s.count > max_out_count {
                        return Err(GlbError::TooLarge {
                            context: "animation_keyframes",
                            actual: u64::from(s.count),
                            limit: u64::from(max_out_count),
                        });
                    }
                    let vals = read_vec_f32::<3>(&s)?;
                    if vals.len() != expected_out_len {
                        return Err(GlbError::InvalidJson {
                            detail: format!(
                                "animation translation output count {} != expected {}",
                                vals.len(),
                                expected_out_len
                            ),
                        });
                    }
                    entry.translations = if is_cubicspline {
                        (0..times.len()).map(|k| vals[k * 3 + 1]).collect()
                    } else {
                        vals
                    };
                    entry.translation_times = times;
                    entry.translation_interpolation = interp;
                }
                "rotation" => {
                    let s = resolve_accessor(&root, bin_bytes, sampler.output, "VEC4")?;
                    if s.count > max_out_count {
                        return Err(GlbError::TooLarge {
                            context: "animation_keyframes",
                            actual: u64::from(s.count),
                            limit: u64::from(max_out_count),
                        });
                    }
                    let vals = read_rotation_quats_glb(&s)?;
                    if vals.len() != expected_out_len {
                        return Err(GlbError::InvalidJson {
                            detail: format!(
                                "animation rotation output count {} != expected {}",
                                vals.len(),
                                expected_out_len
                            ),
                        });
                    }
                    entry.rotations = if is_cubicspline {
                        (0..times.len()).map(|k| vals[k * 3 + 1]).collect()
                    } else {
                        vals
                    };
                    entry.rotation_times = times;
                    entry.rotation_interpolation = interp;
                }
                "scale" => {
                    let s = resolve_accessor(&root, bin_bytes, sampler.output, "VEC3")?;
                    if s.count > max_out_count {
                        return Err(GlbError::TooLarge {
                            context: "animation_keyframes",
                            actual: u64::from(s.count),
                            limit: u64::from(max_out_count),
                        });
                    }
                    let vals = read_vec_f32::<3>(&s)?;
                    if vals.len() != expected_out_len {
                        return Err(GlbError::InvalidJson {
                            detail: format!(
                                "animation scale output count {} != expected {}",
                                vals.len(),
                                expected_out_len
                            ),
                        });
                    }
                    entry.scales = if is_cubicspline {
                        (0..times.len()).map(|k| vals[k * 3 + 1]).collect()
                    } else {
                        vals
                    };
                    entry.scale_times = times;
                    entry.scale_interpolation = interp;
                }
                _ => {}
            }
        }
        animations.push(AnimationClip3d {
            name: anim
                .name
                .clone()
                .unwrap_or_else(|| format!("clip_{anim_i}")),
            duration_secs: duration,
            channels: by_joint.into_values().collect(),
        });
    }

    Ok(GlbAsset3d {
        primitives,
        images,
        nodes: parsed_nodes,
        scene_roots,
        skeleton,
        animations,
    })
}

/// Encodes a single mesh, PBR material, optional skeleton, and optional animation clip into a
/// spec-compliant glTF 2.0 `.glb` v2 binary buffer (4-byte aligned JSON + BIN chunks).
#[must_use]
pub fn encode_glb(
    name: &str,
    mesh: &MeshData3d,
    material: &Material3d,
    skeleton: Option<&Skeleton3d>,
    clip: Option<&AnimationClip3d>,
) -> Vec<u8> {
    encode_glb_with_textures(name, mesh, material, None, skeleton, clip)
}

/// Encodes a single mesh, PBR material, optional embedded PNG [`PbrTextureSet`] (Albedo + Normal
/// + ORM), optional skeleton, and optional animation clip into a spec-compliant glTF 2.0 `.glb`.
#[must_use]
pub fn encode_glb_with_textures(
    name: &str,
    mesh: &MeshData3d,
    material: &Material3d,
    pbr_textures: Option<&PbrTextureSet>,
    skeleton: Option<&Skeleton3d>,
    clip: Option<&AnimationClip3d>,
) -> Vec<u8> {
    encode_glb_internal(
        name,
        mesh,
        &[],
        &[],
        material,
        pbr_textures,
        None,
        skeleton,
        clip,
    )
}

/// Encodes a single mesh, PBR material, optional embedded PNG [`PbrTextureSet`] (Albedo, Normal,
/// and ORM), optional embedded PNG `emissiveTexture`, optional skeleton, and optional animation
/// clip into a spec-compliant glTF 2.0 `.glb`.
#[must_use]
pub fn encode_glb_with_pbr_and_emissive_textures(
    name: &str,
    mesh: &MeshData3d,
    material: &Material3d,
    pbr_textures: Option<&PbrTextureSet>,
    emissive_image: Option<&GlbImageRgba8>,
    skeleton: Option<&Skeleton3d>,
    clip: Option<&AnimationClip3d>,
) -> Vec<u8> {
    encode_glb_internal(
        name,
        mesh,
        &[],
        &[],
        material,
        pbr_textures,
        emissive_image,
        skeleton,
        clip,
    )
}

/// Encodes a [`MorphMesh3d`] (base mesh + morph targets + default weights + `extras.targetNames`),
/// PBR material, optional embedded PNG [`PbrTextureSet`], optional skeleton, and optional animation
/// clip into a spec-compliant glTF 2.0 `.glb`.
#[must_use]
pub fn encode_glb_with_morph_targets(
    name: &str,
    morph_mesh: &MorphMesh3d,
    material: &Material3d,
    pbr_textures: Option<&PbrTextureSet>,
    skeleton: Option<&Skeleton3d>,
    clip: Option<&AnimationClip3d>,
) -> Vec<u8> {
    encode_glb_internal(
        name,
        &morph_mesh.base_mesh,
        &morph_mesh.targets,
        &morph_mesh.default_weights,
        material,
        pbr_textures,
        None,
        skeleton,
        clip,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_glb_internal(
    name: &str,
    mesh: &MeshData3d,
    morph_targets: &[MorphTarget3d],
    morph_weights: &[f32],
    material: &Material3d,
    pbr_textures: Option<&PbrTextureSet>,
    emissive_image: Option<&GlbImageRgba8>,
    skeleton: Option<&Skeleton3d>,
    clip: Option<&AnimationClip3d>,
) -> Vec<u8> {
    let mut bin = Vec::<u8>::new();
    let mut buffer_views = Vec::<GltfBufferView>::new();
    let mut accessors = Vec::<GltfAccessor>::new();

    let push_accessor = |bin: &mut Vec<u8>,
                         bvs: &mut Vec<GltfBufferView>,
                         accs: &mut Vec<GltfAccessor>,
                         raw: &[u8],
                         comp_ty: u32,
                         count: u32,
                         acc_ty: &str|
     -> u32 {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let byte_offset = u64::try_from(bin.len()).unwrap_or(0);
        bin.extend_from_slice(raw);
        let byte_length = u64::try_from(raw.len()).unwrap_or(0);
        let bv_idx = u32::try_from(bvs.len()).unwrap_or(0);
        bvs.push(GltfBufferView {
            buffer: 0,
            byte_offset,
            byte_length,
            byte_stride: None,
        });
        let acc_idx = u32::try_from(accs.len()).unwrap_or(0);
        accs.push(GltfAccessor {
            buffer_view: Some(bv_idx),
            byte_offset: 0,
            component_type: comp_ty,
            normalized: false,
            count,
            accessor_type: acc_ty.to_owned(),
            min: None,
            max: None,
        });
        acc_idx
    };

    let vcount = u32::try_from(mesh.vertices.len()).unwrap_or(0);
    let icount = u32::try_from(mesh.indices.len()).unwrap_or(0);

    let pos_bytes: Vec<u8> = mesh
        .vertices
        .iter()
        .flat_map(|v| bytemuck::bytes_of(&v.position).iter().copied())
        .collect();
    let norm_bytes: Vec<u8> = mesh
        .vertices
        .iter()
        .flat_map(|v| bytemuck::bytes_of(&v.normal).iter().copied())
        .collect();
    let uv_bytes: Vec<u8> = mesh
        .vertices
        .iter()
        .flat_map(|v| bytemuck::bytes_of(&v.uv).iter().copied())
        .collect();
    let tan_bytes: Vec<u8> = mesh
        .vertices
        .iter()
        .flat_map(|v| bytemuck::bytes_of(&v.tangent).iter().copied())
        .collect();
    let idx_bytes: Vec<u8> = mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect();

    let pos_acc = push_accessor(
        &mut bin,
        &mut buffer_views,
        &mut accessors,
        &pos_bytes,
        COMP_FLOAT,
        vcount,
        "VEC3",
    );
    if let Some((p_min, p_max)) = compute_vec3_min_max(mesh.vertices.iter().map(|v| v.position))
        && let Some(acc) = accessors.get_mut(usize::try_from(pos_acc).unwrap_or(usize::MAX))
    {
        acc.min = Some(p_min);
        acc.max = Some(p_max);
    }
    let norm_acc = push_accessor(
        &mut bin,
        &mut buffer_views,
        &mut accessors,
        &norm_bytes,
        COMP_FLOAT,
        vcount,
        "VEC3",
    );
    let uv_acc = push_accessor(
        &mut bin,
        &mut buffer_views,
        &mut accessors,
        &uv_bytes,
        COMP_FLOAT,
        vcount,
        "VEC2",
    );
    let tan_acc = push_accessor(
        &mut bin,
        &mut buffer_views,
        &mut accessors,
        &tan_bytes,
        COMP_FLOAT,
        vcount,
        "VEC4",
    );
    let idx_acc = push_accessor(
        &mut bin,
        &mut buffer_views,
        &mut accessors,
        &idx_bytes,
        COMP_UNSIGNED_INT,
        icount,
        "SCALAR",
    );

    let mut attributes = std::collections::BTreeMap::new();
    attributes.insert("POSITION".to_owned(), pos_acc);
    attributes.insert("NORMAL".to_owned(), norm_acc);
    attributes.insert("TEXCOORD_0".to_owned(), uv_acc);
    attributes.insert("TANGENT".to_owned(), tan_acc);

    let mut nodes = Vec::new();
    let mut skins = Vec::new();
    let mut animations = Vec::new();

    if let Some(skel) = skeleton {
        let joint_bytes: Vec<u8> = mesh
            .vertices
            .iter()
            .flat_map(|v| v.joints_packed.to_le_bytes())
            .collect();
        let weight_bytes: Vec<u8> = mesh.vertices.iter().flat_map(|v| v.weights).collect();
        let j_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &joint_bytes,
            COMP_UNSIGNED_BYTE,
            vcount,
            "VEC4",
        );
        let w_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &weight_bytes,
            COMP_UNSIGNED_BYTE,
            vcount,
            "VEC4",
        );
        if let Some(acc) = accessors.get_mut(usize::try_from(w_acc).unwrap_or(usize::MAX)) {
            acc.normalized = true;
        }
        attributes.insert("JOINTS_0".to_owned(), j_acc);
        attributes.insert("WEIGHTS_0".to_owned(), w_acc);

        let ibm_bytes: Vec<u8> = skel
            .joints
            .iter()
            .flat_map(|j| bytemuck::bytes_of(&j.inverse_bind_matrix).iter().copied())
            .collect();
        let ibm_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &ibm_bytes,
            COMP_FLOAT,
            u32::try_from(skel.joints.len()).unwrap_or(0),
            "MAT4",
        );

        let mut joint_node_ids = Vec::with_capacity(skel.joints.len());
        let fin_f = |v: f32, default: f32| if v.is_finite() { v } else { default };
        for (j_i, joint) in skel.joints.iter().enumerate() {
            joint_node_ids.push(u32::try_from(j_i).unwrap_or(0));
            nodes.push(GltfNode {
                name: Some(joint.name.clone()),
                children: Vec::new(),
                mesh: None,
                skin: None,
                matrix: None,
                translation: Some(joint.rest_local.translation.map(|v| fin_f(v, 0.0))),
                rotation: Some([
                    fin_f(joint.rest_local.rotation[0], 0.0),
                    fin_f(joint.rest_local.rotation[1], 0.0),
                    fin_f(joint.rest_local.rotation[2], 0.0),
                    fin_f(joint.rest_local.rotation[3], 1.0),
                ]),
                scale: Some(joint.rest_local.scale.map(|v| fin_f(v, 1.0))),
            });
        }
        for (j_i, joint) in skel.joints.iter().enumerate() {
            if let Some(p) = joint.parent
                && let Ok(p_usize) = usize::try_from(p)
                && let Some(parent_node) = nodes.get_mut(p_usize)
            {
                parent_node.children.push(u32::try_from(j_i).unwrap_or(0));
            }
        }
        skins.push(GltfSkin {
            inverse_bind_matrices: Some(ibm_acc),
            joints: joint_node_ids,
        });

        if let Some(anim_clip) = clip {
            let mut samplers = Vec::new();
            let mut channels = Vec::new();
            for ch in &anim_clip.channels {
                if !ch.translation_times.is_empty()
                    && ch.translation_times.len() == ch.translations.len()
                {
                    let t_bytes: Vec<u8> = ch
                        .translation_times
                        .iter()
                        .flat_map(|t| fin_f(*t, 0.0).to_le_bytes())
                        .collect();
                    let v_bytes: Vec<u8> = ch
                        .translations
                        .iter()
                        .flat_map(|v| {
                            let clean = v.map(|c| fin_f(c, 0.0));
                            bytemuck::bytes_of(&clean).to_vec()
                        })
                        .collect();
                    let in_acc = push_accessor(
                        &mut bin,
                        &mut buffer_views,
                        &mut accessors,
                        &t_bytes,
                        COMP_FLOAT,
                        u32::try_from(ch.translation_times.len()).unwrap_or(0),
                        "SCALAR",
                    );
                    let out_acc = push_accessor(
                        &mut bin,
                        &mut buffer_views,
                        &mut accessors,
                        &v_bytes,
                        COMP_FLOAT,
                        u32::try_from(ch.translations.len()).unwrap_or(0),
                        "VEC3",
                    );
                    let samp_idx = u32::try_from(samplers.len()).unwrap_or(0);
                    samplers.push(GltfAnimSampler {
                        input: in_acc,
                        output: out_acc,
                        interpolation: (ch.translation_interpolation
                            == crate::skinning::TrackInterpolation3d::Step)
                            .then(|| "STEP".to_owned()),
                    });
                    channels.push(GltfAnimChannel {
                        sampler: samp_idx,
                        target: GltfAnimTarget {
                            node: Some(ch.joint_index),
                            path: "translation".to_owned(),
                        },
                    });
                }
                if !ch.rotation_times.is_empty() && ch.rotation_times.len() == ch.rotations.len() {
                    let t_bytes: Vec<u8> = ch
                        .rotation_times
                        .iter()
                        .flat_map(|t| fin_f(*t, 0.0).to_le_bytes())
                        .collect();
                    let r_bytes: Vec<u8> = ch
                        .rotations
                        .iter()
                        .flat_map(|r| {
                            let clean = [
                                fin_f(r[0], 0.0),
                                fin_f(r[1], 0.0),
                                fin_f(r[2], 0.0),
                                fin_f(r[3], 1.0),
                            ];
                            bytemuck::bytes_of(&clean).to_vec()
                        })
                        .collect();
                    let in_acc = push_accessor(
                        &mut bin,
                        &mut buffer_views,
                        &mut accessors,
                        &t_bytes,
                        COMP_FLOAT,
                        u32::try_from(ch.rotation_times.len()).unwrap_or(0),
                        "SCALAR",
                    );
                    let out_acc = push_accessor(
                        &mut bin,
                        &mut buffer_views,
                        &mut accessors,
                        &r_bytes,
                        COMP_FLOAT,
                        u32::try_from(ch.rotations.len()).unwrap_or(0),
                        "VEC4",
                    );
                    let samp_idx = u32::try_from(samplers.len()).unwrap_or(0);
                    samplers.push(GltfAnimSampler {
                        input: in_acc,
                        output: out_acc,
                        interpolation: (ch.rotation_interpolation
                            == crate::skinning::TrackInterpolation3d::Step)
                            .then(|| "STEP".to_owned()),
                    });
                    channels.push(GltfAnimChannel {
                        sampler: samp_idx,
                        target: GltfAnimTarget {
                            node: Some(ch.joint_index),
                            path: "rotation".to_owned(),
                        },
                    });
                }
                if !ch.scale_times.is_empty() && ch.scale_times.len() == ch.scales.len() {
                    let t_bytes: Vec<u8> = ch
                        .scale_times
                        .iter()
                        .flat_map(|t| fin_f(*t, 0.0).to_le_bytes())
                        .collect();
                    let s_bytes: Vec<u8> = ch
                        .scales
                        .iter()
                        .flat_map(|s| {
                            let clean = s.map(|c| fin_f(c, 1.0));
                            bytemuck::bytes_of(&clean).to_vec()
                        })
                        .collect();
                    let in_acc = push_accessor(
                        &mut bin,
                        &mut buffer_views,
                        &mut accessors,
                        &t_bytes,
                        COMP_FLOAT,
                        u32::try_from(ch.scale_times.len()).unwrap_or(0),
                        "SCALAR",
                    );
                    let out_acc = push_accessor(
                        &mut bin,
                        &mut buffer_views,
                        &mut accessors,
                        &s_bytes,
                        COMP_FLOAT,
                        u32::try_from(ch.scales.len()).unwrap_or(0),
                        "VEC3",
                    );
                    let samp_idx = u32::try_from(samplers.len()).unwrap_or(0);
                    samplers.push(GltfAnimSampler {
                        input: in_acc,
                        output: out_acc,
                        interpolation: (ch.scale_interpolation
                            == crate::skinning::TrackInterpolation3d::Step)
                            .then(|| "STEP".to_owned()),
                    });
                    channels.push(GltfAnimChannel {
                        sampler: samp_idx,
                        target: GltfAnimTarget {
                            node: Some(ch.joint_index),
                            path: "scale".to_owned(),
                        },
                    });
                }
            }
            if !channels.is_empty() {
                animations.push(GltfAnimation {
                    name: Some(anim_clip.name.clone()),
                    channels,
                    samplers,
                });
            }
        }
    }

    let mut images = Vec::<GltfImage>::new();
    let mut textures = Vec::<GltfTexture>::new();
    let mut base_color_texture = None;
    let mut normal_texture = None;
    let mut metallic_roughness_texture = None;
    let mut occlusion_texture = None;
    let mut emissive_texture = None;

    let mut push_png_bytes = |label: String, png_bytes: &[u8]| -> u32 {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let byte_offset = u64::try_from(bin.len()).unwrap_or(0);
        bin.extend_from_slice(png_bytes);
        let byte_length = u64::try_from(png_bytes.len()).unwrap_or(0);
        let bv_idx = u32::try_from(buffer_views.len()).unwrap_or(0);
        buffer_views.push(GltfBufferView {
            buffer: 0,
            byte_offset,
            byte_length,
            byte_stride: None,
        });
        let img_idx = u32::try_from(images.len()).unwrap_or(0);
        images.push(GltfImage {
            name: Some(label),
            buffer_view: Some(bv_idx),
            mime_type: Some("image/png".to_owned()),
        });
        let tex_idx = u32::try_from(textures.len()).unwrap_or(0);
        textures.push(GltfTexture {
            source: Some(img_idx),
        });
        tex_idx
    };

    let (eff_uv_scale, eff_uv_offset) = material.resolved_uv_scale_offset();
    let has_uv_xf = (eff_uv_scale[0] - 1.0).abs() > 1e-6
        || (eff_uv_scale[1] - 1.0).abs() > 1e-6
        || eff_uv_offset[0].abs() > 1e-6
        || eff_uv_offset[1].abs() > 1e-6;
    let tex_info_ext = has_uv_xf.then(|| GltfTextureInfoExtensions {
        khr_texture_transform: Some(GltfKhrTextureTransform {
            offset: (eff_uv_offset[0].abs() > 1e-6 || eff_uv_offset[1].abs() > 1e-6)
                .then_some(eff_uv_offset),
            scale: ((eff_uv_scale[0] - 1.0).abs() > 1e-6 || (eff_uv_scale[1] - 1.0).abs() > 1e-6)
                .then_some(eff_uv_scale),
        }),
    });

    if let Some(tex_set) = pbr_textures
        && let (Some(alb_png), Some(nrm_png), Some(orm_png)) = (
            try_encode_rgba8_to_png(tex_set.width, tex_set.height, &tex_set.albedo_rgba8),
            try_encode_rgba8_to_png(tex_set.width, tex_set.height, &tex_set.normal_rgba8),
            try_encode_rgba8_to_png(tex_set.width, tex_set.height, &tex_set.orm_rgba8),
        )
    {
        let alb_tex = push_png_bytes(format!("{name}_albedo"), &alb_png);
        let nrm_tex = push_png_bytes(format!("{name}_normal"), &nrm_png);
        let orm_tex = push_png_bytes(format!("{name}_orm"), &orm_png);
        base_color_texture = Some(GltfTextureInfo {
            index: alb_tex,
            extensions: tex_info_ext,
        });
        normal_texture = Some(GltfNormalTextureInfo {
            index: nrm_tex,
            scale: Some(material.normal_strength.max(0.0)),
            extensions: tex_info_ext,
        });
        metallic_roughness_texture = Some(GltfTextureInfo {
            index: orm_tex,
            extensions: tex_info_ext,
        });
        occlusion_texture = Some(GltfTextureInfo {
            index: orm_tex,
            extensions: tex_info_ext,
        });
    }

    if let Some(em_img) = emissive_image
        && let Some(em_png) = try_encode_rgba8_to_png(em_img.width, em_img.height, &em_img.rgba8)
    {
        let em_label = if em_img.name.is_empty() {
            format!("{name}_emissive")
        } else {
            em_img.name.clone()
        };
        let em_tex = push_png_bytes(em_label, &em_png);
        emissive_texture = Some(GltfTextureInfo {
            index: em_tex,
            extensions: tex_info_ext,
        });
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    // Attach a default scene root node referencing mesh 0 (and skin 0 when skinned).
    let mut scene_root_nodes: Vec<u32> = Vec::new();
    if let Some(skel) = skeleton {
        for (j_i, joint) in skel.joints.iter().enumerate() {
            if joint.parent.is_none() {
                scene_root_nodes.push(u32::try_from(j_i).unwrap_or(0));
            }
        }
    }
    let mesh_node_id = u32::try_from(nodes.len()).unwrap_or(0);
    nodes.push(GltfNode {
        name: Some(name.to_owned()),
        children: Vec::new(),
        mesh: Some(0),
        skin: skeleton.map(|_| 0),
        matrix: None,
        translation: None,
        rotation: None,
        scale: None,
    });
    scene_root_nodes.push(mesh_node_id);

    let max_targets = usize::try_from(MAX_MORPH_TARGETS_3D).unwrap_or(64);
    let active_targets = &morph_targets[..morph_targets.len().min(max_targets)];
    let mut encoded_targets = Vec::with_capacity(active_targets.len());
    let mut encoded_target_names = Vec::with_capacity(active_targets.len());
    for target in active_targets {
        let mut tmap = std::collections::BTreeMap::new();
        if target.position_deltas.len() == mesh.vertices.len() && !target.position_deltas.is_empty()
        {
            let bytes: Vec<u8> = target
                .position_deltas
                .iter()
                .flat_map(|d| bytemuck::bytes_of(d).iter().copied())
                .collect();
            let acc = push_accessor(
                &mut bin,
                &mut buffer_views,
                &mut accessors,
                &bytes,
                COMP_FLOAT,
                vcount,
                "VEC3",
            );
            if let Some((d_min, d_max)) =
                compute_vec3_min_max(target.position_deltas.iter().copied())
                && let Some(a) = accessors.get_mut(usize::try_from(acc).unwrap_or(usize::MAX))
            {
                a.min = Some(d_min);
                a.max = Some(d_max);
            }
            tmap.insert("POSITION".to_owned(), acc);
        }
        if target.normal_deltas.len() == mesh.vertices.len() && !target.normal_deltas.is_empty() {
            let bytes: Vec<u8> = target
                .normal_deltas
                .iter()
                .flat_map(|d| bytemuck::bytes_of(d).iter().copied())
                .collect();
            let acc = push_accessor(
                &mut bin,
                &mut buffer_views,
                &mut accessors,
                &bytes,
                COMP_FLOAT,
                vcount,
                "VEC3",
            );
            tmap.insert("NORMAL".to_owned(), acc);
        }
        if target.tangent_deltas.len() == mesh.vertices.len() && !target.tangent_deltas.is_empty() {
            let bytes: Vec<u8> = target
                .tangent_deltas
                .iter()
                .flat_map(|d| bytemuck::bytes_of(d).iter().copied())
                .collect();
            let acc = push_accessor(
                &mut bin,
                &mut buffer_views,
                &mut accessors,
                &bytes,
                COMP_FLOAT,
                vcount,
                "VEC3",
            );
            tmap.insert("TANGENT".to_owned(), acc);
        }
        encoded_targets.push(tmap);
        encoded_target_names.push(target.name.clone());
    }
    let encoded_weights = if active_targets.is_empty() {
        Vec::new()
    } else {
        (0..active_targets.len())
            .map(|i| {
                let w = morph_weights.get(i).copied().unwrap_or(0.0);
                if w.is_finite() { w } else { 0.0 }
            })
            .collect()
    };
    let mesh_extras = if encoded_target_names.is_empty() {
        None
    } else {
        Some(GltfMeshExtras {
            target_names: encoded_target_names,
        })
    };

    let is_unlit = matches!(material.style, ShadingStyle3d::Unlit);
    let any_tex_emitted = base_color_texture.is_some()
        || normal_texture.is_some()
        || metallic_roughness_texture.is_some()
        || occlusion_texture.is_some()
        || emissive_texture.is_some();
    let mut extensions_used = Vec::new();
    if is_unlit {
        extensions_used.push("KHR_materials_unlit".to_owned());
    }
    if has_uv_xf && any_tex_emitted {
        extensions_used.push("KHR_texture_transform".to_owned());
    }

    let root = GltfRoot {
        asset: GltfAssetMeta {
            version: "2.0".to_owned(),
        },
        extensions_used,
        scene: Some(0),
        scenes: vec![GltfScene {
            name: Some(format!("{name}_scene")),
            nodes: scene_root_nodes,
        }],
        buffers: vec![GltfBuffer {
            byte_length: u64::try_from(bin.len()).unwrap_or(0),
        }],
        buffer_views,
        accessors,
        images,
        textures,
        materials: vec![{
            let fin_unit = |v: f32, default: f32| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    default
                }
            };
            let fin_hdr = |v: f32, default: f32| {
                if v.is_finite() {
                    v.clamp(0.0, 1.0e4)
                } else {
                    default
                }
            };
            GltfMaterial {
                name: Some(format!("{name}_mat")),
                pbr_metallic_roughness: Some(GltfPbrMr {
                    base_color_factor: Some([
                        fin_unit(material.base_color[0], 1.0),
                        fin_unit(material.base_color[1], 1.0),
                        fin_unit(material.base_color[2], 1.0),
                        fin_unit(material.opacity, 1.0),
                    ]),
                    base_color_texture,
                    metallic_factor: Some(fin_unit(material.metallic, 0.0)),
                    roughness_factor: Some(fin_unit(material.roughness, 0.5)),
                    metallic_roughness_texture,
                }),
                normal_texture,
                occlusion_texture,
                emissive_texture,
                emissive_factor: Some([
                    fin_hdr(material.emissive_or_rim[0], 0.0),
                    fin_hdr(material.emissive_or_rim[1], 0.0),
                    fin_hdr(material.emissive_or_rim[2], 0.0),
                ]),
                alpha_mode: match material.alpha_mode {
                    AlphaMode3d::Opaque => Some("OPAQUE".to_owned()),
                    AlphaMode3d::Mask { .. } => Some("MASK".to_owned()),
                    AlphaMode3d::Blend => Some("BLEND".to_owned()),
                },
                alpha_cutoff: match material.alpha_mode {
                    AlphaMode3d::Mask { cutoff } => Some(fin_unit(cutoff, 0.5)),
                    _ => None,
                },
                double_sided: material.double_sided.then_some(true),
                extensions: is_unlit.then_some(GltfMaterialExtensions {
                    khr_materials_unlit: Some(GltfKhrMaterialsUnlit {}),
                }),
            }
        }],
        meshes: vec![GltfMesh {
            name: Some(name.to_owned()),
            primitives: vec![GltfPrimitive {
                attributes,
                indices: Some(idx_acc),
                material: Some(0),
                mode: Some(4),
                targets: encoded_targets,
            }],
            weights: encoded_weights,
            extras: mesh_extras,
        }],
        nodes,
        skins,
        animations,
    };

    finalize_glb_bytes(&root, &bin)
}

/// Mesh + material entry for [`encode_glb_scene`].
#[derive(Debug, Clone, Copy)]
pub struct GlbSceneMeshInput<'a> {
    /// Mesh debug name.
    pub name: &'a str,
    /// Triangle mesh geometry.
    pub mesh: &'a MeshData3d,
    /// Material factors (`base_color`, `metallic`, `roughness`, `alpha_mode`, `double_sided`).
    pub material: &'a Material3d,
}

/// Scene-graph node entry for [`encode_glb_scene`].
#[derive(Debug, Clone, Copy)]
pub struct GlbSceneNodeInput<'a> {
    /// Node debug name.
    pub name: &'a str,
    /// Optional index into the `meshes` slice passed to [`encode_glb_scene`].
    pub mesh_index: Option<u32>,
    /// Optional parent node index inside the `nodes` slice (`None` = root node in `scenes[0]`).
    pub parent: Option<u32>,
    /// Local translation `[x, y, z]`.
    pub translation: [f32; 3],
    /// Local unit quaternion rotation `[x, y, z, w]`.
    pub rotation: [f32; 4],
    /// Local scale `[sx, sy, sz]`.
    pub scale: [f32; 3],
}

/// Encodes a multi-mesh, multi-node hierarchical glTF 2.0 `.glb` v2 scene (preserving parent-child
/// node transforms, per-mesh PBR/alpha/`doubleSided` materials, and `scenes[0]` roots).
#[must_use]
pub fn encode_glb_scene(
    meshes_in: &[GlbSceneMeshInput<'_>],
    nodes_in: &[GlbSceneNodeInput<'_>],
) -> Vec<u8> {
    let mut bin = Vec::<u8>::new();
    let mut buffer_views = Vec::<GltfBufferView>::new();
    let mut accessors = Vec::<GltfAccessor>::new();
    let mut materials = Vec::<GltfMaterial>::with_capacity(meshes_in.len());
    let mut meshes = Vec::<GltfMesh>::with_capacity(meshes_in.len());

    let push_accessor = |bin: &mut Vec<u8>,
                         bvs: &mut Vec<GltfBufferView>,
                         accs: &mut Vec<GltfAccessor>,
                         raw: &[u8],
                         comp_ty: u32,
                         count: u32,
                         acc_ty: &str|
     -> u32 {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let byte_offset = u64::try_from(bin.len()).unwrap_or(0);
        bin.extend_from_slice(raw);
        let byte_length = u64::try_from(raw.len()).unwrap_or(0);
        let bv_idx = u32::try_from(bvs.len()).unwrap_or(0);
        bvs.push(GltfBufferView {
            buffer: 0,
            byte_offset,
            byte_length,
            byte_stride: None,
        });
        let acc_idx = u32::try_from(accs.len()).unwrap_or(0);
        accs.push(GltfAccessor {
            buffer_view: Some(bv_idx),
            byte_offset: 0,
            component_type: comp_ty,
            normalized: false,
            count,
            accessor_type: acc_ty.to_owned(),
            min: None,
            max: None,
        });
        acc_idx
    };

    for (m_i, entry) in meshes_in.iter().enumerate() {
        let vcount = u32::try_from(entry.mesh.vertices.len()).unwrap_or(0);
        let icount = u32::try_from(entry.mesh.indices.len()).unwrap_or(0);
        let pos_bytes: Vec<u8> = entry
            .mesh
            .vertices
            .iter()
            .flat_map(|v| bytemuck::bytes_of(&v.position).iter().copied())
            .collect();
        let norm_bytes: Vec<u8> = entry
            .mesh
            .vertices
            .iter()
            .flat_map(|v| bytemuck::bytes_of(&v.normal).iter().copied())
            .collect();
        let uv_bytes: Vec<u8> = entry
            .mesh
            .vertices
            .iter()
            .flat_map(|v| bytemuck::bytes_of(&v.uv).iter().copied())
            .collect();
        let tan_bytes: Vec<u8> = entry
            .mesh
            .vertices
            .iter()
            .flat_map(|v| bytemuck::bytes_of(&v.tangent).iter().copied())
            .collect();
        let idx_bytes: Vec<u8> = entry
            .mesh
            .indices
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();

        let pos_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &pos_bytes,
            COMP_FLOAT,
            vcount,
            "VEC3",
        );
        if let Some((p_min, p_max)) =
            compute_vec3_min_max(entry.mesh.vertices.iter().map(|v| v.position))
            && let Some(acc) = accessors.get_mut(usize::try_from(pos_acc).unwrap_or(usize::MAX))
        {
            acc.min = Some(p_min);
            acc.max = Some(p_max);
        }
        let norm_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &norm_bytes,
            COMP_FLOAT,
            vcount,
            "VEC3",
        );
        let uv_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &uv_bytes,
            COMP_FLOAT,
            vcount,
            "VEC2",
        );
        let tan_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &tan_bytes,
            COMP_FLOAT,
            vcount,
            "VEC4",
        );
        let idx_acc = push_accessor(
            &mut bin,
            &mut buffer_views,
            &mut accessors,
            &idx_bytes,
            COMP_UNSIGNED_INT,
            icount,
            "SCALAR",
        );

        let mut attributes = std::collections::BTreeMap::new();
        attributes.insert("POSITION".to_owned(), pos_acc);
        attributes.insert("NORMAL".to_owned(), norm_acc);
        attributes.insert("TEXCOORD_0".to_owned(), uv_acc);
        attributes.insert("TANGENT".to_owned(), tan_acc);

        let mat = entry.material;
        let fin_unit = |v: f32, default: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                default
            }
        };
        let fin_hdr = |v: f32, default: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0e4)
            } else {
                default
            }
        };
        materials.push(GltfMaterial {
            name: Some(format!("{}_mat", entry.name)),
            pbr_metallic_roughness: Some(GltfPbrMr {
                base_color_factor: Some([
                    fin_unit(mat.base_color[0], 1.0),
                    fin_unit(mat.base_color[1], 1.0),
                    fin_unit(mat.base_color[2], 1.0),
                    fin_unit(mat.opacity, 1.0),
                ]),
                base_color_texture: None,
                metallic_factor: Some(fin_unit(mat.metallic, 0.0)),
                roughness_factor: Some(fin_unit(mat.roughness, 0.5)),
                metallic_roughness_texture: None,
            }),
            normal_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
            emissive_factor: Some([
                fin_hdr(mat.emissive_or_rim[0], 0.0),
                fin_hdr(mat.emissive_or_rim[1], 0.0),
                fin_hdr(mat.emissive_or_rim[2], 0.0),
            ]),
            alpha_mode: match mat.alpha_mode {
                AlphaMode3d::Opaque => Some("OPAQUE".to_owned()),
                AlphaMode3d::Mask { .. } => Some("MASK".to_owned()),
                AlphaMode3d::Blend => Some("BLEND".to_owned()),
            },
            alpha_cutoff: match mat.alpha_mode {
                AlphaMode3d::Mask { cutoff } => Some(fin_unit(cutoff, 0.5)),
                _ => None,
            },
            double_sided: mat.double_sided.then_some(true),
            extensions: matches!(mat.style, ShadingStyle3d::Unlit).then_some(
                GltfMaterialExtensions {
                    khr_materials_unlit: Some(GltfKhrMaterialsUnlit {}),
                },
            ),
        });
        meshes.push(GltfMesh {
            name: Some(entry.name.to_owned()),
            primitives: vec![GltfPrimitive {
                attributes,
                indices: Some(idx_acc),
                material: Some(u32::try_from(m_i).unwrap_or(0)),
                mode: Some(4),
                targets: Vec::new(),
            }],
            weights: Vec::new(),
            extras: None,
        });
    }

    let fin_f = |v: f32, default: f32| if v.is_finite() { v } else { default };
    let mut nodes: Vec<GltfNode> = nodes_in
        .iter()
        .map(|n| GltfNode {
            name: Some(n.name.to_owned()),
            children: Vec::new(),
            mesh: n.mesh_index,
            skin: None,
            matrix: None,
            translation: Some(n.translation.map(|v| fin_f(v, 0.0))),
            rotation: Some([
                fin_f(n.rotation[0], 0.0),
                fin_f(n.rotation[1], 0.0),
                fin_f(n.rotation[2], 0.0),
                fin_f(n.rotation[3], 1.0),
            ]),
            scale: Some(n.scale.map(|v| fin_f(v, 1.0))),
        })
        .collect();
    let mut scene_roots = Vec::new();
    for (n_i, n_in) in nodes_in.iter().enumerate() {
        let n_u32 = u32::try_from(n_i).unwrap_or(0);
        if let Some(p_idx) = n_in.parent
            && let Ok(p_u) = usize::try_from(p_idx)
            && let Some(parent_node) = nodes.get_mut(p_u)
        {
            parent_node.children.push(n_u32);
        } else {
            scene_roots.push(n_u32);
        }
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let has_any_unlit = materials.iter().any(|m| m.extensions.is_some());
    let root = GltfRoot {
        asset: GltfAssetMeta {
            version: "2.0".to_owned(),
        },
        extensions_used: if has_any_unlit {
            vec!["KHR_materials_unlit".to_owned()]
        } else {
            Vec::new()
        },
        scene: Some(0),
        scenes: vec![GltfScene {
            name: Some("scene_0".to_owned()),
            nodes: scene_roots,
        }],
        buffers: vec![GltfBuffer {
            byte_length: u64::try_from(bin.len()).unwrap_or(0),
        }],
        buffer_views,
        accessors,
        images: Vec::new(),
        textures: Vec::new(),
        materials,
        meshes,
        nodes,
        skins: Vec::new(),
        animations: Vec::new(),
    };
    finalize_glb_bytes(&root, &bin)
}

fn finalize_glb_bytes(root: &GltfRoot, bin: &[u8]) -> Vec<u8> {
    let mut json = serde_json::to_vec(root).expect("serialize gltf root");
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }

    let total_len = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&u32::try_from(total_len).unwrap_or(u32::MAX).to_le_bytes());

    out.extend_from_slice(&u32::try_from(json.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json);

    out.extend_from_slice(&u32::try_from(bin.len()).unwrap_or(0).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(bin);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skinning::{SkinPalette3d, generate_articulated_pillar};

    #[test]
    fn glb_roundtrip_preserves_skinned_mesh_material_skeleton_and_animation() {
        let (mesh, skel, clip) = generate_articulated_pillar(1.8, 0.22, 16, 10);
        let mat = Material3d::pbr([0.75, 0.32, 0.18], 0.4, 0.35);

        let glb = encode_glb("totem", &mesh, &mat, Some(&skel), Some(&clip));
        let parsed = parse_glb(&glb).expect("valid GLB must parse cleanly");

        assert_eq!(parsed.primitives.len(), 1);
        assert_eq!(parsed.primitives[0].mesh, mesh);
        assert_eq!(parsed.primitives[0].material.base_color, mat.base_color);
        assert_eq!(parsed.primitives[0].material.metallic, mat.metallic);
        assert_eq!(parsed.primitives[0].material.roughness, mat.roughness);

        let parsed_skel = parsed.skeleton.expect("skeleton must round-trip");
        assert_eq!(parsed_skel, skel);
        assert_eq!(parsed.animations.len(), 1);
        assert_eq!(parsed.animations[0].name, "sway_bend");

        // Verify sampled skinning palette from parsed GLB matches original bit-for-bit!
        let mut orig_pal = SkinPalette3d::default();
        let mut parsed_pal = SkinPalette3d::default();
        skel.compute_skin_palette(&clip.sample_pose(&skel, 0.5, true), &mut orig_pal, 0);
        parsed_skel.compute_skin_palette(
            &parsed.animations[0].sample_pose(&parsed_skel, 0.5, true),
            &mut parsed_pal,
            0,
        );
        assert_eq!(orig_pal, parsed_pal);
    }

    #[test]
    fn glb_roundtrip_preserves_embedded_png_albedo_normal_and_orm_textures_bit_exactly() {
        let (mesh, skel, clip) = generate_articulated_pillar(1.8, 0.22, 12, 8);
        let mut mat = Material3d::pbr([0.85, 0.45, 0.65], 0.2, 0.45);
        mat.normal_strength = 0.75;
        let orig_tex = crate::textures::generate_painted_cel_textures(32);

        let glb = encode_glb_with_textures(
            "textured_totem",
            &mesh,
            &mat,
            Some(&orig_tex),
            Some(&skel),
            Some(&clip),
        );
        let parsed = parse_glb(&glb).expect("GLB with embedded PNG textures must parse");
        assert_eq!(parsed.images.len(), 3);
        let decoded_set = parsed
            .build_pbr_texture_set(0)
            .expect("primitive 0 must produce PbrTextureSet");
        assert_eq!(decoded_set.width, 32);
        assert_eq!(decoded_set.height, 32);
        assert_eq!(decoded_set.albedo_rgba8, orig_tex.albedo_rgba8);
        assert_eq!(decoded_set.normal_rgba8, orig_tex.normal_rgba8);
        assert_eq!(decoded_set.orm_rgba8, orig_tex.orm_rgba8);
        assert!((parsed.primitives[0].material.normal_strength - 0.75).abs() < 1e-6);
        assert!(parsed.primitives[0].material.use_orm_maps);
    }

    #[test]
    fn glb_roundtrip_preserves_alpha_mode_cutoff_and_opacity() {
        let (mesh, _, _) = generate_articulated_pillar(1.0, 0.2, 8, 4);

        let glass = Material3d::pbr_transparent([0.3, 0.7, 0.9], 0.05, 0.12, 0.42);
        let glass_glb = encode_glb("glass_orb", &mesh, &glass, None, None);
        let parsed_glass = parse_glb(&glass_glb).expect("BLEND glb parses");
        assert_eq!(
            parsed_glass.primitives[0].material.alpha_mode,
            AlphaMode3d::Blend
        );
        assert!((parsed_glass.primitives[0].material.opacity - 0.42).abs() < 1e-6);

        let mut foliage = Material3d::pbr([0.2, 0.65, 0.25], 0.0, 0.65);
        foliage.alpha_mode = AlphaMode3d::Mask { cutoff: 0.35 };
        foliage.opacity = 0.9;
        let foliage_glb = encode_glb("foliage_card", &mesh, &foliage, None, None);
        let parsed_foliage = parse_glb(&foliage_glb).expect("MASK glb parses");
        assert_eq!(
            parsed_foliage.primitives[0].material.alpha_mode,
            AlphaMode3d::Mask { cutoff: 0.35 }
        );
        assert!((parsed_foliage.primitives[0].material.opacity - 0.9).abs() < 1e-6);
    }

    #[test]
    fn malformed_and_overflowing_glb_inputs_fail_safely_without_panicking() {
        // Truncated header
        assert!(matches!(
            parse_glb(b"glTF"),
            Err(GlbError::InvalidHeader { .. })
        ));
        // Bad magic
        assert!(matches!(
            parse_glb(&[0u8; 24]),
            Err(GlbError::InvalidHeader { .. })
        ));
        // Huge chunk length overflow attempt
        let mut evil = Vec::new();
        evil.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        evil.extend_from_slice(&GLB_VERSION.to_le_bytes());
        evil.extend_from_slice(&28u32.to_le_bytes());
        evil.extend_from_slice(&u32::MAX.to_le_bytes());
        evil.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        evil.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            parse_glb(&evil),
            Err(GlbError::OutOfBounds { .. })
        ));

        // Corrupt embedded PNG bytes inside a valid GLB BIN chunk must return InvalidChunk cleanly
        let (mesh, _, _) = generate_articulated_pillar(1.0, 0.2, 8, 6);
        let mat = Material3d::pbr([1.0, 1.0, 1.0], 0.0, 0.5);
        let tex = crate::textures::generate_painted_cel_textures(8);
        let mut corrupt_png_glb =
            encode_glb_with_textures("corrupt", &mesh, &mat, Some(&tex), None, None);
        // Overwrite PNG signature bytes (`\x89PNG`) in BIN chunk with garbage
        for win in corrupt_png_glb.windows(4).enumerate() {
            if win.1 == b"\x89PNG" {
                let idx = win.0;
                corrupt_png_glb[idx..idx + 4].copy_from_slice(b"XXXX");
                break;
            }
        }
        assert!(matches!(
            parse_glb(&corrupt_png_glb),
            Err(GlbError::InvalidChunk { .. })
        ));
    }

    #[test]
    fn glb_scene_hierarchy_composes_parent_child_transforms_preserves_double_sided_and_rejects_cycles()
     {
        let cube = crate::geometry::generate_box([0.5, 0.5, 0.5]);
        let banner_mat = Material3d::pbr([0.92, 0.24, 0.36], 0.05, 0.55).with_double_sided(true);
        let base_mat = Material3d::pbr([0.35, 0.42, 0.55], 0.3, 0.6);

        let rot90_y = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        let glb = encode_glb_scene(
            &[
                GlbSceneMeshInput {
                    name: "pedestal",
                    mesh: &cube,
                    material: &base_mat,
                },
                GlbSceneMeshInput {
                    name: "banner",
                    mesh: &cube,
                    material: &banner_mat,
                },
            ],
            &[
                GlbSceneNodeInput {
                    name: "root_group",
                    mesh_index: None,
                    parent: None,
                    translation: [10.0, 2.0, -3.0],
                    rotation: rot90_y,
                    scale: [2.0, 2.0, 2.0],
                },
                GlbSceneNodeInput {
                    name: "pedestal_node",
                    mesh_index: Some(0),
                    parent: Some(0),
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                },
                GlbSceneNodeInput {
                    name: "banner_child",
                    mesh_index: Some(1),
                    parent: Some(1),
                    translation: [1.0, 0.5, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [0.5, 1.0, 0.5],
                },
            ],
        );

        let parsed = parse_glb(&glb).expect("hierarchical scene GLB must parse cleanly");
        assert_eq!(parsed.primitives.len(), 2);
        assert!(!parsed.primitives[0].material.double_sided);
        assert!(parsed.primitives[1].material.double_sided);
        assert!(parsed.primitives[1].double_sided);
        assert_eq!(parsed.nodes.len(), 3);
        assert_eq!(parsed.scene_roots, vec![0]);

        let instances = parsed
            .resolve_scene_instances()
            .expect("acyclic scene must resolve cleanly");
        assert_eq!(instances.len(), 2);

        // Pedestal sits at root_group origin [10, 2, -3] with scale [2, 2, 2].
        let ped = &instances[0];
        assert_eq!(ped.node_name, "pedestal_node");
        assert_eq!(ped.primitive_index, 0);
        assert!((ped.translation[0] - 10.0).abs() < 1e-4);
        assert!((ped.translation[1] - 2.0).abs() < 1e-4);
        assert!((ped.translation[2] - (-3.0)).abs() < 1e-4);

        // Banner child local [1, 0.5, 0] rotated +90 deg around Y -> [0, 0.5, -1], scaled 2x -> [0, 1, -2],
        // added to root [10, 2, -3] => [10.0, 3.0, -5.0]!
        let ban = &instances[1];
        assert_eq!(ban.node_name, "banner_child");
        assert_eq!(ban.primitive_index, 1);
        assert!(
            (ban.translation[0] - 10.0).abs() < 1e-4
                && (ban.translation[1] - 3.0).abs() < 1e-4
                && (ban.translation[2] - (-5.0)).abs() < 1e-4,
            "expected composed world translation [10, 3, -5], got {:?}",
            ban.translation
        );
        assert!(
            (ban.scale[0] - 1.0).abs() < 1e-4
                && (ban.scale[1] - 2.0).abs() < 1e-4
                && (ban.scale[2] - 1.0).abs() < 1e-4,
            "expected composed world scale [1, 2, 1], got {:?}",
            ban.scale
        );

        // Injecting a cycle into parsed.nodes must fail cleanly instead of looping or overflowing stack!
        let mut cyclic = parsed;
        cyclic.nodes[2].children.push(0);
        assert!(matches!(
            cyclic.resolve_scene_instances(),
            Err(GlbError::InvalidJson { .. })
        ));
    }

    #[test]
    fn glb_roundtrip_preserves_morph_targets_names_and_default_weights() {
        let base = crate::geometry::generate_box([0.5, 0.5, 0.5]);
        let mut tall = base.clone();
        for v in &mut tall.vertices {
            if v.position[1] > 0.0 {
                v.position[1] += 0.9;
                v.normal = Vec3::new(v.normal[0] * 0.8, v.normal[1] + 0.4, v.normal[2] * 0.8)
                    .normalize()
                    .to_array();
            }
        }
        let mut wide = base.clone();
        for v in &mut wide.vertices {
            v.position[0] *= 1.6;
        }
        let t_tall = MorphTarget3d::from_mesh_delta("stretch_tall", &base, &tall).unwrap();
        let t_wide = MorphTarget3d::from_positions(
            "flare_wide",
            wide.vertices
                .iter()
                .zip(base.vertices.iter())
                .map(|(w, b)| [w.position[0] - b.position[0], 0.0, 0.0])
                .collect(),
        );
        let morph = MorphMesh3d {
            base_mesh: base,
            targets: vec![t_tall.clone(), t_wide.clone()],
            default_weights: vec![0.35, 0.65],
        };
        let mat = Material3d::pbr([0.85, 0.35, 0.25], 0.15, 0.42);
        let glb = encode_glb_with_morph_targets("morph_cube", &morph, &mat, None, None, None);
        let parsed = parse_glb(&glb).expect("morph GLB must parse cleanly");
        assert_eq!(parsed.primitives.len(), 1);
        let prim = &parsed.primitives[0];
        assert_eq!(prim.morph_targets.len(), 2);
        assert_eq!(prim.morph_targets[0], t_tall);
        assert_eq!(prim.morph_targets[1], t_wide);
        assert_eq!(prim.morph_weights, vec![0.35, 0.65]);

        let rebuilt = prim.to_morph_mesh();
        assert_eq!(
            rebuilt.state_digest_u64(&[0.35, 0.65]),
            morph.state_digest_u64(&[0.35, 0.65])
        );
    }

    #[test]
    fn glb_roundtrips_emissive_texture_and_reports_mirrored_winding_across_hierarchy() {
        let mesh = crate::geometry::generate_box([0.5, 0.5, 0.5]);
        let mut mat = Material3d::pbr([0.75, 0.75, 0.8], 0.1, 0.45);
        mat.emissive_or_rim = [1.0, 0.55, 0.15];
        let emissive = GlbImageRgba8 {
            name: "rune_glow".to_owned(),
            width: 2,
            height: 2,
            rgba8: vec![
                255, 140, 20, 255, 20, 240, 220, 255, 10, 10, 15, 255, 250, 220, 80, 255,
            ],
        };
        let pbr = crate::textures::generate_brushed_stone_textures(4);

        // 1. Emissive-only material (no PbrTextureSet).
        let glb_em_only = encode_glb_with_pbr_and_emissive_textures(
            "emissive_only",
            &mesh,
            &mat,
            None,
            Some(&emissive),
            None,
            None,
        );
        let parsed_em_only = parse_glb(&glb_em_only).expect("emissive-only GLB must parse");
        assert_eq!(
            parsed_em_only.primitives[0].textures.emissive_image,
            Some(0)
        );
        let em_decoded = parsed_em_only
            .build_emissive_image(0)
            .expect("decoded emissive image");
        assert_eq!(em_decoded.width, 2);
        assert_eq!(em_decoded.height, 2);
        assert_eq!(em_decoded.rgba8, emissive.rgba8);

        // 2. Full PBR + Emissive material (Albedo + Normal + ORM + Emissive = 4 images).
        let glb_full = encode_glb_with_pbr_and_emissive_textures(
            "pbr_plus_emissive",
            &mesh,
            &mat,
            Some(&pbr),
            Some(&emissive),
            None,
            None,
        );
        let parsed_full = parse_glb(&glb_full).expect("PBR + emissive GLB must parse");
        assert_eq!(parsed_full.images.len(), 4);
        assert_eq!(parsed_full.primitives[0].textures.emissive_image, Some(3));
        assert!(parsed_full.build_pbr_texture_set(0).is_some());
        assert_eq!(
            parsed_full.build_emissive_image(0).unwrap().rgba8,
            emissive.rgba8
        );

        // 3. Negative-scale mirrored winding detection (`det(M_3x3) < 0.0`):
        //    - root_unmirrored: scale [1, 1, 1] -> det = +1 -> false
        //    - parent_flip_x:   scale [-1, 1, 1] -> det = -1 -> true
        //    - child_double_flip under parent_flip_x: scale [1, -1, 1] -> det = (-1)*(-1) = +1 -> false!
        let scene_glb = encode_glb_scene(
            &[GlbSceneMeshInput {
                name: "pillar",
                mesh: &mesh,
                material: &mat,
            }],
            &[
                GlbSceneNodeInput {
                    name: "normal_node",
                    mesh_index: Some(0),
                    parent: None,
                    translation: [0.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                },
                GlbSceneNodeInput {
                    name: "mirrored_parent",
                    mesh_index: Some(0),
                    parent: None,
                    translation: [3.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [-1.5, 1.0, 1.0],
                },
                GlbSceneNodeInput {
                    name: "double_flipped_child",
                    mesh_index: Some(0),
                    parent: Some(1),
                    translation: [0.0, 2.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, -2.0, 1.0],
                },
            ],
        );
        let scene_parsed = parse_glb(&scene_glb).expect("scene GLB must parse");
        let instances = scene_parsed
            .resolve_scene_instances()
            .expect("resolve instances");
        assert_eq!(instances.len(), 3);
        assert_eq!(instances[0].node_name, "normal_node");
        assert!(!instances[0].is_mirrored_winding);
        assert_eq!(instances[1].node_name, "mirrored_parent");
        assert!(instances[1].is_mirrored_winding);
        assert_eq!(instances[2].node_name, "double_flipped_child");
        assert!(
            !instances[2].is_mirrored_winding,
            "two negative axes restore positive determinant (+3.0)"
        );
    }

    #[test]
    fn glb_khr_materials_unlit_and_khr_texture_transform_round_trip_cleanly() {
        let box_mesh = crate::geometry::generate_box([0.5, 0.5, 0.5]);
        let tex_set = PbrTextureSet {
            width: 2,
            height: 2,
            albedo_rgba8: [255, 255, 255, 255].repeat(4),
            normal_rgba8: [128, 128, 255, 255].repeat(4),
            orm_rgba8: [255, 128, 0, 255].repeat(4),
        };
        let mat = Material3d::unlit([0.2, 0.9, 0.6])
            .with_emissive([1.5, 0.25, 0.0])
            .with_uv_transform([2.0, -1.0], [0.25, 1.0]);
        let glb =
            encode_glb_with_textures("unlit_uv_xf", &box_mesh, &mat, Some(&tex_set), None, None);
        let parsed = parse_glb(&glb).expect("unlit + KHR_texture_transform GLB must parse");
        assert_eq!(parsed.primitives.len(), 1);
        let pmat = parsed.primitives[0].material;
        assert_eq!(pmat.style, ShadingStyle3d::Unlit);
        assert_eq!(pmat.uv_scale_xy, Some([2.0, -1.0]));
        assert_eq!(pmat.uv_offset, [0.25, 1.0]);
        assert_eq!(pmat.resolved_uv_scale_offset(), ([2.0, -1.0], [0.25, 1.0]));
    }
}
