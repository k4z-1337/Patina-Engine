//! GPU-free, pointer-width-clean `.glb` inspection summary shared by Patina Studio's `.glb`
//! Inspector tab, Entity Inspector preview card, and MCP `glb_inspect`.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeSet;

use engine_core::digest::sha256_hex;
use glam::{DMat4, DVec3};
use serde::Serialize;
use thiserror::Error;

use super::{
    AlphaMode3d, AuthoredGlb, DecodedGltfDocument, GltfDiagnostic, GltfError, check_glb_file_bytes,
    decode_authored_glb,
};
use crate::vertex::Aabb3d;

/// Maximum single-axis image dimension guaranteed by the WebGL2 fallback (`AGENTS.md`).
pub const WEBGL2_SAFE_IMAGE_DIMENSION: u32 = 2048;

/// Structured failure returned when a `.glb` file fails admission or container validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Error)]
#[error("{code} at {path}: {message}")]
pub struct GlbInspectFailure {
    /// Stable machine-readable error code.
    pub code: &'static str,
    /// Human- and agent-readable failure summary.
    pub message: Box<str>,
    /// Container or glTF JSON path where validation failed.
    pub path: Box<str>,
    /// Expected format, range, or policy ceiling.
    pub expected: Box<str>,
    /// Observed input description.
    pub got: Box<str>,
    /// Actionable repair hint.
    pub hint: &'static str,
}

impl GlbInspectFailure {
    /// Converts any [`GltfError`] from [`check_glb_file_bytes`] or [`decode_authored_glb`] into a
    /// structured [`GlbInspectFailure`].
    #[must_use]
    pub fn from_gltf_error(err: &GltfError) -> Self {
        if let Some(refusal) = err.authored_refusal() {
            return Self {
                code: refusal.code,
                message: refusal.to_string().into_boxed_str(),
                path: refusal.path.as_str().into(),
                expected: refusal.expected.into(),
                got: refusal.got.as_str().into(),
                hint: refusal.hint,
            };
        }
        match err {
            GltfError::InvalidGlbHeader(detail) => Self {
                code: "glb_invalid_header",
                message: err.to_string().into_boxed_str(),
                path: "header".into(),
                expected: "a valid binary glTF 2.0 (.glb) container header and chunk table".into(),
                got: detail.as_str().into(),
                hint: "Re-export the model as a complete binary glTF 2.0 (.glb) file.",
            },
            GltfError::JsonSyntax(detail) => Self {
                code: "gltf_json_invalid",
                message: err.to_string().into_boxed_str(),
                path: "chunks[0]".into(),
                expected: "valid glTF 2.0 JSON chunk".into(),
                got: detail.as_str().into(),
                hint: "Re-export the .glb from a compliant glTF 2.0 exporter.",
            },
            GltfError::UnsupportedVersion(ver) => Self {
                code: "gltf_version",
                message: err.to_string().into_boxed_str(),
                path: "asset.version".into(),
                expected: "2.0".into(),
                got: ver.as_str().into(),
                hint: "Export the asset as glTF 2.0.",
            },
            GltfError::UnsupportedImageMime(mime) => Self {
                code: "gltf_image_format",
                message: err.to_string().into_boxed_str(),
                path: "images".into(),
                expected: "image/png".into(),
                got: mime.as_str().into(),
                hint: "Embed PNG textures in the .glb before importing.",
            },
            GltfError::ExternalUriUnsupported(uri) => Self {
                code: "gltf_external_uri",
                message: err.to_string().into_boxed_str(),
                path: "buffers/images".into(),
                expected: "embedded binary buffer and PNG textures".into(),
                got: uri.as_str().into(),
                hint: "Pack external buffers and textures into a self-contained .glb.",
            },
            GltfError::InvalidReference(detail) => Self {
                code: "gltf_invalid_reference",
                message: err.to_string().into_boxed_str(),
                path: "document".into(),
                expected: "in-range table indices and byte spans".into(),
                got: detail.as_str().into(),
                hint: "Re-export the .glb and verify all bufferView, accessor, mesh, and node indices.",
            },
            GltfError::UnsupportedPrimitiveMode(mode) => Self {
                code: "gltf_primitive_mode",
                message: err.to_string().into_boxed_str(),
                path: "meshes".into(),
                expected: "TRIANGLES (mode 4)".into(),
                got: mode.to_string().into_boxed_str(),
                hint: "Triangulate all meshes before exporting the .glb.",
            },
            GltfError::UnsupportedAccessorFormat(detail) => Self {
                code: "gltf_accessor_format",
                message: err.to_string().into_boxed_str(),
                path: "accessors".into(),
                expected: "dense non-sparse glTF 2.0 vertex/index accessors".into(),
                got: detail.as_str().into(),
                hint: "Disable sparse accessors and unsupported attribute encodings on export.",
            },
            GltfError::Base64Decode(detail) => Self {
                code: "gltf_data_uri_invalid",
                message: err.to_string().into_boxed_str(),
                path: "buffers/images".into(),
                expected: "valid base64 data or binary GLB chunk".into(),
                got: detail.as_str().into(),
                hint: "Embed binary buffers and PNG images directly in the .glb BIN chunk.",
            },
            GltfError::ImageDecode(detail) => Self {
                code: "gltf_png_invalid",
                message: err.to_string().into_boxed_str(),
                path: "images".into(),
                expected: "valid embedded PNG image data within budget".into(),
                got: detail.as_str().into(),
                hint: "Re-encode corrupt or oversized embedded PNG textures.",
            },
            GltfError::NodeCycle(node) => Self {
                code: "gltf_node_cycle",
                message: err.to_string().into_boxed_str(),
                path: format!("nodes[{node}]").into_boxed_str(),
                expected: "an acyclic scene node hierarchy".into(),
                got: format!("cycle involving node {node}").into_boxed_str(),
                hint: "Remove cyclic parent-child links in the glTF node graph.",
            },
            GltfError::MultipleParents(node) => Self {
                code: "gltf_node_multiple_parents",
                message: err.to_string().into_boxed_str(),
                path: format!("nodes[{node}]").into_boxed_str(),
                expected: "a strict tree/forest where each node has at most one parent".into(),
                got: format!("node {node} referenced by multiple parents").into_boxed_str(),
                hint: "Duplicate shared child nodes instead of referencing one node under two parents.",
            },
            GltfError::LimitExceeded(detail) => Self {
                code: "gltf_limit_exceeded",
                message: err.to_string().into_boxed_str(),
                path: "document".into(),
                expected: "asset counts and sizes within Patina static GLB caps".into(),
                got: detail.as_str().into(),
                hint: "Split or simplify the model and reduce texture dimensions to fit policy caps.",
            },
            GltfError::Authored(_) | GltfError::UnsupportedTexCoord(_) => unreachable!(),
        }
    }
}

/// Axis-aligned 3D bounding box summary in right-handed Y-up metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GlbBoundsSummary {
    /// Minimum corner `[x, y, z]` in metres.
    pub min_m: [f32; 3],
    /// Maximum corner `[x, y, z]` in metres.
    pub max_m: [f32; 3],
    /// Geometric centre `[x, y, z]` in metres.
    pub center_m: [f32; 3],
    /// Non-negative extents `[dx, dy, dz]` in metres.
    pub size_m: [f32; 3],
}

impl GlbBoundsSummary {
    /// Converts finite `f64` min/max corners in metres into a finite-`f32` [`GlbBoundsSummary`],
    /// returning a structured `gltf_invalid_bounds` refusal if any corner, centre, or extent
    /// overflows finite `f32`.
    pub fn try_from_min_max_f64(
        min: DVec3,
        max: DVec3,
        path: &'static str,
    ) -> Result<Self, GlbInspectFailure> {
        let invalid = |got: &str| GlbInspectFailure {
            code: "gltf_invalid_bounds",
            message: format!("{path} exceeds finite f32 metre bounds").into_boxed_str(),
            path: path.into(),
            expected: "finite f32 min, max, center, and size extents".into(),
            got: got.into(),
            hint: "Scale down extreme vertex coordinates or node transforms so bounds fit finite f32.",
        };
        if !min.is_finite() || !max.is_finite() || min.x > max.x || min.y > max.y || min.z > max.z {
            return Err(invalid("empty or non-finite bounds"));
        }
        let center = (min + max) * 0.5;
        let size = max - min;
        let narrow3 = |v: DVec3| -> Result<[f32; 3], GlbInspectFailure> {
            // Checked immediately below for finite `f32` range (overflow rounds to ±inf).
            #[allow(clippy::cast_possible_truncation)]
            let arr = [v.x as f32, v.y as f32, v.z as f32];
            if arr.iter().all(|c| c.is_finite()) {
                Ok(arr)
            } else {
                Err(invalid("bounds or size overflowed f32"))
            }
        };
        let min_m = narrow3(min)?;
        let max_m = narrow3(max)?;
        let center_m = narrow3(center)?;
        let size_m = narrow3(size)?;
        Ok(Self {
            min_m,
            max_m,
            center_m,
            size_m,
        })
    }

    /// Converts a mesh/primitive [`Aabb3d`] into a finite-`f32` [`GlbBoundsSummary`].
    pub fn try_from_aabb(aabb: Aabb3d, path: &'static str) -> Result<Self, GlbInspectFailure> {
        if !aabb.is_valid() {
            return Err(GlbInspectFailure {
                code: "gltf_invalid_bounds",
                message: format!("{path} has empty or invalid AABB").into_boxed_str(),
                path: path.into(),
                expected: "valid finite AABB".into(),
                got: "empty or non-finite AABB".into(),
                hint: "Check vertex coordinates and triangle indices.",
            });
        }
        Self::try_from_min_max_f64(aabb.min.as_dvec3(), aabb.max.as_dvec3(), path)
    }
}

/// Bounding-sphere summary in metres.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GlbSphereSummary {
    /// Sphere centre `[x, y, z]` in metres.
    pub center_m: [f32; 3],
    /// Non-negative radius in metres.
    pub radius_m: f32,
}

/// Fixed-width aggregate counts and memory totals for an admitted `.glb`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GlbTotalsSummary {
    pub scene_roots: u32,
    pub nodes: u32,
    pub meshes: u32,
    pub primitives: u32,
    pub scene_instances: u32,
    pub vertices: u32,
    pub triangles: u32,
    pub scene_instanced_vertices: u32,
    pub scene_instanced_triangles: u32,
    pub materials: u32,
    pub images: u32,
    /// Total decoded RGBA8 image bytes as an exact decimal `u64` string.
    pub decoded_rgba_bytes: String,
    /// `true` when every embedded texture fits within `2048 × 2048` for the WebGL2 fallback.
    pub webgl2_2048_safe: bool,
}

/// One triangle primitive (submesh) inside a [`GlbMeshSummary`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GlbPrimitiveSummary {
    pub index: u32,
    pub triangles: u32,
    pub material_index: Option<u32>,
    pub bounds: GlbBoundsSummary,
}

/// One decoded mesh in [`GlbInspectionReport::meshes`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GlbMeshSummary {
    pub index: u32,
    pub name: Option<String>,
    pub vertices: u32,
    pub triangles: u32,
    pub index_type: &'static str,
    pub bounds: GlbBoundsSummary,
    pub bounding_sphere: GlbSphereSummary,
    pub primitives: Vec<GlbPrimitiveSummary>,
}

/// One authored material in [`GlbInspectionReport::materials`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GlbMaterialSummary {
    pub index: u32,
    pub name: Option<String>,
    /// Base color `[r, g, b, a]`: RGB channels in sRGB `[0, 1]` (matching `StandardMaterial3d::base_color`) and linear alpha `[0, 1]`.
    pub base_color_srgb: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    /// Emissive `[r, g, b]` in sRGB `[0, 1]` (matching `StandardMaterial3d::emissive`).
    pub emissive_srgb: [f32; 3],
    pub emissive_intensity: f32,
    pub alpha_mode: &'static str,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: bool,
    pub unlit: bool,
    pub base_color_image: Option<u32>,
    pub metallic_roughness_image: Option<u32>,
    pub normal_image: Option<u32>,
    pub occlusion_image: Option<u32>,
    pub emissive_image: Option<u32>,
}

/// One embedded PNG image in [`GlbInspectionReport::images`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GlbImageSummary {
    pub index: u32,
    pub width: u32,
    pub height: u32,
    /// Decoded RGBA8 byte count (`width * height * 4`) as an exact decimal `u64` string.
    pub rgba_bytes: String,
    pub webgl2_2048_safe: bool,
}

/// One node in [`GlbInspectionReport::nodes`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GlbNodeSummary {
    pub index: u32,
    pub name: Option<String>,
    pub parent: Option<u32>,
    pub children: Vec<u32>,
    pub mesh_index: Option<u32>,
    pub translation_m: [f32; 3],
    pub rotation_xyzw: [f32; 4],
    pub scale: [f32; 3],
    pub mirrored_winding: bool,
}

/// Complete fixed-width inspection report for an admitted static `.glb` asset.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GlbInspectionReport {
    /// Raw `.glb` file length in bytes as an exact decimal `u64` string.
    pub file_bytes: String,
    /// Lowercase SHA-256 hex digest of the `.glb` bytes.
    pub sha256: String,
    /// Always `true` on an admitted report.
    pub admitted: bool,
    pub totals: GlbTotalsSummary,
    /// Combined world-space AABB in metres across all mesh nodes reachable from `scene_roots`.
    pub scene_bounds: Option<GlbBoundsSummary>,
    pub meshes: Vec<GlbMeshSummary>,
    pub materials: Vec<GlbMaterialSummary>,
    pub images: Vec<GlbImageSummary>,
    pub nodes: Vec<GlbNodeSummary>,
    pub diagnostics: Vec<GltfDiagnostic>,
}

fn to_u32(value: usize, label: &'static str) -> Result<u32, GlbInspectFailure> {
    u32::try_from(value).map_err(|_| GlbInspectFailure {
        code: "gltf_limit_exceeded",
        message: format!("{label} exceeds u32::MAX").into_boxed_str(),
        path: label.into(),
        expected: "count fitting in u32".into(),
        got: value.to_string().into_boxed_str(),
        hint: "Split or simplify the .glb asset.",
    })
}

fn to_u64(value: usize, label: &'static str) -> Result<u64, GlbInspectFailure> {
    u64::try_from(value).map_err(|_| GlbInspectFailure {
        code: "glb_file_too_large",
        message: format!("{label} exceeds u64::MAX").into_boxed_str(),
        path: label.into(),
        expected: "byte count fitting in u64".into(),
        got: "more than u64::MAX".into(),
        hint: "Export a smaller self-contained .glb.",
    })
}

fn checked_add_u32(a: u32, b: u32, label: &'static str) -> Result<u32, GlbInspectFailure> {
    a.checked_add(b).ok_or_else(|| GlbInspectFailure {
        code: "gltf_limit_exceeded",
        message: format!("{label} overflowed u32").into_boxed_str(),
        path: label.into(),
        expected: "cumulative count fitting in u32".into(),
        got: format!("{a} + {b}").into_boxed_str(),
        hint: "Split or simplify the .glb asset.",
    })
}

/// Validates, decodes, and summarizes `bytes` as an authored static `.glb`, returning both the
/// decoded [`AuthoredGlb`] (for preview rendering) and its fixed-width [`GlbInspectionReport`].
pub fn inspect_authored_glb_with_document(
    bytes: &[u8],
) -> Result<(AuthoredGlb, GlbInspectionReport), GlbInspectFailure> {
    let raw_len = to_u64(bytes.len(), "file")?;
    check_glb_file_bytes(raw_len).map_err(|e| GlbInspectFailure::from_gltf_error(&e))?;
    let authored =
        decode_authored_glb(bytes).map_err(|e| GlbInspectFailure::from_gltf_error(&e))?;
    let sha256 = sha256_hex(bytes);
    let report = summarize_authored_glb(&authored, raw_len, sha256)?;
    Ok((authored, report))
}

/// Validates, decodes, and summarizes `bytes` into a fixed-width [`GlbInspectionReport`].
pub fn inspect_authored_glb(bytes: &[u8]) -> Result<GlbInspectionReport, GlbInspectFailure> {
    inspect_authored_glb_with_document(bytes).map(|(_, report)| report)
}

/// Builds a [`GlbInspectionReport`] from an already-admitted [`AuthoredGlb`].
pub fn summarize_authored_glb(
    authored: &AuthoredGlb,
    file_bytes: u64,
    sha256: String,
) -> Result<GlbInspectionReport, GlbInspectFailure> {
    let doc = &authored.document;

    let authored_mat_count = doc.authored_material_count.min(doc.materials.len());

    let mut total_primitives: u32 = 0;
    let mut total_vertices: u32 = 0;
    let mut total_triangles: u32 = 0;
    let mut meshes = Vec::with_capacity(doc.meshes.len());

    for (mi, mesh) in doc.meshes.iter().enumerate() {
        let mesh_index = to_u32(mi, "meshes")?;
        let mesh_verts = to_u32(mesh.vertices.len(), "meshes.vertices")?;
        let mesh_tris = to_u32(mesh.indices.triangle_count(), "meshes.triangles")?;
        let prim_count = to_u32(mesh.submeshes.len(), "meshes.primitives")?;
        total_primitives = checked_add_u32(total_primitives, prim_count, "totals.primitives")?;
        total_vertices = checked_add_u32(total_vertices, mesh_verts, "totals.vertices")?;
        total_triangles = checked_add_u32(total_triangles, mesh_tris, "totals.triangles")?;

        let mat_palette = doc.mesh_material_indices.get(mi);
        let mut primitives = Vec::with_capacity(mesh.submeshes.len());
        for (pi, sub) in mesh.submeshes.iter().enumerate() {
            let prim_index = to_u32(pi, "primitives")?;
            let material_index = match mat_palette.and_then(|p| p.get(sub.material_slot)).copied() {
                Some(mat_idx) if mat_idx < authored_mat_count => {
                    Some(to_u32(mat_idx, "primitives.material")?)
                }
                _ => None,
            };
            primitives.push(GlbPrimitiveSummary {
                index: prim_index,
                triangles: sub.index_count / 3,
                material_index,
                bounds: GlbBoundsSummary::try_from_aabb(sub.aabb, "primitives.bounds")?,
            });
        }

        meshes.push(GlbMeshSummary {
            index: mesh_index,
            name: mesh.label.clone(),
            vertices: mesh_verts,
            triangles: mesh_tris,
            index_type: if mesh.indices.is_u16() { "u16" } else { "u32" },
            bounds: GlbBoundsSummary::try_from_aabb(mesh.aabb, "meshes.bounds")?,
            bounding_sphere: GlbSphereSummary {
                center_m: mesh.bounding_sphere.center.to_array(),
                radius_m: mesh.bounding_sphere.radius,
            },
            primitives,
        });
    }

    let mut materials = Vec::with_capacity(authored_mat_count);
    for (mati, dm) in doc.materials.iter().take(authored_mat_count).enumerate() {
        let index = to_u32(mati, "materials")?;
        let m = &dm.material;
        let (alpha_mode, alpha_cutoff) = match m.alpha_mode {
            AlphaMode3d::Opaque => ("opaque", None),
            AlphaMode3d::Mask(cutoff) => ("mask", Some(cutoff)),
            AlphaMode3d::Blend => ("blend", None),
        };
        let map_img = |opt: Option<usize>| -> Result<Option<u32>, GlbInspectFailure> {
            opt.map(|i| to_u32(i, "materials.image")).transpose()
        };
        materials.push(GlbMaterialSummary {
            index,
            name: m.label.clone(),
            base_color_srgb: [
                m.base_color.r,
                m.base_color.g,
                m.base_color.b,
                m.base_color.a,
            ],
            metallic: m.metallic,
            roughness: m.roughness,
            normal_scale: m.normal_scale,
            occlusion_strength: m.occlusion_strength,
            emissive_srgb: [m.emissive.r, m.emissive.g, m.emissive.b],
            emissive_intensity: m.emissive_intensity,
            alpha_mode,
            alpha_cutoff,
            double_sided: m.double_sided,
            unlit: m.unlit,
            base_color_image: map_img(dm.base_color_image)?,
            metallic_roughness_image: map_img(dm.metallic_roughness_image)?,
            normal_image: map_img(dm.normal_image)?,
            occlusion_image: map_img(dm.occlusion_image)?,
            emissive_image: map_img(dm.emissive_image)?,
        });
    }

    let mut decoded_rgba_bytes: u64 = 0;
    let mut webgl2_2048_safe = true;
    let mut images = Vec::with_capacity(doc.images.len());
    for (ii, img) in doc.images.iter().enumerate() {
        let index = to_u32(ii, "images")?;
        let rgba_len = to_u64(img.rgba8.len(), "images.rgba8")?;
        decoded_rgba_bytes =
            decoded_rgba_bytes
                .checked_add(rgba_len)
                .ok_or_else(|| GlbInspectFailure {
                    code: "gltf_limit_exceeded",
                    message: "cumulative decoded RGBA bytes overflowed u64".into(),
                    path: "images".into(),
                    expected: "decoded RGBA bytes fitting in u64".into(),
                    got: "overflow".into(),
                    hint: "Reduce embedded texture count or dimensions.",
                })?;
        let safe =
            img.width <= WEBGL2_SAFE_IMAGE_DIMENSION && img.height <= WEBGL2_SAFE_IMAGE_DIMENSION;
        if !safe {
            webgl2_2048_safe = false;
        }
        images.push(GlbImageSummary {
            index,
            width: img.width,
            height: img.height,
            rgba_bytes: rgba_len.to_string(),
            webgl2_2048_safe: safe,
        });
    }

    let mut nodes = Vec::with_capacity(doc.nodes.len());
    for (ni, node) in doc.nodes.iter().enumerate() {
        let index = to_u32(ni, "nodes")?;
        let parent = node.parent.map(|p| to_u32(p, "nodes.parent")).transpose()?;
        let mut children = Vec::with_capacity(node.children.len());
        for &ch in &node.children {
            children.push(to_u32(ch, "nodes.children")?);
        }
        let mesh_index = node
            .mesh_index
            .map(|m| to_u32(m, "nodes.mesh"))
            .transpose()?;
        let tf = node.local_transform;
        nodes.push(GlbNodeSummary {
            index,
            name: node.name.clone(),
            parent,
            children,
            mesh_index,
            translation_m: tf.position.to_array(),
            rotation_xyzw: tf.rotation.to_array(),
            scale: tf.scale.to_array(),
            mirrored_winding: node.mirrored_winding,
        });
    }

    // Walk reachable scene nodes in deterministic pre-order from `scene_roots`, accumulating
    // world-space AABB bounds in `f64` so `f32` overflow on transformed instances is caught
    // explicitly instead of silently returning `scene_bounds: None`.
    let mut stack: Vec<usize> = doc.scene_roots.iter().copied().rev().collect();
    let mut visited = BTreeSet::new();
    let mut scene_min = DVec3::splat(f64::INFINITY);
    let mut scene_max = DVec3::splat(f64::NEG_INFINITY);
    let mut has_scene_bounds = false;
    let mut scene_instances: u32 = 0;
    let mut scene_instanced_vertices: u32 = 0;
    let mut scene_instanced_triangles: u32 = 0;

    while let Some(node_idx) = stack.pop() {
        if !visited.insert(node_idx) {
            continue;
        }
        let Some(node) = doc.nodes.get(node_idx) else {
            continue;
        };
        if let Some(mesh_idx) = node.mesh_index
            && let Some(mesh) = doc.meshes.get(mesh_idx)
        {
            let prims = to_u32(mesh.submeshes.len(), "scene.instances")?;
            let verts = to_u32(mesh.vertices.len(), "scene.vertices")?;
            let tris = to_u32(mesh.indices.triangle_count(), "scene.triangles")?;
            scene_instances = checked_add_u32(scene_instances, prims, "totals.scene_instances")?;
            scene_instanced_vertices = checked_add_u32(
                scene_instanced_vertices,
                verts,
                "totals.scene_instanced_vertices",
            )?;
            scene_instanced_triangles = checked_add_u32(
                scene_instanced_triangles,
                tris,
                "totals.scene_instanced_triangles",
            )?;
            if !mesh.aabb.is_valid() {
                return Err(GlbInspectFailure {
                    code: "gltf_invalid_bounds",
                    message: format!("meshes[{mesh_idx}] has invalid local AABB").into_boxed_str(),
                    path: "scene_bounds".into(),
                    expected: "valid finite mesh bounds".into(),
                    got: "invalid AABB".into(),
                    hint: "Check vertex positions and triangle indices.",
                });
            }
            let lo = mesh.aabb.min.as_dvec3();
            let hi = mesh.aabb.max.as_dvec3();
            let world_m = DMat4::from_cols_array(&node.world_matrix.to_cols_array().map(f64::from));
            for corner in [
                DVec3::new(lo.x, lo.y, lo.z),
                DVec3::new(hi.x, lo.y, lo.z),
                DVec3::new(lo.x, hi.y, lo.z),
                DVec3::new(hi.x, hi.y, lo.z),
                DVec3::new(lo.x, lo.y, hi.z),
                DVec3::new(hi.x, lo.y, hi.z),
                DVec3::new(lo.x, hi.y, hi.z),
                DVec3::new(hi.x, hi.y, hi.z),
            ] {
                let w = world_m.transform_point3(corner);
                if !w.is_finite() {
                    return Err(GlbInspectFailure {
                        code: "gltf_invalid_bounds",
                        message: format!(
                            "nodes[{node_idx}] world-transformed bounds are non-finite"
                        )
                        .into_boxed_str(),
                        path: "scene_bounds".into(),
                        expected: "finite f32 world-space bounds".into(),
                        got: "non-finite world corner".into(),
                        hint: "Reduce node transform scale or translation.",
                    });
                }
                scene_min = scene_min.min(w);
                scene_max = scene_max.max(w);
            }
            has_scene_bounds = true;
        }
        for &child in node.children.iter().rev() {
            stack.push(child);
        }
    }

    let scene_bounds = if has_scene_bounds {
        Some(GlbBoundsSummary::try_from_min_max_f64(
            scene_min,
            scene_max,
            "scene_bounds",
        )?)
    } else {
        None
    };

    let totals = GlbTotalsSummary {
        scene_roots: to_u32(doc.scene_roots.len(), "scene_roots")?,
        nodes: to_u32(doc.nodes.len(), "nodes")?,
        meshes: to_u32(doc.meshes.len(), "meshes")?,
        primitives: total_primitives,
        scene_instances,
        vertices: total_vertices,
        triangles: total_triangles,
        scene_instanced_vertices,
        scene_instanced_triangles,
        materials: to_u32(authored_mat_count, "materials")?,
        images: to_u32(doc.images.len(), "images")?,
        decoded_rgba_bytes: decoded_rgba_bytes.to_string(),
        webgl2_2048_safe,
    };

    Ok(GlbInspectionReport {
        file_bytes: file_bytes.to_string(),
        sha256,
        admitted: true,
        totals,
        scene_bounds,
        meshes,
        materials,
        images,
        nodes,
        diagnostics: authored.diagnostics.clone(),
    })
}

/// Extracts a deterministic, bounded set of world-space wireframe line segments (in metres) from
/// reachable scene nodes for GPU-free 3D preview rendering in Patina Studio's `.glb` Inspector.
#[must_use]
pub fn extract_wireframe_segments(
    doc: &DecodedGltfDocument,
    max_segments: u32,
) -> Vec<([f32; 3], [f32; 3], u32)> {
    let Ok(cap) = usize::try_from(max_segments) else {
        return Vec::new();
    };
    if cap == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(cap.min(1024));
    let mut stack: Vec<usize> = doc.scene_roots.iter().copied().rev().collect();
    let mut visited = BTreeSet::new();

    while let Some(node_idx) = stack.pop() {
        if out.len() >= cap {
            break;
        }
        if !visited.insert(node_idx) {
            continue;
        }
        let Some(node) = doc.nodes.get(node_idx) else {
            continue;
        };
        if let Some(mesh_idx) = node.mesh_index
            && let Some(mesh) = doc.meshes.get(mesh_idx)
        {
            let mesh_tag = u32::try_from(mesh_idx).unwrap_or(0);
            for sub in &mesh.submeshes {
                if out.len() >= cap {
                    break;
                }
                let mut seen_edges = BTreeSet::new();
                let tri_count = sub.index_count / 3;
                let stride = (tri_count / 512).max(1);
                let mut t = 0_u32;
                while t < tri_count && out.len() < cap {
                    let base = sub.first_index.saturating_add(t.saturating_mul(3));
                    if let (Ok(i0), Ok(i1), Ok(i2)) = (
                        usize::try_from(base),
                        usize::try_from(base.saturating_add(1)),
                        usize::try_from(base.saturating_add(2)),
                    ) && let (Some(r0), Some(r1), Some(r2)) = (
                        mesh.indices.get_u32(i0),
                        mesh.indices.get_u32(i1),
                        mesh.indices.get_u32(i2),
                    ) {
                        let resolve = |raw: u32| -> Option<usize> {
                            let idx = i64::from(raw) + i64::from(sub.base_vertex);
                            usize::try_from(idx).ok()
                        };
                        if let (Some(v0), Some(v1), Some(v2)) =
                            (resolve(r0), resolve(r1), resolve(r2))
                            && let (Some(p0), Some(p1), Some(p2)) = (
                                mesh.vertices.get(v0),
                                mesh.vertices.get(v1),
                                mesh.vertices.get(v2),
                            )
                        {
                            let w0 = node
                                .world_matrix
                                .transform_point3(glam::Vec3::from_array(p0.position))
                                .to_array();
                            let w1 = node
                                .world_matrix
                                .transform_point3(glam::Vec3::from_array(p1.position))
                                .to_array();
                            let w2 = node
                                .world_matrix
                                .transform_point3(glam::Vec3::from_array(p2.position))
                                .to_array();
                            for ((a_id, a_pt), (b_id, b_pt)) in [
                                ((v0, w0), (v1, w1)),
                                ((v1, w1), (v2, w2)),
                                ((v2, w2), (v0, w0)),
                            ] {
                                if out.len() >= cap {
                                    break;
                                }
                                let key = if a_id <= b_id {
                                    (a_id, b_id)
                                } else {
                                    (b_id, a_id)
                                };
                                if seen_edges.insert(key) {
                                    out.push((a_pt, b_pt, mesh_tag));
                                }
                            }
                        }
                    }
                    t = t.saturating_add(stride);
                }
            }
        }
        for &child in node.children.iter().rev() {
            stack.push(child);
        }
    }
    out
}
