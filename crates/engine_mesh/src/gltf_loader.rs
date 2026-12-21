//! Pure-Rust `#![forbid(unsafe_code)]` binary glTF 2.0 (`.glb`) loader & `.glb` fixture builder
//! (`ADR-0010` §3.2 Milestones `M1` & `M3` untrusted-input defense).
//!
//! ### Untrusted-Input Architecture (`M3` R3)
//! 1. **Zero `serde_json::Value` DOM & Shared Mid-Stream `DeserializeSeed` Budgets:** Deserializes
//!    directly into compact typed structs using `serde::de::IgnoredAny` for `extras`, `extensions`,
//!    and unknown keys, per-array `BoundedSeqSeed` caps, and document-wide shared counters
//!    (`ParseBudget`: `scenes[*].nodes + nodes[*].children <= MAX_GLTF_NODES`,
//!    `meshes[*].primitives <= MAX_GLTF_TOTAL_PRIMITIVES`) that abort mid-stream before allocating
//!    excess elements, preceded by an `O(N)` quote-aware JSON nesting-depth scan.
//! 2. **Checked indexing:** Read nonnegative integers as `u64` and use `usize::try_from`
//!    for in-memory offsets and indices. Material, texture and image references retain the source
//!    integer until checked against their bounded tables, including on 32-bit targets.
//! 3. **Zero-Copy BIN, Exact `byteLength` Slicing & Single Hoisted Count-Only Pre-Pass:** Borrows
//!    `&bin[..buffers[0].byteLength]` without copying, rejects `"sparse"` (including `"sparse": null`),
//!    distinguishes `NodeCycle` from `MultipleParents` DAGs, and validates all bufferView, accessor,
//!    material, cumulative primitive/vertex/index/submesh-instance/instanced-draw-work, and PNG
//!    chunk-framing + `MAX_GLTF_TOTAL_PNG_INPUT_BYTES` (`32 MiB`) budgets in Stage 1 **before**
//!    decoding any PNG pixels or allocating vertex/index buffers.
//! 4. **Span-Keyed PNG Deduplication, Pre-Decode Chunk-Header Walk & Direct Geometry Streaming:**
//!    Validates PNG chunk framing via [`engine_assets::validate_png_chunk_framing`] (`<= 64 KiB`
//!    ancillary chunks, `<= 64` ancillary chunks, `<= 8,256` total chunks), deduplicates Stage 1 &
//!    Stage 2 PNG work by `(buffer, byteOffset, byteLength)` span, returns RGBA8 buffers zero-copy,
//!    and streams geometry directly into exact-capacity `merged_vertices` / `merged_indices` `Vec`s.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use engine_assets::{Asset, AssetDecodeError, AssetServer, Handle, ImageAsset};
use engine_core::{Color, Transform};
use glam::{Mat4, Quat, Vec3};
use serde::Deserialize;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use thiserror::Error;

use super::material::{
    AlphaMode3d, StandardMaterial3d, linear_channel_to_srgb, srgb_channel_to_linear,
};
use super::vertex::{
    Aabb3d, MeshAsset, SubMesh3d, Vertex3d, compute_mikktspace_tangents, compute_smooth_normals,
    is_mirrored_winding,
};

mod authored;
pub mod inspect;

pub use authored::{
    AuthoredGlb, GltfDiagnostic, GltfRefusal, MAX_GLB_FILE_BYTES, check_glb_file_bytes,
    decode_authored_glb,
};
pub use inspect::{
    GlbBoundsSummary, GlbImageSummary, GlbInspectFailure, GlbInspectionReport, GlbMaterialSummary,
    GlbMeshSummary, GlbNodeSummary, GlbPrimitiveSummary, GlbSphereSummary, GlbTotalsSummary,
    WEBGL2_SAFE_IMAGE_DIMENSION, extract_wireframe_segments, inspect_authored_glb,
    inspect_authored_glb_with_document, summarize_authored_glb,
};

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const GLB_CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

const COMP_U8: u64 = 5121;
const COMP_U16: u64 = 5123;
const COMP_U32: u64 = 5125;
const COMP_F32: u64 = 5126;
const MODE_TRIANGLES: u64 = 4;

const LIMIT_ERR_TAG: &str = "__PATINA_GLTF_LIMIT__:";
const REF_ERR_TAG: &str = "__PATINA_GLTF_REF__:";

/// Maximum `.glb` JSON chunk size (`16 MiB`).
pub const MAX_GLTF_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Maximum JSON bracket/brace nesting depth (`64`), checked in `O(N)` before `serde_json` runs.
pub const MAX_GLTF_JSON_DEPTH: usize = 64;
/// Maximum cumulative buffer payload across a `.glb` (`128 MiB`).
pub const MAX_GLTF_BUFFER_BYTES: usize = 128 * 1024 * 1024;
/// Maximum scene definitions per `.glb` (`64`).
pub const MAX_GLTF_SCENES: usize = 64;
/// Maximum buffer definitions per `.glb` (`16`).
pub const MAX_GLTF_BUFFERS: usize = 16;
/// Maximum bufferView definitions per `.glb` (`16,384`).
pub const MAX_GLTF_BUFFER_VIEWS: usize = 16_384;
/// Maximum accessor definitions per `.glb` (`16,384`).
pub const MAX_GLTF_ACCESSORS: usize = 16_384;
/// Maximum image definitions per `.glb` (`1,024`).
pub const MAX_GLTF_IMAGES: usize = 1_024;
/// Maximum texture definitions per `.glb` (`2,048`).
pub const MAX_GLTF_TEXTURES: usize = 2_048;
/// Maximum sampler definitions per `.glb` (`512`).
pub const MAX_GLTF_SAMPLERS: usize = 512;
/// Maximum material definitions per `.glb` (`2,048`).
pub const MAX_GLTF_MATERIALS: usize = 2_048;
/// Maximum scene-graph node count and cumulative `scenes[*].nodes + nodes[*].children` links (`4,096`).
pub const MAX_GLTF_NODES: usize = 4_096;
/// Maximum scene-graph parent-to-leaf nesting depth (`256`, evaluated iteratively on the heap).
pub const MAX_GLTF_HIERARCHY_DEPTH: usize = 256;
/// Maximum mesh definitions per `.glb` (`1,024`).
pub const MAX_GLTF_MESHES: usize = 1_024;
/// Maximum primitives per mesh (`256`).
pub const MAX_GLTF_PRIMITIVES_PER_MESH: usize = 256;
/// Maximum cumulative primitives across all meshes in one `.glb` (`2,048`).
pub const MAX_GLTF_TOTAL_PRIMITIVES: usize = 2_048;
/// Maximum vertices in a single glTF primitive (`1,000,000`).
pub const MAX_GLTF_VERTICES_PER_PRIMITIVE: usize = 1_000_000;
/// Maximum cumulative decoded vertices across all primitives in one `.glb` (`2,000,000`).
pub const MAX_GLTF_TOTAL_VERTICES: usize = 2_000_000;
/// Maximum triangle indices in a single glTF primitive (`3,000,000`).
pub const MAX_GLTF_INDICES_PER_PRIMITIVE: usize = 3_000_000;
/// Maximum cumulative decoded triangle indices across all primitives in one `.glb` (`6,000,000`).
pub const MAX_GLTF_TOTAL_INDICES: usize = 6_000_000;
/// Maximum cumulative submesh draw instances across all scene-graph nodes (`16,384`).
pub const MAX_GLTF_SCENE_SUBMESH_INSTANCES: usize = 16_384;
/// Maximum cumulative instanced vertex work across all mesh-bearing scene nodes (`4,000,000`).
pub const MAX_GLTF_SCENE_INSTANCED_VERTICES: usize = 4_000_000;
/// Maximum cumulative instanced triangle-index draw work across all mesh-bearing scene nodes (`12,000,000`).
pub const MAX_GLTF_SCENE_INSTANCED_INDICES: usize = 12_000_000;
/// Maximum PNG width or height in texels (`4,096`), checked via `IHDR` before decoding.
pub const MAX_GLTF_IMAGE_DIMENSION: u32 = 4_096;
/// Maximum decoded RGBA8 byte footprint for a single image (`64 MiB`).
pub const MAX_GLTF_IMAGE_RGBA_BYTES: usize = 64 * 1024 * 1024;
/// Maximum cumulative decoded RGBA8 byte footprint across all images in one `.glb` (`128 MiB`).
pub const MAX_GLTF_TOTAL_IMAGE_BYTES: usize = 128 * 1024 * 1024;
/// Maximum cumulative raw PNG input bytes charged across all `images[]` entries before deduplication (`32 MiB`).
pub const MAX_GLTF_TOTAL_PNG_INPUT_BYTES: usize = 32 * 1024 * 1024;
/// Maximum cumulative PNG container chunks charged across all `images[]` entries (`16,384`).
pub const MAX_GLTF_TOTAL_PNG_CHUNKS: usize = 16_384;
/// Maximum byte length of a single identifier/label string (`name`, `mimeType`, `version`).
const MAX_GLTF_SHORT_STRING_BYTES: usize = 4_096;
/// Maximum byte length of sanitized error diagnostics (`<= 200 B` for serde errors).
const MAX_SERDE_ERROR_MESSAGE_BYTES: usize = 180;

/// Typed errors raised while decoding a `.glb` asset (`ADR-0010` §3.2).
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GltfError {
    /// Truncated or invalid `.glb` binary container header or chunk.
    #[error("invalid GLB binary container: {0}")]
    InvalidGlbHeader(String),
    /// Malformed JSON chunk or unexpected JSON field type.
    #[error("glTF JSON syntax error: {0}")]
    JsonSyntax(String),
    /// Unsupported or missing glTF `asset.version` (expected `"2.0"` / `2.x`).
    #[error("unsupported glTF asset version: {0}")]
    UnsupportedVersion(String),
    /// Non-PNG image MIME type encountered (Slice 1 supports `image/png` only).
    #[error("unsupported glTF image MIME type `{0}` (Slice 1 supports embedded image/png only)")]
    UnsupportedImageMime(String),
    /// External `.bin` or image file URI encountered (`AssetServer::load_with_decoder` is single-file).
    #[error("external glTF URI `{0}` is unsupported (pack a self-contained .glb with PNGs)")]
    ExternalUriUnsupported(String),
    /// Missing or out-of-range buffer / bufferView / accessor / mesh / node / scene reference.
    #[error("invalid glTF index or byte range: {0}")]
    InvalidReference(String),
    /// Unsupported primitive topology mode (Slice 1 supports `TRIANGLES`, mode `4`).
    #[error("unsupported glTF primitive mode {0} (expected TRIANGLES = 4)")]
    UnsupportedPrimitiveMode(u64),
    /// Unsupported accessor componentType, element type, or `sparse` accessor.
    #[error("unsupported glTF accessor format: {0}")]
    UnsupportedAccessorFormat(String),
    /// Invalid RFC 4648 Base64 `data:` URI.
    #[error("glTF data URI base64 decode failed: {0}")]
    Base64Decode(String),
    /// Embedded PNG failed to decode.
    #[error("glTF PNG image decode failed: {0}")]
    ImageDecode(String),
    /// Node hierarchy contains a directed cycle.
    #[error("glTF node hierarchy contains a cycle involving node {0}")]
    NodeCycle(usize),
    /// Node hierarchy is a multi-parent DAG rather than a strict forest/tree (`ADR-0010` §3.2).
    #[error("glTF node hierarchy assigns multiple parents to node {0} (must be a strict tree)")]
    MultipleParents(usize),
    /// Asset exceeds a safety / memory / hierarchy-depth cap (`MAX_GLTF_*`).
    #[error("glTF resource limit exceeded: {0}")]
    LimitExceeded(String),
    /// A source uses content outside the supported static scene subset.
    #[error(transparent)]
    Authored(Box<GltfRefusal>),
    /// A material selects texture coordinates other than the supported TEXCOORD_0.
    #[error(transparent)]
    UnsupportedTexCoord(Box<GltfRefusal>),
}

/// Backwards-compatible alias for [`GltfError`].
pub type GltfLoadError = GltfError;

/// Deterministic work counters recorded during [`decode_glb_bytes_with_stats`] (`ADR-0010` §3.2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GltfDecodeStats {
    /// Number of unique PNG streams actually decoded by `png::Decoder` after span deduplication.
    pub unique_png_decodes: usize,
    /// Cumulative raw PNG input bytes charged across all `images[]` entries pre-deduplication.
    pub total_png_input_bytes: usize,
    /// Cumulative instanced vertex work across all mesh-bearing scene nodes.
    pub scene_instanced_vertices: usize,
    /// Cumulative instanced index work across all mesh-bearing scene nodes.
    pub scene_instanced_indices: usize,
}

/// Decoded material parameters and image-table indices prior to [`AssetServer`] registration.
#[derive(Debug, Clone)]
pub struct DecodedGltfMaterial {
    /// Material scalar parameters.
    pub material: StandardMaterial3d,
    /// Optional index into [`DecodedGltfDocument::images`] for `base_color_texture`.
    pub base_color_image: Option<usize>,
    /// Optional index into [`DecodedGltfDocument::images`] for `metallic_roughness_texture`.
    pub metallic_roughness_image: Option<usize>,
    /// Optional index into [`DecodedGltfDocument::images`] for `normal_texture`.
    pub normal_image: Option<usize>,
    /// Optional index into [`DecodedGltfDocument::images`] for `occlusion_texture`.
    pub occlusion_image: Option<usize>,
    /// Optional index into [`DecodedGltfDocument::images`] for `emissive_texture`.
    pub emissive_image: Option<usize>,
}

/// One node in a glTF 2.0 scene graph with local TRS [`Transform`], exact `local_matrix`,
/// propagated `world_matrix`, and precomputed [`Self::mirrored_winding`] flag (`ADR-0010` §3.2).
#[derive(Debug, Clone)]
pub struct GltfNode {
    /// Optional authored node name.
    pub name: Option<String>,
    /// Best-fit local TRS transform relative to `parent`.
    pub local_transform: Transform,
    /// Exact local 4×4 matrix from authored `"matrix"` or TRS.
    pub local_matrix: Mat4,
    /// Propagated world 4×4 matrix from scene root (`parent_world * local_matrix`).
    pub world_matrix: Mat4,
    /// `true` when `is_mirrored_winding(world_matrix)` (`det(M_3x3) < 0.0`, requiring `FrontFace::Cw`).
    pub mirrored_winding: bool,
    /// Parent node index (`None` for root nodes).
    pub parent: Option<usize>,
    /// Child node indices.
    pub children: Vec<usize>,
    /// Optional index into [`DecodedGltfDocument::meshes`].
    pub mesh_index: Option<usize>,
}

/// GPU-free decoded `.glb` payload (usable on worker threads or inside `AssetServer::load_with_decoder`).
#[derive(Debug, Clone)]
pub struct DecodedGltfDocument {
    /// Decoded `RGBA8` PNG images.
    pub images: Vec<ImageAsset>,
    /// Decoded materials + image index links.
    pub materials: Vec<DecodedGltfMaterial>,
    /// Number of materials explicitly authored in the source glTF `materials` array (excluding
    /// any loader-synthesized fallback material for primitives without a material index).
    pub authored_material_count: usize,
    /// Decoded multi-submesh [`MeshAsset`]s.
    pub meshes: Vec<MeshAsset>,
    /// For each mesh `m`, maps `SubMesh3d::material_slot` -> index into `self.materials`.
    pub mesh_material_indices: Vec<Vec<usize>>,
    /// Scene graph nodes with propagated `world_matrix` and `mirrored_winding`.
    pub nodes: Vec<GltfNode>,
    /// Root node indices of the active scene.
    pub scene_roots: Vec<usize>,
}

impl Asset for DecodedGltfDocument {}

/// Registered glTF 2.0 scene asset holding live [`Handle`]s in [`AssetServer`].
#[derive(Debug, Clone)]
pub struct GltfSceneAsset {
    /// Registered image handles.
    pub images: Vec<Handle<ImageAsset>>,
    /// Registered material handles.
    pub materials: Vec<Handle<StandardMaterial3d>>,
    /// Registered mesh handles.
    pub meshes: Vec<Handle<MeshAsset>>,
    /// Per-mesh material handle list indexed by `SubMesh3d::material_slot`.
    pub mesh_materials: Vec<Vec<Handle<StandardMaterial3d>>>,
    /// Scene graph nodes with propagated `world_matrix` and `mirrored_winding`.
    pub nodes: Vec<GltfNode>,
    /// Root node indices of the active scene.
    pub scene_roots: Vec<usize>,
}

impl Asset for GltfSceneAsset {}

impl DecodedGltfDocument {
    /// Registers all decoded images, materials, and meshes into `assets`.
    pub fn register(self, assets: &mut AssetServer) -> GltfSceneAsset {
        let mut images: Vec<Handle<ImageAsset>> = Vec::with_capacity(self.images.len());
        for img in self.images {
            images.push(assets.insert(img));
        }
        let mut materials: Vec<Handle<StandardMaterial3d>> =
            Vec::with_capacity(self.materials.len());
        for mut dm in self.materials {
            dm.material.base_color_texture =
                dm.base_color_image.and_then(|i| images.get(i).cloned());
            dm.material.metallic_roughness_texture = dm
                .metallic_roughness_image
                .and_then(|i| images.get(i).cloned());
            dm.material.normal_texture = dm.normal_image.and_then(|i| images.get(i).cloned());
            dm.material.occlusion_texture = dm.occlusion_image.and_then(|i| images.get(i).cloned());
            dm.material.emissive_texture = dm.emissive_image.and_then(|i| images.get(i).cloned());
            materials.push(assets.insert(dm.material));
        }
        let mut meshes: Vec<Handle<MeshAsset>> = Vec::with_capacity(self.meshes.len());
        for m in self.meshes {
            meshes.push(assets.insert(m));
        }
        let mut mesh_materials: Vec<Vec<Handle<StandardMaterial3d>>> =
            Vec::with_capacity(self.mesh_material_indices.len());
        for slots in self.mesh_material_indices {
            let mut resolved = Vec::with_capacity(slots.len());
            for mi in slots {
                if let Some(h) = materials.get(mi).cloned() {
                    resolved.push(h);
                }
            }
            mesh_materials.push(resolved);
        }
        GltfSceneAsset {
            images,
            materials,
            meshes,
            mesh_materials,
            nodes: self.nodes,
            scene_roots: self.scene_roots,
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded Typed `serde::Deserialize` + `DeserializeSeed` Schema
// (Zero `serde_json::Value` DOM, Zero Truncating Casts, Shared Mid-Stream Budgets)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ParseBudget {
    total_children_and_scene_nodes: usize,
    total_primitives: usize,
}

struct UnsignedFromJsonVisitor;

impl<'de> Visitor<'de> for UnsignedFromJsonVisitor {
    type Value = u64;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("non-negative integer")
    }

    fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
        Ok(v)
    }

    fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
        u64::try_from(v).map_err(|_| {
            E::custom(format!(
                "{REF_ERR_TAG}negative integer {v} invalid for glTF index/length"
            ))
        })
    }
}

fn in_memory_integer<E: de::Error>(v: u64) -> Result<usize, E> {
    usize::try_from(v)
        .map_err(|_| E::custom(format!("{REF_ERR_TAG}integer {v} overflows target usize")))
}

fn de_usize<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    in_memory_integer(d.deserialize_u64(UnsignedFromJsonVisitor)?)
}

fn de_opt_usize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    de_opt_u64(d)?.map(in_memory_integer).transpose()
}

fn de_opt_u64<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    struct OptU64Visitor;
    impl<'de> Visitor<'de> for OptU64Visitor {
        type Value = Option<u64>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("optional non-negative integer")
        }

        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D2: Deserializer<'de>>(self, d2: D2) -> Result<Self::Value, D2::Error> {
            d2.deserialize_u64(UnsignedFromJsonVisitor).map(Some)
        }
    }
    d.deserialize_option(OptU64Visitor)
}

#[derive(Clone, Copy)]
struct CheckedUsize(usize);

impl<'de> Deserialize<'de> for CheckedUsize {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        de_usize(d).map(Self)
    }
}

#[derive(Clone, Copy)]
struct OptCheckedUsize(Option<usize>);

impl<'de> Deserialize<'de> for OptCheckedUsize {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        de_opt_usize(d).map(Self)
    }
}

/// Custom field-presence deserializer (`#2047` Nit 2): returns `true` for **any** JSON value
/// when the key is present in the object — including `"sparse": null`! — and defaults to `false`
/// via `#[serde(default)]` only when the key is completely absent.
fn de_present_even_if_null<'de, D: Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    let _ = IgnoredAny::deserialize(d)?;
    Ok(true)
}

fn de_short_opt_string<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    let opt = Option::<String>::deserialize(d)?;
    if let Some(ref s) = opt
        && s.len() > MAX_GLTF_SHORT_STRING_BYTES
    {
        return Err(de::Error::custom(format!(
            "{LIMIT_ERR_TAG}string length {} exceeds maximum {MAX_GLTF_SHORT_STRING_BYTES}",
            s.len()
        )));
    }
    Ok(opt)
}

struct ShortOptString(Option<String>);

impl<'de> Deserialize<'de> for ShortOptString {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        de_short_opt_string(d).map(Self)
    }
}

struct BoundedSeqSeed<T> {
    max: usize,
    label: &'static str,
    _marker: PhantomData<T>,
}

impl<T> BoundedSeqSeed<T> {
    fn new(max: usize, label: &'static str) -> Self {
        Self {
            max,
            label,
            _marker: PhantomData,
        }
    }
}

impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for BoundedSeqSeed<T> {
    type Value = Vec<T>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de, T: Deserialize<'de>> Visitor<'de> for BoundedSeqSeed<T> {
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "JSON array `{}` with at most {} elements",
            self.label, self.max
        )
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let init_cap = seq.size_hint().unwrap_or(0).min(self.max).min(64);
        let mut out = Vec::with_capacity(init_cap);
        while out.len() < self.max {
            match seq.next_element::<T>()? {
                Some(elem) => out.push(elem),
                None => return Ok(out),
            }
        }
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(de::Error::custom(format!(
                "{LIMIT_ERR_TAG}{} exceeds maximum {}",
                self.label, self.max
            )));
        }
        Ok(out)
    }
}

struct SharedBudgetUsizeSeqSeed<'b> {
    max_local: usize,
    shared_counter: &'b mut usize,
    max_shared: usize,
    local_label: &'static str,
    shared_label: &'static str,
}

impl<'de> DeserializeSeed<'de> for SharedBudgetUsizeSeqSeed<'_> {
    type Value = Vec<usize>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for SharedBudgetUsizeSeqSeed<'_> {
    type Value = Vec<usize>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "JSON integer array `{}` bounded by {} (shared <= {})",
            self.local_label, self.max_local, self.max_shared
        )
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let remaining_shared = self.max_shared.saturating_sub(*self.shared_counter);
        let init_cap = seq
            .size_hint()
            .unwrap_or(0)
            .min(self.max_local)
            .min(remaining_shared)
            .min(64);
        let mut out = Vec::with_capacity(init_cap);
        loop {
            if out.len() >= self.max_local {
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(format!(
                        "{LIMIT_ERR_TAG}{} exceeds maximum {}",
                        self.local_label, self.max_local
                    )));
                }
                return Ok(out);
            }
            if *self.shared_counter >= self.max_shared {
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(format!(
                        "{LIMIT_ERR_TAG}{} exceeds maximum {}",
                        self.shared_label, self.max_shared
                    )));
                }
                return Ok(out);
            }
            match seq.next_element::<CheckedUsize>()? {
                Some(CheckedUsize(v)) => {
                    *self.shared_counter += 1;
                    out.push(v);
                }
                None => return Ok(out),
            }
        }
    }
}

struct SharedBudgetPrimSeqSeed<'b> {
    max_local: usize,
    shared_counter: &'b mut usize,
    max_shared: usize,
}

impl<'de> DeserializeSeed<'de> for SharedBudgetPrimSeqSeed<'_> {
    type Value = Vec<RawPrimitive>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for SharedBudgetPrimSeqSeed<'_> {
    type Value = Vec<RawPrimitive>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mesh.primitives array with <= {} local and <= {} document-wide primitives",
            self.max_local, self.max_shared
        )
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let remaining_shared = self.max_shared.saturating_sub(*self.shared_counter);
        let init_cap = seq
            .size_hint()
            .unwrap_or(0)
            .min(self.max_local)
            .min(remaining_shared)
            .min(32);
        let mut out = Vec::with_capacity(init_cap);
        loop {
            if out.len() >= self.max_local {
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(format!(
                        "{LIMIT_ERR_TAG}mesh.primitives.len() exceeds maximum {}",
                        self.max_local
                    )));
                }
                return Ok(out);
            }
            if *self.shared_counter >= self.max_shared {
                if seq.next_element::<IgnoredAny>()?.is_some() {
                    return Err(de::Error::custom(format!(
                        "{LIMIT_ERR_TAG}cumulative primitive count exceeds maximum {}",
                        self.max_shared
                    )));
                }
                return Ok(out);
            }
            match seq.next_element::<RawPrimitive>()? {
                Some(prim) => {
                    *self.shared_counter += 1;
                    out.push(prim);
                }
                None => return Ok(out),
            }
        }
    }
}

struct RawGltfRoot {
    asset: Option<RawAssetHeader>,
    scene: Option<usize>,
    scenes: Option<Vec<RawScene>>,
    buffers: Vec<RawBuffer>,
    buffer_views: Vec<RawBufferView>,
    accessors: Vec<RawAccessor>,
    images: Vec<RawImage>,
    textures: Vec<RawTexture>,
    // The generic loader ignores sampler settings. Retain the bounded table
    // length with zero-sized rows for order-independent reference validation.
    samplers: Vec<IgnoredAny>,
    materials: Vec<RawMaterial>,
    meshes: Vec<RawMesh>,
    nodes: Vec<RawNode>,
}

#[derive(Deserialize)]
struct RawAssetHeader {
    #[serde(default, deserialize_with = "de_short_opt_string")]
    version: Option<String>,
}

struct RawScene {
    nodes: Vec<usize>,
}

#[derive(Deserialize)]
struct RawBuffer {
    #[serde(default, rename = "byteLength", deserialize_with = "de_opt_usize")]
    byte_length: Option<usize>,
    uri: Option<String>,
}

#[derive(Deserialize)]
struct RawBufferView {
    #[serde(default, deserialize_with = "de_opt_usize")]
    buffer: Option<usize>,
    #[serde(default, rename = "byteOffset", deserialize_with = "de_usize")]
    byte_offset: usize,
    #[serde(default, rename = "byteLength", deserialize_with = "de_opt_usize")]
    byte_length: Option<usize>,
    #[serde(default, rename = "byteStride", deserialize_with = "de_opt_usize")]
    byte_stride: Option<usize>,
}

#[derive(Deserialize)]
struct RawAccessor {
    #[serde(default, rename = "bufferView", deserialize_with = "de_opt_usize")]
    buffer_view: Option<usize>,
    #[serde(default, rename = "byteOffset", deserialize_with = "de_usize")]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: Option<u64>,
    #[serde(default, deserialize_with = "de_opt_usize")]
    count: Option<usize>,
    #[serde(default, rename = "type", deserialize_with = "de_short_opt_string")]
    kind: Option<String>,
    #[serde(default)]
    normalized: bool,
    #[serde(
        default,
        rename = "sparse",
        deserialize_with = "de_present_even_if_null"
    )]
    has_sparse: bool,
}

#[derive(Deserialize)]
struct RawImage {
    #[serde(default, rename = "bufferView", deserialize_with = "de_opt_usize")]
    buffer_view: Option<usize>,
    #[serde(default, rename = "mimeType", deserialize_with = "de_short_opt_string")]
    mime_type: Option<String>,
    uri: Option<String>,
}

#[derive(Deserialize)]
struct RawTexture {
    #[serde(default, deserialize_with = "de_opt_u64")]
    source: Option<u64>,
}

#[derive(Deserialize)]
struct RawTextureInfo {
    #[serde(default, deserialize_with = "de_opt_u64")]
    index: Option<u64>,
}

#[derive(Deserialize)]
struct RawNormalTextureInfo {
    #[serde(default, deserialize_with = "de_opt_u64")]
    index: Option<u64>,
    scale: Option<f32>,
}

#[derive(Deserialize)]
struct RawOcclusionTextureInfo {
    #[serde(default, deserialize_with = "de_opt_u64")]
    index: Option<u64>,
    strength: Option<f32>,
}

#[derive(Deserialize)]
struct RawPbrMetallicRoughness {
    #[serde(rename = "baseColorFactor")]
    base_color_factor: Option<[f32; 4]>,
    #[serde(rename = "metallicFactor")]
    metallic_factor: Option<f32>,
    #[serde(rename = "roughnessFactor")]
    roughness_factor: Option<f32>,
    #[serde(rename = "baseColorTexture")]
    base_color_texture: Option<RawTextureInfo>,
    #[serde(rename = "metallicRoughnessTexture")]
    metallic_roughness_texture: Option<RawTextureInfo>,
}

#[derive(Deserialize)]
struct RawMaterialExtensions {
    #[serde(
        default,
        rename = "KHR_materials_unlit",
        deserialize_with = "de_present_even_if_null"
    )]
    khr_materials_unlit: bool,
}

#[derive(Deserialize)]
struct RawMaterial {
    #[serde(default, deserialize_with = "de_short_opt_string")]
    name: Option<String>,
    #[serde(
        default,
        rename = "alphaMode",
        deserialize_with = "de_short_opt_string"
    )]
    alpha_mode: Option<String>,
    #[serde(rename = "alphaCutoff")]
    alpha_cutoff: Option<f32>,
    #[serde(default, rename = "doubleSided")]
    double_sided: bool,
    #[serde(rename = "pbrMetallicRoughness")]
    pbr: Option<RawPbrMetallicRoughness>,
    #[serde(rename = "normalTexture")]
    normal_texture: Option<RawNormalTextureInfo>,
    #[serde(rename = "occlusionTexture")]
    occlusion_texture: Option<RawOcclusionTextureInfo>,
    #[serde(rename = "emissiveTexture")]
    emissive_texture: Option<RawTextureInfo>,
    #[serde(rename = "emissiveFactor")]
    emissive_factor: Option<[f32; 3]>,
    extensions: Option<RawMaterialExtensions>,
}

struct RawMesh {
    name: Option<String>,
    primitives: Option<Vec<RawPrimitive>>,
}

#[derive(Deserialize)]
struct RawAttributes {
    #[serde(default, rename = "POSITION", deserialize_with = "de_opt_usize")]
    position: Option<usize>,
    #[serde(default, rename = "NORMAL", deserialize_with = "de_opt_usize")]
    normal: Option<usize>,
    #[serde(default, rename = "TEXCOORD_0", deserialize_with = "de_opt_usize")]
    texcoord_0: Option<usize>,
    #[serde(default, rename = "TANGENT", deserialize_with = "de_opt_usize")]
    tangent: Option<usize>,
    #[serde(default, rename = "COLOR_0", deserialize_with = "de_opt_usize")]
    color_0: Option<usize>,
}

#[derive(Deserialize)]
struct RawPrimitive {
    attributes: Option<RawAttributes>,
    #[serde(default, deserialize_with = "de_opt_usize")]
    indices: Option<usize>,
    #[serde(default, deserialize_with = "de_opt_u64")]
    material: Option<u64>,
    mode: Option<u64>,
}

struct RawNode {
    name: Option<String>,
    mesh: Option<usize>,
    children: Vec<usize>,
    matrix: Option<[f32; 16]>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
}

#[derive(Deserialize)]
#[serde(field_identifier)]
enum SceneField {
    #[serde(rename = "nodes")]
    Nodes,
    #[serde(other)]
    Other,
}

struct RawSceneSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for RawSceneSeed<'_> {
    type Value = RawScene;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for RawSceneSeed<'_> {
    type Value = RawScene;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("glTF scene object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut nodes: Option<Vec<usize>> = None;
        while let Some(field) = map.next_key::<SceneField>()? {
            match field {
                SceneField::Nodes => {
                    if nodes.is_some() {
                        return Err(de::Error::duplicate_field("nodes"));
                    }
                    nodes = Some(map.next_value_seed(SharedBudgetUsizeSeqSeed {
                        max_local: MAX_GLTF_NODES,
                        shared_counter: &mut self.0.total_children_and_scene_nodes,
                        max_shared: MAX_GLTF_NODES,
                        local_label: "scene.nodes.len()",
                        shared_label: "cumulative scenes[*].nodes + nodes[*].children",
                    })?);
                }
                SceneField::Other => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(RawScene {
            nodes: nodes.unwrap_or_default(),
        })
    }
}

struct ScenesSeqSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for ScenesSeqSeed<'_> {
    type Value = Vec<RawScene>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for ScenesSeqSeed<'_> {
    type Value = Vec<RawScene>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "scenes array with <= {MAX_GLTF_SCENES} entries")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let init_cap = seq.size_hint().unwrap_or(0).min(MAX_GLTF_SCENES).min(32);
        let mut out = Vec::with_capacity(init_cap);
        while out.len() < MAX_GLTF_SCENES {
            match seq.next_element_seed(RawSceneSeed(&mut *self.0))? {
                Some(elem) => out.push(elem),
                None => return Ok(out),
            }
        }
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(de::Error::custom(format!(
                "{LIMIT_ERR_TAG}scenes.len() exceeds maximum {MAX_GLTF_SCENES}"
            )));
        }
        Ok(out)
    }
}

struct ScenesOptSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for ScenesOptSeed<'_> {
    type Value = Option<Vec<RawScene>>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_option(self)
    }
}

impl<'de> Visitor<'de> for ScenesOptSeed<'_> {
    type Value = Option<Vec<RawScene>>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("optional glTF scenes array")
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D2: Deserializer<'de>>(self, d2: D2) -> Result<Self::Value, D2::Error> {
        ScenesSeqSeed(self.0).deserialize(d2).map(Some)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier)]
enum MeshField {
    #[serde(rename = "name")]
    Name,
    #[serde(rename = "primitives")]
    Primitives,
    #[serde(other)]
    Other,
}

struct PrimsOptSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for PrimsOptSeed<'_> {
    type Value = Option<Vec<RawPrimitive>>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_option(self)
    }
}

impl<'de> Visitor<'de> for PrimsOptSeed<'_> {
    type Value = Option<Vec<RawPrimitive>>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("optional glTF mesh.primitives array")
    }

    fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_some<D2: Deserializer<'de>>(self, d2: D2) -> Result<Self::Value, D2::Error> {
        SharedBudgetPrimSeqSeed {
            max_local: MAX_GLTF_PRIMITIVES_PER_MESH,
            shared_counter: &mut self.0.total_primitives,
            max_shared: MAX_GLTF_TOTAL_PRIMITIVES,
        }
        .deserialize(d2)
        .map(Some)
    }
}

struct RawMeshSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for RawMeshSeed<'_> {
    type Value = RawMesh;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for RawMeshSeed<'_> {
    type Value = RawMesh;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("glTF mesh object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut name: Option<Option<String>> = None;
        let mut primitives: Option<Option<Vec<RawPrimitive>>> = None;
        while let Some(field) = map.next_key::<MeshField>()? {
            match field {
                MeshField::Name => {
                    if name.is_some() {
                        return Err(de::Error::duplicate_field("name"));
                    }
                    name = Some(map.next_value::<ShortOptString>()?.0);
                }
                MeshField::Primitives => {
                    if primitives.is_some() {
                        return Err(de::Error::duplicate_field("primitives"));
                    }
                    primitives = Some(map.next_value_seed(PrimsOptSeed(&mut *self.0))?);
                }
                MeshField::Other => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(RawMesh {
            name: name.flatten(),
            primitives: primitives.flatten(),
        })
    }
}

struct MeshesSeqSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for MeshesSeqSeed<'_> {
    type Value = Vec<RawMesh>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for MeshesSeqSeed<'_> {
    type Value = Vec<RawMesh>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "meshes array with <= {MAX_GLTF_MESHES} entries")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let init_cap = seq.size_hint().unwrap_or(0).min(MAX_GLTF_MESHES).min(64);
        let mut out = Vec::with_capacity(init_cap);
        while out.len() < MAX_GLTF_MESHES {
            match seq.next_element_seed(RawMeshSeed(&mut *self.0))? {
                Some(elem) => out.push(elem),
                None => return Ok(out),
            }
        }
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(de::Error::custom(format!(
                "{LIMIT_ERR_TAG}meshes.len() exceeds maximum {MAX_GLTF_MESHES}"
            )));
        }
        Ok(out)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier)]
enum NodeField {
    #[serde(rename = "name")]
    Name,
    #[serde(rename = "mesh")]
    Mesh,
    #[serde(rename = "children")]
    Children,
    #[serde(rename = "matrix")]
    Matrix,
    #[serde(rename = "translation")]
    Translation,
    #[serde(rename = "rotation")]
    Rotation,
    #[serde(rename = "scale")]
    Scale,
    #[serde(other)]
    Other,
}

struct RawNodeSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for RawNodeSeed<'_> {
    type Value = RawNode;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for RawNodeSeed<'_> {
    type Value = RawNode;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("glTF node object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut name: Option<Option<String>> = None;
        let mut mesh: Option<Option<usize>> = None;
        let mut children: Option<Vec<usize>> = None;
        let mut matrix: Option<Option<[f32; 16]>> = None;
        let mut translation: Option<Option<[f32; 3]>> = None;
        let mut rotation: Option<Option<[f32; 4]>> = None;
        let mut scale: Option<Option<[f32; 3]>> = None;

        while let Some(field) = map.next_key::<NodeField>()? {
            match field {
                NodeField::Name => {
                    if name.is_some() {
                        return Err(de::Error::duplicate_field("name"));
                    }
                    name = Some(map.next_value::<ShortOptString>()?.0);
                }
                NodeField::Mesh => {
                    if mesh.is_some() {
                        return Err(de::Error::duplicate_field("mesh"));
                    }
                    mesh = Some(map.next_value::<OptCheckedUsize>()?.0);
                }
                NodeField::Children => {
                    if children.is_some() {
                        return Err(de::Error::duplicate_field("children"));
                    }
                    children = Some(map.next_value_seed(SharedBudgetUsizeSeqSeed {
                        max_local: MAX_GLTF_NODES,
                        shared_counter: &mut self.0.total_children_and_scene_nodes,
                        max_shared: MAX_GLTF_NODES,
                        local_label: "node.children.len()",
                        shared_label: "cumulative scenes[*].nodes + nodes[*].children",
                    })?);
                }
                NodeField::Matrix => {
                    if matrix.is_some() {
                        return Err(de::Error::duplicate_field("matrix"));
                    }
                    matrix = Some(map.next_value()?);
                }
                NodeField::Translation => {
                    if translation.is_some() {
                        return Err(de::Error::duplicate_field("translation"));
                    }
                    translation = Some(map.next_value()?);
                }
                NodeField::Rotation => {
                    if rotation.is_some() {
                        return Err(de::Error::duplicate_field("rotation"));
                    }
                    rotation = Some(map.next_value()?);
                }
                NodeField::Scale => {
                    if scale.is_some() {
                        return Err(de::Error::duplicate_field("scale"));
                    }
                    scale = Some(map.next_value()?);
                }
                NodeField::Other => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(RawNode {
            name: name.flatten(),
            mesh: mesh.flatten(),
            children: children.unwrap_or_default(),
            matrix: matrix.flatten(),
            translation: translation.flatten(),
            rotation: rotation.flatten(),
            scale: scale.flatten(),
        })
    }
}

struct NodesSeqSeed<'b>(&'b mut ParseBudget);

impl<'de> DeserializeSeed<'de> for NodesSeqSeed<'_> {
    type Value = Vec<RawNode>;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for NodesSeqSeed<'_> {
    type Value = Vec<RawNode>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "nodes array with <= {MAX_GLTF_NODES} entries")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let init_cap = seq.size_hint().unwrap_or(0).min(MAX_GLTF_NODES).min(64);
        let mut out = Vec::with_capacity(init_cap);
        while out.len() < MAX_GLTF_NODES {
            match seq.next_element_seed(RawNodeSeed(&mut *self.0))? {
                Some(elem) => out.push(elem),
                None => return Ok(out),
            }
        }
        if seq.next_element::<IgnoredAny>()?.is_some() {
            return Err(de::Error::custom(format!(
                "{LIMIT_ERR_TAG}nodes.len() exceeds maximum {MAX_GLTF_NODES}"
            )));
        }
        Ok(out)
    }
}

#[derive(Deserialize)]
#[serde(field_identifier)]
enum RootField {
    #[serde(rename = "asset")]
    Asset,
    #[serde(rename = "scene")]
    Scene,
    #[serde(rename = "scenes")]
    Scenes,
    #[serde(rename = "buffers")]
    Buffers,
    #[serde(rename = "bufferViews")]
    BufferViews,
    #[serde(rename = "accessors")]
    Accessors,
    #[serde(rename = "images")]
    Images,
    #[serde(rename = "textures")]
    Textures,
    #[serde(rename = "samplers")]
    Samplers,
    #[serde(rename = "materials")]
    Materials,
    #[serde(rename = "meshes")]
    Meshes,
    #[serde(rename = "nodes")]
    Nodes,
    #[serde(other)]
    Other,
}

impl<'de> DeserializeSeed<'de> for &mut ParseBudget {
    type Value = RawGltfRoot;

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for &mut ParseBudget {
    type Value = RawGltfRoot;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("root glTF 2.0 JSON object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut asset: Option<Option<RawAssetHeader>> = None;
        let mut scene: Option<Option<usize>> = None;
        let mut scenes: Option<Option<Vec<RawScene>>> = None;
        let mut buffers: Option<Vec<RawBuffer>> = None;
        let mut buffer_views: Option<Vec<RawBufferView>> = None;
        let mut accessors: Option<Vec<RawAccessor>> = None;
        let mut images: Option<Vec<RawImage>> = None;
        let mut textures: Option<Vec<RawTexture>> = None;
        let mut samplers = None;
        let mut materials: Option<Vec<RawMaterial>> = None;
        let mut meshes: Option<Vec<RawMesh>> = None;
        let mut nodes: Option<Vec<RawNode>> = None;

        while let Some(field) = map.next_key::<RootField>()? {
            match field {
                RootField::Asset => {
                    if asset.is_some() {
                        return Err(de::Error::duplicate_field("asset"));
                    }
                    asset = Some(map.next_value()?);
                }
                RootField::Scene => {
                    if scene.is_some() {
                        return Err(de::Error::duplicate_field("scene"));
                    }
                    scene = Some(map.next_value::<OptCheckedUsize>()?.0);
                }
                RootField::Scenes => {
                    if scenes.is_some() {
                        return Err(de::Error::duplicate_field("scenes"));
                    }
                    scenes = Some(map.next_value_seed(ScenesOptSeed(&mut *self))?);
                }
                RootField::Buffers => {
                    if buffers.is_some() {
                        return Err(de::Error::duplicate_field("buffers"));
                    }
                    buffers =
                        Some(map.next_value_seed(BoundedSeqSeed::new(
                            MAX_GLTF_BUFFERS,
                            "buffers.len()",
                        ))?);
                }
                RootField::BufferViews => {
                    if buffer_views.is_some() {
                        return Err(de::Error::duplicate_field("bufferViews"));
                    }
                    buffer_views = Some(map.next_value_seed(BoundedSeqSeed::new(
                        MAX_GLTF_BUFFER_VIEWS,
                        "bufferViews.len()",
                    ))?);
                }
                RootField::Accessors => {
                    if accessors.is_some() {
                        return Err(de::Error::duplicate_field("accessors"));
                    }
                    accessors = Some(map.next_value_seed(BoundedSeqSeed::new(
                        MAX_GLTF_ACCESSORS,
                        "accessors.len()",
                    ))?);
                }
                RootField::Images => {
                    if images.is_some() {
                        return Err(de::Error::duplicate_field("images"));
                    }
                    images = Some(
                        map.next_value_seed(BoundedSeqSeed::new(MAX_GLTF_IMAGES, "images.len()"))?,
                    );
                }
                RootField::Textures => {
                    if textures.is_some() {
                        return Err(de::Error::duplicate_field("textures"));
                    }
                    textures = Some(map.next_value_seed(BoundedSeqSeed::new(
                        MAX_GLTF_TEXTURES,
                        "textures.len()",
                    ))?);
                }
                RootField::Samplers => {
                    if samplers.is_some() {
                        return Err(de::Error::duplicate_field("samplers"));
                    }
                    samplers = Some(map.next_value_seed(BoundedSeqSeed::new(
                        MAX_GLTF_SAMPLERS,
                        "samplers.len()",
                    ))?);
                }
                RootField::Materials => {
                    if materials.is_some() {
                        return Err(de::Error::duplicate_field("materials"));
                    }
                    materials = Some(map.next_value_seed(BoundedSeqSeed::new(
                        MAX_GLTF_MATERIALS,
                        "materials.len()",
                    ))?);
                }
                RootField::Meshes => {
                    if meshes.is_some() {
                        return Err(de::Error::duplicate_field("meshes"));
                    }
                    meshes = Some(map.next_value_seed(MeshesSeqSeed(&mut *self))?);
                }
                RootField::Nodes => {
                    if nodes.is_some() {
                        return Err(de::Error::duplicate_field("nodes"));
                    }
                    nodes = Some(map.next_value_seed(NodesSeqSeed(&mut *self))?);
                }
                RootField::Other => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        Ok(RawGltfRoot {
            asset: asset.flatten(),
            scene: scene.flatten(),
            scenes: scenes.flatten(),
            buffers: buffers.unwrap_or_default(),
            buffer_views: buffer_views.unwrap_or_default(),
            accessors: accessors.unwrap_or_default(),
            images: images.unwrap_or_default(),
            textures: textures.unwrap_or_default(),
            samplers: samplers.unwrap_or_default(),
            materials: materials.unwrap_or_default(),
            meshes: meshes.unwrap_or_default(),
            nodes: nodes.unwrap_or_default(),
        })
    }
}

/// Fast `O(N)` quote-aware JSON bracket/brace nesting-depth check (`<= MAX_GLTF_JSON_DEPTH`).
/// Prevents stack exhaustion inside `serde_json` / `IgnoredAny` on `[[[[... 10,000 deep ...]]]]`.
fn validate_json_nesting_depth(json_bytes: &[u8]) -> Result<(), GltfError> {
    let mut in_string = false;
    let mut escaped = false;
    let mut depth: usize = 0;

    for &b in json_bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth = depth.saturating_add(1);
                if depth > MAX_GLTF_JSON_DEPTH {
                    return Err(GltfError::LimitExceeded(format!(
                        "JSON nesting depth {depth} exceeds maximum {MAX_GLTF_JSON_DEPTH}"
                    )));
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    Ok(())
}

fn truncate_str_safe(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Produces an ASCII-printable (`0x20..=0x7E`) preview capped at `<= 48` preview bytes (appending
/// `... (len=<N> B)` when truncated) so attacker-controlled JSON strings (`asset.version`,
/// `accessor.type`, `image.mimeType`, external `uri`, etc.) never inject control bytes (`\x00..\x1f`,
/// `\x7f`, ANSI escapes) or multi-kilobyte payloads into [`GltfError`] diagnostics (`#2062` Nit A).
fn sanitize_str_for_error(raw: &str) -> String {
    const MAX_PREVIEW_BYTES: usize = 48;
    let preview_src = truncate_str_safe(raw, MAX_PREVIEW_BYTES);
    let mut sanitized = String::with_capacity(preview_src.len() + 24);
    for ch in preview_src.chars() {
        if ch.is_ascii() && !ch.is_ascii_control() {
            sanitized.push(ch);
        } else {
            sanitized.push('?');
        }
    }
    if raw.len() > preview_src.len() {
        sanitized.push_str(&format!("... (len={} B)", raw.len()));
    }
    sanitized
}

#[inline]
fn summarize_uri_for_error(uri: &str) -> String {
    sanitize_str_for_error(uri)
}

/// Maps `serde_json::Error` into [`GltfError`] while checking internal limit/reference prefixes
/// strictly at byte offset `0` (`starts_with`) and formatting all other serde diagnostics from
/// static error classification + `(line, column)` (`<= 200 B`, never echoing untrusted JSON strings).
fn map_serde_gltf_error(err: serde_json::Error) -> GltfError {
    let msg = err.to_string();
    if let Some(rest) = msg.strip_prefix(LIMIT_ERR_TAG) {
        let clean = rest.split(" at line ").next().unwrap_or(rest).trim();
        return GltfError::LimitExceeded(
            truncate_str_safe(clean, MAX_SERDE_ERROR_MESSAGE_BYTES).to_owned(),
        );
    }
    if let Some(rest) = msg.strip_prefix(REF_ERR_TAG) {
        let clean = rest.split(" at line ").next().unwrap_or(rest).trim();
        return GltfError::InvalidReference(
            truncate_str_safe(clean, MAX_SERDE_ERROR_MESSAGE_BYTES).to_owned(),
        );
    }
    let kind = match err.classify() {
        serde_json::error::Category::Io => "I/O error reading JSON chunk",
        serde_json::error::Category::Syntax => "JSON syntax error",
        serde_json::error::Category::Data => "invalid glTF JSON field type or duplicate key",
        serde_json::error::Category::Eof => "unexpected end of JSON chunk",
    };
    GltfError::JsonSyntax(format!(
        "{kind} at line {} column {}",
        err.line(),
        err.column()
    ))
}

/// Decodes a binary glTF 2.0 (`.glb`) byte slice without touching the GPU or filesystem.
pub fn decode_glb_bytes(bytes: &[u8]) -> Result<DecodedGltfDocument, GltfError> {
    decode_glb_bytes_with_stats(bytes).map(|(doc, _)| doc)
}

/// Decodes a binary glTF 2.0 (`.glb`) byte slice and returns deterministic work counters
/// ([`GltfDecodeStats`]) alongside the [`DecodedGltfDocument`].
pub fn decode_glb_bytes_with_stats(
    bytes: &[u8],
) -> Result<(DecodedGltfDocument, GltfDecodeStats), GltfError> {
    decode_glb(bytes, None)
}

fn decode_glb(
    bytes: &[u8],
    mut policy: Option<&mut authored::Policy>,
) -> Result<(DecodedGltfDocument, GltfDecodeStats), GltfError> {
    let authored = policy.is_some();
    if authored {
        authored::check_received(bytes)?;
    }
    // A complete 12-byte header is enough to reject an oversized authored
    // source, even when no chunk bytes have arrived.
    if bytes.len() < 12 || (!authored && bytes.len() < 20) {
        return Err(GltfError::InvalidGlbHeader(format!(
            "file too short ({} bytes, minimum 20)",
            bytes.len()
        )));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != GLB_MAGIC {
        return Err(GltfError::InvalidGlbHeader(format!(
            "bad magic 0x{magic:08x} (expected 0x{GLB_MAGIC:08x})"
        )));
    }
    let container_version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if container_version != 2 {
        return Err(GltfError::InvalidGlbHeader(format!(
            "unsupported GLB container version {container_version} (expected 2)"
        )));
    }
    let declared_len_u32 = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if authored {
        authored::check_declared_length(bytes, declared_len_u32)?;
    }
    let declared_len = usize::try_from(declared_len_u32)
        .map_err(|_| GltfError::InvalidGlbHeader("GLB declared length overflows usize".into()))?;
    if declared_len > bytes.len() || declared_len < 20 {
        return Err(GltfError::InvalidGlbHeader(format!(
            "declared length {declared_len} invalid for {} available bytes",
            bytes.len()
        )));
    }

    let mut cursor = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while cursor.saturating_add(8) <= declared_len {
        let chunk_len_u32 = u32::from_le_bytes([
            bytes[cursor],
            bytes[cursor + 1],
            bytes[cursor + 2],
            bytes[cursor + 3],
        ]);
        let chunk_len = usize::try_from(chunk_len_u32)
            .map_err(|_| GltfError::InvalidGlbHeader("chunk length overflows usize".into()))?;
        let chunk_type = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]);
        cursor += 8;
        let end = cursor
            .checked_add(chunk_len)
            .ok_or_else(|| GltfError::InvalidGlbHeader("chunk length integer overflow".into()))?;
        if end > declared_len {
            return Err(GltfError::InvalidGlbHeader(format!(
                "chunk end {end} exceeds GLB declared length {declared_len}"
            )));
        }
        if let Some(state) = policy.as_deref_mut() {
            state.chunk(chunk_type, chunk_len_u32)?;
        }
        match chunk_type {
            GLB_CHUNK_JSON if json_chunk.is_none() => json_chunk = Some(&bytes[cursor..end]),
            GLB_CHUNK_BIN if bin_chunk.is_none() => bin_chunk = Some(&bytes[cursor..end]),
            _ => {}
        }
        cursor = end;
    }

    if let Some(state) = policy.as_deref()
        && cursor != declared_len
    {
        return Err(state.chunk_layout("truncated chunk header"));
    }
    let json_bytes = json_chunk
        .ok_or_else(|| GltfError::InvalidGlbHeader("missing required JSON chunk".into()))?;
    if json_bytes.len() > MAX_GLTF_JSON_BYTES {
        return Err(GltfError::LimitExceeded(format!(
            "JSON chunk size {} exceeds maximum {MAX_GLTF_JSON_BYTES}",
            json_bytes.len()
        )));
    }
    if let Some(bin) = bin_chunk
        && bin.len() > MAX_GLTF_BUFFER_BYTES
    {
        return Err(GltfError::LimitExceeded(format!(
            "BIN chunk size {} exceeds maximum {MAX_GLTF_BUFFER_BYTES}",
            bin.len()
        )));
    }

    validate_json_nesting_depth(json_bytes)?;
    let mut budget = ParseBudget::default();
    let mut deserializer = serde_json::Deserializer::from_slice(json_bytes);
    let raw = (&mut budget)
        .deserialize(&mut deserializer)
        .map_err(map_serde_gltf_error)?;
    deserializer.end().map_err(map_serde_gltf_error)?;
    if let Some(state) = policy {
        authored::preflight(&raw, json_bytes, state)?;
    }
    parse_gltf_document(raw, bin_chunk, authored)
}

/// Decodes a `.glb` byte slice and registers all images, materials, and meshes in `assets`.
pub fn load_glb_from_bytes(
    bytes: &[u8],
    assets: &mut AssetServer,
) -> Result<GltfSceneAsset, GltfError> {
    Ok(decode_glb_bytes(bytes)?.register(assets))
}

enum BufferBacking<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl BufferBacking<'_> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Copy)]
struct BufferViewDesc {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

#[derive(Clone)]
struct AccessorDesc {
    buffer_view: Option<usize>,
    byte_offset: usize,
    component_type: u64,
    count: usize,
    kind: String,
    normalized: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BufferSpanKey {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
}

enum ValidatedImageSource {
    BufferSpan {
        span: BufferSpanKey,
        expected_rgba_bytes: usize,
    },
    DataUri {
        bytes: Vec<u8>,
        content_hash: u64,
        expected_rgba_bytes: usize,
    },
}

struct MeshPrePlan {
    total_vertices: usize,
    total_indices: usize,
    prim_count: usize,
}

fn hash_bytes_fnv1a(bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    h.finish()
}

// glTF 2.0 uses the same PBR defaults for an empty material and for a
// primitive that omits its material reference.
fn gltf_default_material() -> StandardMaterial3d {
    StandardMaterial3d {
        metallic: 1.0,
        roughness: 1.0,
        ..StandardMaterial3d::default()
    }
}

/// The bounded table, independent of pointer width, decides which references exist.
fn table_slot(index: u64, len: usize) -> Option<usize> {
    if index >= u64::try_from(len).ok()? {
        return None;
    }
    usize::try_from(index).ok()
}

fn parse_gltf_document<'a>(
    raw: RawGltfRoot,
    glb_bin: Option<&'a [u8]>,
    authored: bool,
) -> Result<(DecodedGltfDocument, GltfDecodeStats), GltfError> {
    // =========================================================================
    // STAGE 1: Single Hoisted Count-Only Document Validation & Budget Pre-Pass
    //          (Zero PNG pixel decodes, zero vertex/index `Vec`s, zero BIN copy!)
    // =========================================================================
    let version = raw
        .asset
        .as_ref()
        .and_then(|a| a.version.as_deref())
        .ok_or_else(|| GltfError::UnsupportedVersion("missing asset.version".into()))?;
    if !version.starts_with("2.") {
        return Err(GltfError::UnsupportedVersion(sanitize_str_for_error(
            version,
        )));
    }

    // 1. Buffers (zero-copy borrow sliced strictly to `buffers[0].byteLength` — `#2047` Nit 8!).
    let mut buffers: Vec<BufferBacking<'a>> = Vec::with_capacity(raw.buffers.len());
    let mut total_buffer_bytes: usize = 0;
    for (bi, b) in raw.buffers.iter().enumerate() {
        let declared_len = b
            .byte_length
            .ok_or_else(|| GltfError::InvalidReference(format!("buffers[{bi}].byteLength")))?;
        if declared_len > MAX_GLTF_BUFFER_BYTES {
            return Err(GltfError::LimitExceeded(format!(
                "buffers[{bi}].byteLength {declared_len} exceeds maximum {MAX_GLTF_BUFFER_BYTES}"
            )));
        }
        let backing = if let Some(ref uri) = b.uri {
            let (_mime, mut decoded) =
                decode_data_uri_or_reject_external(uri, MAX_GLTF_BUFFER_BYTES)?;
            if decoded.len() < declared_len {
                return Err(GltfError::InvalidReference(format!(
                    "buffers[{bi}] has {} bytes < byteLength {declared_len}",
                    decoded.len()
                )));
            }
            decoded.truncate(declared_len);
            BufferBacking::Owned(decoded)
        } else if bi == 0 {
            let bin = glb_bin.ok_or_else(|| {
                GltfError::InvalidGlbHeader("buffers[0] has no uri and GLB has no BIN chunk".into())
            })?;
            if bin.len() < declared_len {
                return Err(GltfError::InvalidReference(format!(
                    "buffers[0] BIN length {} < declared byteLength {declared_len}",
                    bin.len()
                )));
            }
            if authored {
                authored::check_padding(&bin[declared_len..])?;
            }
            BufferBacking::Borrowed(&bin[..declared_len])
        } else {
            return Err(GltfError::InvalidReference(format!(
                "buffers[{bi}] omits uri outside buffer 0"
            )));
        };

        total_buffer_bytes = total_buffer_bytes
            .checked_add(backing.as_slice().len())
            .ok_or_else(|| GltfError::LimitExceeded("cumulative buffer byte overflow".into()))?;
        if total_buffer_bytes > MAX_GLTF_BUFFER_BYTES {
            return Err(GltfError::LimitExceeded(format!(
                "cumulative buffer bytes {total_buffer_bytes} exceed maximum {MAX_GLTF_BUFFER_BYTES}"
            )));
        }
        buffers.push(backing);
    }

    // 2. BufferViews (validated against `buffers[view.buffer].byteLength`, never padded BIN len!).
    let mut views: Vec<BufferViewDesc> = Vec::with_capacity(raw.buffer_views.len());
    for (vi, v) in raw.buffer_views.iter().enumerate() {
        let buffer = v
            .buffer
            .ok_or_else(|| GltfError::InvalidReference(format!("bufferViews[{vi}].buffer")))?;
        let byte_length = v
            .byte_length
            .ok_or_else(|| GltfError::InvalidReference(format!("bufferViews[{vi}].byteLength")))?;
        let buf = buffers.get(buffer).ok_or_else(|| {
            GltfError::InvalidReference(format!("bufferViews[{vi}] -> buffer {buffer}"))
        })?;
        let end = v.byte_offset.checked_add(byte_length).ok_or_else(|| {
            GltfError::InvalidReference(format!("bufferViews[{vi}] offset+length overflow"))
        })?;
        if end > buf.as_slice().len() {
            return Err(GltfError::InvalidReference(format!(
                "bufferViews[{vi}] range {}..{end} exceeds buffers[{buffer}].byteLength {}",
                v.byte_offset,
                buf.as_slice().len()
            )));
        }
        views.push(BufferViewDesc {
            buffer,
            byte_offset: v.byte_offset,
            byte_length,
            byte_stride: v.byte_stride,
        });
    }

    // 3. Accessors (reject `"sparse"` — including `"sparse": null` — explicitly in Stage 1!).
    let mut accessors: Vec<AccessorDesc> = Vec::with_capacity(raw.accessors.len());
    for (ai, a) in raw.accessors.into_iter().enumerate() {
        if a.has_sparse {
            return Err(GltfError::UnsupportedAccessorFormat(format!(
                "sparse accessor {ai} unsupported"
            )));
        }
        let component_type = a
            .component_type
            .ok_or_else(|| GltfError::InvalidReference(format!("accessors[{ai}].componentType")))?;
        let count = a
            .count
            .ok_or_else(|| GltfError::InvalidReference(format!("accessors[{ai}].count")))?;
        let kind = a
            .kind
            .ok_or_else(|| GltfError::InvalidReference(format!("accessors[{ai}].type")))?;
        accessors.push(AccessorDesc {
            buffer_view: a.buffer_view,
            byte_offset: a.byte_offset,
            component_type,
            count,
            kind,
            normalized: a.normalized,
        });
    }

    // 4. Pre-validate all Images via pre-decode PNG chunk-header walk + per-document PNG input
    //    byte budget (`MAX_GLTF_TOTAL_PNG_INPUT_BYTES = 32 MiB`, charged BEFORE deduplication!)
    //    and span-keyed deduplication (`BufferSpanKey`, `#2047` Blocker Fixes A, B & C).
    let mut pending_images: Vec<ValidatedImageSource> = Vec::with_capacity(raw.images.len());
    let mut validated_spans: HashMap<BufferSpanKey, (usize, usize)> = HashMap::new();
    let mut total_png_input_bytes: usize = 0;
    let mut total_png_chunks: usize = 0;
    let mut total_decoded_image_bytes: usize = 0;

    for (ii, img) in raw.images.into_iter().enumerate() {
        if let Some(ref mime) = img.mime_type
            && !mime.eq_ignore_ascii_case("image/png")
        {
            return Err(GltfError::UnsupportedImageMime(summarize_uri_for_error(
                mime,
            )));
        }
        if let Some(ref uri) = img.uri {
            let (uri_mime, raw_bytes) =
                decode_data_uri_or_reject_external(uri, MAX_GLTF_TOTAL_PNG_INPUT_BYTES)?;
            if let Some(m) = uri_mime
                && !m.is_empty()
                && !m.eq_ignore_ascii_case("image/png")
            {
                return Err(GltfError::UnsupportedImageMime(summarize_uri_for_error(&m)));
            }
            total_png_input_bytes = total_png_input_bytes
                .checked_add(raw_bytes.len())
                .ok_or_else(|| {
                    GltfError::LimitExceeded("cumulative PNG input byte overflow".into())
                })?;
            if total_png_input_bytes > MAX_GLTF_TOTAL_PNG_INPUT_BYTES {
                return Err(GltfError::LimitExceeded(format!(
                    "images[{ii}] brings cumulative PNG input bytes to {total_png_input_bytes} (max {MAX_GLTF_TOTAL_PNG_INPUT_BYTES})"
                )));
            }
            sniff_non_png_magic(&raw_bytes)?;
            let (rgba_estimate, chunk_count) = validate_png_framing_and_limits(ii, &raw_bytes)?;
            total_png_chunks = total_png_chunks.checked_add(chunk_count).ok_or_else(|| {
                GltfError::LimitExceeded("cumulative PNG chunk count overflow".into())
            })?;
            if total_png_chunks > MAX_GLTF_TOTAL_PNG_CHUNKS {
                return Err(GltfError::LimitExceeded(format!(
                    "images[{ii}] brings cumulative PNG chunk count to {total_png_chunks} (max {MAX_GLTF_TOTAL_PNG_CHUNKS})"
                )));
            }
            total_decoded_image_bytes = total_decoded_image_bytes
                .checked_add(rgba_estimate)
                .ok_or_else(|| {
                    GltfError::LimitExceeded("cumulative PNG image size overflow".into())
                })?;
            if total_decoded_image_bytes > MAX_GLTF_TOTAL_IMAGE_BYTES {
                return Err(GltfError::LimitExceeded(format!(
                    "images[{ii}] brings cumulative decoded RGBA size to {total_decoded_image_bytes} bytes (max {MAX_GLTF_TOTAL_IMAGE_BYTES})"
                )));
            }
            let content_hash = hash_bytes_fnv1a(&raw_bytes);
            pending_images.push(ValidatedImageSource::DataUri {
                bytes: raw_bytes,
                content_hash,
                expected_rgba_bytes: rgba_estimate,
            });
        } else if let Some(bvi) = img.buffer_view {
            let bv = views.get(bvi).ok_or_else(|| {
                GltfError::InvalidReference(format!("images[{ii}] -> bufferView {bvi}"))
            })?;
            total_png_input_bytes = total_png_input_bytes
                .checked_add(bv.byte_length)
                .ok_or_else(|| {
                    GltfError::LimitExceeded("cumulative PNG input byte overflow".into())
                })?;
            if total_png_input_bytes > MAX_GLTF_TOTAL_PNG_INPUT_BYTES {
                return Err(GltfError::LimitExceeded(format!(
                    "images[{ii}] brings cumulative PNG input bytes to {total_png_input_bytes} (max {MAX_GLTF_TOTAL_PNG_INPUT_BYTES})"
                )));
            }
            let span = BufferSpanKey {
                buffer: bv.buffer,
                byte_offset: bv.byte_offset,
                byte_length: bv.byte_length,
            };
            let (rgba_estimate, chunk_count) = if let Some(&cached) = validated_spans.get(&span) {
                cached
            } else {
                let slice = &buffers[span.buffer].as_slice()
                    [span.byte_offset..(span.byte_offset + span.byte_length)];
                sniff_non_png_magic(slice)?;
                let validated = validate_png_framing_and_limits(ii, slice)?;
                validated_spans.insert(span, validated);
                validated
            };
            total_png_chunks = total_png_chunks.checked_add(chunk_count).ok_or_else(|| {
                GltfError::LimitExceeded("cumulative PNG chunk count overflow".into())
            })?;
            if total_png_chunks > MAX_GLTF_TOTAL_PNG_CHUNKS {
                return Err(GltfError::LimitExceeded(format!(
                    "images[{ii}] brings cumulative PNG chunk count to {total_png_chunks} (max {MAX_GLTF_TOTAL_PNG_CHUNKS})"
                )));
            }
            total_decoded_image_bytes = total_decoded_image_bytes
                .checked_add(rgba_estimate)
                .ok_or_else(|| {
                    GltfError::LimitExceeded("cumulative PNG image size overflow".into())
                })?;
            if total_decoded_image_bytes > MAX_GLTF_TOTAL_IMAGE_BYTES {
                return Err(GltfError::LimitExceeded(format!(
                    "images[{ii}] brings cumulative decoded RGBA size to {total_decoded_image_bytes} bytes (max {MAX_GLTF_TOTAL_IMAGE_BYTES})"
                )));
            }
            pending_images.push(ValidatedImageSource::BufferSpan {
                span,
                expected_rgba_bytes: rgba_estimate,
            });
        } else {
            return Err(GltfError::InvalidReference(format!(
                "images[{ii}] specifies neither bufferView nor data URI"
            )));
        }
    }

    // 5. Textures -> image index lookup validation.
    let mut texture_sources: Vec<Option<usize>> = Vec::with_capacity(raw.textures.len());
    for t in &raw.textures {
        let source = t
            .source
            .map(|si| {
                table_slot(si, pending_images.len()).ok_or_else(|| {
                    GltfError::InvalidReference(format!(
                        "texture.source {si} >= images.len() {}",
                        pending_images.len()
                    ))
                })
            })
            .transpose()?;
        texture_sources.push(source);
    }
    let resolve_tex = |idx_opt: Option<u64>| -> Result<Option<usize>, GltfError> {
        let Some(ti) = idx_opt else {
            return Ok(None);
        };
        table_slot(ti, texture_sources.len())
            .map(|slot| texture_sources[slot])
            .ok_or_else(|| GltfError::InvalidReference(format!("texture index {ti}")))
    };

    // 6. Materials validation (check all texture indices pre-pass).
    let needs_fallback_mat = raw.meshes.iter().any(|m| {
        m.primitives
            .as_ref()
            .is_some_and(|ps| ps.iter().any(|p| p.material.is_none()))
    });
    let authored_material_count = raw.materials.len();
    let mut materials: Vec<DecodedGltfMaterial> =
        Vec::with_capacity(authored_material_count + usize::from(needs_fallback_mat));
    for m in raw.materials {
        let alpha_cutoff = m.alpha_cutoff.unwrap_or(0.5);
        let alpha_mode = match m.alpha_mode.as_deref().unwrap_or("OPAQUE") {
            "MASK" => AlphaMode3d::Mask(alpha_cutoff),
            "BLEND" => AlphaMode3d::Blend,
            _ => AlphaMode3d::Opaque,
        };
        let mut mat = StandardMaterial3d {
            label: m.name,
            double_sided: m.double_sided,
            alpha_mode,
            ..gltf_default_material()
        };

        let mut base_color_image = None;
        let mut metallic_roughness_image = None;
        if let Some(ref pbr) = m.pbr {
            if let Some([lr, lg, lb, la]) = pbr.base_color_factor {
                mat.base_color = Color::rgba(
                    linear_channel_to_srgb(lr),
                    linear_channel_to_srgb(lg),
                    linear_channel_to_srgb(lb),
                    la,
                );
            }
            mat.metallic = pbr.metallic_factor.unwrap_or(mat.metallic);
            mat.roughness = pbr.roughness_factor.unwrap_or(mat.roughness);
            base_color_image = resolve_tex(pbr.base_color_texture.as_ref().and_then(|t| t.index))?;
            metallic_roughness_image = resolve_tex(
                pbr.metallic_roughness_texture
                    .as_ref()
                    .and_then(|t| t.index),
            )?;
        }

        let normal_image = resolve_tex(m.normal_texture.as_ref().and_then(|t| t.index))?;
        if let Some(ref ni) = m.normal_texture {
            mat.normal_scale = ni.scale.unwrap_or(1.0);
        }

        let occlusion_image = resolve_tex(m.occlusion_texture.as_ref().and_then(|t| t.index))?;
        if let Some(ref oi) = m.occlusion_texture {
            mat.occlusion_strength = oi.strength.unwrap_or(1.0);
        }

        let emissive_image = resolve_tex(m.emissive_texture.as_ref().and_then(|t| t.index))?;
        if let Some([er, eg, eb]) = m.emissive_factor {
            mat.emissive = Color::rgba(
                linear_channel_to_srgb(er),
                linear_channel_to_srgb(eg),
                linear_channel_to_srgb(eb),
                1.0,
            );
        }
        if m.extensions.as_ref().is_some_and(|e| e.khr_materials_unlit) {
            mat.unlit = true;
        }

        materials.push(DecodedGltfMaterial {
            material: mat,
            base_color_image,
            metallic_roughness_image,
            normal_image,
            occlusion_image,
            emissive_image,
        });
    }

    // 7. Meshes & primitives count-only budget validation, producing exact per-mesh pre-reserve plans!
    let mesh_plans =
        validate_meshes_pre_read(&raw.meshes, &accessors, &views, &buffers, materials.len())?;

    // 8. Nodes & Scenes count-only validation (`MAX_GLTF_SCENE_SUBMESH_INSTANCES`,
    //    `MAX_GLTF_SCENE_INSTANCED_VERTICES`, `MAX_GLTF_SCENE_INSTANCED_INDICES`, duplicate
    //    children, `NodeCycle` vs `MultipleParents`, `MAX_GLTF_HIERARCHY_DEPTH`, `scene` range,
    //    and `scene.nodes` true-root & duplicate validation — moving child vectors in place!).
    let active_scene = raw.scenes.as_ref().map(|_| raw.scene.unwrap_or(0));
    let (nodes, scene_roots, scene_instanced_vertices, scene_instanced_indices) =
        validate_and_propagate_nodes_and_scenes(raw.nodes, raw.scenes, raw.scene, &mesh_plans)?;
    if authored {
        authored::check_geometry(&nodes, &scene_roots, active_scene)?;
    }

    // =========================================================================
    // STAGE 2: Materialization (Runs ONLY after 100% of Stage 1 succeeded!)
    // =========================================================================

    // 2a. Decode unique PNGs keyed by `(buffer, byteOffset, byteLength)` span (`#2047` Blocker Fix B)
    //     and content-verified data URIs.
    let mut images: Vec<ImageAsset> = Vec::with_capacity(pending_images.len());
    let mut decoded_by_span: HashMap<BufferSpanKey, usize> = HashMap::new();
    let mut decoded_data_uris: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut unique_png_decodes: usize = 0;

    for (ii, src) in pending_images.iter().enumerate() {
        match src {
            ValidatedImageSource::BufferSpan {
                span,
                expected_rgba_bytes,
            } => {
                if let Some(&first_img_idx) = decoded_by_span.get(span) {
                    images.push(images[first_img_idx].clone());
                } else {
                    let bytes = &buffers[span.buffer].as_slice()
                        [span.byte_offset..(span.byte_offset + span.byte_length)];
                    let decoded =
                        decode_png_with_known_rgba_cap(ii, bytes, *expected_rgba_bytes, true)?;
                    unique_png_decodes += 1;
                    decoded_by_span.insert(*span, ii);
                    images.push(decoded);
                }
            }
            ValidatedImageSource::DataUri {
                bytes,
                content_hash,
                expected_rgba_bytes,
            } => {
                let matched_idx = decoded_data_uris.get(content_hash).and_then(|candidates| {
                    candidates.iter().copied().find(|&cand_ii| {
                        matches!(
                            &pending_images[cand_ii],
                            ValidatedImageSource::DataUri { bytes: prev_bytes, .. }
                                if prev_bytes.as_slice() == bytes.as_slice()
                        )
                    })
                });
                if let Some(first_img_idx) = matched_idx {
                    images.push(images[first_img_idx].clone());
                } else {
                    let decoded =
                        decode_png_with_known_rgba_cap(ii, bytes, *expected_rgba_bytes, true)?;
                    unique_png_decodes += 1;
                    decoded_data_uris.entry(*content_hash).or_default().push(ii);
                    images.push(decoded);
                }
            }
        }
    }

    // 2b. Stream validated mesh primitives directly into exact-capacity `merged_vertices` and
    //     `merged_indices` buffers (zero transient attribute/vertex/index `Vec`s, zero doubling!).
    let mut meshes: Vec<MeshAsset> = Vec::with_capacity(raw.meshes.len());
    let mut mesh_material_indices: Vec<Vec<usize>> = Vec::with_capacity(raw.meshes.len());
    let mut fallback_mat_idx: Option<usize> = None;

    for (raw_mesh, plan) in raw.meshes.into_iter().zip(mesh_plans.iter()) {
        let prims = raw_mesh
            .primitives
            .expect("validated non-empty primitives in Stage 1");
        let mut merged_vertices: Vec<Vertex3d> = Vec::with_capacity(plan.total_vertices);
        let mut merged_indices: Vec<u32> = Vec::with_capacity(plan.total_indices);
        let mut submeshes: Vec<SubMesh3d> = Vec::with_capacity(plan.prim_count);
        let mut mat_slots: Vec<usize> = Vec::with_capacity(plan.prim_count);

        for (pi, prim) in prims.into_iter().enumerate() {
            let attrs = prim.attributes.expect("validated attributes in Stage 1");
            let pos_acc = attrs.position.expect("validated POSITION in Stage 1");

            let base_v = u32::try_from(merged_vertices.len()).map_err(|_| {
                GltfError::LimitExceeded("merged mesh vertex count overflows u32".into())
            })?;
            let vert_start = merged_vertices.len();
            let vert_count = stream_primitive_vertices(
                &attrs,
                pos_acc,
                &accessors,
                &views,
                &buffers,
                &mut merged_vertices,
            )?;
            let vert_end = merged_vertices.len();
            if authored {
                authored::check_attributes(
                    meshes.len(),
                    pi,
                    &merged_vertices[vert_start..vert_end],
                )?;
            }

            let vert_count_u32 = u32::try_from(vert_count).map_err(|_| {
                GltfError::LimitExceeded(format!("vertex count {vert_count} overflows u32"))
            })?;
            let first_index = u32::try_from(merged_indices.len()).map_err(|_| {
                GltfError::LimitExceeded("merged mesh index count overflows u32".into())
            })?;
            let idx_start = merged_indices.len();
            stream_primitive_local_indices(
                pi,
                prim.indices,
                vert_count,
                vert_count_u32,
                &accessors,
                &views,
                &buffers,
                &mut merged_indices,
            )?;
            let idx_end = merged_indices.len();
            let index_count = u32::try_from(idx_end - idx_start).map_err(|_| {
                GltfError::LimitExceeded("primitive index count overflows u32".into())
            })?;

            if attrs.normal.is_none() {
                compute_smooth_normals(
                    &mut merged_vertices[vert_start..vert_end],
                    &merged_indices[idx_start..idx_end],
                );
            }
            if attrs.tangent.is_none() {
                compute_mikktspace_tangents(
                    &mut merged_vertices[vert_start..vert_end],
                    &merged_indices[idx_start..idx_end],
                );
            }

            let vertices = &merged_vertices[vert_start..vert_end];
            let sub_aabb =
                Aabb3d::from_points(merged_indices[idx_start..idx_end].iter().map(|&local_i| {
                    // The index stream checked every value against this in-memory slice's length.
                    let vi = usize::try_from(local_i).expect("validated local vertex index");
                    Vec3::from_array(vertices[vi].position)
                }));

            if base_v > 0 {
                for idx in &mut merged_indices[idx_start..idx_end] {
                    *idx = idx.checked_add(base_v).ok_or_else(|| {
                        GltfError::LimitExceeded("merged vertex index overflows u32".into())
                    })?;
                }
            }

            let doc_mat_idx = match prim.material {
                Some(mi) => table_slot(mi, materials.len()).ok_or_else(|| {
                    GltfError::InvalidReference(format!("primitive material {mi}"))
                })?,
                None => *fallback_mat_idx.get_or_insert_with(|| {
                    let idx = materials.len();
                    materials.push(DecodedGltfMaterial {
                        // Preserve the generic loader's historical fallback.
                        material: if authored {
                            gltf_default_material()
                        } else {
                            StandardMaterial3d::default()
                        },
                        base_color_image: None,
                        metallic_roughness_image: None,
                        normal_image: None,
                        occlusion_image: None,
                        emissive_image: None,
                    });
                    idx
                }),
            };

            let material_slot = mat_slots
                .iter()
                .position(|&existing| existing == doc_mat_idx)
                .unwrap_or_else(|| {
                    let slot = mat_slots.len();
                    mat_slots.push(doc_mat_idx);
                    slot
                });

            submeshes.push(SubMesh3d {
                first_index,
                index_count,
                base_vertex: 0,
                material_slot,
                aabb: sub_aabb,
            });
        }

        debug_assert_eq!(merged_vertices.capacity(), plan.total_vertices);
        debug_assert_eq!(merged_indices.capacity(), plan.total_indices);

        let mesh =
            MeshAsset::from_submeshes(merged_vertices, merged_indices, submeshes, raw_mesh.name);
        if authored {
            authored::check_mesh(meshes.len(), &mesh)?;
        }
        meshes.push(mesh);
        mesh_material_indices.push(mat_slots);
    }

    let stats = GltfDecodeStats {
        unique_png_decodes,
        total_png_input_bytes,
        scene_instanced_vertices,
        scene_instanced_indices,
    };

    Ok((
        DecodedGltfDocument {
            images,
            materials,
            authored_material_count,
            meshes,
            mesh_material_indices,
            nodes,
            scene_roots,
        },
        stats,
    ))
}

fn png_contains_ancillary_chunk(png_bytes: &[u8], target: &[u8; 4]) -> bool {
    let mut pos = 8usize;
    while pos.saturating_add(12) <= png_bytes.len() {
        let len = usize::try_from(u32::from_be_bytes([
            png_bytes[pos],
            png_bytes[pos + 1],
            png_bytes[pos + 2],
            png_bytes[pos + 3],
        ]))
        .unwrap_or(0);
        if &png_bytes[pos + 4..pos + 8] == target {
            return true;
        }
        let Some(next) = pos.checked_add(12).and_then(|p| p.checked_add(len)) else {
            break;
        };
        pos = next;
    }
    false
}

fn sniff_non_png_magic(bytes: &[u8]) -> Result<(), GltfError> {
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Err(GltfError::UnsupportedImageMime("image/jpeg".into()));
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Err(GltfError::UnsupportedImageMime("image/webp".into()));
    }
    if bytes.starts_with(&[0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30]) {
        return Err(GltfError::UnsupportedImageMime("image/ktx2".into()));
    }
    Ok(())
}

/// Validates PNG `IHDR` dimensions (`<= 4,096` and `<= 64 MiB` RGBA) immediately on chunk 0, then
/// walks full PNG chunk framing via [`engine_assets::validate_png_chunk_framing`] before any
/// `png::Decoder` instance runs. Returns `(expected_rgba_bytes, total_chunks)`.
fn validate_png_framing_and_limits(
    image_index: usize,
    png_bytes: &[u8],
) -> Result<(usize, usize), GltfError> {
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if png_bytes.len() >= 24
        && png_bytes[0..8] == PNG_SIG
        && &png_bytes[12..16] == b"IHDR"
        && u32::from_be_bytes([png_bytes[8], png_bytes[9], png_bytes[10], png_bytes[11]]) == 13
    {
        let width =
            u32::from_be_bytes([png_bytes[16], png_bytes[17], png_bytes[18], png_bytes[19]]);
        let height =
            u32::from_be_bytes([png_bytes[20], png_bytes[21], png_bytes[22], png_bytes[23]]);
        if width > MAX_GLTF_IMAGE_DIMENSION || height > MAX_GLTF_IMAGE_DIMENSION {
            return Err(GltfError::LimitExceeded(format!(
                "images[{image_index}] PNG dimensions {width}x{height} exceed maximum {MAX_GLTF_IMAGE_DIMENSION}x{MAX_GLTF_IMAGE_DIMENSION}"
            )));
        }
    }
    let framing =
        engine_assets::validate_png_chunk_framing(png_bytes).map_err(|err| match err {
            AssetDecodeError::Png(msg) if msg.contains("exceeds maximum") => {
                GltfError::LimitExceeded(format!("images[{image_index}]: {msg}"))
            }
            AssetDecodeError::Png(msg) => {
                GltfError::ImageDecode(format!("images[{image_index}]: {msg}"))
            }
            other => GltfError::ImageDecode(format!("images[{image_index}]: {other}")),
        })?;
    let (width, height) = (framing.width, framing.height);
    if width > MAX_GLTF_IMAGE_DIMENSION || height > MAX_GLTF_IMAGE_DIMENSION {
        return Err(GltfError::LimitExceeded(format!(
            "images[{image_index}] PNG dimensions {width}x{height} exceed maximum {MAX_GLTF_IMAGE_DIMENSION}x{MAX_GLTF_IMAGE_DIMENSION}"
        )));
    }
    let rgba_bytes_u64 = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(4);
    let max_u64 = u64::try_from(MAX_GLTF_IMAGE_RGBA_BYTES).unwrap_or(u64::MAX);
    if rgba_bytes_u64 > max_u64 {
        return Err(GltfError::LimitExceeded(format!(
            "images[{image_index}] decoded RGBA size {rgba_bytes_u64} exceeds maximum {MAX_GLTF_IMAGE_RGBA_BYTES}"
        )));
    }
    let expected_rgba = usize::try_from(rgba_bytes_u64).map_err(|_| {
        GltfError::LimitExceeded(format!(
            "images[{image_index}] decoded RGBA size {rgba_bytes_u64} overflows usize"
        ))
    })?;
    Ok((expected_rgba, framing.total_chunks))
}

/// Internal/test entrypoint decoding a standalone PNG byte slice with explicit control over
/// `png::Decoder`'s `iCCP` / text ignore flags (`#2047` Blocker Fix D(v)), always running the
/// pre-decode [`validate_png_framing_and_limits`] chunk-header walk and `png::Limits` cap first.
#[doc(hidden)]
pub fn decode_png_bytes_with_metadata_policy(
    image_index: usize,
    png_bytes: &[u8],
    ignore_metadata: bool,
) -> Result<ImageAsset, GltfError> {
    sniff_non_png_magic(png_bytes)?;
    let (expected_rgba_bytes, _chunks) = validate_png_framing_and_limits(image_index, png_bytes)?;
    decode_png_with_known_rgba_cap(image_index, png_bytes, expected_rgba_bytes, ignore_metadata)
}

fn decode_png_with_known_rgba_cap(
    image_index: usize,
    png_bytes: &[u8],
    expected_rgba_bytes: usize,
    ignore_metadata: bool,
) -> Result<ImageAsset, GltfError> {
    let limits = png::Limits {
        bytes: expected_rgba_bytes.saturating_add(64 * 1024),
    };
    let mut decoder = png::Decoder::new_with_limits(std::io::Cursor::new(png_bytes), limits);
    decoder.set_ignore_iccp_chunk(ignore_metadata);
    decoder.set_ignore_text_chunk(ignore_metadata);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| GltfError::ImageDecode(format!("images[{image_index}]: {e}")))?;
    if !ignore_metadata
        && png_contains_ancillary_chunk(png_bytes, b"iCCP")
        && reader.info().icc_profile.is_none()
    {
        return Err(GltfError::ImageDecode(format!(
            "images[{image_index}]: iCCP profile decompression failed or exceeded png::Limits"
        )));
    }
    let buf_len = reader.output_buffer_size().ok_or_else(|| {
        GltfError::ImageDecode(format!("images[{image_index}]: PNG output buffer overflow"))
    })?;
    if buf_len > expected_rgba_bytes {
        return Err(GltfError::LimitExceeded(format!(
            "images[{image_index}] expanded PNG buffer {buf_len} exceeds expected RGBA cap {expected_rgba_bytes}"
        )));
    }
    let mut buf = vec![0u8; buf_len];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| GltfError::ImageDecode(format!("images[{image_index}]: {e}")))?;
    buf.truncate(info.buffer_size());
    let rgba8 = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(expected_rgba_bytes);
            for px in buf.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(expected_rgba_bytes);
            for &g in &buf {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(expected_rgba_bytes);
            for px in buf.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err(GltfError::ImageDecode(format!(
                "images[{image_index}]: indexed PNG was not expanded"
            )));
        }
    };
    Ok(ImageAsset {
        width: info.width,
        height: info.height,
        rgba8,
    })
}

/// Validates all mesh primitives, cumulative vertex/index/primitive caps, material references, and
/// accessor formats/ranges **before** reading or allocating any vertex/index buffers, returning
/// exact per-mesh pre-allocation totals (`MeshPrePlan`).
fn validate_meshes_pre_read(
    meshes: &[RawMesh],
    accessors: &[AccessorDesc],
    views: &[BufferViewDesc],
    buffers: &[BufferBacking<'_>],
    materials_len: usize,
) -> Result<Vec<MeshPrePlan>, GltfError> {
    let mut total_primitives: usize = 0;
    let mut total_vertices: usize = 0;
    let mut total_indices: usize = 0;
    let mut plans: Vec<MeshPrePlan> = Vec::with_capacity(meshes.len());

    for (mi, mesh_val) in meshes.iter().enumerate() {
        let prims = mesh_val.primitives.as_ref().ok_or_else(|| {
            GltfError::InvalidReference(format!("meshes[{mi}].primitives missing"))
        })?;
        if prims.is_empty() {
            return Err(GltfError::InvalidReference(format!(
                "meshes[{mi}].primitives is empty"
            )));
        }
        total_primitives = total_primitives.checked_add(prims.len()).ok_or_else(|| {
            GltfError::LimitExceeded("cumulative primitive count overflow".into())
        })?;
        if total_primitives > MAX_GLTF_TOTAL_PRIMITIVES {
            return Err(GltfError::LimitExceeded(format!(
                "meshes[{mi}] brings cumulative primitive count to {total_primitives} (max {MAX_GLTF_TOTAL_PRIMITIVES})"
            )));
        }

        let mut mesh_vertices: usize = 0;
        let mut mesh_indices: usize = 0;

        for (pi, prim) in prims.iter().enumerate() {
            let mode = prim.mode.unwrap_or(MODE_TRIANGLES);
            if mode != MODE_TRIANGLES {
                return Err(GltfError::UnsupportedPrimitiveMode(mode));
            }
            if let Some(mat_idx) = prim.material
                && table_slot(mat_idx, materials_len).is_none()
            {
                return Err(GltfError::InvalidReference(format!(
                    "primitive material {mat_idx} >= materials.len() {materials_len}"
                )));
            }
            let attrs = prim.attributes.as_ref().ok_or_else(|| {
                GltfError::InvalidReference(format!(
                    "meshes[{mi}].primitives[{pi}].attributes missing"
                ))
            })?;
            let pos_acc_idx = attrs.position.ok_or_else(|| {
                GltfError::InvalidReference(format!(
                    "meshes[{mi}].primitives[{pi}] missing POSITION"
                ))
            })?;
            let pos_acc = accessors
                .get(pos_acc_idx)
                .ok_or_else(|| GltfError::InvalidReference(format!("accessor {pos_acc_idx}")))?;
            if pos_acc.count > MAX_GLTF_VERTICES_PER_PRIMITIVE {
                return Err(GltfError::LimitExceeded(format!(
                    "meshes[{mi}].primitives[{pi}] vertex count {} exceeds maximum {MAX_GLTF_VERTICES_PER_PRIMITIVE}",
                    pos_acc.count
                )));
            }
            if pos_acc.kind != "VEC3" || pos_acc.component_type != COMP_F32 {
                return Err(GltfError::UnsupportedAccessorFormat(format!(
                    "expected VEC3/FLOAT on accessor {pos_acc_idx}, got {}/{}",
                    sanitize_str_for_error(&pos_acc.kind),
                    pos_acc.component_type
                )));
            }
            if pos_acc.count < 3 {
                return Err(GltfError::InvalidReference(format!(
                    "meshes[{mi}].primitives[{pi}] has < 3 vertices"
                )));
            }
            let _ = accessor_slice(pos_acc_idx, 12, accessors, views, buffers)?;

            total_vertices = total_vertices.checked_add(pos_acc.count).ok_or_else(|| {
                GltfError::LimitExceeded("cumulative vertex count overflow".into())
            })?;
            if total_vertices > MAX_GLTF_TOTAL_VERTICES {
                return Err(GltfError::LimitExceeded(format!(
                    "meshes[{mi}].primitives[{pi}] brings cumulative vertex count to {total_vertices} (max {MAX_GLTF_TOTAL_VERTICES})"
                )));
            }
            mesh_vertices = mesh_vertices
                .checked_add(pos_acc.count)
                .ok_or_else(|| GltfError::LimitExceeded("mesh vertex count overflow".into()))?;

            if let Some(na) = attrs.normal {
                let acc = accessors
                    .get(na)
                    .ok_or_else(|| GltfError::InvalidReference(format!("accessor {na}")))?;
                if acc.count != pos_acc.count {
                    return Err(GltfError::InvalidReference(format!(
                        "meshes[{mi}].primitives[{pi}] attribute NORMAL count {} != POSITION count {}",
                        acc.count, pos_acc.count
                    )));
                }
                if acc.kind != "VEC3" || acc.component_type != COMP_F32 {
                    return Err(GltfError::UnsupportedAccessorFormat(format!(
                        "expected VEC3/FLOAT on accessor {na}, got {}/{}",
                        sanitize_str_for_error(&acc.kind),
                        acc.component_type
                    )));
                }
                let _ = accessor_slice(na, 12, accessors, views, buffers)?;
            }
            if let Some(ua) = attrs.texcoord_0 {
                let acc = accessors
                    .get(ua)
                    .ok_or_else(|| GltfError::InvalidReference(format!("accessor {ua}")))?;
                if acc.count != pos_acc.count {
                    return Err(GltfError::InvalidReference(format!(
                        "meshes[{mi}].primitives[{pi}] attribute TEXCOORD_0 count {} != POSITION count {}",
                        acc.count, pos_acc.count
                    )));
                }
                if acc.kind != "VEC2" {
                    return Err(GltfError::UnsupportedAccessorFormat(format!(
                        "expected VEC2 UV on accessor {ua}, got {}",
                        sanitize_str_for_error(&acc.kind)
                    )));
                }
                let elem_b = match (acc.component_type, acc.normalized) {
                    (COMP_F32, _) => 8,
                    (COMP_U8, true) => 2,
                    (COMP_U16, true) => 4,
                    _ => {
                        return Err(GltfError::UnsupportedAccessorFormat(format!(
                            "unsupported UV componentType {} (normalized={})",
                            acc.component_type, acc.normalized
                        )));
                    }
                };
                let _ = accessor_slice(ua, elem_b, accessors, views, buffers)?;
            }
            if let Some(ta) = attrs.tangent {
                let acc = accessors
                    .get(ta)
                    .ok_or_else(|| GltfError::InvalidReference(format!("accessor {ta}")))?;
                if acc.count != pos_acc.count {
                    return Err(GltfError::InvalidReference(format!(
                        "meshes[{mi}].primitives[{pi}] attribute TANGENT count {} != POSITION count {}",
                        acc.count, pos_acc.count
                    )));
                }
                if acc.kind != "VEC4" || acc.component_type != COMP_F32 {
                    return Err(GltfError::UnsupportedAccessorFormat(format!(
                        "expected VEC4/FLOAT on accessor {ta}, got {}/{}",
                        sanitize_str_for_error(&acc.kind),
                        acc.component_type
                    )));
                }
                let _ = accessor_slice(ta, 16, accessors, views, buffers)?;
            }
            if let Some(ca) = attrs.color_0 {
                let acc = accessors
                    .get(ca)
                    .ok_or_else(|| GltfError::InvalidReference(format!("accessor {ca}")))?;
                if acc.count != pos_acc.count {
                    return Err(GltfError::InvalidReference(format!(
                        "meshes[{mi}].primitives[{pi}] attribute COLOR_0 count {} != POSITION count {}",
                        acc.count, pos_acc.count
                    )));
                }
                let comps = match acc.kind.as_str() {
                    "VEC3" => 3usize,
                    "VEC4" => 4usize,
                    _ => {
                        return Err(GltfError::UnsupportedAccessorFormat(format!(
                            "expected VEC3/VEC4 COLOR_0, got {}",
                            sanitize_str_for_error(&acc.kind)
                        )));
                    }
                };
                let elem_b = match (acc.component_type, acc.normalized) {
                    (COMP_F32, _) => comps * 4,
                    (COMP_U8, true) => comps,
                    (COMP_U16, true) => comps * 2,
                    _ => {
                        return Err(GltfError::UnsupportedAccessorFormat(format!(
                            "unsupported COLOR_0 componentType {}",
                            acc.component_type
                        )));
                    }
                };
                let _ = accessor_slice(ca, elem_b, accessors, views, buffers)?;
            }

            let prim_indices = match prim.indices {
                Some(ia) => {
                    let idx_acc = accessors
                        .get(ia)
                        .ok_or_else(|| GltfError::InvalidReference(format!("accessor {ia}")))?;
                    if idx_acc.count > MAX_GLTF_INDICES_PER_PRIMITIVE {
                        return Err(GltfError::LimitExceeded(format!(
                            "meshes[{mi}].primitives[{pi}] index count {} exceeds maximum {MAX_GLTF_INDICES_PER_PRIMITIVE}",
                            idx_acc.count
                        )));
                    }
                    if idx_acc.kind != "SCALAR" {
                        return Err(GltfError::UnsupportedAccessorFormat(format!(
                            "index accessor {ia} must be SCALAR, got {}",
                            sanitize_str_for_error(&idx_acc.kind)
                        )));
                    }
                    let elem_b = match idx_acc.component_type {
                        COMP_U8 => 1,
                        COMP_U16 => 2,
                        COMP_U32 => 4,
                        other => {
                            return Err(GltfError::UnsupportedAccessorFormat(format!(
                                "unsupported index componentType {other}"
                            )));
                        }
                    };
                    let _ = accessor_slice(ia, elem_b, accessors, views, buffers)?;
                    idx_acc.count
                }
                None => pos_acc.count,
            };
            if prim_indices < 3 || !prim_indices.is_multiple_of(3) {
                return Err(GltfError::InvalidReference(format!(
                    "meshes[{mi}].primitives[{pi}] index count {prim_indices} invalid for TRIANGLES"
                )));
            }
            total_indices = total_indices.checked_add(prim_indices).ok_or_else(|| {
                GltfError::LimitExceeded("cumulative index count overflow".into())
            })?;
            if total_indices > MAX_GLTF_TOTAL_INDICES {
                return Err(GltfError::LimitExceeded(format!(
                    "meshes[{mi}].primitives[{pi}] brings cumulative index count to {total_indices} (max {MAX_GLTF_TOTAL_INDICES})"
                )));
            }
            mesh_indices = mesh_indices
                .checked_add(prim_indices)
                .ok_or_else(|| GltfError::LimitExceeded("mesh index count overflow".into()))?;
        }

        plans.push(MeshPrePlan {
            total_vertices: mesh_vertices,
            total_indices: mesh_indices,
            prim_count: prims.len(),
        });
    }
    Ok(plans)
}

enum CycleDfsOp {
    Enter(usize),
    Exit(usize),
}

/// Iterative 3-colour DFS cycle detector across all nodes (`0..nodes.len()`), executed **before**
/// parent-pointer assignment so any directed cycle (including stem-into-cycle `0 -> 1 -> 2 -> 1`)
/// reliably reports [`GltfError::NodeCycle`] while acyclic diamond DAGs report
/// [`GltfError::MultipleParents`] (`#2047` Nit 10).
fn detect_node_cycles_iterative(nodes: &[GltfNode]) -> Result<(), GltfError> {
    let mut color = vec![0u8; nodes.len()]; // 0=white, 1=gray (active stack), 2=black (acyclic)
    let mut stack: Vec<CycleDfsOp> = Vec::with_capacity(nodes.len().min(64));

    for start in 0..nodes.len() {
        if color[start] != 0 {
            continue;
        }
        stack.push(CycleDfsOp::Enter(start));
        while let Some(op) = stack.pop() {
            match op {
                CycleDfsOp::Enter(u) => {
                    if color[u] == 1 {
                        return Err(GltfError::NodeCycle(u));
                    }
                    if color[u] == 2 {
                        continue;
                    }
                    color[u] = 1;
                    stack.push(CycleDfsOp::Exit(u));
                    for &v in nodes[u].children.iter().rev() {
                        if color[v] == 1 {
                            return Err(GltfError::NodeCycle(v));
                        }
                        if color[v] == 0 {
                            stack.push(CycleDfsOp::Enter(v));
                        }
                    }
                }
                CycleDfsOp::Exit(u) => {
                    color[u] = 2;
                }
            }
        }
    }
    Ok(())
}

/// Validates node mesh links, `MAX_GLTF_SCENE_SUBMESH_INSTANCES`,
/// `MAX_GLTF_SCENE_INSTANCED_VERTICES`, `MAX_GLTF_SCENE_INSTANCED_INDICES`, duplicate
/// `node.children`, `NodeCycle` vs `MultipleParents`, `MAX_GLTF_HIERARCHY_DEPTH`, active `scene`
/// range, and `scenes[*].nodes` duplicate/non-root invariants in Stage 1 — moving `children` and
/// `scene.nodes` without cloning any child vector.
fn validate_and_propagate_nodes_and_scenes(
    raw_nodes: Vec<RawNode>,
    raw_scenes: Option<Vec<RawScene>>,
    active_scene: Option<usize>,
    mesh_plans: &[MeshPrePlan],
) -> Result<(Vec<GltfNode>, Vec<usize>, usize, usize), GltfError> {
    let mut nodes: Vec<GltfNode> = Vec::with_capacity(raw_nodes.len());
    let mut total_scene_submesh_instances: usize = 0;
    let mut total_instanced_vertices: usize = 0;
    let mut total_instanced_indices: usize = 0;

    for (ni, n) in raw_nodes.into_iter().enumerate() {
        if let Some(mi) = n.mesh {
            let Some(plan) = mesh_plans.get(mi) else {
                return Err(GltfError::InvalidReference(format!(
                    "nodes[{ni}].mesh {mi} >= meshes.len() {}",
                    mesh_plans.len()
                )));
            };
            total_scene_submesh_instances = total_scene_submesh_instances
                .checked_add(plan.prim_count)
                .ok_or_else(|| {
                    GltfError::LimitExceeded(
                        "cumulative scene submesh instance count overflow".into(),
                    )
                })?;
            if total_scene_submesh_instances > MAX_GLTF_SCENE_SUBMESH_INSTANCES {
                return Err(GltfError::LimitExceeded(format!(
                    "nodes[{ni}] brings cumulative scene submesh instances to {total_scene_submesh_instances} (max {MAX_GLTF_SCENE_SUBMESH_INSTANCES})"
                )));
            }
            total_instanced_vertices = total_instanced_vertices
                .checked_add(plan.total_vertices)
                .ok_or_else(|| {
                    GltfError::LimitExceeded(
                        "cumulative scene instanced vertex count overflow".into(),
                    )
                })?;
            if total_instanced_vertices > MAX_GLTF_SCENE_INSTANCED_VERTICES {
                return Err(GltfError::LimitExceeded(format!(
                    "nodes[{ni}] brings cumulative instanced vertices to {total_instanced_vertices} (max {MAX_GLTF_SCENE_INSTANCED_VERTICES})"
                )));
            }
            total_instanced_indices = total_instanced_indices
                .checked_add(plan.total_indices)
                .ok_or_else(|| {
                    GltfError::LimitExceeded(
                        "cumulative scene instanced index count overflow".into(),
                    )
                })?;
            if total_instanced_indices > MAX_GLTF_SCENE_INSTANCED_INDICES {
                return Err(GltfError::LimitExceeded(format!(
                    "nodes[{ni}] brings cumulative instanced triangle indices to {total_instanced_indices} (max {MAX_GLTF_SCENE_INSTANCED_INDICES})"
                )));
            }
        }
        let (local_transform, local_matrix) =
            parse_node_transform(n.matrix, n.translation, n.rotation, n.scale);
        nodes.push(GltfNode {
            name: n.name,
            local_transform,
            local_matrix,
            world_matrix: local_matrix,
            mirrored_winding: is_mirrored_winding(local_matrix),
            parent: None,
            children: n.children,
            mesh_index: n.mesh,
        });
    }

    let node_count = nodes.len();
    let mut seen_in_node = vec![false; node_count];
    for (parent_idx, parent_node) in nodes.iter().enumerate() {
        for &child_idx in &parent_node.children {
            if child_idx >= node_count {
                return Err(GltfError::InvalidReference(format!(
                    "node {parent_idx} child {child_idx} >= nodes.len() {node_count}"
                )));
            }
            if seen_in_node[child_idx] {
                return Err(GltfError::InvalidReference(format!(
                    "nodes[{parent_idx}].children contains duplicate child index {child_idx}"
                )));
            }
            seen_in_node[child_idx] = true;
        }
        for &child_idx in &parent_node.children {
            seen_in_node[child_idx] = false;
        }
    }

    // Detect directed cycles FIRST (`NodeCycle`), then enforce single-parent tree (`MultipleParents`)
    // by index without cloning `nodes[parent_idx].children`!
    detect_node_cycles_iterative(&nodes)?;

    for parent_idx in 0..node_count {
        let child_len = nodes[parent_idx].children.len();
        for ci in 0..child_len {
            let child_idx = nodes[parent_idx].children[ci];
            if nodes[child_idx].parent.is_some() {
                return Err(GltfError::MultipleParents(child_idx));
            }
            nodes[child_idx].parent = Some(parent_idx);
        }
    }

    let mut state = vec![0u8; node_count];
    for start in 0..node_count {
        if nodes[start].parent.is_none() {
            propagate_nodes_iterative(start, &mut nodes, &mut state)?;
        }
    }
    if let Some(unreached) = state.iter().position(|&s| s != 2) {
        return Err(GltfError::NodeCycle(unreached));
    }

    let scenes_slice: &[RawScene] = raw_scenes.as_deref().unwrap_or(&[]);
    if let Some(active_idx) = active_scene
        && (scenes_slice.is_empty() || active_idx >= scenes_slice.len())
    {
        return Err(GltfError::InvalidReference(format!(
            "active scene index {active_idx} out of range for scenes.len() {}",
            scenes_slice.len()
        )));
    }

    let mut seen_root = vec![false; node_count];
    for (si, scene) in scenes_slice.iter().enumerate() {
        for &root_idx in &scene.nodes {
            if root_idx >= node_count {
                return Err(GltfError::InvalidReference(format!(
                    "scenes[{si}].nodes index {root_idx} >= nodes.len() {node_count}"
                )));
            }
            if seen_root[root_idx] {
                return Err(GltfError::InvalidReference(format!(
                    "scenes[{si}].nodes contains duplicate node index {root_idx}"
                )));
            }
            if let Some(parent_idx) = nodes[root_idx].parent {
                return Err(GltfError::InvalidReference(format!(
                    "scenes[{si}].nodes entry {root_idx} is not a root node (has parent {parent_idx})"
                )));
            }
            seen_root[root_idx] = true;
        }
        for &root_idx in &scene.nodes {
            seen_root[root_idx] = false;
        }
    }

    let scene_roots: Vec<usize> = match raw_scenes {
        Some(mut scenes_vec) => {
            let active = active_scene.unwrap_or(0);
            if active < scenes_vec.len() {
                std::mem::take(&mut scenes_vec[active].nodes)
            } else {
                Vec::new()
            }
        }
        None => (0..node_count)
            .filter(|&i| nodes[i].parent.is_none())
            .collect(),
    };

    Ok((
        nodes,
        scene_roots,
        total_instanced_vertices,
        total_instanced_indices,
    ))
}

enum NodeVisitOp {
    Enter {
        idx: usize,
        parent_world: Mat4,
        depth: usize,
    },
    Exit {
        idx: usize,
    },
}

/// Iterative heap-allocated 3-colour DFS world-matrix propagation with hard `MAX_GLTF_HIERARCHY_DEPTH`
/// cap (`O(1)` OS thread call-stack usage regardless of node count or nesting depth).
fn propagate_nodes_iterative(
    root_idx: usize,
    nodes: &mut [GltfNode],
    state: &mut [u8],
) -> Result<(), GltfError> {
    let mut stack = Vec::with_capacity(64);
    stack.push(NodeVisitOp::Enter {
        idx: root_idx,
        parent_world: Mat4::IDENTITY,
        depth: 1,
    });

    while let Some(op) = stack.pop() {
        match op {
            NodeVisitOp::Enter {
                idx,
                parent_world,
                depth,
            } => {
                if state[idx] == 1 {
                    return Err(GltfError::NodeCycle(idx));
                }
                if state[idx] == 2 {
                    continue;
                }
                if depth > MAX_GLTF_HIERARCHY_DEPTH {
                    return Err(GltfError::LimitExceeded(format!(
                        "node hierarchy depth {depth} at node {idx} exceeds maximum {MAX_GLTF_HIERARCHY_DEPTH}"
                    )));
                }
                state[idx] = 1;
                let world = parent_world * nodes[idx].local_matrix;
                nodes[idx].world_matrix = world;
                nodes[idx].mirrored_winding = is_mirrored_winding(world);
                stack.push(NodeVisitOp::Exit { idx });
                for &child in nodes[idx].children.iter().rev() {
                    stack.push(NodeVisitOp::Enter {
                        idx: child,
                        parent_world: world,
                        depth: depth + 1,
                    });
                }
            }
            NodeVisitOp::Exit { idx } => {
                state[idx] = 2;
            }
        }
    }
    Ok(())
}

fn parse_node_transform(
    matrix: Option<[f32; 16]>,
    translation: Option<[f32; 3]>,
    rotation: Option<[f32; 4]>,
    scale: Option<[f32; 3]>,
) -> (Transform, Mat4) {
    if let Some(cols) = matrix {
        let mat = Mat4::from_cols_array(&cols);
        let (s, r, p) = mat.to_scale_rotation_translation();
        return (
            Transform {
                position: p,
                rotation: r,
                scale: s,
            },
            mat,
        );
    }
    let position = translation.map_or(Vec3::ZERO, Vec3::from_array);
    let rot = rotation.map_or(Quat::IDENTITY, |[x, y, z, w]| {
        Quat::from_xyzw(x, y, z, w).normalize()
    });
    let sc = scale.map_or(Vec3::ONE, Vec3::from_array);
    let tf = Transform {
        position,
        rotation: rot,
        scale: sc,
    };
    let mat = Mat4::from_scale_rotation_translation(sc, rot, position);
    (tf, mat)
}

fn accessor_slice<'a>(
    acc_idx: usize,
    elem_bytes: usize,
    accessors: &[AccessorDesc],
    views: &[BufferViewDesc],
    buffers: &'a [BufferBacking<'_>],
) -> Result<(&'a [u8], usize, usize), GltfError> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| GltfError::InvalidReference(format!("accessor {acc_idx}")))?;
    if acc.count > MAX_GLTF_INDICES_PER_PRIMITIVE {
        return Err(GltfError::LimitExceeded(format!(
            "accessor {acc_idx} count {} exceeds maximum {MAX_GLTF_INDICES_PER_PRIMITIVE}",
            acc.count
        )));
    }
    let bv_idx = acc.buffer_view.ok_or_else(|| {
        GltfError::UnsupportedAccessorFormat(format!("sparse/zero accessor {acc_idx} unsupported"))
    })?;
    let bv = views
        .get(bv_idx)
        .ok_or_else(|| GltfError::InvalidReference(format!("bufferView {bv_idx}")))?;
    let stride = bv.byte_stride.unwrap_or(elem_bytes);
    if stride < elem_bytes {
        return Err(GltfError::InvalidReference(format!(
            "bufferView {bv_idx} stride {stride} < element size {elem_bytes}"
        )));
    }
    let start = bv.byte_offset.checked_add(acc.byte_offset).ok_or_else(|| {
        GltfError::InvalidReference(format!("accessor {acc_idx} byteOffset overflow"))
    })?;
    let needed = if acc.count == 0 {
        0
    } else {
        (acc.count - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(elem_bytes))
            .ok_or_else(|| {
                GltfError::InvalidReference(format!("accessor {acc_idx} byte span overflow"))
            })?
    };
    let view_end = bv
        .byte_offset
        .checked_add(bv.byte_length)
        .ok_or_else(|| GltfError::InvalidReference(format!("bufferView {bv_idx} end overflow")))?;
    let acc_end = start
        .checked_add(needed)
        .ok_or_else(|| GltfError::InvalidReference(format!("accessor {acc_idx} end overflow")))?;
    if acc_end > view_end {
        return Err(GltfError::InvalidReference(format!(
            "accessor {acc_idx} exceeds bufferView {bv_idx}"
        )));
    }
    Ok((
        &buffers[bv.buffer].as_slice()[start..acc_end],
        stride,
        acc.count,
    ))
}

#[derive(Clone, Copy)]
enum UvStream<'a> {
    None,
    F32 { slice: &'a [u8], stride: usize },
    U8Norm { slice: &'a [u8], stride: usize },
    U16Norm { slice: &'a [u8], stride: usize },
}

#[derive(Clone, Copy)]
enum ColorStream<'a> {
    None,
    F32 {
        slice: &'a [u8],
        stride: usize,
        comps: usize,
    },
    U8Norm {
        slice: &'a [u8],
        stride: usize,
        comps: usize,
    },
    U16Norm {
        slice: &'a [u8],
        stride: usize,
        comps: usize,
    },
}

#[inline]
fn decode_f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Streams a primitive's vertex attributes directly from borrowed `BIN` / `bufferView` slices into
/// `merged_vertices` without allocating any intermediate `Vec`s (`#2047` Should-Fix 2).
fn stream_primitive_vertices(
    attrs: &RawAttributes,
    pos_acc: usize,
    accessors: &[AccessorDesc],
    views: &[BufferViewDesc],
    buffers: &[BufferBacking<'_>],
    merged_vertices: &mut Vec<Vertex3d>,
) -> Result<usize, GltfError> {
    let (pos_slice, pos_stride, count) = accessor_slice(pos_acc, 12, accessors, views, buffers)?;

    let nrm_stream = match attrs.normal {
        Some(na) => {
            let (s, st, _) = accessor_slice(na, 12, accessors, views, buffers)?;
            Some((s, st))
        }
        None => None,
    };
    let uv_stream = match attrs.texcoord_0 {
        Some(ua) => {
            let acc = &accessors[ua];
            match (acc.component_type, acc.normalized) {
                (COMP_F32, _) => {
                    let (slice, stride, _) = accessor_slice(ua, 8, accessors, views, buffers)?;
                    UvStream::F32 { slice, stride }
                }
                (COMP_U8, true) => {
                    let (slice, stride, _) = accessor_slice(ua, 2, accessors, views, buffers)?;
                    UvStream::U8Norm { slice, stride }
                }
                (COMP_U16, true) => {
                    let (slice, stride, _) = accessor_slice(ua, 4, accessors, views, buffers)?;
                    UvStream::U16Norm { slice, stride }
                }
                _ => {
                    return Err(GltfError::UnsupportedAccessorFormat(format!(
                        "unsupported UV componentType {} (normalized={})",
                        acc.component_type, acc.normalized
                    )));
                }
            }
        }
        None => UvStream::None,
    };
    let tan_stream = match attrs.tangent {
        Some(ta) => {
            let (s, st, _) = accessor_slice(ta, 16, accessors, views, buffers)?;
            Some((s, st))
        }
        None => None,
    };
    let col_stream = match attrs.color_0 {
        Some(ca) => {
            let acc = &accessors[ca];
            let comps = if acc.kind == "VEC3" { 3usize } else { 4usize };
            match (acc.component_type, acc.normalized) {
                (COMP_F32, _) => {
                    let (slice, stride, _) =
                        accessor_slice(ca, comps * 4, accessors, views, buffers)?;
                    ColorStream::F32 {
                        slice,
                        stride,
                        comps,
                    }
                }
                (COMP_U8, true) => {
                    let (slice, stride, _) = accessor_slice(ca, comps, accessors, views, buffers)?;
                    ColorStream::U8Norm {
                        slice,
                        stride,
                        comps,
                    }
                }
                (COMP_U16, true) => {
                    let (slice, stride, _) =
                        accessor_slice(ca, comps * 2, accessors, views, buffers)?;
                    ColorStream::U16Norm {
                        slice,
                        stride,
                        comps,
                    }
                }
                _ => {
                    return Err(GltfError::UnsupportedAccessorFormat(format!(
                        "unsupported COLOR_0 componentType {}",
                        acc.component_type
                    )));
                }
            }
        }
        None => ColorStream::None,
    };

    for i in 0..count {
        let po = i * pos_stride;
        let position = [
            decode_f32_le(&pos_slice[po..po + 4]),
            decode_f32_le(&pos_slice[po + 4..po + 8]),
            decode_f32_le(&pos_slice[po + 8..po + 12]),
        ];
        let normal = match nrm_stream {
            Some((ns, nst)) => {
                let no = i * nst;
                [
                    decode_f32_le(&ns[no..no + 4]),
                    decode_f32_le(&ns[no + 4..no + 8]),
                    decode_f32_le(&ns[no + 8..no + 12]),
                ]
            }
            None => [0.0, 1.0, 0.0],
        };
        let uv0 = match uv_stream {
            UvStream::None => [0.0, 0.0],
            UvStream::F32 { slice, stride } => {
                let uo = i * stride;
                [
                    decode_f32_le(&slice[uo..uo + 4]),
                    decode_f32_le(&slice[uo + 4..uo + 8]),
                ]
            }
            UvStream::U8Norm { slice, stride } => {
                let uo = i * stride;
                [
                    f32::from(slice[uo]) / 255.0,
                    f32::from(slice[uo + 1]) / 255.0,
                ]
            }
            UvStream::U16Norm { slice, stride } => {
                let uo = i * stride;
                let u = u16::from_le_bytes([slice[uo], slice[uo + 1]]);
                let v = u16::from_le_bytes([slice[uo + 2], slice[uo + 3]]);
                [f32::from(u) / 65535.0, f32::from(v) / 65535.0]
            }
        };
        let tangent = match tan_stream {
            Some((ts, tst)) => {
                let to = i * tst;
                [
                    decode_f32_le(&ts[to..to + 4]),
                    decode_f32_le(&ts[to + 4..to + 8]),
                    decode_f32_le(&ts[to + 8..to + 12]),
                    decode_f32_le(&ts[to + 12..to + 16]),
                ]
            }
            None => [1.0, 0.0, 0.0, 1.0],
        };
        let color0 = match col_stream {
            ColorStream::None => [1.0, 1.0, 1.0, 1.0],
            ColorStream::F32 {
                slice,
                stride,
                comps,
            } => {
                let co = i * stride;
                [
                    decode_f32_le(&slice[co..co + 4]),
                    decode_f32_le(&slice[co + 4..co + 8]),
                    decode_f32_le(&slice[co + 8..co + 12]),
                    if comps == 4 {
                        decode_f32_le(&slice[co + 12..co + 16])
                    } else {
                        1.0
                    },
                ]
            }
            ColorStream::U8Norm {
                slice,
                stride,
                comps,
            } => {
                let co = i * stride;
                [
                    f32::from(slice[co]) / 255.0,
                    f32::from(slice[co + 1]) / 255.0,
                    f32::from(slice[co + 2]) / 255.0,
                    if comps == 4 {
                        f32::from(slice[co + 3]) / 255.0
                    } else {
                        1.0
                    },
                ]
            }
            ColorStream::U16Norm {
                slice,
                stride,
                comps,
            } => {
                let co = i * stride;
                let r = u16::from_le_bytes([slice[co], slice[co + 1]]);
                let g = u16::from_le_bytes([slice[co + 2], slice[co + 3]]);
                let b = u16::from_le_bytes([slice[co + 4], slice[co + 5]]);
                let a = if comps == 4 {
                    f32::from(u16::from_le_bytes([slice[co + 6], slice[co + 7]])) / 65535.0
                } else {
                    1.0
                };
                [
                    f32::from(r) / 65535.0,
                    f32::from(g) / 65535.0,
                    f32::from(b) / 65535.0,
                    a,
                ]
            }
        };

        merged_vertices.push(Vertex3d {
            position,
            normal,
            uv0,
            tangent,
            color0,
        });
    }
    Ok(count)
}

/// Streams a primitive's `0..vert_count_u32` local triangle indices directly into `merged_indices`
/// without allocating a temporary `local_indices: Vec<u32>`.
#[allow(clippy::too_many_arguments)]
fn stream_primitive_local_indices(
    prim_index: usize,
    indices_acc_opt: Option<usize>,
    vert_count: usize,
    vert_count_u32: u32,
    accessors: &[AccessorDesc],
    views: &[BufferViewDesc],
    buffers: &[BufferBacking<'_>],
    merged_indices: &mut Vec<u32>,
) -> Result<(), GltfError> {
    let Some(acc_idx) = indices_acc_opt else {
        merged_indices.extend(0..vert_count_u32);
        return Ok(());
    };
    let acc = &accessors[acc_idx];
    match acc.component_type {
        COMP_U8 => {
            let (slice, stride, count) = accessor_slice(acc_idx, 1, accessors, views, buffers)?;
            for i in 0..count {
                let idx = u32::from(slice[i * stride]);
                if idx >= vert_count_u32 {
                    return Err(GltfError::InvalidReference(format!(
                        "primitive {prim_index} index {idx} >= vertex count {vert_count}"
                    )));
                }
                merged_indices.push(idx);
            }
        }
        COMP_U16 => {
            let (slice, stride, count) = accessor_slice(acc_idx, 2, accessors, views, buffers)?;
            for i in 0..count {
                let off = i * stride;
                let idx = u32::from(u16::from_le_bytes([slice[off], slice[off + 1]]));
                if idx >= vert_count_u32 {
                    return Err(GltfError::InvalidReference(format!(
                        "primitive {prim_index} index {idx} >= vertex count {vert_count}"
                    )));
                }
                merged_indices.push(idx);
            }
        }
        COMP_U32 => {
            let (slice, stride, count) = accessor_slice(acc_idx, 4, accessors, views, buffers)?;
            for i in 0..count {
                let off = i * stride;
                let idx = u32::from_le_bytes([
                    slice[off],
                    slice[off + 1],
                    slice[off + 2],
                    slice[off + 3],
                ]);
                if idx >= vert_count_u32 {
                    return Err(GltfError::InvalidReference(format!(
                        "primitive {prim_index} index {idx} >= vertex count {vert_count}"
                    )));
                }
                merged_indices.push(idx);
            }
        }
        other => {
            return Err(GltfError::UnsupportedAccessorFormat(format!(
                "unsupported index componentType {other}"
            )));
        }
    }
    Ok(())
}

fn decode_data_uri_or_reject_external(
    uri: &str,
    max_decoded_bytes: usize,
) -> Result<(Option<String>, Vec<u8>), GltfError> {
    let Some(rest) = uri.strip_prefix("data:") else {
        return Err(GltfError::ExternalUriUnsupported(summarize_uri_for_error(
            uri,
        )));
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(GltfError::Base64Decode(
            "data URI missing comma separator".into(),
        ));
    };
    if meta.len() > 256 {
        return Err(GltfError::Base64Decode(format!(
            "data URI metadata header length {} exceeds 256 B",
            meta.len()
        )));
    }
    let mut parts = meta.split(';');
    let mime = parts.next().map(|s| s.trim().to_string());
    let is_b64 = meta
        .split(';')
        .any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !is_b64 {
        return Err(GltfError::Base64Decode(
            "data URI must specify ;base64 encoding".into(),
        ));
    }
    let decoded = decode_base64_bounded(payload, max_decoded_bytes)?;
    Ok((mime, decoded))
}

fn decode_base64_bounded(input: &str, max_decoded_bytes: usize) -> Result<Vec<u8>, GltfError> {
    let approx_len = (input.len() / 4).saturating_mul(3);
    if approx_len > max_decoded_bytes.saturating_add(4) {
        return Err(GltfError::LimitExceeded(format!(
            "base64 payload (~{approx_len} B) exceeds maximum {max_decoded_bytes}"
        )));
    }
    let mut out = Vec::with_capacity(approx_len.min(max_decoded_bytes));
    let mut buf = 0u32;
    let mut bits = 0u32;
    let mut saw_pad = false;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            saw_pad = true;
            continue;
        }
        if saw_pad {
            return Err(GltfError::Base64Decode(
                "unexpected character after '=' padding".into(),
            ));
        }
        let val = match b {
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'a'..=b'z' => u32::from(b - b'a' + 26),
            b'0'..=b'9' => u32::from(b - b'0' + 52),
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(GltfError::Base64Decode(format!(
                    "invalid base64 byte 0x{b:02x}"
                )));
            }
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            if out.len() >= max_decoded_bytes {
                return Err(GltfError::LimitExceeded(format!(
                    "decoded base64 payload exceeds maximum {max_decoded_bytes}"
                )));
            }
            let byte_u8 = u8::try_from((buf >> bits) & 0xFF).unwrap_or(0);
            out.push(byte_u8);
        }
    }
    Ok(out)
}

/// Encodes a single-mesh binary `.glb` container (with optional embedded `image/png` base-colour
/// texture and custom root node `Mat4`) for unit tests, examples, and deterministic fixtures.
pub fn encode_single_mesh_glb(
    mesh: &MeshAsset,
    base_color_srgb: Color,
    embedded_png: Option<&[u8]>,
) -> Vec<u8> {
    encode_mesh_glb_with_node_matrix(mesh, base_color_srgb, embedded_png, Mat4::IDENTITY)
}

/// Encodes a single-mesh binary `.glb` container with an explicit root node transform matrix.
pub fn encode_mesh_glb_with_node_matrix(
    mesh: &MeshAsset,
    base_color_srgb: Color,
    embedded_png: Option<&[u8]>,
    node_matrix: Mat4,
) -> Vec<u8> {
    let entries = [GlbMeshEntry {
        mesh,
        base_color_srgb,
        embedded_png,
        metallic: 0.1,
        roughness: 0.6,
    }];
    let nodes = [GlbNodeEntry {
        name: Some(mesh.label.clone().unwrap_or_else(|| "RootMesh".into())),
        mesh_index: Some(0),
        transform: Transform::IDENTITY,
        matrix_override: Some(node_matrix),
        children: Vec::new(),
    }];
    encode_multi_node_glb(&entries, &nodes, &[0])
}

/// One mesh + PBR material entry for [`encode_multi_node_glb`] (`ADR-0010` `M3`).
#[derive(Debug, Clone, Copy)]
pub struct GlbMeshEntry<'a> {
    /// Source geometry asset.
    pub mesh: &'a MeshAsset,
    /// Material base colour in sRGB.
    pub base_color_srgb: Color,
    /// Optional embedded `image/png` base-colour texture bytes.
    pub embedded_png: Option<&'a [u8]>,
    /// Metallic factor in `[0, 1]`.
    pub metallic: f32,
    /// Roughness factor in `[0, 1]`.
    pub roughness: f32,
}

impl<'a> GlbMeshEntry<'a> {
    /// Creates a dielectric PBR entry with optional embedded PNG texture.
    pub fn pbr(
        mesh: &'a MeshAsset,
        base_color_srgb: Color,
        roughness: f32,
        embedded_png: Option<&'a [u8]>,
    ) -> Self {
        Self {
            mesh,
            base_color_srgb,
            embedded_png,
            metallic: 0.08,
            roughness,
        }
    }
}

/// One scene-graph node entry for [`encode_multi_node_glb`] (`ADR-0010` `M3`).
#[derive(Debug, Clone)]
pub struct GlbNodeEntry {
    /// Optional authored node name.
    pub name: Option<String>,
    /// Optional index into the `meshes` slice passed to [`encode_multi_node_glb`].
    pub mesh_index: Option<usize>,
    /// Local TRS transform (serialized as `"translation"`, `"rotation"`, `"scale"` unless
    /// [`Self::matrix_override`] is set).
    pub transform: Transform,
    /// Optional explicit 4×4 column-major `"matrix"` override.
    pub matrix_override: Option<Mat4>,
    /// Child node indices into the `nodes` slice passed to [`encode_multi_node_glb`].
    pub children: Vec<usize>,
}

impl GlbNodeEntry {
    /// Creates a TRS node with optional mesh attachment and child node indices.
    pub fn trs(
        name: impl Into<String>,
        mesh_index: Option<usize>,
        transform: Transform,
        children: Vec<usize>,
    ) -> Self {
        Self {
            name: Some(name.into()),
            mesh_index,
            transform,
            matrix_override: None,
            children,
        }
    }
}

/// Encodes a multi-mesh, multi-material, multi-node binary glTF 2.0 (`.glb`) container with
/// optional embedded `image/png` textures and parent-child node hierarchies (`ADR-0010` `M3`).
pub fn encode_multi_node_glb(
    meshes: &[GlbMeshEntry<'_>],
    nodes: &[GlbNodeEntry],
    scene_roots: &[usize],
) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let pad4 = |b: &mut Vec<u8>| {
        while !b.len().is_multiple_of(4) {
            b.push(0);
        }
    };

    let mut buffer_views: Vec<serde_json::Value> = Vec::new();
    let mut accessors: Vec<serde_json::Value> = Vec::new();
    let mut images_json: Vec<serde_json::Value> = Vec::new();
    let mut textures_json: Vec<serde_json::Value> = Vec::new();
    let mut materials_json: Vec<serde_json::Value> = Vec::new();
    let mut meshes_json: Vec<serde_json::Value> = Vec::new();

    for (mi, entry) in meshes.iter().enumerate() {
        let mesh = entry.mesh;
        let v_count = mesh.vertices.len();
        let mut min_p = Vec3::splat(f32::INFINITY);
        let mut max_p = Vec3::splat(f32::NEG_INFINITY);

        pad4(&mut bin);
        let pos_off = bin.len();
        for v in &mesh.vertices {
            let p = Vec3::from_array(v.position);
            min_p = min_p.min(p);
            max_p = max_p.max(p);
            for c in v.position {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_off;

        let nrm_off = bin.len();
        for v in &mesh.vertices {
            for c in v.normal {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let nrm_len = bin.len() - nrm_off;

        let uv_off = bin.len();
        for v in &mesh.vertices {
            for c in v.uv0 {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let uv_len = bin.len() - uv_off;

        let tan_off = bin.len();
        for v in &mesh.vertices {
            for c in v.tangent {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let tan_len = bin.len() - tan_off;

        let indices_u32 = mesh.indices.to_u32_vec();
        let idx_off = bin.len();
        for &idx in &indices_u32 {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_len = bin.len() - idx_off;

        if !min_p.is_finite() {
            min_p = Vec3::ZERO;
            max_p = Vec3::ZERO;
        }

        let bv_base = buffer_views.len();
        buffer_views
            .push(serde_json::json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len }));
        buffer_views
            .push(serde_json::json!({ "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_len }));
        buffer_views
            .push(serde_json::json!({ "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len }));
        buffer_views
            .push(serde_json::json!({ "buffer": 0, "byteOffset": tan_off, "byteLength": tan_len }));
        buffer_views
            .push(serde_json::json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len }));

        let acc_base = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": bv_base,
            "componentType": COMP_F32,
            "count": v_count,
            "type": "VEC3",
            "min": [min_p.x, min_p.y, min_p.z],
            "max": [max_p.x, max_p.y, max_p.z]
        }));
        accessors.push(serde_json::json!({
            "bufferView": bv_base + 1,
            "componentType": COMP_F32,
            "count": v_count,
            "type": "VEC3"
        }));
        accessors.push(serde_json::json!({
            "bufferView": bv_base + 2,
            "componentType": COMP_F32,
            "count": v_count,
            "type": "VEC2"
        }));
        accessors.push(serde_json::json!({
            "bufferView": bv_base + 3,
            "componentType": COMP_F32,
            "count": v_count,
            "type": "VEC4"
        }));
        accessors.push(serde_json::json!({
            "bufferView": bv_base + 4,
            "componentType": COMP_U32,
            "count": indices_u32.len(),
            "type": "SCALAR"
        }));

        let lin = [
            srgb_channel_to_linear(entry.base_color_srgb.r),
            srgb_channel_to_linear(entry.base_color_srgb.g),
            srgb_channel_to_linear(entry.base_color_srgb.b),
            entry.base_color_srgb.a.clamp(0.0, 1.0),
        ];
        let mut pbr = serde_json::json!({
            "baseColorFactor": [lin[0], lin[1], lin[2], lin[3]],
            "metallicFactor": entry.metallic.clamp(0.0, 1.0),
            "roughnessFactor": entry.roughness.clamp(0.0, 1.0)
        });

        if let Some(png) = entry.embedded_png {
            pad4(&mut bin);
            let p_off = bin.len();
            bin.extend_from_slice(png);
            let p_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({
                "buffer": 0,
                "byteOffset": p_off,
                "byteLength": png.len()
            }));
            let img_idx = images_json.len();
            images_json.push(serde_json::json!({
                "bufferView": p_bv,
                "mimeType": "image/png"
            }));
            let tex_idx = textures_json.len();
            textures_json.push(serde_json::json!({ "source": img_idx }));
            pbr["baseColorTexture"] = serde_json::json!({ "index": tex_idx });
        }

        let mat_idx = materials_json.len();
        materials_json.push(serde_json::json!({
            "name": format!("Mat{mi}"),
            "pbrMetallicRoughness": pbr
        }));

        meshes_json.push(serde_json::json!({
            "name": mesh.label.clone().unwrap_or_else(|| format!("Mesh{mi}")),
            "primitives": [{
                "attributes": {
                    "POSITION": acc_base,
                    "NORMAL": acc_base + 1,
                    "TEXCOORD_0": acc_base + 2,
                    "TANGENT": acc_base + 3
                },
                "indices": acc_base + 4,
                "material": mat_idx,
                "mode": MODE_TRIANGLES
            }]
        }));
    }

    let nodes_json: Vec<serde_json::Value> = nodes
        .iter()
        .enumerate()
        .map(|(ni, node)| {
            let mut obj = serde_json::json!({
                "name": node.name.clone().unwrap_or_else(|| format!("Node{ni}"))
            });
            if let Some(mi) = node.mesh_index {
                obj["mesh"] = serde_json::json!(mi);
            }
            if !node.children.is_empty() {
                obj["children"] = serde_json::json!(node.children);
            }
            if let Some(mat) = node.matrix_override {
                obj["matrix"] = serde_json::json!(mat.to_cols_array());
            } else {
                let p = node.transform.position;
                let r = node.transform.rotation.normalize();
                let s = node.transform.scale;
                obj["translation"] = serde_json::json!([p.x, p.y, p.z]);
                obj["rotation"] = serde_json::json!([r.x, r.y, r.z, r.w]);
                obj["scale"] = serde_json::json!([s.x, s.y, s.z]);
            }
            obj
        })
        .collect();

    let total_bin_unpadded = bin.len();
    pad4(&mut bin);

    let mut doc = serde_json::json!({
        "asset": { "version": "2.0", "generator": "Patina engine_mesh M3" },
        "scene": 0,
        "scenes": [{ "nodes": scene_roots }],
        "nodes": nodes_json,
        "buffers": [{ "byteLength": total_bin_unpadded }],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "materials": materials_json,
        "meshes": meshes_json
    });
    if !images_json.is_empty() {
        doc["images"] = serde_json::Value::Array(images_json);
        doc["textures"] = serde_json::Value::Array(textures_json);
    }

    let mut json_bytes = serde_json::to_vec(&doc).expect("serialize multi-node glTF JSON");
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let total_len_u32 = u32::try_from(total_len).expect("GLB total length fits in u32");
    let json_len_u32 = u32::try_from(json_bytes.len()).expect("GLB JSON length fits in u32");
    let bin_len_u32 = u32::try_from(bin.len()).expect("GLB BIN length fits in u32");

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&total_len_u32.to_le_bytes());
    out.extend_from_slice(&json_len_u32.to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&bin_len_u32.to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::box_mesh;
    use serde_json::Value;

    fn make_tiny_2x2_png() -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, 2, 2);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            let pixels: [u8; 16] = [
                255, 64, 32, 255, 32, 200, 255, 255, 32, 200, 255, 255, 255, 64, 32, 255,
            ];
            writer.write_image_data(&pixels).unwrap();
        }
        buf
    }

    fn pack_raw_bytes_glb(json_raw: &[u8], bin_payload: &[u8]) -> Vec<u8> {
        let mut jb = json_raw.to_vec();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let mut bb = bin_payload.to_vec();
        while !bb.len().is_multiple_of(4) {
            bb.push(0);
        }
        let total = 12 + 8 + jb.len() + 8 + bb.len();
        let total_u32 = u32::try_from(total).unwrap();
        let jb_u32 = u32::try_from(jb.len()).unwrap();
        let bb_u32 = u32::try_from(bb.len()).unwrap();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&total_u32.to_le_bytes());
        out.extend_from_slice(&jb_u32.to_le_bytes());
        out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(&bb_u32.to_le_bytes());
        out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
        out.extend_from_slice(&bb);
        out
    }

    fn pack_custom_json_glb(json_val: &Value, bin_payload: &[u8]) -> Vec<u8> {
        let jb = serde_json::to_vec(json_val).unwrap();
        pack_raw_bytes_glb(&jb, bin_payload)
    }

    #[test]
    fn glb_round_trips_mesh_material_embedded_png_and_registers_handles() {
        let src_mesh = box_mesh(Vec3::new(1.5, 2.0, 1.0));
        let png_bytes = make_tiny_2x2_png();
        let glb = encode_single_mesh_glb(
            &src_mesh,
            Color::rgba(0.8, 0.35, 0.2, 1.0),
            Some(&png_bytes),
        );

        let mut assets = AssetServer::default();
        let scene = load_glb_from_bytes(&glb, &mut assets).expect("decode .glb");
        assert_eq!(scene.images.len(), 1);
        assert_eq!(scene.materials.len(), 1);
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.nodes.len(), 1);
        assert!(!scene.nodes[0].mirrored_winding);

        let loaded_mesh = assets.get(&scene.meshes[0]).unwrap();
        loaded_mesh.validate().unwrap();
        assert_eq!(loaded_mesh.vertices.len(), 24);
        assert_eq!(loaded_mesh.indices.triangle_count(), 12);
    }

    #[test]
    fn glb_rejects_jpeg_mime_and_external_uris_with_typed_errors() {
        let jpeg_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 4 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 4 }],
            "images": [{ "bufferView": 0, "mimeType": "image/jpeg" }]
        });
        let err = decode_glb_bytes(&pack_custom_json_glb(&jpeg_json, &[0xFF, 0xD8, 0xFF, 0xE0]))
            .expect_err("JPEG must be rejected");
        assert_eq!(err, GltfError::UnsupportedImageMime("image/jpeg".into()));

        let unlabeled_jpeg_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 4 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 4 }],
            "images": [{ "bufferView": 0 }]
        });
        let err2 = decode_glb_bytes(&pack_custom_json_glb(
            &unlabeled_jpeg_json,
            &[0xFF, 0xD8, 0xFF, 0xE0],
        ))
        .expect_err("unlabeled JPEG bufferView must be sniffed & rejected");
        assert_eq!(err2, GltfError::UnsupportedImageMime("image/jpeg".into()));

        let ext_uri_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 16, "uri": "external_mesh.bin" }]
        });
        let err3 = decode_glb_bytes(&pack_custom_json_glb(&ext_uri_json, &[0; 4]))
            .expect_err("external URI must be rejected");
        assert_eq!(
            err3,
            GltfError::ExternalUriUnsupported("external_mesh.bin".into())
        );
    }

    #[test]
    fn glb_detects_mirrored_node_winding_and_synthesizes_mikktspace_tangents() {
        let src_mesh = box_mesh(Vec3::ONE);
        let mirror_mat = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let glb = encode_mesh_glb_with_node_matrix(&src_mesh, Color::WHITE, None, mirror_mat);
        let doc = decode_glb_bytes(&glb).expect("decode mirrored glb");
        assert!(doc.nodes[0].mirrored_winding);

        let mut bin = Vec::new();
        let tri_pos: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]];
        let tri_uv: [[f32; 2]; 3] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
        for p in tri_pos {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for uv in tri_uv {
            for c in uv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let no_tan_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 24 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": COMP_F32, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": COMP_F32, "count": 3, "type": "VEC2" }
            ],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }
                }]
            }],
            "nodes": [{ "mesh": 0, "scale": [-1.0, -1.0, -1.0] }],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        let synth_doc = decode_glb_bytes(&pack_custom_json_glb(&no_tan_json, &bin)).unwrap();
        assert!(synth_doc.nodes[0].mirrored_winding);
        for v in &synth_doc.meshes[0].vertices {
            assert!((Vec3::from_array(v.normal) - Vec3::Z).length() < 1e-5);
            assert!((Vec3::from_slice(&v.tangent[0..3]) - Vec3::X).length() < 1e-5);
            assert_eq!(v.tangent[3], 1.0);
        }
    }

    #[test]
    fn glb_rejects_oversized_png_ihdr_bomb_before_allocating() {
        let mut fake_png = Vec::with_capacity(40);
        fake_png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        fake_png.extend_from_slice(&13u32.to_be_bytes());
        fake_png.extend_from_slice(b"IHDR");
        fake_png.extend_from_slice(&20_000u32.to_be_bytes());
        fake_png.extend_from_slice(&20_000u32.to_be_bytes());
        fake_png.extend_from_slice(&[8, 6, 0, 0, 0]);
        fake_png.extend_from_slice(&0u32.to_be_bytes());

        let bomb_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": fake_png.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": fake_png.len() }],
            "images": [{ "bufferView": 0, "mimeType": "image/png" }]
        });
        let glb = pack_custom_json_glb(&bomb_json, &fake_png);
        assert!(glb.len() < 360);
        let err =
            decode_glb_bytes(&glb).expect_err("20000x20000 PNG IHDR must be rejected pre-decode");
        assert!(matches!(err, GltfError::LimitExceeded(_)));
    }

    #[test]
    fn glb_iterative_node_traversal_survives_1mib_stack_and_enforces_node_and_depth_caps() {
        let build_chain_glb = |len: usize| -> Vec<u8> {
            let mut nodes = Vec::with_capacity(len);
            for i in 0..len {
                if i + 1 < len {
                    nodes.push(serde_json::json!({
                        "translation": [1.0, 0.0, 0.0],
                        "children": [i + 1]
                    }));
                } else {
                    nodes.push(serde_json::json!({
                        "translation": [1.0, 0.0, 0.0]
                    }));
                }
            }
            let j = serde_json::json!({
                "asset": { "version": "2.0" },
                "nodes": nodes,
                "scenes": [{ "nodes": [0] }],
                "scene": 0
            });
            pack_custom_json_glb(&j, &[])
        };

        let check_all = move || {
            let ok_glb = build_chain_glb(MAX_GLTF_HIERARCHY_DEPTH);
            let doc = decode_glb_bytes(&ok_glb).expect("256-deep chain must succeed");
            let leaf_x = doc.nodes[MAX_GLTF_HIERARCHY_DEPTH - 1]
                .world_matrix
                .w_axis
                .x;
            let expected_x = u16::try_from(MAX_GLTF_HIERARCHY_DEPTH)
                .map(f32::from)
                .unwrap_or(256.0);
            assert!((leaf_x - expected_x).abs() < 1e-3);

            let deep_glb = build_chain_glb(MAX_GLTF_HIERARCHY_DEPTH + 1);
            let deep_err =
                decode_glb_bytes(&deep_glb).expect_err("257-deep chain must hit depth cap");
            assert!(matches!(deep_err, GltfError::LimitExceeded(_)));

            let huge_glb = build_chain_glb(5_000);
            let huge_err =
                decode_glb_bytes(&huge_glb).expect_err("5,000-node chain must hit node cap");
            assert!(matches!(huge_err, GltfError::LimitExceeded(_)));

            let cycle_json = serde_json::json!({
                "asset": { "version": "2.0" },
                "nodes": [
                    { "children": [1] },
                    { "children": [0] }
                ]
            });
            let cycle_err = decode_glb_bytes(&pack_custom_json_glb(&cycle_json, &[]))
                .expect_err("2-node cycle must be rejected");
            assert!(matches!(cycle_err, GltfError::NodeCycle(_)));
        };

        #[cfg(not(target_family = "wasm"))]
        {
            std::thread::Builder::new()
                .name("gltf-1mib-stack-proof".into())
                .stack_size(1024 * 1024)
                .spawn(check_all)
                .expect("spawn 1 MiB stack thread")
                .join()
                .expect("1 MiB stack thread panicked or overflowed");
        }
        #[cfg(target_family = "wasm")]
        {
            check_all();
        }
    }

    #[test]
    fn glb_rejects_reused_accessor_and_bufferview_amplification_bombs_pre_read() {
        let vert_count = 2_001usize;
        let mut small_vert_bin = vec![0u8; vert_count * 12];
        small_vert_bin[0..4].copy_from_slice(&1.0f32.to_le_bytes());

        let mut vertex_bomb_meshes = Vec::new();
        let mut remaining_prims = 1_001usize;
        while remaining_prims > 0 {
            let chunk = remaining_prims.min(128);
            remaining_prims -= chunk;
            let prims: Vec<Value> = (0..chunk)
                .map(|_| serde_json::json!({ "attributes": { "POSITION": 0 } }))
                .collect();
            vertex_bomb_meshes.push(serde_json::json!({ "primitives": prims }));
        }
        let vertex_bomb_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": small_vert_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": small_vert_bin.len() }],
            "accessors": [{
                "bufferView": 0,
                "componentType": COMP_F32,
                "count": vert_count,
                "type": "VEC3"
            }],
            "meshes": vertex_bomb_meshes
        });
        let vertex_bomb_glb = pack_custom_json_glb(&vertex_bomb_json, &small_vert_bin);
        let err_v = decode_glb_bytes(&vertex_bomb_glb).expect_err(
            "reused POSITION accessor exceeding MAX_GLTF_TOTAL_VERTICES must fail pre-read",
        );
        match &err_v {
            GltfError::LimitExceeded(msg) => assert!(msg.contains("cumulative vertex count")),
            other => panic!("expected LimitExceeded, got {other:?}"),
        }

        let idx_count = 4_500usize;
        let mut small_idx_bin = vec![0u8; 36 + idx_count * 2];
        small_idx_bin[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        small_idx_bin[28..32].copy_from_slice(&1.0f32.to_le_bytes());
        let mut idx_bomb_meshes = Vec::new();
        let mut rem_idx_prims = 1_334usize;
        while rem_idx_prims > 0 {
            let chunk = rem_idx_prims.min(128);
            rem_idx_prims -= chunk;
            let prims: Vec<Value> = (0..chunk)
                .map(|_| serde_json::json!({ "attributes": { "POSITION": 0 }, "indices": 1 }))
                .collect();
            idx_bomb_meshes.push(serde_json::json!({ "primitives": prims }));
        }
        let idx_bomb_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": small_idx_bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": idx_count * 2 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": COMP_F32, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": COMP_U16, "count": idx_count, "type": "SCALAR" }
            ],
            "meshes": idx_bomb_meshes
        });
        let err_i = decode_glb_bytes(&pack_custom_json_glb(&idx_bomb_json, &small_idx_bin))
            .expect_err(
                "reused index accessor exceeding MAX_GLTF_TOTAL_INDICES must fail pre-read",
            );
        match &err_i {
            GltfError::LimitExceeded(msg) => assert!(msg.contains("cumulative index count")),
            other => panic!("expected LimitExceeded, got {other:?}"),
        }

        let mut prim_bomb_meshes = Vec::new();
        let mut rem_prims = MAX_GLTF_TOTAL_PRIMITIVES + 1;
        while rem_prims > 0 {
            let chunk = rem_prims.min(256);
            rem_prims -= chunk;
            let prims: Vec<Value> = (0..chunk)
                .map(|_| serde_json::json!({ "attributes": { "POSITION": 0 } }))
                .collect();
            prim_bomb_meshes.push(serde_json::json!({ "primitives": prims }));
        }
        let prim_bomb_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": COMP_F32, "count": 3, "type": "VEC3" }],
            "meshes": prim_bomb_meshes
        });
        let err_p = decode_glb_bytes(&pack_custom_json_glb(&prim_bomb_json, &[0u8; 36]))
            .expect_err("cumulative primitives > MAX_GLTF_TOTAL_PRIMITIVES must fail pre-read");
        match &err_p {
            GltfError::LimitExceeded(msg) => assert!(msg.contains("cumulative primitive count")),
            other => panic!("expected LimitExceeded, got {other:?}"),
        }

        let mut fake_16mib_ihdr = Vec::with_capacity(40);
        fake_16mib_ihdr.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        fake_16mib_ihdr.extend_from_slice(&13u32.to_be_bytes());
        fake_16mib_ihdr.extend_from_slice(b"IHDR");
        fake_16mib_ihdr.extend_from_slice(&2_048u32.to_be_bytes());
        fake_16mib_ihdr.extend_from_slice(&2_048u32.to_be_bytes());
        fake_16mib_ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        fake_16mib_ihdr.extend_from_slice(&0u32.to_be_bytes());
        fake_16mib_ihdr.extend_from_slice(&1u32.to_be_bytes());
        fake_16mib_ihdr.extend_from_slice(b"IDAT");
        fake_16mib_ihdr.push(0);
        fake_16mib_ihdr.extend_from_slice(&0u32.to_be_bytes());
        fake_16mib_ihdr.extend_from_slice(&0u32.to_be_bytes());
        fake_16mib_ihdr.extend_from_slice(b"IEND");
        fake_16mib_ihdr.extend_from_slice(&0u32.to_be_bytes());
        let imgs: Vec<Value> = (0..9)
            .map(|_| serde_json::json!({ "bufferView": 0, "mimeType": "image/png" }))
            .collect();
        let img_bomb_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": fake_16mib_ihdr.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": fake_16mib_ihdr.len() }],
            "images": imgs
        });
        let err_img = decode_glb_bytes(&pack_custom_json_glb(&img_bomb_json, &fake_16mib_ihdr))
            .expect_err("9x reused 16 MiB PNG IHDR must hit MAX_GLTF_TOTAL_IMAGE_BYTES pre-decode");
        match &err_img {
            GltfError::LimitExceeded(msg) => assert!(msg.contains("cumulative decoded RGBA size")),
            other => panic!("expected LimitExceeded pre-decode, got {other:?}"),
        }

        let mut tri36 = [0u8; 36];
        tri36[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        tri36[28..32].copy_from_slice(&1.0f32.to_le_bytes());
        let prims_64: Vec<Value> = (0..64)
            .map(|_| serde_json::json!({ "attributes": { "POSITION": 0 } }))
            .collect();
        let nodes_257: Vec<Value> = (0..257).map(|_| serde_json::json!({ "mesh": 0 })).collect();
        let inst_bomb_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": COMP_F32, "count": 3, "type": "VEC3" }],
            "meshes": [{ "primitives": prims_64 }],
            "nodes": nodes_257
        });
        let err_inst = decode_glb_bytes(&pack_custom_json_glb(&inst_bomb_json, &tri36))
            .expect_err("257 nodes x 64 submeshes > MAX_GLTF_SCENE_SUBMESH_INSTANCES must fail");
        assert!(matches!(err_inst, GltfError::LimitExceeded(_)));
    }

    #[test]
    fn glb_rejects_deep_json_nesting_bomb_pre_parse() {
        // Deep JSON nesting bomb (`> MAX_GLTF_JSON_DEPTH = 64`):
        let mut deep_json = br#"{"asset":{"version":"2.0"},"extras":"#.to_vec();
        deep_json.extend(std::iter::repeat_n(b'[', 128));
        deep_json.push(b'0');
        deep_json.extend(std::iter::repeat_n(b']', 128));
        deep_json.push(b'}');
        let err_deep = decode_glb_bytes(&pack_raw_bytes_glb(&deep_json, &[]))
            .expect_err("128-deep JSON nesting must be rejected pre-parse");
        assert!(matches!(err_deep, GltfError::LimitExceeded(_)));
    }

    #[test]
    fn glb_rejects_u32_overflow_counts_offsets_sparse_and_invalid_scenes_on_native_and_wasi() {
        // 1. `count: 4294967299` (2^32 + 3) and `byteOffset: 4294967296` (2^32) MUST NOT truncate
        //    to `3` and `0` on 32-bit `wasm32`!
        let mut tri36 = [0u8; 36];
        tri36[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        tri36[28..32].copy_from_slice(&1.0f32.to_le_bytes());

        let count_overflow_raw = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":4294967299,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
        let err_cnt = decode_glb_bytes(&pack_raw_bytes_glb(count_overflow_raw, &tri36))
            .expect_err("count = 2^32 + 3 must fail on both 32-bit wasm32 and 64-bit native");
        assert!(
            matches!(
                err_cnt,
                GltfError::InvalidReference(_) | GltfError::LimitExceeded(_)
            ),
            "got {err_cnt:?}"
        );

        let offset_overflow_raw = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteOffset":4294967296,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#;
        let err_off = decode_glb_bytes(&pack_raw_bytes_glb(offset_overflow_raw, &tri36))
            .expect_err("byteOffset = 2^32 must fail on both 32-bit wasm32 and 64-bit native");
        assert!(matches!(err_off, GltfError::InvalidReference(_)));

        // 2. `accessor.sparse` must be rejected explicitly even when `bufferView` is present!
        let sparse_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{
                "bufferView": 0,
                "componentType": COMP_F32,
                "count": 3,
                "type": "VEC3",
                "sparse": { "count": 1 }
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
        });
        let err_sparse = decode_glb_bytes(&pack_custom_json_glb(&sparse_json, &tri36))
            .expect_err("sparse accessor must be rejected");
        assert!(matches!(
            err_sparse,
            GltfError::UnsupportedAccessorFormat(_)
        ));

        // 3. Out-of-range `scene` (`scene >= scenes.len()` and `scene: 0` with `scenes: []`):
        let bad_scene1 = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 2,
            "scenes": [{ "nodes": [] }]
        });
        assert!(matches!(
            decode_glb_bytes(&pack_custom_json_glb(&bad_scene1, &[])),
            Err(GltfError::InvalidReference(_))
        ));
        let bad_scene2 = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": []
        });
        assert!(matches!(
            decode_glb_bytes(&pack_custom_json_glb(&bad_scene2, &[])),
            Err(GltfError::InvalidReference(_))
        ));

        // 4. Duplicate index in `scene.nodes` (`[0, 0]`), non-root child in `scene.nodes` (`[0, 1]`),
        //    duplicate index in `node.children` (`[1, 1]`), and oversized `scene.nodes` (`> 4096`):
        let dup_roots = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [{}],
            "scenes": [{ "nodes": [0, 0] }],
            "scene": 0
        });
        assert!(matches!(
            decode_glb_bytes(&pack_custom_json_glb(&dup_roots, &[])),
            Err(GltfError::InvalidReference(_))
        ));

        let non_root_in_scene = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [{ "children": [1] }, {}],
            "scenes": [{ "nodes": [0, 1] }],
            "scene": 0
        });
        assert!(matches!(
            decode_glb_bytes(&pack_custom_json_glb(&non_root_in_scene, &[])),
            Err(GltfError::InvalidReference(_))
        ));

        let dup_children = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [{ "children": [1, 1] }, {}],
            "scenes": [{ "nodes": [0] }],
            "scene": 0
        });
        assert!(matches!(
            decode_glb_bytes(&pack_custom_json_glb(&dup_children, &[])),
            Err(GltfError::InvalidReference(_))
        ));

        let many_roots: Vec<usize> = vec![0; MAX_GLTF_NODES + 1];
        let overflow_roots = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [{}],
            "scenes": [{ "nodes": many_roots }],
            "scene": 0
        });
        assert!(matches!(
            decode_glb_bytes(&pack_custom_json_glb(&overflow_roots, &[])),
            Err(GltfError::LimitExceeded(_))
        ));
    }

    #[test]
    fn glb_multi_node_hierarchy_propagates_trs_and_single_vs_double_mirror_winding() {
        let cube = box_mesh(Vec3::new(0.8, 1.0, 0.6));
        let png = make_tiny_2x2_png();
        let meshes = [
            GlbMeshEntry::pbr(&cube, Color::rgba(0.9, 0.4, 0.25, 1.0), 0.5, Some(&png)),
            GlbMeshEntry::pbr(&cube, Color::rgba(0.3, 0.75, 0.95, 0.35), 0.35, None),
        ];
        let nodes = [
            GlbNodeEntry::trs(
                "Root",
                Some(0),
                Transform::from_xyz(2.0, 1.0, -3.0),
                vec![1],
            ),
            GlbNodeEntry::trs(
                "MirroredParent",
                Some(0),
                Transform {
                    position: Vec3::new(1.5, 0.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::new(-1.0, 1.0, 1.0),
                },
                vec![2, 3],
            ),
            GlbNodeEntry::trs(
                "SingleMirroredLeaf",
                Some(1),
                Transform::from_xyz(0.5, 2.0, 0.0),
                vec![],
            ),
            GlbNodeEntry::trs(
                "DoubleMirroredLeaf",
                Some(1),
                Transform {
                    position: Vec3::new(0.5, -1.0, 0.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::new(-1.0, 1.0, 1.0),
                },
                vec![],
            ),
        ];
        let glb = encode_multi_node_glb(&meshes, &nodes, &[0]);
        let mut assets = AssetServer::default();
        let scene = load_glb_from_bytes(&glb, &mut assets).expect("decode multi-node .glb");

        assert_eq!(scene.images.len(), 1);
        assert_eq!(scene.materials.len(), 2);
        assert_eq!(scene.meshes.len(), 2);
        assert_eq!(scene.nodes.len(), 4);
        assert_eq!(scene.scene_roots, vec![0]);

        assert!(!scene.nodes[0].mirrored_winding);
        assert!(scene.nodes[1].mirrored_winding);
        assert!(scene.nodes[2].mirrored_winding);
        assert!(!scene.nodes[3].mirrored_winding);

        let leaf2_pos = scene.nodes[2].world_matrix.w_axis.truncate();
        let leaf3_pos = scene.nodes[3].world_matrix.w_axis.truncate();
        assert!((leaf2_pos - Vec3::new(3.0, 3.0, -3.0)).length() < 1e-5);
        assert!((leaf3_pos - Vec3::new(3.0, 0.0, -3.0)).length() < 1e-5);
    }

    fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in chunk_type.iter().chain(data.iter()) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                let mask = if (crc & 1) != 0 { 0xEDB8_8320 } else { 0 };
                crc = (crc >> 1) ^ mask;
            }
        }
        !crc
    }

    fn splice_png_chunk_with_valid_crc(
        base_png: &[u8],
        chunk_type: &[u8; 4],
        payload: &[u8],
    ) -> Vec<u8> {
        let len_u32 = u32::try_from(payload.len()).unwrap();
        let crc = png_crc32(chunk_type, payload);
        let mut out = Vec::with_capacity(base_png.len() + 12 + payload.len());
        out.extend_from_slice(&base_png[..33]);
        out.extend_from_slice(&len_u32.to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(payload);
        out.extend_from_slice(&crc.to_be_bytes());
        out.extend_from_slice(&base_png[33..]);
        out
    }

    /// Builds a 100% RFC 1950/1951 spec-valid zlib stream whose compressed representation is
    /// `~26.6 KiB` (`<= 64 KiB` ancillary cap!) while inflating to `1 + repeats * 258` zero bytes
    /// (`> 4 MiB` when `repeats = 16_384`), exercising `png::Decoder` `iCCP` decompression with
    /// ignore flags both ON and OFF (`#2047` Blocker Fix D(v)).
    fn build_valid_zlib_zero_bomb(repeats_258: usize) -> Vec<u8> {
        struct LsBitWriter {
            bytes: Vec<u8>,
            cur: u8,
            bit_pos: u8,
        }
        impl LsBitWriter {
            fn push_bit(&mut self, bit: u8) {
                self.cur |= (bit & 1) << self.bit_pos;
                self.bit_pos += 1;
                if self.bit_pos == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.bit_pos = 0;
                }
            }
            fn push_lsb(&mut self, val: u8, count: u8) {
                for i in 0..count {
                    self.push_bit((val >> i) & 1);
                }
            }
            fn push_huff_msb(&mut self, code: u16, count: u8) {
                for i in (0..count).rev() {
                    let b = u8::try_from((code >> i) & 1).unwrap_or(0);
                    self.push_bit(b);
                }
            }
            fn finish(mut self) -> Vec<u8> {
                if self.bit_pos > 0 {
                    self.bytes.push(self.cur);
                }
                self.bytes
            }
        }

        let mut bw = LsBitWriter {
            bytes: vec![0x78, 0x01], // RFC 1950 zlib header (CMF=0x78, FLG=0x01)
            cur: 0,
            bit_pos: 0,
        };
        bw.push_lsb(1, 1); // BFINAL = 1
        bw.push_lsb(0b01, 2); // BTYPE = 01 (fixed Huffman)
        bw.push_huff_msb(0b0011_0000, 8); // Literal 0x00 (1 byte)
        for _ in 0..repeats_258 {
            bw.push_huff_msb(0b1100_0101, 8); // Symbol 285 -> length 258 (0 extra bits)
            bw.push_huff_msb(0b0_0000, 5); // Distance code 0 -> distance 1 (0 extra bits)
        }
        bw.push_huff_msb(0b000_0000, 7); // End-of-block symbol 256
        let mut out = bw.finish();

        // Adler-32 of `N` zero bytes: s1 = 1, s2 = N % 65521.
        let total_inflated = 1usize + repeats_258 * 258;
        let s2 = u32::try_from(total_inflated % 65_521).unwrap();
        let adler32 = (s2 << 16) | 1u32;
        out.extend_from_slice(&adler32.to_be_bytes());
        out
    }

    #[test]
    fn glb_m3_r3_blocker_png_span_dedup_input_budget_framing_and_iccp_policy() {
        let small_png = make_tiny_2x2_png();
        assert!(small_png.len() < 512);

        // (i-a) 1,024 distinct `bufferViews` aliasing the exact same `(buffer, byteOffset, byteLength)`
        //       span of a small valid PNG (`<= 32 MiB` cumulative raw input) must decode AT MOST ONCE!
        let views_1024: Vec<Value> = (0..MAX_GLTF_IMAGES)
            .map(|_| serde_json::json!({ "buffer": 0, "byteOffset": 0, "byteLength": small_png.len() }))
            .collect();
        let imgs_1024: Vec<Value> = (0..MAX_GLTF_IMAGES)
            .map(|vi| serde_json::json!({ "bufferView": vi, "mimeType": "image/png" }))
            .collect();
        let aliased_ok_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": small_png.len() }],
            "bufferViews": views_1024,
            "images": imgs_1024
        });
        let (aliased_doc, aliased_stats) =
            decode_glb_bytes_with_stats(&pack_custom_json_glb(&aliased_ok_json, &small_png))
                .expect("1,024 aliased bufferViews over one small valid PNG must succeed");
        assert_eq!(aliased_doc.images.len(), MAX_GLTF_IMAGES);
        assert_eq!(
            aliased_stats.unique_png_decodes, 1,
            "span-keyed deduplication must run png::Decoder exactly once across 1,024 aliased bufferViews"
        );
        assert_eq!(
            aliased_stats.total_png_input_bytes,
            MAX_GLTF_IMAGES * small_png.len()
        );

        // (i-b) 1,024 distinct `bufferViews` aliasing a 40 KiB PNG (`40 MiB > 32 MiB` cumulative PNG input)
        //       must be rejected in Stage 1 by `MAX_GLTF_TOTAL_PNG_INPUT_BYTES` BEFORE any PNG decode!
        let valid_40k_anc = vec![0u8; 40 * 1024];
        let png_40k = splice_png_chunk_with_valid_crc(&small_png, b"zTXt", &valid_40k_anc);
        assert!(png_40k.len() > 40 * 1024 && png_40k.len() < 64 * 1024);
        let views_over: Vec<Value> = (0..MAX_GLTF_IMAGES)
            .map(|_| serde_json::json!({ "buffer": 0, "byteOffset": 0, "byteLength": png_40k.len() }))
            .collect();
        let imgs_over: Vec<Value> = (0..MAX_GLTF_IMAGES)
            .map(|vi| serde_json::json!({ "bufferView": vi, "mimeType": "image/png" }))
            .collect();
        let aliased_over_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": png_40k.len() }],
            "bufferViews": views_over,
            "images": imgs_over
        });
        let over_err = decode_glb_bytes(&pack_custom_json_glb(&aliased_over_json, &png_40k))
            .expect_err(
                "1,024 x 40 KiB PNG input (> 32 MiB) must be rejected by Stage 1 PNG input budget",
            );
        assert!(matches!(over_err, GltfError::LimitExceeded(_)));

        // (ii) Overlapping PNG spans:
        //      - 1,024 overlapping 40 KiB spans -> rejected by `MAX_GLTF_TOTAL_PNG_INPUT_BYTES`!
        //      - Small count of overlapping spans (`[0..len+16]` trailing garbage / `[4..len+4]` bad sig)
        //        -> rejected pre-decode by `validate_png_chunk_framing`!
        let mut padded_bin = small_png.clone();
        padded_bin.extend_from_slice(&[0u8; 4096]);
        let overlap_small_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": padded_bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": small_png.len() + 16 },
                { "buffer": 0, "byteOffset": 4, "byteLength": small_png.len() }
            ],
            "images": [
                { "bufferView": 0, "mimeType": "image/png" },
                { "bufferView": 1, "mimeType": "image/png" }
            ]
        });
        let overlap_err = decode_glb_bytes(&pack_custom_json_glb(&overlap_small_json, &padded_bin))
            .expect_err("overlapping PNG span with trailing bytes must fail pre-decode framing");
        assert!(matches!(overlap_err, GltfError::ImageDecode(_)));

        // (iii) Unknown ancillary chunk (`foOb` > 64 KiB) & unknown critical chunk (`FOOB` 8 B):
        let big_unknown =
            splice_png_chunk_with_valid_crc(&small_png, b"foOb", &vec![0u8; 64 * 1024 + 1]);
        let unk_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": big_unknown.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": big_unknown.len() }],
            "images": [{ "bufferView": 0, "mimeType": "image/png" }]
        });
        let unk_err = decode_glb_bytes(&pack_custom_json_glb(&unk_json, &big_unknown))
            .expect_err("foOb > 64 KiB must be rejected pre-decode");
        assert!(matches!(unk_err, GltfError::LimitExceeded(_)));

        let crit_unknown = splice_png_chunk_with_valid_crc(&small_png, b"FOOB", &[1, 2, 3, 4]);
        assert!(matches!(
            decode_png_bytes_with_metadata_policy(0, &crit_unknown, true),
            Err(GltfError::ImageDecode(_))
        ));

        // (iv) Chunk spam (2,000 tiny ancillary chunks & 2,000 1-byte IDAT chunks) rejected pre-decode:
        let mut anc_spam = Vec::with_capacity(small_png.len() + 2_000 * 12);
        anc_spam.extend_from_slice(&small_png[..33]);
        for _ in 0..2_000 {
            anc_spam.extend_from_slice(&0u32.to_be_bytes());
            anc_spam.extend_from_slice(b"foOb");
            anc_spam.extend_from_slice(&0u32.to_be_bytes());
        }
        anc_spam.extend_from_slice(&small_png[33..]);
        let spam_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": anc_spam.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": anc_spam.len() }],
            "images": [{ "bufferView": 0, "mimeType": "image/png" }]
        });
        assert!(matches!(
            decode_glb_bytes(&pack_custom_json_glb(&spam_json, &anc_spam)),
            Err(GltfError::LimitExceeded(_))
        ));

        // (v) Compressed `iCCP` tested with ignore flags BOTH ON and OFF:
        //     - `> 64 KiB` compressed `iCCP` is rejected pre-decode even when `ignore_metadata = false`!
        let oversized_iccp_png =
            splice_png_chunk_with_valid_crc(&small_png, b"iCCP", &vec![0u8; 70 * 1024]);
        assert!(matches!(
            decode_png_bytes_with_metadata_policy(0, &oversized_iccp_png, true),
            Err(GltfError::LimitExceeded(_))
        ));
        assert!(matches!(
            decode_png_bytes_with_metadata_policy(0, &oversized_iccp_png, false),
            Err(GltfError::LimitExceeded(_))
        ));

        //     - `<= 64 KiB` valid RFC 1950 zlib `iCCP` inflating to ~4.03 MiB (`16,384 * 258 + 1` B):
        //       succeeds cleanly when `ignore_metadata = true` AND fails closed via `png::Limits`
        //       (`expected_rgba + 64 KiB = 65,552 B << 4 MiB`) when `ignore_metadata = false`!
        let zlib_stream = build_valid_zlib_zero_bomb(16_384);
        assert!(zlib_stream.len() < 32 * 1024);
        let mut iccp_payload = b"sRGB\0\0".to_vec(); // NUL-terminated profile name + compression method 0
        iccp_payload.extend_from_slice(&zlib_stream);
        assert!(iccp_payload.len() <= engine_assets::MAX_PNG_ANCILLARY_CHUNK_BYTES);
        let bomb_iccp_png = splice_png_chunk_with_valid_crc(&small_png, b"iCCP", &iccp_payload);

        let img_ignored = decode_png_bytes_with_metadata_policy(0, &bomb_iccp_png, true)
            .expect("<= 64 KiB compressed iCCP must decode cleanly when ignore_metadata=true");
        assert_eq!((img_ignored.width, img_ignored.height), (2, 2));

        let err_unignored = decode_png_bytes_with_metadata_policy(0, &bomb_iccp_png, false)
            .expect_err(
                "<= 64 KiB iCCP inflating to 4 MiB must hit png::Limits when ignore_metadata=false",
            );
        assert!(matches!(err_unignored, GltfError::ImageDecode(_)));
    }

    #[test]
    fn glb_m3_r3_shared_deser_budgets_instanced_draw_budget_and_all_nits() {
        // 1. Should-Fix 1a: `4,079` nodes x `2,049` children -> aborted mid-stream at cumulative entry 4,097!
        let children_row: Vec<usize> = (1..=2049).collect();
        let mut raw_children_json = Vec::from(&b"{\"asset\":{\"version\":\"2.0\"},\"nodes\":["[..]);
        let row_bytes =
            serde_json::to_vec(&serde_json::json!({ "children": children_row })).unwrap();
        for i in 0..16 {
            if i > 0 {
                raw_children_json.push(b',');
            }
            raw_children_json.extend_from_slice(&row_bytes);
        }
        raw_children_json.extend_from_slice(b"]}");
        let err_children = decode_glb_bytes(&pack_raw_bytes_glb(&raw_children_json, &[]))
            .expect_err("cumulative node.children > MAX_GLTF_NODES must abort mid-stream");
        assert!(matches!(err_children, GltfError::LimitExceeded(_)));

        // 2. Should-Fix 1b: `1,024` meshes x `256` `{}` primitives -> aborted mid-stream at primitive 2,049!
        let mut mesh_256 = Vec::from(&b"{\"primitives\":["[..]);
        for p in 0..256 {
            if p > 0 {
                mesh_256.push(b',');
            }
            mesh_256.extend_from_slice(b"{}");
        }
        mesh_256.extend_from_slice(b"]}");
        let mut raw_prims_json = Vec::from(&b"{\"asset\":{\"version\":\"2.0\"},\"meshes\":["[..]);
        for m in 0..16 {
            if m > 0 {
                raw_prims_json.push(b',');
            }
            raw_prims_json.extend_from_slice(&mesh_256);
        }
        raw_prims_json.extend_from_slice(b"]}");
        let err_prims = decode_glb_bytes(&pack_raw_bytes_glb(&raw_prims_json, &[]))
            .expect_err("cumulative meshes[*].primitives > 2,048 must abort mid-stream");
        assert!(matches!(err_prims, GltfError::LimitExceeded(_)));

        // 3. Should-Fix 3: Stage 1 instanced draw-work budget (`MAX_GLTF_SCENE_INSTANCED_INDICES = 12,000,000`):
        //    One 3,000-triangle (9,000-index) mesh instanced across 1,400 nodes = 12,600,000 > 12,000,000!
        let mut tri_bin = vec![0u8; 36]; // 3 vertices (12 B each)
        tri_bin[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        tri_bin[28..32].copy_from_slice(&1.0f32.to_le_bytes());
        let idx_count = 9_000usize;
        for k in 0..idx_count {
            let v = u16::try_from(k % 3).unwrap();
            tri_bin.extend_from_slice(&v.to_le_bytes());
        }
        let inst_nodes: Vec<Value> = (0..1_400)
            .map(|_| serde_json::json!({ "mesh": 0 }))
            .collect();
        let inst_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": tri_bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": idx_count * 2 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": idx_count, "type": "SCALAR" }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "nodes": inst_nodes
        });
        let err_inst = decode_glb_bytes(&pack_custom_json_glb(&inst_json, &tri_bin)).expect_err(
            "1,400 x 9,000 = 12.6M instanced indices must exceed MAX_GLTF_SCENE_INSTANCED_INDICES",
        );
        assert!(matches!(err_inst, GltfError::LimitExceeded(_)));

        // 4. Nit 2: `"sparse": null` MUST be rejected just like `"sparse": { ... }`!
        let sparse_null_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "sparse": null
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "nodes": [{ "mesh": 0 }]
        });
        let err_sparse_null =
            decode_glb_bytes(&pack_custom_json_glb(&sparse_null_json, &tri_bin[..36]))
                .expect_err("`\"sparse\": null` must be rejected");
        assert!(matches!(
            err_sparse_null,
            GltfError::UnsupportedAccessorFormat(_)
        ));

        // 5. Nit 3: 1 MiB attacker string (containing spoofed `__PATINA_GLTF_LIMIT__:`) in an integer
        //    field must NOT misclassify as `LimitExceeded` and must NOT echo attacker bytes (`<= 200 B`)!
        let mut attacker_str = String::from("__PATINA_GLTF_LIMIT__:spoof_");
        attacker_str.push_str(&"A".repeat(1024 * 1024));
        let bad_int_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": attacker_str
        });
        let err_bad_int = decode_glb_bytes(&pack_custom_json_glb(&bad_int_json, &[]))
            .expect_err("1 MiB string in `scene` integer field must fail");
        assert!(
            matches!(err_bad_int, GltfError::JsonSyntax(_)),
            "spoofed LIMIT_ERR_TAG inside JSON string must stay JsonSyntax, got {err_bad_int:?}"
        );
        let rendered_bad_int = err_bad_int.to_string();
        assert!(
            rendered_bad_int.len() <= 200 && !rendered_bad_int.contains("AAAA"),
            "serde error must be <= 200 B with zero echoed attacker string, got len={}: {rendered_bad_int}",
            rendered_bad_int.len()
        );

        // 6. Nit 4: Multi-megabyte external `uri` must be truncated (`err.to_string().len() < 256`)!
        let huge_uri = format!(
            "https://example.invalid/{}.bin",
            "x".repeat(2 * 1024 * 1024)
        );
        let huge_uri_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 16, "uri": huge_uri }]
        });
        let err_uri = decode_glb_bytes(&pack_custom_json_glb(&huge_uri_json, &[]))
            .expect_err("external URI must fail");
        assert!(matches!(err_uri, GltfError::ExternalUriUnsupported(_)));
        assert!(
            err_uri.to_string().len() < 256,
            "redacted URI error must be < 256 B, got {} B",
            err_uri.to_string().len()
        );

        // 7. Nit 8: `buffers[0].byteLength = 16` inside a `64`-byte `BIN` chunk must reject a
        //    `bufferView` reading `0..32` past `buffers[0].byteLength`!
        let bin_64 = vec![0u8; 64];
        let short_buf_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 16 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 32 }]
        });
        let err_short_buf = decode_glb_bytes(&pack_custom_json_glb(&short_buf_json, &bin_64))
            .expect_err(
                "bufferView exceeding buffers[0].byteLength=16 inside 64-byte BIN must fail",
            );
        assert!(matches!(err_short_buf, GltfError::InvalidReference(_)));

        // 8. Nit 10: Distinguish diamond DAG (`MultipleParents(3)`) from true cycles (`NodeCycle`)!
        let diamond_dag_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [
                { "children": [1, 2] },
                { "children": [3] },
                { "children": [3] },
                {}
            ]
        });
        let err_dag = decode_glb_bytes(&pack_custom_json_glb(&diamond_dag_json, &[]))
            .expect_err("diamond DAG must fail");
        assert_eq!(err_dag, GltfError::MultipleParents(3));

        let cycle_2_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [
                { "children": [1] },
                { "children": [0] }
            ]
        });
        let err_cyc2 = decode_glb_bytes(&pack_custom_json_glb(&cycle_2_json, &[]))
            .expect_err("0 <-> 1 cycle must fail");
        assert!(matches!(err_cyc2, GltfError::NodeCycle(_)));

        let stem_cycle_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [
                { "children": [1] },
                { "children": [2] },
                { "children": [1] }
            ]
        });
        let err_stem_cyc = decode_glb_bytes(&pack_custom_json_glb(&stem_cycle_json, &[]))
            .expect_err("0 -> 1 -> 2 -> 1 stem cycle must report NodeCycle, not MultipleParents");
        assert_eq!(err_stem_cyc, GltfError::NodeCycle(1));
    }

    #[test]
    fn glb_m3_r3_1_sanitizes_control_and_long_strings_in_post_parse_errors() {
        // Build a 4,096-byte (`MAX_GLTF_SHORT_STRING_BYTES`) hostile string packed with ASCII
        // control bytes (`\x00..\x1f`, ANSI CSI `\x1b[31m`, `\n`, `\r`, `\x7f`) and trailing text.
        let mut hostile_4k = String::with_capacity(4_096);
        let seed = "\u{0000}\u{0007}\u{001b}[31mPWN\r\n\t\u{007f}_BAD_";
        while hostile_4k.len() + seed.len() <= 4_096 {
            hostile_4k.push_str(seed);
        }
        while hostile_4k.len() < 4_096 {
            hostile_4k.push('X');
        }
        assert_eq!(hostile_4k.len(), 4_096);

        let assert_clean_bounded_error = |label: &str, err: &GltfError| {
            let msg = err.to_string();
            assert!(
                msg.len() < 200,
                "{label}: error message length {} >= 200 B: {msg:?}",
                msg.len()
            );
            assert!(
                msg.bytes().all(|b| (0x20..=0x7E).contains(&b)),
                "{label}: error message contains control or non-ASCII-printable byte: {msg:?}"
            );
            assert!(
                !msg.contains("\u{001b}"),
                "{label}: ANSI escape survived sanitization"
            );
            assert!(
                msg.contains("(len=4096 B)"),
                "{label}: expected truncated length suffix `(len=4096 B)` in {msg:?}"
            );
        };

        // 1. `asset.version` (`UnsupportedVersion`)
        let ver_json = serde_json::json!({
            "asset": { "version": hostile_4k }
        });
        let ver_err = decode_glb_bytes(&pack_custom_json_glb(&ver_json, &[]))
            .expect_err("hostile asset.version must fail");
        assert!(matches!(ver_err, GltfError::UnsupportedVersion(_)));
        assert_clean_bounded_error("asset.version", &ver_err);

        // 2. `accessor.type` across POSITION, NORMAL, TEXCOORD_0, TANGENT, COLOR_0, and indices!
        let mut dummy_bin = vec![0u8; 64];
        dummy_bin[12..16].copy_from_slice(&1.0f32.to_le_bytes());
        dummy_bin[28..32].copy_from_slice(&1.0f32.to_le_bytes());

        for attr_role in [
            "POSITION",
            "NORMAL",
            "TEXCOORD_0",
            "TANGENT",
            "COLOR_0",
            "INDICES",
        ] {
            let acc_json = if attr_role == "POSITION" {
                serde_json::json!({
                    "asset": { "version": "2.0" },
                    "buffers": [{ "byteLength": 64 }],
                    "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
                    "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": hostile_4k }],
                    "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }]
                })
            } else if attr_role == "INDICES" {
                serde_json::json!({
                    "asset": { "version": "2.0" },
                    "buffers": [{ "byteLength": 64 }],
                    "bufferViews": [
                        { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                        { "buffer": 0, "byteOffset": 36, "byteLength": 12 }
                    ],
                    "accessors": [
                        { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                        { "bufferView": 1, "componentType": 5125, "count": 3, "type": hostile_4k }
                    ],
                    "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }]
                })
            } else {
                let mut attrs = serde_json::Map::new();
                attrs.insert("POSITION".into(), serde_json::json!(0));
                attrs.insert(attr_role.into(), serde_json::json!(1));
                serde_json::json!({
                    "asset": { "version": "2.0" },
                    "buffers": [{ "byteLength": 64 }],
                    "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 48 }],
                    "accessors": [
                        { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                        { "bufferView": 0, "componentType": 5126, "count": 3, "type": hostile_4k }
                    ],
                    "meshes": [{ "primitives": [{ "attributes": attrs }] }]
                })
            };
            let acc_err = decode_glb_bytes(&pack_custom_json_glb(&acc_json, &dummy_bin))
                .expect_err("hostile accessor.type must fail");
            assert!(matches!(acc_err, GltfError::UnsupportedAccessorFormat(_)));
            assert_clean_bounded_error(attr_role, &acc_err);
        }

        // 3. `image.mimeType` (`UnsupportedImageMime`) & external `image.uri` (`ExternalUriUnsupported`)
        let mime_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "byteLength": 64 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 16 }],
            "images": [{ "bufferView": 0, "mimeType": hostile_4k }]
        });
        let mime_err = decode_glb_bytes(&pack_custom_json_glb(&mime_json, &dummy_bin))
            .expect_err("hostile image.mimeType must fail");
        assert!(matches!(mime_err, GltfError::UnsupportedImageMime(_)));
        assert_clean_bounded_error("image.mimeType", &mime_err);

        let uri_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "images": [{ "uri": hostile_4k }]
        });
        let uri_err = decode_glb_bytes(&pack_custom_json_glb(&uri_json, &[]))
            .expect_err("hostile external image.uri must fail");
        assert!(matches!(uri_err, GltfError::ExternalUriUnsupported(_)));
        assert_clean_bounded_error("image.uri", &uri_err);
    }
}
