//! The static GLB subset used by authored mesh components. The generic loader
//! shares container, geometry, PNG and hierarchy checks and remains permissive
//! about metadata it does not use. This module never fetches a resource.

use super::{
    DecodedGltfDocument, GLB_CHUNK_BIN, GLB_CHUNK_JSON, GltfError, GltfNode, MODE_TRIANGLES,
    MeshAsset, RawGltfRoot, RawNode, Vertex3d, decode_glb, map_serde_gltf_error,
    sanitize_str_for_error, table_slot,
};
use glam::Mat4;
use serde::Serialize;
use serde::de::{
    self, Deserialize, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor,
};
use std::fmt;

/// Whole GLB ceiling, including the header, padding and any additional chunks.
/// The smaller JSON, BIN, image and decoded geometry limits still apply.
pub const MAX_GLB_FILE_BYTES: u64 = 160 * 1024 * 1024;
const UNLIT: &str = "KHR_materials_unlit";
// Do not let tiny ignored entries inflate into an unbounded diagnostics list.
const MAX_DIAGNOSTICS: u32 = 8192;
const MAX_EXTENSION_NAMES: u32 = 512;
const MAX_EXTENSION_NAME_BYTES: u64 = 128;

/// Original glTF indices are retained in `document`. Submeshes are in primitive
/// order. Resolve each primitive's material as
/// `document.mesh_material_indices[mesh_index][submesh.material_slot]`.
/// Repeated references share one entry in that mesh's palette.
#[derive(Debug, Clone)]
pub struct AuthoredGlb {
    /// GPU-free document. A missing primitive material gets the glTF default
    /// metallic and roughness factors of 1, just like an empty material.
    pub document: DecodedGltfDocument,
    /// Unsupported optional features, with a separate entry for each source location.
    pub diagnostics: Vec<GltfDiagnostic>,
}

/// An optional feature that will have no effect on the static mesh.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GltfDiagnostic {
    /// Stable `ignored_gltf_feature` code.
    pub code: &'static str,
    /// Location in the GLB container or its JSON chunk.
    pub path: String,
    /// Extension name, referenced sampler, chunk type or ignored core feature.
    pub feature: String,
}

/// Structured reason that an authored source cannot be represented faithfully.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, thiserror::Error)]
#[error("{code} at {path}. Expected {expected}, got {got}. {hint}")]
pub struct GltfRefusal {
    /// Stable machine-readable reason.
    pub code: &'static str,
    /// JSON member or container field.
    pub path: String,
    /// Supported subset or limit.
    pub expected: &'static str,
    /// A bounded description of the input. Never contains URI contents.
    pub got: String,
    /// How to prepare a compatible file.
    pub hint: &'static str,
}

impl GltfError {
    /// Policy detail for an authored-file refusal. Existing loader errors retain
    /// their original typed variants, including PNG and mesh budget failures.
    pub fn authored_refusal(&self) -> Option<&GltfRefusal> {
        match self {
            Self::Authored(detail) | Self::UnsupportedTexCoord(detail) => Some(detail),
            _ => None,
        }
    }
}

fn refuse(
    code: &'static str,
    path: impl Into<String>,
    expected: &'static str,
    got: impl Into<String>,
    hint: &'static str,
) -> GltfError {
    GltfError::Authored(Box::new(GltfRefusal {
        code,
        path: path.into(),
        expected,
        got: got.into(),
        hint,
    }))
}

/// Check an advertised file size before allocating or reading a source. A caller
/// streaming bytes must check its running total too, even without an advertised size.
pub fn check_glb_file_bytes(advertised: u64) -> Result<(), GltfError> {
    check_size("file", advertised)
}

fn check_size(path: &'static str, bytes: u64) -> Result<(), GltfError> {
    if bytes > MAX_GLB_FILE_BYTES {
        return Err(refuse(
            "glb_file_too_large",
            path,
            "at most 160 MiB",
            bytes.to_string(),
            "Split the asset or export a smaller self-contained GLB.",
        ));
    }
    Ok(())
}

fn byte_length(bytes: &[u8]) -> Result<u64, GltfError> {
    u64::try_from(bytes.len()).map_err(|_| {
        refuse(
            "glb_file_too_large",
            "file",
            "at most 160 MiB",
            "more than u64::MAX bytes",
            "Split the asset or export a smaller self-contained GLB.",
        )
    })
}

pub(super) fn check_received(bytes: &[u8]) -> Result<(), GltfError> {
    check_glb_file_bytes(byte_length(bytes)?)
}

pub(super) fn check_declared_length(bytes: &[u8], declared: u32) -> Result<(), GltfError> {
    let received = byte_length(bytes)?;
    check_size("header.length", u64::from(declared))?;
    if u64::from(declared) != received {
        return Err(refuse(
            "glb_length_mismatch",
            "header.length",
            "the exact file size",
            format!("{declared} declared, {received} received"),
            "Export the complete GLB without trailing data.",
        ));
    }
    Ok(())
}

pub(super) fn check_padding(padding: &[u8]) -> Result<(), GltfError> {
    if padding.len() > 3 || padding.iter().any(|&byte| byte != 0) {
        return Err(refuse(
            "glb_bin_padding",
            "chunks[1].padding",
            "at most three zero bytes",
            if padding.len() > 3 {
                format!("{} padding bytes", byte_length(padding)?)
            } else {
                "nonzero padding".to_owned()
            },
            "Zero-pad the BIN payload to the next four-byte boundary.",
        ));
    }
    Ok(())
}

/// Validate and decode a single self-contained glTF 2.0 binary mesh source.
/// No file access, renderer, project registry or device is required.
///
/// Requires a reachable triangle mesh. Embed PNG textures, use TEXCOORD_0,
/// and bake skins, animation and morphs before export. The only supported
/// required extension is `KHR_materials_unlit`. Supplied normals, tangent XYZ
/// and quaternions must have squared length within 0.0001 of one. Express
/// singular scales directly in TRS since matrix decomposition requires
/// nonzero axes. Use [`check_glb_file_bytes`] before reading the input.
/// Explicit samplers are checked but their filter and wrap modes are not
/// applied. Each reference and each unknown chunk appears in the diagnostics.
pub fn decode_authored_glb(bytes: &[u8]) -> Result<AuthoredGlb, GltfError> {
    let mut state = Policy::default();
    let (document, _) = decode_glb(bytes, Some(&mut state))?;
    Ok(AuthoredGlb {
        document,
        diagnostics: state.diagnostics,
    })
}

fn slot(index: usize) -> Result<u32, GltfError> {
    u32::try_from(index).map_err(|_| GltfError::LimitExceeded("source index exceeds u32".into()))
}

// Match the scene rotation contract without linking the scene crate. Sum the
// squared components in order in f64, including for values rounded to f32.
const UNIT_TOLERANCE: f64 = 1e-4;

fn unit<const N: usize>(values: [f64; N]) -> bool {
    let squared = values.into_iter().fold(0.0, |sum, x| sum + x * x);
    (squared - 1.0).abs() <= UNIT_TOLERANCE
}

/// Tangent generation normalizes supplied normals and can replace a bad one
/// with a finite fallback. Inspect the decoded lanes before that can happen.
pub(super) fn check_attributes(
    mesh: usize,
    primitive: usize,
    vertices: &[Vertex3d],
) -> Result<(), GltfError> {
    let (mesh, primitive) = (slot(mesh)?, slot(primitive)?);
    let path = |semantic| format!("meshes[{mesh}].primitives[{primitive}].attributes.{semantic}");
    for (vertex, v) in vertices.iter().enumerate() {
        for (semantic, values) in [
            ("POSITION", &v.position[..]),
            ("NORMAL", &v.normal[..]),
            ("TEXCOORD_0", &v.uv0[..]),
            ("TANGENT", &v.tangent[..]),
            ("COLOR_0", &v.color0[..]),
        ] {
            if let Some((lane, value)) = values.iter().enumerate().find(|(_, x)| !x.is_finite()) {
                return Err(refuse(
                    "gltf_nonfinite_attribute",
                    path(semantic),
                    "finite components",
                    format!(
                        "vertex {} component {} = {value}",
                        slot(vertex)?,
                        slot(lane)?
                    ),
                    "Repair the source attribute.",
                ));
            }
        }
        let [x, y, z, sign] = v.tangent;
        let (semantic, expected) = if !unit(v.normal.map(f64::from)) {
            ("NORMAL", "a unit normal")
        } else if !unit([x, y, z].map(f64::from)) || sign.abs() != 1.0 {
            ("TANGENT", "unit XYZ with W of -1 or +1")
        } else {
            continue;
        };
        return Err(refuse(
            "gltf_invalid_direction",
            path(semantic),
            expected,
            format!("invalid direction at vertex {}", slot(vertex)?),
            "Recompute the direction or omit the attribute.",
        ));
    }
    Ok(())
}

/// Finite source positions can still overflow when computing the sphere.
pub(super) fn check_mesh(index: usize, mesh: &MeshAsset) -> Result<(), GltfError> {
    if let Err(error) = mesh.validate() {
        return Err(refuse(
            "gltf_invalid_geometry",
            format!("meshes[{}]", slot(index)?),
            "finite triangle geometry",
            error.to_string(),
            "Check vertex data and triangle indices.",
        ));
    }
    if !mesh.aabb.is_valid()
        || !mesh.bounding_sphere.center.is_finite()
        || !mesh.bounding_sphere.radius.is_finite()
        || mesh
            .submeshes
            .iter()
            .any(|s| s.index_count < 3 || !s.aabb.is_valid() || !s.aabb.center().is_finite())
    {
        return Err(refuse(
            "gltf_invalid_bounds",
            format!("meshes[{}]", slot(index)?),
            "finite bounds for every draw",
            "empty or unbounded geometry",
            "Check the scale and positions of the mesh.",
        ));
    }
    Ok(())
}

#[test]
fn invalid_generated_geometry_identifies_the_source_mesh() {
    // A corrupt generated tangent cannot be injected through a source GLB
    // because the source check rejects nonfinite input earlier.
    let mut mesh = crate::box_mesh(glam::Vec3::ONE);
    mesh.vertices[0].tangent[0] = f32::NAN;
    let error = check_mesh(3, &mesh).unwrap_err();
    let refusal = error.authored_refusal().unwrap();
    assert_eq!(refusal.code, "gltf_invalid_geometry");
    assert_eq!(refusal.path, "meshes[3]");
    assert!(!refusal.got.is_empty() && !refusal.expected.is_empty() && !refusal.hint.is_empty());
}

fn invalid_transform(path: String, got: &'static str) -> GltfError {
    refuse(
        "gltf_invalid_transform",
        path,
        "finite TRS with a unit rotation",
        got,
        "Check the transform and its ancestors.",
    )
}

/// Check the inputs to decomposition and quaternion normalization before the
/// shared parser calls glam. A zero scale expressed directly in TRS is legal.
fn check_node(index: usize, node: &RawNode) -> Result<(), GltfError> {
    if let Some(columns) = node.matrix {
        if node.translation.is_some() || node.rotation.is_some() || node.scale.is_some() {
            return Err(invalid_transform(
                format!("nodes[{}].matrix", slot(index)?),
                "both matrix and TRS",
            ));
        }
        let m = Mat4::from_cols_array(&columns);
        let det = m.determinant();
        let axes = [m.x_axis, m.y_axis, m.z_axis];
        if !m.is_finite()
            || !det.is_finite()
            || det == 0.0
            || axes.iter().any(|axis| {
                let len = axis.truncate().length_squared();
                !len.is_finite() || len == 0.0 || axis.w != 0.0
            })
            || m.w_axis.w != 1.0
        {
            return Err(invalid_transform(
                format!("nodes[{}].matrix", slot(index)?),
                "matrix cannot be decomposed as affine TRS",
            ));
        }
        // Check the local basis only. Composition with a nonuniformly scaled
        // parent can introduce shear even when both local transforms are TRS.
        let [x, y, z] = axes.map(|a| a.truncate().as_dvec3().normalize());
        if [x.dot(y), y.dot(z), z.dot(x)]
            .iter()
            .any(|d| d.abs() > UNIT_TOLERANCE)
        {
            return Err(invalid_transform(
                format!("nodes[{}].matrix", slot(index)?),
                "local matrix contains shear",
            ));
        }
    }
    if let Some(rotation) = node.rotation
        && !unit(rotation.map(f64::from))
    {
        return Err(invalid_transform(
            format!("nodes[{}].rotation", slot(index)?),
            "quaternion is not unit length at f32 precision",
        ));
    }
    Ok(())
}

/// The shared validation pass already proved these indices form a bounded forest.
/// A mesh in an unused scene cannot produce a draw for this component.
pub(super) fn check_geometry(
    nodes: &[GltfNode],
    roots: &[usize],
    active: Option<usize>,
) -> Result<(), GltfError> {
    for (index, node) in nodes.iter().enumerate() {
        let t = &node.local_transform;
        if !node.local_matrix.is_finite()
            || !node.world_matrix.is_finite()
            || !t.position.is_finite()
            || !t.rotation.is_finite()
            || !t.scale.is_finite()
        {
            return Err(invalid_transform(
                format!("nodes[{}]", slot(index)?),
                "nonfinite local or world transform",
            ));
        }
    }
    let mut pending = roots.to_vec();
    while let Some(index) = pending.pop() {
        let node = &nodes[index];
        if node.mesh_index.is_some() {
            return Ok(());
        }
        pending.extend_from_slice(&node.children);
    }
    let path = match active {
        Some(index) => format!("scenes[{}].nodes", slot(index)?),
        None => "nodes".into(),
    };
    Err(refuse(
        "gltf_missing_geometry",
        path,
        "a reachable triangle mesh",
        "no mesh in the selected scene",
        "Export a mesh node in the default scene.",
    ))
}

fn embedded(uri: Option<&str>, table: &str, index: usize) -> Result<(), GltfError> {
    if let Some(uri) = uri {
        let path = || Ok::<_, GltfError>(format!("{table}[{}].uri", slot(index)?));
        let Some(data) = uri.strip_prefix("data:") else {
            return Err(refuse(
                "gltf_external_uri",
                path()?,
                "embedded bytes",
                "an external URI",
                "Embed the referenced resource in the GLB before importing.",
            ));
        };
        if table == "images" {
            let mime = data.split([';', ',']).next().unwrap_or_default().trim();
            if !mime.is_empty() && !mime.eq_ignore_ascii_case("image/png") {
                return Err(refuse(
                    "gltf_image_format",
                    path()?,
                    "embedded image/png",
                    "another media type",
                    "Encode the texture as a PNG and embed it.",
                ));
            }
        }
    }
    Ok(())
}

/// Check the JSON numbers before rounding can hide a range error or colour
/// conversion can clamp one. A missing property uses the standard glTF default.
enum Factor {
    Unit,
    Cutoff,
    NormalScale,
}

impl Factor {
    fn check<const N: usize>(
        self,
        field: impl FnOnce() -> String,
        values: Option<[f64; N]>,
    ) -> Result<(), GltfError> {
        let expected = match self {
            Self::Unit => "a number in [0, 1]",
            Self::Cutoff => "a nonnegative finite f32",
            Self::NormalScale => "a finite f32",
        };
        let invalid = |path, got| {
            refuse(
                "gltf_material_factor",
                path,
                expected,
                got,
                "Correct the factor or omit it.",
            )
        };
        let Some(values) = values else {
            return Err(invalid(field(), "null".to_owned()));
        };
        for (channel, value) in (0_u32..).zip(values) {
            // Test the actual f32 rounding used by the material, including
            // decimal spellings of f32::MAX. Overflow rounds to infinity.
            #[allow(clippy::cast_possible_truncation)]
            let finite = (value as f32).is_finite();
            let valid = match self {
                Self::Unit => (0.0..=1.0).contains(&value),
                Self::Cutoff => finite && value >= 0.0,
                Self::NormalScale => finite,
            };
            if !valid {
                let path = field();
                return Err(invalid(
                    if N == 1 {
                        path
                    } else {
                        format!("{path}[{channel}]")
                    },
                    format!("{value:?}"),
                ));
            }
        }
        Ok(())
    }
}

/// A material texture slot must resolve to an embedded image. An unreferenced
/// texture may rely entirely on an optional extension that this reader ignores.
fn check_texture(raw: &RawGltfRoot, path: &str, index: Option<u64>) -> Result<(), GltfError> {
    let texture = index
        .and_then(|i| table_slot(i, raw.textures.len()))
        .map(|i| &raw.textures[i]);
    let (Some(index), Some(texture)) = (index, texture) else {
        return Err(refuse(
            "gltf_texture_index",
            format!("{path}.index"),
            "an index into textures",
            index.map_or_else(|| "missing".to_owned(), |i| i.to_string()),
            "Select an existing texture.",
        ));
    };
    if texture
        .source
        .and_then(|i| table_slot(i, raw.images.len()))
        .is_none()
    {
        return Err(refuse(
            "gltf_texture_source",
            format!("textures[{index}].source"),
            "an index into images",
            texture
                .source
                .map_or_else(|| "missing".to_owned(), |i| i.to_string()),
            "Reference an embedded PNG.",
        ));
    }
    Ok(())
}

pub(super) fn preflight(
    raw: &RawGltfRoot,
    json: &[u8],
    state: &mut Policy,
) -> Result<(), GltfError> {
    let version = raw.asset.as_ref().and_then(|a| a.version.as_deref());
    if version != Some("2.0") {
        return Err(refuse(
            "gltf_version",
            "asset.version",
            "2.0",
            version
                .map(sanitize_str_for_error)
                .unwrap_or_else(|| "missing".into()),
            "Export binary glTF 2.0.",
        ));
    }
    if raw.scenes.as_ref().is_some_and(Vec::is_empty) {
        return Err(refuse(
            "gltf_missing_geometry",
            "scenes",
            "a scene with a reachable mesh",
            "an empty array",
            "Export a scene or omit scenes to use all root nodes.",
        ));
    }
    for (index, buffer) in raw.buffers.iter().enumerate() {
        embedded(buffer.uri.as_deref(), "buffers", index)?;
    }
    for (index, node) in raw.nodes.iter().enumerate() {
        check_node(index, node)?;
    }
    for (index, image) in raw.images.iter().enumerate() {
        embedded(image.uri.as_deref(), "images", index)?;
        if image.uri.is_some() && image.buffer_view.is_some() {
            return Err(refuse(
                "gltf_image_source",
                format!("images[{}]", slot(index)?),
                "one embedded PNG source",
                "both uri and bufferView",
                "Export the PNG as either a data URI or an embedded buffer view.",
            ));
        }
        if let Some(mime) = &image.mime_type
            && !mime.eq_ignore_ascii_case("image/png")
        {
            return Err(refuse(
                "gltf_image_format",
                format!("images[{}].mimeType", slot(index)?),
                "image/png",
                sanitize_str_for_error(mime),
                "Encode the texture as a PNG and embed it.",
            ));
        }
    }
    for (index, mesh) in raw.meshes.iter().enumerate() {
        for (primitive, item) in mesh.primitives.iter().flatten().enumerate() {
            if let Some(mode) = item.mode
                && mode != MODE_TRIANGLES
            {
                return Err(refuse(
                    "gltf_primitive_mode",
                    format!(
                        "meshes[{}].primitives[{}].mode",
                        slot(index)?,
                        slot(primitive)?
                    ),
                    "TRIANGLES (4)",
                    mode.to_string(),
                    "Triangulate the mesh before exporting.",
                ));
            }
        }
    }

    // The typed reader has checked JSON depth and every core collection cap. Visit
    // ignored features, material values and texture selectors without a JSON tree.
    let mut decoder = serde_json::Deserializer::from_slice(json);
    let checked = Walk {
        state,
        raw,
        path: "",
        kind: Kind::Root,
        list: false,
    }
    .deserialize(&mut decoder);
    if let Some(error) = state.refusal.take() {
        return Err(error);
    }
    checked.map_err(map_serde_gltf_error)
}

#[derive(Default)]
pub(super) struct Policy {
    next_chunk: u32,
    diagnostics: Vec<GltfDiagnostic>,
    // Preserve structured errors without tunnelling user-supplied strings through serde.
    refusal: Option<GltfError>,
}

impl Policy {
    pub(super) fn chunk_layout(&self, got: impl Into<String>) -> GltfError {
        refuse(
            "glb_chunk_layout",
            format!("chunks[{}]", self.next_chunk),
            "aligned chunks, JSON first and optional BIN second",
            got,
            "Re-export complete, four-byte aligned GLB chunks.",
        )
    }

    pub(super) fn chunk(&mut self, kind: u32, length: u32) -> Result<(), GltfError> {
        if !length.is_multiple_of(4)
            || (self.next_chunk == 0) != (kind == GLB_CHUNK_JSON)
            || (kind == GLB_CHUNK_BIN && self.next_chunk != 1)
        {
            return Err(self.chunk_layout(format!("type 0x{kind:08X}, length {length}")));
        }
        if !matches!(kind, GLB_CHUNK_JSON | GLB_CHUNK_BIN) {
            self.record(
                format!("chunks[{}]", self.next_chunk),
                &format!("GLB chunk 0x{kind:08X}"),
            )?;
        }
        self.next_chunk = self
            .next_chunk
            .checked_add(1)
            .ok_or_else(|| self.chunk_layout("too many chunks"))?;
        Ok(())
    }

    fn stop<E: de::Error>(&mut self, error: GltfError) -> E {
        self.refusal = Some(error);
        E::custom("unsupported authored GLB")
    }

    fn ignored<E: de::Error>(&mut self, path: String, feature: &str) -> Result<(), E> {
        self.record(path, feature).map_err(|error| self.stop(error))
    }

    // Container and JSON diagnostics draw from one budget.
    fn record(&mut self, path: String, feature: &str) -> Result<(), GltfError> {
        if slot(self.diagnostics.len())? >= MAX_DIAGNOSTICS {
            return Err(refuse(
                "gltf_diagnostics_limit",
                format!("diagnostics[{MAX_DIAGNOSTICS}]"),
                "at most 8192 ignored features",
                "an additional ignored feature",
                "Remove unused chunks or metadata before exporting.",
            ));
        }
        self.diagnostics.push(GltfDiagnostic {
            code: "ignored_gltf_feature",
            path,
            feature: feature.into(),
        });
        Ok(())
    }
}

// Bound names before retaining them as diagnostic fields. Other values such as
// extras, URI bodies, binary arrays and unknown extensions are skipped wholesale.
enum Name {
    Valid(String),
    TooLong(u64),
}

impl Name {
    fn checked<E: de::Error>(self, state: &mut Policy, path: &str) -> Result<String, E> {
        match self {
            Self::Valid(name) => Ok(name),
            Self::TooLong(len) => Err(state.stop(refuse(
                "gltf_name_too_long",
                if path.is_empty() { "json" } else { path },
                "at most 128 UTF-8 bytes",
                format!("{len} bytes"),
                "Shorten the field, version or extension name.",
            ))),
        }
    }
}

impl<'de> Deserialize<'de> for Name {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Bounded;
        impl Visitor<'_> for Bounded {
            type Value = Name;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a glTF field or extension name")
            }
            fn visit_str<E: de::Error>(self, name: &str) -> Result<Self::Value, E> {
                let len = u64::try_from(name.len())
                    .map_err(|_| E::custom("glTF name length exceeds u64"))?;
                if len > MAX_EXTENSION_NAME_BYTES {
                    return Ok(Name::TooLong(len));
                }
                Ok(Name::Valid(name.to_owned()))
            }
        }
        d.deserialize_str(Bounded)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Root,
    Asset,
    Node,
    Mesh,
    Primitive,
    Material,
    Pbr,
    TextureEntry,
    Texture,
    NormalTexture,
    OcclusionTexture,
    Other,
    Used,
    Required,
    Extensions { material: bool },
    Unlit,
}

struct Walk<'a> {
    state: &'a mut Policy,
    raw: &'a RawGltfRoot,
    path: &'a str,
    kind: Kind,
    list: bool,
}

impl<'de> DeserializeSeed<'de> for Walk<'_> {
    type Value = ();
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<(), D::Error> {
        if self.list {
            d.deserialize_seq(self)
        } else {
            d.deserialize_map(self)
        }
    }
}

impl<'de> Visitor<'de> for Walk<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("an authored glTF object or array")
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
        let mut index = 0_u32;
        loop {
            let path = format!("{}[{index}]", self.path);
            if matches!(self.kind, Kind::Required | Kind::Used) {
                if index >= MAX_EXTENSION_NAMES {
                    if seq.next_element::<IgnoredAny>()?.is_none() {
                        break;
                    }
                    return Err(self.state.stop(refuse(
                        "gltf_extension_limit",
                        path,
                        "at most 512 extension names",
                        "additional entry",
                        "Reduce the number of listed extensions.",
                    )));
                }
                let Some(name) = seq.next_element::<Name>()? else {
                    break;
                };
                let name = name.checked(self.state, &path)?;
                if name != UNLIT {
                    if self.kind == Kind::Required {
                        return Err(self.state.stop(refuse(
                            "gltf_required_extension",
                            path,
                            UNLIT,
                            sanitize_str_for_error(&name),
                            "Bake this extension into standard glTF.",
                        )));
                    }
                    self.state.ignored(path, &name)?;
                }
            } else if seq
                .next_element_seed(Walk {
                    state: self.state,
                    raw: self.raw,
                    kind: self.kind,
                    path: &path,
                    list: false,
                })?
                .is_none()
            {
                break;
            }
            index = index
                .checked_add(1)
                .ok_or_else(|| de::Error::custom("glTF index overflow"))?;
        }
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        use Kind::*;
        let texture = matches!(self.kind, Texture | NormalTexture | OcclusionTexture);
        let mut index = None;
        let mut seen_sampler = false;
        while let Some(key) = map.next_key::<Name>()? {
            let key = key.checked(self.state, self.path)?;
            let field = || {
                if self.path.is_empty() {
                    key.clone()
                } else {
                    format!("{}.{key}", self.path)
                }
            };
            let (kind, list) = match (self.kind, key.as_str()) {
                (Root, "skins" | "animations")
                | (Node, "skin" | "weights")
                | (Mesh, "weights")
                | (Primitive, "targets") => {
                    return Err(self.state.stop(refuse(
                        "unsupported_gltf_feature",
                        field(),
                        "static triangle geometry",
                        "field present",
                        "Bake deformation into the mesh and remove skin, animation and morph data.",
                    )));
                }
                (Root, "cameras") | (Node, "camera") => {
                    self.state.ignored(field(), &key)?;
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
                (Node, "matrix" | "translation" | "scale") => {
                    // The typed pass has checked array shapes but treats null as absent.
                    if map.next_value::<Option<IgnoredAny>>()?.is_none() {
                        return Err(self.state.stop(invalid_transform(field(), "null")));
                    }
                    continue;
                }
                (Node, "rotation") => {
                    let got = match map.next_value::<Option<[f64; 4]>>()? {
                        Some(q) if unit(q) => continue,
                        Some(_) => "source quaternion is not unit length",
                        None => "null",
                    };
                    return Err(self.state.stop(invalid_transform(field(), got)));
                }
                (TextureEntry, "sampler") => {
                    let count = self.raw.samplers.len();
                    let got = if seen_sampler {
                        "duplicate sampler".into()
                    } else {
                        match map.next_value::<Option<u64>>() {
                            Ok(Some(index)) if table_slot(index, count).is_some() => {
                                seen_sampler = true;
                                self.state.ignored(field(), &format!("samplers[{index}]"))?;
                                continue;
                            }
                            Ok(Some(index)) => index.to_string(),
                            Ok(None) => "null".into(),
                            Err(_) => "not an unsigned integer".into(),
                        }
                    };
                    return Err(self.state.stop(refuse(
                        "gltf_sampler_index",
                        field(),
                        "one index into samplers",
                        got,
                        "Select an existing sampler or omit the field.",
                    )));
                }
                (Primitive, "material") => {
                    let material = map.next_value::<Option<u64>>()?;
                    if material
                        .and_then(|i| table_slot(i, self.raw.materials.len()))
                        .is_none()
                    {
                        return Err(self.state.stop(refuse(
                            "gltf_material_index",
                            field(),
                            "an index into materials",
                            material.map_or_else(|| "null".to_owned(), |i| i.to_string()),
                            "Select a material or omit the field.",
                        )));
                    }
                    continue;
                }
                (Material, "alphaMode") => {
                    let mode = map.next_value::<Option<String>>()?;
                    if !matches!(mode.as_deref(), Some("OPAQUE" | "MASK" | "BLEND")) {
                        return Err(self.state.stop(refuse(
                            "gltf_alpha_mode",
                            field(),
                            "OPAQUE, MASK or BLEND",
                            match mode.as_deref() {
                                None => "null".to_owned(),
                                Some("") => "empty string".to_owned(),
                                Some(mode) => sanitize_str_for_error(mode),
                            },
                            "Choose a standard mode or omit alphaMode.",
                        )));
                    }
                    continue;
                }
                (Pbr, "baseColorFactor") => {
                    Factor::Unit
                        .check::<4>(field, map.next_value()?)
                        .map_err(|e| self.state.stop(e))?;
                    continue;
                }
                (Material, "emissiveFactor") => {
                    Factor::Unit
                        .check::<3>(field, map.next_value()?)
                        .map_err(|e| self.state.stop(e))?;
                    continue;
                }
                (Pbr, "metallicFactor" | "roughnessFactor")
                | (OcclusionTexture, "strength")
                | (NormalTexture, "scale")
                | (Material, "alphaCutoff") => {
                    let factor = match self.kind {
                        NormalTexture => Factor::NormalScale,
                        Material => Factor::Cutoff,
                        _ => Factor::Unit,
                    };
                    let value = map.next_value::<Option<f64>>()?;
                    factor
                        .check(field, value.map(|v| [v]))
                        .map_err(|e| self.state.stop(e))?;
                    continue;
                }
                (_, "index") if texture => {
                    index = map.next_value::<Option<u64>>()?;
                    continue;
                }
                (_, "texCoord") if texture => {
                    let got = match map.next_value::<u64>() {
                        Ok(0) => continue,
                        Ok(set) => set.to_string(),
                        Err(_) => "not an unsigned integer".into(),
                    };
                    return Err(self.state.stop(GltfError::UnsupportedTexCoord(Box::new(
                        GltfRefusal {
                            code: "unsupported_gltf_texcoord",
                            path: field(),
                            expected: "0",
                            got,
                            hint: "Bake the material's UVs into TEXCOORD_0.",
                        },
                    ))));
                }
                (Extensions { material: true }, UNLIT) => (Unlit, false),
                (Extensions { .. }, _) => {
                    self.state.ignored(field(), &key)?;
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
                (Unlit, _) => {
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
                (_, "extensions") => (
                    Extensions {
                        material: self.kind == Material,
                    },
                    false,
                ),
                (Root, "extensionsRequired") => (Required, true),
                (Root, "extensionsUsed") => (Used, true),
                (Root, "nodes") => (Node, true),
                (Root, "meshes") => (Mesh, true),
                (Root, "materials") => (Material, true),
                (Root, "textures") => (TextureEntry, true),
                (Root, "asset") => (Asset, false),
                (Asset, "minVersion") => {
                    let version = map.next_value::<Name>()?.checked(self.state, &field())?;
                    if version != "2.0" {
                        return Err(self.state.stop(refuse(
                            "gltf_version",
                            field(),
                            "2.0",
                            sanitize_str_for_error(&version),
                            "Export binary glTF 2.0.",
                        )));
                    }
                    continue;
                }
                (
                    Root,
                    "scenes" | "buffers" | "bufferViews" | "accessors" | "images" | "samplers",
                ) => (Other, true),
                (Mesh, "primitives") => (Primitive, true),
                (Material, "pbrMetallicRoughness") => (Pbr, false),
                (Pbr, "baseColorTexture" | "metallicRoughnessTexture")
                | (Material, "emissiveTexture") => (Texture, false),
                (Material, "normalTexture") => (NormalTexture, false),
                (Material, "occlusionTexture") => (OcclusionTexture, false),
                _ => {
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
            };
            map.next_value_seed(Walk {
                state: self.state,
                raw: self.raw,
                path: &field(),
                kind,
                list,
            })?;
        }
        if texture {
            check_texture(self.raw, self.path, index).map_err(|e| self.state.stop(e))?;
        }
        Ok(())
    }
}
