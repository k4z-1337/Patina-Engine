//! The static GLB subset used by authored mesh components. The generic loader
//! shares container, geometry, PNG and hierarchy checks and remains permissive
//! about metadata it does not use. This module never fetches a resource.

use super::{
    DecodedGltfDocument, GltfError, GltfNode, LIMIT_ERR_TAG, MODE_TRIANGLES, RawGltfRoot,
    decode_glb, map_serde_gltf_error, sanitize_str_for_error,
};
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
    /// Location in the GLB's JSON chunk.
    pub path: String,
    /// An extension name or ignored core feature.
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
    if advertised > MAX_GLB_FILE_BYTES {
        return Err(refuse(
            "glb_file_too_large",
            "byteLength",
            "at most 160 MiB",
            advertised.to_string(),
            "Split the asset or export a smaller self-contained GLB.",
        ));
    }
    Ok(())
}

pub(super) fn check_received(bytes: &[u8]) -> Result<(), GltfError> {
    let received = u64::try_from(bytes.len())
        .map_err(|_| GltfError::LimitExceeded("GLB length exceeds u64".into()))?;
    check_glb_file_bytes(received)
}

/// Validate and decode a single self-contained glTF 2.0 binary mesh source.
/// No file access, renderer, project registry or device is required.
pub fn decode_authored_glb(bytes: &[u8]) -> Result<AuthoredGlb, GltfError> {
    let mut diagnostics = Vec::new();
    let (document, _) = decode_glb(bytes, Some(&mut diagnostics))?;
    Ok(AuthoredGlb {
        document,
        diagnostics,
    })
}

fn slot(index: usize) -> Result<u32, GltfError> {
    u32::try_from(index).map_err(|_| GltfError::LimitExceeded("source index exceeds u32".into()))
}

/// The shared validation pass already proved these indices form a bounded forest.
/// A mesh in an unused scene cannot produce a draw for this component.
pub(super) fn check_geometry(
    nodes: &[GltfNode],
    roots: &[usize],
    active: Option<usize>,
) -> Result<(), GltfError> {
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

pub(super) fn preflight(
    raw: &RawGltfRoot,
    json: &[u8],
    diagnostics: &mut Vec<GltfDiagnostic>,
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
    for (index, buffer) in raw.buffers.iter().enumerate() {
        embedded(buffer.uri.as_deref(), "buffers", index)?;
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
    // only ignored features and texture selectors. No JSON value tree is built.
    let mut state = Policy::default();
    let mut decoder = serde_json::Deserializer::from_slice(json);
    let checked = Walk {
        state: &mut state,
        path: "",
        kind: Kind::Root,
        list: false,
    }
    .deserialize(&mut decoder);
    if let Some(error) = state.refusal {
        return Err(error);
    }
    checked.map_err(map_serde_gltf_error)?;
    *diagnostics = state.diagnostics;
    Ok(())
}

#[derive(Default)]
struct Policy {
    diagnostics: Vec<GltfDiagnostic>,
    // Preserve structured errors without tunnelling user-supplied strings through serde.
    refusal: Option<GltfError>,
}

impl Policy {
    fn stop<E: de::Error>(&mut self, error: GltfError) -> E {
        self.refusal = Some(error);
        E::custom("unsupported authored GLB")
    }

    fn ignored<E: de::Error>(&mut self, path: String, feature: &str) -> Result<(), E> {
        if !u32::try_from(self.diagnostics.len()).is_ok_and(|n| n < MAX_DIAGNOSTICS) {
            return Err(E::custom(format_args!(
                "{LIMIT_ERR_TAG}too many ignored glTF features"
            )));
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
struct Name(String);

impl<'de> Deserialize<'de> for Name {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Bounded;
        impl Visitor<'_> for Bounded {
            type Value = Name;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a glTF field or extension name")
            }
            fn visit_str<E: de::Error>(self, name: &str) -> Result<Self::Value, E> {
                if !u64::try_from(name.len()).is_ok_and(|n| n <= MAX_EXTENSION_NAME_BYTES) {
                    return Err(E::custom(format_args!(
                        "{LIMIT_ERR_TAG}glTF name exceeds {MAX_EXTENSION_NAME_BYTES} bytes"
                    )));
                }
                Ok(Name(name.to_owned()))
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
    Texture,
    Other,
    Used,
    Required,
    Extensions { material: bool },
    Unlit,
}

struct Walk<'a> {
    state: &'a mut Policy,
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
                let Some(Name(name)) = seq.next_element()? else {
                    break;
                };
                if index >= MAX_EXTENSION_NAMES {
                    return Err(de::Error::custom(format_args!(
                        "{LIMIT_ERR_TAG}too many glTF extension names"
                    )));
                }
                if name != UNLIT {
                    if self.kind == Kind::Required {
                        return Err(self.state.stop(refuse(
                            "gltf_required_extension",
                            path,
                            UNLIT,
                            sanitize_str_for_error(&name),
                            "Bake this extension into standard glTF data before exporting.",
                        )));
                    }
                    self.state.ignored(path, &name)?;
                }
            } else if seq
                .next_element_seed(Walk {
                    state: self.state,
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
        while let Some(Name(key)) = map.next_key()? {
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
                (Texture, "texCoord") => {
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
                (Root, "asset") => (Asset, false),
                (Asset, "minVersion") => {
                    let Name(version) = map.next_value()?;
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
                    "scenes" | "buffers" | "bufferViews" | "accessors" | "images" | "textures"
                    | "samplers",
                ) => (Other, true),
                (Mesh, "primitives") => (Primitive, true),
                (Material, "pbrMetallicRoughness") => (Pbr, false),
                (Pbr, "baseColorTexture" | "metallicRoughnessTexture")
                | (Material, "normalTexture" | "occlusionTexture" | "emissiveTexture") => {
                    (Texture, false)
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                    continue;
                }
            };
            map.next_value_seed(Walk {
                state: self.state,
                path: &field(),
                kind,
                list,
            })?;
        }
        Ok(())
    }
}
