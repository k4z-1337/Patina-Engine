#![forbid(unsafe_code)]
//! Authoring contract for game-supplied WGSL. Each active post stage samples the previous
//! image and can supply eight scalar lanes and up to two additional image textures.
mod hook;
#[cfg(feature = "upgrade")]
pub mod upgrade;
pub use hook::HookSource;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Shade an individual sprite frame or selected tile before World2d lighting.
    Surface,
    PostLights,
    PostContactShadows,
    PostBloom,
    PostDepthOfField,
    PostFog,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Blend {
    #[default]
    Replace,
    Alpha,
    Add,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Parameter {
    Float(f32),
    Vec2([f32; 2]),
    Vec4([f32; 4]),
}
impl Parameter {
    fn components(&self) -> &[f32] {
        match self {
            Self::Float(f) => std::slice::from_ref(f),
            Self::Vec2(v) => v,
            Self::Vec4(v) => v,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UniformDef {
    pub name: String,
    pub default: Parameter,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureDef {
    pub name: String,
    pub path: String,
}

/// The `.material.json` file version this build writes, and the newest it reads. A file with
/// no `version` is version 0, the same layout from before versions were recorded; the shared
/// project upgrade records the version ([`upgrade`]).
pub const MATERIAL_VERSION: u32 = 1;

/// A material definition, as Studio's editor and MCP's `material_edit` give it: it carries no
/// version and refuses unknown keys. A `.material.json` file is read with
/// [`MaterialDef::from_file_json`] (which takes the file's `version`) and written with
/// [`MaterialDef::file_json`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialDef {
    pub id: String,
    pub shader: String,
    pub stage: Stage,
    #[serde(default)]
    pub blend: Blend,
    #[serde(default)]
    pub vertex_hook: bool,
    #[serde(default)]
    pub uniforms: Vec<UniformDef>,
    #[serde(default)]
    pub textures: Vec<TextureDef>,
}

/// A `.material.json` file as read: the definition and its version.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MaterialFile {
    /// `u64`, so any whole-number version from a newer file is refused in plain words.
    #[serde(default)]
    version: u64,
    id: String,
    shader: String,
    stage: Stage,
    #[serde(default)]
    blend: Blend,
    #[serde(default)]
    vertex_hook: bool,
    #[serde(default)]
    uniforms: Vec<UniformDef>,
    #[serde(default)]
    textures: Vec<TextureDef>,
}

/// Why a material file from a newer Patina is refused.
pub fn newer_material(version: u64) -> String {
    format!(
        "This material was saved by a newer Patina (material version {version}; this build reads up to {MATERIAL_VERSION}). Open the project with that Patina or a newer one."
    )
}

impl TryFrom<MaterialFile> for MaterialDef {
    type Error = String;
    fn try_from(f: MaterialFile) -> Result<Self, String> {
        if f.version > u64::from(MATERIAL_VERSION) {
            return Err(newer_material(f.version));
        }
        Ok(Self {
            id: f.id,
            shader: f.shader,
            stage: f.stage,
            blend: f.blend,
            vertex_hook: f.vertex_hook,
            uniforms: f.uniforms,
            textures: f.textures,
        })
    }
}

/// The definition as a `.material.json` file writes it, ahead of its own fields.
#[derive(Serialize)]
struct MaterialFileOut<'a> {
    version: u32,
    #[serde(flatten)]
    def: &'a MaterialDef,
}

fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 80
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}
pub fn logical_path(path: &str) -> bool {
    !path.contains(['\\', ':', '\0'])
        && path.len() <= 1024
        && path
            .split('/')
            .all(|s| !matches!(s, "" | "." | "..") && !s.chars().any(char::is_control))
}

impl MaterialDef {
    /// The definition as pretty `.material.json` text, recording [`MATERIAL_VERSION`] first,
    /// with a trailing newline.
    /// Reads a `.material.json` file: its version (missing is 0, the same layout) and its
    /// definition. A newer version, an unknown key or a malformed field is refused.
    pub fn from_file_json(bytes: &[u8]) -> Result<Self, String> {
        let file: MaterialFile = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        Self::try_from(file)
    }
    pub fn file_json(&self) -> Result<String, String> {
        let out = MaterialFileOut {
            version: MATERIAL_VERSION,
            def: self,
        };
        let mut text = serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?;
        text.push('\n');
        Ok(text)
    }
    pub fn validate(&self) -> Result<(), String> {
        if !identifier(&self.id) {
            return Err("expected an ASCII material ID starting with a letter".into());
        }
        if !logical_path(&self.shader) || !self.shader.ends_with(".wgsl") {
            return Err("expected a relative WGSL asset path".into());
        }
        if self.textures.len() > 2 {
            return Err("the material supports two additional textures".into());
        }
        let mut names = BTreeSet::new();
        for name in self
            .uniforms
            .iter()
            .map(|u| &u.name)
            .chain(self.textures.iter().map(|t| &t.name))
        {
            if !identifier(name) || !names.insert(name) {
                return Err(format!("invalid or repeated material binding {name:?}"));
            }
        }
        for t in &self.textures {
            if !logical_path(&t.path) {
                return Err(format!("invalid texture path for {}", t.name));
            }
        }
        self.layout().map(|_| ())
    }

    fn layout(&self) -> Result<Vec<usize>, String> {
        let mut next: usize = 0;
        let mut offsets = Vec::new();
        for u in &self.uniforms {
            let vals = u.default.components();
            if !vals.iter().all(|v| v.is_finite()) {
                return Err(format!("non-finite default for {}", u.name));
            }
            let start = next.next_multiple_of(vals.len());
            next = start + vals.len();
            if next > 8 {
                return Err("material uniforms exceed two aligned vec4s".into());
            }
            offsets.push(start);
        }
        Ok(offsets)
    }

    /// Pack named instance values; omitted values retain their authored defaults.
    pub fn parameters(
        &self,
        overrides: &BTreeMap<String, Parameter>,
    ) -> Result<[[f32; 4]; 2], String> {
        self.validate()?;
        if let Some(name) = overrides
            .keys()
            .find(|name| !self.uniforms.iter().any(|u| u.name == name.as_str()))
        {
            return Err(format!("unknown material uniform {name}"));
        }
        let mut result = [[0.; 4]; 2];
        for (u, start) in self.uniforms.iter().zip(self.layout()?) {
            let vals = overrides.get(&u.name).unwrap_or(&u.default).components();
            if vals.len() != u.default.components().len() || !vals.iter().all(|v| v.is_finite()) {
                return Err(format!("invalid instance value for {}", u.name));
            }
            result[start / 4][start % 4..start % 4 + vals.len()].copy_from_slice(vals);
        }
        Ok(result)
    }

    /// Generated bindings are shared by preview, runtime and offline shader validation.
    pub fn shader_bindings(&self) -> Result<String, String> {
        self.validate()?;
        let mut out = String::new();
        for (u, start) in self.uniforms.iter().zip(self.layout()?) {
            let count = u.default.components().len();
            let swizzle = &"xyzw"[start % 4..start % 4 + count];
            let ty = match count {
                1 => "f32",
                2 => "vec2<f32>",
                _ => "vec4<f32>",
            };
            let bank = if start < 4 { "values" } else { "color" };
            writeln!(
                out,
                "fn param_{}() -> {ty} {{ return effect.{bank}.{swizzle}; }}",
                u.name
            )
            .expect("string write");
        }
        for (i, t) in self.textures.iter().enumerate() {
            writeln!(
                out,
                "@group(1) @binding({i}) var material_image_{i}: texture_2d<f32>;"
            )
            .expect("string write");
            writeln!(out,"fn tex_{}(p: vec2<i32>) -> vec4<f32> {{ let hi = vec2<i32>(textureDimensions(material_image_{i})) - vec2<i32>(1); return textureLoad(material_image_{i}, clamp(p, vec2<i32>(0), hi), 0); }}",t.name).expect("string write");
        }
        Ok(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialInstance2d {
    #[serde(default)]
    pub material: String,
    #[serde(default)]
    pub overrides: BTreeMap<String, Parameter>,
}
impl MaterialInstance2d {
    pub fn parameters(&self, def: &MaterialDef) -> Result<[[f32; 4]; 2], String> {
        def.parameters(&self.overrides)
    }
}

/// Where an authored tile surface material finds its tiles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TileFilterTarget {
    /// The tilemap on the same entity. This is how older filters always worked.
    #[default]
    Entity,
    /// One painted layer that draws with its own tileset image.
    PaintedMap,
}

/// Optional selection attached to a tilemap with a surface material. The host binds the
/// material to its target before matching individual tiles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TileSurfaceFilter {
    pub target: TileFilterTarget,
    /// The layer name. Only entity targets allow an empty name for all layers.
    pub layer: String,
    /// A source tile ID, or a zero-based image cell on a painted map. -1 selects all tiles.
    pub tile_id: i32,
}
impl Default for TileSurfaceFilter {
    fn default() -> Self {
        Self {
            target: TileFilterTarget::Entity,
            layer: String::new(),
            tile_id: -1,
        }
    }
}
impl TileSurfaceFilter {
    pub fn matches(&self, layer: &str, tile: i32) -> bool {
        (self.layer.is_empty() || self.layer == layer)
            && (self.tile_id == -1 || self.tile_id == tile)
    }
}
