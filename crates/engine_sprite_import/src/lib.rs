//! Project-relative, editable PNG and layered PSD sprite recipes. Source and clip identities
//! survive path changes and asset reordering. Sheet cells are named by column/row, independent
//! of stride, and PSD layers preserve stable hierarchical keys.
#![forbid(unsafe_code)]
mod cook;
mod grid;
pub mod psd;
pub mod upgrade;
pub use cook::{
    DecodedSource, catalog, catalog_with_images, catalog_with_sources, cook, cook_with_images,
    cook_with_sources, decode_png, decode_source,
};
pub use psd::{
    PsdBlendMode, PsdColorMode, PsdDocument, PsdLayer, PsdLayerKind, PsdSourceOptions,
    PsdWriteEntry, decode_psd, encode_psd_rgba8,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

const MAX_FRAMES: usize = 4096;
const MAX_PICKS: usize = 16_384;
pub const MAX_SOURCE_BYTES: usize = 24 * 1024 * 1024;
pub const MAX_RECIPE_BYTES: usize = 1024 * 1024;
/// Largest sprite source side and packed atlas side: the WebGPU and desktop budget.
pub const MAX_SIDE: u32 = 4096;
/// The texture side every WebGL2 device supports. Atlases that fit are packed within it; larger
/// ones are reported (see [`exceeds_webgl2_texture_side`]) because a WebGL2 fallback device may
/// not be able to draw them.
pub const MAX_SIDE_WEBGL2: u32 = 2048;

/// Whether a `width`×`height` texture is larger than every WebGL2 device is required to accept.
#[must_use]
pub const fn exceeds_webgl2_texture_side(width: u32, height: u32) -> bool {
    width > MAX_SIDE_WEBGL2 || height > MAX_SIDE_WEBGL2
}

fn duration() -> u32 {
    100
}

/// The sprite recipe version this build reads and writes.
pub const RECIPE_VERSION: u16 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    #[serde(
        default,
        skip_serializing_if = "engine_core::sprite_hitboxes::Hitboxes::is_empty"
    )]
    pub hitboxes: engine_core::sprite_hitboxes::Hitboxes,
    pub version: u16,
    pub id: String,
    pub name: String,
    pub sources: Vec<PngSource>,
    pub layout: Layout,
    #[serde(default)]
    pub pivot: [i32; 2],
    #[serde(default = "duration")]
    pub default_duration_ms: u32,
    #[serde(default)]
    pub clips: Vec<Clip>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PngSource {
    pub id: String,
    pub path: String,
    /// Optional PSD layer selection when `path` ends with `.psd`.
    #[serde(default, skip_serializing_if = "PsdSourceOptions::is_default")]
    pub psd: PsdSourceOptions,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Layout {
    Images,
    Sheet {
        source: String,
        grid: Grid,
        #[serde(default)]
        margin: [u32; 2],
        #[serde(default)]
        spacing: [u32; 2],
        #[serde(default)]
        offset: [u32; 2],
    },
    Rects {
        source: String,
        regions: Vec<Region>,
    },
    PsdLayers {
        source: String,
        #[serde(default)]
        include_hidden: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        layers: Vec<String>,
    },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Grid {
    CellSize { size: [u32; 2] },
    Count { columns: u32, rows: u32 },
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub id: String,
    pub rect: [u32; 4],
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub direction: Direction,
    #[serde(default)]
    pub repeat: Option<u32>,
    pub frames: Vec<Pick>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Direction {
    #[default]
    #[serde(rename = "forward")]
    Forward,
    #[serde(rename = "reverse")]
    Reverse,
    #[serde(rename = "pingpong")]
    PingPong,
    #[serde(rename = "pingpong_reverse")]
    PingPongReverse,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pick {
    pub frame: String,
    #[serde(default)]
    pub duration_ms: Option<u32>,
    #[serde(default)]
    pub pivot: Option<[i32; 2]>,
    #[serde(default)]
    pub events: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SourceFrame {
    pub id: String,
    pub source: String,
    pub rect: [u32; 4],
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CookedFrame {
    pub id: String,
    pub source: String,
    pub rect: [u32; 4],
    pub duration_ms: u32,
    pub pivot: [i32; 2],
    pub events: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CookedClip {
    pub id: String,
    pub name: String,
    /// Inclusive frame bounds. A recipe has at most 16,384 frame picks.
    pub from: u16,
    pub to: u16,
    pub direction: Direction,
    pub repeat: Option<u32>,
}
#[derive(Debug)]
pub struct CookedSprite {
    pub hitboxes: engine_core::sprite_hitboxes::Hitboxes,
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub frames: Vec<CookedFrame>,
    pub clips: Vec<CookedClip>,
}

fn id(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        && !matches!(s, "." | "..")
}
fn label(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 128 && !s.chars().any(char::is_control)
}
/// Returns `true` when `path` has a `.psd` extension (case-insensitive).
#[must_use]
pub fn is_psd_path(path: &str) -> bool {
    path.rsplit_once('.')
        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("psd"))
}

/// A logical path has the same meaning in the filesystem and a browser asset URL.
pub fn project_path(path: &str, extension: &str) -> bool {
    !path.is_empty()
        && path.len() <= 1024
        && !path.contains(['\\', ':', '%', '?', '#'])
        && !path.chars().any(char::is_control)
        && path.split('/').all(|part| !matches!(part, "" | "." | ".."))
        && path
            .rsplit_once('.')
            .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case(extension))
}

/// Returns `true` when `path` is a valid project-relative `.png` or `.psd` source path.
#[must_use]
pub fn source_path(path: &str) -> bool {
    project_path(path, "png") || project_path(path, "psd")
}

impl Recipe {
    pub fn from_json(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_RECIPE_BYTES {
            return Err("sprite recipe exceeds 1 MiB".into());
        }
        let recipe: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        recipe.validate()?;
        Ok(recipe)
    }
    pub fn validate(&self) -> Result<(), String> {
        self.hitboxes.validate()?;
        if self.version != RECIPE_VERSION {
            return Err(format!(
                "unsupported sprite recipe version {}",
                self.version
            ));
        }
        if !id(&self.id) || !label(&self.name) {
            return Err("sprite recipe needs a stable ID and name".into());
        }
        if self.sources.is_empty() || self.sources.len() > 256 {
            return Err("provide 1..=256 PNG or PSD sources".into());
        }
        let mut source_ids = BTreeSet::new();
        let mut psd_source_ids = BTreeSet::new();
        for src in &self.sources {
            if !id(&src.id) || !source_ids.insert(&src.id) {
                return Err(format!("invalid or duplicate source ID {:?}", src.id));
            }
            if !source_path(&src.path) {
                return Err(format!(
                    "invalid project-relative PNG or PSD path {:?}",
                    src.path
                ));
            }
            src.psd.validate()?;
            if is_psd_path(&src.path) {
                psd_source_ids.insert(src.id.as_str());
            } else if !src.psd.is_default() {
                return Err(format!(
                    "PSD layer options require a .psd source, got {:?}",
                    src.path
                ));
            }
        }
        if self.default_duration_ms == 0 {
            return Err("default frame duration must be positive".into());
        }
        match &self.layout {
            Layout::Sheet { source, grid, .. } => {
                if !source_ids.contains(source) {
                    return Err(format!("unknown source {source}"));
                }
                if match grid {
                    Grid::CellSize { size } => size.contains(&0),
                    Grid::Count { columns, rows } => *columns == 0 || *rows == 0,
                } {
                    return Err("grid dimension must be positive".into());
                }
            }
            Layout::Rects { source, regions } => {
                if !source_ids.contains(source) {
                    return Err(format!("unknown source {source}"));
                }
                if regions.is_empty() || regions.len() > MAX_FRAMES {
                    return Err("provide 1..=4096 regions".into());
                }
                let mut ids = BTreeSet::new();
                for r in regions {
                    let [x, y, w, h] = r.rect;
                    if !id(&r.id)
                        || !ids.insert(&r.id)
                        || w == 0
                        || h == 0
                        || x.checked_add(w).is_none()
                        || y.checked_add(h).is_none()
                    {
                        return Err(format!("invalid or duplicate region {}", r.id));
                    }
                }
            }
            Layout::PsdLayers {
                source,
                include_hidden,
                layers,
            } => {
                if !source_ids.contains(source) {
                    return Err(format!("unknown source {source}"));
                }
                if !psd_source_ids.contains(source.as_str()) {
                    return Err(format!(
                        "psd_layers layout requires a .psd source, got {source}"
                    ));
                }
                PsdSourceOptions {
                    include_hidden: *include_hidden,
                    layers: layers.clone(),
                }
                .validate()?;
            }
            Layout::Images => (),
        }
        if self.clips.len() > 256 {
            return Err("too many sprite clips".into());
        }
        let mut ids = BTreeSet::new();
        let mut names = BTreeSet::new();
        let mut picks = 0;
        for c in &self.clips {
            if !id(&c.id) || !ids.insert(&c.id) || !label(&c.name) || !names.insert(&c.name) {
                return Err(format!("invalid or duplicate clip ID/name {:?}", c.id));
            }
            picks += c.frames.len();
            if c.frames.is_empty() || picks > MAX_PICKS {
                return Err("empty clip or too many timeline frames".into());
            }
            for p in &c.frames {
                if p.frame.is_empty()
                    || p.frame.len() > 256
                    || p.duration_ms == Some(0)
                    || p.events.len() > 32
                    || p.events.iter().any(|e| !label(e))
                {
                    return Err(format!("invalid pick in clip {}", c.id));
                }
            }
        }
        Ok(())
    }
}
/// JSON Schema used by both reflected Studio forms and MCP discovery.
pub fn schema() -> serde_json::Value {
    serde_json::from_str(include_str!("recipe.schema.json"))
        .expect("checked-in sprite recipe schema")
}
