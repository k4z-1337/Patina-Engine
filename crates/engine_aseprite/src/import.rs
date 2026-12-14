//! Persisted settings shared by the native sprite importer, Studio and headless tooling.
#[path = "external_tiles.rs"]
mod external_tiles;
use crate::{Error, LayerKind, Result, SpriteFile};
pub use external_tiles::{external_tileset_paths, resolve_external_tilesets};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layers {
    #[default]
    Merged,
    Individual,
    Selected(Vec<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PivotSpace {
    #[default]
    Canvas,
    Local,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pivot {
    #[default]
    TopLeft,
    Top,
    TopRight,
    Left,
    Center,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
    Pixels([i32; 2]),
}

/// The import settings version this build reads and writes.
pub const IMPORT_SETTINGS_VERSION: u16 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ImportSettings {
    pub schema_version: u16,
    #[serde(skip_serializing_if = "engine_core::sprite_hitboxes::Hitboxes::is_empty")]
    pub hitboxes: engine_core::sprite_hitboxes::Hitboxes,
    pub layers: Layers,
    pub include_hidden: bool,
    pub trim: bool,
    pub padding: u8,
    pub pixels_per_unit: f32,
    pub pivot_space: PivotSpace,
    pub pivot: Pivot,
    pub pivot_slice: Option<String>,
}
impl Default for ImportSettings {
    fn default() -> Self {
        Self {
            schema_version: IMPORT_SETTINGS_VERSION,
            hitboxes: Default::default(),
            layers: Layers::Merged,
            include_hidden: false,
            trim: true,
            padding: 1,
            pixels_per_unit: 1.,
            pivot_space: PivotSpace::Canvas,
            pivot: Pivot::TopLeft,
            pivot_slice: Some("pivot".into()),
        }
    }
}
impl ImportSettings {
    pub fn sidecar_path(source: &str) -> String {
        format!("{source}.import.json")
    }
    pub fn validate(&self) -> Result<()> {
        self.hitboxes.validate().map_err(Error::new)?;
        if self.schema_version != IMPORT_SETTINGS_VERSION {
            return Err(Error::new("unsupported sprite import settings version"));
        }
        if self.padding > 64 {
            return Err(Error::new("atlas padding must be at most 64 pixels"));
        }
        if !self.pixels_per_unit.is_finite()
            || !self.pixels_per_unit.recip().is_finite()
            || self.pixels_per_unit <= 0.
        {
            return Err(Error::new("pixels_per_unit must be finite and positive"));
        }
        if self
            .pivot_slice
            .as_ref()
            .is_some_and(|k| k.is_empty() || k.len() > 1024)
        {
            return Err(Error::new("pivot slice name must contain 1 to 1024 bytes"));
        }
        if let Layers::Selected(ids) = &self.layers {
            if ids.is_empty() || ids.len() > 4096 {
                return Err(Error::new("select between 1 and 4096 layers"));
            }
            let mut seen = BTreeSet::new();
            for id in ids {
                if id.is_empty() || id.len() > 4096 || !seen.insert(id) {
                    return Err(Error::new(
                        "selected layers must have distinct, nonempty identifiers within 4096 bytes",
                    ));
                }
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct LayerIdentity {
    pub index: usize,
    pub key: String,
    pub visible: bool,
    pub reference: bool,
}
/// Authored UUIDs survive renames and reorderings. Otherwise escape path separators and
/// distinguish same-name siblings by occurrence without making unrelated insertions rename them.
pub fn layer_identities(file: &SpriteFile) -> Result<Vec<LayerIdentity>> {
    let mut stack: Vec<(String, bool, bool)> = vec![];
    let mut counts: BTreeMap<(String, &str), u32> = BTreeMap::new();
    let mut keys = BTreeSet::new();
    let mut names = Vec::new();
    let mut text_bytes = 0usize;
    for (index, l) in file.layers.iter().enumerate() {
        if usize::from(l.depth) > stack.len() {
            return Err(Error::new("invalid layer hierarchy"));
        }
        stack.truncate(usize::from(l.depth));
        let (parent, visible, reference) = stack
            .last()
            .map_or(("", true, false), |(p, v, r)| (p.as_str(), *v, *r));
        let leaf = l
            .name
            .replace('%', "%25")
            .replace('/', "%2f")
            .replace('#', "%23");
        let occurrence = counts
            .entry((parent.to_owned(), l.name.as_str()))
            .or_default();
        let path = format!("{parent}/{leaf}#{occurrence}");
        *occurrence += 1;
        if path.len() > 4096 {
            return Err(Error::new("layer path exceeds 4096 bytes"));
        }
        let key = match l.uuid {
            Some(uuid) => format!(
                "uuid:{}",
                uuid.iter().map(|b| format!("{b:02x}")).collect::<String>()
            ),
            None => format!("path:{path}"),
        };
        text_bytes += key.len() + path.len();
        if text_bytes > 4 * 1024 * 1024 {
            return Err(Error::new(
                "layer names exceed the 4 MiB import metadata budget",
            ));
        }
        if !keys.insert(key.clone()) {
            return Err(Error::new("layer IDs must be unique"));
        }
        let visible = visible && l.flags & 1 != 0;
        let reference = reference || l.flags & 64 != 0;
        if l.kind == LayerKind::Group {
            stack.push((path, visible, reference));
        }
        names.push(LayerIdentity {
            index,
            key,
            visible,
            reference,
        });
    }
    Ok(names)
}
