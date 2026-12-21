//! Stable authored reference to a natively imported Aseprite sheet or a PNG animation recipe.
use crate::{ComponentDescriptor, FieldKind, FieldSpec, registry::JsonField};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const COMPONENT: &str = "engine.sprite_source";

pub fn relative(path: &str) -> bool {
    crate::project_path::portable_asset_path(path)
}
pub fn native(path: &str) -> bool {
    let suffix = path.rsplit('.').next().unwrap_or("");
    suffix.eq_ignore_ascii_case("ase") || suffix.eq_ignore_ascii_case("aseprite")
}
pub fn tile_asset_path(s: &str) -> bool {
    relative(s) && native(s)
}
pub fn asset_path(path: &str) -> bool {
    relative(path) && (native(path) || path.ends_with(".sprite.json"))
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SpriteSource {
    pub source: String,
    pub sheet: String,
    pub clip: String,
}
impl Default for SpriteSource {
    fn default() -> Self {
        Self {
            source: String::new(),
            sheet: "merged".into(),
            clip: "default".into(),
        }
    }
}
fn key(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 4096 && !s.chars().any(char::is_control)
}
impl SpriteSource {
    pub fn validate(&self) -> Result<(), String> {
        if !self.source.is_empty() && !asset_path(&self.source) {
            return Err("expected project-relative .sprite.json, .ase or .aseprite".into());
        }
        if !key(&self.sheet) || !key(&self.clip) {
            return Err("expected nonempty sheet and clip keys".into());
        }
        Ok(())
    }
}
static KEY: JsonField = JsonField {
    id: "engine.sprite_source.key",
    schema: || json!({"type":"string","minLength":1,"maxLength":4096}),
    validate: |v| {
        v.as_str()
            .filter(|s| key(s))
            .map(|_| ())
            .ok_or_else(|| "expected a nonempty sprite key".into())
    },
};
const FIELDS: &[FieldSpec] = &[
    FieldSpec {
        name: "source",
        label: "Sprite asset",
        category: "Rendering",
        tooltip: "Project-relative .ase, .aseprite or .sprite.json.",
        step: None,
        hidden: false,
        default_value: || json!(""),
        kind: FieldKind::ValidatedJson(&JsonField {
            id: "engine.sprite_source.path",
            schema: || json!({"type":"string"}),
            validate: |v: &Value| {
                v.as_str()
                    .filter(|s| s.is_empty() || asset_path(s))
                    .map(|_| ())
                    .ok_or_else(|| "expected a project-relative sprite asset".into())
            },
        }),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "sheet",
        label: "Sheet key",
        category: "Rendering",
        tooltip: "Merged sheet or the authored layer's stable key.",
        step: None,
        hidden: false,
        default_value: || json!("merged"),
        kind: FieldKind::ValidatedJson(&KEY),
        ..FieldSpec::BASE
    },
    FieldSpec {
        name: "clip",
        label: "Clip key",
        category: "Rendering",
        tooltip: "Stable PNG clip ID or the native animation tag name.",
        step: None,
        hidden: false,
        default_value: || json!("default"),
        kind: FieldKind::ValidatedJson(&KEY),
        ..FieldSpec::BASE
    },
];
pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "Imported sprite animation",
        category: "Rendering",
        fields: FIELDS,
        default_json: || json!(SpriteSource::default()),
        serialize_entity: |world, e| {
            serde_json::to_value(&*world.get::<&SpriteSource>(e).ok()?).ok()
        },
        apply_to_entity: |world, e, value| {
            let r: SpriteSource =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            r.validate()?;
            world.insert_one(e, r).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

pub const TILE_COMPONENT: &str = "engine.aseprite_tilemap";

/// A native Aseprite tilemap frame rendered with its authored grids and embedded tilesets.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TileSource {
    pub source: String,
    pub frame: u32,
    pub include_hidden: bool,
}

pub fn tile_descriptor() -> ComponentDescriptor {
    const FIELDS: &[FieldSpec] = &[
        FieldSpec {
            name: "source",
            label: "Tilemap source",
            category: "Rendering",
            tooltip: "Project-relative native Aseprite document.",
            step: None,
            hidden: false,
            default_value: || json!(""),
            kind: FieldKind::ValidatedJson(&JsonField {
                id: "engine.aseprite_tilemap.source",
                schema: || json!({"type":"string"}),
                validate: |v| {
                    v.as_str()
                        .filter(|s| s.is_empty() || tile_asset_path(s))
                        .map(|_| ())
                        .ok_or_else(|| "expected a native Aseprite asset path".into())
                },
            }),
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "frame",
            label: "Frame",
            category: "Rendering",
            tooltip: "Zero-based Aseprite frame.",
            step: None,
            hidden: false,
            default_value: || json!(0),
            kind: FieldKind::Int {
                min: Some(0),
                max: Some(65534),
            },
            ..FieldSpec::BASE
        },
        FieldSpec {
            name: "include_hidden",
            label: "Include hidden layers",
            category: "Rendering",
            tooltip: "Include hidden tile layers and groups.",
            step: None,
            hidden: false,
            default_value: || json!(false),
            kind: FieldKind::Bool,
            ..FieldSpec::BASE
        },
    ];
    ComponentDescriptor {
        stable_id: TILE_COMPONENT,
        display_name: "Aseprite tilemap",
        category: "Rendering",
        fields: FIELDS,
        default_json: || json!(TileSource::default()),
        serialize_entity: |world, e| serde_json::to_value(&*world.get::<&TileSource>(e).ok()?).ok(),
        apply_to_entity: |world, e, value| {
            let r: TileSource = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            if !r.source.is_empty() && !tile_asset_path(&r.source) || r.frame >= 65535 {
                return Err("invalid Aseprite tilemap source or frame".into());
            }
            world.insert_one(e, r).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
