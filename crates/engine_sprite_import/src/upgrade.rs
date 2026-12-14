//! PNG and PSD sprite recipes (`*.sprite.json`) as an upgradeable project format. Version 1
//! is the first; a later version adds its step here.
use crate::{RECIPE_VERSION, Recipe};
use engine_upgrade::{Format, FormatInfo, Step, pretty_json, version_field};
use serde_json::{Value, json};

/// A sprite recipe.
pub struct RecipeFormat;

impl Format for RecipeFormat {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "patina.sprite_recipe",
            name: "Sprite recipe",
            current: u32::from(RECIPE_VERSION),
        }
    }
    /// The suffix as the engine's sprite source check spells it (`engine_scene::sprite_source`).
    fn owns(&self, path: &str) -> bool {
        path.ends_with(".sprite.json")
    }
    /// Sprites also live outside projects.
    fn marks_project(&self) -> bool {
        false
    }
    /// An Aseprite sheet export saved as `<name>.sprite.json` (top-level `frames` and `meta`,
    /// no `version`) is art data, not a recipe.
    fn recognizes(&self, doc: &Value) -> bool {
        doc.get("version").is_some() || !(doc.get("frames").is_some() && doc.get("meta").is_some())
    }
    /// The recipe reader requires `version`, so a recipe without one is refused.
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        if !doc.is_object() {
            return Err("The sprite recipe is not a JSON object.".into());
        }
        if doc.get("version").is_none() {
            return Err("The sprite recipe has no `version`.".into());
        }
        version_field(doc, "version", 0)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("version".into(), json!(version));
        }
    }
    fn steps(&self) -> Vec<Step> {
        Vec::new()
    }
    /// The recipe reader must accept the result.
    fn finish(&self, doc: Value) -> Result<String, String> {
        let text = pretty_json(&doc)?;
        Recipe::from_json(text.as_bytes())?;
        Ok(text)
    }
}
