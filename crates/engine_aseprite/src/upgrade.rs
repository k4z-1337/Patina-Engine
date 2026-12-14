//! Native sprite import settings (`<source>.ase.import.json`, `<source>.aseprite.import.json`)
//! as an upgradeable project format. Version 1 is the first; a later version adds its step here.
use crate::import::{IMPORT_SETTINGS_VERSION, ImportSettings};
use engine_upgrade::{Format, FormatInfo, Step, pretty_json, version_field};
use serde_json::{Value, json};

/// Sprite import settings beside a native Aseprite source.
pub struct ImportSettingsFormat;

impl Format for ImportSettingsFormat {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "patina.sprite_import_settings",
            name: "Sprite import settings",
            current: u32::from(IMPORT_SETTINGS_VERSION),
        }
    }
    /// `<source>.import.json` beside an `.ase` or `.aseprite` source (any case), as
    /// `ImportSettings::sidecar_path` names it.
    fn owns(&self, path: &str) -> bool {
        path.strip_suffix(".import.json").is_some_and(|source| {
            let source = source.to_ascii_lowercase();
            source.ends_with(".ase") || source.ends_with(".aseprite")
        })
    }
    /// Sprites also live outside projects.
    fn marks_project(&self) -> bool {
        false
    }
    /// A missing `schema_version` reads as version 1, as the settings reader defaults it.
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        if !doc.is_object() {
            return Err("The import settings are not a JSON object.".into());
        }
        version_field(doc, "schema_version", u32::from(IMPORT_SETTINGS_VERSION))
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("schema_version".into(), json!(version));
        }
    }
    fn steps(&self) -> Vec<Step> {
        Vec::new()
    }
    /// The settings reader must accept the result.
    fn finish(&self, doc: Value) -> Result<String, String> {
        let settings: ImportSettings =
            serde_json::from_value(doc.clone()).map_err(|e| e.to_string())?;
        settings.validate().map_err(|e| e.to_string())?;
        pretty_json(&doc)
    }
}
