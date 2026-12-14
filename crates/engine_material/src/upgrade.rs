//! `.material.json` files in the shared project upgrade registry ([`engine_upgrade`]).
//!
//! Version 0 is every material file from before versions were recorded (Preview 1 among them):
//! the same layout with no `version`. This build still reads it, so the step only records the
//! version; the upgrade rewrites the file as Studio saves it.
use crate::{MATERIAL_VERSION, MaterialDef};
use engine_upgrade::{Format, FormatInfo, Step, StepContext, StepNotes, version_field};
use serde_json::{Value, json};

/// `*.material.json`.
pub struct MaterialFormat;

impl Format for MaterialFormat {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "patina.material",
            name: "Material",
            current: MATERIAL_VERSION,
        }
    }
    /// The suffix the material reader requires, as it requires it (case-sensitive).
    fn owns(&self, path: &str) -> bool {
        path.ends_with(".material.json")
    }
    /// Material files are assets, not proof of a project.
    fn marks_project(&self) -> bool {
        false
    }
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        if !doc.is_object() {
            return Err("The material is not a JSON object.".into());
        }
        version_field(doc, "version", 0)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("version".into(), json!(version));
        }
    }
    fn steps(&self) -> Vec<Step> {
        vec![Step {
            from: 0,
            summary: "Record the material file version; the material is otherwise unchanged.",
            apply: material_v0_to_v1,
        }]
    }
    /// The material reader must accept the result; the text is what Studio saves.
    fn finish(&self, doc: Value) -> Result<String, String> {
        let text = serde_json::to_vec(&doc).map_err(|e| e.to_string())?;
        MaterialDef::from_file_json(&text)?.file_json()
    }
}

fn material_v0_to_v1(doc: &mut Value, _ctx: &StepContext<'_>) -> Result<StepNotes, String> {
    if !doc.is_object() {
        return Err("The material is not a JSON object.".into());
    }
    Ok(StepNotes::change("Recorded material version 1."))
}
