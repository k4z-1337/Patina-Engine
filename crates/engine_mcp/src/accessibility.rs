use crate::{
    schema::{Access, Tool},
    session::{ToolResult, arguments, failure},
};
use engine_scene::SceneDocument;
use engine_ui::{
    UiSettings,
    accessibility::menu::{MenuAction, preview},
};
use serde::Deserialize;
use serde_json::{Value, json};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    #[serde(default)]
    actions: Vec<MenuAction>,
    #[serde(default)]
    reduced_motion: bool,
    text_scale: Option<u32>,
    #[serde(default)]
    high_contrast: bool,
}
pub fn read(doc: &SceneDocument, args: Value) -> ToolResult {
    let query: Query = arguments(args)?;
    let error = |m: String| {
        failure(
            "ui_accessibility_error",
            m,
            "scene.properties.accessible_menu",
            "Inspect the menu's starting page, target identifiers and scene property schema.",
        )
    };
    let value = doc
        .properties
        .get("accessible_menu")
        .ok_or_else(|| error("scene has no authored game menu".into()))?;
    let scale = query.text_scale.unwrap_or(1);
    if !(1..=8).contains(&scale) {
        return Err(error("text_scale must be 1..8".into()));
    }
    let settings = UiSettings {
        text_scale: scale,
        high_contrast: query.high_contrast,
        reduced_motion: query.reduced_motion,
        ..Default::default()
    };
    preview(
        serde_json::from_value(value.clone()).map_err(|e| error(e.to_string()))?,
        &query.actions,
        &settings,
    )
    .map_err(error)
}
pub fn tool() -> Tool {
    let cmd = json!({"oneOf":[{"type":"object","properties":{"action":{"enum":["focus","activate","cancel_composition","backspace","delete","left","right","home","end","focus_next","focus_previous"]}},"additionalProperties":false,"required":["action"]},
      {"type":"object","properties":{"action":{"enum":["preedit","commit"]},"text":{"type":"string"}},"additionalProperties":false,"required":["action","text"]},
      {"type":"object","properties":{"action":{"const":"select"},"start":{"type":"integer","minimum":0,"maximum":4294967295u32},"end":{"type":"integer","minimum":0,"maximum":4294967295u32}},"additionalProperties":false,"required":["action","start","end"]},
      {"type":"object","properties":{"action":{"const":"set_value"},"value":{"type":"string"}},"additionalProperties":false,"required":["action","value"]}]});
    Tool {
        name: "ui_accessibility",
        description: "Inspect the retained menu roles, labels, focus, editable values, captions, palette contrast and reduced-motion settings after replaying optional UI actions.",
        access: Access::Read,
        input: json!({"type":"object","additionalProperties":false,"properties":{"actions":{"type":"array","maxItems":256,"items":{"type":"object","properties":{"target":{"type":"string"},"input":cmd},"additionalProperties":false,"required":["target","input"]}},"text_scale":{"type":"integer","minimum":1,"maximum":8},"reduced_motion":{"type":"boolean"},"high_contrast":{"type":"boolean"}}}),
    }
}
