//! Scene/prefab timeline asset and silent preview shared by Studio and MCP.
use crate::{ComponentDescriptor, FieldKind, FieldSpec, registry::JsonField};
pub use engine_timeline::{Frame, Player, Timeline};
use serde_json::{Value, json};
fn default_definition() -> Value {
    json!({"duration":60,"tracks":[]})
}
fn parse(v: &Value) -> Result<Timeline, String> {
    serde_json::from_value(v.clone()).map_err(|e| e.to_string())
}
pub fn preview(v: &Value, tick: u32) -> Result<Frame, String> {
    let mut p = Player::new(&parse(v)?)?;
    p.seek(tick)?;
    Ok(p.snapshot())
}
pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.timeline",
        display_name: "Cutscene timeline",
        category: "Cinematics",
        fields: &[FieldSpec {
            name: "definition",
            label: "Timeline tracks",
            category: "Cinematics",
            tooltip: "Fixed ticks for actor transforms, sprite tags, audio, required script signals, camera shots, weather and localized subtitles.",
            default_value: default_definition,
            step: None,
            hidden: false,
            kind: FieldKind::ValidatedJson(&JsonField {
                id: "engine.timeline.definition",
                schema: || {
                    serde_json::from_str(include_str!("timeline.schema.json"))
                        .expect("timeline schema")
                },
                validate: |v| parse(v)?.validate(),
            }),
            ..FieldSpec::BASE
        }],
        default_json: || json!({"definition":default_definition()}),
        serialize_entity: |world, id| {
            Some(json!({"definition":&*world.get::<&Timeline>(id).ok()?}))
        },
        apply_to_entity: |world, id, v| {
            let t = parse(&v["definition"])?;
            t.validate()?;
            world.insert_one(id, t).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
