//! Project sounds played once when a game menu page shows a caption with the matching cue.
use crate::{
    FieldKind, FieldSpec, SceneDocument, project_path::portable_asset_path, registry::JsonField,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const FIELD: &str = "menu_cue_sounds";

// Every item in every page allowed by MenuDef::validate could be a distinct caption cue.
const MAX_CUES: u16 = 64 * 128;

pub const PROPERTY: FieldSpec = FieldSpec {
    name: FIELD,
    label: "Menu cue sounds",
    category: "Accessibility",
    tooltip: r#"Map Game menu caption cues to project sounds, for example {"bell":"sounds/bell.wav"}. Each caption plays its sound once when its page appears. Use a project-relative .wav or .ogg path."#,
    default_value: || json!({}),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "scene.properties.menu_cue_sounds",
        schema: || {
            json!({
                "type": "object",
                "maxProperties": MAX_CUES,
                "propertyNames": {"pattern": "^[A-Za-z0-9_-]{1,80}$"},
                "additionalProperties": {
                    "type": "string",
                    "description": "Project-relative sound path with / between folders.",
                    "pattern": r"\.([wW][aA][vV]|[oO][gG][gG])$"
                },
            })
        },
        validate: |v| parse(v).map(|_| ()),
    }),
    ..FieldSpec::BASE
};

fn parse(value: &Value) -> Result<BTreeMap<String, String>, String> {
    let entries = value
        .as_object()
        .ok_or_else(|| format!("expected {FIELD} to map caption cues to sound paths"))?;
    if entries.len() > usize::from(MAX_CUES) {
        return Err(format!("expected at most {MAX_CUES} menu cue sounds"));
    }
    let mut sounds = BTreeMap::new();
    for (cue, value) in entries {
        if cue.is_empty()
            || cue.len() > 80
            || !cue
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(format!(
                "menu cue {cue:?} must use 1 to 80 ASCII letters, digits, underscores or hyphens"
            ));
        }
        let path = value
            .as_str()
            .ok_or_else(|| format!("menu cue {cue:?} needs a sound path string"))?;
        if !portable_asset_path(path)
            || !path.rsplit_once('.').is_some_and(|(_, ext)| {
                ext.eq_ignore_ascii_case("wav") || ext.eq_ignore_ascii_case("ogg")
            })
        {
            return Err(format!(
                "menu cue {cue:?} needs a project-relative .wav or .ogg path with / between folders, got {path:?}"
            ));
        }
        sounds.insert(cue.clone(), path.to_owned());
    }
    Ok(sounds)
}

/// Read the menu's sound mappings, empty for scenes without the optional property.
///
/// # Errors
/// The saved property contains an invalid cue name or sound path.
pub fn sounds(doc: &SceneDocument) -> Result<BTreeMap<String, String>, String> {
    doc.properties
        .get(FIELD)
        .map_or_else(|| Ok(BTreeMap::new()), parse)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menu_cue_sounds_validates_each_key_and_path() {
        let mut doc = SceneDocument::new_template("Harbor", 16);
        assert!(sounds(&doc).unwrap().is_empty());
        for value in [
            json!({"bell": false}),
            json!({"bell": "/sounds/bell.wav"}),
            json!({"bell": "../bell.ogg"}),
            json!({"bell": "sounds\\bell.ogg"}),
            json!({"bell": "sounds/bell#1.ogg"}),
            json!({"bell": "sounds/bell.txt"}),
            json!({"bell!": "sounds/bell.wav"}),
        ] {
            doc.properties.insert(FIELD.into(), value);
            assert!(sounds(&doc).unwrap_err().contains("bell"));
        }
        doc.properties.insert(
            FIELD.into(),
            json!({"bell": "sounds/BELL.WAV", "wind-chime_2": "sfx/wind.ogg"}),
        );
        let cues = sounds(&doc).unwrap();
        assert_eq!(cues["bell"], "sounds/BELL.WAV");
        assert_eq!(cues["wind-chime_2"], "sfx/wind.ogg");
    }

    #[test]
    fn menu_cue_sounds_respects_the_menu_capacity() {
        let mut entries: serde_json::Map<_, _> = (0..MAX_CUES)
            .map(|n| (n.to_string(), json!("bell.ogg")))
            .collect();
        assert!(parse(&Value::Object(entries.clone())).is_ok());
        entries.insert("extra".into(), json!("bell.ogg"));
        assert!(parse(&Value::Object(entries)).is_err());
    }

    #[cfg(feature = "accessibility")]
    #[test]
    fn menu_cue_sounds_is_a_registered_undoable_property() {
        use crate::{
            ComponentRegistry, PrefabRegistry, UndoStack,
            command_bus::{SceneEdit, SceneTransaction},
        };
        let field = crate::metadata::FIELDS
            .iter()
            .find(|f| f.name == FIELD)
            .unwrap();
        assert_eq!((field.default_value)(), json!({}));
        let reg = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("Harbor", 16);
        let mut history = UndoStack::new();
        let edits = [SceneEdit::SetSceneProperty {
            field: FIELD.into(),
            value: json!({"bell": "sounds/bell.wav"}),
        }];
        let set = SceneTransaction {
            expected_revision: 0,
            label: "Set menu cue sounds",
            edits: &edits,
        };
        set.run(&mut doc, &mut history, &reg, &prefabs, true)
            .unwrap();
        assert!(sounds(&doc).unwrap().is_empty());
        assert_eq!(history.revision(), 0);
        set.run(&mut doc, &mut history, &reg, &prefabs, false)
            .unwrap();
        assert_eq!(sounds(&doc).unwrap()["bell"], "sounds/bell.wav");
        history.undo(&mut doc, &reg, &prefabs).unwrap();
        assert!(!doc.properties.contains_key(FIELD));
        history.redo(&mut doc, &reg, &prefabs).unwrap();
        assert_eq!(sounds(&doc).unwrap()["bell"], "sounds/bell.wav");
    }
}
