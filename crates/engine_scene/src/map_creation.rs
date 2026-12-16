//! Reflected Files commands for creating maps. The host owns the file history,
//! scene revision and caller permissions. A creation never implies a map switch.
use crate::{ComponentRegistry, starter::maps::Sample};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// An explicit source, without any client-selected destination path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum MapCreation {
    NewScene {
        new_name: String,
        #[serde(default = "default_tile_size")]
        tile_size: u32,
    },
    Sample {
        template: Sample,
    },
    ImportLdtk {
        path: String,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        level: String,
    },
}

fn default_tile_size() -> u32 {
    32
}

impl MapCreation {
    pub const OPS: [&'static str; 3] = ["new_scene", "sample", "import_ldtk"];
    pub const MIN_TILE: u32 = 16;
    pub const MAX_TILE: u32 = 256;

    pub const fn id(&self) -> &'static str {
        match self {
            Self::NewScene { .. } => "file.new_scene",
            Self::Sample { .. } => "file.sample",
            Self::ImportLdtk { .. } => "file.import_ldtk",
        }
    }

    pub const fn tier(&self) -> crate::tier::Tier {
        crate::tier::Tier::Write
    }
}

impl ComponentRegistry {
    /// Fields added to project_file_edit. The common envelope already declares
    /// path and new_name. List selectors on project_files without repeating the
    /// template catalog on every tools/list response.
    pub fn map_creation_fields() -> Value {
        json!({
            "tile_size":{"type":"integer","minimum":MapCreation::MIN_TILE,"maximum":MapCreation::MAX_TILE},
            "template":{"type":"string"},
            "level":{"type":"string"}
        })
    }

    pub fn map_creation_schema() -> Value {
        let mut fields = Self::map_creation_fields();
        fields["template"]["enum"] = json!(Sample::ALL);
        fields["tile_size"]["default"] = json!(default_tile_size());
        fields["path"] = json!({"type":"string"});
        fields["new_name"] = json!({"type":"string"});
        fields["op"] = json!({"enum":MapCreation::OPS});
        json!({"type":"object","properties":fields,"required":["op"],"additionalProperties":false,
        "oneOf":[
            {"properties":{"op":{"const":"new_scene"}},"required":["new_name"],"propertyNames":{"enum":["op","new_name","tile_size"]}},
            {"properties":{"op":{"const":"sample"}},"required":["template"],"propertyNames":{"enum":["op","template"]}},
            {"properties":{"op":{"const":"import_ldtk"}},"required":["path"],"propertyNames":{"enum":["op","path","level"]}}
        ]})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_sources_and_published_selectors_match_the_typed_commands() {
        let schema = ComponentRegistry::map_creation_schema();
        let mut ops = std::collections::BTreeSet::new();
        let mut sources = vec![
            MapCreation::NewScene {
                new_name: "Start".into(),
                tile_size: 32,
            },
            MapCreation::ImportLdtk {
                path: "a.ldtk".into(),
                level: "Road".into(),
            },
        ];
        for template in Sample::ALL {
            assert_eq!(json!(template), template.slug());
            sources.push(MapCreation::Sample { template });
        }
        for source in sources {
            let value = json!(source);
            assert_eq!(source.tier(), crate::tier::of_change(source.id()));
            assert_eq!(value["op"], source.id().strip_prefix("file.").unwrap());
            ops.insert(value["op"].as_str().unwrap().to_owned());
            assert_eq!(
                serde_json::from_value::<MapCreation>(value).unwrap(),
                source
            );
        }
        assert_eq!(ops.len(), MapCreation::OPS.len());
        for (i, op) in MapCreation::OPS.iter().enumerate() {
            assert!(ops.contains(*op));
            assert_eq!(schema["oneOf"][i]["properties"]["op"]["const"], *op);
        }
        assert!(
            serde_json::from_value::<MapCreation>(json!({
                "op":"sample","template":"practice_trial","path":"other"
            }))
            .is_err()
        );
    }
}
