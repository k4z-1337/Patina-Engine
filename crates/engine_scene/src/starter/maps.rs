//! New Scene, starter templates and their project-relative map names.

use super::templates;
use crate::document::Space;
use crate::{
    ComponentRegistry, EditorCommand, PlaceEntityCommand, PrefabRegistry, SceneDocument,
    SceneSdkError,
};

/// A new or imported map's file stem. Each non-ASCII-alphanumeric character becomes one underscore.
pub fn map_slug(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

fn scene_name(name: &str) -> &str {
    match name.trim() {
        "" => "Untitled Scene",
        name => name,
    }
}

/// The project-relative path for a New Scene name, including the default for blank names.
pub fn new_scene_target(name: &str) -> String {
    format!("scenes/{}.scene.json", map_slug(scene_name(name)))
}

/// Grid sizes the blank map accepts. The starter art is drawn for these.
pub const BLANK_TILE_SIZES: std::ops::RangeInclusive<u32> = 16..=256;

/// Build Studio's blank, playable map with a 16–256 px grid and the starter player spawn.
/// Supply the engine defaults and [`super::register_starter_pack`].
pub fn blank(
    name: &str,
    tile_size: u32,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> SceneDocument {
    let sizes = BLANK_TILE_SIZES;
    let mut doc = SceneDocument::new_template(
        scene_name(name),
        tile_size.clamp(*sizes.start(), *sizes.end()),
    );
    let mut spawn = PlaceEntityCommand::from_prefab("player.spawn", [0.0, 0.0]);
    let _ = spawn.apply(&mut doc, registry, prefabs);
    doc
}

/// Build the 3D map New Scene starts from: a camera looking at a 1 m box that stands on the
/// ground, and a light. Studio and MCP both create this one.
///
/// # Errors
/// When `registry` lacks the 3D components (the `mesh3d` feature).
pub fn blank_3d(name: &str, registry: &ComponentRegistry) -> Result<SceneDocument, SceneSdkError> {
    let mut doc = SceneDocument::new_3d(scene_name(name));
    let light = serde_json::json!({"direction": [0.48, 0.8, 0.36]});
    for (label, component, position, set) in [
        ("Camera", "engine.camera3d", [0.0, 1.5, 5.0], None),
        ("Light", "engine.light3d", [2.5, 4.0, 2.0], Some(light)),
        ("Box", "engine.mesh3d", [0.0, 0.5, 0.0], None),
    ] {
        let mut stored = registry
            .get(component)
            .map_or_else(|| serde_json::json!({}), |d| d.default_for(Space::ThreeD));
        if let (Some(stored), Some(serde_json::Value::Object(set))) = (stored.as_object_mut(), set)
        {
            stored.extend(set);
        }
        let components = [
            (
                "engine.name".to_owned(),
                serde_json::json!({"value": label}),
            ),
            (component.to_owned(), stored),
        ];
        PlaceEntityCommand::custom(label, position, components.into()).apply(
            &mut doc,
            registry,
            &PrefabRegistry::new(),
        )?;
    }
    Ok(doc)
}

/// Refuse any occupied leaf, including a directory or broken symlink. The caller resolves
/// `target` under the project and supplies its project-relative spelling for diagnostics.
#[cfg(not(target_family = "wasm"))]
pub fn ensure_new_map_target_free(
    target: &std::path::Path,
    rel: &str,
) -> Result<(), crate::SceneSdkError> {
    match std::fs::symlink_metadata(target) {
        Ok(_) => Err(crate::SceneSdkError::MapTargetExists {
            path: rel.to_owned(),
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(crate::SceneSdkError::Io(format!(
            "Cannot check `{rel}`: {e}"
        ))),
    }
}

/// Built-in map templates, named on disk by [`Sample::slug`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", try_from = "String")]
pub enum Sample {
    MeadowbrookSample,
    TrialCourtyard,
    ApproachRoad,
    SupplyWaystation,
    RosterGate,
    ReconnectDigest,
    ErrandNoticeBoard,
    PracticeTrial,
}

// An externally tagged unit variant would also accept {"trial_courtyard":null}.
impl TryFrom<String> for Sample {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::ALL
            .into_iter()
            .find(|sample| sample.slug() == value)
            .ok_or("expected a built-in map template name")
    }
}

impl Sample {
    pub const ALL: [Self; 8] = [
        Self::MeadowbrookSample,
        Self::TrialCourtyard,
        Self::ApproachRoad,
        Self::SupplyWaystation,
        Self::RosterGate,
        Self::ReconnectDigest,
        Self::ErrandNoticeBoard,
        Self::PracticeTrial,
    ];

    /// The exact filename stem, also the selector used to request this sample.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::MeadowbrookSample => "meadowbrook_sample",
            Self::TrialCourtyard => "trial_courtyard",
            Self::ApproachRoad => "approach_road",
            Self::SupplyWaystation => "supply_waystation",
            Self::RosterGate => "roster_gate",
            Self::ReconnectDigest => "reconnect_digest",
            Self::ErrandNoticeBoard => "errand_notice_board",
            Self::PracticeTrial => "practice_trial",
        }
    }

    /// The human-readable title of this starter or recipe map.
    pub const fn title(self) -> &'static str {
        match self {
            Self::MeadowbrookSample => "Meadowbrook Sample",
            Self::TrialCourtyard => "Trial Courtyard",
            Self::ApproachRoad => "Approach Road",
            Self::SupplyWaystation => "Supply Waystation",
            Self::RosterGate => "Roster Gate",
            Self::ReconnectDigest => "Reconnect Digest",
            Self::ErrandNoticeBoard => "Errand Notice Board",
            Self::PracticeTrial => "Practice Trial",
        }
    }

    /// The project-relative path Studio and MCP use when creating this sample.
    pub const fn scene(self) -> &'static str {
        match self {
            Self::MeadowbrookSample => "scenes/meadowbrook_sample.scene.json",
            Self::TrialCourtyard => "scenes/trial_courtyard.scene.json",
            Self::ApproachRoad => "scenes/approach_road.scene.json",
            Self::SupplyWaystation => "scenes/supply_waystation.scene.json",
            Self::RosterGate => "scenes/roster_gate.scene.json",
            Self::ReconnectDigest => "scenes/reconnect_digest.scene.json",
            Self::ErrandNoticeBoard => "scenes/errand_notice_board.scene.json",
            Self::PracticeTrial => "scenes/practice_trial.scene.json",
        }
    }

    /// The project-relative path Studio uses when creating this sample.
    pub fn target(self) -> String {
        self.scene().to_owned()
    }

    pub fn schema() -> serde_json::Value {
        serde_json::json!({"enum": Self::ALL.map(Self::slug)})
    }

    /// Build the map with the engine defaults and [`super::register_starter_pack`].
    /// The individual builders also return the entity IDs Studio selects.
    pub fn build(self, registry: &ComponentRegistry, prefabs: &PrefabRegistry) -> SceneDocument {
        match self {
            Self::MeadowbrookSample => templates::build_meadowbrook_sample_scene(registry, prefabs),
            Self::TrialCourtyard => {
                templates::build_trial_courtyard_template_scene(registry, prefabs).0
            }
            Self::ApproachRoad => {
                templates::build_approach_road_template_scene(registry, prefabs).0
            }
            Self::SupplyWaystation => {
                templates::build_supply_waystation_template_scene(registry, prefabs).0
            }
            Self::RosterGate => templates::build_roster_gate_template_scene(registry, prefabs).0,
            Self::ReconnectDigest => {
                templates::build_reconnect_digest_template_scene(registry, prefabs).0
            }
            Self::ErrandNoticeBoard => {
                templates::build_errand_notice_board_template_scene(registry, prefabs).0
            }
            Self::PracticeTrial => {
                templates::build_practice_trial_template_scene(registry, prefabs).0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registered() -> (ComponentRegistry, PrefabRegistry) {
        let mut registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::new();
        crate::starter::register_starter_pack(&mut registry, &mut prefabs);
        (registry, prefabs)
    }

    #[test]
    fn sample_selectors_match_names_and_targets() {
        let (registry, prefabs) = registered();
        let mut targets = std::collections::BTreeSet::new();
        for sample in Sample::ALL {
            let doc = sample.build(&registry, &prefabs);
            assert_eq!(sample.title(), doc.name);
            assert_eq!(sample.slug(), map_slug(&doc.name));
            assert_eq!(sample.scene(), new_scene_target(&doc.name));
            assert_eq!(sample.target(), new_scene_target(&doc.name));
            assert!(targets.insert(sample.target()));
            let wire = serde_json::to_value(sample).unwrap();
            assert_eq!(wire, sample.slug());
            assert_eq!(serde_json::from_value::<Sample>(wire).unwrap(), sample);
        }
        assert!(serde_json::from_str::<Sample>(r#"{"trial_courtyard":null}"#).is_err());
    }

    #[test]
    fn new_scene_names_and_player_spawn_match_studio() {
        let (registry, prefabs) = registered();
        for (input, name, slug) in [
            ("  ", "Untitled Scene", "untitled_scene"),
            (" North/É 2 ", "North/É 2", "north___2"),
        ] {
            let doc = blank(input, 64, &registry, &prefabs);
            assert_eq!(doc.name, name);
            assert_eq!(doc.tile_size, 64);
            assert_eq!(new_scene_target(input), format!("scenes/{slug}.scene.json"));
            assert_eq!(doc.entities.len(), 1);
            assert_eq!(
                doc.entities.values().next().unwrap().prefab.as_deref(),
                Some("player.spawn")
            );
        }
    }
}
