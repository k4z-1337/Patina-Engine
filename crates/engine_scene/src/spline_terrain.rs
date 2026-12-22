//! Reflected 2D spline terrain component (`engine.spline_terrain_2d`): smooth or cornered
//! open hillsides and closed polygon islands with fill meshes, top-edge caps, and collision.
use crate::{ComponentDescriptor, FieldKind, FieldSpec, registry::JsonField};
use engine_core::SplineTerrain2dConfig;
use serde_json::json;

pub const COMPONENT: &str = "engine.spline_terrain_2d";

const SETTINGS_FIELD: FieldSpec = FieldSpec {
    name: "settings",
    label: "2D spline terrain",
    category: "World",
    tooltip: "Open hillside or closed island spline contour with Catmull-Rom/corner spans, fill mesh, top-edge cap ribbon, and surface collision.",
    default_value: || json!(SplineTerrain2dConfig::sample_hill()),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "engine.spline_terrain_2d.settings",
        schema: || {
            serde_json::from_str(include_str!("spline_terrain.schema.json"))
                .expect("spline terrain schema")
        },
        validate: |v| {
            serde_json::from_value::<SplineTerrain2dConfig>(v.clone())
                .map_err(|e| e.to_string())?
                .validate()
        },
    }),
    ..FieldSpec::BASE
};

pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "2D spline terrain",
        category: "World",
        fields: &[SETTINGS_FIELD],
        default_json: || json!({"settings": (SETTINGS_FIELD.default_value)()}),
        serialize_entity: |w, e| {
            Some(json!({"settings": &*w.get::<&SplineTerrain2dConfig>(e).ok()?}))
        },
        apply_to_entity: |w, e, v| {
            let terrain: SplineTerrain2dConfig =
                serde_json::from_value(v["settings"].clone()).map_err(|e| e.to_string())?;
            terrain.validate()?;
            w.insert_one(e, terrain).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ComponentRegistry, PrefabRegistry, SceneDocument, UndoStack,
        command_bus::{SceneEdit, SceneTransaction},
    };
    use std::collections::BTreeMap;

    #[test]
    fn spline_terrain_reflects_validates_instantiates_edits_and_undoes() {
        let reg = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("RidgeStage", 16);
        let mut history = UndoStack::new();

        let mut hill = SplineTerrain2dConfig::sample_hill();
        let mut comps = BTreeMap::new();
        comps.insert(COMPONENT.to_owned(), json!({"settings": hill}));
        let spawn = SceneEdit::SpawnEntity {
            position: [160.0, 120.0].into(),
            name: Some("RollingRidge".into()),
            prefab: None,
            components: comps,
        };
        let spawn_tx = SceneTransaction {
            expected_revision: 0,
            label: "Spawn spline terrain",
            edits: std::slice::from_ref(&spawn),
        };
        let spawned = spawn_tx
            .run(&mut doc, &mut history, &reg, &prefabs, false)
            .unwrap();
        let eid = crate::SceneEntityId(spawned[0].entity.as_deref().unwrap().parse().unwrap());

        // Raise central crest through the shared command bus.
        let orig_crest_y = hill.points[2].position[1];
        hill.points[2].position[1] = orig_crest_y - 24.0;
        let update = SceneEdit::Set {
            entity: eid,
            component: COMPONENT.to_owned(),
            field: "settings".to_owned(),
            value: json!(hill),
        };
        SceneTransaction {
            expected_revision: 1,
            label: "Raise spline crest",
            edits: std::slice::from_ref(&update),
        }
        .run(&mut doc, &mut history, &reg, &prefabs, false)
        .unwrap();

        // Reject invalid <2 control points cleanly.
        let mut bad = hill.clone();
        bad.points.truncate(1);
        let bad_edit = SceneEdit::Set {
            entity: eid,
            component: COMPONENT.to_owned(),
            field: "settings".to_owned(),
            value: json!(bad),
        };
        assert!(
            SceneTransaction {
                expected_revision: 2,
                label: "Invalid spline",
                edits: std::slice::from_ref(&bad_edit),
            }
            .run(&mut doc, &mut history, &reg, &prefabs, false)
            .is_err()
        );

        // Instantiate into ECS and verify evaluated surface crest moved up.
        let mut world = engine_core::World::new();
        let map = doc.instantiate(&mut world, &reg, &prefabs).unwrap();
        let ecs_e = map.scene_to_ecs[&eid];
        let live = world.get::<&SplineTerrain2dConfig>(ecs_e).unwrap();
        assert!((live.points[2].position[1] - (orig_crest_y - 24.0)).abs() < 1e-4);

        // Undo reverts back to original hill crest.
        history.undo(&mut doc, &reg, &prefabs).unwrap();
        let reverted: SplineTerrain2dConfig =
            serde_json::from_value(doc.entities[&eid].components[COMPONENT]["settings"].clone())
                .unwrap();
        assert!((reverted.points[2].position[1] - orig_crest_y).abs() < 1e-4);
    }
}
