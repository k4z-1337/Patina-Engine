//! Reflected 2D skeletal rig component (`engine.rig_2d`): bones, analytic 2-bone IK,
//! linear-blend skinned meshes, sprite-swapping slots, and fixed-tick skeletal clips.
use crate::{ComponentDescriptor, FieldKind, FieldSpec, registry::JsonField};
use engine_core::Rig2dConfig;
use serde_json::json;

pub const COMPONENT: &str = "engine.rig_2d";

const SETTINGS_FIELD: FieldSpec = FieldSpec {
    name: "settings",
    label: "2D skeletal rig",
    category: "Animation",
    tooltip: "Bone hierarchy, analytic 2-bone IK constraints, 4-bone linear-blend skinned meshes, sprite-swapping slots, and fixed-tick clips.",
    default_value: || json!(Rig2dConfig::sample_puppet()),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "engine.rig_2d.settings",
        schema: || serde_json::from_str(include_str!("rig2d.schema.json")).expect("rig2d schema"),
        validate: |v| {
            serde_json::from_value::<Rig2dConfig>(v.clone())
                .map_err(|e| e.to_string())?
                .validate()
        },
    }),
    ..FieldSpec::BASE
};

pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: COMPONENT,
        display_name: "2D skeletal rig",
        category: "Animation",
        fields: &[SETTINGS_FIELD],
        default_json: || json!({"settings": (SETTINGS_FIELD.default_value)()}),
        serialize_entity: |w, e| Some(json!({"settings": &*w.get::<&Rig2dConfig>(e).ok()?})),
        apply_to_entity: |w, e, v| {
            let rig: Rig2dConfig =
                serde_json::from_value(v["settings"].clone()).map_err(|e| e.to_string())?;
            rig.validate()?;
            w.insert_one(e, rig).map_err(|e| e.to_string())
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
    fn rig2d_reflects_validates_instantiates_swaps_and_undoes() {
        let reg = ComponentRegistry::with_engine_defaults();
        let prefabs = PrefabRegistry::new();
        let mut doc = SceneDocument::new_template("PuppetStage", 16);
        let mut history = UndoStack::new();

        let mut puppet = Rig2dConfig::sample_puppet();
        let mut comps = BTreeMap::new();
        comps.insert(COMPONENT.to_owned(), json!({"settings": puppet}));
        let spawn = SceneEdit::SpawnEntity {
            position: [120.0, 96.0].into(),
            name: Some("LanternKeeper".into()),
            prefab: None,
            components: comps,
        };
        let spawn_tx = SceneTransaction {
            expected_revision: 0,
            label: "Spawn puppet",
            edits: std::slice::from_ref(&spawn),
        };
        let spawned = spawn_tx
            .run(&mut doc, &mut history, &reg, &prefabs, false)
            .unwrap();
        let eid = crate::SceneEntityId(spawned[0].entity.as_deref().unwrap().parse().unwrap());

        // Swap tool slot from lantern -> banner and move IK target via shared command bus.
        puppet.set_slot_variant("tool", "banner").unwrap();
        puppet.set_ik_target("arm_reach", [22.0, -40.0]).unwrap();
        let update = SceneEdit::Set {
            entity: eid,
            component: COMPONENT.to_owned(),
            field: "settings".to_owned(),
            value: json!(puppet),
        };
        SceneTransaction {
            expected_revision: 1,
            label: "Swap puppet tool and IK",
            edits: std::slice::from_ref(&update),
        }
        .run(&mut doc, &mut history, &reg, &prefabs, false)
        .unwrap();

        let mut world = engine_core::World::new();
        let map = doc.instantiate(&mut world, &reg, &prefabs).unwrap();
        let ecs_e = map.scene_to_ecs[&eid];
        let live = world.get::<&Rig2dConfig>(ecs_e).unwrap();
        assert_eq!(live.slots[4].active_variant, "banner");
        assert_eq!(live.ik[0].target, [22.0, -40.0]);

        // Undo reverts back to lantern cleanly.
        history.undo(&mut doc, &reg, &prefabs).unwrap();
        let reverted: Rig2dConfig =
            serde_json::from_value(doc.entities[&eid].components[COMPONENT]["settings"].clone())
                .unwrap();
        assert_eq!(reverted.slots[4].active_variant, "lantern");
    }
}
