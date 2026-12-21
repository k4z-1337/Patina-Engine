//! Reflected, validated behaviour trees. Games bind their registered actions on activation.
use crate::{ComponentDescriptor, FieldKind, FieldSpec, registry::JsonField};
use engine_ai::Brain;
use serde_json::{Value, json};

fn default_brain() -> Value {
    json!({"root":"idle","nodes":{"idle":{"type":"action","action":"idle"}}})
}
fn parse(value: &Value) -> Result<Brain, String> {
    let brain: Brain = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    brain.validate()?;
    Ok(brain)
}
pub fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.brain",
        display_name: "NPC brain",
        category: "AI",
        fields: &[FieldSpec {
            name: "definition",
            label: "Behaviour tree",
            category: "AI",
            tooltip: "Stable nodes, typed blackboard, fixed-tick perception and daily schedule. Games register action names at startup.",
            default_value: default_brain,
            step: None,
            hidden: false,
            kind: FieldKind::ValidatedJson(&JsonField {
                id: "engine.brain.definition",
                schema: || {
                    serde_json::from_str(include_str!("brain.schema.json")).expect("brain schema")
                },
                validate: |v| parse(v).map(|_| ()),
            }),
            ..FieldSpec::BASE
        }],
        default_json: || json!({"definition":default_brain()}),
        serialize_entity: |world, id| Some(json!({"definition":&*world.get::<&Brain>(id).ok()?})),
        apply_to_entity: |world, id, v| {
            world
                .insert_one(id, parse(&v["definition"])?)
                .map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

impl crate::InstantiatedScene {
    /// Start this scene's NPCs on the fixed-step AiPlugin. The game maps local scene
    /// IDs to stable global IDs (and picks initial facing) when multiple areas coexist.
    /// Missing bindings, duplicate IDs or missing transforms leave all NPCs untouched.
    /// Calling again preserves the existing blackboard and sensing history.
    pub fn activate_brains(
        &self,
        world: &mut engine_core::World,
        actions: &engine_ai::ActionRegistry,
        observer: impl Fn(crate::SceneEntityId) -> engine_ai::Observer,
    ) -> Result<usize, String> {
        use engine_ai::{BrainState, Observer};
        let mut actors: Vec<_> = self.scene_to_ecs.iter().collect();
        actors.sort_unstable_by_key(|(id, _)| *id);
        let mut occupied = std::collections::BTreeMap::new();
        for (entity, o) in world.query::<(engine_core::Entity, &Observer)>().iter() {
            if occupied.insert(o.id, entity).is_some() {
                return Err(format!("duplicate live observer ID {}", o.id));
            }
        }
        let mut pending = Vec::new();
        for (&id, &entity) in actors {
            let Ok(brain) = world.get::<&Brain>(entity) else {
                continue;
            };
            let config = observer(id);
            if occupied
                .insert(config.id, entity)
                .is_some_and(|e| e != entity)
            {
                return Err(format!("duplicate observer ID {}", config.id));
            }
            if let Ok(existing) = world.get::<&Observer>(entity)
                && existing.id != config.id
            {
                return Err(format!("observer ID changed for scene entity {}", id.0));
            }
            if world.get::<&BrainState>(entity).is_ok() && world.get::<&Observer>(entity).is_ok() {
                continue;
            }
            if world.get::<&engine_core::Transform>(entity).is_err()
                || world.get::<&engine_ecs::Parent>(entity).is_ok()
            {
                return Err(format!("AI observer {} requires a root transform", id.0));
            }
            let compiled = Brain::clone(&brain).compile(actions)?;
            pending.push((entity, config, BrainState::new(&compiled)));
        }
        let count = pending.len();
        for (entity, config, state) in pending {
            world
                .insert(entity, (config, state))
                .expect("validated live NPC");
        }
        Ok(count)
    }
}
