//! Scene and prefab authors address tween channels by stable component and field names.
//! An absent entity ID binds the target to the entity carrying the clip.
use crate::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, InstantiatedScene, SceneEntityId,
    document::Space, registry::JsonField,
};
use engine_core::{
    Color, World,
    tween::{Clip, Interpolate, TweenId, Tweens},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldTarget {
    #[serde(
        default,
        with = "target_entity",
        skip_serializing_if = "Option::is_none"
    )]
    pub entity: Option<SceneEntityId>,
    pub component: String,
    pub field: String,
}

// A reflected property crosses the same JS boundary as its outer scene command.
mod target_entity {
    use super::SceneEntityId;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    #[derive(Serialize, Deserialize)]
    struct DecimalId(#[serde(with = "crate::command_bus::entity_string")] SceneEntityId);

    pub fn serialize<S: Serializer>(id: &Option<SceneEntityId>, ser: S) -> Result<S::Ok, S::Error> {
        id.map(DecimalId).serialize(ser)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        de: D,
    ) -> Result<Option<SceneEntityId>, D::Error> {
        Ok(Option::<DecimalId>::deserialize(de)?.map(|id| id.0))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FieldValue {
    Scalar(f32),
    Vector(glam::Vec2),
    Rgba([f32; 4]),
}
impl Interpolate for FieldValue {
    fn compatible(&self, to: &Self) -> bool {
        match (self, to) {
            (Self::Scalar(a), Self::Scalar(b)) => a.compatible(b),
            (Self::Vector(a), Self::Vector(b)) => a.compatible(b),
            (Self::Rgba(a), Self::Rgba(b)) => a.iter().chain(b).all(|v| (0.0..=1.0).contains(v)),
            _ => false,
        }
    }
    fn mix(&self, to: &Self, t: f64) -> Self {
        match (self, to) {
            (Self::Scalar(a), Self::Scalar(b)) => Self::Scalar(a.mix(b, t)),
            (Self::Vector(a), Self::Vector(b)) => Self::Vector(a.mix(b, t)),
            (Self::Rgba(a), Self::Rgba(b)) => {
                Self::Rgba(std::array::from_fn(|i| a[i].mix(&b[i], t).clamp(0., 1.)))
            }
            // The timeline checks compatibility before it stores a span.
            _ => unreachable!("tween span type changed after validation"),
        }
    }
}
impl From<Color> for FieldValue {
    fn from(value: Color) -> Self {
        Self::Rgba(value.to_array())
    }
}

pub type FieldClip = Clip<FieldTarget, FieldValue>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TweenLibrary {
    pub clips: BTreeMap<String, FieldClip>,
}

fn validate_clips(value: &Value) -> Result<(), String> {
    let clips: BTreeMap<String, FieldClip> =
        serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
    for (name, mut clip) in clips {
        if name.trim().is_empty() {
            return Err("clip name is empty".into());
        }
        bind_spans(&mut clip, &mut |target, _, _| {
            if target.component.trim().is_empty() || target.field.trim().is_empty() {
                return Err("target component and field names must be nonempty".into());
            }
            Ok(())
        })?;
        clip.compile().map_err(|e| format!("clip {name}: {e}"))?;
    }
    Ok(())
}

fn bind_spans(
    clip: &mut FieldClip,
    f: &mut impl FnMut(&mut FieldTarget, &FieldValue, &FieldValue) -> Result<(), String>,
) -> Result<(), String> {
    match clip {
        Clip::Span {
            target, from, to, ..
        } => f(target, from, to),
        Clip::Sequence(items) | Clip::Parallel(items) => {
            for item in items {
                bind_spans(item, f)?;
            }
            Ok(())
        }
        Clip::Repeat { clip, .. } => bind_spans(clip, f),
        Clip::Delay(_) => Ok(()),
    }
}

fn clip_schema() -> Value {
    serde_json::from_str(include_str!("tween.schema.json")).expect("compiled clip schema")
}
const CLIPS: JsonField = JsonField {
    id: "engine.tweens.clips",
    schema: clip_schema,
    validate: validate_clips,
};

pub(crate) fn descriptor() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.tweens",
        display_name: "Tween clips",
        category: "Animation",
        fields: &[FieldSpec {
            name: "clips",
            label: "Named clips",
            tooltip: "Fixed-tick tracks that animate reflected properties.",
            category: "Animation",
            default_value: || json!({}),
            step: None,
            hidden: false,
            kind: FieldKind::ValidatedJson(&CLIPS),
            ..FieldSpec::BASE
        }],
        default_json: || json!({"clips":{}}),
        serialize_entity: |world, entity| {
            serde_json::to_value(&*world.get::<&TweenLibrary>(entity).ok()?).ok()
        },
        apply_to_entity: |world, entity, value| {
            let library: TweenLibrary =
                serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            validate_clips(&value["clips"])?;
            world.insert_one(entity, library).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

/// Applies clips to the live world, leaving the source scene document untouched.
#[derive(Default)]
pub struct SceneTweens {
    plays: Tweens<FieldTarget, FieldValue>,
}

impl SceneTweens {
    pub fn play(
        &mut self,
        owner: SceneEntityId,
        name: &str,
        registry: &ComponentRegistry,
        map: &InstantiatedScene,
        world: &World,
    ) -> Result<TweenId, String> {
        let entity = map
            .scene_to_ecs
            .get(&owner)
            .ok_or_else(|| format!("scene entity {} does not exist", owner.0))?;
        let mut clip = world
            .get::<&TweenLibrary>(*entity)
            .map_err(|_| "it has no Tween clips component".to_owned())?
            .clips
            .get(name)
            .ok_or_else(|| format!("missing tween clip {name} on entity {}", owner.0))?
            .clone();
        bind_spans(&mut clip, &mut |target, from, to| {
            let id = *target.entity.get_or_insert(owner);
            let (desc, entity) = binding(target, id, registry, map)?;
            let Some((_, kind)) = desc.effective_field(Space::TwoD, &target.field) else {
                return Err(format!(
                    "unknown field {}.{}",
                    target.component, target.field
                ));
            };
            let expected = matches!(
                (kind, from),
                (FieldKind::Float { .. }, FieldValue::Scalar(_))
                    | (FieldKind::Vec2, FieldValue::Vector(_))
                    | (FieldKind::Color, FieldValue::Rgba(_))
            );
            if !expected {
                return Err(format!(
                    "field {}.{} is incompatible with the tween",
                    target.component, target.field
                ));
            }
            (desc.serialize_entity)(world, entity)
                .ok_or_else(|| format!("entity {} lacks component {}", id.0, target.component))?;
            for value in [from, to] {
                desc.validate_field_in(
                    Space::TwoD,
                    &target.field,
                    &serde_json::to_value(value).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
            }
            Ok(())
        })?;
        self.plays
            .play(clip.compile()?, Some(name.to_owned()))
            .map_err(str::to_owned)
    }

    pub fn cancel(&mut self, id: TweenId) -> bool {
        self.plays.cancel(id)
    }
    /// The game can react to completion cues or report a target lost through despawn.
    pub fn step(
        &mut self,
        registry: &ComponentRegistry,
        map: &InstantiatedScene,
        world: &mut World,
        mut finished: impl FnMut(TweenId, &str),
        mut failed: impl FnMut(TweenId, String),
    ) {
        let mut missing = std::collections::BTreeSet::new();
        let mut done = Vec::new();
        self.plays.step(
            |id, target, value| {
                if missing.contains(&id) {
                    return;
                }
                let result = (|| {
                    let sid = target.entity.ok_or("unbound tween target")?;
                    let (desc, entity) = binding(target, sid, registry, map)?;
                    let mut object = (desc.serialize_entity)(world, entity).ok_or_else(|| {
                        format!("entity {} lost component {}", sid.0, target.component)
                    })?;
                    let value = serde_json::to_value(value).map_err(|e| e.to_string())?;
                    // A back/elastic track can overshoot bounded reflected float fields.
                    registry
                        .validate_property(&target.component, &target.field, &value)
                        .map_err(|e| e.to_string())?;
                    object[&target.field] = value;
                    (desc.apply_to_entity)(world, entity, &object)
                })();
                if let Err(e) = result {
                    missing.insert(id);
                    failed(id, e);
                }
            },
            |id, cue| {
                if let Some(cue) = cue {
                    done.push((id, cue.to_owned()));
                }
            },
        );
        for (id, cue) in done {
            if !missing.contains(&id) {
                finished(id, &cue);
            }
        }
        for id in missing {
            self.plays.cancel(id);
        }
    }
}

fn binding<'a>(
    target: &FieldTarget,
    id: SceneEntityId,
    registry: &'a ComponentRegistry,
    map: &InstantiatedScene,
) -> Result<(&'a ComponentDescriptor, engine_core::Entity), String> {
    let entity = map
        .scene_to_ecs
        .get(&id)
        .ok_or_else(|| format!("tween target entity {} does not exist", id.0))?;
    let desc = registry
        .get(&target.component)
        .ok_or_else(|| format!("unknown component {}", target.component))?;
    Ok((desc, *entity))
}
