//! Typed optional physics components, and the check before Play that judges a scene's bodies
//! and hinges together as the solver does. The authoring registry depends only on their data.
use crate::{
    ComponentDescriptor, ComponentRegistry, FieldKind, FieldSpec, PrefabRegistry, SceneDocument,
    SceneEntityId, registry::JsonField,
};
use engine_physics_rapier2d::{
    JOINT_REFUSED, Joint2d, MAX_BODIES, MAX_JOINTS, MISSING_FIRST_ENDPOINT,
    MISSING_SECOND_ENDPOINT, RigidBody2d, body_refused, body_without_transform, duplicate_body,
    duplicate_joint, joint_refused, position_in_range,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

const BODY_FIELD: FieldSpec = FieldSpec {
    name: "settings",
    label: "Rigid body",
    category: "Physics",
    tooltip: "Stable body ID, movement authority, collider (box, circle or convex polygon), contact layers and surface material. Steps in Play, debug sessions and exported games (the dynamics player).",
    default_value: || json!(RigidBody2d::default()),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "engine.rigid_body_2d.settings",
        schema: || serde_json::from_str(include_str!("body.schema.json")).expect("body schema"),
        validate: |v| {
            serde_json::from_value::<RigidBody2d>(v.clone())
                .map_err(|e| e.to_string())?
                .validate()
        },
    }),
    ..FieldSpec::BASE
};
const JOINT_FIELD: FieldSpec = FieldSpec {
    name: "settings",
    label: "Hinge joint",
    category: "Physics",
    tooltip: "Two stable body IDs and local anchors in pixels. A hinge exports with the dynamics player; one naming a missing body is refused.",
    default_value: || json!({"id":"hinge","first":"anchor","second":"plank","anchor_first":[0,0],"anchor_second":[0,0]}),
    step: None,
    hidden: false,
    kind: FieldKind::ValidatedJson(&JsonField {
        id: "engine.joint_2d.settings",
        schema: || serde_json::from_str(include_str!("joint.schema.json")).expect("joint schema"),
        validate: |v| {
            serde_json::from_value::<Joint2d>(v.clone())
                .map_err(|e| e.to_string())?
                .validate()
        },
    }),
    ..FieldSpec::BASE
};
/// The `engine.rigid_body_2d` component.
pub fn body() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.rigid_body_2d",
        display_name: "2D rigid body",
        category: "Physics",
        fields: &[BODY_FIELD],
        default_json: || json!({"settings":(BODY_FIELD.default_value)()}),
        serialize_entity: |w, e| Some(json!({"settings":&*w.get::<&RigidBody2d>(e).ok()?})),
        apply_to_entity: |w, e, v| {
            let body: RigidBody2d =
                serde_json::from_value(v["settings"].clone()).map_err(|e| e.to_string())?;
            body.validate()?;
            w.insert_one(e, body).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}
/// The `engine.joint_2d` hinge component.
pub fn joint() -> ComponentDescriptor {
    ComponentDescriptor {
        stable_id: "engine.joint_2d",
        display_name: "2D hinge joint",
        category: "Physics",
        fields: &[JOINT_FIELD],
        default_json: || json!({"settings":(JOINT_FIELD.default_value)()}),
        serialize_entity: |w, e| Some(json!({"settings":&*w.get::<&Joint2d>(e).ok()?})),
        apply_to_entity: |w, e, v| {
            let joint: Joint2d =
                serde_json::from_value(v["settings"].clone()).map_err(|e| e.to_string())?;
            joint.validate()?;
            w.insert_one(e, joint).map_err(|e| e.to_string())
        },
        spaces: crate::registry::Spaces::TwoD,
        ..ComponentDescriptor::BASE
    }
}

/// The authored rigid body component.
pub const BODY: &str = "engine.rigid_body_2d";
/// The authored hinge joint component.
pub const JOINT: &str = "engine.joint_2d";
/// Where a body stands: one without it is skipped by the solver.
pub const BODY_PLACE: &str = "engine.transform";
/// Bodies destruction makes while a structure stands are named in this namespace
/// (`destruct-{structure}-p{piece}`, `destruct-{structure}-c{piece}`), so a hinge naming one
/// is judged by the solver when the structure stands, not before Play.
const DESTRUCTION_BODIES: &str = "destruct-";

/// Why one authored rigid body or hinge joint is dropped by the solver Studio's Play, MCP's
/// `debug_session` and an exported game step: validation reports each as a problem and export
/// refuses the scene with the first, both in these words ([`Finding::detail`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    /// The entity carrying the body or joint.
    pub entity: SceneEntityId,
    /// [`BODY`] or [`JOINT`].
    pub component: &'static str,
    /// The solver's own report of it, as Play's `DynamicsIssues` word it.
    pub words: String,
    /// Stable code: `dynamics.no_transform`, `dynamics.duplicate_body`,
    /// `dynamics.too_many_bodies`, `dynamics.out_of_range`, `dynamics.duplicate_joint`,
    /// `dynamics.too_many_joints` or `dynamics.missing_endpoint`.
    pub code: &'static str,
    /// The field: `scene/entities/{id}/components/{component}[/settings/{field}]`, or the
    /// entity's `engine.transform` (`/xy` for a position out of range).
    pub path: String,
    /// What the solver needs there.
    pub expected: String,
    /// What the scene has.
    pub got: String,
    /// How to fix it.
    pub hint: String,
}

impl Finding {
    /// The words validation and export share: the solver's report, the code and where, what
    /// was expected and got, and the fix.
    #[must_use]
    pub fn detail(&self) -> String {
        format!(
            "{} ({} at {}, expected {}, got {}). {}",
            self.words, self.code, self.path, self.expected, self.got, self.hint
        )
    }
}

/// Every authored rigid body and hinge joint in `doc` (prefabs resolved) the solver would drop
/// when the scene stands, in scene ID order, judged as `step_dynamics` judges them each step:
/// a body without an `engine.transform` is skipped; a body ID on more than one placed body drops
/// all of them; bodies past [`MAX_BODIES`] in body ID order are refused, and then bodies placed
/// beyond the solver's range ([`position_in_range`]); a joint ID on more than one entity drops
/// all of them; hinges past [`MAX_JOINTS`] in joint ID order are refused; and a hinge naming a
/// body that is not then standing alone under that ID is not attached. Settings that do not read or validate are left to the component's
/// own judgement (`ComponentDescriptor::attach`), which validation and export report first.
/// Bodies destructibles make are not counted against [`MAX_BODIES`] here.
#[must_use]
pub fn findings(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Vec<Finding> {
    let field = |id: SceneEntityId, component: &str, field: &str| {
        format!(
            "scene/entities/{}/components/{component}/settings/{field}",
            id.0
        )
    };
    let mut out = Vec::new();
    let mut placed: BTreeMap<String, Vec<(SceneEntityId, [f32; 2])>> = BTreeMap::new();
    let mut joints: BTreeMap<String, Vec<(SceneEntityId, Joint2d)>> = BTreeMap::new();
    let mut destructibles = false;
    for (&id, record) in &doc.entities {
        let Ok(components) = record.resolve_components(registry, prefabs) else {
            continue;
        };
        destructibles |= components.contains_key("engine.destructible");
        if let Some(value) = components.get(BODY)
            && let Ok(body) = serde_json::from_value::<RigidBody2d>(value["settings"].clone())
            && body.validate().is_ok()
        {
            if let Some(place) = components.get(BODY_PLACE) {
                let xy = crate::registry::transform_xy(place);
                placed.entry(body.id).or_default().push((id, xy));
            } else {
                out.push(Finding {
                    entity: id,
                    component: BODY,
                    words: body_without_transform(&body.id),
                    code: "dynamics.no_transform",
                    path: format!("scene/entities/{}/components/{BODY_PLACE}", id.0),
                    expected: format!("an {BODY_PLACE}"),
                    got: "none".into(),
                    hint: "Give it a position: Play skips a body with none.".into(),
                });
            }
        }
        if let Some(value) = components.get(JOINT)
            && let Ok(joint) = serde_json::from_value::<Joint2d>(value["settings"].clone())
            && joint.validate().is_ok()
        {
            joints
                .entry(joint.id.clone())
                .or_default()
                .push((id, joint));
        }
    }
    let mut standing = BTreeSet::new();
    for (body, entities) in &placed {
        if entities.len() > 1 {
            for &(id, _) in entities {
                out.push(Finding {
                    entity: id,
                    component: BODY,
                    words: duplicate_body(body),
                    code: "dynamics.duplicate_body",
                    path: field(id, BODY, "id"),
                    expected: "a body ID no other rigid body in the scene uses".into(),
                    got: body.clone(),
                    hint: "Give each rigid body its own ID: Play drops every body that shares one."
                        .into(),
                });
            }
            continue;
        }
        // The solver spawns bodies in ID order and refuses those past its limit, then those
        // it cannot place; neither takes a place.
        let (entity, xy) = entities[0];
        let n = u32::try_from(standing.len()).unwrap_or(u32::MAX);
        if n >= MAX_BODIES {
            out.push(Finding {
                entity,
                component: BODY,
                words: body_refused(body),
                code: "dynamics.too_many_bodies",
                path: field(entity, BODY, "id"),
                expected: format!("at most {MAX_BODIES} bodies in one scene"),
                got: format!("more than {MAX_BODIES}"),
                hint: "Remove rigid bodies, or split the scene.".into(),
            });
            continue;
        }
        if !position_in_range(xy) {
            out.push(Finding {
                entity,
                component: BODY,
                words: body_refused(body),
                code: "dynamics.out_of_range",
                path: format!("scene/entities/{}/components/{BODY_PLACE}/xy", entity.0),
                expected: "a position within 1,000,000 px of the origin on each axis".into(),
                got: format!("{xy:?}"),
                hint: "Move the body nearer the origin: Play does not stand it there.".into(),
            });
            continue;
        }
        standing.insert(body.as_str());
    }
    let absent = |body: &str| {
        !standing.contains(body) && !(destructibles && body.starts_with(DESTRUCTION_BODIES))
    };
    // The solver attaches hinges in ID order and refuses those past its limit before it looks
    // for their bodies.
    let mut attached: u32 = 0;
    for (joint_id, entities) in &joints {
        if entities.len() > 1 {
            for (id, _) in entities {
                out.push(Finding {
                    entity: *id,
                    component: JOINT,
                    words: duplicate_joint(joint_id),
                    code: "dynamics.duplicate_joint",
                    path: field(*id, JOINT, "id"),
                    expected: "a joint ID no other hinge joint in the scene uses".into(),
                    got: joint_id.clone(),
                    hint:
                        "Give each hinge joint its own ID: Play drops every joint that shares one."
                            .into(),
                });
            }
            continue;
        }
        let (id, joint) = &entities[0];
        if attached >= MAX_JOINTS {
            out.push(Finding {
                entity: *id,
                component: JOINT,
                words: joint_refused(joint_id, JOINT_REFUSED),
                code: "dynamics.too_many_joints",
                path: field(*id, JOINT, "id"),
                expected: format!("at most {MAX_JOINTS} hinge joints in one scene"),
                got: format!("more than {MAX_JOINTS}"),
                hint: "Remove hinge joints, or split the scene.".into(),
            });
            continue;
        }
        // The solver looks for the first body before the second.
        let missing = if absent(&joint.first) {
            Some(("first", &joint.first, MISSING_FIRST_ENDPOINT))
        } else if absent(&joint.second) {
            Some(("second", &joint.second, MISSING_SECOND_ENDPOINT))
        } else {
            None
        };
        if let Some((end, body, why)) = missing {
            out.push(Finding {
                entity: *id,
                component: JOINT,
                words: joint_refused(joint_id, why),
                code: "dynamics.missing_endpoint",
                path: field(*id, JOINT, end),
                expected: "the ID of a rigid body standing in this scene".into(),
                got: body.clone(),
                hint: "Name a rigid body that has a position and an ID of its own: Play attaches no hinge to any other."
                    .into(),
            });
        } else {
            attached += 1;
        }
    }
    out.sort_by(|a, b| (a.entity, a.component, &a.path).cmp(&(b.entity, b.component, &b.path)));
    out
}
