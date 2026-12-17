//! Static checks on the exact schedule understood by the isolated Studio runner.
//! A checkpoint's position, script value and dialogue are asserted only in Play.
use super::problem;
use crate::session::ToolResult;
use engine_playtest::journey::{self, Journey, Step};
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub(super) fn inspect(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    request: Journey,
    issues: &mut Vec<Value>,
) -> ToolResult {
    request.validate()?;
    let saving = request
        .steps
        .iter()
        .any(|step| matches!(step, Step::Save { .. }));
    let mut restore_problem = (saving && doc.properties.contains_key("camera_shakes"))
        .then(|| unsupported("scene/properties/camera_shakes", "camera_shakes"));
    let subject = request
        .entity
        .as_deref()
        .map(|id| journey::decimal(id, "journey.entity").map(SceneEntityId))
        .transpose()?;
    let mut subject_found = subject.is_none();
    let mut players = Vec::new();
    let mut scripts = BTreeSet::new();
    let mut placed_script = false;
    for (&id, record) in &doc.entities {
        // The shared Problems pass already reports unresolved prefab instances.
        let Ok(components) = record.resolve_components(registry, prefabs) else {
            continue;
        };
        if components.contains_key("sample.player_spawn") {
            players.push(id);
        }
        let placed = components.contains_key("engine.transform");
        if subject == Some(id) && placed {
            subject_found = true;
        }
        if components
            .get("patina.behavior")
            .and_then(|b| b["asset"].as_str())
            .is_some_and(|s| !s.trim().is_empty())
        {
            scripts.insert(id);
            placed_script |= placed;
        }
        if saving
            && restore_problem.is_none()
            && let Some((name, _)) = components
                .iter()
                .find(|(name, config)| journey::restore_unsupported(name, config))
        {
            restore_problem = Some(unsupported(
                &format!("scene/entities/{}/components/{name}", id.0),
                name,
            ));
        }
    }
    if players.len() != 1 {
        issues.push(problem(
            "journey_player",
            "scene/entities",
            "An authored journey needs exactly one player.",
            json!("one sample.player_spawn"),
            json!(super::count(players.len())),
            "Place one player.spawn prefab and remove duplicate spawns before playing.",
            json!({"tool":"schema_describe","arguments":{"component":"sample.player_spawn"}}),
        ));
    }
    if !subject_found {
        issues.push(problem(
            "game_frame_subject_unavailable",
            "journey/entity",
            "The requested capture subject has no placed actor.",
            json!("a placed entity ID"),
            json!(request.entity),
            "Select a placed entity with a transform or omit the subject filter.",
            json!({"tool":"scene_summary","arguments":{"limit":8}}),
        ));
    }
    if let Some(issue) = restore_problem {
        issues.push(issue);
    }
    let mut interact_checked = false;
    for (i, step) in (0u32..).zip(&request.steps) {
        match step {
            Step::Advance { interact: true, .. } if !placed_script && !interact_checked => {
                let mut issue = problem(
                    "journey_target",
                    &format!("journey/steps/{i}/interact"),
                    "Interaction has no placed script target.",
                    json!("engine.transform and patina.behavior on the same actor"),
                    json!("none"),
                    "Attach a behavior to a placed actor or omit the interact input.",
                    json!({"tool":"schema_describe","arguments":{"component":"patina.behavior"}}),
                );
                issue["offender"] = json!("interact");
                issues.push(issue);
                interact_checked = true;
            }
            Step::Check {
                script: Some(check),
                name,
                ..
            } => {
                let path = format!("journey/steps/{i}/script/entity");
                let id = SceneEntityId(journey::decimal(&check.entity, &path)?);
                if !scripts.contains(&id) {
                    let mut issue = problem(
                        "journey.script_target",
                        &path,
                        "The checkpoint targets an actor with no behavior.",
                        json!("a scripted entity ID"),
                        json!(check.entity),
                        "Select an actor with patina.behavior or attach the intended script.",
                        json!({"tool":"schema_describe","arguments":{"component":"patina.behavior"}}),
                    );
                    issue["alternatives"] = json!(
                        scripts
                            .iter()
                            .take(8)
                            .map(|id| id.0.to_string())
                            .collect::<Vec<_>>()
                    );
                    issue["offender"] = json!(check.entity);
                    issue["checkpoint"] = json!(name);
                    issues.push(issue);
                }
            }
            _ => {}
        }
    }
    Ok(
        json!({"executed":false,"input_digest":request.input_digest()?,"fixed_hz":journey::HZ,
        "player":if let [id]=players.as_slice(){Some(id.0.to_string())}else{None},
        "interaction_available":placed_script,"steps":super::count(request.steps.len())}),
    )
}

fn unsupported(path: &str, component: &str) -> Value {
    problem(
        "journey_restore_unsupported",
        path,
        "This journey cannot restore all of the authored runtime state.",
        json!("starter actors, static scenery and script state"),
        json!(component),
        "Use a journey without save, close and reopen for this scene.",
        json!({"tool":"tool_search","arguments":{"name":"playtest_bot_run"}}),
    )
}
