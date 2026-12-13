use crate::{
    schema::{Access, Tool},
    session::{ToolResult, arguments, decimal, failure},
};
use engine_ai::{
    Brain,
    preview::{MAX_TOWN_TICKS, TownReplay, TownRole},
};
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Simulate {
    role: TownRole,
    ticks: u32,
    entity: Option<String>,
    report: Option<Report>,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Report {
    Schedules,
    Stuck,
    Events,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Explain {
    run_id: String,
    tick: u32,
}
struct Capture {
    id: u64,
    role: TownRole,
    entity: Option<String>,
    revision: u64,
    ticks: u32,
    replay: TownReplay,
}
#[derive(Default)]
pub struct Captures {
    runs: VecDeque<Capture>,
    next: u64,
}
fn error(message: impl ToString) -> Value {
    failure(
        "ai_preview_error",
        message,
        "brain",
        "Inspect engine.brain.definition and select a role with the named action handlers.",
    )
}
fn range(tick: u32, max: u32) -> Result<(), Value> {
    if !(1..=max).contains(&tick) {
        return Err(failure(
            "invalid_tick",
            format!("tick must be in 1..={max}"),
            "tick",
            "Use a tick inside this simulation run.",
        ));
    }
    Ok(())
}
impl Captures {
    pub fn run(
        &mut self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        revision: u64,
        args: Value,
    ) -> ToolResult {
        let a: Simulate = arguments(args)?;
        range(a.ticks, MAX_TOWN_TICKS)?;
        let brain = if let Some(id) = &a.entity {
            let entity = SceneEntityId(decimal(id, "entity")?);
            let record = doc
                .entity(entity)
                .ok_or_else(|| error(format!("scene entity {id} does not exist")))?;
            // Per-entity overrides take precedence. Inheritance requires a registered prefab.
            let definition = match record
                .components
                .get("engine.brain")
                .and_then(|c| c.get("definition"))
            {
                Some(value) => value.clone(),
                None => record
                    .resolve_components(registry, prefabs)
                    .map_err(error)?
                    .get("engine.brain")
                    .and_then(|c| c.get("definition"))
                    .cloned()
                    .ok_or_else(|| error("entity has no brain definition"))?,
            };
            let brain: Brain = serde_json::from_value(definition).map_err(error)?;
            Some(brain)
        } else {
            None
        };
        let mut replay = TownReplay::new(a.role, brain).map_err(error)?;
        let sample = replay.seek(a.ticks).map_err(error)?;
        let id = self
            .next
            .checked_add(1)
            .ok_or_else(|| error("run IDs exhausted"))?;
        let mut report = json!({"scenario":"town_day","run_id":id.to_string(),"role":a.role,"scene_entity":a.entity,"scene_revision":revision.to_string(),"ticks":a.ticks,"sample":sample});
        if let Some(kind) = a.report {
            let activity = replay.activity();
            report["report"] = match kind {
                Report::Schedules => {
                    json!({"schedule_ticks":activity.schedule_ticks,"action_ticks":activity.action_ticks,"rain_ticks":activity.rain_ticks})
                }
                Report::Stuck => json!(activity.stuck),
                Report::Events => {
                    json!({"events":activity.events,"omitted":activity.events_omitted})
                }
            };
        } else {
            report["activity"] = json!(replay.activity());
        }
        self.next = id;
        if self.runs.len() == 8 {
            self.runs.pop_front();
        }
        self.runs.push_back(Capture {
            id,
            role: a.role,
            entity: a.entity,
            revision,
            ticks: a.ticks,
            replay,
        });
        Ok(report)
    }
    pub fn explain(&mut self, args: Value) -> ToolResult {
        let a: Explain = arguments(args)?;
        let id = decimal(&a.run_id, "run_id")?;
        let r = self.runs.iter_mut().find(|r| r.id == id).ok_or_else(|| {
            failure(
                "run_not_found",
                "No retained AI run with that ID",
                "run_id",
                "Use ai_simulate and keep its run_id (eight runs retained).",
            )
        })?;
        range(a.tick, r.ticks)?;
        let sample = r.replay.seek(a.tick).map_err(error)?;
        Ok(
            json!({"scenario":"town_day","run_id":a.run_id,"role":r.role,"scene_entity":r.entity,"scene_revision":r.revision.to_string(),"sample":sample}),
        )
    }
}
pub fn tools() -> Vec<Tool> {
    let id = json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"});
    let tick = json!({"type":"integer","minimum":1,"maximum":MAX_TOWN_TICKS});
    vec![
        Tool {
            name: "ai_simulate",
            description: "Run the fixed-tick Town Day preview with its guard or resident. Pass a scene entity to use its authored engine.brain.definition. Returns action durations, perception, movement and a replay ID; report focuses the result.",
            access: Access::Read,
            input: json!({"type":"object","additionalProperties":false,"properties":{"role":{"enum":["guard","resident"]},"ticks":tick,"entity":id,"report":{"enum":["schedules","stuck","events"]}},"required":["role","ticks"]}),
        },
        Tool {
            name: "ai_explain",
            description: "Inspect an exact tick of a retained run: actions, utility scores, blackboard, sight/hearing/damage memory, weather and position.",
            access: Access::Read,
            input: json!({"type":"object","additionalProperties":false,"properties":{"run_id":id,"tick":tick},"required":["run_id","tick"]}),
        },
    ]
}
