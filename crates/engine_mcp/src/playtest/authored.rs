use super::{Captures, arguments, content_digest_for_doc, journey_build_id, studio};
use crate::session::{conflict, decimal};
use engine_playtest::journey::{Journey, Launch, MAX_RUNS, Sample, first_divergence, issue};
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument, UndoStack};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

pub(crate) struct Context<'a> {
    pub root: &'a Path,
    pub scene: &'a Path,
    pub doc: &'a SceneDocument,
    pub registry: &'a ComponentRegistry,
    pub prefabs: &'a PrefabRegistry,
    pub history: &'a UndoStack,
    pub unsaved: bool,
    pub autosave_owned: bool,
    pub baseline_sha256: Option<Result<String, Value>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    expected_revision: String,
    journey: Option<Journey>,
    replay: Option<String>,
    through_step: Option<String>,
    bisect: Option<Vec<String>>,
    #[serde(default)]
    compare: bool,
    #[serde(default)]
    profile: bool,
}

/// No image, game state, timing or open file is retained.
pub(super) struct Receipt {
    id: u64,
    journey: Journey,
    reference: Value,
    trace: Vec<Sample>,
    complete: bool,
    passed: bool,
}

fn last_transaction(history: &UndoStack) -> Value {
    let Some(change) = history.log().next_back() else {
        return Value::Null;
    };
    let Some(entry) = history
        .entries()
        .chain(history.redo_entries())
        .find(|e| e.id == change.entry)
    else {
        return Value::Null;
    };
    let omitted = u64::try_from(entry.touched.len().saturating_sub(8)).expect("host count");
    let paths: Vec<_> = entry
        .touched
        .iter()
        .take(8)
        .map(|p| p.chars().take(256).collect::<String>())
        .collect();
    json!({"entry":entry.id.to_string(),"revision":change.revision.to_string(),
        "label":entry.label.chars().take(128).collect::<String>(), "operation":change.kind.as_str(),
        "paths":paths,"omitted_paths":omitted.to_string()})
}

fn invalid(got: &str) -> Value {
    issue(
        "invalid_journey",
        "arguments",
        "one journey, replay or explicit bisect comparison",
        got,
        "Supply a journey, a recent replay ID or ordered bisect IDs with compare=true.",
    )
}

fn mismatch(expected: &Value, got: &Value) -> Value {
    issue(
        "journey_content",
        "content_digest",
        expected.clone(),
        got.clone(),
        "Open the original saved inputs or pass compare=true to replay against this candidate.",
    )
}

impl Captures {
    fn receipt(&self, id: &str) -> Result<&Receipt, Value> {
        let n = decimal(id, "run_id")?;
        self.recent.iter().find(|r| r.id == n).ok_or_else(|| {
            issue(
                "journey_unavailable",
                "run_id",
                "one of the last eight journey IDs in this session",
                id,
                "Repeat the journey on this map and use its returned run_id.",
            )
        })
    }

    fn bisect(&self, ids: &[String], scene: &str) -> Result<Value, Value> {
        if ids.len() < 2 || ids.len() > usize::try_from(MAX_RUNS).expect("bounded runs") {
            return Err(invalid("expected two to eight candidate runs"));
        }
        let runs = ids
            .iter()
            .map(|id| self.receipt(id))
            .collect::<Result<Vec<_>, _>>()?;
        let first = runs[0];
        if runs.iter().any(|r| {
            !r.complete
                || r.reference["scene"] != scene
                || r.reference["build"] != first.reference["build"]
                || r.reference["input_digest"] != first.reference["input_digest"]
        }) || runs.windows(2).any(|pair| pair[0].id >= pair[1].id)
        {
            return Err(invalid(
                "use complete runs of one input on this map in increasing ID order",
            ));
        }
        // These are immutable receipts from actual executions. Check *every* adjacent
        // pair: a repair or a second regression invalidates a monotone revision search.
        let mut transitions = vec![];
        for pair in runs.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if a.passed != b.passed {
                transitions.push(json!({
                    "kind":if b.passed {"repair"} else {"regression"},
                    "before":a.reference,"after":b.reference,
                    "first_divergent_step":first_divergence(&a.trace,&b.trace).map(|n|n.to_string())
                }));
            }
        }
        Ok(
            json!({"scenario":"journey_bisect","candidates":ids,"input_digest":first.reference["input_digest"],
            "transitions":transitions,"mutated":false}),
        )
    }

    pub(super) fn authored(&mut self, args: Value, ctx: Context<'_>) -> Result<Value, Value> {
        let req: Request = arguments(args)?;
        let revision = decimal(&req.expected_revision, "expected_revision")?;
        if ctx.history.revision() != revision {
            return Err(conflict(revision, ctx.history.revision()));
        }
        let scene = engine_scene::project_path::plain_rel(ctx.scene)
            .ok_or_else(|| invalid("invalid scene path"))?;
        if let Some(ids) = req.bisect {
            if !req.compare
                || req.profile
                || req.through_step.is_some()
                || req.journey.is_some()
                || req.replay.is_some()
            {
                return Err(invalid(
                    "bisect needs only compare=true and expected_revision",
                ));
            }
            return self.bisect(&ids, &scene);
        }
        let baseline = req
            .replay
            .as_deref()
            .map(|id| self.receipt(id))
            .transpose()?;
        let journey = match (req.journey, baseline) {
            (Some(j), None) if !req.compare => j,
            (None, Some(previous)) if previous.reference["scene"] == scene => {
                previous.journey.clone()
            }
            _ => return Err(invalid("ambiguous request or changed map")),
        };
        journey.validate()?;
        if let Some(limit) = &req.through_step {
            decimal(limit, "through_step")?;
        }
        if ctx.unsaved {
            return Err(issue(
                "journey_unsaved",
                "scene",
                "saved project, scripts and prefabs",
                "unsaved drafts or unreviewed recovery",
                "Review recovery and save non-scene drafts, scripts and prefabs before playing.",
            ));
        }
        let baseline_sha256 = ctx.baseline_sha256.transpose()?;
        let content = content_digest_for_doc(
            ctx.root,
            ctx.scene,
            ctx.doc,
            ctx.registry,
            ctx.prefabs,
            !ctx.history.is_dirty(),
            baseline_sha256.as_deref(),
        )?;
        let build = journey_build_id();
        if let Some(previous) = baseline
            && !req.compare
            && (previous.reference["content_digest"] != content
                || previous.reference["build"] != build)
        {
            return Err(mismatch(
                &previous.reference["content_digest"],
                &json!(content),
            ));
        }
        let id = self
            .id
            .checked_add(1)
            .ok_or_else(|| invalid("session run IDs exhausted"))?;
        let input = journey.input_digest()?;
        let stage_scene = ctx.history.is_dirty() || ctx.autosave_owned;
        let staged = stage_scene
            .then(|| studio::StagedSceneDir::create(ctx.root, ctx.doc))
            .transpose()?;
        let launch = Launch {
            scene,
            revision: req.expected_revision,
            journey,
            profile: req.profile,
            through_step: req.through_step,
            expected_content: Some(content.clone()),
            staged_scene: staged.as_ref().map(|s| s.path().to_path_buf()),
            expected_baseline: baseline_sha256,
        };
        let mut result = studio::execute(ctx.root, &launch)?;
        drop(staged);
        let malformed = || {
            issue(
                "journey_reply",
                "patina-studio",
                "matching journey result",
                "mismatched response",
                "Use the Studio executable from this build with the same saved project.",
            )
        };
        if result["scenario"] != "journey"
            || result["scene"] != launch.scene
            || result["revision"] != launch.revision
            || result["input_digest"] != input
            || result["content_digest"] != content
            || result["build"] != build
        {
            return Err(malformed());
        }
        let trace: Vec<Sample> =
            serde_json::from_value(result["trace"].take()).map_err(|_| malformed())?;
        let last = trace.last().ok_or_else(malformed)?;
        let final_step = u64::try_from(trace.len())
            .ok()
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(malformed)?
            .to_string();
        if result["step"].as_str() != Some(final_step.as_str())
            || result["state_digest"] != last.state_digest
            || result["prefix_digest"] != last.prefix_digest
        {
            return Err(malformed());
        }
        result
            .as_object_mut()
            .ok_or_else(malformed)?
            .remove("trace");
        let complete = result["complete"].as_bool().ok_or_else(malformed)?;
        let mut passed = result["passed"].as_bool().ok_or_else(malformed)?;
        if let Some(previous) = baseline {
            // A bounded replay compares only the overlapping schedule, without
            // treating intentionally unrequested later steps as a mismatch.
            let common = trace.len().min(previous.trace.len());
            let difference = first_divergence(&previous.trace[..common], &trace[..common]);
            result["replay"] = json!(previous.id.to_string());
            result["first_divergent_step"] = json!(difference.map(|n| n.to_string()));
            if let Some(step) = difference {
                let index = usize::try_from(step).map_err(|_| malformed())?;
                let expected = &previous.trace[index].state_digest;
                let got = &trace[index].state_digest;
                result["difference"] = json!({"expected":expected,"got":got});
                if !req.compare && passed {
                    let err = issue(
                        "journey_diverged",
                        "step",
                        expected.as_str(),
                        got.as_str(),
                        "Replay through the first differing step and check the recorded inputs and world state.",
                    );
                    let fields = result.as_object_mut().ok_or_else(malformed)?;
                    fields.extend(err.as_object().ok_or_else(malformed)?.clone());
                    passed = false;
                    result["passed"] = json!(false);
                }
            }
        }
        result["run_id"] = json!(id.to_string());
        result["transaction"] = last_transaction(ctx.history);
        let reference = json!({"run_id":result["run_id"],"scene":launch.scene,"revision":launch.revision,
            "content_digest":content,"build":build,"input_digest":input,"state_digest":last.state_digest,
            "prefix_digest":last.prefix_digest,"passed":passed,"transaction":result["transaction"],
            "failed_checkpoint":result["failed_checkpoint"]});
        self.id = id;
        self.recent.push_back(Receipt {
            id,
            journey: launch.journey,
            reference,
            trace,
            complete,
            passed,
        });
        if self.recent.len() > usize::try_from(MAX_RUNS).expect("bounded runs") {
            self.recent.pop_front();
        }
        if !passed {
            let fields = result.as_object_mut().ok_or_else(malformed)?;
            fields.remove("profile_steps_ns");
            fields.remove("profile_step_ids");
            return Err(result);
        }
        Ok(result)
    }
}
