//! A limit is supplied by the client. The only measurements we compare
//! come from a profiled, isolated run retained by the open map's host.
use super::problem;
use crate::{
    discovery::build_id,
    session::{ToolResult, decimal, failure},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const MAX_SYSTEMS: u32 = 16;
const MAX_NAME: u32 = 128;
const MAX_EXACT_US: u64 = (1u64 << 53) - 1;
const PROFILE: &str = "studio_play";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    run_id: String,
    frame_max_us: Option<u64>,
    systems: Option<BTreeMap<String, u64>>,
}

pub(super) fn schema() -> Value {
    let limit = json!({"type":"integer","minimum":1,"maximum":MAX_EXACT_US});
    json!({
        "type":"object","additionalProperties":false,"required":["run_id"],
        "properties":{
            "run_id":crate::schema::decimal(),
            "frame_max_us":limit,
            "systems":{"type":"object","minProperties":1,"maxProperties":MAX_SYSTEMS,
                "propertyNames":{"minLength":1,"maxLength":MAX_NAME},"additionalProperties":limit}
        },
        "anyOf":[{"required":["frame_max_us"]},{"required":["systems"]}]
    })
}

impl Request {
    fn validate(&self) -> Result<(), Value> {
        decimal(&self.run_id, "budget/run_id")?;
        let invalid = |path: &str| {
            failure(
                "invalid_arguments",
                "Expected positive microsecond limits for the frame or up to 16 named systems.",
                path,
                "Use the run_id of a profiled journey. Supply frame_max_us or systems. Supply limits only.",
            )
        };
        let limits = 1..=MAX_EXACT_US;
        if self.frame_max_us.is_none() && self.systems.is_none()
            || self.frame_max_us.is_some_and(|v| !limits.contains(&v))
        {
            return Err(invalid("budget/frame_max_us"));
        }
        if let Some(systems) = &self.systems
            && (systems.is_empty()
                || super::count(systems.len()) > u64::from(MAX_SYSTEMS)
                || systems.iter().any(|(name, limit)| {
                    name.trim().is_empty()
                        || super::count(name.chars().count()) > u64::from(MAX_NAME)
                        || !limits.contains(limit)
                }))
        {
            return Err(invalid("budget/systems"));
        }
        Ok(())
    }
}

fn rerun() -> Value {
    json!({"tool":"playtest_bot_run","instruction":"Run the journey with profile true. Use the new run_id and keep that scene open."})
}

/// The session checks the scene path and current resolved content before
/// passing evidence here. Recheck the rest at the point of comparison.
pub(super) fn inspect(
    req: Request,
    revision: u64,
    evidence: Option<&Value>,
    issues: &mut Vec<Value>,
) -> ToolResult {
    req.validate()?;
    let mut out = json!({"run_id":req.run_id,"checks":[]});
    let Some(profile) = evidence else {
        issues.push(problem(
            "budget.profile_missing",
            "budget/run_id",
            "No matching profile is available for this map and its current inputs.",
            json!({"run_id":req.run_id,"revision":revision.to_string(),"profile":PROFILE}),
            Value::Null,
            "Run this scene with profiling and use its run ID.",
            rerun(),
        ));
        return Ok(out);
    };
    let expected_revision = revision.to_string();
    if profile["run_id"] != req.run_id
        || profile["revision"].as_str() != Some(expected_revision.as_str())
        || profile["build"] != build_id()
        || profile["profile"] != PROFILE
        || profile["scene"].as_str().is_none_or(str::is_empty)
        || profile["content_digest"].as_str().is_none_or(str::is_empty)
    {
        let identity = |id: &Value, rev: &Value, build: &Value, kind: &Value| json!({"run_id":id,"revision":rev,"build":build,"profile":kind});
        issues.push(problem(
            "budget.profile_stale",
            "budget/run_id",
            "The available profile belongs to another run, revision, build or profile.",
            identity(
                &json!(req.run_id),
                &json!(revision.to_string()),
                &json!(build_id()),
                &json!(PROFILE),
            ),
            identity(
                &profile["run_id"],
                &profile["revision"],
                &profile["build"],
                &profile["profile"],
            ),
            "Repeat the journey on the current scene, then use that run ID.",
            rerun(),
        ));
        return Ok(out);
    }
    for key in [
        "revision",
        "scene",
        "build",
        "profile",
        "content_digest",
        "samples",
    ] {
        out[key] = profile[key].clone();
    }
    if profile["samples"]
        .as_u64()
        .is_none_or(|n| n == 0 || n > u64::from(u32::MAX))
    {
        issues.push(problem(
            "budget.unmeasured",
            "budget/run_id",
            "The journey contains no usable frame samples.",
            json!("at least one sample"),
            profile["samples"].clone(),
            "Include an advance step in the profiled journey.",
            rerun(),
        ));
        return Ok(out);
    }
    let mut rows = Vec::new();
    if let Some(limit) = req.frame_max_us {
        rows.push(compare(
            "frame",
            "budget/frame_max_us",
            limit,
            &profile["frame"],
            issues,
        ));
    }
    let measured = profile["systems"].as_array().map_or(&[][..], Vec::as_slice);
    for (name, limit) in req.systems.unwrap_or_default() {
        let sample = measured
            .iter()
            .find(|s| s["name"] == name)
            .unwrap_or(&Value::Null);
        let escaped = name.replace('~', "~0").replace('/', "~1");
        rows.push(compare(
            &name,
            &format!("budget/systems/{escaped}"),
            limit,
            sample,
            issues,
        ));
    }
    out["checks"] = Value::Array(rows);
    Ok(out)
}

fn timing(sample: &Value) -> Option<(u64, u64, &str)> {
    let peak = sample["max_us"].as_u64()?;
    let p95 = sample["p95_us"].as_u64()?;
    let step = sample["step"].as_str()?;
    (peak <= MAX_EXACT_US && p95 <= peak && decimal(step, "step").is_ok())
        .then_some((peak, p95, step))
}

fn compare(name: &str, path: &str, limit: u64, sample: &Value, issues: &mut Vec<Value>) -> Value {
    let Some((peak, p95, step)) = timing(sample) else {
        let mut issue = problem(
            "budget.unmeasured",
            path,
            "This frame or system has no valid timing sample.",
            json!("a measured peak with a step"),
            Value::Null,
            "Check the exact system name and that the journey exercised it.",
            rerun(),
        );
        issue["offender"] = json!(name);
        issues.push(issue);
        return json!({"offender":name,"limit_us":limit,"status":"unmeasured"});
    };
    let exceeded = peak > limit;
    if exceeded {
        let mut issue = problem(
            "budget.exceeded",
            path,
            "Measured peak time exceeded the requested limit.",
            json!(limit),
            json!(peak),
            "Inspect the profiled step, reduce work there and replay the same inputs.",
            rerun(),
        );
        issue["offender"] = json!(name);
        issue["units"] = json!("us");
        issue["step"] = json!(step);
        issue["alternatives"] = json!([{"minimum":0,"maximum":limit}]);
        issues.push(issue);
    }
    json!({"offender":name,"step":step,"max_us":peak,"p95_us":p95,"limit_us":limit,"status":if exceeded {"exceeded"}else{"within_limit"}})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile() -> Value {
        json!({"run_id":"6","revision":"9","scene":"map.scene.json","build":build_id(),
            "profile":"studio_play","content_digest":"example","samples":8,
            "frame":{"max_us":4_294_967_301u64,"p95_us":110,"step":"4294967301"},
            "systems":[{"name":"studio.play.step","max_us":700,"p95_us":300,"step":"8"}]})
    }

    fn check(input: Value, data: Option<&Value>) -> (Value, Vec<Value>) {
        let mut issues = Vec::new();
        let report = inspect(serde_json::from_value(input).unwrap(), 9, data, &mut issues).unwrap();
        (report, issues)
    }

    #[test]
    fn measurements_remain_exact_above_32_bits_and_identify_both_peak_steps() {
        let data = profile();
        let (out, issues) = check(
            json!({"run_id":"6","frame_max_us":4_294_967_300u64,"systems":{"studio.play.step":600}}),
            Some(&data),
        );
        assert_eq!(out["samples"], 8);
        assert_eq!(out["checks"][1]["p95_us"], 300);
        assert_eq!(issues.len(), 2);
        assert_eq!(issues[0]["code"], "budget.exceeded");
        assert_eq!(issues[0]["offender"], "frame");
        assert_eq!(issues[0]["expected"], 4_294_967_300u64);
        assert_eq!(issues[0]["got"], 4_294_967_301u64);
        assert_eq!(issues[0]["step"], "4294967301");
        assert_eq!(issues[1]["offender"], "studio.play.step");
        assert_eq!(issues[1]["step"], "8");
        assert_eq!(issues[1]["got"], 700);
        assert_eq!(issues[1]["mutated"], false);
        let (passing, issues) = check(
            json!({"run_id":"6","frame_max_us":4_294_967_301u64,"systems":{"studio.play.step":700}}),
            Some(&data),
        );
        assert!(issues.is_empty());
        assert_eq!(passing["checks"][1]["status"], "within_limit");
    }

    #[test]
    fn matching_samples_are_required_even_with_a_large_limit() {
        let request = json!({"run_id":"6","frame_max_us":MAX_EXACT_US});
        assert_eq!(
            check(request.clone(), None).1[0]["code"],
            "budget.profile_missing"
        );
        for key in ["run_id", "revision", "build", "profile"] {
            let mut data = profile();
            data[key] = json!("old");
            assert_eq!(
                check(request.clone(), Some(&data)).1[0]["code"],
                "budget.profile_stale"
            );
        }
        let mut data = profile();
        data["samples"] = json!(0);
        assert_eq!(
            check(request.clone(), Some(&data)).1[0]["code"],
            "budget.unmeasured"
        );
        let mut data = profile();
        data["frame"]["max_us"] = json!(MAX_EXACT_US + 1);
        assert_eq!(
            check(request, Some(&data)).1[0]["code"],
            "budget.unmeasured"
        );
        let (out, issues) = check(
            json!({"run_id":"6","systems":{"missing/name":4000}}),
            Some(&data),
        );
        assert_eq!(out["checks"][0]["status"], "unmeasured");
        assert_eq!(issues[0]["path"], "budget/systems/missing~1name");
    }
}
