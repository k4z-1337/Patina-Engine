//! Measured Studio Play CPU steps. These observations never enter simulation,
//! input, save data, checkpoints or comparisons of deterministic state.
use super::{Session, ToolResult};
use serde::Deserialize;
use serde_json::{Value, json};

const SYSTEM: &str = "studio.play.step";

#[derive(Deserialize)]
struct Samples {
    profile_steps_ns: Vec<u64>,
    profile_step_ids: Vec<u64>,
}

fn invalid() -> Value {
    json!({"code":"journey_profile_incomplete","path":"playtest_bot_run.profile",
        "message":"The recorded journey did not supply complete Play step timings.",
        "expected":"one measured duration and schedule position per simulated step",
        "got":"missing, out of order or inconsistent timing samples","mutated":false,
        "hint":"Advance the game for at least one tick with the matching Studio build and rerun with profile enabled."})
}

// The runner times only the named Play step. Capture, slot I/O, the test
// harness and the GPU are outside this measurement. Preserve the *first*
// worst step before sorting a copy for nearest-rank p95.
fn aggregate(samples: Samples, end_step: u64) -> ToolResult {
    let Samples {
        profile_steps_ns: mut times,
        profile_step_ids: steps,
    } = samples;
    let n = u32::try_from(times.len()).map_err(|_| invalid())?;
    if n == 0
        || n > engine_playtest::MAX_TICKS
        || times.len() != steps.len()
        || steps.first() == Some(&0)
        || steps.windows(2).any(|w| w[0] >= w[1])
        || steps.last().is_none_or(|last| *last > end_step)
    {
        return Err(invalid());
    }
    let (max_ns, step) = times
        .iter()
        .copied()
        .zip(steps)
        .min_by_key(|(t, _)| std::cmp::Reverse(*t))
        .ok_or_else(invalid)?;
    times.sort_unstable();
    let rank = u64::from(n)
        .checked_mul(95)
        .ok_or_else(invalid)?
        .div_ceil(100);
    let index = usize::try_from(rank.checked_sub(1).ok_or_else(invalid)?).map_err(|_| invalid())?;
    let p95 = times.get(index).ok_or_else(invalid)?.div_ceil(1_000);
    let peak = max_ns.div_ceil(1_000);
    // A raw u64 ns value in microseconds might exceed JSON's exact JS range.
    if peak > 9_007_199_254_740_991 {
        return Err(invalid());
    }
    let frame = json!({"step":step.to_string(),"max_us":peak,"p95_us":p95});
    let mut system = frame.clone();
    system["name"] = json!(SYSTEM);
    Ok(json!({"profile":"studio_play","samples":n,"frame":frame,"systems":[system]}))
}

impl Session {
    /// Consume the private timings once. Only the runner can supply them.
    pub(super) fn record_play_cost(&mut self, mut run: Value, requested: bool) -> ToolResult {
        if run["scenario"] != "journey" {
            return Ok(run);
        }
        let fields = run.as_object_mut().ok_or_else(invalid)?;
        let times = fields.remove("profile_steps_ns");
        let steps = fields.remove("profile_step_ids");
        if !requested {
            return Ok(run);
        }
        let samples = serde_json::from_value::<Samples>(json!({
            "profile_steps_ns":times,"profile_step_ids":steps
        }))
        .map_err(|_| invalid())?;
        let step = run["step"]
            .as_str()
            .and_then(|n| n.parse::<u64>().ok())
            .ok_or_else(invalid)?;
        let mut cost = aggregate(samples, step)?;
        for key in ["run_id", "revision", "scene", "build", "content_digest"] {
            if !run[key].is_string() {
                return Err(invalid());
            }
            cost[key] = run[key].clone();
        }
        run["cost"] = cost.clone();
        self.play_cost = Some(cost);
        Ok(run)
    }

    /// A fresh revision can hide a changed sprite or script on disk. Bind
    /// the receipt to precisely the content the new journey would open.
    pub(super) fn current_play_cost(&self) -> Option<&Value> {
        let cost = self.play_cost.as_ref()?;
        let revision = self.history.revision().to_string();
        if cost["revision"].as_str() != Some(revision.as_str())
            || cost["scene"] != self.scene_path()
            || cost["build"] != crate::discovery::build_id()
            || self.non_scene_play_inputs_pending()
        {
            return None;
        }
        let baseline = self.play_baseline_sha256().ok()?;
        let digest = crate::playtest::content_digest_for_doc(
            &self.root,
            &self.relative,
            &self.doc,
            &self.registry,
            &self.prefabs,
            !self.history.is_dirty(),
            Some(&baseline),
        )
        .ok()?;
        (cost["content_digest"] == digest).then_some(cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_worst_step_survives_slot_gaps_and_sorted_percentiles() {
        let mut times = vec![2_000; 40];
        times[2] = 8_001;
        times[39] = 8_001;
        let result = aggregate(
            Samples {
                profile_steps_ns: times,
                profile_step_ids: (10..50).collect(),
            },
            49,
        )
        .unwrap();
        assert_eq!(result["samples"], 40);
        assert_eq!(result["frame"], json!({"step":"12","max_us":9,"p95_us":2}));
        assert_eq!(result["systems"][0]["name"], SYSTEM);
        assert_eq!(result["systems"][0]["step"], "12");
    }

    #[test]
    fn malformed_or_inexact_measurements_cannot_pass_a_budget() {
        for (times, steps) in [
            (vec![], vec![]),
            (vec![1, 2], vec![1]),
            (vec![1, 2], vec![2, 1]),
            (vec![1, 2], vec![1, 1]),
            (vec![1], vec![0]),
            (vec![0], vec![3]),
            (vec![u64::MAX], vec![1]),
        ] {
            assert_eq!(
                aggregate(
                    Samples {
                        profile_steps_ns: times,
                        profile_step_ids: steps
                    },
                    2
                )
                .unwrap_err()["code"],
                "journey_profile_incomplete"
            );
        }
    }
}
