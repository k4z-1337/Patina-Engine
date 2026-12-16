//! Only built-in scenarios can execute. The last completed capture is scoped to one server session.
use crate::session::{arguments, failure};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    scenario: String,
    #[serde(default)]
    profile: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    run_id: String,
    first_frame: Option<u32>,
    limit: Option<u32>,
}

#[derive(Default)]
pub struct Captures {
    id: u64,
    frames: Vec<engine_playtest::FrameReport>,
}

impl Captures {
    /// Discard the previous map's captures without reusing their run IDs.
    pub(crate) fn clear(&mut self) {
        self.frames.clear();
    }

    pub fn run(&mut self, args: Value) -> Result<Value, Value> {
        let request: Run = arguments(args)?;
        if !engine_playtest::SCENARIOS.contains(&request.scenario.as_str()) {
            return Err(failure(
                "unknown_scenario",
                &request.scenario,
                "scenario",
                "Choose a scenario from playtest_bot_run's schema.",
            ));
        }
        let id = self.id.checked_add(1).ok_or_else(|| {
            failure(
                "run_id_exhausted",
                "Run IDs exhausted",
                "run_id",
                "Open a fresh session.",
            )
        })?;
        let (report,frames)=engine_playtest::play(&request.scenario,request.profile)
            .map_err(|e| json!({"code":e.code,"path":"scenario","tick":e.tick,"message":e.message,"hint":"Inspect the first failed tick in the registered fixture."}))?;
        self.id = id;
        self.frames = frames;
        Ok(
            json!({"run_id":id.to_string(), "scenario":request.scenario, "captured":request.profile, "report":report}),
        )
    }

    pub fn get(&self, args: Value) -> Result<Value, Value> {
        let query: Query = arguments(args)?;
        if self.id == 0 || query.run_id != self.id.to_string() || self.frames.is_empty() {
            return Err(failure(
                "no_capture",
                "No matching capture in this session",
                "run_id",
                "Run playtest_bot_run with profile set to true and use its run_id.",
            ));
        }
        let first = query.first_frame.unwrap_or(1);
        let limit = query.limit.unwrap_or(8);
        if !(1..=engine_playtest::MAX_TICKS).contains(&first) || !(1..=16).contains(&limit) {
            return Err(failure(
                "invalid_page",
                "Expected first_frame 1..=600 and limit 1..=16",
                "first_frame/limit",
                "Choose an in-range page.",
            ));
        }
        let rows: Vec<_> = self
            .frames
            .iter()
            .filter(|f| f.frame >= u64::from(first))
            .take(usize::try_from(limit).expect("page bound fits usize"))
            .collect();
        Ok(
            json!({"schema_version":1,"run_id":query.run_id,"units":"nanoseconds","total_frames":u32::try_from(self.frames.len()).expect("bounded capture"),"frames":rows}),
        )
    }
}
