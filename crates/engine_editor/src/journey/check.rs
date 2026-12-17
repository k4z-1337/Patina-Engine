use super::{StudioState, live, unavailable};
use crate::observation::HeadlessCapture;
use engine_playtest::journey::{Journey, Sample, Step, decimal, issue};
use serde_json::{Value, json};

#[derive(Default)]
pub(super) struct Checks {
    results: Vec<Value>,
    failure: Option<Value>,
    capture: Option<HeadlessCapture>,
}

impl Checks {
    pub(super) fn observe(
        &mut self,
        game: &StudioState,
        journey: &Journey,
        action: &Step,
        step: u64,
        sample: &Sample,
    ) -> Result<(), Value> {
        let Step::Check {
            name,
            cell,
            dialogue,
            script,
        } = action
        else {
            return Err(unavailable("expected a named checkpoint"));
        };
        let pie = live(game)?;
        let position = game.journey_cell()?;
        let mut expected = json!({});
        let mut got = json!({});
        if let Some(target) = cell {
            expected["cell"] = json!(target);
            got["cell"] = json!(position);
        }
        if let Some(line) = dialogue {
            expected["dialogue"] = json!(line);
            got["dialogue"] = match &pie.active_interaction {
                Some((_, text)) if text.len() > 1024 => json!({"exceeds_bytes":"1024"}),
                Some((_, text)) => json!(text),
                None => Value::Null,
            };
        }
        if let Some(check) = script {
            expected["script"] = json!(check);
            got["script"] = json!({"entity":check.entity,"field":check.field,"value":game.journey_field(check)?});
        }
        let passed = expected == got;
        if !passed && self.failure.is_none() {
            let mut failure = issue(
                "journey_checkpoint",
                &format!("journey.checkpoints.{name}"),
                expected.clone(),
                got.clone(),
                "Check the route, saved script fields and interaction order. Replay the same input after repair.",
            );
            failure["failed_checkpoint"] = json!(name);
            failure["failed_step"] = json!(step.to_string());
            self.failure = Some(failure);
        }
        self.results.push(json!({
            "name":name,"step":step.to_string(),"tick":sample.tick,"script_tick":sample.script_tick,
            "state_digest":sample.state_digest,"prefix_digest":sample.prefix_digest,"cell":position,
            "passed":passed,"expected":expected,"got":got
        }));
        // Capture on failure too, before any subsequent step or restart. A bounded
        // replay ending before the first requested checkpoint needs no GPU.
        if journey.captures.contains(name) {
            if self.capture.is_none() {
                let entity = journey
                    .entity
                    .as_deref()
                    .map(|id| decimal(id, "journey.entity"))
                    .transpose()?;
                self.capture = Some(HeadlessCapture::new(journey.crop, entity)?);
            }
            self.capture
                .as_mut()
                .ok_or_else(|| unavailable("missing capture device"))?
                .sample(game, name, step, pie.world_tick, &sample.state_digest)?;
        }
        Ok(())
    }

    pub(super) fn finish(self, report: &mut Value, revision: &str) -> Result<(), Value> {
        report["checkpoints"] = Value::Array(self.results);
        report["passed"] = json!(self.failure.is_none());
        let fields = report
            .as_object_mut()
            .ok_or_else(|| unavailable("invalid journey result"))?;
        if let Some(Value::Object(error)) = self.failure {
            fields.extend(error);
        }
        if let Some(capture) = self.capture {
            let Value::Object(mut metadata) = capture.finish()? else {
                return Err(unavailable("invalid frame metadata"));
            };
            let image = metadata
                .remove("image")
                .ok_or_else(|| unavailable("missing capture image"))?;
            let frames = metadata
                .get_mut("frames")
                .and_then(Value::as_array_mut)
                .ok_or_else(|| unavailable("missing captured state"))?;
            for frame in frames {
                frame["play_revision"] = json!(revision);
            }
            let bytes = serde_json::to_vec(&metadata).map_err(unavailable)?;
            if u64::try_from(bytes.len()).map_err(unavailable)?
                > engine_mcp::embed::MAX_GAME_FRAME_METADATA_BYTES
            {
                return Err(unavailable("capture metadata exceeded 64 KiB"));
            }
            metadata.insert("image".into(), image);
            fields.extend(metadata);
        }
        Ok(())
    }
}
