//! Bounded, inline authored-play requests shared by validation, Studio and the agent host.
//! A checkpoint observes the current world. It never advances the simulation.
use engine_core::digest::canonical_digest;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const MAX_ACTIONS: u32 = 128;
pub const MAX_CHECKS: u32 = 32;
pub const MAX_CAPTURES: u32 = 4;
pub const MAX_RUNS: u32 = 8;
pub const MAX_REQUEST_BYTES: u64 = 64 * 1024;
pub const MAX_REPLY_BYTES: u64 = 2 * 1024 * 1024;
pub const HZ: u32 = 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Journey {
    pub seed: String,
    pub steps: Vec<Step>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub captures: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<[u32; 4]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Step {
    Advance {
        ticks: u32,
        #[serde(default)]
        movement: [f32; 2],
        #[serde(default)]
        interact: bool,
    },
    Check {
        name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cell: Option<[i32; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dialogue: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        script: Option<ScriptCheck>,
    },
    Save {},
    Close {},
    Reopen {},
    Restart {},
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptCheck {
    pub entity: String,
    pub field: String,
    pub value: Value,
}

pub fn issue(
    code: &str,
    path: &str,
    expected: impl Into<Value>,
    got: impl Into<Value>,
    hint: &str,
) -> Value {
    json!({"code":code,"path":path,"message":format!("Journey check failed at {path}"),
        "expected":expected.into(),"got":got.into(),"hint":hint,"mutated":false})
}

pub fn decimal(value: &str, path: &str) -> Result<u64, Value> {
    value
        .parse::<u64>()
        .ok()
        .filter(|n| n.to_string() == value)
        .ok_or_else(|| {
            issue(
                "invalid_journey",
                path,
                "decimal u64",
                value,
                "Send the unsigned number as a decimal string.",
            )
        })
}

fn length<T>(items: &[T]) -> u64 {
    u64::try_from(items.len()).expect("supported host width")
}

/// A fresh Play fork reconstructs static components from the saved project.
/// These components also own live state that a journey slot cannot yet restore.
pub fn restore_unsupported(name: &str, config: &Value) -> bool {
    matches!(
        name,
        "engine.rigid_body_2d"
            | "engine.joint_2d"
            | "engine.destructible"
            | "engine.rig_2d"
            | "engine.tweens"
            | "engine.animator"
            | "engine.sprite_source"
    ) || name == "engine.collider2d" && config["sensor"] == true
}

impl Journey {
    pub fn validate(&self) -> Result<(), Value> {
        let invalid = |path: &str, expected: &str, got: Value| {
            issue(
                "invalid_journey",
                path,
                expected,
                got,
                "Correct the named journey field and preview again.",
            )
        };
        // Studio seeds script instances from their stable entity IDs. An external RNG seed
        // would currently be ignored, so decline it explicitly.
        if self.seed != "0" {
            return Err(issue(
                "unsupported_seed",
                "journey.seed",
                "0",
                self.seed.as_str(),
                "Use the fixed Studio seed 0. Script RNG streams derive from stable actor IDs.",
            ));
        }
        if self.steps.is_empty() || length(&self.steps) > u64::from(MAX_ACTIONS) {
            return Err(invalid(
                "journey.steps",
                "1 to 128 actions",
                json!(length(&self.steps)),
            ));
        }
        let mut ticks = 0u64;
        let mut names = BTreeSet::new();
        let mut captures = Vec::new();
        let mut required = None;
        for (i, action) in self.steps.iter().enumerate() {
            let path = format!(
                "journey.steps[{}]",
                u64::try_from(i).expect("bounded actions")
            );
            let op = match action {
                Step::Save {} => "save",
                Step::Close {} => "close",
                Step::Reopen {} => "reopen",
                Step::Advance { .. } => "advance",
                Step::Check { .. } => "check",
                Step::Restart {} => "restart",
            };
            if let Some(next) = required
                && next != op
            {
                return Err(invalid(&path, next, json!(op)));
            }
            if required.is_none() && matches!(action, Step::Close {} | Step::Reopen {}) {
                return Err(invalid(&path, "save, close, reopen in order", json!(op)));
            }
            required = match action {
                Step::Save {} => Some("close"),
                Step::Close {} => Some("reopen"),
                _ => None,
            };
            match action {
                Step::Advance {
                    ticks: n, movement, ..
                } => {
                    // At most MAX_ACTIONS u32 durations fit in u64.
                    ticks += u64::from(*n);
                    if *n == 0 || ticks > u64::from(crate::MAX_TICKS) {
                        return Err(invalid(
                            &format!("{path}.ticks"),
                            "1 to 600 ticks total",
                            json!(ticks),
                        ));
                    }
                    if movement.iter().any(|x| !(-1.0..=1.0).contains(x)) {
                        return Err(invalid(
                            &format!("{path}.movement"),
                            "two axes in -1..=1",
                            json!(movement),
                        ));
                    }
                }
                Step::Check {
                    name,
                    cell,
                    dialogue,
                    script,
                } => {
                    if name.is_empty()
                        || name.len() > 48
                        || !name
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                        || !names.insert(name)
                        || names.len() > usize::try_from(MAX_CHECKS).expect("bounded checkpoints")
                    {
                        return Err(invalid(
                            &format!("{path}.name"),
                            "up to 32 unique names of 1..48 letters, digits, - or _",
                            json!(name),
                        ));
                    }
                    if self.captures.contains(name) {
                        captures.push(name.clone());
                    }
                    if cell.is_none() && dialogue.is_none() && script.is_none() {
                        return Err(invalid(&path, "cell, dialogue or script", json!(name)));
                    }
                    if let Some(line) = dialogue
                        && (line.is_empty() || line.len() > 1024)
                    {
                        return Err(invalid(
                            &format!("{path}.dialogue"),
                            "1..1024 UTF-8 bytes",
                            json!(name),
                        ));
                    }
                    if let Some(check) = script {
                        decimal(&check.entity, &format!("{path}.script.entity"))?;
                        if check.field.is_empty()
                            || check.field.len() > 128
                            || !(check.value.is_boolean()
                                || check.value.as_str().is_some_and(|v| v.len() <= 1024)
                                || check
                                    .value
                                    .as_i64()
                                    .is_some_and(|n| i32::try_from(n).is_ok()))
                        {
                            return Err(invalid(
                                &format!("{path}.script"),
                                "a field name and Bool, i32 or Text value",
                                json!(name),
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(next) = required {
            return Err(invalid("journey.steps", next, json!("end of journey")));
        }
        if names.is_empty() {
            return Err(invalid(
                "journey.steps",
                "at least one named check",
                json!("none"),
            ));
        }
        if self.captures != captures
            || length(&self.captures) > u64::from(MAX_CAPTURES)
            || self.captures.is_empty() && (self.crop.is_some() || self.entity.is_some())
        {
            return Err(invalid(
                "journey.captures",
                "1..4 unique checkpoint names in play order when capturing",
                json!(self.captures),
            ));
        }
        if let Some(id) = &self.entity {
            decimal(id, "journey.entity")?;
        }
        if let Some([x, y, w, h]) = self.crop
            && (w == 0
                || h == 0
                || x.checked_add(w).is_none_or(|n| n > 640)
                || y.checked_add(h).is_none_or(|n| n > 360))
        {
            return Err(invalid(
                "journey.crop",
                "[x,y,width,height] inside 640 by 360",
                json!(self.crop),
            ));
        }
        Ok(())
    }

    pub fn input_digest(&self) -> Result<String, Value> {
        canonical_digest(json!({"seed":self.seed,"fixed_hz":HZ,"steps":self.steps})).map_err(
            |err| {
                issue(
                    "journey_digest",
                    "journey",
                    "canonical input",
                    err,
                    "Check the mapped inputs.",
                )
            },
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Launch {
    pub scene: String,
    pub revision: String,
    pub journey: Journey,
    #[serde(default)]
    pub profile: bool,
    #[serde(default)]
    pub through_step: Option<String>,
    #[serde(default)]
    pub expected_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged_scene: Option<std::path::PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_baseline: Option<String>,
}

pub fn journey_schema() -> Value {
    json!({"type":"object","additionalProperties":false,"required":["seed","steps"],
        "properties":{"seed":{"const":"0"},"steps":{"type":"array","minItems":1,"maxItems":MAX_ACTIONS,
            "items":{"type":"object","required":["op"],"additionalProperties":false,"properties":{
                "op":{"enum":["advance","check","save","close","reopen","restart"]},
                "ticks":{"type":"integer","minimum":1,"maximum":crate::MAX_TICKS},
                "movement":{"type":"array","items":{"type":"number","minimum":-1,"maximum":1},"minItems":2,"maxItems":2},
                "interact":{"type":"boolean","description":"Interact with the nearest target after the final tick."},
                "name":{"type":"string","maxLength":48},"cell":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2},
                "dialogue":{"type":"string"},"script":{"type":"object","required":["entity","field","value"],"additionalProperties":false,
                    "properties":{"entity":{"type":"string"},"field":{"type":"string"},"value":{"type":["boolean","integer","string"]}}}
            }}},
            "captures":{"type":"array","maxItems":MAX_CAPTURES,"items":{"type":"string"}},
            "crop":{"type":"array","items":{"type":"integer","minimum":0},"minItems":4,"maxItems":4},"entity":{"type":"string"}}})
}

pub fn request_schema() -> Value {
    let id = json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"});
    json!({"type":"object","required":["expected_revision"],"additionalProperties":false,
        "oneOf":[{"required":["journey"]},{"required":["replay"]},{"required":["bisect","compare"]}],
        "properties":{"expected_revision":id,"journey":journey_schema(),"profile":{"type":"boolean"},
            "through_step":id,"replay":id,"compare":{"type":"boolean"},
            "bisect":{"type":"array","minItems":2,"maxItems":MAX_RUNS,"items":id}}})
}

/// The schedule index is the step. The saved world clock may go backwards.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub tick: String,
    pub script_tick: String,
    pub state_digest: String,
    pub prefix_digest: String,
}

impl Sample {
    pub fn new(previous: Option<&Self>, tick: u64, script_tick: u64, state_digest: String) -> Self {
        // Both fields are canonical SHA-256 hex strings of fixed length.
        let prefix = previous.map_or("", |s| s.prefix_digest.as_str());
        let prefix_digest =
            engine_core::digest::sha256_hex(format!("{prefix}{state_digest}").as_bytes());
        Self {
            tick: tick.to_string(),
            script_tick: script_tick.to_string(),
            state_digest,
            prefix_digest,
        }
    }
}

/// Once any state differs, every later prefix differs even if the actors reconverge.
pub fn first_divergence(a: &[Sample], b: &[Sample]) -> Option<u64> {
    let common = a.len().min(b.len());
    let (mut at, mut upper) = (0, common);
    while at < upper {
        let mid = at + (upper - at) / 2;
        if a[mid].prefix_digest == b[mid].prefix_digest {
            at = mid + 1;
        } else {
            upper = mid;
        }
    }
    (at < common || a.len() != b.len()).then(|| u64::try_from(at).expect("supported host width"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_width_journey_and_prefix_golden() {
        let wire = json!({"seed":"0","steps":[
            {"op":"check","name":"start","cell":[0,0]},
            {"op":"advance","ticks":1,"movement":[-0.5,1.0],"interact":true},
            {"op":"save"},{"op":"close"},{"op":"reopen"},
            {"op":"check","name":"end","script":{"entity":"18446744073709551615","field":"finished","value":true}},
            {"op":"restart"}
        ]});
        let schedule: Journey = serde_json::from_value(wire.clone()).unwrap();
        schedule.validate().unwrap();
        assert_eq!(serde_json::to_value(&schedule).unwrap(), wire);
        assert_eq!(
            schedule.input_digest().unwrap(),
            "d4c1c31d243172eb29640c2499553bc45e87535aef763ea55a9158e75bdb7e52"
        );
        let previous = Sample::new(None, 0, 0, "00".repeat(32));
        let sample = Sample::new(Some(&previous), 1u64 << 32, u64::MAX, "ff".repeat(32));
        assert_eq!(
            sample.prefix_digest,
            "1bb2e4bff9df0793591bbc40c59534a0b6f2bc226330ff928fcd5a8dc1968ec7"
        );
        let value = serde_json::to_value(&sample).unwrap();
        assert_eq!(value["tick"], "4294967296");
        assert_eq!(value["script_tick"], "18446744073709551615");
    }

    #[test]
    fn unsupported_fields_and_out_of_range_values_are_not_discarded() {
        for op in ["save", "close", "reopen", "restart"] {
            assert!(serde_json::from_value::<Step>(json!({"op":op,"ticks":2})).is_err());
        }
        for step in [
            json!({"op":"advance","ticks":601}),
            json!({"op":"advance","ticks":1,"movement":[0,2]}),
            json!({"op":"check","name":"unchecked"}),
            json!({"op":"check","name":"again","script":{"entity":"01","field":"key","value":true}}),
        ] {
            let schedule: Journey = serde_json::from_value(json!({"seed":"0","steps":[
                {"op":"check","name":"start","cell":[0,0]},step
            ]}))
            .unwrap();
            assert_eq!(schedule.validate().unwrap_err()["mutated"], false);
        }
        let mut schedule: Journey = serde_json::from_value(json!({"seed":"0",
            "steps":[{"op":"check","name":"start","cell":[0,0]}],"captures":["start"]}))
        .unwrap();
        schedule.crop = Some([u32::MAX, 0, 1, 1]);
        assert_eq!(schedule.validate().unwrap_err()["path"], "journey.crop");
        schedule.crop = Some([0, 0, 640, 360]);
        schedule.validate().unwrap();
    }

    #[test]
    fn static_colliders_and_patrols_are_restorable_but_sensor_pairs_are_not() {
        assert!(!restore_unsupported(
            "sample.npc",
            &json!({"patrol_mode":"ping_pong"})
        ));
        assert!(!restore_unsupported(
            "engine.collider2d",
            &json!({"sensor":false})
        ));
        assert!(restore_unsupported(
            "engine.collider2d",
            &json!({"sensor":true})
        ));
        assert!(restore_unsupported("engine.rigid_body_2d", &json!({})));
    }

    #[test]
    fn one_tick_mismatch_before_reconvergence() {
        fn trace(states: &[&str]) -> Vec<Sample> {
            let mut trace = vec![];
            for state in states {
                let digest = engine_core::digest::sha256_hex(state.as_bytes());
                trace.push(Sample::new(trace.last(), length(&trace), 0, digest));
            }
            trace
        }
        let good = trace(&["a", "b", "c", "d"]);
        let bad = trace(&["a", "b", "x", "d"]);
        assert_eq!(first_divergence(&good, &bad), Some(2));
        assert_eq!(first_divergence(&good, &good), None);
        assert_eq!(first_divergence(&good, &good[..3]), Some(3));
    }

    #[test]
    fn checks_ordered_captures_lifecycle_and_fixed_seed() {
        let mut journey: Journey = serde_json::from_value(json!({"seed":"0","steps":[
            {"op":"check","name":"start","cell":[0,0]},
            {"op":"save"},{"op":"close"},{"op":"reopen"},
            {"op":"check","name":"last","cell":[0,0]}
        ],"captures":["start","last"]}))
        .unwrap();
        journey.validate().unwrap();
        let input = journey.input_digest().unwrap();
        journey.captures.reverse();
        assert!(journey.validate().is_err());
        journey.captures.clear();
        assert_eq!(journey.input_digest().unwrap(), input);
        journey.seed = "3".into();
        assert_eq!(journey.validate().unwrap_err()["code"], "unsupported_seed");
        journey.seed = "0".into();
        journey.steps.remove(2);
        assert!(journey.validate().is_err());
    }
}
