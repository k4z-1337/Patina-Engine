//! Optional review of a named transaction. The command bus calls this while
//! the candidate is private. Even an oversized diff must veto publication.
use engine_scene::SceneDocument;
use engine_scene::review::{DiffError, MAX_DIFF_BYTES, MAX_DIFF_ROWS, transaction_diff};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    #[serde(default)]
    diff: bool,
    #[serde(default)]
    require_valid: bool,
}

impl Request {
    pub(super) fn inspect(
        &self,
        before: &SceneDocument,
        staged: &SceneDocument,
        validate: impl FnOnce() -> Result<Value, Value>,
    ) -> Result<Option<Value>, Value> {
        if !self.diff && !self.require_valid {
            return Ok(None);
        }
        let mut report = json!({});
        if self.diff {
            let rows = transaction_diff(before, staged).map_err(|failure|{
                let (code, hint) = match failure {
                    DiffError::Rows | DiffError::Bytes => ("review_too_large", "Split the named edits into smaller reviews or omit diff and keep validation enabled."),
                    _ => ("review_unavailable","Inspect the changed layer or entity with scene_validate and repair it before review."),
                };
                json!({"code":code,"message":failure.to_string(),"path":"review.diff",
                    "expected":{"max_rows":MAX_DIFF_ROWS,"max_bytes":MAX_DIFF_BYTES},
                    "got":failure.to_string(),"hint":hint,"mutated":false})
            })?;
            report["diff"] = json!(rows);
        }
        if self.require_valid {
            let checks = validate()?;
            if checks.get("errors").and_then(Value::as_u64) != Some(0) {
                let first = checks["problems"].as_array().and_then(|problems| {
                    problems.iter().find(|issue| issue["severity"] == "error")
                });
                let hint = first.and_then(|v| v["hint"].as_str().or_else(|| v["finding"]["hint"].as_str()))
                    .unwrap_or("Inspect the staged problems, repair the named edits and preview the same revision again.");
                return Err(json!({
                    "code":"review_rejected","path":"review.require_valid",
                    "message":"The staged scene did not pass review. No edit was published.",
                    "expected":{"errors":0},"got":{"errors":checks["errors"]},
                    "offender":first,"hint":hint,"mutated":false,"review":report,"validation":checks,
                }));
            }
            report["validation"] = checks;
        }
        Ok(Some(report))
    }
}
