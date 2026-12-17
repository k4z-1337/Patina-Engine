//! Optional review of a named transaction. The command bus calls this while
//! the candidate is private. Even an oversized diff must veto publication.
use engine_scene::review::{DiffError, MAX_DIFF_BYTES, MAX_DIFF_ROWS, transaction_diff};
use engine_scene::{ProblemSeverity, SceneDocument, ValidationProblem};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    #[serde(default)]
    diff: bool,
    #[serde(default)]
    require_valid: bool,
    #[serde(default)]
    no_new_problems: bool,
    #[serde(default, deserialize_with = "supplied")]
    routes: Option<Value>,
}

// Forward present null as an explicit bad argument to the shared checker.
fn supplied<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

impl Request {
    pub(super) fn inspect(
        &self,
        before: &SceneDocument,
        staged: &SceneDocument,
        mut validate: impl FnMut(&SceneDocument) -> Vec<ValidationProblem>,
        summarize: impl FnOnce(&[ValidationProblem], Value) -> Result<Value, Value>,
    ) -> Result<Option<Value>, Value> {
        let validate_errors = self.require_valid || self.routes.is_some();
        if !self.diff && !validate_errors && !self.no_new_problems {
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
        if validate_errors || self.no_new_problems {
            let mut problems = validate(staged);
            // The same issue can occur more than once. Match occurrences before
            // paging so existing warnings cannot mask an additional failure.
            let new = if self.no_new_problems {
                novel(&validate(before), &problems)?
            } else {
                None
            };
            problems.sort_by_key(|p| p.severity != ProblemSeverity::Error);
            let args = self
                .routes
                .as_ref()
                .map_or_else(|| json!({}), |rows| json!({"routes":rows}));
            let checks = summarize(&problems, args)?;
            let blocking = validate_errors && checks["errors"].as_u64() != Some(0);
            if new.is_some() || blocking {
                let (path, expected, got, first) = if let Some((count, first)) = new {
                    (
                        "review.no_new_problems",
                        json!({"new_problems":0}),
                        json!({"new_problems":count}),
                        first,
                    )
                } else {
                    (
                        if self.routes.is_some()
                            && checks["problems"][0]["path"]
                                .as_str()
                                .is_some_and(|p| p.starts_with("routes/"))
                        {
                            "review.routes"
                        } else {
                            "review.require_valid"
                        },
                        json!({"errors":0}),
                        json!({"errors":checks["errors"]}),
                        checks["problems"][0].clone(),
                    )
                };
                let hint = first["hint"]
                    .as_str()
                    .or_else(|| first["finding"]["hint"].as_str())
                    .unwrap_or("Repair the offending edit and preview the same revision again.");
                return Err(json!({
                    "code":"review_rejected","path":path,
                    "message":"The staged scene did not pass review. No edit was published.",
                    "expected":expected,"got":got,"offender":first,
                    "hint":hint,"mutated":false,"review":report,"validation":checks,
                }));
            }
            report["validation"] = checks;
        }
        Ok(Some(report))
    }
}

fn novel(
    before: &[ValidationProblem],
    after: &[ValidationProblem],
) -> Result<Option<(u64, Value)>, Value> {
    let overflow = || {
        super::failure(
            "review_too_large",
            "Too many validation findings",
            "review.no_new_problems",
            "Review smaller edits.",
        )
    };
    let mut seen = BTreeMap::<String, u64>::new();
    for p in before {
        let key = crate::validate::problem_json(p).to_string();
        let count = seen.entry(key).or_default();
        *count = count.checked_add(1).ok_or_else(overflow)?;
    }
    let mut first = None;
    let mut new = 0_u64;
    for p in after {
        let row = crate::validate::problem_json(p);
        if let Some(left) = seen.get_mut(&row.to_string())
            && let Some(next) = left.checked_sub(1)
        {
            *left = next;
        } else {
            first.get_or_insert(row);
            new = new.checked_add(1).ok_or_else(overflow)?;
        }
    }
    Ok(first.map(|row| (new, row)))
}
