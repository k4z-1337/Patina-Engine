//! Standalone map views have no renderer, camera input or display. A hosted
//! session cannot substitute a headless view for the one its lender displays.
use super::{Disk, Session, ToolResult, decimal, failure};
use engine_scene::{
    ComponentRegistry,
    tier::Tier,
    viewport::{MAX_OPS, ViewError, ViewRequest, ViewportOp},
};
use glam::Vec2;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    expected_revision: String,
    expected_view_revision: String,
    dry_run: bool,
    ops: Vec<ViewportOp>,
}

fn refusal(mut e: ViewError) -> Value {
    if e.path == "expected_revision" {
        e.path = "expected_view_revision";
    }
    let mut error = failure(e.code, &e, e.path, e.hint);
    error["expected"] = json!(e.expected);
    error["got"] = json!(e.got);
    error
}

fn parse(args: Value) -> Result<Option<Edit>, Value> {
    if args.as_object().is_some_and(serde_json::Map::is_empty) {
        return Ok(None);
    }
    // Reject oversized arrays before allocating a second, typed collection.
    if let Some(ops) = args["ops"].as_array()
        && (ops.is_empty() || !u32::try_from(ops.len()).is_ok_and(|n| n <= MAX_OPS))
    {
        return Err(refusal(ViewError {
            code: "invalid_view_batch",
            path: "ops",
            expected: format!("1 to {MAX_OPS} commands"),
            got: if ops.is_empty() {
                "empty batch"
            } else {
                "too many operations"
            }
            .into(),
            hint: "Send a bounded batch or a single undo or redo.",
        }));
    }
    serde_json::from_value(args).map(Some).map_err(|e| {
        refusal(ViewError {
            code: "invalid_arguments",
            path: "arguments",
            expected: "{} or a complete viewport edit".into(),
            got: e.to_string(),
            hint: "Read viewport with {} and follow the published ops_schema.",
        })
    })
}

impl Session {
    pub(super) fn viewport(&mut self, args: Value) -> ToolResult {
        // A bare lender has no view. Do not check its lease or consume edits.
        let request = if !self.is_lent()
            && let Some(edit) = parse(args)?
        {
            if !edit.dry_run {
                self.require_writer()?;
                self.check_lease(false)?;
                if self.history.has_live_gesture() {
                    return Err(failure(
                        "document_busy",
                        "A map gesture is active.",
                        "viewport",
                        "Finish the gesture and read the view again.",
                    ));
                }
            }
            self.require_revision(&edit.expected_revision)?;
            let expected = decimal(&edit.expected_view_revision, "expected_view_revision")?;
            Some((edit, expected))
        } else {
            None
        };
        let Disk::Baseline { viewport, .. } = &mut self.disk else {
            return Err(failure(
                "viewport_unavailable",
                "The host does not lend its viewport.",
                "viewport",
                "Use a standalone session for headless projection commands.",
            ));
        };
        let before = viewport.revision();
        let center = Vec2::ZERO;
        let status = match request {
            None => viewport.status(center),
            Some((edit, expected)) => viewport.execute(
                ViewRequest {
                    ops: &edit.ops,
                    logical_center: center,
                    expected_revision: expected,
                    actor: &self.actor,
                    dry_run: edit.dry_run,
                },
                &self.registry,
                &self.prefabs,
            ),
        }
        .map_err(refusal)?;
        let audit: Vec<_> = viewport
            .audit()
            .map(|c| {
                json!({
                    "entry":c.entry.to_string(),"view_revision":c.revision.to_string(),
                    "actor":c.actor.as_deref(),"change":c.kind.as_str()
                })
            })
            .collect();
        let scene = self.scene_path();
        let view_revision = status.revision.to_string();
        if before != status.revision {
            self.record("viewport", "Viewport projection", Tier::Write);
            if let Some(action) = self.audit.back_mut() {
                action["scene"] = json!(scene);
                action["view_revision"] = json!(view_revision);
            }
        }
        Ok(
            json!({"scene":scene, "origin":self.history.origin().to_string(),
            "revision":self.history.revision().to_string(), "view_revision":view_revision,
            "projection":status.projection, "logical_center":center.to_array(),
            "center_world":status.center_world.to_array(),"display":null,
            "can_undo":status.can_undo, "can_redo":status.can_redo, "audit":audit,
            "ops_schema":ComponentRegistry::viewport_ops_schema()}),
        )
    }
}
