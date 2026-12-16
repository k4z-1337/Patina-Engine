//! Standalone map views have no renderer, camera input or display. A hosted
//! session cannot substitute a headless view for the one its lender displays.
use super::{Disk, MapPaths, Session, ToolResult, decimal, failure};
use crate::embed::{LentFiles, ViewEdit};
use engine_scene::{
    ComponentRegistry,
    tier::Tier,
    viewport::{MAX_OPS, ViewError, ViewportOp},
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
    pub(super) fn viewport(
        &mut self,
        args: Value,
        files: Option<&mut dyn LentFiles>,
    ) -> ToolResult {
        // A bare pump cannot substitute the session's detached history for a display.
        let unavailable = || {
            failure(
                "viewport_unavailable",
                "The host does not lend its viewport.",
                "viewport",
                "Use Studio or a standalone session for projection commands.",
            )
        };
        match (&self.disk, files.as_ref()) {
            (Disk::Baseline { .. }, None) => {}
            (Disk::Lent { lent: false, .. }, Some(host))
                if host.shared_map().is_some_and(|key| {
                    // Studio can retain a linked filename while hosting the resolved map.
                    key == self.scene_path()
                        || MapPaths::check(&self.root, std::path::Path::new(&key))
                            .is_ok_and(|held| held.path == self.path)
                }) => {}
            _ => return Err(unavailable()),
        }
        let parsed = parse(args)?;
        if parsed.as_ref().is_some_and(|e| !e.dry_run) {
            self.require_writer()?;
            self.check_lease(false)?;
        }
        let history = files.as_ref().map_or(&self.history, |host| host.history());
        let revision = history.revision();
        let origin = history.origin();
        let request = if let Some(edit) = &parsed {
            if !edit.dry_run && history.has_live_gesture() {
                return Err(failure(
                    "document_busy",
                    "A map gesture is active.",
                    "viewport",
                    "Finish the gesture and read the view again.",
                ));
            }
            self.require_revision_in(history, &edit.expected_revision)?;
            Some(ViewEdit {
                ops: &edit.ops,
                expected_revision: decimal(&edit.expected_view_revision, "expected_view_revision")?,
                actor: &self.actor,
                dry_run: edit.dry_run,
            })
        } else {
            None
        };
        let before = request.as_ref().map(|edit| edit.expected_revision);
        let (viewport, status, center, display) = match (&mut self.disk, files) {
            (Disk::Baseline { viewport, .. }, None) => {
                let center = Vec2::ZERO;
                let status = match request {
                    None => viewport.status(center),
                    Some(edit) => {
                        viewport.execute(edit.request(center), &self.registry, &self.prefabs)
                    }
                }
                .map_err(refusal)?;
                (&**viewport, status, center, Value::Null)
            }
            (Disk::Lent { lent: false, .. }, Some(host)) => {
                let view = host.viewport(request).map_err(refusal)?;
                let display = json!({
                    "center_world":(view.status.center_world + view.shake).to_array(),
                    "shake":view.shake.to_array(), "zoom":view.zoom, "scale":view.scale,
                    "playing":view.playing,
                });
                (view.history, view.status, view.logical_center, display)
            }
            _ => return Err(unavailable()),
        };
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
        if before.is_some_and(|r| r != status.revision) {
            self.record_at(revision, "viewport", "Viewport projection", Tier::Write);
            if let Some(action) = self.audit.back_mut() {
                action["scene"] = json!(scene);
                action["view_revision"] = json!(view_revision);
            }
        }
        Ok(json!({"scene":scene, "origin":origin.to_string(),
            "revision":revision.to_string(), "view_revision":view_revision,
            "projection":status.projection, "logical_center":center.to_array(),
            "center_world":status.center_world.to_array(),"display":display,
            "can_undo":status.can_undo, "can_redo":status.can_redo, "audit":audit,
            "ops_schema":ComponentRegistry::viewport_ops_schema()}))
    }
}
