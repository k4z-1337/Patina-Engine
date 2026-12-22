//! Standalone map views have no renderer, camera input or display. A hosted
//! session cannot substitute a headless view for the one its lender displays.
use super::{Disk, Session, ToolResult, decimal, failure};
use crate::embed::{
    LentFiles, LentLayers, LivePlayStep, MAX_PLAY_STEP_TICKS, TabReturn, ViewEdit,
    studio_play_step_unavailable,
};
use engine_scene::{
    ComponentRegistry,
    tier::Tier,
    viewport::{
        MAX_OPS, MAX_VIEW_LAYERS, ViewError, ViewStatus, ViewportOp, layers::COLLISION_LAYER,
    },
};
use glam::{DVec2, IVec2, Vec2};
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
    let invalid = |got: String| {
        refusal(ViewError {
            code: "invalid_arguments",
            path: "arguments",
            expected: "{} or a complete viewport edit object".into(),
            got,
            hint: "Read viewport with {} and follow the published ops_schema.",
        })
    };
    // In-process callers can bypass the JSON-RPC object check. A positional
    // edit would also bypass the batch bound below.
    let Some(fields) = args.as_object() else {
        return Err(invalid("non-object arguments".into()));
    };
    if fields.is_empty() {
        return Ok(None);
    }
    // Reject oversized arrays before allocating a second, typed collection.
    if let Some(ops) = fields.get("ops").and_then(Value::as_array)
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
    serde_json::from_value(args)
        .map(Some)
        .map_err(|e| invalid(e.to_string()))
}

#[test]
fn direct_viewport_edit_requires_named_arguments() {
    let positional = json!(["0", "1", false, [{"op":"viewport.undo"}]]);
    assert!(matches!(parse(positional), Err(e) if e["code"] == "invalid_arguments"));
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pick {
    pick: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
struct PlayStepArgs {
    ticks: u32,
    movement: [f32; 2],
    interact: bool,
    expected_tick: Option<u64>,
    dry_run: bool,
}

fn play_error(
    code: &str,
    path: &str,
    message: &str,
    expected: impl Into<Value>,
    got: impl Into<Value>,
    hint: &str,
) -> Value {
    let mut err = failure(code, message, path, hint);
    err["expected"] = expected.into();
    err["got"] = got.into();
    err["mutated"] = json!(false);
    err
}

impl PlayStepArgs {
    fn parse(args: &Value) -> Result<Self, Value> {
        let Some(top) = args.as_object() else {
            return Err(play_error(
                "invalid_arguments",
                "arguments",
                "Expected a JSON object for viewport arguments.",
                "{\"play\": {...}} alone",
                "non-object arguments",
                "Send play alone with its options without pick, ops or revision fields.",
            ));
        };
        if top.len() != 1 {
            let mut keys: Vec<_> = top.keys().cloned().collect();
            keys.sort();
            return Err(play_error(
                "invalid_arguments",
                "arguments",
                "Send play alone without other viewport fields.",
                "{\"play\": {...}} alone",
                keys.join(", "),
                "Send play alone with its options without pick, ops or revision fields.",
            ));
        }
        let Some(play) = top.get("play").and_then(Value::as_object) else {
            return Err(play_error(
                "invalid_arguments",
                "play",
                "Expected play to be an object.",
                "an object with optional ticks, movement, interact, expected_tick and dry_run",
                top.get("play").cloned().unwrap_or(Value::Null),
                "Read tool_search or docs_search for viewport play options.",
            ));
        };
        for key in play.keys() {
            if !matches!(
                key.as_str(),
                "ticks" | "movement" | "interact" | "expected_tick" | "dry_run"
            ) {
                return Err(play_error(
                    "invalid_arguments",
                    &format!("play.{key}"),
                    "Unknown field in viewport play object.",
                    "an object with optional ticks, movement, interact, expected_tick and dry_run",
                    key.as_str(),
                    "Read tool_search or docs_search for viewport play options.",
                ));
            }
        }
        let ticks = match play.get("ticks") {
            None => 1,
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| (1..=MAX_PLAY_STEP_TICKS).contains(&n))
                .ok_or_else(|| {
                    play_error(
                        "invalid_arguments",
                        "play.ticks",
                        "ticks must be an integer from 1 to 600.",
                        format!("an integer in 1..={MAX_PLAY_STEP_TICKS}"),
                        v.clone(),
                        "Step 1 to 600 fixed 20 Hz ticks per call.",
                    )
                })?,
        };
        let movement = match play.get("movement") {
            None => [0.0, 0.0],
            Some(v) => {
                let Some(items) = v.as_array().filter(|a| a.len() == 2) else {
                    return Err(play_error(
                        "invalid_arguments",
                        "play.movement",
                        "movement must be a two-number [x, y] array.",
                        "an array of two finite numbers in -1.0..=1.0",
                        v.clone(),
                        "Send movement as [x, y] with each axis in -1.0..=1.0.",
                    ));
                };
                let mut out = [0.0_f32; 2];
                for (idx, item) in items.iter().enumerate() {
                    let Some(num) = item
                        .as_f64()
                        .filter(|n| n.is_finite() && (-1.0..=1.0).contains(n))
                    else {
                        return Err(play_error(
                            "invalid_arguments",
                            &format!("play.movement[{idx}]"),
                            "Each movement axis must be a finite number in -1.0..=1.0.",
                            "a finite number in -1.0..=1.0",
                            item.clone(),
                            "Send movement as [x, y] with each axis in -1.0..=1.0.",
                        ));
                    };
                    // Bound proven: finite f64 in -1.0..=1.0 rounds to finite f32 in -1.0..=1.0.
                    #[allow(clippy::cast_possible_truncation)]
                    let axis = num as f32;
                    out[idx] = if axis == 0.0 { 0.0 } else { axis };
                }
                out
            }
        };
        let bool_field = |name: &str| -> Result<bool, Value> {
            match play.get(name) {
                None => Ok(false),
                Some(v) => v.as_bool().ok_or_else(|| {
                    play_error(
                        "invalid_arguments",
                        &format!("play.{name}"),
                        &format!("{name} must be a boolean."),
                        "a boolean",
                        v.clone(),
                        "Pass true or false, or omit the field.",
                    )
                }),
            }
        };
        let interact = bool_field("interact")?;
        let dry_run = bool_field("dry_run")?;
        let expected_tick = match play.get("expected_tick") {
            None => None,
            Some(v) => {
                let s = v.as_str().ok_or_else(|| {
                    play_error(
                        "invalid_id",
                        "play.expected_tick",
                        "expected_tick must be a canonical unsigned decimal u64 string.",
                        "a canonical unsigned decimal u64 string",
                        v.clone(),
                        "Use the decimal tick string from display.studio.play.tick or game_frame.",
                    )
                })?;
                let parsed = s
                    .parse::<u64>()
                    .ok()
                    .filter(|n| n.to_string() == s)
                    .ok_or_else(|| {
                        play_error(
                            "invalid_id",
                            "play.expected_tick",
                            "expected_tick must be a canonical unsigned decimal u64 string.",
                            "a canonical unsigned decimal u64 string",
                            s,
                            "Use the decimal tick string from display.studio.play.tick or game_frame.",
                        )
                    })?;
                Some(parsed)
            }
        };
        Ok(Self {
            ticks,
            movement,
            interact,
            expected_tick,
            dry_run,
        })
    }
}

fn pick_error(got: impl ToString) -> Value {
    refusal(ViewError {
        code: "invalid_view_pick",
        path: "pick",
        expected: "two finite projected world pixels within the map's signed cell range".into(),
        got: got.to_string(),
        hint: "Send pick alone with [u,v]. Add the pixel offset from display centre divided by scale to display.center_world.",
    })
}

fn pick_cells(
    doc: &engine_scene::SceneDocument,
    projection: engine_core::GridProjection,
    game_projection: engine_core::GridProjection,
    point: Vec2,
) -> Result<Value, Value> {
    let logical = projection
        .logical_center(point)
        .map_err(|e| pick_error(e.got))?;
    let cell = |offset: [i32; 2], size: u32| -> Result<IVec2, Value> {
        let q = ((logical.as_dvec2() - IVec2::from(offset).as_dvec2()) / f64::from(size)).floor();
        if !q.cmpge(DVec2::splat(f64::from(i32::MIN))).all()
            || !q.cmple(DVec2::splat(f64::from(i32::MAX))).all()
        {
            return Err(pick_error(q));
        }
        Ok(q.as_ivec2())
    };
    let tile = cell([0, 0], doc.tile_size)?;
    let mut layers = Vec::new();
    for layer in &doc.tile_layers {
        let at = cell(
            layer.px_offset,
            engine_scene::starter::layer_cell_size(game_projection, layer, doc.tile_size),
        )?;
        layers.push(json!({"layer":layer.name,"cell":at.to_array(),"tile":layer.get_tile(at)}));
    }
    Ok(
        json!({"view":point.to_array(),"logical":logical.to_array(),"cell":tile.to_array(),
        "layers":layers}),
    )
}

/// `viewport`'s `layers`: each tile layer in scene order with its index, eye and lock as the
/// view holds them (`flags`; null in a standalone session, which has no Studio view), and
/// whether `hidden_layers` and `locked_layers` can name it. A layer at or past
/// [`MAX_VIEW_LAYERS`] is listed, never dropped, with null flags. The Collision layer's eye is
/// `collision` (`"eye":"collision"`), so its `hidden` is the overlay switched off. A later
/// layer with an earlier one's name has `same_as` that layer's index and shows its flags: it
/// is not addressable, because every door resolves the name to the first.
fn layer_rows(doc: &engine_scene::SceneDocument, flags: Option<LentLayers>) -> Value {
    let rows: Vec<Value> = doc
        .tile_layers
        .iter()
        .enumerate()
        .map(|(position, layer)| {
            let own = u32::try_from(position)
                .ok()
                .filter(|&i| i < MAX_VIEW_LAYERS);
            // A later layer sharing a name shows, and is drawn and edited by, the first's flags.
            let index = engine_scene::viewport::layers::view_index(doc, position);
            let collision = layer.name == COLLISION_LAYER;
            let (hidden, locked) = match (flags, index) {
                (Some(flags), Some(i)) => (
                    json!(if collision {
                        !flags.collision
                    } else {
                        flags.hidden.contains(i)
                    }),
                    json!(flags.locked.contains(i)),
                ),
                _ => (Value::Null, Value::Null),
            };
            let mut row = json!({
                // Lossless on every pointer width up to 64 bits; null past u64.
                "index": u64::try_from(position).ok(), "name": layer.name,
                "hidden": hidden, "locked": locked,
                "addressable": own.is_some() && own == index,
            });
            if collision {
                row["eye"] = json!("collision");
            }
            if let Some(first) = index.filter(|&first| Some(first) != own) {
                row["same_as"] = json!(first);
            }
            row
        })
        .collect();
    Value::Array(rows)
}

/// The eyes and locks a reply shows: the (proposed) Studio controls of the active tab, else the
/// host's own record of a parked map's.
fn shown_layers(status: &ViewStatus, lent: Option<LentLayers>) -> Option<LentLayers> {
    status
        .studio_controls
        .map(|c| LentLayers {
            hidden: c.hidden_layers,
            locked: c.locked_layers,
            collision: c.collision,
        })
        .or(lent)
}

impl Session {
    pub(super) fn viewport(
        &mut self,
        args: Value,
        mut files: Option<&mut dyn LentFiles>,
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
        let play = if args.get("play").is_some() {
            Some(PlayStepArgs::parse(&args)?)
        } else {
            None
        };
        match (&self.disk, files.as_ref()) {
            (Disk::Baseline { .. }, None) if play.is_some() => {
                return Err(studio_play_step_unavailable("standalone"));
            }
            (Disk::Baseline { .. }, None) => {}
            (_, Some(host)) if self.holds_display_map(*host) => {}
            _ if play.is_some() => {
                return Err(studio_play_step_unavailable("no shared display"));
            }
            _ => return Err(unavailable()),
        }
        let (parsed, pick) = if play.is_some() {
            (None, None)
        } else if args.get("pick").is_some() {
            let input: Pick = serde_json::from_value(args).map_err(pick_error)?;
            let point = Vec2::from(input.pick);
            if !point.is_finite() {
                return Err(pick_error(point));
            }
            (None, Some(point))
        } else {
            (parse(args)?, None)
        };
        if let Some(play) = &play
            && !play.dry_run
        {
            if !self.grant.write {
                return Err(play_error(
                    "permission_denied",
                    "session",
                    "Stepping live Studio Play requires write and execute permission.",
                    "writer with execute permission",
                    "read-only",
                    "Preview with dry_run:true or connect with --write --execute.",
                ));
            }
            if !self.executable() {
                return Err(play_error(
                    "permission_denied",
                    "play",
                    "Stepping live Studio Play requires execute permission.",
                    "writer with execute permission",
                    "no execute grant",
                    "Preview with dry_run:true or connect with --write --execute.",
                ));
            }
            self.check_lease(false).map_err(|mut err| {
                err["mutated"] = json!(false);
                err
            })?;
        }
        if parsed.as_ref().is_some_and(|e| !e.dry_run) {
            self.require_writer()?;
            self.check_lease(false)?;
        }
        if let Some(play) = &play
            && !play.dry_run
            && files
                .as_ref()
                .is_some_and(|host| host.history().has_live_gesture())
        {
            return Err(play_error(
                "document_busy",
                "play",
                "A map gesture is active.",
                "no live map gesture",
                "active gesture",
                "Finish the gesture in Studio and retry.",
            ));
        }
        let mut play_receipt = None;
        if let Some(play) = play {
            let Some(host) = files.as_mut() else {
                return Err(studio_play_step_unavailable("standalone"));
            };
            play_receipt = Some(host.step_play(LivePlayStep {
                ticks: play.ticks,
                movement: play.movement,
                interact: play.interact,
                expected_tick: play.expected_tick,
                dry_run: play.dry_run,
                actor: &self.actor,
            })?);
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
                allow_execution: self.executable(),
                ops: &edit.ops,
                expected_revision: decimal(&edit.expected_view_revision, "expected_view_revision")?,
                actor: &self.actor,
                dry_run: edit.dry_run,
            })
        } else {
            None
        };
        let before = request.as_ref().map(|edit| edit.expected_revision);
        let mut hit = Value::Null;
        let (viewport, status, center, mut display, game_projection, tile_size, layers, tab_return) =
            match (&mut self.disk, &mut files) {
                (Disk::Baseline { viewport, .. }, None) => {
                    let projection = self.doc.game_projection().map_err(super::scene_error)?;
                    viewport.follow_game_projection(projection);
                    let center = Vec2::ZERO;
                    let status = match request {
                        None => viewport.status(center),
                        Some(edit) => {
                            let needs_frame = edit.ops.iter().any(|op| {
                                matches!(
                                    op,
                                    ViewportOp::SetCamera3d { camera }
                                        if camera.frame_selection == Some(true)
                                )
                            });
                            let camera_ctx = engine_scene::viewport::Camera3dHostContext {
                                frame_target: needs_frame.then(|| {
                                    engine_scene::viewport::gizmo3d::frame_camera_3d_target(
                                        &self.doc,
                                        &self.registry,
                                        &self.prefabs,
                                        &[],
                                    )
                                }),
                                gesture: None,
                            };
                            viewport.execute_with_camera(
                                edit.request(center),
                                &self.registry,
                                &self.prefabs,
                                camera_ctx,
                            )
                        }
                    }
                    .map_err(refusal)?;
                    if let Some(point) = pick {
                        hit = pick_cells(&self.doc, status.projection, projection, point)?;
                        hit["entity"] = json!(
                            engine_sprite::project::pick_entity_at(
                                &self.doc,
                                &self.registry,
                                &self.prefabs,
                                Some(&self.root),
                                status.projection,
                                point,
                            )
                            .map(|id| id.0.to_string())
                        );
                    }
                    (
                        &**viewport,
                        status,
                        center,
                        Value::Null,
                        projection,
                        self.doc.tile_size,
                        layer_rows(&self.doc, shown_layers(&status, None)),
                        None,
                    )
                }
                (Disk::Lent { lent: false, .. }, Some(host)) => {
                    if let Some(point) = pick {
                        // Refresh a pristine view after a scene command in the same pump.
                        // The hosted map lives in Studio between lends.
                        let view = host.viewport(None).map_err(refusal)?;
                        hit = pick_cells(
                            view.document,
                            view.status.projection,
                            view.game_projection,
                            point,
                        )?;
                        hit["entity"] = json!(
                            host.pick_entity(point)
                                .map_err(refusal)?
                                .map(|id| id.0.to_string())
                        );
                    }
                    let stats = host.studio_stats();
                    let view = host.viewport(request).map_err(refusal)?;
                    let display = json!({
                        "center_world":view.display_center.to_array(),
                        "shake":view.shake.to_array(), "zoom":view.zoom, "scale":view.scale,
                        "playing":view.playing,
                        "stats":stats,
                    });
                    let layers = layer_rows(view.document, shown_layers(&view.status, view.layers));
                    (
                        view.history,
                        view.status,
                        view.logical_center,
                        display,
                        view.game_projection,
                        view.document.tile_size,
                        layers,
                        view.tab_return,
                    )
                }
                _ => return Err(unavailable()),
            };
        let tier = viewport.last_tier();
        let audit: Vec<_> = viewport
            .audit()
            .map(|c| {
                json!({
                    "entry":c.entry.to_string(),"view_revision":c.revision.to_string(),
                    "actor":c.actor.as_deref(),"change":c.kind.as_str()
                })
            })
            .collect();
        // The view borrow ends at the audit. Read live controls after a commit
        // while keeping the measurements and layout from the last present.
        // A preview only changes the proposed status.
        if let Some(host) = files {
            display["studio"] = host.studio_interface().unwrap_or(Value::Null);
            display["first_steps"] = host.studio_first_steps().unwrap_or(Value::Null);
        }
        let scene = self.scene_path();
        let view_revision = status.revision.to_string();
        if before.is_some_and(|r| r != status.revision) {
            let label = match parsed.as_ref().map(|edit| edit.ops.as_slice()) {
                Some([ViewportOp::Undo {}]) => "Undo viewport change",
                Some([ViewportOp::Redo {}]) => "Redo viewport change",
                Some(ops)
                    if ops
                        .iter()
                        .all(|op| matches!(op, ViewportOp::SetDiagnostics { .. })) =>
                {
                    "Viewport diagnostics"
                }
                Some(ops)
                    if ops
                        .iter()
                        .all(|op| matches!(op, ViewportOp::SetProjection { .. })) =>
                {
                    "Viewport projection"
                }
                Some(ops)
                    if ops
                        .iter()
                        .all(|op| matches!(op, ViewportOp::SetCamera3d { .. })) =>
                {
                    "3D viewport camera"
                }
                Some(ops)
                    if ops
                        .iter()
                        .all(|op| matches!(op, ViewportOp::SetRenderer3d { .. })) =>
                {
                    "3D renderer settings"
                }
                Some([ViewportOp::Studio { controls }]) if controls.playing.is_some() => {
                    "Studio Play state"
                }
                Some([ViewportOp::Studio { controls }]) if controls.comment_paused.is_some() => {
                    "Studio comment pause"
                }
                Some([ViewportOp::Studio { controls }]) if controls.active_tab.is_some() => {
                    "Studio map tab"
                }
                Some([ViewportOp::Studio { controls }]) if controls.layers_only() => {
                    "Studio layers"
                }
                Some([ViewportOp::Studio { .. }]) => "Studio workspace",
                _ => "Viewport settings",
            };
            self.record_at(revision, "viewport", label, tier);
            if let Some(action) = self.audit.back_mut() {
                action["scene"] = json!(scene);
                action["view_revision"] = json!(view_revision);
            }
        }
        if let Some(receipt) = &play_receipt
            && receipt["dry_run"] == false
        {
            self.record_at(revision, "viewport", "Studio Play step", Tier::Execute);
            if let Some(action) = self.audit.back_mut() {
                action["scene"] = json!(scene);
                action["view_revision"] = json!(view_revision);
                action["tick_before"] = receipt["tick_before"].clone();
                action["tick_after"] = receipt["tick_after"].clone();
            }
        }
        let mut result = json!({"scene":scene, "origin":origin.to_string(),
            "revision":revision.to_string(), "view_revision":view_revision,
            "game_projection":game_projection, "tile_size":tile_size,
            "logical_axes_in_view":status.projection.matrix().to_cols_array_2d(),
            "projection":status.projection, "logical_center":center.to_array(),
            "diagnostics_mode":status.diagnostics_mode,
            "camera_3d":status.camera_3d,
            "camera_3d_schema":ComponentRegistry::camera_3d_schema(),
            "renderer_3d":status.renderer_3d,
            "renderer_3d_schema":ComponentRegistry::renderer_3d_schema(),
            "studio_controls":status.studio_controls,
            "studio_controls_schema":ComponentRegistry::studio_controls_schema(),
            "layers":layers, "max_view_layers":MAX_VIEW_LAYERS,
            "center_world":status.center_world.to_array(),"display":display,
            "can_undo":status.can_undo, "can_redo":status.can_redo, "audit":audit,
            "ops_schema":ComponentRegistry::current_viewport_ops_schema()});
        if pick.is_some() {
            result["pick"] = hit;
        }
        if let Some(receipt) = play_receipt {
            result["play"] = receipt;
        }
        if let Some(tab_return) = tab_return {
            let is_dry_run = parsed.as_ref().is_some_and(|e| e.dry_run);
            match tab_return {
                TabReturn::Restored => {
                    result["tab_restored"] = json!(true);
                    if is_dry_run {
                        result["hint"] = json!(
                            "The previous Studio tab is still open; this view entry would undo and restore that tab."
                        );
                    }
                }
                TabReturn::Closed => {
                    result["tab_restored"] = json!(false);
                    result["tab_return_reason"] = json!("previous_tab_closed");
                    result["hint"] = json!(if is_dry_run {
                        "The previous Studio tab was closed; this view entry would undo without changing tabs."
                    } else {
                        "The previous Studio tab was closed; this view entry was undone without changing tabs."
                    });
                }
                TabReturn::Missing => {
                    result["tab_restored"] = json!(false);
                    result["tab_return_reason"] = json!("no_previous_tab");
                    result["hint"] = json!(if is_dry_run {
                        "No previous Studio tab was recorded for this view entry; it would undo without changing tabs."
                    } else {
                        "No previous Studio tab was recorded for this view entry; it was undone without changing tabs."
                    });
                }
            }
        }
        Ok(result)
    }
}
