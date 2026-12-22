//! Standalone map views have no renderer, camera input or display. A hosted
//! session cannot substitute a headless view for the one its lender displays.
use super::{Disk, Session, ToolResult, decimal, failure};
use crate::embed::{
    Capture3dCall, LentFiles, LentLayers, LivePlayStep, MAX_GAME_FRAME_METADATA_BYTES,
    MAX_GAME_FRAME_PNG_BYTES, MAX_PLAY_STEP_TICKS, TabReturn, ViewEdit, capture_3d_unavailable,
    studio_play_step_unavailable,
};
use crate::renderer3d::{
    Capture3dRaw, DARK_CLEAR_RGBA8, DEFAULT_CAPTURE_3D_SIZE, MAX_CAPTURE_3D_DIM,
    MIN_CAPTURE_3D_DIM, PreviewRenderer3d, PreviewSceneInputs3d, PreviewTarget3d,
    apply_ephemeral_camera_3d_patch, frame_camera_for_glb, validate_project_glb_for_capture,
};
use base64::Engine as _;
use engine_scene::{
    ComponentRegistry,
    project_path::MAX_PROJECT_PATH_BYTES,
    tier::Tier,
    viewport::{
        Camera3dFrameTarget, Camera3dPatch, Camera3dState, MAX_OPS, MAX_VIEW_LAYERS, ViewError,
        ViewStatus, ViewportOp, check_projection_space, gizmo3d::frame_camera_3d_target,
        layers::COLLISION_LAYER,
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

#[derive(Clone, Debug)]
struct Capture3dArgs {
    size: [u32; 2],
    crop: Option<[u32; 4]>,
    glb: Option<String>,
    camera_patch: Option<Camera3dPatch>,
}

fn capture_error(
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

impl Capture3dArgs {
    fn parse(args: &Value) -> Result<Self, Value> {
        let Some(top) = args.as_object() else {
            return Err(capture_error(
                "invalid_arguments",
                "arguments",
                "Expected a JSON object for viewport arguments.",
                "{\"capture_3d\": {...}} alone",
                "non-object arguments",
                "Send capture_3d alone with optional size, crop, glb and camera_3d.",
            ));
        };
        if top.len() != 1 {
            let mut keys: Vec<_> = top.keys().cloned().collect();
            keys.sort();
            return Err(capture_error(
                "invalid_arguments",
                "arguments",
                "Send capture_3d alone without other viewport fields.",
                "{\"capture_3d\": {...}} alone",
                keys.join(", "),
                "Send capture_3d alone without pick, play, ops or revision fields.",
            ));
        }
        let Some(cap) = top.get("capture_3d").and_then(Value::as_object) else {
            return Err(capture_error(
                "invalid_arguments",
                "capture_3d",
                "Expected capture_3d to be a JSON object.",
                "an object with optional size, crop, glb and camera_3d",
                top.get("capture_3d").cloned().unwrap_or(Value::Null),
                "Read tool_search or docs_search for viewport capture_3d options.",
            ));
        };
        for key in cap.keys() {
            if !matches!(key.as_str(), "size" | "crop" | "glb" | "camera_3d") {
                return Err(capture_error(
                    "invalid_arguments",
                    &format!("capture_3d.{key}"),
                    "Unknown field in viewport capture_3d object.",
                    "an object with optional size, crop, glb and camera_3d",
                    key.as_str(),
                    "Read tool_search or docs_search for viewport capture_3d options.",
                ));
            }
        }
        let size = match cap.get("size") {
            None => DEFAULT_CAPTURE_3D_SIZE,
            Some(v) => {
                let Some(arr) = v.as_array().filter(|a| a.len() == 2) else {
                    return Err(capture_error(
                        "invalid_arguments",
                        "capture_3d.size",
                        "size must be a two-integer [width, height] array.",
                        format!(
                            "[width, height] integers each in {MIN_CAPTURE_3D_DIM}..={MAX_CAPTURE_3D_DIM}"
                        ),
                        v.clone(),
                        "Pass size as [width, height] in 64..=2048 (default [640, 360]).",
                    ));
                };
                let mut out = [0_u32; 2];
                for (i, item) in arr.iter().enumerate() {
                    let Some(dim) = item
                        .as_u64()
                        .and_then(|n| u32::try_from(n).ok())
                        .filter(|&n| (MIN_CAPTURE_3D_DIM..=MAX_CAPTURE_3D_DIM).contains(&n))
                    else {
                        return Err(capture_error(
                            "invalid_arguments",
                            &format!("capture_3d.size[{i}]"),
                            "Each 3D capture dimension must be an integer in 64..=2048.",
                            format!("an integer in {MIN_CAPTURE_3D_DIM}..={MAX_CAPTURE_3D_DIM}"),
                            item.clone(),
                            "Pass size as [width, height] with each edge in 64..=2048.",
                        ));
                    };
                    out[i] = dim;
                }
                out
            }
        };
        let crop = match cap.get("crop") {
            None => None,
            Some(v) => {
                let Some(arr) = v.as_array().filter(|a| a.len() == 4) else {
                    return Err(capture_error(
                        "invalid_arguments",
                        "capture_3d.crop",
                        "crop must be a four-integer [x, y, width, height] array.",
                        format!(
                            "[x, y, width, height] non-empty rectangle inside [0, 0, {}, {}]",
                            size[0], size[1]
                        ),
                        v.clone(),
                        "Pass crop as [x, y, width, height] within capture_3d.size.",
                    ));
                };
                let mut rect = [0_u32; 4];
                for (i, item) in arr.iter().enumerate() {
                    let Some(px) = item.as_u64().and_then(|n| u32::try_from(n).ok()) else {
                        return Err(capture_error(
                            "invalid_arguments",
                            &format!("capture_3d.crop[{i}]"),
                            "Crop coordinates must be non-negative u32 integers.",
                            "a non-negative u32 integer",
                            item.clone(),
                            "Pass crop as [x, y, width, height] within capture_3d.size.",
                        ));
                    };
                    rect[i] = px;
                }
                let [x, y, w, h] = rect;
                if w == 0
                    || h == 0
                    || x.checked_add(w).is_none_or(|end| end > size[0])
                    || y.checked_add(h).is_none_or(|end| end > size[1])
                {
                    return Err(capture_error(
                        "invalid_arguments",
                        "capture_3d.crop",
                        "crop must describe a non-empty rectangle inside capture_3d.size.",
                        format!(
                            "width >= 1, height >= 1, x + width <= {} and y + height <= {}",
                            size[0], size[1]
                        ),
                        v.clone(),
                        "Keep crop width and height >= 1 and within the capture size.",
                    ));
                }
                Some(rect)
            }
        };
        let glb = match cap.get("glb") {
            None => None,
            Some(v) => {
                let Some(s) = v.as_str() else {
                    return Err(capture_error(
                        "invalid_arguments",
                        "capture_3d.glb",
                        "glb must be a project-relative .glb path string.",
                        "a non-empty string ending in .glb",
                        v.clone(),
                        "Pass a project-relative .glb path or omit glb to capture viewport_3d.",
                    ));
                };
                let trimmed = s.trim();
                if trimmed.is_empty() || trimmed.len() > MAX_PROJECT_PATH_BYTES {
                    return Err(capture_error(
                        "invalid_arguments",
                        "capture_3d.glb",
                        "glb must be a non-empty project-relative path within MAX_PROJECT_PATH_BYTES.",
                        format!("1..={MAX_PROJECT_PATH_BYTES} UTF-8 bytes"),
                        s,
                        "Pass a valid project-relative .glb path inside the project.",
                    ));
                }
                Some(trimmed.to_owned())
            }
        };
        let camera_patch = match cap.get("camera_3d") {
            None => None,
            Some(v) => {
                if !v.is_object() {
                    return Err(capture_error(
                        "invalid_arguments",
                        "capture_3d.camera_3d",
                        "camera_3d must be a Camera3dPatch object.",
                        "an object with optional focus_m, yaw_rad, pitch_rad, distance_m and frame_selection",
                        v.clone(),
                        "Follow camera_3d_schema from viewport {} or omit camera_3d.",
                    ));
                }
                let patch = serde_json::from_value::<Camera3dPatch>(v.clone()).map_err(|e| {
                    capture_error(
                        "invalid_camera_3d",
                        "capture_3d.camera_3d",
                        &format!("Invalid capture_3d.camera_3d patch: {e}"),
                        "fields matching camera_3d_schema",
                        v.clone(),
                        "Follow camera_3d_schema from viewport {} or omit camera_3d.",
                    )
                })?;
                Some(patch)
            }
        };
        Ok(Self {
            size,
            crop,
            glb,
            camera_patch,
        })
    }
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
        if args.get("capture_3d").is_some() {
            let cap = Capture3dArgs::parse(&args)?;
            return self.capture_viewport_3d(cap, files);
        }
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
        // A lent map's space is judged here as `call_with` judges a standalone one's: before the
        // point is read, so both doors refuse a pick on a 3D map alike.
        if args.get("pick").is_some()
            && let Some(host) = files.as_mut()
        {
            let view = host.viewport(None).map_err(refusal)?;
            view.document.require_2d().map_err(super::scene_error)?;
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
                            let space = self.doc.space().map_err(super::scene_error)?;
                            check_projection_space(edit.ops, space).map_err(refusal)?;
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
                    // Only this request's own answer about Play is reported with it.
                    host.take_play_start();
                    let view = match host.viewport(request) {
                        Ok(view) => view,
                        Err(err) => {
                            return Err(match host.take_play_start() {
                                Some(Err(refused)) => refused,
                                _ => refusal(err),
                            });
                        }
                    };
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
        let mut warnings = None;
        if let Some(host) = files {
            warnings = host.take_play_start().and_then(Result::ok);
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
        if let Some(warnings) = warnings {
            result["warnings"] = json!(warnings);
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

    fn capture_viewport_3d(
        &mut self,
        cap: Capture3dArgs,
        mut files: Option<&mut dyn LentFiles>,
    ) -> ToolResult {
        let history = files.as_ref().map_or(&self.history, |host| host.history());
        let revision = history.revision();
        let origin = history.origin();
        let scene = self.scene_path();
        let holds_display = files
            .as_ref()
            .is_some_and(|host| self.holds_display_map(*host));

        let (raw, used_cam, renderer_3d_settings, view_rev): (
            Capture3dRaw,
            Camera3dState,
            engine_scene::viewport::Renderer3dState,
            u64,
        ) = match (&mut self.disk, &mut files) {
            (Disk::Baseline { viewport, .. }, None) => {
                let projection = self.doc.game_projection().map_err(super::scene_error)?;
                viewport.follow_game_projection(projection);
                let status = viewport.status(Vec2::ZERO).map_err(refusal)?;
                let used_cam = if let Some(rel_path) = cap.glb.as_deref() {
                    let report =
                        validate_project_glb_for_capture(&self.root, rel_path).map_err(|f| {
                            capture_error(
                                f.code,
                                &f.path,
                                &f.message,
                                f.expected.as_ref(),
                                f.got.as_ref(),
                                f.hint,
                            )
                        })?;
                    let base_cam = frame_camera_for_glb(&report);
                    if let Some(patch) = cap.camera_patch {
                        let frame_target = (patch.frame_selection == Some(true)).then(|| {
                            report.scene_bounds.as_ref().map_or(
                                Camera3dFrameTarget::DefaultPose,
                                |b| Camera3dFrameTarget::Sphere {
                                    center_m: [
                                        f64::from(b.center_m[0]),
                                        f64::from(b.center_m[1]),
                                        f64::from(b.center_m[2]),
                                    ],
                                    radius_m: glam::DVec3::new(
                                        f64::from(b.size_m[0]) * 0.5,
                                        f64::from(b.size_m[1]) * 0.5,
                                        f64::from(b.size_m[2]) * 0.5,
                                    )
                                    .length()
                                    .max(0.4),
                                },
                            )
                        });
                        apply_ephemeral_camera_3d_patch(base_cam, patch, frame_target)?
                    } else {
                        base_cam
                    }
                } else if let Some(patch) = cap.camera_patch {
                    let frame_target = (patch.frame_selection == Some(true)).then(|| {
                        frame_camera_3d_target(&self.doc, &self.registry, &self.prefabs, &[])
                    });
                    apply_ephemeral_camera_3d_patch(status.camera_3d, patch, frame_target)?
                } else {
                    status.camera_3d
                };

                let root = self.root.clone();
                let doc = &self.doc;
                let registry = &self.registry;
                let prefabs = &self.prefabs;
                let settings = status.renderer_3d;
                let size = cap.size;
                let crop = cap.crop;
                let glb_ref = cap.glb.as_deref();
                let raw = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut preview = PreviewRenderer3d::open_offscreen(size[0], size[1])
                        .map_err(|reason| capture_3d_unavailable(&reason))?;
                    let target = match glb_ref {
                        Some(rel_path) => PreviewTarget3d::GlbInspector { rel_path },
                        None => PreviewTarget3d::ViewportStage {
                            doc,
                            registry,
                            prefabs,
                            selected: &[],
                        },
                    };
                    let inputs = PreviewSceneInputs3d {
                        project_root: &root,
                        settings: &settings,
                        lens: used_cam.into(),
                        clear_rgba8: DARK_CLEAR_RGBA8,
                        target,
                    };
                    preview.capture_scene_png(&inputs, size, crop).map_err(|f| {
                        capture_error(f.code, f.path, &f.message, f.expected, f.got, f.hint)
                    })
                }))
                .unwrap_or_else(|_| {
                    Err(capture_error(
                        "capture_3d_failed",
                        "capture_3d",
                        "Offscreen 3D renderer stopped during capture.",
                        "a valid 3D screenshot PNG",
                        "renderer panic during standalone capture_3d",
                        "Check graphics driver availability and retry viewport capture_3d.",
                    ))
                })?;
                (raw, used_cam, status.renderer_3d, status.revision)
            }
            (Disk::Lent { lent: false, .. }, Some(host)) if holds_display => {
                let (view_rev, settings) = {
                    let view = host.viewport(None).map_err(refusal)?;
                    (view.status.revision, view.status.renderer_3d)
                };
                let (raw, used_cam) = host.capture_3d(Capture3dCall {
                    size: cap.size,
                    crop: cap.crop,
                    glb: cap.glb.as_deref(),
                    camera_patch: cap.camera_patch,
                })?;
                (raw, used_cam, settings, view_rev)
            }
            _ => return Err(capture_3d_unavailable("no shared display")),
        };

        let png_bytes = u64::try_from(raw.png.len()).unwrap_or(u64::MAX);
        if png_bytes > MAX_GAME_FRAME_PNG_BYTES {
            return Err(capture_error(
                "capture_3d_too_large",
                "capture_3d.image",
                "Captured 3D PNG exceeds the 1 MiB MCP image limit.",
                format!("at most {MAX_GAME_FRAME_PNG_BYTES} PNG bytes before base64"),
                png_bytes,
                "Request a smaller capture_3d.size or a narrower capture_3d.crop.",
            ));
        }

        let pose = used_cam.pose();
        let mut data = json!({
            "scene": scene,
            "origin": origin.to_string(),
            "revision": revision.to_string(),
            "view_revision": view_rev.to_string(),
            "surface": if cap.glb.is_some() { "glb_inspector" } else { "viewport_3d" },
            "glb": cap.glb,
            "size": raw.size,
            "crop": raw.crop,
            "width": raw.crop[2],
            "height": raw.crop[3],
            "backend": raw.backend,
            "adapter": raw.adapter,
            "sha256": raw.sha256,
            "pose_3d": {
                "position_m": pose.position_m,
                "rotation_xyzw": pose.rotation_xyzw,
                "focus_m": used_cam.focus_m,
                "yaw_rad": used_cam.yaw_rad,
                "pitch_rad": used_cam.pitch_rad,
                "distance_m": used_cam.distance_m,
            },
            "renderer_3d": renderer_3d_settings,
            "renderer_3d_status": raw.status.wire(),
        });

        let meta_bytes = u64::try_from(data.to_string().len()).unwrap_or(u64::MAX);
        if meta_bytes > MAX_GAME_FRAME_METADATA_BYTES {
            return Err(capture_error(
                "capture_3d_too_large",
                "capture_3d",
                "Captured 3D metadata exceeds the 64 KiB MCP metadata limit.",
                format!("at most {MAX_GAME_FRAME_METADATA_BYTES} UTF-8 bytes"),
                meta_bytes,
                "Shorten scene/glb paths and retry.",
            ));
        }

        data["image"] = json!({
            "type": "image",
            "mimeType": "image/png",
            "data": base64::engine::general_purpose::STANDARD.encode(&raw.png),
        });
        Ok(data)
    }
}
