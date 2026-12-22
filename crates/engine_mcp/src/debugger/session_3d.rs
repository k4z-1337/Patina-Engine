//! `debug_session` on a 3D map: the game Studio Play runs ([`Play3dRun`]), stepped, scrubbed,
//! read and drawn on its own. It keeps no journal, because debug pins are for 2D maps.
use super::{DebugContext, SessionArgs, StepCondition, debug_err, progress, session_id};
use crate::{
    embed::{MAX_GAME_FRAME_PNG_BYTES, capture_3d_unavailable, play_3d_refused, play_3d_reply},
    renderer3d::{GameScene3d, PreviewRenderer3d},
    schema,
    session::{ToolResult, decimal},
};
use engine_core::Transform;
use engine_scene::{
    ComponentRegistry, Play3dRun, PrefabRegistry, PreviewSession, SCENE_HZ_3D, SceneEntityId,
    SceneSdkError, document::Space,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The size of a capture: the frame `game_frame` reads.
const CAPTURE_PX: [u32; 2] = crate::embed::GAME_FRAME_SIZE;

pub(super) struct Session3d {
    pub(super) session_id: String,
    preview: PreviewSession,
    run: Play3dRun,
    registry: ComponentRegistry,
    prefabs: PrefabRegistry,
    frozen: bool,
    /// The digest at each tick reached, tick 0 first.
    digests: Vec<String>,
    /// Opened by the first capture.
    renderer: Option<Box<PreviewRenderer3d>>,
}

/// What `step_until` waits for.
enum Until {
    Tick(u64),
    Change {
        entity: SceneEntityId,
        component: String,
        field: String,
        from: Option<Value>,
    },
}

fn invalid(path: &str, expected: impl Into<Value>, got: impl Into<Value>, hint: &str) -> Value {
    let (expected, got) = (expected.into(), got.into());
    let message = format!("{path} must be {}.", plain(&expected));
    let mut error = debug_err("invalid_arguments", message, path, hint);
    error["expected"] = expected;
    error["got"] = got;
    error
}

fn plain(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

/// Something only a 2D map has, refused before a tick runs.
fn for_2d(path: &str, expected: &str, got: impl Into<Value>, hint: &str) -> Value {
    let message = "Nothing in a 3D map answers to this.";
    let mut error = debug_err("space_unsupported", message, path, hint);
    error["expected"] = json!(expected);
    error["got"] = got.into();
    error["mutated"] = json!(false);
    error
}

fn unknown_entity(path: &str, id: SceneEntityId) -> Value {
    let message = format!("entity {} is not in the debug session", id.0);
    let hint = "Use an entity debug_session inspect lists.";
    let mut error = debug_err("unknown_entity", message, path, hint);
    error["expected"] = json!("an entity in the debug session");
    error["got"] = json!(id.0.to_string());
    error
}

/// The number of ticks a call may run, within `most` and what the session still records.
fn bounded(path: &str, asked: u64, most: u64, tick: u64) -> Result<u64, Value> {
    let left = recordable().saturating_sub(tick);
    if left == 0 {
        let hint = "Scrub back, or start a new session.";
        return Err(invalid(path, "0: this session is full", asked, hint));
    }
    let most = most.min(left);
    if (1..=most).contains(&asked) {
        return Ok(asked);
    }
    let hint = "Run fewer ticks per call. A session records 18000.";
    Err(invalid(path, format!("1 to {most}"), asked, hint))
}

fn recordable() -> u64 {
    u64::try_from(super::MAX_RECORDED_TICKS).unwrap_or(u64::MAX)
}

fn no_player(a: &SessionArgs) -> Result<(), Value> {
    const HINT: &str = "Omit it. What moves in a 3D map has engine.linear_motion3d: edit the map, then start again.";
    let expected = "omitted on a 3D map";
    if let Some(movement) = a.movement
        && movement != [0.0, 0.0]
    {
        return Err(for_2d("movement", expected, json!(movement), HINT));
    }
    if let Some(speed) = a.speed {
        return Err(for_2d("speed", expected, json!(speed), HINT));
    }
    if let Some(entity) = &a.entity {
        return Err(for_2d("entity", expected, json!(entity), HINT));
    }
    Ok(())
}

impl Session3d {
    /// Starts the map as Studio Play does. A refusal leaves the session there was running.
    pub(super) fn start(ctx: &DebugContext<'_>, a: &SessionArgs) -> Result<(Self, Value), Value> {
        if let Some(hz) = a.hz
            && u64::from(hz) != SCENE_HZ_3D
        {
            let hint = "Omit hz. A 3D map runs at 60 ticks a second.";
            return Err(invalid("hz", SCENE_HZ_3D, hz, hint));
        }
        let ready = engine_scene::prepare_play_scene_3d(
            ctx.doc,
            ctx.registry,
            ctx.prefabs,
            Some(ctx.project_root),
        )
        .map_err(play_3d_refused)?;
        let (preview, run) = ready.into_run();
        let digest = run.digest(&preview).map_err(|e| undescribed(&e, 0, 0))?;
        let session = Self {
            session_id: session_id(ctx.project_root, super::now()),
            preview,
            run,
            registry: ctx.registry.clone(),
            prefabs: ctx.prefabs.clone(),
            frozen: a.frozen.unwrap_or(false),
            digests: vec![digest],
            renderer: None,
        };
        let mut reply = session.stands();
        reply["hz"] = json!(SCENE_HZ_3D);
        reply["space"] = json!("3d");
        reply["warnings"] = json!(session.run.warnings());
        reply["entity_count"] = json!(session.preview.map.scene_to_ecs.len());
        reply["scene_revision"] = json!(ctx.scene_revision.to_string());
        Ok((session, reply))
    }

    pub(super) fn call(&mut self, ctx: &DebugContext<'_>, a: &SessionArgs) -> ToolResult {
        match a.op.as_str() {
            "freeze" | "resume" => {
                self.frozen = a.op == "freeze";
                Ok(self.stands())
            }
            "step" => {
                no_player(a)?;
                let ticks = a.ticks.unwrap_or(1);
                let ticks = bounded("ticks", ticks, super::MAX_STEP_TICKS, self.run.tick())?;
                for ran in 0..ticks {
                    self.step(ran)?;
                }
                let mut reply = self.moment();
                reply["events"] = json!([]);
                Ok(reply)
            }
            "step_until" => self.step_until(a),
            "scrub" => {
                let last = self.last_tick();
                let hint = "Use a tick within 0..=max_tick.";
                let tick = a.tick.filter(|tick| *tick <= last).ok_or_else(|| {
                    let got = a.tick.map_or(json!("omitted"), |tick| json!(tick));
                    invalid("tick", format!("0 to {last}"), got, hint)
                })?;
                (self.preview, self.run) = self.replayed(tick)?;
                self.frozen = true;
                Ok(self.moment())
            }
            "inspect" => self.inspect(ctx, a),
            "capture" => self.capture(a),
            "hit" => Err(for_2d(
                "op",
                "an op other than hit on a 3D map",
                "hit",
                "A 3D map has no destructibles yet. Use step.",
            )),
            other => Err(invalid(
                "op",
                "start, freeze, resume, step, step_until, scrub, inspect, capture or stop",
                other,
                "Use one of the listed ops.",
            )),
        }
    }

    fn last_tick(&self) -> u64 {
        u64::try_from(self.digests.len().saturating_sub(1)).unwrap_or(u64::MAX)
    }

    fn digest(&self) -> Option<&String> {
        self.digests.get(usize::try_from(self.run.tick()).ok()?)
    }

    /// What every reply says of where the session stands.
    fn stands(&self) -> Value {
        json!({
            "session_id": self.session_id,
            "tick": self.run.tick(),
            "frozen": self.frozen,
            "state_digest": self.digest(),
        })
    }

    /// [`Self::stands`] with where everything is.
    fn moment(&self) -> Value {
        let mut reply = self.stands();
        reply["max_tick"] = json!(self.last_tick());
        reply["entities"] = json!(self.entities());
        reply["dynamics"] = Value::Null;
        reply
    }

    /// Runs one tick, `ran` of this call having run. Ticks recorded past this one belong to
    /// another future and go only once it has run. A failure leaves everything as it was.
    fn step(&mut self, ran: u64) -> Result<(), Value> {
        let from = self.run.tick();
        self.run
            .step(&mut self.preview)
            .map_err(|e| step_failed(e, from, ran))?;
        let digest = match self.run.digest(&self.preview) {
            Ok(digest) => digest,
            Err(e) => {
                (self.preview, self.run) = self.replayed(from)?;
                return Err(undescribed(&e, from, ran));
            }
        };
        self.digests
            .truncate(usize::try_from(self.run.tick()).unwrap_or(usize::MAX));
        self.digests.push(digest);
        Ok(())
    }

    /// The game again at `tick`, checked against the digest recorded at each tick on the way.
    fn replayed(&self, tick: u64) -> Result<(PreviewSession, Play3dRun), Value> {
        let (mut preview, mut run) = self
            .run
            .rewind(&self.registry, &self.prefabs)
            .map_err(play_3d_refused)?;
        for recorded in &self.digests {
            let digest = run
                .digest(&preview)
                .map_err(|e| undescribed(&e, run.tick(), 0))?;
            if digest != *recorded {
                let message = format!("Replay diverged at tick {}.", run.tick());
                let hint = "The session stays where it was. Start a new one, and report this map.";
                let mut error = debug_err("debug_scrub_error", message, "tick", hint);
                error["expected"] = json!(recorded);
                error["got"] = json!(digest);
                return Err(error);
            }
            if run.tick() >= tick {
                break;
            }
            let at = run.tick();
            run.step(&mut preview).map_err(|e| step_failed(e, at, 0))?;
        }
        Ok((preview, run))
    }

    fn components(&self, id: SceneEntityId) -> Option<BTreeMap<String, Value>> {
        let entity = *self.preview.map.scene_to_ecs.get(&id)?;
        let world = self.preview.world();
        let stored = self.registry.iter().filter_map(|desc| {
            let value = (desc.serialize_entity)(world, entity)?;
            Some((desc.stable_id.to_owned(), value))
        });
        Some(stored.collect())
    }

    /// Where each entity stands, by ID. One without a transform stands nowhere.
    fn entities(&self) -> Vec<Value> {
        let by_id: BTreeMap<_, _> = self.preview.map.scene_to_ecs.iter().collect();
        by_id
            .into_iter()
            .map(|(id, &entity)| {
                let at = self.preview.world().get::<&Transform>(entity).ok();
                json!({
                    "entity": id.0.to_string(),
                    "position": at.as_ref().map(|t| t.position.to_array()),
                    "rotation_xyzw": at.as_ref().map(|t| t.rotation.to_array()),
                })
            })
            .collect()
    }

    /// The condition of a `step_until`, checked against the game before a tick runs.
    fn until(&self, condition: Option<&StepCondition>) -> Result<Until, Value> {
        const KINDS: &str = "tick or field_change";
        let missing = |path: &str, expected: &str| {
            invalid(path, expected, "omitted", "Add it to the condition.")
        };
        let condition = condition.ok_or_else(|| missing("condition", "an object with a kind"))?;
        match condition.kind.as_str() {
            "tick" => condition
                .tick
                .map(Until::Tick)
                .ok_or_else(|| missing("condition.tick", "a tick to stop at")),
            "field_change" => {
                let entity = condition.entity.as_deref();
                let entity = entity.ok_or_else(|| missing("condition.entity", "an entity ID"))?;
                let entity = SceneEntityId(decimal(entity, "condition.entity")?);
                let component = condition.component.as_deref();
                let component =
                    component.ok_or_else(|| missing("condition.component", "a component ID"))?;
                let field = condition.field.as_deref();
                let field = field.ok_or_else(|| missing("condition.field", "a field name"))?;
                let stored = self
                    .components(entity)
                    .ok_or_else(|| unknown_entity("condition.entity", entity))?;
                let Some(value) = stored.get(component) else {
                    let has: Vec<_> = stored.keys().map(String::as_str).collect();
                    let expected =
                        format!("a component entity {} has: {}", entity.0, has.join(", "));
                    let hint =
                        "Watch a component the entity has. A 3D map never gains one in play.";
                    return Err(invalid("condition.component", expected, component, hint));
                };
                let known = self
                    .registry
                    .get(component)
                    .is_some_and(|desc| desc.effective_field(Space::ThreeD, field).is_some());
                if !known {
                    let expected = format!("a field {component} has in a 3D map");
                    let hint = "Read the component's fields with component_schema.";
                    return Err(invalid("condition.field", expected, field, hint));
                }
                Ok(Until::Change {
                    entity,
                    component: component.to_owned(),
                    field: field.to_owned(),
                    from: value.get(field).cloned(),
                })
            }
            kind @ ("enter_region" | "event") => Err(for_2d(
                "condition.kind",
                KINDS,
                kind,
                "Regions and events are of 2D maps. Watch engine.transform with field_change.",
            )),
            other => Err(invalid(
                "condition.kind",
                KINDS,
                other,
                "Use a kind a 3D map has.",
            )),
        }
    }

    fn reached(&self, until: &Until) -> bool {
        match until {
            Until::Tick(tick) => self.run.tick() >= *tick,
            Until::Change {
                entity,
                component,
                field,
                from,
            } => {
                let stored = self.components(*entity);
                let now = stored.as_ref().and_then(|c| c.get(component)?.get(field));
                now != from.as_ref()
            }
        }
    }

    fn step_until(&mut self, a: &SessionArgs) -> ToolResult {
        no_player(a)?;
        let until = self.until(a.condition.as_ref())?;
        let most = a.max_ticks.unwrap_or(120);
        let most = bounded("max_ticks", most, super::MAX_STEP_TICKS, self.run.tick())?;
        let (mut ran, mut matched) = (0, false);
        while ran < most && !matched {
            self.step(ran)?;
            ran += 1;
            matched = self.reached(&until);
        }
        self.frozen |= matched;
        let mut reply = self.moment();
        reply["matched"] = json!(matched);
        reply["ticks_run"] = json!(ran);
        Ok(reply)
    }

    fn inspect(&self, ctx: &DebugContext<'_>, a: &SessionArgs) -> ToolResult {
        let detail = a.entity.as_deref().map(|id| -> ToolResult {
            let id = SceneEntityId(decimal(id, "entity")?);
            let components = self
                .components(id)
                .ok_or_else(|| unknown_entity("entity", id))?;
            let angles = schema::rotations(&self.registry, Space::ThreeD, &components);
            Ok(json!({
                "entity": id.0.to_string(),
                "components": components,
                "euler_yxz_deg": angles,
            }))
        });
        let detail = detail.transpose()?;
        let mut reply = self.moment();
        reply["hz"] = json!(SCENE_HZ_3D);
        reply["space"] = json!("3d");
        reply["warnings"] = json!(self.run.warnings());
        reply["entity_detail"] = json!(detail);
        reply["dynamics_issues"] = json!([]);
        reply["destruction"] = Value::Null;
        reply["events"] = json!([]);
        reply["scene_revision"] = json!(ctx.scene_revision.to_string());
        Ok(reply)
    }

    /// Draws the moment as `game_frame` does, or with the game's camera turned to `entity`.
    fn capture(&mut self, a: &SessionArgs) -> ToolResult {
        if let Some(position) = a.position {
            let hint = "Omit position. The game's camera is used; entity turns it to one.";
            let expected = "omitted on a 3D map";
            return Err(for_2d("position", expected, json!(position), hint));
        }
        let aim = a.entity.as_deref().map(|id| {
            let id = SceneEntityId(decimal(id, "entity")?);
            let Some(&entity) = self.preview.map.scene_to_ecs.get(&id) else {
                return Err(unknown_entity("entity", id));
            };
            if self.preview.world().get::<&Transform>(entity).is_err() {
                let hint = "Use an entity whose position inspect gives, or omit entity.";
                let got = format!("entity {}, which stands nowhere", id.0);
                let expected = "an entity with engine.transform";
                return Err(invalid("entity", expected, got, hint));
            }
            Ok(id)
        });
        let aim = aim.transpose()?;
        let scene = GameScene3d {
            world: self.preview.world(),
            models: self.run.models(),
        };
        let renderer = &mut self.renderer;
        let drawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if renderer.is_none() {
                let [width, height] = CAPTURE_PX;
                let opened = PreviewRenderer3d::open_offscreen(width, height)
                    .map_err(|why| capture_3d_unavailable(&why))?;
                *renderer = Some(Box::new(opened));
            }
            let renderer = renderer
                .as_mut()
                .ok_or_else(|| capture_3d_unavailable("no renderer"))?;
            renderer
                .capture_game_png(scene, CAPTURE_PX, aim)
                .map_err(|refused| play_3d_reply(&refused))
        }));
        let raw = drawn.unwrap_or_else(|_| {
            // A renderer that stopped is not used again.
            self.renderer = None;
            let hint = "Check the graphics driver, then capture again.";
            let message = "The 3D renderer stopped during the capture.";
            let mut error = debug_err("capture_3d_failed", message, "capture", hint);
            error["expected"] = json!("a 3D picture");
            error["got"] = json!("a renderer panic");
            Err(error)
        })?;
        let bytes = u64::try_from(raw.png.len()).unwrap_or(u64::MAX);
        if bytes > MAX_GAME_FRAME_PNG_BYTES {
            let message = "The captured PNG is over the 1 MiB limit of an MCP image.";
            let hint = "Capture another moment, or a part of the scene with viewport capture_3d.";
            let mut error = debug_err("capture_3d_too_large", message, "capture", hint);
            error["expected"] = json!(format!("at most {MAX_GAME_FRAME_PNG_BYTES} bytes"));
            error["got"] = json!(bytes);
            return Err(error);
        }
        use base64::Engine;
        let mut reply = self.stands();
        reply["capture_mode"] = json!("gpu_3d");
        reply["width"] = json!(raw.size[0]);
        reply["height"] = json!(raw.size[1]);
        reply["sha256"] = json!(raw.sha256);
        reply["backend"] = json!(raw.backend);
        reply["adapter"] = json!(raw.adapter);
        reply["image"] = json!({
            "type": "image",
            "mimeType": "image/png",
            "data": base64::engine::general_purpose::STANDARD.encode(&raw.png),
        });
        Ok(reply)
    }
}

fn step_failed(error: SceneSdkError, tick: u64, ran: u64) -> Value {
    if matches!(error, SceneSdkError::Play3d(_)) {
        return progress(play_3d_refused(error), tick, ran);
    }
    let message = "The 3D scene cannot step, so the session stays at its last good tick.";
    let hint = "Correct the entity it names in the map, then start again.";
    let mut refused = debug_err("play_step_failed", message, "step", hint);
    refused["expected"] = json!("valid 3D transforms and motions");
    refused["got"] = json!(error.to_string());
    progress(refused, tick, ran)
}

fn undescribed(error: &engine_scene::WorldDigestError3d, tick: u64, ran: u64) -> Value {
    let message = "The state digest of the 3D scene cannot be computed.";
    let hint = "Correct the entity it names in the map, then start again.";
    let mut refused = debug_err("play_state_unavailable", message, "step", hint);
    refused["expected"] = json!("a 3D world its digest can describe");
    refused["got"] = json!(error.to_string());
    progress(refused, tick, ran)
}
