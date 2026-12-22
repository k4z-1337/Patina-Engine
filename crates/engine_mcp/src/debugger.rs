//! Isolated headless debugger control (`debug_session`) and local world-comment pin/bundle
//! management (`debug_pins`) shared with Studio's Comments dock (`ADR-0011` / MCP-5).
//!
//! All simulation state runs inside an isolated [`PreviewSession`] fork and never mutates the
//! authored [`SceneDocument`] or its undo history.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use engine_core::{
    EventReader, GridProjection, Rig2dConfig, SplineTerrain2dConfig, Time, Transform,
    ViewportConfig, World, jobs::JobCancelToken,
};
use engine_debug::{
    BuildProvenanceV1, CameraSnapshotV1, MemoryClipboard, PinCategory, RgbaImage,
    debug_pins::{
        WritePinBundleArgs,
        bundle::{StudioSceneRef, sha256_hex, write_studio_pin_bundle},
        history::{PinCall, PinCommand, PinEntry, PinHistory, PinOutcome, PinTarget, create_label},
        store::{
            self as pin_store, MAX_NOTE_BYTES, PinPlace, StoredPin, export_project_pin_zip,
            find_project_pin, find_trashed_pin, list_project_pins, list_trashed_pins,
            locate_project_pin, studio_project_prefix,
        },
        unproject::unproject_2d_pin,
    },
    replay::{
        self, DIGEST_INTERVAL, JournalWriter, REPLAY_CANCELLED, ReplayGame, ReplayReport,
        SessionHeader, canonical_digest,
    },
};
use engine_destruction::{StructureId, journal::DamageKind};
use engine_destruction_2d::runtime::{
    Destruction2d, DestructionArt, DestructionEvents, publish_collision, step_destruction,
};
use engine_ecs::physics2d::{
    Aabb2d, Collider2d, CollisionKind, CollisionWorld2d, TileCollider2d, step_physics2d,
};
use engine_physics_rapier2d::{
    BodyKind, DynamicContact, DynamicsIssues, DynamicsWorld, Joint2d, RigidBody2d,
    Settings as DynamicsSettings, Shape as DynamicsShape, step_dynamics,
};
use engine_scene::destruction::Destructible;
use engine_scene::{
    ComponentRegistry, LdtkEntityMeta, PrefabRegistry, PreviewSession, SceneDocument,
    SceneEntityId, SceneLayerKind, TILE_CHUNK_SIDE, document::Space, starter::PlayerSpawn,
};
use glam::{UVec2, Vec2};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::schema::{Access, Tool};
use crate::session::{ToolResult, arguments, decimal, failure};

mod session_3d;
use session_3d::Session3d;

const MAX_RECORDED_TICKS: usize = 18_000;
const MAX_STEP_TICKS: u64 = 600;
const MAX_DEBUG_EVENTS: usize = 256;
const DEFAULT_SPEED: f32 = 96.0;
const PREVIEW_W: u32 = 320;
const PREVIEW_H: u32 = 180;

pub fn tools() -> Vec<Tool> {
    let decimal = json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"});
    let vec2 = json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2});
    let categories =
        json!({"enum":["visual","camera","collision","animation","ui","gameplay","perf"]});
    vec![
        Tool {
            name: "debug_session",
            description: "Debug isolated run.",
            access: Access::Execute,
            input: json!({
                "type": "object",
                "properties": {
                    "op": {"enum": ["start", "freeze", "resume", "step", "hit", "step_until", "scrub", "inspect", "capture", "stop"]},
                    "hz": {"type": "integer", "minimum": 1, "maximum": 240},
                    "frozen": {"type": "boolean"},
                    "ticks": {"type": "integer", "minimum": 1, "maximum": MAX_STEP_TICKS},
                    "max_ticks": {"type": "integer", "minimum": 1, "maximum": MAX_STEP_TICKS},
                    "tick": {"type": "integer", "minimum": 0, "maximum": MAX_RECORDED_TICKS},
                    "entity": decimal,
                    "position": vec2,
                    "movement": vec2,
                    "speed": {"type": "number", "minimum": 0, "maximum": 4096},
                    "kind": {"enum": ["melee", "bullet", "explosive", "impact", "debris"]},
                    "amount": {"type": "number", "minimum": 0},
                    "log_limit": {"type": "integer", "minimum": 1, "maximum": 100},
                    "condition": {
                        "type": "object",
                        "properties": {
                            "kind": {"enum": ["enter_region", "field_change", "event", "tick"]},
                            "entity": decimal,
                            "min": vec2,
                            "max": vec2,
                            "component": {"type": "string"},
                            "field": {"type": "string"},
                            "event_kind": {"type": "string"},
                            "tick": {"type": "integer", "minimum": 0}
                        },
                        "required": ["kind"],
                        "additionalProperties": false
                    }
                },
                "required": ["op"],
                "additionalProperties": false
            }),
        },
        Tool {
            name: "debug_pins",
            description: "Manage DBG pins.",
            access: Access::PreviewOrWrite,
            input: json!({
                "type": "object",
                "properties": {
                    "op": {"enum": ["list", "read", "create", "edit", "export_zip", "verify_replay"]},
                    // Patterns and the note's minimum are checked by the server, which trims
                    // notes first, so the legacy catalogue fits one tools/list response.
                    "source": {"enum": ["studio_play", "debug_session"]},
                    "expected_tick": {"type": "string"},
                    "dry_run": {"type": "boolean"},
                    "id": {"type": "string"},
                    "note": {"type": "string", "maxLength": 4096},
                    "category": categories,
                    "entity": {"type": "string"},
                    "position": vec2,
                    "ignore_scene_fingerprint": {"type": "boolean"}
                },
                "required": ["op"],
                "additionalProperties": false
            }),
        },
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DebugStepInput {
    entity: Option<u64>,
    movement: [f32; 2],
    speed: f32,
    /// A hit on a destructible at the start of this tick. Absent from steps without one, so
    /// journals recorded before hits existed replay unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hit: Option<DebugHit>,
}

/// `debug_session(op="hit")`: `amount` joules of `kind` on destructible `entity`, at world
/// pixel `position`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DebugHit {
    entity: u64,
    kind: DamageKind,
    amount: f32,
    position: [f32; 2],
}

#[derive(Debug, Clone)]
struct RecordedStep {
    input: DebugStepInput,
    digest: String,
}

struct IsolatedSim {
    root: Option<PathBuf>,
    doc: SceneDocument,
    registry: ComponentRegistry,
    prefabs: PrefabRegistry,
    preview: PreviewSession,
    hz: u32,
    tick: u64,
    events: VecDeque<Value>,
    dynamic_contact_reader: EventReader<DynamicContact>,
}

impl IsolatedSim {
    fn new(
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        hz: u32,
        root: Option<&Path>,
    ) -> Result<Self, String> {
        // A 3D map runs in a `Session3d`. This is also what a pin replays in, and pins are 2D.
        doc.require_2d().map_err(|e| e.to_string())?;
        let preview = PreviewSession::start(doc, registry, prefabs).map_err(|e| e.to_string())?;
        Self::with_preview(preview, doc, registry, prefabs, hz, root)
    }

    /// [`Self::new`] on a preview already started, so a caller that started it keeps the
    /// typed refusal `PreviewSession::start` gave.
    fn with_preview(
        mut preview: PreviewSession,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        hz: u32,
        root: Option<&Path>,
    ) -> Result<Self, String> {
        let hz = hz.max(1);
        preview.app.resources.insert(Time::new(f64::from(hz)));
        preview
            .app
            .resources
            .get_or_insert_default::<CollisionWorld2d>();
        let has_dynamics = preview
            .world()
            .query::<&RigidBody2d>()
            .iter()
            .next()
            .is_some()
            || preview.world().query::<&Joint2d>().iter().next().is_some();
        let has_destructibles = preview
            .world()
            .query::<&Destructible>()
            .iter()
            .next()
            .is_some();
        if has_dynamics || has_destructibles {
            let mut sim = DynamicsWorld::new(DynamicsSettings::default())?;
            if has_destructibles {
                let ids: BTreeMap<u64, engine_core::Entity> = preview
                    .map
                    .scene_to_ecs
                    .iter()
                    .map(|(id, e)| (id.0, *e))
                    .collect();
                let destruction = Destruction2d::build(preview.world(), &ids, &mut sim, root);
                // Each destructible's own art, drawn piece by piece in `capture` as Studio's
                // Play view draws it.
                let art = DestructionArt::load(preview.world(), &ids, &destruction, root);
                preview.app.resources.insert(art);
                preview.app.resources.insert(destruction);
            }
            preview.app.resources.insert(sim);
            // Characters collide with standing pieces and rubble from the first tick.
            publish_collision(&mut preview.app.resources)
                .map_err(|i| format!("{}: {} ({})", i.code, i.got, i.hint))?;
        }
        attach_scene_collision_tiles(doc, preview.world_mut());
        step_physics2d(&mut preview.app.world, &mut preview.app.resources);
        engine_ecs::propagate_transforms_and_visibility(
            &mut preview.app.world,
            &mut preview.app.resources,
        );
        Ok(Self {
            root: root.map(Path::to_path_buf),
            doc: doc.clone(),
            registry: registry.clone(),
            prefabs: prefabs.clone(),
            preview,
            hz,
            tick: 0,
            events: VecDeque::new(),
            dynamic_contact_reader: EventReader::default(),
        })
    }

    fn push_destruction_event(&mut self, tick: u64, event: &engine_destruction::JournalEvent) {
        self.push_event(json!({
            "tick": tick,
            "kind": "destruction",
            "event": serde_json::to_value(event).unwrap_or(Value::Null),
        }));
    }

    /// The destruction runtime and the solver it stands in, when destructibles are present.
    fn destruction(&self) -> Option<(&Destruction2d, &DynamicsWorld)> {
        let res = &self.preview.app.resources;
        Some((res.get::<Destruction2d>()?, res.get::<DynamicsWorld>()?))
    }

    fn destruction_summary(&self) -> Option<Value> {
        let (d, _) = self.destruction()?;
        let structures: Vec<Value> = d
            .summary()
            .iter()
            .map(|s| {
                json!({
                    "entity": s.structure.0.to_string(),
                    "intact": s.intact,
                    "falling": s.falling,
                    "waiting": s.waiting,
                    "rubble": s.rubble,
                    "max_stress": s.max_stress,
                    "sagging": s.sagging,
                })
            })
            .collect();
        let skipped: Vec<Value> = d
            .skipped()
            .iter()
            .map(|k| {
                json!({
                    "entity": k.entity.to_string(),
                    "code": k.code,
                    "path": k.path,
                    "message": k.message,
                    "hint": k.hint,
                })
            })
            .collect();
        // Destructibles with a sprite that capture draws as boxes, and why.
        let art_fallback: Vec<Value> = self
            .preview
            .app
            .resources
            .get::<DestructionArt>()
            .map(DestructionArt::issues)
            .unwrap_or_default()
            .iter()
            .map(|i| {
                json!({"code": i.code, "path": i.path, "expected": i.expected, "got": i.got, "hint": i.hint})
            })
            .collect();
        let (d, sim) = self.destruction()?;
        let (events, _) = d.journal();
        Some(json!({
            "digest": format!("{:016x}", d.digest(sim)),
            "structures": structures,
            "skipped": skipped,
            "art_fallback": art_fallback,
            "journal_events": events,
        }))
    }

    fn push_event(&mut self, event: Value) {
        if self.events.len() == MAX_DEBUG_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    fn fixed_controller(&self, projection: GridProjection) -> bool {
        SceneDocument::uses_fixed_play_controller_for(projection, self.preview.world())
    }

    /// Pre-Slice-2 actor fallback preserved for replaying older `isolated_preview_v1` journals
    /// whose recorded steps stored `"entity": null`, and for default camera/pin focus on
    /// playerless maps.
    fn legacy_default_actor(&self) -> Option<SceneEntityId> {
        self.doc
            .legacy_default_play_actor(self.preview.world(), |id| {
                self.preview.map.scene_to_ecs.get(&id).copied()
            })
            .map(|a| a.id)
    }

    /// Default controlled actor in deterministic ascending `SceneEntityId` order, shared with
    /// Studio Play (`SceneDocument::default_play_actor`).
    fn default_actor(&self) -> Option<SceneEntityId> {
        self.doc
            .default_play_actor(self.preview.world(), |id| {
                self.preview.map.scene_to_ecs.get(&id).copied()
            })
            .map(|a| a.id)
    }

    /// Default camera and pin focus when `position` and `entity` are omitted: the active
    /// `default_actor`, or `legacy_default_actor` on playerless maps.
    fn default_focus_actor(&self) -> Option<SceneEntityId> {
        self.doc
            .default_focus_actor(self.preview.world(), |id| {
                self.preview.map.scene_to_ecs.get(&id).copied()
            })
            .map(|a| a.id)
    }

    /// Studio Play default movement speed (world px/s) when `speed` is omitted.
    fn default_speed_for(&self, target: Option<SceneEntityId>) -> f32 {
        let ts = UVec2::splat(self.doc.tile_size.max(1)).as_vec2().x;
        let projection = self.doc.game_projection().unwrap_or_default();
        let fixed = self.fixed_controller(projection);
        let world = self.preview.world();
        if let Some(id) = target
            && let Some(&e) = self.preview.map.scene_to_ecs.get(&id)
        {
            if fixed && world.get::<&LdtkEntityMeta>(e).is_ok() {
                return DEFAULT_SPEED;
            }
            if let Ok(spawn) = world.get::<&PlayerSpawn>(e) {
                return if spawn.move_speed.is_finite() {
                    let px_per_s = spawn.move_speed.max(0.0) * ts;
                    if px_per_s.is_finite() {
                        px_per_s
                    } else {
                        DEFAULT_SPEED
                    }
                } else {
                    0.0
                };
            }
            if projection == GridProjection::Isometric2to1 {
                return DEFAULT_SPEED;
            }
            return PlayerSpawn::default().move_speed * ts;
        }
        PlayerSpawn::default().move_speed * ts
    }

    /// Runs one tick. One that fails leaves [`Self::tick`] as it was. If it had begun to change
    /// the world, [`ActiveDebugSession::step_one`] builds that again.
    fn apply_step(&mut self, input: &DebugStepInput) -> Result<(), StepFailure> {
        let tick = self
            .tick
            .checked_add(1)
            .ok_or_else(|| "the session's tick counter is full".to_owned())?;
        let dt = 1.0f32 / self.hz as f32;
        let movement = Vec2::from_array(input.movement);
        if !movement.is_finite() || !input.speed.is_finite() || input.speed < 0.0 {
            return Err("movement and speed must be finite non-negative numbers"
                .to_owned()
                .into());
        }
        let movement = self
            .doc
            .game_projection()
            .map_err(|e| e.to_string())?
            .logical_direction(movement);
        let dir = if movement.length_squared() > 1.0 {
            movement.normalize()
        } else {
            movement
        };
        if let Some(hit) = &input.hit {
            let events = self
                .preview
                .app
                .resources
                .get_mut::<Destruction2d>()
                .ok_or_else(|| "no destructible stands in this session".to_owned())?
                .hit(
                    StructureId(hit.entity),
                    hit.kind,
                    hit.amount,
                    hit.position,
                    0,
                )
                .map_err(|i| StepFailure::halfway(format!("{}: {} ({})", i.code, i.got, i.hint)))?;
            for event in events {
                self.push_destruction_event(tick, &event);
            }
        }
        let target_id = input
            .entity
            .map(SceneEntityId)
            .or_else(|| self.legacy_default_actor());
        if let Some(scene_id) = target_id
            && let Some(&ecs_entity) = self.preview.map.scene_to_ecs.get(&scene_id)
            && movement.length_squared() > 0.0
        {
            let delta = dir * input.speed * dt;
            let pos = self
                .preview
                .world()
                .get::<&Transform>(ecs_entity)
                .map(|t| t.xy())
                .map_err(|e| StepFailure::after_hit(input, e.to_string()))?;
            let collider = self
                .preview
                .world()
                .get::<&Collider2d>(ecs_entity)
                .ok()
                .map(|c| c.bounds);
            let ts = self.doc.tile_size.max(1) as f32;
            let local_box = collider.unwrap_or_else(|| {
                Aabb2d::new(Vec2::splat(2.0), Vec2::splat((ts - 2.0).max(4.0)))
                    .expect("valid default collider")
            });
            let world_box = Aabb2d::new(
                local_box.min().as_vec2() + pos,
                local_box.max().as_vec2() + pos,
            )
            .ok_or_else(|| {
                let why = "entity collider is outside simulation coordinate range";
                StepFailure::after_hit(input, why.to_owned())
            })?;
            step_physics2d(&mut self.preview.app.world, &mut self.preview.app.resources);
            let moved = self
                .preview
                .app
                .resources
                .get::<CollisionWorld2d>()
                .map(|col| col.move_and_slide(world_box, delta, Some(ecs_entity)))
                .unwrap_or_default();
            let new_pos = (pos.as_dvec2() + moved.applied).as_vec2();
            if let Ok(mut tf) = self.preview.world_mut().get::<&mut Transform>(ecs_entity) {
                tf.position.x = new_pos.x;
                tf.position.y = new_pos.y;
            }
            let blocked_x = moved.contacts[0].is_some();
            let blocked_y = moved.contacts[1].is_some();
            if blocked_x || blocked_y {
                self.push_event(json!({
                    "tick": tick,
                    "kind": "collision_blocked",
                    "entity": scene_id.0.to_string(),
                    "blocked_x": blocked_x,
                    "blocked_y": blocked_y,
                    "position": [new_pos.x, new_pos.y],
                }));
            }
        }
        if self.preview.app.resources.contains::<DynamicsWorld>() {
            step_dynamics(&mut self.preview.app.world, &mut self.preview.app.resources);
            let contacts: Vec<DynamicContact> = self
                .preview
                .app
                .resources
                .events::<DynamicContact>()
                .map(|ev| self.dynamic_contact_reader.read(ev).cloned().collect())
                .unwrap_or_default();
            for contact in contacts {
                self.push_event(json!({
                    "tick": tick,
                    "kind": "dynamic_contact",
                    "entered": contact.entered,
                    "first": contact.pair.first,
                    "second": contact.pair.second,
                }));
            }
            step_destruction(&mut self.preview.app.world, &mut self.preview.app.resources);
            if let Some(out) = self.preview.app.resources.remove::<DestructionEvents>() {
                for event in &out.events {
                    self.push_destruction_event(tick, event);
                }
                if let Some(i) = out.issue {
                    self.push_event(json!({
                        "tick": tick,
                        "kind": "destruction_issue",
                        "code": i.code,
                        "path": i.path,
                        "expected": i.expected,
                        "got": i.got,
                        "hint": i.hint,
                    }));
                }
            }
        }
        for rig in self.preview.world_mut().query_mut::<&mut Rig2dConfig>() {
            rig.advance_tick();
        }
        engine_ecs::propagate_transforms_and_visibility(
            &mut self.preview.app.world,
            &mut self.preview.app.resources,
        );
        self.tick = tick;
        Ok(())
    }

    fn canonical_state_value(&self) -> Value {
        let mut entities = BTreeMap::new();
        let mut rigs = BTreeMap::new();
        let mut spline_terrains = BTreeMap::new();
        for (id, &e) in &self.preview.map.scene_to_ecs {
            if let Ok(t) = self.preview.world().get::<&Transform>(e) {
                entities.insert(
                    id.0,
                    json!([
                        t.position.to_array().map(f32::to_bits),
                        t.rotation.to_array().map(f32::to_bits),
                        t.scale.to_array().map(f32::to_bits),
                    ]),
                );
                if let Ok(rig) = self.preview.world().get::<&Rig2dConfig>(e)
                    && rig.enabled
                    && rig.validate().is_ok()
                {
                    let pose = rig.evaluate(t.xy(), t.rotation_2d(), rig.playback_tick);
                    rigs.insert(id.0, pose.canonical_digest());
                }
                if let Ok(terrain) = self.preview.world().get::<&SplineTerrain2dConfig>(e)
                    && terrain.enabled
                    && terrain.validate().is_ok()
                {
                    let eval = terrain.evaluate(t.xy());
                    spline_terrains.insert(id.0, eval.canonical_digest());
                }
            }
        }
        let mut out = serde_json::Map::new();
        out.insert("tick".to_owned(), json!(self.tick));
        out.insert("hz".to_owned(), json!(self.hz));
        out.insert("entities".to_owned(), json!(entities));
        if !rigs.is_empty() {
            out.insert("rigs".to_owned(), json!(rigs));
        }
        if !spline_terrains.is_empty() {
            out.insert("spline_terrains".to_owned(), json!(spline_terrains));
        }
        if let Some((d, sim)) = self.destruction() {
            let (events, _) = d.journal();
            out.insert(
                "destruction".to_owned(),
                json!({"journal": events, "digest": format!("{:016x}", d.digest(sim))}),
            );
        }
        Value::Object(out)
    }

    fn state_digest(&self) -> Result<String, String> {
        canonical_digest(self.canonical_state_value())
    }

    fn entity_position(&self, id: SceneEntityId) -> Option<Vec2> {
        let e = self.preview.map.scene_to_ecs.get(&id)?;
        self.preview
            .world()
            .get::<&Transform>(*e)
            .ok()
            .map(|t| t.xy())
    }

    fn inspect_entity_components(&self, id: SceneEntityId) -> Option<BTreeMap<String, Value>> {
        let e = *self.preview.map.scene_to_ecs.get(&id)?;
        let mut out = BTreeMap::new();
        for desc in self.registry.iter() {
            if let Some(v) = (desc.serialize_entity)(self.preview.world(), e) {
                out.insert(desc.stable_id.to_owned(), v);
            }
        }
        Some(out)
    }

    /// The solver's bodies and digest (`DynamicsWorld::digest`), which an exported game's
    /// `PATINA_DYNAMICS` lines and Studio's Play match after as many solver steps; `null` when
    /// the scene has no bodies, hinges or destructibles.
    fn dynamics_summary(&self) -> Option<Value> {
        let sim = self.preview.app.resources.get::<DynamicsWorld>()?;
        Some(json!({
            "steps": sim.tick.to_string(),
            "bodies": sim.body_count(),
            "digest": format!("{:016x}", sim.digest()),
        }))
    }

    fn dynamics_issues(&self) -> Vec<String> {
        self.preview
            .app
            .resources
            .get::<DynamicsIssues>()
            .map(|i| i.0.clone())
            .unwrap_or_default()
    }

    fn entity_summary(&self) -> Vec<Value> {
        // By ID, so that two reads of one moment are the same.
        let by_id: BTreeMap<_, _> = self.preview.map.scene_to_ecs.iter().collect();
        by_id
            .into_iter()
            .filter_map(|(id, &e)| {
                let pos = self.preview.world().get::<&Transform>(e).ok()?.xy();
                Some(json!({
                    "entity": id.0.to_string(),
                    "position": [pos.x, pos.y],
                }))
            })
            .collect()
    }
}

impl ReplayGame for IsolatedSim {
    fn step(&mut self, _tick: u64, input: &Value, _intents: &[Value]) -> Result<(), String> {
        let parsed: DebugStepInput =
            serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
        self.apply_step(&parsed).map_err(|failure| failure.why)
    }

    fn canonical_state(&self) -> Result<Value, String> {
        Ok(self.canonical_state_value())
    }
}

fn attach_scene_collision_tiles(doc: &SceneDocument, world: &mut World) {
    for layer in &doc.tile_layers {
        let is_collision = layer.name == "Collision" || layer.kind == SceneLayerKind::IntGrid;
        if !is_collision {
            continue;
        }
        if let Some(tiles) =
            doc.collision_tiles(&layer.name, |v| (v != 0).then_some(CollisionKind::Solid))
        {
            world.spawn((TileCollider2d(Arc::new(tiles)),));
        }
    }
}

fn scene_fingerprint(doc: &SceneDocument, prefabs: &PrefabRegistry) -> Result<String, String> {
    canonical_digest(
        engine_scene::document::fingerprint_content(doc, prefabs).map_err(|e| e.to_string())?,
    )
}

fn render_debug_preview(doc: &SceneDocument, sim: Option<&IsolatedSim>, focus: Vec2) -> RgbaImage {
    let mut img = RgbaImage::solid(PREVIEW_W, PREVIEW_H, [18, 24, 34, 255]);
    let ts = doc.tile_size.max(1) as f32;
    let half = Vec2::new(PREVIEW_W as f32 * 0.5, PREVIEW_H as f32 * 0.5);
    let draw_rect = |img: &mut RgbaImage, top_left: Vec2, size: Vec2, color: [u8; 4]| {
        let x0 = (top_left.x.floor() as i32).clamp(0, PREVIEW_W as i32);
        let y0 = (top_left.y.floor() as i32).clamp(0, PREVIEW_H as i32);
        let x1 = ((top_left.x + size.x).ceil() as i32).clamp(0, PREVIEW_W as i32);
        let y1 = ((top_left.y + size.y).ceil() as i32).clamp(0, PREVIEW_H as i32);
        for y in y0..y1 {
            for x in x0..x1 {
                let i = ((y as u32 * img.width + x as u32) * 4) as usize;
                img.rgba8[i..i + 4].copy_from_slice(&color);
            }
        }
    };
    let side = TILE_CHUNK_SIDE;
    for layer in &doc.tile_layers {
        let color = if layer.name == "Collision" || layer.kind == SceneLayerKind::IntGrid {
            [180, 72, 68, 255]
        } else {
            [52, 84, 70, 255]
        };
        for (chunk_key, cells) in &layer.chunks {
            let Some((cx_s, cy_s)) = chunk_key.split_once(',') else {
                continue;
            };
            let (Ok(cx), Ok(cy)) = (cx_s.parse::<i32>(), cy_s.parse::<i32>()) else {
                continue;
            };
            // A chunk past the i32 tile range holds no tile a coordinate reaches.
            let (Some(bx), Some(by)) = (cx.checked_mul(side), cy.checked_mul(side)) else {
                continue;
            };
            for (idx, &val) in cells.iter().enumerate() {
                if val == 0 {
                    continue;
                }
                let Ok(idx_i32) = i32::try_from(idx) else {
                    continue;
                };
                let (Some(x), Some(y)) = (
                    bx.checked_add(idx_i32 % side),
                    by.checked_add(idx_i32 / side),
                ) else {
                    continue;
                };
                let wx = x as f32 * ts;
                let wy = y as f32 * ts;
                draw_rect(
                    &mut img,
                    Vec2::new(wx, wy) - focus + half,
                    Vec2::splat(ts),
                    color,
                );
            }
        }
    }
    let put_px = |img: &mut RgbaImage, x: i32, y: i32, color: [u8; 4]| {
        if (0..PREVIEW_W as i32).contains(&x) && (0..PREVIEW_H as i32).contains(&y) {
            let i = ((y as u32 * img.width + x as u32) * 4) as usize;
            img.rgba8[i..i + 4].copy_from_slice(&color);
        }
    };
    let draw_line = |img: &mut RgbaImage, a: Vec2, b: Vec2, color: [u8; 4]| {
        let steps = a.distance(b).ceil().max(1.0) as i32;
        for step in 0..=steps {
            let t = step as f32 / steps as f32;
            let p = a.lerp(b, t);
            put_px(img, p.x.round() as i32, p.y.round() as i32, color);
        }
    };
    let rotate_2d = |v: Vec2, rad: f32| {
        let (s, c) = rad.sin_cos();
        Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
    };
    if let Some(sim) = sim {
        let mut body_poses: BTreeMap<String, (Vec2, f32)> = BTreeMap::new();
        for &e in sim.preview.map.scene_to_ecs.values() {
            if let Ok(t) = sim.preview.world().get::<&Transform>(e) {
                if let Ok(body) = sim.preview.world().get::<&RigidBody2d>(e) {
                    let pos = t.xy();
                    let rot = t.rotation_2d();
                    body_poses.insert(body.id.clone(), (pos, rot));
                    let color = if body.collider.sensor {
                        [214, 140, 255, 255]
                    } else {
                        match body.kind {
                            BodyKind::Dynamic => [245, 164, 66, 255],
                            BodyKind::Kinematic => [79, 195, 247, 255],
                            BodyKind::Fixed => [126, 200, 164, 255],
                        }
                    };
                    let offset = Vec2::from_array(body.collider.offset);
                    match &body.collider.shape {
                        DynamicsShape::Polygon { points } => {
                            let corners: Vec<Vec2> = points
                                .iter()
                                .map(|c| {
                                    pos + rotate_2d(offset + Vec2::from_array(*c), rot) - focus
                                        + half
                                })
                                .collect();
                            for (i, a) in corners.iter().enumerate() {
                                draw_line(&mut img, *a, corners[(i + 1) % corners.len()], color);
                            }
                        }
                        &DynamicsShape::Box { half: ext } => {
                            let corners = [
                                Vec2::new(-ext[0], -ext[1]),
                                Vec2::new(ext[0], -ext[1]),
                                Vec2::new(ext[0], ext[1]),
                                Vec2::new(-ext[0], ext[1]),
                            ]
                            .map(|c| pos + rotate_2d(offset + c, rot) - focus + half);
                            for i in 0..4 {
                                draw_line(&mut img, corners[i], corners[(i + 1) % 4], color);
                            }
                        }
                        &DynamicsShape::Circle { radius } => {
                            let center = pos + rotate_2d(offset, rot) - focus + half;
                            let segs = 24u32;
                            let mut prev = center + rotate_2d(Vec2::new(radius, 0.0), rot);
                            for i in 1..=segs {
                                let angle =
                                    rot + std::f32::consts::TAU * (i as f32) / (segs as f32);
                                let (s, c) = angle.sin_cos();
                                let cur = center + Vec2::new(c * radius, s * radius);
                                draw_line(&mut img, prev, cur, color);
                                prev = cur;
                            }
                            let spoke = center + rotate_2d(Vec2::new(radius, 0.0), rot);
                            draw_line(&mut img, center, spoke, color);
                        }
                    }
                } else {
                    draw_rect(
                        &mut img,
                        t.xy() - focus + half,
                        Vec2::splat(ts.max(8.0)),
                        [240, 200, 72, 255],
                    );
                }
            }
        }
        // Destruction, as Studio's Play view draws it: a destructible with art is drawn piece
        // by piece from it, stressed pieces tinted red and sagging ones lowered. One without
        // is drawn as boxes in the colours of Studio's gizmos.
        if let Some((d, dynamics)) = sim.destruction() {
            let art = sim.preview.app.resources.get::<DestructionArt>();
            if let Some(art) = art {
                let quads = art.quads(d, dynamics);
                let origin = focus - half;
                art.rasterize(
                    &quads,
                    &mut img.rgba8,
                    PREVIEW_W,
                    PREVIEW_H,
                    origin.to_array(),
                );
            }
            for s in d.summary() {
                if art.is_some_and(|a| a.get(s.structure).is_some()) {
                    continue;
                }
                for body in d.bodies_of(s.structure, dynamics) {
                    let color = body.colour();
                    let pos = Vec2::from_array(body.position) + Vec2::new(0.0, body.sag_px);
                    for b in &body.boxes {
                        let c = pos + rotate_2d(Vec2::from_array(b.offset), body.rotation);
                        let h = Vec2::from_array(b.half);
                        let corners = [
                            Vec2::new(-h.x, -h.y),
                            Vec2::new(h.x, -h.y),
                            Vec2::new(h.x, h.y),
                            Vec2::new(-h.x, h.y),
                        ]
                        .map(|k| c + rotate_2d(k, body.rotation) - focus + half);
                        for i in 0..4 {
                            draw_line(&mut img, corners[i], corners[(i + 1) % 4], color);
                        }
                    }
                }
            }
        }
        for &e in sim.preview.map.scene_to_ecs.values() {
            if let Ok(t) = sim.preview.world().get::<&Transform>(e)
                && let Ok(terrain) = sim.preview.world().get::<&SplineTerrain2dConfig>(e)
                && terrain.enabled
                && terrain.validate().is_ok()
            {
                let eval = terrain.evaluate(t.xy());
                let fill_col = [
                    (terrain.fill_tint[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (terrain.fill_tint[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (terrain.fill_tint[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    255,
                ];
                let cap_col = [
                    (terrain.cap_tint[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (terrain.cap_tint[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (terrain.cap_tint[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    255,
                ];
                for tri in eval.fill_indices.as_chunks::<3>().0 {
                    if let (Some(a), Some(b), Some(c)) = (
                        eval.fill_vertices.get(tri[0] as usize),
                        eval.fill_vertices.get(tri[1] as usize),
                        eval.fill_vertices.get(tri[2] as usize),
                    ) {
                        let pa = a.position - focus + half;
                        let pb = b.position - focus + half;
                        let pc = c.position - focus + half;
                        draw_line(&mut img, pa, pb, fill_col);
                        draw_line(&mut img, pb, pc, fill_col);
                        draw_line(&mut img, pc, pa, fill_col);
                    }
                }
                for tri in eval.cap_indices.as_chunks::<3>().0 {
                    if let (Some(a), Some(b), Some(c)) = (
                        eval.cap_vertices.get(tri[0] as usize),
                        eval.cap_vertices.get(tri[1] as usize),
                        eval.cap_vertices.get(tri[2] as usize),
                    ) {
                        let pa = a.position - focus + half;
                        let pb = b.position - focus + half;
                        let pc = c.position - focus + half;
                        draw_line(&mut img, pa, pb, cap_col);
                        draw_line(&mut img, pb, pc, cap_col);
                        draw_line(&mut img, pc, pa, cap_col);
                    }
                }
                for pt in &terrain.points {
                    let sp = t.xy() + Vec2::from_array(pt.position) - focus + half;
                    draw_rect(
                        &mut img,
                        sp - Vec2::splat(1.0),
                        Vec2::splat(3.0),
                        [245, 255, 168, 255],
                    );
                }
            }
        }
        for &e in sim.preview.map.scene_to_ecs.values() {
            if let Ok(t) = sim.preview.world().get::<&Transform>(e)
                && let Ok(rig) = sim.preview.world().get::<&Rig2dConfig>(e)
                && rig.enabled
                && rig.validate().is_ok()
            {
                let pose = rig.evaluate(t.xy(), t.rotation_2d(), rig.playback_tick);
                for mesh in &pose.meshes {
                    let color = [
                        (mesh.tint[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (mesh.tint[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (mesh.tint[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                        255,
                    ];
                    for tri in mesh.indices.as_chunks::<3>().0 {
                        if let (Some(a), Some(b), Some(c)) = (
                            mesh.vertices.get(tri[0] as usize),
                            mesh.vertices.get(tri[1] as usize),
                            mesh.vertices.get(tri[2] as usize),
                        ) {
                            let pa = a.position - focus + half;
                            let pb = b.position - focus + half;
                            let pc = c.position - focus + half;
                            draw_line(&mut img, pa, pb, color);
                            draw_line(&mut img, pb, pc, color);
                            draw_line(&mut img, pc, pa, color);
                        }
                    }
                }
                for att in &pose.attachments {
                    let color = [
                        (att.tint[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (att.tint[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (att.tint[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                        255,
                    ];
                    let pts = att.corners.map(|c| c - focus + half);
                    for i in 0..4 {
                        draw_line(&mut img, pts[i], pts[(i + 1) % 4], color);
                    }
                }
                for bone in &pose.bones {
                    let p0 = bone.world_pos - focus + half;
                    let p1 = bone.tip_pos - focus + half;
                    draw_line(&mut img, p0, p1, [180, 230, 255, 255]);
                    draw_rect(
                        &mut img,
                        p0 - Vec2::splat(1.0),
                        Vec2::splat(3.0),
                        [180, 230, 255, 255],
                    );
                }
                for ik in &pose.ik_targets {
                    if !ik.enabled {
                        continue;
                    }
                    let pt = ik.world_target - focus + half;
                    draw_line(
                        &mut img,
                        pt - Vec2::new(4.0, 0.0),
                        pt + Vec2::new(4.0, 0.0),
                        [244, 114, 182, 255],
                    );
                    draw_line(
                        &mut img,
                        pt - Vec2::new(0.0, 4.0),
                        pt + Vec2::new(0.0, 4.0),
                        [244, 114, 182, 255],
                    );
                }
            }
        }
        for &e in sim.preview.map.scene_to_ecs.values() {
            if let Ok(joint) = sim.preview.world().get::<&Joint2d>(e) {
                let first = body_poses
                    .get(&joint.first)
                    .map(|&(p, r)| (p, p + rotate_2d(Vec2::from_array(joint.anchor_first), r)));
                let second = body_poses
                    .get(&joint.second)
                    .map(|&(p, r)| (p, p + rotate_2d(Vec2::from_array(joint.anchor_second), r)));
                if let (Some((_, a)), Some((_, b))) = (first, second) {
                    let link_col = if a.distance(b) > 2.5 {
                        [255, 107, 107, 255]
                    } else {
                        [255, 214, 96, 255]
                    };
                    let pa = a - focus + half;
                    let pb = b - focus + half;
                    draw_line(&mut img, pa, pb, link_col);
                    draw_rect(&mut img, pa - Vec2::splat(1.0), Vec2::splat(3.0), link_col);
                    draw_rect(&mut img, pb - Vec2::splat(1.0), Vec2::splat(3.0), link_col);
                }
            }
        }
    }
    img
}

/// Active isolated debugger session attached to one MCP `Session`.
#[derive(Default)]
pub struct DebuggerState {
    active: Option<ActiveDebugSession>,
    /// The session of a 3D map. Starting either ends the other.
    active_3d: Option<Session3d>,
}

/// The event a session adds when its journal ends early.
const JOURNAL_STOPPED: &str = "journal_stopped";

/// Whether `event` is what a wait for `want`, or for any event, waits for. That the journal
/// ended is not something the game did, so only a wait that names it ends there.
fn awaited(event: &Value, want: Option<&str>) -> bool {
    let kind = event["kind"].as_str();
    want.map_or(kind != Some(JOURNAL_STOPPED), |want| kind == Some(want))
}

/// Why a tick failed, and whether it had begun to change the world.
#[derive(Debug)]
struct StepFailure {
    why: String,
    halfway: bool,
}

impl StepFailure {
    fn halfway(why: String) -> Self {
        Self { why, halfway: true }
    }

    /// A failure met once the hit of `input`, if it has one, has struck.
    fn after_hit(input: &DebugStepInput, why: String) -> Self {
        Self {
            why,
            halfway: input.hit.is_some(),
        }
    }
}

impl From<String> for StepFailure {
    fn from(why: String) -> Self {
        Self {
            why,
            halfway: false,
        }
    }
}

struct ActiveDebugSession {
    session_id: String,
    session_dir: PathBuf,
    sim: IsolatedSim,
    frozen: bool,
    recorded: Vec<RecordedStep>,
    /// The journal, or why it ended.
    writer: Result<JournalWriter<File>, String>,
    /// Why the world is not at [`IsolatedSim::tick`]: a tick failed halfway and the ones before
    /// it could not be run again. No step runs until a scrub succeeds.
    stranded: Option<String>,
}

fn now() -> std::time::Duration {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
}

fn session_id(project_root: &Path, now: std::time::Duration) -> String {
    let prefix = studio_project_prefix(project_root);
    format!("{prefix}{}-{}", now.as_nanos(), std::process::id())
}

impl ActiveDebugSession {
    fn start(
        project_root: &Path,
        data_root: &Path,
        doc: &SceneDocument,
        prefabs: &PrefabRegistry,
        sim: IsolatedSim,
        frozen: bool,
    ) -> Result<Self, String> {
        let hz = sim.hz;
        let now = now();
        let session_id = session_id(project_root, now);
        let session_dir = data_root.join("debug-sessions").join(&session_id);
        let header = SessionHeader {
            schema_version: 1,
            fixed_hz: hz,
            session_seed: 0,
            encounter_seed: 0,
            starting_area: doc.name.clone(),
            starting_unix_secs: i64::try_from(now.as_secs()).unwrap_or(0),
            build: BuildProvenanceV1::default(),
        };
        let save = json!({
            "mcp_scene_digest": scene_fingerprint(doc, prefabs)?,
            "mcp_adapter": "isolated_preview_v1",
        });
        let writer = JournalWriter::create(
            &session_dir,
            header,
            &save,
            &["mcp_scene_digest", "mcp_adapter"],
        )?;
        Ok(Self {
            session_id,
            session_dir,
            sim,
            frozen,
            recorded: Vec::new(),
            writer: Ok(writer),
            stranded: None,
        })
    }

    fn step_one(&mut self, input: DebugStepInput) -> Result<String, String> {
        if let Some(why) = &self.stranded {
            return Err(why.clone());
        }
        let current_len = usize::try_from(self.sim.tick).unwrap_or(self.recorded.len());
        if current_len >= MAX_RECORDED_TICKS {
            return Err(format!(
                "debug session reached rolling limit of {MAX_RECORDED_TICKS} ticks"
            ));
        }
        let stepped = self
            .sim
            .apply_step(&input)
            .and_then(|()| self.sim.state_digest().map_err(StepFailure::halfway));
        let digest = match stepped {
            Ok(digest) => digest,
            Err(failure) if failure.halfway => return Err(self.go_back(current_len, failure.why)),
            Err(failure) => return Err(failure.why),
        };
        // Stepping forward from a scrubbed earlier tick truncates the future branch cleanly
        // and starts a fresh rolling branch (journal writer cannot rewind on disk).
        if current_len < self.recorded.len() {
            self.recorded.truncate(current_len);
            self.writer = Err("Session scrubbed before stepping".to_owned());
        }
        if let Ok(writer) = &mut self.writer {
            let written = serde_json::to_value(&input)
                .map_err(|e| e.to_string())
                .and_then(|input| {
                    writer.record(self.sim.tick, &input, &[], || {
                        Ok(self.sim.canonical_state_value())
                    })
                });
            // The tick stands. A journal with a gap would not replay, so it ends here.
            if let Err(e) = written {
                self.sim.push_event(json!({
                    "tick": self.sim.tick, "kind": JOURNAL_STOPPED, "reason": e,
                }));
                self.writer = Err(format!("The replay journal could not be written ({e})"));
            }
        }
        self.recorded.push(RecordedStep {
            input,
            digest: digest.clone(),
        });
        Ok(digest)
    }

    /// Why this session's ticks cannot be replayed from its journal, if they cannot.
    fn replay_unavailable(&self) -> Option<&String> {
        self.stranded.as_ref().or(self.writer.as_ref().err())
    }

    /// [`progress`] of a call whose tick after `ran` others failed.
    fn progress(&self, error: Value, ran: u64) -> Value {
        let mut error = progress(error, self.sim.tick, ran);
        if self.stranded.is_some() {
            error["mutated"] = json!(true);
        }
        error
    }

    /// Makes the world again as it was after `ticks` ticks, since the next failed halfway for
    /// `why`, and says why it failed.
    fn go_back(&mut self, ticks: usize, why: String) -> String {
        let done = u64::try_from(ticks).unwrap_or(u64::MAX);
        self.sim.tick = done;
        let ran = |event: &Value| event["tick"].as_u64().is_none_or(|tick| tick <= done);
        self.sim.events.retain(ran);
        match self.replayed(ticks) {
            Ok((sim, _)) => {
                self.sim.events = std::mem::replace(&mut self.sim, sim).events;
                why
            }
            Err(lost) => {
                let why = format!(
                    "{why}. The ticks before it could not be run again ({lost}), so the session cannot step. Scrub to an earlier tick, or start a new session"
                );
                self.stranded = Some(why.clone());
                why
            }
        }
    }

    fn scrub_to(&mut self, target_tick: u64) -> Result<String, String> {
        let max_tick = u64::try_from(self.recorded.len()).unwrap_or(u64::MAX);
        if target_tick > max_tick {
            return Err(format!(
                "tick {target_tick} exceeds recorded range 0..={max_tick}"
            ));
        }
        let limit = usize::try_from(target_tick).map_err(|_| "tick out of range".to_owned())?;
        let (fresh, digest) = self.replayed(limit)?;
        self.sim = fresh;
        self.stranded = None;
        self.frozen = true;
        Ok(digest)
    }

    /// The simulation again after its first `ticks` recorded steps, each checked against its
    /// recorded digest, and the digest there.
    fn replayed(&self, ticks: usize) -> Result<(IsolatedSim, String), String> {
        let mut fresh = IsolatedSim::new(
            &self.sim.doc,
            &self.sim.registry,
            &self.sim.prefabs,
            self.sim.hz,
            self.sim.root.as_deref(),
        )?;
        for step in self.recorded.iter().take(ticks) {
            fresh.apply_step(&step.input).map_err(|e| e.why)?;
            let actual = fresh.state_digest()?;
            if actual != step.digest {
                return Err(format!(
                    "rolling replay scrub diverged at tick {}: expected {}, got {}",
                    fresh.tick, step.digest, actual
                ));
            }
        }
        let digest = fresh.state_digest()?;
        Ok((fresh, digest))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionArgs {
    op: String,
    hz: Option<u32>,
    frozen: Option<bool>,
    ticks: Option<u64>,
    max_ticks: Option<u64>,
    tick: Option<u64>,
    entity: Option<String>,
    position: Option<[f32; 2]>,
    movement: Option<[f32; 2]>,
    speed: Option<f32>,
    kind: Option<DamageKind>,
    amount: Option<f32>,
    log_limit: Option<u32>,
    condition: Option<StepCondition>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StepCondition {
    kind: String,
    entity: Option<String>,
    min: Option<[f32; 2]>,
    max: Option<[f32; 2]>,
    component: Option<String>,
    field: Option<String>,
    event_kind: Option<String>,
    tick: Option<u64>,
}

impl StepCondition {
    /// Refuses, before a tick runs, a condition that names no known kind or lacks what its kind
    /// needs.
    fn check(&self) -> Result<(), Value> {
        let (missing, message, path, hint) = match self.kind.as_str() {
            "tick" => (
                self.tick.is_none(),
                "tick requires condition.tick",
                "condition.tick",
                "Supply the tick to stop at.",
            ),
            "enter_region" if self.entity.is_none() => (
                true,
                "enter_region requires condition.entity",
                "condition.entity",
                "Supply a decimal entity ID.",
            ),
            "enter_region" => (
                self.min.is_none() || self.max.is_none(),
                "enter_region requires condition.min and condition.max",
                "condition",
                "Provide [x, y] min and max bounds.",
            ),
            "field_change" if self.entity.is_none() => (
                true,
                "field_change requires condition.entity",
                "condition.entity",
                "Supply a decimal entity ID.",
            ),
            "field_change" if self.component.is_none() => (
                true,
                "field_change requires condition.component",
                "condition.component",
                "Supply a registered component ID.",
            ),
            "field_change" => (
                self.field.is_none(),
                "field_change requires condition.field",
                "condition.field",
                "Supply a component field key.",
            ),
            "event" => return Ok(()),
            other => {
                return Err(debug_err(
                    "invalid_arguments",
                    format!("unknown condition kind `{other}`"),
                    "condition.kind",
                    "Use enter_region, field_change, event, or tick.",
                ));
            }
        };
        if missing {
            return Err(debug_err("invalid_arguments", message, path, hint));
        }
        Ok(())
    }
}

fn debug_err(code: &str, msg: impl ToString, path: &str, hint: &str) -> Value {
    failure(code, msg, path, hint)
}

/// `error` of a call that runs ticks, with the tick the session stands at and how many ran.
fn progress(mut error: Value, tick: u64, ran: u64) -> Value {
    error["tick"] = json!(tick);
    error["ticks_run"] = json!(ran);
    error["mutated"] = json!(ran > 0);
    error
}

/// `debug_session` start refused because Play refuses the scene (`PreviewSession::start`),
/// with the message it always gave. A typed field refusal adds `refusal` (component, field,
/// axis, detail with its stable code, the stored JSON as got, and the detail's hint: the
/// object export issues carry) and the `entity` validation names for the same refusal.
fn start_refused(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    e: &engine_scene::SceneSdkError,
) -> Value {
    let mut error = debug_err(
        "debug_session_error",
        e,
        "debug_session",
        "Check scene validity.",
    );
    if let engine_scene::SceneSdkError::Space(refused) = e {
        // A 3D map, or a 3D prefab one of its entities uses.
        error["detail"] = json!({"code": refused.code, "path": refused.path});
        error["expected"] = json!(refused.expected);
        error["got"] = refused.got.clone();
        error["hint"] = json!(refused.hint);
    }
    if let Some(refusal) = e.field_refusal() {
        error["refusal"] = json!(engine_sprite::project::export::ExportFieldRefusal::of(
            refusal
        ));
        let message = e.to_string();
        // Play names no entity; validation judges each entity's components alike and names it.
        if let Some(id) = engine_scene::preview::validate_scene(doc, registry, prefabs, &[])
            .into_iter()
            .find(|p| p.message == message)
            .and_then(|p| p.entity)
        {
            error["entity"] = json!(id.0.to_string());
        }
    }
    error
}

pub struct DebugContext<'a> {
    pub project_root: &'a Path,
    pub scene_relative: &'a Path,
    pub doc: &'a SceneDocument,
    pub registry: &'a ComponentRegistry,
    pub prefabs: &'a PrefabRegistry,
    pub scene_revision: u64,
    pub writable: bool,
    /// Whether Studio (or `patina-mcp --host`) hosts this session's map.
    pub hosted: bool,
    /// Where pins and debugger journals are kept: the host's pin store, else
    /// `PATINA_DEBUG_DATA_ROOT` or the platform data folder.
    pub data_root: &'a Path,
}

pub fn call_session(state: &mut DebuggerState, ctx: &DebugContext<'_>, args: Value) -> ToolResult {
    let DebugContext {
        project_root,
        doc,
        registry,
        prefabs,
        scene_revision,
        ..
    } = *ctx;
    let a: SessionArgs = arguments(args)?;
    let starts = a.op == "start";
    if starts && doc.space().is_ok_and(|space| space == Space::ThreeD) {
        let (session, reply) = Session3d::start(ctx, &a)?;
        state.active = None;
        state.active_3d = Some(session);
        return Ok(reply);
    }
    if !starts
        && a.op != "stop"
        && let Some(session) = &mut state.active_3d
    {
        return session.call(ctx, &a);
    }
    match a.op.as_str() {
        "start" => {
            let hz = a.hz.unwrap_or(20);
            if !(1..=240).contains(&hz) {
                return Err(debug_err(
                    "invalid_arguments",
                    "hz must be in 1..=240",
                    "hz",
                    "Use 20 (Studio default) or 60.",
                ));
            }
            // Started here, so a scene whose data Play refuses keeps its typed refusal.
            let preview = PreviewSession::start(doc, registry, prefabs)
                .map_err(|e| start_refused(doc, registry, prefabs, &e))?;
            let active =
                IsolatedSim::with_preview(preview, doc, registry, prefabs, hz, Some(project_root))
                    .and_then(|sim| {
                        ActiveDebugSession::start(
                            project_root,
                            ctx.data_root,
                            doc,
                            prefabs,
                            sim,
                            a.frozen.unwrap_or(false),
                        )
                    })
                    .map_err(|e| {
                        debug_err(
                            "debug_session_error",
                            e,
                            "debug_session",
                            "Check scene validity.",
                        )
                    })?;
            let digest = active.sim.state_digest().map_err(|e| {
                debug_err("debug_session_error", e, "debug_session", "Retry start.")
            })?;
            let resp = json!({
                "session_id": active.session_id,
                "tick": 0,
                "hz": active.sim.hz,
                "frozen": active.frozen,
                "state_digest": digest,
                "entity_count": active.sim.preview.map.scene_to_ecs.len(),
                "scene_revision": scene_revision.to_string(),
            });
            state.active = Some(active);
            state.active_3d = None;
            Ok(resp)
        }
        "stop" => {
            let flat = state.active.take().map(|s| s.session_id);
            let stopped = flat.or(state.active_3d.take().map(|s| s.session_id));
            Ok(json!({
                "stopped": stopped.is_some(),
                "session_id": stopped,
                "scene_revision": scene_revision.to_string(),
            }))
        }
        "freeze" | "resume" => {
            let active = state.active.as_mut().ok_or_else(|| {
                debug_err(
                    "no_debug_session",
                    "No active debug session",
                    "op",
                    "Call debug_session with op=\"start\" first.",
                )
            })?;
            active.frozen = a.op == "freeze";
            let digest = active
                .sim
                .state_digest()
                .map_err(|e| debug_err("debug_session_error", e, "debug_session", "Retry."))?;
            Ok(json!({
                "session_id": active.session_id,
                "tick": active.sim.tick,
                "frozen": active.frozen,
                "state_digest": digest,
            }))
        }
        "step" => {
            let active = state.active.as_mut().ok_or_else(|| {
                debug_err(
                    "no_debug_session",
                    "No active debug session",
                    "op",
                    "Call debug_session with op=\"start\" first.",
                )
            })?;
            let ticks = a.ticks.unwrap_or(1);
            if !(1..=MAX_STEP_TICKS).contains(&ticks) {
                return Err(debug_err(
                    "invalid_arguments",
                    format!("ticks must be in 1..={MAX_STEP_TICKS}"),
                    "ticks",
                    "Step in bounded increments.",
                ));
            }
            let entity = a
                .entity
                .as_deref()
                .map(|s| decimal(s, "entity"))
                .transpose()?;
            let target = entity
                .map(SceneEntityId)
                .or_else(|| active.sim.default_actor());
            let speed = a
                .speed
                .unwrap_or_else(|| active.sim.default_speed_for(target));
            let raw_movement = a.movement.unwrap_or([0.0, 0.0]);
            let movement = if target.is_some() || !Vec2::from_array(raw_movement).is_finite() {
                raw_movement
            } else {
                [0.0, 0.0]
            };
            let input = DebugStepInput {
                entity: target.map(|id| id.0),
                movement,
                speed,
                hit: None,
            };
            let prev_events = active.sim.events.len();
            let mut digest = String::new();
            for ran in 0..ticks {
                digest = active.step_one(input.clone()).map_err(|e| {
                    let hint = "Check movement/entity args.";
                    let error = debug_err("debug_session_error", e, "step", hint);
                    active.progress(error, ran)
                })?;
            }
            let new_events: Vec<Value> = active
                .sim
                .events
                .iter()
                .skip(prev_events)
                .cloned()
                .collect();
            Ok(json!({
                "session_id": active.session_id,
                "tick": active.sim.tick,
                "max_tick": active.recorded.len(),
                "frozen": active.frozen,
                "state_digest": digest,
                "entities": active.sim.entity_summary(),
                "events": new_events,
                "dynamics": active.sim.dynamics_summary(),
                "replay_unavailable": active.replay_unavailable(),
            }))
        }
        "hit" => {
            let active = state.active.as_mut().ok_or_else(|| {
                debug_err(
                    "no_debug_session",
                    "No active debug session",
                    "op",
                    "Call debug_session with op=\"start\" first.",
                )
            })?;
            let missing = |field: &str| {
                debug_err(
                    "invalid_arguments",
                    format!("hit requires {field}"),
                    field,
                    "Send entity (a destructible), position [x, y] px, kind and amount J.",
                )
            };
            let entity = decimal(
                a.entity.as_deref().ok_or_else(|| missing("entity"))?,
                "entity",
            )?;
            let hit = DebugHit {
                entity,
                kind: a.kind.ok_or_else(|| missing("kind"))?,
                amount: a.amount.ok_or_else(|| missing("amount"))?,
                position: a.position.ok_or_else(|| missing("position"))?,
            };
            let Some((d, _)) = active.sim.destruction() else {
                return Err(debug_err(
                    "destruction.none_standing",
                    "no destructible stands in this debug session",
                    "entity",
                    "Add engine.destructible with a recipe to an entity, then start a new session.",
                ));
            };
            d.prepare(StructureId(entity), hit.kind, hit.amount, hit.position, 0)
                .map_err(|i| {
                    debug_err(
                        i.code,
                        format!("expected {}, got {}", i.expected, i.got),
                        &i.path,
                        &i.hint,
                    )
                })?;
            let prev_events = active.sim.events.len();
            let input = DebugStepInput {
                entity: None,
                movement: [0.0, 0.0],
                speed: DEFAULT_SPEED,
                hit: Some(hit),
            };
            let digest = active.step_one(input).map_err(|e| {
                let error = debug_err("debug_session_error", e, "hit", "Check the hit arguments.");
                active.progress(error, 0)
            })?;
            let new_events: Vec<Value> = active
                .sim
                .events
                .iter()
                .skip(prev_events)
                .cloned()
                .collect();
            Ok(json!({
                "session_id": active.session_id,
                "tick": active.sim.tick,
                "max_tick": active.recorded.len(),
                "frozen": active.frozen,
                "state_digest": digest,
                "events": new_events,
                "dynamics": active.sim.dynamics_summary(),
                "replay_unavailable": active.replay_unavailable(),
                "destruction": active.sim.destruction_summary(),
            }))
        }
        "step_until" => {
            let active = state.active.as_mut().ok_or_else(|| {
                debug_err(
                    "no_debug_session",
                    "No active debug session",
                    "op",
                    "Call debug_session with op=\"start\" first.",
                )
            })?;
            let cond = a.condition.ok_or_else(|| {
                debug_err(
                    "invalid_arguments",
                    "step_until requires a condition object",
                    "condition",
                    "Provide kind: enter_region, field_change, or tick.",
                )
            })?;
            cond.check()?;
            let max_ticks = a.max_ticks.unwrap_or(120);
            if !(1..=MAX_STEP_TICKS).contains(&max_ticks) {
                return Err(debug_err(
                    "invalid_arguments",
                    format!("max_ticks must be in 1..={MAX_STEP_TICKS}"),
                    "max_ticks",
                    "Keep max_ticks bounded.",
                ));
            }
            let entity = a
                .entity
                .as_deref()
                .map(|s| decimal(s, "entity"))
                .transpose()?;
            let cond_entity = cond
                .entity
                .as_deref()
                .map(|s| decimal(s, "condition.entity"))
                .transpose()?
                .map(SceneEntityId);
            // The field a field_change watches.
            let watched = |sim: &IsolatedSim| {
                sim.inspect_entity_components(cond_entity?)?
                    .get(cond.component.as_deref()?)?
                    .get(cond.field.as_deref()?)
                    .cloned()
            };
            let baseline_field = watched(&active.sim);
            let target = entity
                .map(SceneEntityId)
                .or_else(|| active.sim.default_actor());
            let speed = a
                .speed
                .unwrap_or_else(|| active.sim.default_speed_for(target));
            let raw_movement = a.movement.unwrap_or([0.0, 0.0]);
            let movement = if target.is_some() || !Vec2::from_array(raw_movement).is_finite() {
                raw_movement
            } else {
                [0.0, 0.0]
            };
            let input = DebugStepInput {
                entity: target.map(|id| id.0),
                movement,
                speed,
                hit: None,
            };
            let mut matched = false;
            let mut ticks_run = 0u64;
            let mut digest = active
                .sim
                .state_digest()
                .map_err(|e| debug_err("debug_session_error", e, "step_until", "Retry."))?;
            for _ in 0..max_ticks {
                digest = active.step_one(input.clone()).map_err(|e| {
                    let hint = "Check step arguments.";
                    let error = debug_err("debug_session_error", e, "step_until", hint);
                    active.progress(error, ticks_run)
                })?;
                ticks_run += 1;
                matched = match cond.kind.as_str() {
                    "tick" => cond.tick.is_some_and(|t| active.sim.tick >= t),
                    "enter_region" => cond_entity
                        .and_then(|id| active.sim.entity_position(id))
                        .zip(cond.min.zip(cond.max))
                        .is_some_and(|(p, (min, max))| {
                            p.x >= min[0] && p.x <= max[0] && p.y >= min[1] && p.y <= max[1]
                        }),
                    "field_change" => watched(&active.sim) != baseline_field,
                    "event" => {
                        let tick_now = active.sim.tick;
                        active
                            .sim
                            .events
                            .iter()
                            .rev()
                            .take_while(|e| e.get("tick").and_then(Value::as_u64) == Some(tick_now))
                            .any(|e| awaited(e, cond.event_kind.as_deref()))
                    }
                    // Any other kind was refused above.
                    _ => false,
                };
                if matched {
                    active.frozen = true;
                    break;
                }
            }
            Ok(json!({
                "session_id": active.session_id,
                "matched": matched,
                "tick": active.sim.tick,
                "ticks_run": ticks_run,
                "frozen": active.frozen,
                "state_digest": digest,
                "entities": active.sim.entity_summary(),
                "dynamics": active.sim.dynamics_summary(),
                "replay_unavailable": active.replay_unavailable(),
            }))
        }
        "scrub" => {
            let active = state.active.as_mut().ok_or_else(|| {
                debug_err(
                    "no_debug_session",
                    "No active debug session",
                    "op",
                    "Call debug_session with op=\"start\" first.",
                )
            })?;
            let tick = a.tick.ok_or_else(|| {
                debug_err(
                    "invalid_arguments",
                    "scrub requires tick",
                    "tick",
                    "Provide an integer tick within 0..=max_tick.",
                )
            })?;
            let digest = active.scrub_to(tick).map_err(|e| {
                debug_err("debug_scrub_error", e, "tick", "Check recorded max_tick.")
            })?;
            Ok(json!({
                "session_id": active.session_id,
                "tick": active.sim.tick,
                "max_tick": active.recorded.len(),
                "frozen": active.frozen,
                "state_digest": digest,
                "entities": active.sim.entity_summary(),
                "dynamics": active.sim.dynamics_summary(),
            }))
        }
        "inspect" => {
            let active = state.active.as_ref().ok_or_else(|| {
                debug_err(
                    "no_debug_session",
                    "No active debug session",
                    "op",
                    "Call debug_session with op=\"start\" first.",
                )
            })?;
            let digest = active
                .sim
                .state_digest()
                .map_err(|e| debug_err("debug_session_error", e, "inspect", "Retry."))?;
            let limit = usize::try_from(a.log_limit.unwrap_or(20)).unwrap_or(20);
            let skip = active.sim.events.len().saturating_sub(limit);
            let events: Vec<Value> = active.sim.events.iter().skip(skip).cloned().collect();
            let entity_detail = if let Some(s) = a.entity.as_deref() {
                let id = SceneEntityId(decimal(s, "entity")?);
                let components = active.sim.inspect_entity_components(id).ok_or_else(|| {
                    debug_err(
                        "unknown_entity",
                        format!("entity {} is not in the live debug session", id.0),
                        "entity",
                        "Inspect entities from debug_session(op=\"inspect\").",
                    )
                })?;
                Some(json!({
                    "entity": id.0.to_string(),
                    "components": components,
                }))
            } else {
                None
            };
            Ok(json!({
                "session_id": active.session_id,
                "tick": active.sim.tick,
                "max_tick": active.recorded.len(),
                "hz": active.sim.hz,
                "frozen": active.frozen,
                "state_digest": digest,
                "entities": active.sim.entity_summary(),
                "entity_detail": entity_detail,
                "dynamics_issues": active.sim.dynamics_issues(),
                "dynamics": active.sim.dynamics_summary(),
                "destruction": active.sim.destruction_summary(),
                "events": events,
                "scene_revision": scene_revision.to_string(),
            }))
        }
        "capture" => {
            let active = state.active.as_ref().ok_or_else(|| {
                debug_err(
                    "no_debug_session",
                    "No active debug session",
                    "op",
                    "Call debug_session with op=\"start\" first.",
                )
            })?;
            let entity_id = a
                .entity
                .as_deref()
                .map(|s| decimal(s, "entity"))
                .transpose()?
                .map(SceneEntityId);
            let focus = a
                .position
                .map(Vec2::from_array)
                .or_else(|| entity_id.and_then(|id| active.sim.entity_position(id)))
                .or_else(|| {
                    active
                        .sim
                        .default_focus_actor()
                        .and_then(|id| active.sim.entity_position(id))
                })
                .unwrap_or(Vec2::ZERO);
            let mut img = render_debug_preview(doc, Some(&active.sim), focus);
            annotate_center_crosshair(&mut img, [255, 96, 96, 255]);
            let png_bytes = encode_rgba_png(&img).map_err(|e| {
                debug_err("debug_capture_error", e, "capture", "Retry frame capture.")
            })?;
            let frame_sha = sha256_hex(&png_bytes);
            let digest = active
                .sim
                .state_digest()
                .map_err(|e| debug_err("debug_session_error", e, "capture", "Retry."))?;
            use base64::Engine;
            Ok(json!({
                "session_id": active.session_id,
                "tick": active.sim.tick,
                "frozen": active.frozen,
                "state_digest": digest,
                "capture_mode": "cpu_schematic_2d",
                "focus": [focus.x, focus.y],
                "width": img.width,
                "height": img.height,
                "sha256": frame_sha,
                "image": {
                    "type": "image",
                    "mimeType": "image/png",
                    "data": base64::engine::general_purpose::STANDARD.encode(png_bytes),
                }
            }))
        }
        other => Err(debug_err(
            "invalid_arguments",
            format!("unknown debug_session op `{other}`"),
            "op",
            "Use start, freeze, resume, step, step_until, scrub, inspect, capture, or stop.",
        )),
    }
}

/// Which paused moment a `debug_pins` create pins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PinSource {
    /// The paused Studio Play tick the person sees, through Studio's own pin function.
    StudioPlay,
    /// This session's isolated debugger (`debug_session`), or the map at tick 0 without one.
    DebugSession,
}

/// `debug_pins` arguments, checked before anything is read or written ([`Self::parse`]).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PinArgs {
    pub(crate) op: String,
    pub(crate) source: Option<PinSource>,
    id: Option<String>,
    note: Option<String>,
    category: Option<PinCategory>,
    entity: Option<String>,
    position: Option<[f32; 2]>,
    expected_tick: Option<String>,
    dry_run: Option<bool>,
    ignore_scene_fingerprint: Option<bool>,
    /// The `pins_revision` the caller read: required by trash, restore, undo and redo.
    expected_pins_revision: Option<String>,
    /// The history entry an undo or redo takes.
    entry: Option<String>,
    /// Whether list also lists the pins in Trash.
    include_trashed: Option<bool>,
}

/// The ops that change pins already made, through the pin history.
const HISTORY_OPS: [&str; 4] = ["trash", "restore", "undo", "redo"];

/// The most undo and redo steps a list names, newest first.
const LISTED_STEPS: usize = 16;

fn pin_invalid(path: &str, message: &str, hint: &str) -> Value {
    debug_err("invalid_arguments", message, path, hint)
}

/// A write refused to a session without the write grant.
pub(crate) fn pin_permission_denied() -> Value {
    debug_err(
        "permission_denied",
        "Changing a world-comment pin requires --write",
        "op",
        "Start patina-mcp with --write to create, edit, trash, restore, undo or redo pins; a dry run needs only read.",
    )
}

/// The paused tick an agent read, as `display.studio.play.recording.tick` gives it.
fn expected_tick(tick: &str) -> Result<u64, Value> {
    decimal(tick, "expected_tick").map_err(|_| {
        let mut e = pin_invalid(
            "expected_tick",
            "expected_tick must be a canonical unsigned decimal string",
            "Send display.studio.play.recording.tick from viewport as read.",
        );
        e["expected"] = json!("a decimal u64 such as \"61\"");
        e["got"] = json!(tick);
        e
    })
}

/// The `pins_revision` an agent read, as `debug_pins` list gives it.
fn expected_pins_revision(revision: &str) -> Result<u64, Value> {
    decimal(revision, "expected_pins_revision").map_err(|_| {
        let mut e = pin_invalid(
            "expected_pins_revision",
            "expected_pins_revision must be a canonical unsigned decimal string",
            "Send pins_revision from debug_pins list as read.",
        );
        e["expected"] = json!("a decimal u64 such as \"3\"");
        e["got"] = json!(revision);
        e
    })
}

/// The trimmed note of a create or edit: 1 to [`MAX_NOTE_BYTES`] bytes, on every door.
fn pin_note(note: &str) -> Result<&str, Value> {
    let note = note.trim();
    if note.is_empty() || note.len() > MAX_NOTE_BYTES {
        let mut e = pin_invalid(
            "note",
            "A pin note must be 1 to 4096 bytes after trimming",
            "Describe the observed issue in at most 4096 bytes.",
        );
        e["expected"] = json!("1..=4096 bytes after trimming");
        e["got"] = json!(format!("{} bytes", note.len()));
        return Err(e);
    }
    Ok(note)
}

impl PinArgs {
    /// Parse and check `args`: each argument is refused, with its path, where its op or source
    /// does not take it.
    pub(crate) fn parse(args: Value) -> Result<Self, Value> {
        let a: Self = arguments(args)?;
        let create = a.op == "create";
        if a.source.is_some() && !create {
            return Err(pin_invalid(
                "source",
                "source applies to create only",
                "Drop source, or use op create.",
            ));
        }
        let history = HISTORY_OPS.contains(&a.op.as_str());
        let step = matches!(a.op.as_str(), "undo" | "redo");
        if a.dry_run == Some(true) && !a.writes() {
            return Err(pin_invalid(
                "dry_run",
                "dry_run applies to create, edit, trash, restore, undo and redo",
                "Drop dry_run; this op changes nothing.",
            ));
        }
        match (&a.expected_pins_revision, history || a.op == "edit") {
            (Some(_), false) => {
                return Err(pin_invalid(
                    "expected_pins_revision",
                    "expected_pins_revision applies to edit, trash, restore, undo and redo",
                    "Drop expected_pins_revision; this op changes no pin.",
                ));
            }
            (Some(revision), true) => {
                expected_pins_revision(revision)?;
            }
            (None, true) if history => {
                let mut e = pin_invalid(
                    "expected_pins_revision",
                    &format!("{} requires expected_pins_revision", a.op),
                    "Read debug_pins list and send its pins_revision.",
                );
                e["expected"] = json!("decimal pins_revision from list");
                e["got"] = json!("omitted");
                return Err(e);
            }
            _ => {}
        }
        if let Some(entry) = &a.entry {
            if !step {
                return Err(pin_invalid(
                    "entry",
                    "entry applies to undo and redo",
                    "Drop entry, or use op undo or redo.",
                ));
            }
            decimal(entry, "entry")?;
        }
        if a.include_trashed.is_some() && a.op != "list" {
            return Err(pin_invalid(
                "include_trashed",
                "include_trashed applies to list",
                "Drop include_trashed, or use op list.",
            ));
        }
        if step && a.id.is_some() {
            return Err(pin_invalid(
                "id",
                &format!("{} takes a history step, not a pin ID", a.op),
                "Drop id; name the step with entry, from debug_pins list's undo or redo.",
            ));
        }
        if history {
            if !step && a.id.is_none() {
                return Err(pin_invalid(
                    "id",
                    &format!("{} requires id", a.op),
                    "Supply a DBG-* pin ID from debug_pins list.",
                ));
            }
            for (given, path) in [
                (a.note.is_some(), "note"),
                (a.category.is_some(), "category"),
                (a.entity.is_some(), "entity"),
                (a.position.is_some(), "position"),
                (
                    a.ignore_scene_fingerprint.is_some(),
                    "ignore_scene_fingerprint",
                ),
            ] {
                if given {
                    return Err(pin_invalid(
                        path,
                        &format!("{path} does not apply to {}", a.op),
                        "Drop it: trash and restore take id, undo and redo an optional entry, each with expected_pins_revision; edit changes a note or category.",
                    ));
                }
            }
        }
        let live = a.source == Some(PinSource::StudioPlay);
        if a.expected_tick.is_some() && !live {
            return Err(pin_invalid(
                "expected_tick",
                "expected_tick applies to a studio_play create",
                "Send source studio_play with expected_tick, or drop expected_tick.",
            ));
        }
        if let Some(tick) = &a.expected_tick {
            expected_tick(tick)?;
        }
        if let Some(entity) = &a.entity {
            decimal(entity, "entity")?;
        }
        if live {
            for (given, path) in [
                (a.position.is_some(), "position"),
                (a.id.is_some(), "id"),
                (
                    a.ignore_scene_fingerprint.is_some(),
                    "ignore_scene_fingerprint",
                ),
            ] {
                if given {
                    return Err(pin_invalid(
                        path,
                        &format!("{path} does not apply to a studio_play pin"),
                        "Pin a scene object by entity, or the Preview player with no entity.",
                    ));
                }
            }
        }
        if create || a.note.is_some() {
            pin_note(a.note.as_deref().unwrap_or(""))?;
        }
        Ok(a)
    }

    /// Whether the op changes a pin: create, edit, trash, restore, undo or redo.
    pub(crate) fn writes(&self) -> bool {
        matches!(self.op.as_str(), "create" | "edit") || HISTORY_OPS.contains(&self.op.as_str())
    }

    /// The checked `expected_pins_revision`, when sent.
    fn expected_revision(&self) -> Result<Option<u64>, Value> {
        self.expected_pins_revision
            .as_deref()
            .map(expected_pins_revision)
            .transpose()
    }

    pub(crate) fn dry_run(&self) -> bool {
        self.dry_run == Some(true)
    }

    /// The Studio Play pin this asks for, without its actor; `None` for any other call.
    pub(crate) fn live(&self) -> Result<Option<crate::embed::LivePinCall<'_>>, Value> {
        if self.op != "create" || self.source != Some(PinSource::StudioPlay) {
            return Ok(None);
        }
        Ok(Some(crate::embed::LivePinCall {
            entity: self
                .entity
                .as_deref()
                .map(|s| decimal(s, "entity"))
                .transpose()?,
            note: pin_note(self.note.as_deref().unwrap_or(""))?,
            category: self.category.unwrap_or_default(),
            expected_tick: self
                .expected_tick
                .as_deref()
                .map(expected_tick)
                .transpose()?,
            dry_run: self.dry_run(),
            actor: "",
        }))
    }
}

/// `debug_pins`' current-catalogue schema: the legacy one, which the single-page `tools/list`
/// keeps byte for byte, plus the history ops and their fields. The server checks arguments
/// itself ([`PinArgs::parse`]), so a client of either schema can send every op.
pub(crate) fn extend_pins_schema(input: &mut Value) {
    let properties = &mut input["properties"];
    properties["op"]["enum"] = json!([
        "list",
        "read",
        "create",
        "edit",
        "export_zip",
        "verify_replay",
        "trash",
        "restore",
        "undo",
        "redo"
    ]);
    properties["expected_pins_revision"] = crate::schema::decimal();
    properties["entry"] = crate::schema::decimal();
    properties["include_trashed"] = json!({"type": "boolean"});
}

/// A pin in Trash refuses `pin_trashed` here: export and replay take live pins only.
fn refuse_trashed(data_root: &Path, project_root: &Path, id: &str) -> Result<(), Value> {
    match locate_project_pin(data_root, project_root, id) {
        Ok(PinPlace::Trashed(_)) => Err(pin_store::in_trash(id).wire()),
        _ => Ok(()),
    }
}

/// Up to [`LISTED_STEPS`] of `stack`, newest first, as an agent names them.
fn listed_steps(stack: &[PinEntry]) -> Vec<Value> {
    stack
        .iter()
        .rev()
        .take(LISTED_STEPS)
        .map(|e| e.reference().wire())
        .collect()
}

/// The answer to a pin change: the pin as the change leaves it, and what the change was.
fn pin_change(op: &str, actor: &str, outcome: PinOutcome) -> Value {
    let command = outcome.command.id();
    let mut out = pin_summary(&outcome.pin, outcome.trashed);
    out["mutated"] = json!(!outcome.dry_run);
    out["dry_run"] = json!(outcome.dry_run);
    out["op"] = json!(op);
    out["command"] = json!(command);
    out["tier"] = json!(engine_scene::tier::of_change(command).as_str());
    out["entry"] = json!(outcome.entry.map(|e| e.to_string()));
    out["actor"] = json!(actor);
    out["pins_revision"] = json!(outcome.revision.to_string());
    out["label"] = json!(outcome.label);
    if let Some(before) = &outcome.before {
        out["before"] = json!({"note": before.note, "category": before.category.label()});
    }
    if let Some(step) = &outcome.step {
        let key = if op == "undo" { "undone" } else { "redone" };
        out[key] = step.wire();
    }
    out
}

fn pin_summary(stored: &StoredPin, trashed: bool) -> Value {
    json!({
        "id": stored.comment.comment_id,
        "session_id": stored.comment.session_id,
        "created_at_utc": stored.comment.created_at_utc,
        "category": stored.comment.category.label(),
        "note": stored.comment.note,
        "tick": stored.comment.paused_at_fixed_tick,
        "plane_xy": stored.comment.pin.plane_xy,
        "tile_coord": stored.comment.pin.tile_coord,
        "studio_scene": stored.comment.studio_scene,
        "has_replay": stored.has_replay(),
        "trashed": trashed,
    })
}

/// Answers a `debug_pins` call. Every pin it writes is recorded in `pins`, the history this
/// session shares: Studio's own when Studio lends it the map, else this session's.
pub(crate) fn call_pins(
    state: &mut DebuggerState,
    ctx: &DebugContext<'_>,
    pins: &mut PinHistory,
    actor: &str,
    a: PinArgs,
) -> ToolResult {
    let DebugContext {
        project_root,
        scene_relative,
        doc,
        registry,
        prefabs,
        writable,
        hosted,
        data_root,
        ..
    } = *ctx;
    let dry_run = a.dry_run();
    match a.op.as_str() {
        "list" => {
            let unreadable =
                |e| debug_err("debug_pin_error", e, "debug_pins", "Check local data root.");
            let live = list_project_pins(data_root, project_root).map_err(unreadable)?;
            let mut out = json!({
                "pins": live.iter().map(|p| pin_summary(p, false)).collect::<Vec<_>>(),
                "pins_revision": pins.revision().to_string(),
                "undo": listed_steps(pins.undo_entries()),
                "redo": listed_steps(pins.redo_entries()),
            });
            if a.include_trashed == Some(true) {
                let trashed = list_trashed_pins(data_root, project_root).map_err(unreadable)?;
                out["trashed"] = trashed.iter().map(|p| pin_summary(p, true)).collect();
            }
            Ok(out)
        }
        "read" => {
            let id = a.id.as_deref().ok_or_else(|| {
                debug_err(
                    "invalid_arguments",
                    "read requires id",
                    "id",
                    "Supply a DBG-* pin ID.",
                )
            })?;
            let (stored, trashed) = find_project_pin(data_root, project_root, id)
                .map(|p| (p, false))
                .or_else(|e| {
                    find_trashed_pin(data_root, project_root, id)
                        .map(|p| (p, true))
                        .map_err(|_| e)
                })
                .map_err(|e| {
                    debug_err(
                        "pin_not_found",
                        e,
                        "id",
                        "Call debug_pins(op=\"list\") first.",
                    )
                })?;
            Ok(json!({
                "id": stored.comment.comment_id,
                "comment_dir": stored.comment_dir.display().to_string(),
                "has_replay": stored.has_replay(),
                "trashed": trashed,
                "comment": stored.comment,
            }))
        }
        "create" => {
            match a.source {
                // Answered between lends by the program that plays the map, when there is one.
                Some(PinSource::StudioPlay) => {
                    return Err(crate::embed::studio_play_unavailable(if hosted {
                        "host without Play pins"
                    } else {
                        "standalone"
                    }));
                }
                None if hosted => {
                    return Err(json!({
                        "code":"source_required", "path":"source", "mutated":false,
                        "message":"Studio shares this map: choose which paused moment to pin.",
                        "expected":"studio_play or debug_session", "got":"omitted",
                        "hint":"Send source studio_play to pin the paused Studio Play tick the person sees, or debug_session for this session's isolated debugger."
                    }));
                }
                _ => {}
            }
            if !writable && !dry_run {
                return Err(pin_permission_denied());
            }
            let note = pin_note(a.note.as_deref().unwrap_or(""))?;
            let entity_id = a
                .entity
                .as_deref()
                .map(|s| decimal(s, "entity"))
                .transpose()?
                .map(SceneEntityId);
            let category = a.category.unwrap_or_default();
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            let (session_dir, session_id, tick, xy, replay_unavailable) = if let Some(active) =
                &state.active
            {
                let pos = a
                    .position
                    .map(Vec2::from_array)
                    .or_else(|| entity_id.and_then(|id| active.sim.entity_position(id)))
                    .or_else(|| {
                        active
                            .sim
                            .default_focus_actor()
                            .and_then(|id| active.sim.entity_position(id))
                    })
                    .unwrap_or(Vec2::ZERO);
                let ended = active.replay_unavailable();
                let replay_err = ended.map(|why| format!("{why}; pin contains screenshot only."));
                (
                    active.session_dir.clone(),
                    active.session_id.clone(),
                    active.sim.tick,
                    pos,
                    replay_err,
                )
            } else {
                let prefix = studio_project_prefix(project_root);
                let sid = format!("{prefix}{}-{}", now.as_nanos(), std::process::id());
                let sdir = data_root.join("debug-sessions").join(&sid);
                let pos = a
                    .position
                    .map(Vec2::from_array)
                    .or_else(|| {
                        entity_id.and_then(|id| {
                            doc.entities.get(&id).and_then(|rec| {
                                rec.components.get("engine.transform").and_then(|tf| {
                                    let arr = tf.get("xy")?.as_array()?;
                                    Some(Vec2::new(
                                        arr.first()?.as_f64()? as f32,
                                        arr.get(1)?.as_f64()? as f32,
                                    ))
                                })
                            })
                        })
                    })
                    .unwrap_or(Vec2::ZERO);
                (
                    sdir,
                    sid,
                    0,
                    pos,
                    Some("Pinned without an active recorded debug session.".to_owned()),
                )
            };
            let ts = doc.tile_size.max(1) as f32;
            let tile_coord = (xy / ts).floor().as_ivec2().to_array();
            if dry_run {
                return Ok(json!({
                    "mutated": false,
                    "dry_run": true,
                    "source": "debug_session",
                    "op": "create",
                    "command": PinCommand::Create.id(),
                    "tier": "write",
                    // As every change's dry run: nothing is recorded, and no ID is chosen yet.
                    "entry": null,
                    "trashed": false,
                    "label": null,
                    "actor": actor,
                    "pins_revision": pins.revision().to_string(),
                    "id": null,
                    "session_id": state.active.as_ref().map(|_| &session_id),
                    "tick": tick,
                    "category": category.label(),
                    "note": note,
                    "plane_xy": xy.to_array(),
                    "tile_coord": tile_coord,
                    "has_replay": replay_unavailable.is_none(),
                    "replay_unavailable": replay_unavailable,
                }));
            }
            // A full pin counter refuses before anything is rendered or written.
            pins.next_revision().map_err(Value::from)?;
            let clean = render_debug_preview(doc, state.active.as_ref().map(|s| &s.sim), xy);
            let size = UVec2::new(clean.width, clean.height);
            let mut res = engine_core::Resources::new();
            res.insert(ViewportConfig {
                internal_size: size,
                ..Default::default()
            });
            let mut world = World::new();
            let _ = &mut world;
            let mut resolved = unproject_2d_pin(
                &world,
                &res,
                &Default::default(),
                Vec2::new(PREVIEW_W as f32 * 0.5, PREVIEW_H as f32 * 0.5),
                None,
            );
            resolved.plane_xy = Some(xy.to_array());
            resolved.foot_contact_xy = Some(xy.to_array());
            resolved.world_xyh = Some(xy.extend(0.0).to_array());
            resolved.tile_coord = Some(tile_coord);
            let saved = write_studio_pin_bundle(
                WritePinBundleArgs {
                    session_dir: &session_dir,
                    session_id: &session_id,
                    build: BuildProvenanceV1::default(),
                    paused_at_frame: tick,
                    paused_at_fixed_tick: tick,
                    resolved_pin: &resolved,
                    camera: CameraSnapshotV1 {
                        position: xy.to_array(),
                        zoom: 1,
                        zoom_steps: 0,
                        viewport_logical_size: size.to_array(),
                        viewport_surface_size: size.to_array(),
                        viewport_scale: 1,
                        scene_density: 1,
                        rig_look_at_xyh: None,
                    },
                    category,
                    note,
                    clean_frame: &clean,
                    clipboard: &MemoryClipboard::default(),
                },
                StudioSceneRef {
                    map: scene_relative.to_string_lossy().replace('\\', "/"),
                    scene_entity_id: entity_id.map(|id| id.0),
                    replay_unavailable,
                },
            )
            .map_err(|e| {
                debug_err(
                    "debug_pin_error",
                    e,
                    "create",
                    "Check local data permissions.",
                )
            })?;
            let stored = StoredPin {
                comment_dir: saved.comment_dir,
                session_dir: saved.session_dir,
                comment: saved.comment,
            };
            let (revision, entry) = pins
                .record_create(actor, PinCommand::Create, &stored)
                .map_err(Value::from)?;
            Ok(json!({
                "mutated": true,
                "dry_run": false,
                "source": "debug_session",
                "op": "create",
                "command": PinCommand::Create.id(),
                "tier": "write",
                "entry": entry.to_string(),
                "actor": actor,
                "pins_revision": revision.to_string(),
                "trashed": false,
                "label": create_label(&stored.comment),
                "id": stored.comment.comment_id,
                "session_id": stored.comment.session_id,
                "tick": stored.comment.paused_at_fixed_tick,
                "category": stored.comment.category.label(),
                "note": stored.comment.note,
                "plane_xy": stored.comment.pin.plane_xy,
                "tile_coord": stored.comment.pin.tile_coord,
                "has_replay": stored.has_replay(),
                "artifacts": stored.comment.artifacts,
            }))
        }
        "edit" => {
            if !writable && !dry_run {
                return Err(pin_permission_denied());
            }
            let id = a.id.as_deref().ok_or_else(|| {
                debug_err(
                    "invalid_arguments",
                    "edit requires id",
                    "id",
                    "Supply a DBG-* pin ID.",
                )
            })?;
            let call = PinCall {
                data_root,
                project_root,
                actor,
                expected_revision: a.expected_revision()?,
                dry_run,
            };
            let updated = pins
                .edit(&call, id, a.note.as_deref(), a.category)
                .map_err(Value::from)?;
            Ok(pin_change("edit", actor, updated))
        }
        op @ ("trash" | "restore" | "undo" | "redo") => {
            if !writable && !dry_run {
                return Err(pin_permission_denied());
            }
            let call = PinCall {
                data_root,
                project_root,
                actor,
                expected_revision: a.expected_revision()?,
                dry_run,
            };
            let target = match a.entry.as_deref() {
                Some(entry) => PinTarget::Entry(decimal(entry, "entry")?),
                None => PinTarget::NewestBy(actor),
            };
            // `parse` requires id for trash and restore.
            let id = a.id.as_deref().unwrap_or_default();
            let outcome = match op {
                "trash" => pins.trash(&call, id),
                "restore" => pins.restore(&call, id),
                "undo" => pins.undo(&call, target),
                _ => pins.redo(&call, target),
            }
            .map_err(Value::from)?;
            Ok(pin_change(op, actor, outcome))
        }
        "export_zip" => {
            if !writable {
                return Err(debug_err(
                    "permission_denied",
                    "Exporting a debug ZIP bundle requires --write",
                    "op",
                    "Start patina-mcp with --write to export bundles.",
                ));
            }
            let id = a.id.as_deref().ok_or_else(|| {
                debug_err(
                    "invalid_arguments",
                    "export_zip requires id",
                    "id",
                    "Supply a DBG-* pin ID.",
                )
            })?;
            refuse_trashed(data_root, project_root, id)?;
            let receipt = export_project_pin_zip(data_root, project_root, id).map_err(|e| {
                debug_err(
                    "debug_export_error",
                    e,
                    "id",
                    "Ensure the pin exists and passes privacy allow-list checks.",
                )
            })?;
            Ok(json!({
                "id": id,
                "zip_path": receipt.zip_path.display().to_string(),
                "zip_bytes": receipt.zip_bytes,
                "zip_sha256": receipt.sha256,
                "included_files": receipt.included_files,
            }))
        }
        "verify_replay" => {
            let id = a.id.as_deref().ok_or_else(|| {
                debug_err(
                    "invalid_arguments",
                    "verify_replay requires id",
                    "id",
                    "Supply a DBG-* pin ID.",
                )
            })?;
            refuse_trashed(data_root, project_root, id)?;
            let stored = find_project_pin(data_root, project_root, id).map_err(|e| {
                debug_err(
                    "pin_not_found",
                    e,
                    "id",
                    "Call debug_pins(op=\"list\") first.",
                )
            })?;
            if !stored.has_replay() {
                return Err(debug_err(
                    "replay_unavailable",
                    "This pin does not include a recorded replay journal",
                    "id",
                    "Pin while an active debug_session is recording.",
                ));
            }
            let ignore_fp = a.ignore_scene_fingerprint.unwrap_or(false);
            if stored.is_studio_play() {
                let studio_bin = resolve_studio_binary().ok_or_else(|| {
                    debug_err(
                        "studio_binary_missing",
                        "Could not locate patina-studio to replay a Studio Play pin",
                        "verify_replay",
                        "Build or bundle patina-studio alongside patina-mcp, or set PATINA_STUDIO_BIN.",
                    )
                })?;
                // The map the pin was recorded on, as the dock's Verify replay opens it, not
                // the map this session is attached to.
                let scene_path = studio_pin_map(project_root, scene_relative, &stored);
                let mut cmd = std::process::Command::new(&studio_bin);
                cmd.arg("--verify-replay")
                    .arg(&stored.comment_dir)
                    .arg("--project")
                    .arg(project_root)
                    .arg("--scene")
                    .arg(&scene_path)
                    .arg("--json");
                if ignore_fp {
                    cmd.arg("--ignore-project-digest");
                }
                let out = cmd.output().map_err(|e| {
                    debug_err(
                        "debug_replay_error",
                        format!("Failed launching {}: {e}", studio_bin.display()),
                        "verify_replay",
                        "Ensure patina-studio is executable.",
                    )
                })?;
                let stdout = String::from_utf8_lossy(&out.stdout);
                let mut parsed: Value = serde_json::from_str(stdout.trim()).map_err(|e| {
                    debug_err(
                        "debug_replay_error",
                        format!(
                            "Invalid JSON from patina-studio --verify-replay ({e}): {}",
                            String::from_utf8_lossy(&out.stderr).trim()
                        ),
                        "verify_replay",
                        "Update patina-studio and patina-mcp to the same build.",
                    )
                })?;
                if let Some(obj) = parsed.as_object_mut() {
                    obj.insert("id".into(), json!(id));
                    obj.insert("adapter".into(), json!("studio_play_v1"));
                    obj.insert("digest_interval".into(), json!(DIGEST_INTERVAL));
                }
                return Ok(parsed);
            }
            let current_fp = scene_fingerprint(doc, prefabs).map_err(|e| {
                debug_err("debug_replay_error", e, "scene", "Could not hash scene.")
            })?;
            let res = replay_isolated_pin(
                &stored,
                IsolatedScene {
                    doc,
                    registry,
                    prefabs,
                    project_root,
                },
                (!ignore_fp).then_some(current_fp.as_str()),
                &JobCancelToken::new(),
            );
            let focus = stored
                .comment
                .pin
                .plane_xy
                .map(Vec2::from_array)
                .unwrap_or(Vec2::ZERO);
            match res {
                Ok((sim, report)) => {
                    let digest = sim.state_digest().map_err(|e| {
                        debug_err("debug_replay_error", e, "verify_replay", "Retry.")
                    })?;
                    let current_frame = render_debug_preview(doc, Some(&sim), focus);
                    let screenshot_diff = diff_against_saved_png(
                        &stored.comment_dir.join("frame_clean.png"),
                        &current_frame,
                    );
                    Ok(json!({
                        "id": id,
                        "adapter": "isolated_preview_v1",
                        "verified": true,
                        "simulated_ticks": report.simulated_ticks,
                        "verified_checkpoints": report.verified_checkpoints,
                        "digest_interval": DIGEST_INTERVAL,
                        "state_digest": digest,
                        "screenshot_diff": screenshot_diff,
                        "entities": sim.entity_summary(),
                    }))
                }
                Err(msg) => {
                    let first_divergent_tick = parse_divergent_tick(&msg);
                    let current_frame = render_debug_preview(doc, None, focus);
                    let screenshot_diff = diff_against_saved_png(
                        &stored.comment_dir.join("frame_clean.png"),
                        &current_frame,
                    );
                    Ok(json!({
                        "id": id,
                        "adapter": "isolated_preview_v1",
                        "verified": false,
                        "first_divergent_tick": first_divergent_tick,
                        "screenshot_diff": screenshot_diff,
                        "reason": msg,
                    }))
                }
            }
        }
        other => Err(debug_err(
            "invalid_arguments",
            format!("unknown debug_pins op `{other}`"),
            "op",
            "Use list, read, create, edit, export_zip, verify_replay, trash, restore, undo or redo.",
        )),
    }
}

fn annotate_center_crosshair(img: &mut RgbaImage, color: [u8; 4]) {
    let cx = img.width / 2;
    let cy = img.height / 2;
    let arm = 6u32;
    for dx in cx.saturating_sub(arm)..=(cx + arm).min(img.width.saturating_sub(1)) {
        let i = ((cy * img.width + dx) * 4) as usize;
        if i + 4 <= img.rgba8.len() {
            img.rgba8[i..i + 4].copy_from_slice(&color);
        }
    }
    for dy in cy.saturating_sub(arm)..=(cy + arm).min(img.height.saturating_sub(1)) {
        let i = ((dy * img.width + cx) * 4) as usize;
        if i + 4 <= img.rgba8.len() {
            img.rgba8[i..i + 4].copy_from_slice(&color);
        }
    }
}

fn encode_rgba_png(img: &RgbaImage) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, img.width, img.height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer
        .write_image_data(&img.rgba8)
        .map_err(|e| e.to_string())?;
    drop(writer);
    Ok(out)
}

fn diff_against_saved_png(saved_path: &Path, current: &RgbaImage) -> Option<Value> {
    let file = File::open(saved_path).ok()?;
    let decoder = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    if info.width != current.width || info.height != current.height {
        return Some(json!({
            "identical": false,
            "size_mismatch": true,
            "saved_size": [info.width, info.height],
            "current_size": [current.width, current.height],
        }));
    }
    let bytes = &buf[..info.buffer_size()];
    if bytes.len() != current.rgba8.len() {
        return None;
    }
    let mut changed = 0u64;
    let total = u64::from(current.width) * u64::from(current.height);
    for (a, b) in bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(current.rgba8.as_chunks::<4>().0)
    {
        if a != b {
            changed += 1;
        }
    }
    Some(json!({
        "identical": changed == 0,
        "changed_pixels": changed,
        "total_pixels": total,
    }))
}

/// The map a Studio Play pin replays against: the one it was recorded on, under the project
/// root, as the dock's Verify replay opens it; `session_scene` only for a pin naming none.
fn studio_pin_map(project_root: &Path, session_scene: &Path, stored: &StoredPin) -> PathBuf {
    stored.comment.studio_scene.as_ref().map_or_else(
        || project_root.join(session_scene),
        |scene| project_root.join(&scene.map),
    )
}

/// The map, components, prefabs and project an isolated debugger pin replays against.
#[derive(Clone, Copy)]
pub(crate) struct IsolatedScene<'a> {
    pub(crate) doc: &'a SceneDocument,
    pub(crate) registry: &'a ComponentRegistry,
    pub(crate) prefabs: &'a PrefabRegistry,
    pub(crate) project_root: &'a Path,
}

/// An isolated replay that stops at its next tick once `cancel` is cancelled.
struct Stoppable<'a> {
    sim: IsolatedSim,
    cancel: &'a JobCancelToken,
}

impl ReplayGame for Stoppable<'_> {
    fn step(&mut self, tick: u64, input: &Value, intents: &[Value]) -> Result<(), String> {
        if self.cancel.is_cancelled() {
            return Err(REPLAY_CANCELLED.into());
        }
        self.sim.step(tick, input, intents)
    }

    fn canonical_state(&self) -> Result<Value, String> {
        self.sim.canonical_state()
    }
}

/// Replays an isolated debugger pin (`isolated_preview_v1`) against `scene`, checking every
/// state digest. With `fingerprint`, a scene that differs from the recorded one refuses before
/// tick 1. `debug_pins` `verify_replay` and the Comments dock's Verify replay
/// ([`crate::embed::verify_isolated_pin`]) both run it, so a pin gets one verdict.
fn replay_isolated_pin(
    stored: &StoredPin,
    scene: IsolatedScene<'_>,
    fingerprint: Option<&str>,
    cancel: &JobCancelToken,
) -> Result<(IsolatedSim, ReplayReport), String> {
    let (replayed, report) = replay::verify_pin(
        &stored.comment_dir,
        Some(&stored.session_dir),
        |header, save| {
            if cancel.is_cancelled() {
                return Err(REPLAY_CANCELLED.into());
            }
            let adapter = save.get("mcp_adapter").and_then(Value::as_str);
            if adapter != Some("isolated_preview_v1") {
                return Err(format!(
                    "Unsupported replay adapter `{}`",
                    adapter.unwrap_or("unknown")
                ));
            }
            let recorded_fp = save.get("mcp_scene_digest").and_then(Value::as_str);
            if let Some(current) = fingerprint
                && recorded_fp != Some(current)
            {
                return Err(format!(
                    "Scene fingerprint changed before tick 1 (expected {}, got {current})",
                    recorded_fp.unwrap_or("missing"),
                ));
            }
            let sim = IsolatedSim::new(
                scene.doc,
                scene.registry,
                scene.prefabs,
                header.fixed_hz,
                Some(scene.project_root),
            )?;
            Ok(Stoppable { sim, cancel })
        },
    )?;
    Ok((replayed.sim, report))
}

/// [`replay_isolated_pin`] for the Comments dock: the scene's fingerprint is checked, and the
/// replayed final state digest is returned with the report.
pub(crate) fn verify_isolated_pin(
    stored: &StoredPin,
    scene: IsolatedScene<'_>,
    cancel: &JobCancelToken,
) -> Result<(String, ReplayReport), String> {
    let fingerprint = scene_fingerprint(scene.doc, scene.prefabs)?;
    let (sim, report) = replay_isolated_pin(stored, scene, Some(&fingerprint), cancel)?;
    Ok((sim.state_digest()?, report))
}

pub(crate) fn resolve_studio_binary() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("PATINA_STUDIO_BIN").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let name = format!("patina-studio{}", std::env::consts::EXE_SUFFIX);
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        for candidate in [dir.join(&name), dir.join("..").join(&name)] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn parse_divergent_tick(msg: &str) -> Option<u64> {
    let rest = msg.split("diverged at tick ").nth(1)?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::EntityRecord;

    /// A map with a body at 16, 16 and one past the range collision covers, which cannot move.
    fn with_a_lost_entity() -> (ComponentRegistry, PrefabRegistry, SceneDocument) {
        let mut registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::new();
        engine_scene::starter::register_starter_pack(&mut registry, &mut prefabs);
        let mut doc = SceneDocument::new_template("Lost", 32);
        for (id, x) in [(1, 16.0), (2, 1.0e12)] {
            let id = SceneEntityId(id);
            let place = ("engine.transform".to_owned(), json!({"xy":[x,16.0]}));
            let record = EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components: [place].into(),
            };
            doc.entities.insert(id, record);
        }
        doc.next_entity_id = 3;
        (registry, prefabs, doc)
    }

    fn walk(entity: u64) -> DebugStepInput {
        DebugStepInput {
            entity: Some(entity),
            movement: [1.0, 0.0],
            speed: DEFAULT_SPEED,
            hit: None,
        }
    }

    /// A step that fails changes neither the tick, the world nor the ticks recorded after it.
    #[test]
    fn a_failed_step_changes_nothing() {
        let (project, data) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (registry, prefabs, doc) = with_a_lost_entity();
        let begin = || {
            let sim = IsolatedSim::new(&doc, &registry, &prefabs, 20, None).unwrap();
            ActiveDebugSession::start(project.path(), data.path(), &doc, &prefabs, sim, true)
                .unwrap()
        };
        let mut active = begin();
        let digests: Vec<_> = (0..5).map(|_| active.step_one(walk(1)).unwrap()).collect();
        active.scrub_to(3).unwrap();
        for _ in 0..2 {
            let error = active.step_one(walk(2)).unwrap_err();
            assert!(error.contains("coordinate range"), "{error}");
            assert_eq!((active.sim.tick, active.recorded.len()), (3, digests.len()));
            assert_eq!(active.sim.state_digest().unwrap(), digests[2]);
            assert!(active.writer.is_ok());
        }
        assert_eq!(active.scrub_to(5).unwrap(), digests[4]);
        active.scrub_to(3).unwrap();
        assert_eq!(active.step_one(walk(1)).unwrap(), digests[3]);
        assert_eq!(active.recorded.len(), 4);
    }

    /// A refused argument costs no replay. A world that failed halfway and cannot be made again
    /// keeps its events and steps no further, until a scrub mends it.
    #[test]
    fn a_session_that_cannot_go_back_says_so() {
        let (project, data) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (registry, prefabs, doc) = with_a_lost_entity();
        let sim = IsolatedSim::new(&doc, &registry, &prefabs, 20, None).unwrap();
        let mut active =
            ActiveDebugSession::start(project.path(), data.path(), &doc, &prefabs, sim, true)
                .unwrap();
        for _ in 0..2 {
            active.step_one(walk(1)).unwrap();
        }
        let event = json!({"tick":2,"kind":"seen"});
        active.sim.push_event(event.clone());
        // As when a structure file changed on disk: the first tick no longer comes out the same.
        let first = std::mem::replace(&mut active.recorded[0].digest, "other".into());
        let mut backwards = walk(1);
        backwards.speed = -1.0;
        let error = active.step_one(backwards).unwrap_err();
        assert!(error.contains("non-negative"), "{error}");
        assert_eq!(active.sim.events.back(), Some(&event));
        active.step_one(walk(1)).unwrap();

        active.sim.push_event(json!({"tick":4,"kind":"seen"}));
        active.sim.tick = 4;
        let error = active.go_back(3, "It stopped halfway".into());
        assert!(error.contains("diverged at tick 1"), "{error}");
        assert_eq!(active.sim.events.back(), Some(&event));
        assert_eq!(active.sim.tick, 3);
        assert_eq!(active.step_one(walk(1)).unwrap_err(), error);
        assert_eq!(active.replay_unavailable(), Some(&error));
        active.recorded[0].digest = first;
        active.scrub_to(3).unwrap();
        active.step_one(walk(1)).unwrap();
        assert_eq!(active.sim.tick, 4);
        assert!(active.replay_unavailable().is_none());
    }

    /// A journal that cannot be written ends there and says so. The tick it was of stands.
    #[test]
    fn a_failed_journal_ends_without_losing_the_tick() {
        let (project, data) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (registry, prefabs, doc) = with_a_lost_entity();
        let begin = || {
            let sim = IsolatedSim::new(&doc, &registry, &prefabs, 20, None).unwrap();
            ActiveDebugSession::start(project.path(), data.path(), &doc, &prefabs, sim, true)
                .unwrap()
        };
        let mut active = begin();
        let first = active.step_one(walk(1)).unwrap();
        // The journal of a session still at tick 0 refuses tick 2.
        active.writer = begin().writer;
        let second = active.step_one(walk(1)).unwrap();
        let ended = active.writer.as_ref().err().unwrap();
        assert!(ended.contains("could not be written"), "{ended}");
        assert_eq!(active.replay_unavailable(), Some(ended));
        let stopped = active.sim.events.back().unwrap();
        assert_eq!(stopped["kind"], "journal_stopped");
        assert!(!awaited(stopped, None) && awaited(stopped, Some("journal_stopped")));
        assert!(awaited(&json!({"kind":"trigger"}), None));
        assert_eq!((active.sim.tick, active.recorded.len()), (2, 2));
        assert_eq!(active.scrub_to(1).unwrap(), first);
        assert_eq!(active.scrub_to(2).unwrap(), second);
    }

    #[test]
    fn legacy_null_entity_journal_replays_compatibly_and_nonfinite_move_speed_is_safe() {
        let project = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let mut registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::new();
        engine_scene::starter::register_starter_pack(&mut registry, &mut prefabs);

        let mut doc = SceneDocument::new_template("LegacyPinCheck", 32);
        let mut prop_components = BTreeMap::new();
        prop_components.insert("engine.transform".to_owned(), json!({"xy": [16.0, 16.0]}));
        prop_components.insert("engine.name".to_owned(), json!({"value": "Signpost"}));
        doc.entities.insert(
            SceneEntityId(1),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(1),
                prefab: None,
                components: prop_components,
            },
        );
        let mut spawn_components = BTreeMap::new();
        spawn_components.insert("engine.transform".to_owned(), json!({"xy": [64.0, 64.0]}));
        spawn_components.insert("sample.player_spawn".to_owned(), json!({"move_speed": 4.5}));
        doc.entities.insert(
            SceneEntityId(2),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(2),
                prefab: None,
                components: spawn_components,
            },
        );
        doc.next_entity_id = 3;

        let sim = IsolatedSim::new(&doc, &registry, &prefabs, 20, Some(project.path())).unwrap();
        assert_eq!(sim.default_actor(), Some(SceneEntityId(2)));
        assert_eq!(sim.legacy_default_actor(), Some(SceneEntityId(1)));
        assert_eq!(sim.default_speed_for(Some(SceneEntityId(2))), 144.0);

        // Simulate a pre-Slice-2 pin bundle whose journal recorded `"entity": null`.
        let mut active =
            ActiveDebugSession::start(project.path(), data.path(), &doc, &prefabs, sim, true)
                .unwrap();
        let mut final_digest = String::new();
        for _ in 0..60 {
            final_digest = active
                .step_one(DebugStepInput {
                    entity: None,
                    movement: [1.0, 0.0],
                    speed: DEFAULT_SPEED,
                    hit: None,
                })
                .unwrap();
        }
        let p1 = active.sim.entity_position(SceneEntityId(1)).unwrap();
        assert!(
            (p1.x - (16.0 + 96.0 * 3.0)).abs() < 0.1 && p1.y == 16.0,
            "got {p1:?}"
        );
        assert_eq!(
            active.sim.entity_position(SceneEntityId(2)),
            Some(Vec2::new(64.0, 64.0))
        );

        let clean = render_debug_preview(&doc, Some(&active.sim), Vec2::new(64.0, 64.0));
        let size = UVec2::new(clean.width, clean.height);
        let mut res = engine_core::Resources::new();
        res.insert(ViewportConfig {
            internal_size: size,
            ..Default::default()
        });
        let world = World::new();
        let resolved = unproject_2d_pin(
            &world,
            &res,
            &Default::default(),
            Vec2::new(PREVIEW_W as f32 * 0.5, PREVIEW_H as f32 * 0.5),
            None,
        );
        let saved = write_studio_pin_bundle(
            WritePinBundleArgs {
                session_dir: &active.session_dir,
                session_id: &active.session_id,
                build: BuildProvenanceV1::default(),
                paused_at_frame: 60,
                paused_at_fixed_tick: 60,
                resolved_pin: &resolved,
                camera: CameraSnapshotV1 {
                    position: [64.0, 64.0],
                    zoom: 1,
                    zoom_steps: 0,
                    viewport_logical_size: size.to_array(),
                    viewport_surface_size: size.to_array(),
                    viewport_scale: 1,
                    scene_density: 1,
                    rig_look_at_xyh: None,
                },
                category: PinCategory::Gameplay,
                note: "Pre-Slice-2 null-entity journal",
                clean_frame: &clean,
                clipboard: &MemoryClipboard::default(),
            },
            StudioSceneRef {
                map: "scenes/main.scene.json".to_owned(),
                scene_entity_id: None,
                replay_unavailable: None,
            },
        )
        .unwrap();
        let stored = StoredPin {
            comment_dir: saved.comment_dir,
            session_dir: saved.session_dir,
            comment: saved.comment,
        };
        let (replayed_digest, report) = verify_isolated_pin(
            &stored,
            IsolatedScene {
                doc: &doc,
                registry: &registry,
                prefabs: &prefabs,
                project_root: project.path(),
            },
            &JobCancelToken::new(),
        )
        .unwrap();
        assert_eq!(replayed_digest, final_digest);
        assert_eq!(report.simulated_ticks, 60);
        assert_eq!(report.verified_checkpoints, 1);

        // Non-finite and negative PlayerSpawn.move_speed values stay finite and non-negative.
        let ecs_spawn = *active
            .sim
            .preview
            .map
            .scene_to_ecs
            .get(&SceneEntityId(2))
            .unwrap();
        for (raw, expected) in [
            (-3.0_f32, 0.0_f32),
            (f32::NAN, 0.0_f32),
            (f32::INFINITY, 0.0_f32),
            (f32::MAX, DEFAULT_SPEED),
        ] {
            active
                .sim
                .preview
                .world_mut()
                .get::<&mut PlayerSpawn>(ecs_spawn)
                .unwrap()
                .move_speed = raw;
            let computed = active.sim.default_speed_for(Some(SceneEntityId(2)));
            assert_eq!(computed, expected, "raw move_speed={raw}");
        }
    }

    #[test]
    fn isometric_direction_bits_match_two_step_normalization_and_playerless_maps_return_none() {
        let mut registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::new();
        engine_script::register_authoring(&mut registry, &mut prefabs);

        // 1. Isometric2to1 keeps main's two-step `logical_direction` + `length_squared() > 1.0`
        // normalization so existing isometric pin journals replay bit-for-bit identically.
        let mut iso = SceneDocument::new_template("IsoBits", 32);
        iso.properties
            .insert("game_projection".to_owned(), json!("isometric_2_to_1"));
        let mut sprite_components = BTreeMap::new();
        sprite_components.insert("engine.transform".to_owned(), json!({"xy": [0.0, 0.0]}));
        sprite_components.insert(
            "engine.sprite_source".to_owned(),
            json!({"source": "sprites/hero.sprite.json"}),
        );
        iso.entities.insert(
            SceneEntityId(1),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(1),
                prefab: None,
                components: sprite_components,
            },
        );
        iso.next_entity_id = 2;

        let raw = Vec2::new(1.6, 1.9);
        let projected = GridProjection::Isometric2to1.logical_direction(raw);
        assert!(projected.length_squared() > 1.0);
        let expected_dir = if projected.length_squared() > 1.0 {
            projected.normalize()
        } else {
            projected
        };
        assert_ne!(projected.x.to_bits(), expected_dir.x.to_bits());

        let speed = 8_850_192.0_f32 / 131_072.0_f32;
        let dt = 1.0_f32 / 16.0_f32;
        let snap = |d: Vec2| ((d.as_dvec2() * 256.0).round() / 256.0).as_vec2();
        let one_step_pos = snap(projected * speed * dt);
        let expected_pos = snap(expected_dir * speed * dt);
        assert_ne!(one_step_pos.x.to_bits(), expected_pos.x.to_bits());

        let project = tempfile::tempdir().unwrap();
        let root = Some(project.path());
        let mut sim = IsolatedSim::new(&iso, &registry, &prefabs, 16, root).unwrap();
        sim.apply_step(&DebugStepInput {
            entity: None,
            movement: [1.6, 1.9],
            speed,
            hit: None,
        })
        .unwrap();
        let actual_pos = sim.entity_position(SceneEntityId(1)).unwrap();
        assert_eq!(actual_pos.x.to_bits(), expected_pos.x.to_bits());
        assert_eq!(actual_pos.y.to_bits(), expected_pos.y.to_bits());

        // 2. An isometric map with only a spriteless kinematic body has `default_actor() == None`
        // (matching `StudioState::game_actor`), and an orthogonal map with only a static prop
        // also has `default_actor() == None` (matching `StudioState::start_play`).
        let mut spriteless_iso = SceneDocument::new_template("IsoPlatformOnly", 32);
        spriteless_iso
            .properties
            .insert("game_projection".to_owned(), json!("isometric_2_to_1"));
        let mut kin = BTreeMap::new();
        kin.insert("engine.transform".to_owned(), json!({"xy": [32.0, 32.0]}));
        kin.insert(
            "engine.rigid_body_2d".to_owned(),
            json!({"settings": {"id": "platform", "kind": "kinematic"}}),
        );
        spriteless_iso.entities.insert(
            SceneEntityId(1),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(1),
                prefab: None,
                components: kin,
            },
        );
        spriteless_iso.next_entity_id = 2;
        let iso_sim = IsolatedSim::new(&spriteless_iso, &registry, &prefabs, 20, root).unwrap();
        assert_eq!(iso_sim.default_actor(), None);
        assert_eq!(iso_sim.default_focus_actor(), Some(SceneEntityId(1)));

        let mut static_ortho = SceneDocument::new_template("OrthoPropOnly", 32);
        let mut prop = BTreeMap::new();
        prop.insert("engine.transform".to_owned(), json!({"xy": [16.0, 16.0]}));
        prop.insert(
            "engine.sprite_source".to_owned(),
            json!({"source": "sprites/crate.sprite.json"}),
        );
        static_ortho.entities.insert(
            SceneEntityId(1),
            EntityRecord {
                extra: Default::default(),
                id: SceneEntityId(1),
                prefab: None,
                components: prop,
            },
        );
        static_ortho.next_entity_id = 2;
        let ortho_sim = IsolatedSim::new(&static_ortho, &registry, &prefabs, 20, root).unwrap();
        assert_eq!(ortho_sim.default_actor(), None);
        assert_eq!(ortho_sim.default_focus_actor(), Some(SceneEntityId(1)));
    }
}
