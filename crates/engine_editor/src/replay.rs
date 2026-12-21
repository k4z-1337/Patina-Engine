//! Headless replay of Studio's 20 Hz play session. The caller supplies the original
//! authored scene/project. A content fingerprint detects edits before starting replay.
use crate::StudioState;
use engine_core::{Transform, jobs::JobCancelToken};
use engine_debug::replay::{
    self, JournalWriter, ReplayGame, ReplayReport, SessionHeader, canonical_digest,
};
use engine_destruction::{Issue, JournalEvent, StructureId, journal::DamageKind};
use engine_destruction_2d::runtime::Destruction2d;
use engine_physics_rapier2d::DynamicsWorld;
use engine_scene::SceneEntityId;
use glam::Vec2;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs::File, path::Path};

/// Actions reach the original PIE dispatch methods in the order they were recorded.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum StudioIntent {
    Interact {
        target: SceneEntityId,
    },
    Ui {
        target: SceneEntityId,
        verb: String,
        arg: String,
    },
    /// A hit on destructible `target` (see [`PlayHit`]).
    Hit {
        target: SceneEntityId,
        kind: DamageKind,
        amount: f32,
        position: [f32; 2],
    },
}

/// `amount` joules of `kind` on destructible `target` at world pixel `position`, in Play.
/// The same hit MCP's `debug_session(op="hit")` sends, through the same runtime.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlayHit {
    pub target: SceneEntityId,
    pub kind: DamageKind,
    pub amount: f32,
    pub position: [f32; 2],
}

impl PlayHit {
    pub(crate) fn intent(&self) -> StudioIntent {
        StudioIntent::Hit {
            target: self.target,
            kind: self.kind,
            amount: self.amount,
            position: self.position,
        }
    }
}

impl StudioState {
    /// The running Play session's solver: the authored rigid bodies and hinge joints Play
    /// steps, with any destructible bodies standing in it.
    pub fn play_dynamics(&self) -> Option<&DynamicsWorld> {
        self.pie
            .as_ref()?
            .session
            .app
            .resources
            .get::<DynamicsWorld>()
    }

    /// The running Play session's destruction runtime and the solver it stands in.
    pub fn play_destruction(&self) -> Option<(&Destruction2d, &DynamicsWorld)> {
        let res = &self.pie.as_ref()?.session.app.resources;
        Some((res.get::<Destruction2d>()?, res.get::<DynamicsWorld>()?))
    }

    /// The running Play session's destructible art: Play draws each destructible that has
    /// some piece by piece from it ([`DestructionArt::quads`]), as MCP's capture does.
    ///
    /// [`DestructionArt::quads`]: engine_destruction_2d::runtime::DestructionArt::quads
    pub fn play_destruction_art(&self) -> Option<&engine_destruction_2d::runtime::DestructionArt> {
        self.pie
            .as_ref()?
            .session
            .app
            .resources
            .get::<engine_destruction_2d::runtime::DestructionArt>()
    }

    /// Queue `hit` for the next fixed tick of Play, refused now, changing nothing, when it
    /// could not land: no Play session, no such standing destructible, or bad damage.
    pub fn queue_hit_in_play(&mut self, hit: PlayHit) -> Result<(), Issue> {
        let not_running = || Issue {
            code: "destruction.not_playing",
            path: "play".into(),
            expected: "a running Play session with a destructible standing".into(),
            got: "none".into(),
            hint: "Press Play first; hits land in Play, not on the authored scene.".into(),
        };
        let (d, _) = self.play_destruction().ok_or_else(not_running)?;
        d.prepare(
            StructureId(hit.target.0),
            hit.kind,
            hit.amount,
            hit.position,
            0,
        )?;
        self.pie
            .as_mut()
            .ok_or_else(not_running)?
            .pending_hits
            .push(hit);
        Ok(())
    }

    /// Hits queued for this tick, oldest first.
    pub fn take_play_hits(&mut self) -> Vec<PlayHit> {
        self.pie
            .as_mut()
            .map(|p| std::mem::take(&mut p.pending_hits))
            .unwrap_or_default()
    }

    /// Land `hit` now, between fixed ticks.
    pub fn hit_in_play(&mut self, hit: &PlayHit) -> Result<Vec<JournalEvent>, Issue> {
        let d = self
            .pie
            .as_mut()
            .and_then(|p| p.session.app.resources.get_mut::<Destruction2d>())
            .ok_or_else(|| Issue {
                code: "destruction.not_playing",
                path: "play".into(),
                expected: "a running Play session with a destructible standing".into(),
                got: "none".into(),
                hint: "Press Play first.".into(),
            })?;
        d.hit(
            StructureId(hit.target.0),
            hit.kind,
            hit.amount,
            hit.position,
            0,
        )
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FrameInput {
    movement: [f32; 2],
}

fn starting_save(studio: &StudioState) -> Result<Value, String> {
    let scripts: BTreeMap<_, _> = studio
        .scripts
        .drafts
        .documents
        .iter()
        .map(|(path, doc)| (path, &doc.source))
        .collect();
    let mut content = engine_scene::document::fingerprint_content(&studio.doc, &studio.prefabs)
        .map_err(|e| e.to_string())?;
    content["scripts"] = json!(scripts);
    // Preserve existing Studio pins by normalizing only the version in the digest. A 2D map
    // plays as it did before the space was stored (v4 as v3), and one with no authored
    // projection plays exactly like its v2 equivalent. Keep explicit choices, 3D documents,
    // every other edit and unknown future versions distinct.
    if studio.doc.fingerprint_version() == 3
        && !studio
            .doc
            .properties
            .contains_key(engine_scene::metadata::GAME_PROJECTION.name)
    {
        content["scene"]["schema_version"] = json!(2);
    }
    let fingerprint = canonical_digest(content)?;
    Ok(json!({"studio_project_digest":fingerprint}))
}

/// Start recording at Play entry. Only the gameplay content fingerprint is written to the save.
pub fn start_recording(
    dir: &Path,
    studio: &StudioState,
    header: SessionHeader,
) -> Result<JournalWriter<File>, String> {
    if header.fixed_hz != 20 {
        return Err("Studio replay requires 20 Hz".into());
    }
    JournalWriter::create(
        dir,
        header,
        &starting_save(studio)?,
        &["studio_project_digest"],
    )
}

/// Call after processing the 20 Hz step followed by its ordered one-shot intents.
pub fn record_tick(
    writer: &mut JournalWriter<impl std::io::Write>,
    studio: &StudioState,
    tick: u64,
    movement: Vec2,
    intents: &[StudioIntent],
) -> Result<(), String> {
    if !movement.is_finite() {
        return Err("Non-finite Studio movement".into());
    }
    let intents = intents
        .iter()
        .map(serde_json::to_value)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| e.to_string())?;
    writer.record(
        tick,
        &json!({"movement":movement.to_array()}),
        &intents,
        || studio.canonical_state(),
    )
}

impl ReplayGame for StudioState {
    fn step(&mut self, _tick: u64, input: &Value, intents: &[Value]) -> Result<(), String> {
        let input: FrameInput = serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
        let movement = Vec2::from_array(input.movement);
        if !movement.is_finite() {
            return Err("Non-finite Studio movement".into());
        }
        self.step_play(0.05, movement);
        for intent in intents {
            match serde_json::from_value(intent.clone()).map_err(|e| e.to_string())? {
                StudioIntent::Interact { target } => {
                    self.interact_with_entity_in_play(target);
                }
                StudioIntent::Ui { target, verb, arg } => {
                    self.send_ui_action_in_play(target, &verb, &arg);
                }
                StudioIntent::Hit {
                    target,
                    kind,
                    amount,
                    position,
                } => {
                    let hit = PlayHit {
                        target,
                        kind,
                        amount,
                        position,
                    };
                    self.hit_in_play(&hit)
                        .map_err(|i| format!("{}: {} ({})", i.code, i.got, i.hint))?;
                }
            }
        }
        Ok(())
    }
    fn canonical_state(&self) -> Result<Value, String> {
        let pie = self
            .pie
            .as_ref()
            .ok_or("Studio play session is not running")?;
        let mut entities = BTreeMap::new();
        for (id, e) in &pie.session.map.scene_to_ecs {
            if let Ok(t) = pie.session.world().get::<&Transform>(*e) {
                entities.insert(
                    id.0,
                    json!([
                        t.position.to_array().map(f32::to_bits),
                        t.rotation.to_array().map(f32::to_bits),
                        t.scale.to_array().map(f32::to_bits)
                    ]),
                );
            }
        }
        let player = pie
            .session
            .world()
            .get::<&Transform>(pie.player_entity)
            .map_err(|e| e.to_string())?
            .position
            .to_array()
            .map(f32::to_bits);
        let mut state = json!({"player":player,"entities":entities,"script":pie.script_runtime.checkpoint(),"script_tick":pie.script_tick,
            "next_intent":pie.next_intent_seq,"interaction":pie.active_interaction,"dialogue":pie.scripted_dialogue,
            "patrols":pie.patrol_checkpoint(),"elapsed_bits":pie.elapsed_secs.to_bits(),"fixed_accumulator_bits":pie.fixed_tick_accum.to_bits()});
        if let Some(checkpoint) = engine_scene::starter::platformer::Checkpoint::capture(
            pie.session.world(),
            pie.player_entity,
        ) {
            state["platformer"] = json!(checkpoint);
        }
        if let Some((d, sim)) = self.play_destruction() {
            let (events, _) = d.journal();
            state["destruction"] =
                json!({"journal": events, "digest": format!("{:016x}", d.digest(sim))});
        }
        Ok(state)
    }
}

fn restore(
    mut studio: StudioState,
    header: &SessionHeader,
    save: Value,
    ignore_project_digest: bool,
) -> Result<StudioState, String> {
    if header.fixed_hz != 20
        || header.starting_area != studio.doc.name
        || (!ignore_project_digest && starting_save(&studio)? != save)
    {
        return Err("Studio project, scene or fixed rate differs from the recorded session".into());
    }
    studio.start_play().map_err(|e| e.to_string())?;
    Ok(studio)
}

/// Use either an unpacked pin bundle or a live session's comments/DBG-... directory.
pub fn verify_studio_pin(
    pin: &Path,
    project: Option<&Path>,
    scene: Option<&Path>,
) -> Result<ReplayReport, String> {
    verify_studio_pin_with_options(pin, project, scene, false).map(|(_, report)| report)
}

/// What a cancelled [`verify_studio_pin_cancellable`] returns.
pub use engine_debug::replay::REPLAY_CANCELLED;

/// A restored Studio Play that stops at its next tick once `cancel` is cancelled.
struct Cancellable<'a> {
    studio: StudioState,
    cancel: &'a JobCancelToken,
}

impl ReplayGame for Cancellable<'_> {
    fn step(&mut self, tick: u64, input: &Value, intents: &[Value]) -> Result<(), String> {
        if self.cancel.is_cancelled() {
            return Err(REPLAY_CANCELLED.into());
        }
        self.studio.step(tick, input, intents)
    }
    fn canonical_state(&self) -> Result<Value, String> {
        self.studio.canonical_state()
    }
}

/// [`verify_studio_pin_with_options`] that stops with [`REPLAY_CANCELLED`] at the next tick
/// once `cancel` is cancelled: the dock's Verify replay runs it off the UI thread.
pub fn verify_studio_pin_cancellable(
    pin: &Path,
    project: Option<&Path>,
    scene: Option<&Path>,
    ignore_project_digest: bool,
    cancel: &JobCancelToken,
) -> Result<(String, ReplayReport), String> {
    let cancelled = || {
        if cancel.is_cancelled() {
            Err(REPLAY_CANCELLED.to_owned())
        } else {
            Ok(())
        }
    };
    cancelled()?;
    let mut studio = StudioState::new_with_sample();
    match (project, scene) {
        (Some(dir), Some(path)) => {
            if studio.open_project_directory(dir).is_ok()
                && let Some(root) = studio.files.project_root.clone()
            {
                let resolved = crate::state::resolve_scene_inside_project(&root, path, path, dir)
                    .map_err(|e| e.to_string())?;
                studio
                    .open_scene_from(&resolved)
                    .map_err(|e| e.to_string())?;
            } else {
                studio
                    .open_project_directory_with_scene(dir, Some(path))
                    .map_err(|e| e.to_string())?;
            }
        }
        (Some(dir), None) => {
            studio
                .open_project_directory(dir)
                .map_err(|e| e.to_string())?;
        }
        (None, Some(path)) => {
            studio.open_scene_from(path).map_err(|e| e.to_string())?;
        }
        (None, None) => {}
    }
    let session = pin
        .parent()
        .filter(|p| p.file_name().is_some_and(|s| s == "comments"))
        .and_then(Path::parent);
    let (restored, report) = replay::verify_pin(pin, session, |header, save| {
        cancelled()?;
        Ok(Cancellable {
            studio: restore(studio, header, save, ignore_project_digest)?,
            cancel,
        })
    })?;
    let digest = canonical_digest(restored.canonical_state()?)?;
    Ok((digest, report))
}

/// Verifies a Studio Play pin and returns `(final_state_digest, report)`.
/// Set `ignore_project_digest` to `true` after applying a fix to locate the first divergent tick.
pub fn verify_studio_pin_with_options(
    pin: &Path,
    project: Option<&Path>,
    scene: Option<&Path>,
    ignore_project_digest: bool,
) -> Result<(String, ReplayReport), String> {
    verify_studio_pin_cancellable(
        pin,
        project,
        scene,
        ignore_project_digest,
        &JobCancelToken::new(),
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use engine_debug::BuildProvenanceV1;
    use std::{
        fs,
        io::{BufReader, Cursor},
        time::{SystemTime, UNIX_EPOCH},
    };
    /// The sample project with a brick wall standing at (160, 120).
    pub(crate) fn walled() -> (StudioState, SceneEntityId) {
        let mut studio = StudioState::new_with_sample();
        let id = studio.doc.allocate_entity_id();
        let mut components = BTreeMap::new();
        components.insert("engine.transform".to_owned(), json!({"xy": [160.0, 120.0]}));
        components.insert(
            "engine.destructible".to_owned(),
            json!({"preset":"structural","material":"brick","structure":"",
                "recipe":{"shape":"brick_wall","size_m":[4.0,2.0,0.2],"brick_m":[0.4,0.1]}}),
        );
        studio.doc.entities.insert(
            id,
            engine_scene::EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components,
            },
        );
        (studio, id)
    }

    /// Verify a live session's pin recorded on [`walled`].
    pub(crate) fn verify_walled_pin(pin: &Path) -> ReplayReport {
        let session = pin.parent().and_then(Path::parent);
        replay::verify_pin(pin, session, |header, save| {
            restore(walled().0, header, save, false)
        })
        .unwrap()
        .1
    }

    #[test]
    fn studios_play_walker_stops_at_a_standing_destructible_like_mcps_characters() {
        // Find where the sample's player starts, then stand a wall 24 px to its right.
        let mut probe = StudioState::new_with_sample();
        probe.start_play().unwrap();
        let pie = probe.pie.as_ref().unwrap();
        let start = pie
            .session
            .world()
            .get::<&Transform>(pie.player_entity)
            .unwrap()
            .xy();
        probe.stop_play();
        let (mut studio, wall) = walled();
        let ts = studio.doc.tile_size.max(1) as f32;
        let face = start.x + ts * 0.5 + 24.0;
        let record = studio.doc.entities.get_mut(&wall).unwrap();
        record.components.insert(
            "engine.transform".to_owned(),
            json!({"xy": [face + 64.0, start.y + ts * 0.5 + 32.0]}),
        );
        studio.start_play().unwrap();
        let pie = studio.pie.as_ref().unwrap();
        let space = pie
            .session
            .app
            .resources
            .get::<engine_ecs::physics2d::CollisionWorld2d>()
            .unwrap();
        assert_eq!(
            space
                .statics(engine_destruction_2d::runtime::COLLISION_LAYER)
                .len(),
            210,
            "Play publishes the wall's bricks"
        );
        for _ in 0..60 {
            studio.step_play(1.0 / 60.0, Vec2::X);
        }
        let pie = studio.pie.as_ref().unwrap();
        let end = pie
            .session
            .world()
            .get::<&Transform>(pie.player_entity)
            .unwrap()
            .xy();
        assert!(end.x > start.x, "the player walked: {start} -> {end}");
        assert!(
            end.x + ts * 0.5 < face,
            "and stopped at the wall's face {face}: {end}"
        );
    }

    #[test]
    fn hits_in_play_are_journaled_and_a_fresh_studio_replays_the_wall_coming_down() {
        let (mut live, wall) = walled();
        let folder = std::env::temp_dir().join(format!(
            "patina-replay-hits-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&folder).unwrap();
        let header = SessionHeader {
            schema_version: 1,
            fixed_hz: 20,
            session_seed: 0,
            encounter_seed: 0,
            starting_unix_secs: 10,
            starting_area: live.doc.name.clone(),
            build: BuildProvenanceV1::default(),
        };
        let mut writer = start_recording(&folder, &live, header).unwrap();
        live.start_play().unwrap();
        let (d, _) = live.play_destruction().unwrap();
        assert_eq!(d.summary()[0].intact, 210);
        let blow = PlayHit {
            target: wall,
            kind: DamageKind::Melee,
            amount: 400.0,
            position: [160.0, 88.0],
        };
        let mut wild = blow.clone();
        wild.amount = f32::NAN;
        assert_eq!(
            live.queue_hit_in_play(wild).unwrap_err().code,
            "destruction.hit_invalid"
        );
        assert!(
            live.take_play_hits().is_empty(),
            "refused hits are not queued"
        );
        for tick in 1..=80 {
            if (10..13).contains(&tick) {
                live.queue_hit_in_play(blow.clone()).unwrap();
            }
            // What the Play recorder does each tick: step, land the queued hits, journal.
            let intents: Vec<StudioIntent> =
                live.take_play_hits().iter().map(PlayHit::intent).collect();
            let actions: Vec<Value> = intents
                .iter()
                .map(|a| serde_json::to_value(a).unwrap())
                .collect();
            live.step(tick, &json!({"movement":[0.0, 0.0]}), &actions)
                .unwrap();
            record_tick(&mut writer, &live, tick, Vec2::ZERO, &intents).unwrap();
        }
        drop(writer);
        let state = live.canonical_state().unwrap();
        assert!(
            state["destruction"]["journal"].as_u64().unwrap() > 3,
            "{}",
            state["destruction"]
        );
        let (d, _) = live.play_destruction().unwrap();
        assert!(d.summary()[0].intact < 210);
        let journal = fs::read_to_string(folder.join("session_journal.jsonl")).unwrap();
        assert!(journal.contains(r#""action":"hit""#), "hits are journaled");
        let save = fs::read(folder.join("starting_save_redacted.json")).unwrap();
        let (restored, _) = replay::verify(
            Cursor::new(&save),
            BufReader::new(journal.as_bytes()),
            80,
            |header, save| restore(walled().0, header, save, false),
        )
        .unwrap();
        assert_eq!(restored.canonical_state().unwrap(), state);
        let _ = fs::remove_dir_all(folder);
    }

    /// `walled()` with a script on the wall: on interact it hits itself with
    /// `patina.destruction_damage(..., kind, amount)` at the wall's middle, (160, 88).
    fn scripted(kind: &str, amount: i64) -> (StudioState, SceneEntityId) {
        let (mut studio, wall) = walled();
        let path = "behaviors/wall.pscript".to_owned();
        studio
            .doc
            .entities
            .get_mut(&wall)
            .unwrap()
            .components
            .insert("patina.behavior".into(), json!({"asset": path}));
        let source = format!(
            "object Wall\n  on interact(player)\n    do patina.destruction_damage(entity: self, x: 160, y: 88, kind: \"{kind}\", amount: {amount})\n  end\nend\n"
        );
        let doc = crate::script_workspace::ScriptDocument::new(
            path.clone(),
            source,
            true,
            &studio.scripts.drafts.behavior_registry,
        );
        assert!(
            doc.compile.artifact.is_some(),
            "{:?}",
            doc.compile.diagnostics
        );
        studio.scripts.drafts.documents.insert(path, doc);
        studio.scripts.recompile_all_package();
        (studio, wall)
    }

    /// Ticks of Play with `intent` at tick 10: what the Play recorder does each tick.
    fn play(
        studio: &mut StudioState,
        intent: StudioIntent,
        writer: Option<&mut JournalWriter<File>>,
    ) {
        let mut writer = writer;
        studio.start_play().unwrap();
        for tick in 1..=80 {
            let intents = if tick == 10 {
                vec![intent.clone()]
            } else {
                Vec::new()
            };
            let actions: Vec<Value> = intents
                .iter()
                .map(|a| serde_json::to_value(a).unwrap())
                .collect();
            studio
                .step(tick, &json!({"movement":[0.0, 0.0]}), &actions)
                .unwrap();
            if let Some(w) = writer.as_deref_mut() {
                record_tick(w, studio, tick, Vec2::ZERO, &intents).unwrap();
            }
        }
    }

    /// A script's `patina.destruction_damage` in Play lands as Studio's Hit in Play does, to
    /// the same digest; a recorded session replays it from the interaction alone; and a
    /// refused script hit changes nothing.
    #[test]
    fn a_script_hit_in_play_lands_as_hit_in_play_does_and_replays_from_the_interaction() {
        let folder = std::env::temp_dir().join(format!(
            "patina-replay-script-hit-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&folder).unwrap();
        let (mut live, wall) = scripted("explosive", 60_000);
        let header = SessionHeader {
            schema_version: 1,
            fixed_hz: 20,
            session_seed: 0,
            encounter_seed: 0,
            starting_unix_secs: 10,
            starting_area: live.doc.name.clone(),
            build: BuildProvenanceV1::default(),
        };
        let mut writer = start_recording(&folder, &live, header).unwrap();
        play(
            &mut live,
            StudioIntent::Interact { target: wall },
            Some(&mut writer),
        );
        drop(writer);
        let reports: Vec<_> = live
            .pie
            .as_ref()
            .unwrap()
            .script_damage
            .iter()
            .cloned()
            .collect();
        assert_eq!(reports.len(), 1, "{reports:?}");
        let (_, broke) = reports[0].outcome.clone().unwrap();
        assert!(broke > 0);
        let (d, sim) = live.play_destruction().unwrap();
        let scripted_digest = d.digest(sim);
        assert!(d.summary()[0].intact < 210);

        // The same hit from Studio's Hit in Play, at the same tick.
        let (mut direct, wall) = walled();
        play(
            &mut direct,
            StudioIntent::Hit {
                target: wall,
                kind: DamageKind::Explosive,
                amount: 60_000.0,
                position: [160.0, 88.0],
            },
            None,
        );
        let (d, sim) = direct.play_destruction().unwrap();
        assert_eq!(
            d.digest(sim),
            scripted_digest,
            "the script hit is Play's hit"
        );

        // The journal holds the interaction, not the hit; replay re-runs the script.
        let journal = fs::read_to_string(folder.join("session_journal.jsonl")).unwrap();
        assert!(journal.contains(r#""action":"interact""#));
        assert!(!journal.contains(r#""action":"hit""#), "{journal}");
        let save = fs::read(folder.join("starting_save_redacted.json")).unwrap();
        let state = live.canonical_state().unwrap();
        let (restored, _) = replay::verify(
            Cursor::new(&save),
            BufReader::new(journal.as_bytes()),
            80,
            |header, save| restore(scripted("explosive", 60_000).0, header, save, false),
        )
        .unwrap();
        assert_eq!(restored.canonical_state().unwrap(), state);
        let _ = fs::remove_dir_all(folder);

        // A kind the runtime does not know: refused, reported, nothing changes.
        let (mut refused, wall) = scripted("pebble", 60_000);
        refused.start_play().unwrap();
        let (d, sim) = refused.play_destruction().unwrap();
        let before = (d.digest(sim), d.journal());
        refused.interact_with_entity_in_play(wall);
        let report = refused
            .pie
            .as_ref()
            .unwrap()
            .script_damage
            .back()
            .cloned()
            .unwrap();
        assert_eq!(
            report.outcome.unwrap_err().code,
            "destruction.damage_kind_unknown"
        );
        let (d, sim) = refused.play_destruction().unwrap();
        assert_eq!((d.digest(sim), d.journal()), before);
    }

    #[test]
    fn studio_replays_sparse_inputs_and_intents_and_detects_first_divergence() {
        let mut live = StudioState::new_with_sample();
        let folder = std::env::temp_dir().join(format!(
            "patina-replay-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let header = SessionHeader {
            schema_version: 1,
            fixed_hz: 20,
            session_seed: 3,
            encounter_seed: 5,
            starting_unix_secs: 10,
            starting_area: live.doc.name.clone(),
            build: BuildProvenanceV1::default(),
        };
        fs::create_dir_all(&folder).unwrap();
        let journal_path = folder.join("session_journal.jsonl");
        fs::write(&journal_path, "previous recording").unwrap();
        assert!(start_recording(&folder, &live, header.clone()).is_err());
        assert!(!folder.join("starting_save_redacted.json").exists());
        assert_eq!(
            fs::read_to_string(&journal_path).unwrap(),
            "previous recording"
        );
        fs::remove_file(journal_path).unwrap();
        let mut writer = start_recording(&folder, &live, header.clone()).unwrap();
        assert!(start_recording(&folder, &live, header).is_err());
        live.start_play().unwrap();
        for tick in 1..=123 {
            let movement = if tick < 35 { Vec2::X } else { Vec2::ZERO };
            let intents = if tick == 61 {
                vec![StudioIntent::Interact {
                    target: SceneEntityId(2),
                }]
            } else {
                Vec::new()
            };
            let input = json!({"movement":movement.to_array()});
            let actions = intents
                .iter()
                .map(|a| serde_json::to_value(a).unwrap())
                .collect::<Vec<_>>();
            live.step(tick, &input, &actions).unwrap();
            record_tick(&mut writer, &live, tick, movement, &intents).unwrap();
        }
        drop(writer);
        let save = fs::read(folder.join("starting_save_redacted.json")).unwrap();
        let journal = fs::read_to_string(folder.join("session_journal.jsonl")).unwrap();
        assert_eq!(journal.lines().count(), 6);
        let run = |s: &str| {
            replay::verify(
                Cursor::new(&save),
                BufReader::new(s.as_bytes()),
                123,
                |header, save| restore(StudioState::new_with_sample(), header, save, false),
            )
        };
        let (restored, report) = run(&journal).unwrap();
        assert_eq!(
            report,
            ReplayReport {
                simulated_ticks: 123,
                verified_checkpoints: 2
            }
        );
        assert_eq!(
            restored.canonical_state().unwrap(),
            live.canonical_state().unwrap()
        );
        let mut lines = journal
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        lines[1]["input"]["movement"] = json!([0., 1.]);
        let broken = lines
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(matches!(run(&broken),Err(e) if e.contains("diverged at tick 60")));
        let missing = journal
            .lines()
            .filter(|s| !s.contains("\"tick\":60,"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(matches!(run(&missing),Err(e) if e.contains("Missing state digest at tick 60")));
        // The pin stays replayable even after the live journal grows.
        use engine_debug::debug_pins::{
            CameraSnapshotV1, MemoryClipboard, RgbaImage, WritePinBundleArgs, unproject_2d_pin,
            write_local_pin_bundle,
        };
        let resolved = unproject_2d_pin(
            &engine_core::World::new(),
            &engine_core::Resources::new(),
            &Default::default(),
            Vec2::splat(4.),
            None,
        );
        let pin = write_local_pin_bundle(WritePinBundleArgs {
            session_dir: &folder,
            session_id: "studio-test",
            build: Default::default(),
            paused_at_frame: 123,
            paused_at_fixed_tick: 123,
            resolved_pin: &resolved,
            camera: CameraSnapshotV1 {
                position: [0., 0.],
                zoom: 1,
                zoom_steps: 0,
                viewport_logical_size: [64, 32],
                viewport_surface_size: [64, 32],
                viewport_scale: 1,
                scene_density: 1,
                rig_look_at_xyh: None,
            },
            category: Default::default(),
            note: "Replay",
            clean_frame: &RgbaImage::solid(64, 32, [0, 0, 0, 255]),
            clipboard: &MemoryClipboard::default(),
        })
        .unwrap();
        use std::io::Write;
        fs::OpenOptions::new()
            .append(true)
            .open(folder.join("session_journal.jsonl"))
            .unwrap()
            .write_all(b"later frame\n")
            .unwrap();
        assert_eq!(
            verify_studio_pin(&pin.comment_dir, None, None).unwrap(),
            report
        );
        fs::write(folder.join("starting_save_redacted.json"), b"{}").unwrap();
        assert!(
            verify_studio_pin(&pin.comment_dir, None, None)
                .unwrap_err()
                .contains("digest mismatch")
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn old_replay_fingerprint_matches_only_the_equivalent_unprojected_v3_scene() {
        let mut studio = StudioState::new_with_sample();
        let field = engine_scene::metadata::GAME_PROJECTION.name;
        let original = studio.doc.clone();
        assert_eq!(original.schema_version, 4);
        assert!(!original.properties.contains_key(field));
        // Model the in-memory document the v2 Studio used to record a comment.
        studio.doc.schema_version = 2;
        let legacy = starting_save(&studio).unwrap();
        studio.doc.schema_version = 3;
        assert_eq!(starting_save(&studio).unwrap(), legacy);
        // Version 4 only added the space, so a 2D map keeps its version 3 fingerprint.
        studio.doc.schema_version = 4;
        assert_eq!(starting_save(&studio).unwrap(), legacy);
        assert_eq!(studio.doc, original);

        for (name, value) in [
            (field, "isometric_2_to_1"),
            (field, "orthogonal"),
            ("scene_id", "changed"),
        ] {
            studio.set_scene_property(name, Some(json!(value))).unwrap();
            assert_ne!(starting_save(&studio).unwrap(), legacy);
            studio.undo().unwrap();
            assert_eq!(starting_save(&studio).unwrap(), legacy);
        }

        studio.doc.schema_version = 5;
        assert_ne!(starting_save(&studio).unwrap(), legacy);
        // A 3D map never matches a 2D pin.
        studio.doc.schema_version = 4;
        studio.doc.properties.insert("space".into(), json!("3d"));
        assert_ne!(starting_save(&studio).unwrap(), legacy);
    }

    #[test]
    fn bundled_starter_replay_verifies_against_meadowbrook_template() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let report = verify_studio_pin(
            &root.join("tools/distribution/replay"),
            Some(&root.join("tools/distribution/templates/Meadowbrook")),
            None,
        )
        .unwrap();
        assert_eq!(
            report,
            ReplayReport {
                simulated_ticks: 60,
                verified_checkpoints: 1,
            }
        );
    }

    /// A Studio Play pin of the sample, paused after `frames` frames of walking right.
    pub(crate) fn sample_pin(data: &Path, frames: u32) -> std::path::PathBuf {
        use crate::play_pins::{LivePinRequest, PinTarget};
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.to_owned());
        studio.start_play().unwrap();
        for _ in 0..frames {
            studio.advance_play(0.05, Vec2::X, false);
        }
        studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
            comment_paused: Some(true),
            ..Default::default()
        });
        let xy = studio.live_pin_point(PinTarget::Player).unwrap();
        studio.set_camera_center(xy).unwrap();
        let plan = studio
            .plan_live_pin(&LivePinRequest {
                target: PinTarget::Player,
                note: "Verify me".into(),
                category: Default::default(),
                expected_tick: None,
            })
            .unwrap();
        studio
            .commit_live_pin(
                plan,
                &engine_debug::RgbaImage::solid(640, 360, [30, 80, 50, 255]),
                &engine_debug::MemoryClipboard::new(),
                "test",
            )
            .unwrap()
            .pin
            .comment_dir
    }

    /// The cancellable verify the dock runs: uncancelled it reports exactly what the blocking
    /// verify does; cancelled, before it starts or between two ticks, it stops with
    /// [`REPLAY_CANCELLED`].
    #[test]
    fn a_cancelled_verify_stops_with_replay_cancelled() {
        let data = tempfile::tempdir().unwrap();
        let pin = sample_pin(data.path(), 130);
        let whole = verify_studio_pin_with_options(&pin, None, None, false).unwrap();
        assert!(whole.1.verified_checkpoints >= 2, "{whole:?}");
        let cancel = JobCancelToken::new();
        assert_eq!(
            verify_studio_pin_cancellable(&pin, None, None, false, &cancel),
            Ok(whole)
        );

        cancel.cancel();
        assert_eq!(
            verify_studio_pin_cancellable(&pin, None, None, false, &cancel),
            Err(REPLAY_CANCELLED.to_owned())
        );

        // Between two ticks: the next tick does not run, so the state stays at the last one.
        let cancel = JobCancelToken::new();
        let mut game = Cancellable {
            studio: StudioState::new_with_sample(),
            cancel: &cancel,
        };
        game.studio.start_play().unwrap();
        let input = json!({"movement": [1.0, 0.0]});
        game.step(1, &input, &[]).unwrap();
        let after_one = game.canonical_state().unwrap();
        cancel.cancel();
        assert_eq!(game.step(2, &input, &[]), Err(REPLAY_CANCELLED.to_owned()));
        assert_eq!(game.canonical_state().unwrap(), after_one);
    }
}
