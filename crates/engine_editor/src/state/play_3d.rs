//! Playing a 3D map. The game itself is [`Play3dRun`], shared with `debug_session`; this is
//! Studio's part: starting it, pacing it with the screen, and temporary Inspector edits.
use super::*;
use engine_scene::{Play3dRun, Play3dWarning};
#[cfg(not(target_family = "wasm"))]
use engine_scene::{Refused3d, ResolvedPlayScene3d};

/// What an agent that asks for Play is told besides the view: the warnings of a 3D map that
/// starts, or why it does not.
#[cfg(not(target_family = "wasm"))]
pub(crate) type PlayStart3d = Result<Vec<Play3dWarning>, Refused3d>;

impl LivePieRuntime {
    /// The 3D game being played, if it is one.
    pub(crate) fn run_3d(&self) -> Option<&Play3dRun> {
        self.run_3d.as_ref()
    }
}

impl StudioState {
    /// The open 3D map as Play starts it, unsaved edits included.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn prepare_play_3d(&self) -> Result<ResolvedPlayScene3d, SceneSdkError> {
        engine_scene::prepare_play_scene_3d(
            &self.doc,
            &self.registry,
            &self.prefabs,
            self.validation_root().as_deref(),
        )
    }

    /// The browser's Studio draws no 3D, so it has no game to show.
    #[cfg(target_family = "wasm")]
    fn prepare_play_3d(&self) -> Result<engine_scene::ResolvedPlayScene3d, SceneSdkError> {
        Err(Box::new(engine_scene::Play3dRefusal {
            code: "play_3d_needs_desktop",
            path: "scene/properties/space".to_owned(),
            entity: None,
            asset: None,
            expected: "a 2D map in the browser".to_owned(),
            got: "a 3D map".to_owned(),
            message: "Studio in the browser cannot play a 3D map.".to_owned(),
            hint: "Open the project in Patina Studio for desktop to play it.",
            cause: None,
        })
        .into())
    }

    /// Whether a 3D game owns the canvas. It is seen through its own camera, so the canvas
    /// controls leave the editor's alone until Stop.
    pub(crate) fn playing_3d(&self) -> bool {
        self.pie.as_ref().is_some_and(|pie| pie.run_3d.is_some())
    }

    /// What starting the open 3D map would warn about.
    pub(super) fn preview_play_3d(&self) -> Result<Vec<Play3dWarning>, SceneSdkError> {
        self.prepare_play_3d().map(|ready| ready.warnings)
    }

    /// Starts the open 3D map. A refusal is shown and logged, and changes nothing else.
    pub(super) fn start_play_3d(&mut self) -> Result<u64, SceneSdkError> {
        let ready = self.prepare_play_3d().and_then(|ready| {
            let camera = engine_scene::select_active_camera_3d(ready.preview.world())
                .ok_or_else(|| Box::new(engine_scene::Play3dRefusal::no_active_camera()))?;
            Ok((camera.entity, ready))
        });
        let (camera, ready) = match ready {
            Ok(ready) => ready,
            Err(err) => {
                self.publish_play_feedback(PlayFeedback::Blocked(format!(
                    "Play didn't start: {err}"
                )));
                return Err(err);
            }
        };
        self.publish_play_feedback(PlayFeedback::Ready);
        let (session, run) = ready.into_run();
        for warning in run.warnings() {
            self.log(
                LogLevel::Warn,
                format!("{}: {} {}", warning.code, warning.message, warning.hint),
            );
        }
        let fork_us = session.fork_duration_us;
        let saved_surface = std::mem::replace(&mut self.scripts.surface, WorkspaceSurface::Map);
        self.clear_file_focus_request();
        #[cfg(not(target_family = "wasm"))]
        self.rest_autosave_clock();
        let (client_transport, server_transport) = LoopbackTransport::pair(1);
        self.pie = Some(LivePieRuntime {
            comment_paused: false,
            session,
            player_entity: camera,
            npc_patrols: HashMap::new(),
            saved_camera_center: self.view.camera.center_world,
            saved_logical_center: self.camera_center(),
            saved_selection: self.selected_entity,
            saved_tool: self.active_tool,
            saved_simple_tab: self.simple_tab,
            saved_surface,
            elapsed_secs: 0.0,
            active_interaction: None,
            script_runtime: ScriptRuntime::new(),
            scene_tweens: Default::default(),
            scene_camera: engine_script::camera::SceneCamera::new(&self.doc, 0)
                .with_reduced_motion(self.play_reduced_motion),
            camera_shake: Vec2::ZERO,
            #[cfg(not(target_family = "wasm"))]
            game_menu: None,
            #[cfg(not(target_family = "wasm"))]
            menu_audio: PlayMenuAudio {
                sounds: engine_audio::MenuSounds::new(Ok(BTreeMap::new())),
                project: None,
                reader: Default::default(),
            },
            running_script_revs: BTreeMap::new(),
            play_revision: self.undo.revision(),
            world_tick: 0,
            script_tick: 1,
            sensor_reader: Default::default(),
            fixed_tick_accum: 0.0,
            dynamics_accum: 0.0,
            dynamics_tick: 0,
            rig_accum: 0.0,
            next_intent_seq: 1,
            scripted_dialogue: None,
            discarded_edit_notice: None,
            client_transport,
            server_transport,
            loopback_frames_exchanged: 0,
            temp_overrides: BTreeMap::new(),
            temp_tweak_count: 0,
            run_3d: Some(run),
            #[cfg(not(target_family = "wasm"))]
            recorder: None,
            map: PlayMap {
                projection: GridProjection::Orthogonal,
                fixed_controller: false,
                follow_offset: None,
                tile_size: 32.0,
                bounds: None,
                collision: None,
            },
            #[cfg(not(target_family = "wasm"))]
            pending_hits: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            script_damage: VecDeque::new(),
            script_not_played: VecDeque::new(),
        });
        self.log(
            LogLevel::Info,
            format!("3D Play started in {fork_us} µs (60 Hz, F9 to pause, Esc to stop)."),
        );
        Ok(fork_us)
    }

    /// Gives the 3D game the time a screen frame of `dt` seconds took, unless it is paused.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn advance_play_3d(&mut self, dt: f32) {
        if self.comment_paused() || !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let Some(pie) = self.pie.as_mut() else {
            return;
        };
        let Some(run) = pie.run_3d.as_mut() else {
            return;
        };
        let elapsed = std::time::Duration::from_secs_f32(dt.min(0.25));
        let result = run.present(&mut pie.session, elapsed);
        pie.world_tick = run.tick();
        match result {
            Ok(_) => pie.elapsed_secs += elapsed.as_secs_f32(),
            Err(err) => self.halt_play_3d(&err),
        }
    }

    /// Pauses a 3D game that cannot step, so it says so once and keeps its last good moment.
    #[cfg(not(target_family = "wasm"))]
    fn halt_play_3d(&mut self, err: &SceneSdkError) {
        if let Some(pie) = self.pie.as_mut() {
            pie.comment_paused = true;
        }
        let message = format!("3D Play paused, because the scene cannot step: {err}");
        self.last_error_banner = Some(message.clone());
        self.log(LogLevel::Error, message);
    }

    /// The `world3d/1` digest of the 3D game where it stands.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn play_state_digest_3d(&self) -> Result<String, String> {
        let pie = self.pie.as_ref().ok_or("Play is not running")?;
        let run = pie.run_3d.as_ref().ok_or("Play is not of a 3D map")?;
        run.digest(&pie.session).map_err(|err| err.to_string())
    }

    /// Runs `ticks` ticks of the 3D game. The count that ran is given either way.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn step_play_3d(&mut self, ticks: u32) -> (u32, Result<(), SceneSdkError>) {
        let mut ran = 0;
        let mut result = Ok(());
        if let Some(pie) = self.pie.as_mut()
            && let Some(run) = pie.run_3d.as_mut()
        {
            while ran < ticks && !pie.session.cancel_token.is_cancelled() {
                match run.step(&mut pie.session) {
                    Ok(tick) => pie.world_tick = tick,
                    Err(err) => {
                        result = Err(err);
                        break;
                    }
                }
                ran += 1;
            }
        }
        if let Err(err) = &result {
            self.halt_play_3d(err);
        }
        (ran, result)
    }

    /// Edits the running 3D game only, until Stop. The entity starts from the map Play began
    /// with, so an agent's edit of the map meanwhile stays out of the game (ADR-0014 (i)).
    pub(super) fn set_property_in_play_3d(
        &mut self,
        id: SceneEntityId,
        component: &str,
        field: &str,
        value: Value,
    ) -> Result<(), SceneSdkError> {
        let edited = self.try_property_in_play_3d(id, component, field, value);
        match &edited {
            Ok(()) => self.last_error_banner = None,
            Err(err) => {
                let message = err.to_string();
                self.log(LogLevel::Error, format!("Rejected invalid edit: {message}"));
                self.last_error_banner = Some(message);
            }
        }
        edited
    }

    fn try_property_in_play_3d(
        &mut self,
        id: SceneEntityId,
        component: &str,
        field: &str,
        value: Value,
    ) -> Result<(), SceneSdkError> {
        let registry = &self.registry;
        let Some(pie) = self.pie.as_mut() else {
            return Err(SceneSdkError::UnknownEntity(id.0));
        };
        let Some((run, record)) = pie
            .run_3d
            .as_ref()
            .and_then(|run| Some((run, run.scene().entity(id)?)))
        else {
            return Err(SceneSdkError::UnknownEntity(id.0));
        };
        let desc = registry
            .get(component)
            .ok_or_else(|| SceneSdkError::UnknownComponent(component.to_owned()))?;
        let stored = record.components.get(component);
        desc.check_set(Space::ThreeD, field, stored, &value)?;
        registry.validate_property_in(Space::ThreeD, component, field, &value)?;

        let mut overrides = pie.temp_overrides.get(&id).cloned().unwrap_or_default();
        let patch = overrides
            .entry(component.to_owned())
            .or_insert_with(|| json!({}));
        if let Some(patch) = patch.as_object_mut() {
            patch.insert(field.to_owned(), value);
        }
        let mut components = record.components.clone();
        for (name, patch) in &overrides {
            let whole = components.entry(name.clone()).or_insert_with(|| {
                registry
                    .get(name)
                    .map_or_else(|| json!({}), |desc| desc.default_for(Space::ThreeD))
            });
            if let (Some(whole), Some(patch)) = (whole.as_object_mut(), patch.as_object()) {
                whole.extend(patch.clone());
            }
        }
        run.edit(&mut pie.session, registry, id, &components, component)?;
        pie.temp_overrides.insert(id, overrides);
        pie.temp_tweak_count += 1;
        pie.discarded_edit_notice = Some(super::TEMPORARY_EDIT.to_owned());
        Ok(())
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests;
