//! Strict opening, fixed-tick player input and observations of the real Studio Play fork.
use super::{StudioState, live, unavailable};
use engine_core::Transform;
use engine_debug::replay::ReplayGame;
use engine_playtest::journey::{ScriptCheck, decimal, issue};
use engine_scene::{SceneEntityId, project};
use engine_script::ScriptValue;
use glam::Vec2;
use serde_json::{Value, json};
use std::path::Path;

fn checked_path(
    root: &Path,
    scene: &str,
    check_recovery: bool,
) -> Result<std::path::PathBuf, Value> {
    if !engine_scene::project_path::has_scene_json_suffix(scene)
        || engine_scene::project_path::plain_rel(Path::new(scene)).as_deref() != Some(scene)
    {
        return Err(unavailable("expected a project-relative .scene.json path"));
    }
    let path = project::default_scene_in(root, scene)
        .ok_or_else(|| unavailable("missing scene or outside project"))?;
    if check_recovery
        && engine_scene::document::autosave_path_for(&path)
            .try_exists()
            .map_err(unavailable)?
    {
        return Err(issue(
            "journey_unsaved",
            scene,
            "reviewed saved scene",
            "pending map recovery",
            "Review the recovery copy in Studio or scene_recover, then save and retry.",
        ));
    }
    Ok(path)
}

/// Validate Studio's own manifest and startup map before opening. Studio normally
/// chooses a fallback for a missing default. A journey must never run that fallback.
pub(super) fn open(
    root: &Path,
    scene: &str,
    expected: Option<&str>,
    saving: bool,
    staged: Option<&engine_scene::SceneDocument>,
    expected_baseline: Option<&str>,
) -> Result<(StudioState, String), Value> {
    let manifest = project::read_manifest_value(root)
        .map_err(unavailable)?
        .ok_or_else(|| unavailable("missing patina.project.json"))?;
    project::check_manifest_version(&manifest).map_err(unavailable)?;
    let manifest: engine_script::ScriptProjectManifest =
        serde_json::from_value(manifest).map_err(unavailable)?;
    let default = manifest
        .default_scene
        .ok_or_else(|| unavailable("missing project default_scene"))?;
    let initial = checked_path(root, &default, false)?;
    let path = checked_path(root, scene, staged.is_none())?;
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(root).map_err(unavailable)?;
    if studio.scene_path != initial {
        return Err(unavailable("Studio did not open the manifest's scene"));
    }
    if let Some(staged) = staged {
        studio
            .install_staged_journey_scene(&path, staged.clone())
            .map_err(unavailable)?;
    } else if initial != path {
        studio.open_scene_from(&path).map_err(unavailable)?;
    }
    if studio.scene_path != path || studio.has_any_unsaved_changes() {
        return Err(unavailable("wrong map or recovered drafts"));
    }
    let content =
        studio.journey_content_checked(root, scene, staged.is_some(), expected_baseline)?;
    if let Some(expected) = expected
        && expected != content
    {
        return Err(issue(
            "journey_content",
            "content_digest",
            expected,
            content,
            "Save the intended project inputs and reopen the same scene in the host.",
        ));
    }
    let player = studio.require_actors(root, saving)?;
    studio.start_play().map_err(unavailable)?;
    let pie = live(&studio)?;
    if pie.session.map.ecs_to_scene.get(&pie.player_entity) != Some(&player) {
        return Err(unavailable(
            "Play did not take control of the authored player",
        ));
    }
    Ok((studio, content))
}

impl StudioState {
    pub(super) fn journey_content_checked(
        &self,
        root: &Path,
        scene: &str,
        staged: bool,
        expected_baseline: Option<&str>,
    ) -> Result<String, Value> {
        engine_mcp::content_digest_for_doc(
            root,
            Path::new(scene),
            &self.doc,
            &self.registry,
            &self.prefabs,
            !staged,
            expected_baseline,
        )
    }

    fn require_actors(&self, root: &Path, saving: bool) -> Result<SceneEntityId, Value> {
        let unsupported = |path: &str, got: &str| {
            issue(
                "journey_restore_unsupported",
                path,
                "starter actors, static scenery and script state",
                got,
                "Use a journey without save, close and reopen for scenes with this runtime state.",
            )
        };
        if saving && self.doc.properties.contains_key("camera_shakes") {
            return Err(unsupported(
                "scene.properties.camera_shakes",
                "camera_shakes",
            ));
        }
        let mut players = Vec::new();
        for (&id, actor) in &self.doc.entities {
            let components = actor
                .resolve_components(&self.registry, &self.prefabs)
                .map_err(unavailable)?;
            if components.contains_key("sample.player_spawn") {
                players.push(id);
            }
            if let Some(behavior) = components.get("patina.behavior") {
                let path = behavior["asset"]
                    .as_str()
                    .ok_or_else(|| unavailable("missing script path"))?;
                let source =
                    engine_sprite::project::export::read_script(root, path).map_err(unavailable)?;
                if self
                    .scripts
                    .drafts
                    .documents
                    .get(path)
                    .is_none_or(|doc| doc.source != source)
                {
                    return Err(issue(
                        "journey_content",
                        path,
                        "saved script",
                        "missing or different draft",
                        "Save or discard the script draft and reopen the project.",
                    ));
                }
            }
            if saving {
                for (name, config) in &components {
                    if engine_playtest::journey::restore_unsupported(name, config) {
                        return Err(unsupported(
                            &format!("scene/entities/{}/components/{name}", id.0),
                            name,
                        ));
                    }
                }
            }
        }
        if let [id] = players.as_slice() {
            return Ok(*id);
        }
        Err(issue(
            "journey_player",
            "scene/entities",
            "one sample.player_spawn",
            u64::try_from(players.len())
                .map_err(unavailable)?
                .to_string(),
            "Place exactly one player.spawn prefab and save the map.",
        ))
    }

    pub(super) fn journey_advance(
        &mut self,
        movement: [f32; 2],
        interact: bool,
    ) -> Result<(), Value> {
        self.step_play(0.05, Vec2::from_array(movement));
        if interact {
            // A real E press out of reach has no effect. Keep replaying so an
            // earlier failed checkpoint and the rest of its trace survive.
            if let Some(target) = self.nearest_play_target() {
                self.interact_with_entity_in_play(target);
            } else if live(self)?
                .session
                .world()
                .query::<(&Transform, &engine_script::PatinaBehavior)>()
                .iter()
                .next()
                .is_none()
            {
                return Err(issue(
                    "journey_target",
                    "journey.steps.interact",
                    "an actor with patina.behavior",
                    "none",
                    "Attach a behavior to a placed actor or remove the interact input.",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn journey_digest(&self) -> Result<String, Value> {
        let pie = live(self)?;
        if let Some(report) = pie.script_not_played.front() {
            return Err(issue(
                "journey_script",
                "script",
                "a played script effect",
                report.to_string(),
                "Inspect the script and its targets before replaying.",
            ));
        }
        // Reuse Studio's pin digest state without changing the historical replay format.
        let play = self.canonical_state().map_err(unavailable)?;
        engine_core::digest::canonical_digest(json!({
            "play":play,"world_tick":pie.world_tick,"rig_accumulator":pie.rig_accum.to_bits(),
            "dynamics_tick":pie.dynamics_tick,"dynamics_accumulator":pie.dynamics_accum.to_bits(),
            "camera":self.camera_center().to_array().map(f32::to_bits)
        }))
        .map_err(unavailable)
    }

    pub(super) fn journey_cell(&self) -> Result<[i32; 2], Value> {
        let pie = live(self)?;
        let t = pie
            .session
            .world()
            .get::<&Transform>(pie.player_entity)
            .map_err(unavailable)?;
        let pos = t.position.truncate();
        if !pos.is_finite() {
            return Err(unavailable("player position is not finite"));
        }
        // Starter actors store a logical top-left. The nearest spawn cell is the
        // one containing the actor's centre, independent of camera and projection.
        let grid = self.grid_for("Ground");
        grid.cell(pos + Vec2::splat(grid.size() * 0.5))
            .map(|cell| cell.to_array())
            .ok_or_else(|| unavailable("player position is beyond the map's cells"))
    }

    pub(super) fn journey_field(&self, check: &ScriptCheck) -> Result<Value, Value> {
        let id = decimal(&check.entity, "journey.script.entity")?;
        let value = live(self)?.script_runtime.instance_state(id, &check.field);
        Ok(match value {
            Some(ScriptValue::Bool(v)) => json!(v),
            Some(ScriptValue::Int(v)) => {
                i32::try_from(*v).map_or_else(|_| json!({"integer":v.to_string()}), |n| json!(n))
            }
            Some(ScriptValue::Text(v)) if v.len() <= 1024 => json!(v),
            Some(_) => json!({"unsupported":"expected Bool, i32 or Text up to 1024 bytes"}),
            None => Value::Null,
        })
    }
}
