//! Match the game renderer's logical positions and projected anchors. Keep
//! authoring diagnostics separate from the runtime errors of a Play fork.
use super::{Checkpoint, failed};
use crate::{
    GridProjection, StudioState,
    state::{SCRIPT_DAMAGE_REPORTS, SCRIPT_NOT_PLAYED_REPORTS, extract_xy},
    viewport_gpu::game_frame_center,
};
use engine_core::Transform;
use engine_debug::replay::{ReplayGame, canonical_digest};
use engine_mcp::embed::{GAME_FRAME_SIZE, GameFrameRequest};
use engine_scene::{ProblemSeverity, SceneEntityId, starter};
use glam::{UVec2, Vec2};
use serde_json::{Value, json};

// Keep room for four snapshots in the 64 KiB envelope. A named subject
// bypasses the page limit. Player state is always returned during Play.
const MAX_ENTITIES: usize = 32;
const MAX_ERRORS: usize = 8;

fn subject_unavailable(id: Option<SceneEntityId>) -> Value {
    json!({
        "code":"game_frame_subject_unavailable", "path":"entity", "mutated":false,
        "message":"The requested actor cannot be sampled in this frame.",
        "expected":"an entity on this map with a position in the captured world",
        "got":id.map_or_else(||"preview player".to_owned(),|id|id.0.to_string()),
        "hint":"Read the frame without an entity, or restart Play after adding the actor."
    })
}

struct View<'a> {
    studio: &'a StudioState,
    center: Vec2,
    crop: [u32; 4],
    left: u32,
}

impl View<'_> {
    fn actor(&self, id: Option<SceneEntityId>) -> Result<Value, Value> {
        let studio = self.studio;
        let projection = studio.game_projection();
        let components = id.and_then(|id| studio.resolve_effective_components(id).ok());
        let mut frame = None;
        let xy = if let Some(pie) = &studio.pie {
            let entity = if let Some(id) = id {
                *pie.session
                    .map
                    .scene_to_ecs
                    .get(&id)
                    .ok_or_else(|| subject_unavailable(Some(id)))?
            } else {
                pie.player_entity
            };
            let world = pie.session.world();
            if let Ok(player) = world.get::<&engine_sprite::AnimationPlayer>(entity) {
                frame = player
                    .current_frame()
                    .map(u32::try_from)
                    .transpose()
                    .map_err(failed)?;
            }
            world
                .get::<&Transform>(entity)
                .map_err(|_| subject_unavailable(id))?
                .xy()
        } else {
            let resolved = components
                .as_ref()
                .filter(|c| c.contains_key("engine.transform"))
                .ok_or_else(|| subject_unavailable(id))?;
            extract_xy(resolved)
        };
        // Match the render path for a starter billboard vs. an imported
        // sprite pivot. An unplaced diamond explorer is an input target only.
        let starter = components.as_ref().is_some_and(|c| {
            ["sample.player_spawn", "sample.npc", "sample.prop"]
                .iter()
                .any(|key| c.contains_key(*key))
        }) || (id.is_none() && projection == GridProjection::Orthogonal);
        let anchor = if starter {
            let size = UVec2::splat(studio.doc.tile_size.max(1)).as_vec2().x;
            xy + starter::game_foot_offset(projection, size)
        } else {
            xy
        };
        let [x, y, w, h] = self.crop;
        let full = (projection.to_view(anchor) - self.center) * 2.0
            + UVec2::from(GAME_FRAME_SIZE).as_vec2() * 0.5;
        let local = full - UVec2::new(x, y).as_vec2();
        let pixel = local + UVec2::new(self.left, 0).as_vec2();
        if !xy.is_finite() || !pixel.is_finite() {
            return Err(subject_unavailable(id));
        }
        let in_crop =
            local.cmpge(Vec2::ZERO).all() && local.cmplt(UVec2::new(w, h).as_vec2()).all();
        let enabled = components.as_ref().map_or(id.is_none() && starter, |c| {
            c.get("engine.visibility")
                .and_then(|v| v["visible"].as_bool())
                .unwrap_or(true)
        });
        Ok(json!({
            "id":id.map(|id|id.0.to_string()),"xy":xy.to_array(),"anchor":anchor.to_array(),
            "frame_px":full.to_array(),"image_px":pixel.to_array(),"anchor_in_crop":in_crop,
            "enabled":enabled,"sprite_frame":frame
        }))
    }
}

/// Count omissions within the runtime's bounded report queues. Damage
/// reports include successful hits too. Once a queue fills, a snapshot cannot
/// tell whether older items were discarded. Reload starts with fresh queues.
fn error_history(studio: &StudioState) -> Result<Value, Value> {
    let Some(play) = &studio.pie else {
        return Ok(json!({"scope":"current_validation"}));
    };
    let ring = |retained: usize, limit: usize| -> Result<Value, Value> {
        let retained = u32::try_from(retained).map_err(failed)?;
        let limit = u32::try_from(limit).map_err(failed)?;
        Ok(json!({
            "limit":limit, "retained":retained, "older_may_be_lost":retained >= limit
        }))
    };
    Ok(json!({
        "scope":"retained_reports_since_start_or_load",
        "script_not_played":ring(play.script_not_played.len(), SCRIPT_NOT_PLAYED_REPORTS)?,
        "script_damage":ring(play.script_damage.len(), SCRIPT_DAMAGE_REPORTS)?
    }))
}

fn errors(studio: &StudioState) -> Result<(Vec<Value>, u64), Value> {
    let mut issues = Vec::new();
    let mut total = 0u64;
    let mut add = |issue: Value| -> Result<(), Value> {
        total = total
            .checked_add(1)
            .ok_or_else(|| failed("too many game errors"))?;
        if issues.len() < MAX_ERRORS {
            issues.push(issue);
        }
        Ok(())
    };
    if let Some(play) = &studio.pie {
        for issue in play.script_not_played.iter().rev() {
            add(json!({
                "code":issue.code, "script_tick":issue.tick.to_string(),
                "entity":issue.source.to_string(), "action":issue.action, "message":issue.why
            }))?;
        }
        for report in play.script_damage.iter().rev() {
            if let Err(issue) = &report.outcome {
                add(json!({
                    "code":issue.code, "script_tick":report.script_tick.to_string(),
                    "entity":report.entity.to_string(), "path":issue.path,
                    "expected":issue.expected, "got":issue.got, "hint":issue.hint
                }))?;
            }
        }
    } else {
        for problem in studio
            .problems
            .iter()
            .filter(|p| p.severity == ProblemSeverity::Error)
        {
            add(json!({
                "code":problem.code.unwrap_or("scene_validation"),
                "entity":problem.entity.map(|id|id.0.to_string()), "message":problem.message
            }))?;
        }
    }
    let omitted = total - u64::try_from(issues.len()).map_err(failed)?;
    Ok((issues, omitted))
}

pub(super) fn snapshot(
    studio: &StudioState,
    request: GameFrameRequest,
    at: Option<Checkpoint<'_>>,
    index: u32,
) -> Result<Value, Value> {
    if engine_scene::viewport::gizmo3d::document_space(&studio.doc)
        == engine_scene::document::Space::ThreeD
    {
        return snapshot_3d(studio, request, at, index);
    }
    let play = studio.pie.as_ref();
    let tick = play.map(|p| p.world_tick);
    let (name, step, digest) = if let Some(point) = &at {
        if Some(point.tick) != tick {
            return Err(json!({
                "code":"game_frame_tick_mismatch","path":"capture.tick","mutated":false,
                "message":"The checkpoint and the running world disagree.",
                "expected":point.tick.to_string(),"got":tick.map(|t|t.to_string()),
                "hint":"Run the journey again and sample the running world after its step."
            }));
        }
        (
            point.name,
            Some(point.step),
            Some(point.state_digest.to_owned()),
        )
    } else if play.is_some() {
        let digest = studio
            .canonical_state()
            .and_then(canonical_digest)
            .map_err(failed)?;
        ("live", tick, Some(digest))
    } else {
        ("edit", None, None)
    };

    let center = game_frame_center(studio);
    let shake = play.map_or(Vec2::ZERO, |p| p.camera_shake);
    if !center.is_finite() || !shake.is_finite() {
        return Err(failed("non-finite game camera"));
    }
    let [_, _, w, h] = request.crop;
    let left = index
        .checked_mul(w)
        .ok_or_else(|| failed("strip offset overflow"))?;
    let view = View {
        studio,
        center,
        crop: request.crop,
        left,
    };
    let player = if let Some(pie) = play {
        let id = pie
            .session
            .map
            .ecs_to_scene
            .get(&pie.player_entity)
            .copied();
        view.actor(id)?
    } else {
        Value::Null
    };
    let entities = if let Some(id) = request.entity {
        let id = SceneEntityId(id);
        if !studio.doc.entities.contains_key(&id) {
            return Err(subject_unavailable(Some(id)));
        }
        vec![view.actor(Some(id))?]
    } else {
        let mut entries = Vec::new();
        // The document is ordered by scene ID. Runtime ECS iteration order
        // does not affect which actors fit. Count all unsampled records.
        for &id in studio.doc.entities.keys() {
            if entries.len() == MAX_ENTITIES {
                break;
            }
            if let Ok(actor) = view.actor(Some(id)) {
                entries.push(actor);
            }
        }
        entries
    };
    let omitted = u64::try_from(studio.doc.entities.len() - entities.len()).map_err(failed)?;
    let (errors, omitted_errors) = errors(studio)?;
    let revision = play
        .filter(|_| at.is_none())
        .map(|p| p.play_revision.to_string());
    Ok(json!({
        "mode":if play.is_some() {"play"} else {"edit"},
        "scene":studio.project_relative(&studio.scene_path),
        "play_revision":revision,
        "checkpoint":name,"step":step.map(|v|v.to_string()),"tick":tick.map(|v|v.to_string()),
        "script_tick":play.map(|p|p.script_tick.saturating_sub(1).to_string()),
        "seed":play.map(|_|"0"),"fixed_hz":20,"state_digest":digest,
        "camera":{"center":center.to_array(),"projection":studio.game_projection(),
            "shake":shake.to_array(),"zoom":2,"size":GAME_FRAME_SIZE},
        "crop":request.crop, "rect":[left,0,w,h],
        "player":player,"entities":entities,"omitted_entities":omitted.to_string(),
        "errors":errors,"omitted_errors":omitted_errors.to_string(),
        "error_history":error_history(studio)?
    }))
}

fn snapshot_3d(
    studio: &StudioState,
    request: GameFrameRequest,
    at: Option<Checkpoint<'_>>,
    index: u32,
) -> Result<Value, Value> {
    use engine_mesh::{Camera3d, Projection3d, RenderResolution3d, SkyMode3d};

    let play = studio.pie.as_ref();
    let tick = play.map(|p| p.world_tick);
    let (name, step, digest) = if let Some(point) = &at {
        if Some(point.tick) != tick {
            return Err(json!({
                "code":"game_frame_tick_mismatch","path":"capture.tick","mutated":false,
                "message":"The checkpoint and the running world disagree.",
                "expected":point.tick.to_string(),"got":tick.map(|t|t.to_string()),
                "hint":"Run the journey again and sample the running world after its step."
            }));
        }
        (
            point.name,
            Some(point.step),
            Some(point.state_digest.to_owned()),
        )
    } else if play.is_some() {
        let digest = studio.play_state_digest_3d().map_err(failed)?;
        ("live", tick, Some(digest))
    } else {
        ("edit", None, None)
    };

    let mut scratch_world;
    let world = if let Some(pie) = play {
        pie.session.world()
    } else {
        scratch_world = engine_core::World::new();
        studio
            .doc
            .instantiate(&mut scratch_world, &studio.registry, &studio.prefabs)
            .map_err(failed)?;
        &scratch_world
    };

    let active_cam = engine_scene::select_active_camera_3d(world).ok_or_else(|| {
        failed("no_active_camera: 3D game frame requires at least one active, visible engine.camera3d entity.")
    })?;
    let (cam_id, cam, cam_tf) = (active_cam.id, active_cam.camera, active_cam.world_transform);
    if !cam_tf.position.is_finite() || !cam_tf.rotation.is_finite() {
        return Err(failed("non-finite 3D game camera"));
    }

    let [crop_x, crop_y, w, h] = request.crop;
    let left = index
        .checked_mul(w)
        .ok_or_else(|| failed("strip offset overflow"))?;
    let aspect = f64::from(GAME_FRAME_SIZE[0]) / f64::from(GAME_FRAME_SIZE[1]);
    #[allow(clippy::cast_possible_truncation)]
    let vp = cam.projection_matrix(aspect as f32) * Camera3d::view_matrix(&cam_tf);

    let mut by_id = std::collections::BTreeMap::new();
    for (entity, id) in world
        .query::<(engine_core::Entity, &SceneEntityId)>()
        .iter()
    {
        by_id.insert(*id, entity);
    }

    let sample_actor = |id: SceneEntityId| -> Result<Value, Value> {
        let entity = *by_id
            .get(&id)
            .ok_or_else(|| subject_unavailable(Some(id)))?;
        let tf = world
            .get::<&Transform>(entity)
            .map_err(|_| subject_unavailable(Some(id)))?;
        let pos = world
            .get::<&engine_core::GlobalTransform>(entity)
            .map_or(tf.position, |g| g.0.w_axis.truncate());
        if !pos.is_finite() || !tf.rotation.is_finite() || !tf.scale.is_finite() {
            return Err(subject_unavailable(Some(id)));
        }
        let vis = world
            .get::<&engine_core::Visibility>(entity)
            .is_ok_and(|v| v.visible)
            || world.get::<&engine_core::Visibility>(entity).is_err();
        let inh = world
            .get::<&engine_core::InheritedVisibility>(entity)
            .map_or(true, |v| v.0);
        let enabled = vis && inh;

        let clip = vp * glam::Vec4::new(pos.x, pos.y, pos.z, 1.0);
        let (frame_px, image_px, anchor_in_crop) = if clip.w.is_finite() && clip.w > 1e-6 {
            let ndc = clip.truncate() / clip.w;
            let full = Vec2::new(
                (ndc.x * 0.5 + 0.5) * (GAME_FRAME_SIZE[0] as f32),
                (0.5 - ndc.y * 0.5) * (GAME_FRAME_SIZE[1] as f32),
            );
            let local = full - UVec2::new(crop_x, crop_y).as_vec2();
            let pixel = local + UVec2::new(left, 0).as_vec2();
            let in_depth = (0.0..=1.0).contains(&ndc.z);
            let in_crop = in_depth
                && local.cmpge(Vec2::ZERO).all()
                && local.cmplt(UVec2::new(w, h).as_vec2()).all();
            if full.is_finite() && pixel.is_finite() {
                (json!(full.to_array()), json!(pixel.to_array()), in_crop)
            } else {
                (Value::Null, Value::Null, false)
            }
        } else {
            (Value::Null, Value::Null, false)
        };
        Ok(json!({
            "id": id.0.to_string(),
            "position_m": pos.to_array(),
            "rotation_xyzw": tf.rotation.to_array(),
            "scale": tf.scale.to_array(),
            "frame_px": frame_px,
            "image_px": image_px,
            "anchor_in_crop": anchor_in_crop,
            "enabled": enabled,
        }))
    };

    let entities = if let Some(id) = request.entity {
        let id = SceneEntityId(id);
        if !studio.doc.entities.contains_key(&id) {
            return Err(subject_unavailable(Some(id)));
        }
        vec![sample_actor(id)?]
    } else {
        let mut entries = Vec::new();
        for &id in studio.doc.entities.keys() {
            if entries.len() == MAX_ENTITIES {
                break;
            }
            if let Ok(actor) = sample_actor(id) {
                entries.push(actor);
            }
        }
        entries
    };

    let omitted = u64::try_from(studio.doc.entities.len() - entities.len()).map_err(failed)?;
    let (errors, omitted_errors) = errors(studio)?;
    let revision = play
        .filter(|_| at.is_none())
        .map(|p| p.play_revision.to_string());

    let (proj_name, fov_y, vert_size, near, far) = match cam.projection {
        Projection3d::Perspective {
            fov_y_radians,
            near,
            far,
        } => ("perspective", Some(fov_y_radians), None, near, far),
        Projection3d::Orthographic {
            vertical_size,
            near,
            far,
        } => ("orthographic", None, Some(vertical_size), near, far),
    };
    let sky_name = match cam.sky_mode {
        SkyMode3d::ProceduralAtmosphere => "procedural",
        SkyMode3d::SolidColor(_) => "solid",
        SkyMode3d::Transparent => "transparent",
    };
    let res_name = match cam.resolution {
        RenderResolution3d::PixelArtSceneTarget => "pixel_art",
        RenderResolution3d::Native { .. } => "native",
    };

    Ok(json!({
        "mode": if play.is_some() { "play" } else { "edit" },
        "scene": studio.project_relative(&studio.scene_path),
        "play_revision": revision,
        "checkpoint": name,
        "step": step.map(|v| v.to_string()),
        "tick": tick.map(|v| v.to_string()),
        "script_tick": Value::Null,
        "seed": play.map(|_| "0"),
        "fixed_hz": engine_scene::SCENE_HZ_3D,
        "state_digest": digest,
        "camera": {
            "space": "3d",
            "entity": cam_id.0.to_string(),
            "position_m": cam_tf.position.to_array(),
            "rotation_xyzw": cam_tf.rotation.to_array(),
            "projection": proj_name,
            "fov_y_radians": fov_y,
            "vertical_size": vert_size,
            "near": near,
            "far": far,
            "exposure": cam.exposure,
            "sky_mode": sky_name,
            "resolution": res_name,
            "size": GAME_FRAME_SIZE,
        },
        "crop": request.crop,
        "rect": [left, 0, w, h],
        "player": Value::Null,
        "entities": entities,
        "omitted_entities": omitted.to_string(),
        "errors": errors,
        "omitted_errors": omitted_errors.to_string(),
        "error_history": error_history(studio)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BehaviorTemplateKind;

    fn inspect(studio: &StudioState, subject: Option<u64>) -> Value {
        let request = GameFrameRequest::checked(None, true, subject).unwrap();
        snapshot(studio, request, None, 0).unwrap()
    }

    #[test]
    fn a_preview_player_needs_no_fabricated_scene_id() {
        let mut studio = StudioState::new_with_sample();
        studio.new_blank_scene("Empty stage", 32);
        studio.delete_selected_entity().unwrap();
        studio.start_play().unwrap();
        let frame = inspect(&studio, None);
        assert_eq!(frame["tick"], "0");
        assert!(frame["player"]["id"].is_null());
        assert_eq!(frame["player"]["xy"], json!([0., 0.]));
        assert_eq!(frame["player"]["enabled"], true);
        assert_eq!(frame["entities"], json!([]));
        studio.stop_play();
        studio
            .set_scene_property("game_projection", Some(json!("isometric_2_to_1")))
            .unwrap();
        studio.start_play().unwrap();
        let frame = inspect(&studio, None);
        // A scenery-only diamond retains an input target without drawing it.
        assert!(frame["player"]["id"].is_null());
        assert_eq!(frame["player"]["enabled"], false);
    }

    #[test]
    fn a_subject_beyond_the_page_is_sampled_by_scene_id() {
        let mut studio = StudioState::new_with_sample();
        studio.new_blank_scene("Field trip", 32);
        for x in 0..34_u16 {
            studio
                .place_prefab_at("npc.villager", Vec2::new(f32::from(x) * 32., 64.))
                .unwrap();
        }
        let last = studio.doc.entities.keys().next_back().unwrap().0;
        let page = inspect(&studio, None);
        assert_eq!(page["entities"].as_array().unwrap().len(), MAX_ENTITIES);
        assert_eq!(page["omitted_entities"], "3");
        assert_eq!(page["error_history"]["scope"], "current_validation");
        let single = inspect(&studio, Some(last));
        assert_eq!(single["entities"][0]["id"], last.to_string());
        assert_eq!(single["omitted_entities"], "34");
        assert_eq!(single["entities"][0]["anchor_in_crop"], false);
    }

    #[test]
    fn script_diagnostics_and_shaken_camera_are_sampled_after_the_intent() {
        let mut studio = StudioState::new_with_sample();
        studio.new_blank_scene("Bell", 32);
        studio
            .set_scene_property(
                "camera_shakes",
                Some(json!({
                    "tremor":{"kind":"kick","x":[3,-2],"y":[0,1],"hold_ticks":2}
                })),
            )
            .unwrap();
        let bell = studio
            .place_prefab_at("npc.villager", Vec2::X * 32.)
            .unwrap();
        studio
            .attach_behavior_template(bell, BehaviorTemplateKind::EmptyScript, false)
            .unwrap();
        studio.update_active_script_source(
            r#"object Bell
  on interact(player)
    do patina.camera_shake(to: player, preset: "tremor")
    do patina.haptic(to: player, pattern: "bell")
  end
end
"#
            .to_owned(),
        );
        studio.start_play().unwrap();
        studio.interact_with_entity_in_play(bell);
        studio.step_play(0.05, Vec2::ZERO);
        let frame = inspect(&studio, None);
        assert_eq!(frame["camera"]["shake"], json!([3., 0.]));
        let center = studio.camera_center() + Vec2::new(3., 0.);
        assert_eq!(frame["camera"]["center"], json!(center.to_array()));
        assert_eq!(
            frame["errors"][0]["code"],
            engine_script::unplayed::HAPTIC_NOT_PLAYED
        );
        assert_eq!(frame["errors"][0]["entity"], bell.0.to_string());
        assert_eq!(frame["errors"][0]["script_tick"], "1");
        assert_eq!(frame["tick"], "1");
        assert_eq!(frame["script_tick"], "2");
        assert_eq!(
            frame["error_history"]["script_not_played"]["older_may_be_lost"],
            false
        );
        // Haptics alone overflow the ring. Repeated camera shakes also
        // exceed the default three deliveries in a 60-tick window.
        for _ in 0..70 {
            studio.interact_with_entity_in_play(bell);
        }
        let frame = inspect(&studio, None);
        assert_eq!(frame["errors"].as_array().unwrap().len(), MAX_ERRORS);
        // A dropped shake precedes the haptic on the same tick. Read
        // newest first, preserving both reports from the last four intents.
        for (pair, tick) in frame["errors"]
            .as_array()
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(["72", "71", "70", "69"])
        {
            assert_eq!(pair[0]["script_tick"], tick);
            assert_eq!(pair[1]["script_tick"], tick);
            assert_eq!(pair[0]["code"], engine_script::unplayed::HAPTIC_NOT_PLAYED);
            assert_eq!(
                pair[1]["code"],
                engine_script::unplayed::CAMERA_RATE_LIMITED
            );
        }
        assert_eq!(frame["omitted_errors"], "56");
        assert_eq!(
            frame["error_history"],
            json!({
                "scope":"retained_reports_since_start_or_load",
                "script_not_played":{"limit":64,"retained":64,"older_may_be_lost":true},
                "script_damage":{"limit":64,"retained":0,"older_may_be_lost":false}
            })
        );
        studio.stop_play();
        studio.start_play().unwrap();
        let restarted = inspect(&studio, None);
        assert_eq!(restarted["omitted_errors"], "0");
        assert_eq!(
            restarted["error_history"]["script_not_played"]["older_may_be_lost"],
            false
        );
    }
}
