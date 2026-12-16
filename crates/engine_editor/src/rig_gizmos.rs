//! 2D viewport skeletal bone, skinned-mesh, 2-bone IK, and sprite-swap gizmos for `engine.rig_2d`.
use crate::{StudioState, state::extract_xy};
use egui::{Color32, Pos2, Rect, Stroke, Ui};
use engine_core::{Rig2dConfig, RigPose2d, Transform};
use engine_scene::{SceneEntityId, rig2d::COMPONENT as RIG2D_COMPONENT};
use glam::Vec2;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub(crate) struct EvaluatedRigGizmo {
    pub entity: SceneEntityId,
    pub pose: RigPose2d,
}

fn extract_rotation_rad(values: &BTreeMap<String, Value>) -> f32 {
    values
        .get("engine.transform")
        .and_then(|t| t.get("rotation_deg"))
        .and_then(Value::as_f64)
        .map_or(0.0, |deg| (deg as f32).to_radians())
}

pub(crate) fn collect_scene_rigs(studio: &StudioState) -> Vec<EvaluatedRigGizmo> {
    let mut live_rigs: BTreeMap<SceneEntityId, (Vec2, f32, Rig2dConfig)> = BTreeMap::new();
    if let Some(pie) = &studio.pie {
        for (&sid, &ecs_e) in &pie.session.map.scene_to_ecs {
            if let Ok(rig) = pie.session.world().get::<&Rig2dConfig>(ecs_e) {
                let (pos, rot) = pie
                    .session
                    .world()
                    .get::<&Transform>(ecs_e)
                    .map_or((Vec2::ZERO, 0.0), |tf| {
                        (tf.position.truncate(), tf.rotation_2d())
                    });
                live_rigs.insert(sid, (pos, rot, (*rig).clone()));
            }
        }
    }

    let mut out = Vec::new();
    for (&id, record) in &studio.doc.entities {
        let Ok(values) = studio
            .resolve_effective_components(id)
            .or_else(|_| record.resolve_components(&studio.registry, &studio.prefabs))
        else {
            continue;
        };
        if values
            .get("engine.visibility")
            .and_then(|v| v.get("visible"))
            .and_then(Value::as_bool)
            == Some(false)
        {
            continue;
        }
        let (pos, rot, rig) = if let Some(live) = live_rigs.get(&id) {
            live.clone()
        } else if let Some(raw_rig) = values.get(RIG2D_COMPONENT)
            && let Some(settings) = raw_rig.get("settings")
            && let Ok(cfg) = serde_json::from_value::<Rig2dConfig>(settings.clone())
        {
            (extract_xy(&values), extract_rotation_rad(&values), cfg)
        } else {
            continue;
        };
        if !rig.enabled || rig.validate().is_err() {
            continue;
        }
        let pose = rig.evaluate(pos, rot, rig.playback_tick);
        out.push(EvaluatedRigGizmo { entity: id, pose });
    }
    out
}

fn tint_to_color32(tint: [f32; 4], alpha_scale: f32) -> Color32 {
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(c(tint[0]), c(tint[1]), c(tint[2]), c(tint[3] * alpha_scale))
}

pub(crate) struct RigGizmos {
    pub visible: bool,
}

impl Default for RigGizmos {
    fn default() -> Self {
        Self { visible: true }
    }
}

impl RigGizmos {
    pub fn draw(&self, ui: &Ui, studio: &StudioState, rect: Rect, viewport: Vec2, ppp: f32) {
        if !self.visible {
            return;
        }
        let rigs = collect_scene_rigs(studio);
        if rigs.is_empty() {
            return;
        }
        let tile = studio.doc.tile_size.max(1) as f32;
        let painter = ui.painter().with_clip_rect(rect);
        let project = |p: Vec2| -> Pos2 {
            let screen = studio.camera().world_to_screen(p, viewport, tile) / ppp;
            rect.min + egui::vec2(screen.x, screen.y)
        };

        for item in &rigs {
            let selected = studio.selected_entity == Some(item.entity) && studio.pie.is_none();
            let pose = &item.pose;

            // 1. Draw linear-blend skinned meshes (tinted fill + subtle edit wireframe).
            for mesh in &pose.meshes {
                let fill = tint_to_color32(mesh.tint, 0.78);
                let wire =
                    Color32::from_rgba_unmultiplied(255, 255, 255, if selected { 150 } else { 70 });
                for tri in mesh.indices.as_chunks::<3>().0 {
                    let pts: Vec<Pos2> = tri
                        .iter()
                        .filter_map(|&idx| mesh.vertices.get(idx as usize))
                        .map(|v| project(v.position))
                        .collect();
                    if pts.len() == 3 {
                        painter.add(egui::Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
                        if studio.pie.is_none() {
                            let closed = vec![pts[0], pts[1], pts[2], pts[0]];
                            painter.add(egui::Shape::line(closed, Stroke::new(1.0, wire)));
                        }
                    }
                }
            }

            // 2. Draw active sprite-swap slot quads.
            for att in &pose.attachments {
                let pts: Vec<Pos2> = att.corners.iter().map(|&c| project(c)).collect();
                let fill = tint_to_color32(att.tint, 0.92);
                painter.add(egui::Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
                if selected {
                    let closed = vec![pts[0], pts[1], pts[2], pts[3], pts[0]];
                    painter.add(egui::Shape::line(
                        closed,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 130)),
                    ));
                }
            }

            // 3. Draw bone hierarchy shafts, parent connectors, and joint nodes.
            let bone_col = if selected {
                Color32::from_rgb(255, 232, 128)
            } else {
                Color32::from_rgba_unmultiplied(180, 230, 255, 200)
            };
            let parent_link = Color32::from_rgba_unmultiplied(150, 200, 230, 120);
            for b in &pose.bones {
                let p0 = project(b.world_pos);
                let p1 = project(b.tip_pos);
                if let Some(pid) = b.parent
                    && let Some(parent) = pose.bones.get(usize::from(pid))
                {
                    painter.line_segment(
                        [project(parent.world_pos), p0],
                        Stroke::new(1.0, parent_link),
                    );
                }
                painter.line_segment(
                    [p0, p1],
                    Stroke::new(if selected { 2.2 } else { 1.5 }, bone_col),
                );
                painter.circle_filled(p0, if selected { 3.2 } else { 2.4 }, bone_col);
                painter.circle_stroke(
                    p0,
                    if selected { 4.2 } else { 3.2 },
                    Stroke::new(1.0, Color32::from_rgb(20, 26, 36)),
                );
            }

            // 4. Draw analytic 2-bone IK targets and chain highlights.
            let ik_col = Color32::from_rgb(244, 114, 182);
            for ik in &pose.ik_targets {
                if !ik.enabled {
                    continue;
                }
                let tgt = project(ik.world_target);
                if let (Some(r), Some(m), Some(t)) = (
                    pose.bones.get(usize::from(ik.root_bone)),
                    pose.bones.get(usize::from(ik.mid_bone)),
                    pose.bones.get(usize::from(ik.tip_bone)),
                ) {
                    painter.add(egui::Shape::line(
                        vec![
                            project(r.world_pos),
                            project(m.world_pos),
                            project(t.world_pos),
                        ],
                        Stroke::new(1.6, Color32::from_rgba_unmultiplied(244, 114, 182, 165)),
                    ));
                    painter.line_segment(
                        [project(t.world_pos), tgt],
                        Stroke::new(1.1, Color32::from_rgba_unmultiplied(244, 114, 182, 130)),
                    );
                }
                painter.circle_stroke(tgt, 5.0, Stroke::new(1.6, ik_col));
                painter.line_segment(
                    [tgt - egui::vec2(7.0, 0.0), tgt + egui::vec2(7.0, 0.0)],
                    Stroke::new(1.4, ik_col),
                );
                painter.line_segment(
                    [tgt - egui::vec2(0.0, 7.0), tgt + egui::vec2(0.0, 7.0)],
                    Stroke::new(1.4, ik_col),
                );
                if selected {
                    painter.text(
                        tgt + egui::vec2(8.0, -8.0),
                        egui::Align2::LEFT_BOTTOM,
                        format!("IK: {}", ik.id),
                        egui::FontId::proportional(11.0),
                        Color32::WHITE,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn studio_rig_gizmos_collect_and_play_steps_clip_without_mutating_doc() {
        let mut studio = StudioState::new_with_sample();
        let puppet = Rig2dConfig::sample_puppet();
        let eid = studio.selected_entity.expect("selected entity");
        studio
            .set_entity_property(eid, RIG2D_COMPONENT, "settings", json!(puppet), None)
            .unwrap();
        let edit_rigs = collect_scene_rigs(&studio);
        assert_eq!(edit_rigs.len(), 1);
        assert_eq!(edit_rigs[0].pose.bones.len(), 7);
        assert_eq!(edit_rigs[0].pose.ik_targets.len(), 1);
        assert_eq!(edit_rigs[0].pose.attachments.len(), 5);
        assert_eq!(edit_rigs[0].pose.meshes.len(), 1);
        let hem_tick0 = edit_rigs[0].pose.meshes[0].vertices[4].position;

        let snapshot = studio.doc.clone();
        studio.start_play().expect("start Play with rig");
        for _ in 0..30 {
            studio.step_play(1.0 / 60.0, Vec2::ZERO);
        }
        let play_rigs = collect_scene_rigs(&studio);
        let hem_tick30 = play_rigs[0].pose.meshes[0].vertices[4].position;
        assert!(
            hem_tick0.distance(hem_tick30) > 3.0,
            "expected skinned cloak hem to sway during Studio Play"
        );
        assert_eq!(studio.doc, snapshot);
        studio.stop_play();
        assert_eq!(studio.doc, snapshot);
    }
}
