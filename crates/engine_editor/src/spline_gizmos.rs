//! 2D viewport spline terrain fill, cap ribbon, contour, and control-handle gizmos for
//! `engine.spline_terrain_2d`.
use crate::{StudioState, state::extract_xy};
use egui::{Color32, Pos2, Rect, Stroke, Ui};
use engine_core::{EvaluatedSplineTerrain2d, SplineTangentMode, SplineTerrain2dConfig, Transform};
use engine_scene::{SceneEntityId, spline_terrain::COMPONENT as SPLINE_TERRAIN_COMPONENT};
use glam::Vec2;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub(crate) struct EvaluatedSplineGizmo {
    pub entity: SceneEntityId,
    pub origin: Vec2,
    pub config: SplineTerrain2dConfig,
    pub evaluated: EvaluatedSplineTerrain2d,
}

pub(crate) fn collect_scene_splines(studio: &StudioState) -> Vec<EvaluatedSplineGizmo> {
    let mut live_splines: BTreeMap<SceneEntityId, (Vec2, SplineTerrain2dConfig)> = BTreeMap::new();
    if let Some(pie) = &studio.pie {
        for (&sid, &ecs_e) in &pie.session.map.scene_to_ecs {
            if let Ok(cfg) = pie.session.world().get::<&SplineTerrain2dConfig>(ecs_e) {
                let pos = pie
                    .session
                    .world()
                    .get::<&Transform>(ecs_e)
                    .map_or(Vec2::ZERO, |tf| tf.position.truncate());
                live_splines.insert(sid, (pos, (*cfg).clone()));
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
        let (origin, config) = if let Some(live) = live_splines.get(&id) {
            live.clone()
        } else if let Some(raw) = values.get(SPLINE_TERRAIN_COMPONENT)
            && let Some(settings) = raw.get("settings")
            && let Ok(cfg) = serde_json::from_value::<SplineTerrain2dConfig>(settings.clone())
        {
            (extract_xy(&values), cfg)
        } else {
            continue;
        };
        if !config.enabled || config.validate().is_err() {
            continue;
        }
        let evaluated = config.evaluate(origin);
        out.push(EvaluatedSplineGizmo {
            entity: id,
            origin,
            config,
            evaluated,
        });
    }
    out
}

fn tint_to_color32(tint: [f32; 4], alpha_scale: f32) -> Color32 {
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(c(tint[0]), c(tint[1]), c(tint[2]), c(tint[3] * alpha_scale))
}

pub(crate) struct SplineGizmos {
    pub visible: bool,
}

impl Default for SplineGizmos {
    fn default() -> Self {
        Self { visible: true }
    }
}

impl SplineGizmos {
    pub fn draw(&self, ui: &Ui, studio: &StudioState, rect: Rect, viewport: Vec2, ppp: f32) {
        if !self.visible {
            return;
        }
        let splines = collect_scene_splines(studio);
        if splines.is_empty() {
            return;
        }
        let tile = studio.doc.tile_size.max(1) as f32;
        let painter = ui.painter().with_clip_rect(rect);
        let project = |p: Vec2| -> Pos2 {
            let screen = studio.camera().world_to_screen(p, viewport, tile) / ppp;
            rect.min + egui::vec2(screen.x, screen.y)
        };

        for item in &splines {
            let selected = studio.selected_entity == Some(item.entity) && studio.pie.is_none();
            let eval = &item.evaluated;

            // 1. Fill triangles.
            let fill = tint_to_color32(item.config.fill_tint, 0.72);
            for tri in eval.fill_indices.as_chunks::<3>().0 {
                let pts: Vec<Pos2> = tri
                    .iter()
                    .filter_map(|&idx| eval.fill_vertices.get(idx as usize))
                    .map(|v| project(v.position))
                    .collect();
                if pts.len() == 3 {
                    painter.add(egui::Shape::convex_polygon(pts, fill, Stroke::NONE));
                }
            }

            // 2. Top-edge cap ribbon triangles.
            let cap = tint_to_color32(item.config.cap_tint, 0.92);
            for tri in eval.cap_indices.as_chunks::<3>().0 {
                let pts: Vec<Pos2> = tri
                    .iter()
                    .filter_map(|&idx| eval.cap_vertices.get(idx as usize))
                    .map(|v| project(v.position))
                    .collect();
                if pts.len() == 3 {
                    painter.add(egui::Shape::convex_polygon(pts, cap, Stroke::NONE));
                }
            }

            // 3. Smooth contour polyline & collision indicator.
            if eval.contour.len() >= 2 {
                let mut line: Vec<Pos2> =
                    eval.contour.iter().map(|s| project(s.position)).collect();
                if eval.closed
                    && let Some(&first) = line.first()
                {
                    line.push(first);
                }
                let outline_col = if selected {
                    Color32::from_rgb(245, 255, 168)
                } else {
                    Color32::from_rgba_unmultiplied(180, 245, 196, 210)
                };
                painter.add(egui::Shape::line(
                    line,
                    Stroke::new(if selected { 2.0 } else { 1.4 }, outline_col),
                ));
            }

            // 4. Edit-mode surface normals and control-point handles (diamond = Smooth, square = Corner).
            if studio.pie.is_none() {
                if selected {
                    let normal_col = Color32::from_rgba_unmultiplied(128, 224, 255, 165);
                    for s in eval.contour.iter().step_by(2) {
                        let a = project(s.position);
                        let b = project(s.position + s.normal * 10.0);
                        painter.line_segment([a, b], Stroke::new(1.0, normal_col));
                    }
                }
                for (i, pt) in item.config.points.iter().enumerate() {
                    let wp = item.origin + Vec2::from_array(pt.position);
                    let sp = project(wp);
                    let r = if selected { 4.5 } else { 3.2 };
                    let fill_h = match pt.tangent_mode {
                        SplineTangentMode::Smooth => Color32::from_rgb(108, 232, 160),
                        SplineTangentMode::Corner => Color32::from_rgb(252, 192, 92),
                    };
                    let outline = Stroke::new(1.2, Color32::from_rgb(18, 24, 30));
                    match pt.tangent_mode {
                        SplineTangentMode::Smooth => {
                            let diamond = vec![
                                sp + egui::vec2(0.0, -r),
                                sp + egui::vec2(r, 0.0),
                                sp + egui::vec2(0.0, r),
                                sp + egui::vec2(-r, 0.0),
                            ];
                            painter.add(egui::Shape::convex_polygon(diamond, fill_h, outline));
                        }
                        SplineTangentMode::Corner => {
                            let box_rect = Rect::from_center_size(sp, egui::vec2(r * 1.8, r * 1.8));
                            painter.rect(box_rect, 1.0, fill_h, outline, egui::StrokeKind::Outside);
                        }
                    }
                    if selected {
                        painter.text(
                            sp + egui::vec2(6.0, -6.0),
                            egui::Align2::LEFT_BOTTOM,
                            format!("#{i}"),
                            egui::FontId::proportional(10.0),
                            Color32::WHITE,
                        );
                    }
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
    fn studio_spline_gizmos_collect_evaluate_and_survive_play_roundtrip() {
        let mut studio = StudioState::new_with_sample();
        let hill = SplineTerrain2dConfig::sample_hill();
        let eid = studio.selected_entity.expect("selected entity");
        studio
            .set_entity_property(eid, SPLINE_TERRAIN_COMPONENT, "settings", json!(hill), None)
            .unwrap();
        let edit_splines = collect_scene_splines(&studio);
        assert_eq!(edit_splines.len(), 1);
        assert!(!edit_splines[0].evaluated.fill_indices.is_empty());
        assert!(!edit_splines[0].evaluated.cap_indices.is_empty());
        assert!(!edit_splines[0].evaluated.collision_segments.is_empty());

        let snapshot = studio.doc.clone();
        studio.start_play().expect("start Play with spline terrain");
        studio.step_play(1.0 / 60.0, Vec2::ZERO);
        let play_splines = collect_scene_splines(&studio);
        assert_eq!(play_splines.len(), 1);
        assert_eq!(
            play_splines[0].evaluated.canonical_digest(),
            edit_splines[0].evaluated.canonical_digest()
        );
        assert_eq!(studio.doc, snapshot);
        studio.stop_play();
        assert_eq!(studio.doc, snapshot);
    }
}
