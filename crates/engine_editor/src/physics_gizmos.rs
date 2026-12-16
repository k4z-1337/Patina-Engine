//! 2D viewport collider and hinge-joint gizmos for optional dynamic physics components.
use crate::{StudioState, state::extract_xy};
use egui::{Color32, Pos2, Rect, Stroke, Ui};
use engine_core::Transform;
use engine_physics_rapier2d::{BodyKind, Joint2d, RigidBody2d, Shape};
use engine_scene::SceneEntityId;
use glam::Vec2;
use serde_json::Value;
use std::{collections::BTreeMap, f32::consts::TAU};

pub(crate) const RIGID_BODY_COMPONENT: &str = "engine.rigid_body_2d";
pub(crate) const JOINT_COMPONENT: &str = "engine.joint_2d";

#[derive(Clone, Debug)]
pub(crate) struct BodyGizmo {
    pub entity: SceneEntityId,
    pub position: Vec2,
    pub rotation: f32,
    pub body: RigidBody2d,
}

#[derive(Clone, Debug)]
pub(crate) struct JointGeometry {
    pub first: Option<(Vec2, Vec2)>,
    pub second: Option<(Vec2, Vec2)>,
    pub missing_targets: Vec<String>,
}

impl JointGeometry {
    pub(crate) fn midpoint(&self) -> Option<Vec2> {
        match (self.first, self.second) {
            (Some((_, a)), Some((_, b))) => Some((a + b) * 0.5),
            (Some((_, a)), None) => Some(a),
            (None, Some((_, b))) => Some(b),
            (None, None) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct JointGizmo {
    pub entity: SceneEntityId,
    pub fallback_pos: Vec2,
    pub joint: Joint2d,
    pub geometry: JointGeometry,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ScenePhysicsGizmos {
    pub bodies: Vec<BodyGizmo>,
    pub joints: Vec<JointGizmo>,
}

/// Every destruction box in the running Play session that is not drawn from its art, as a
/// closed world-space outline in its cue colour: stressed pieces tint red and sagging pieces
/// are drawn lowered. Destructibles with art are drawn piece by piece by the viewport.
pub(crate) fn destruction_outlines(studio: &StudioState) -> Vec<([u8; 4], [Vec2; 5])> {
    let Some((d, sim)) = studio.play_destruction() else {
        return Vec::new();
    };
    let art = studio.play_destruction_art();
    d.summary()
        .into_iter()
        .filter(|s| art.is_none_or(|a| a.get(s.structure).is_none()))
        .flat_map(|s| d.bodies_of(s.structure, sim))
        .flat_map(|body| {
            let centre = Vec2::from_array(body.position) + Vec2::new(0.0, body.sag_px);
            let colour = body.colour();
            body.boxes
                .into_iter()
                .map(move |b| (colour, box_outline(centre, b.offset, b.half, body.rotation)))
        })
        .collect()
}

pub(crate) fn rotate_2d(v: Vec2, radians: f32) -> Vec2 {
    let (s, c) = radians.sin_cos();
    Vec2::new(v.x * c - v.y * s, v.x * s + v.y * c)
}

pub(crate) fn box_outline(
    center: Vec2,
    offset: [f32; 2],
    half: [f32; 2],
    rotation: f32,
) -> [Vec2; 5] {
    let local_center = Vec2::from_array(offset);
    let corners = [
        Vec2::new(-half[0], -half[1]),
        Vec2::new(half[0], -half[1]),
        Vec2::new(half[0], half[1]),
        Vec2::new(-half[0], half[1]),
        Vec2::new(-half[0], -half[1]),
    ];
    corners.map(|corner| center + rotate_2d(local_center + corner, rotation))
}

/// A polygon collider's outline in world space, closed (the first corner repeats at the end).
pub(crate) fn polygon_outline(
    center: Vec2,
    offset: [f32; 2],
    points: &[[f32; 2]],
    rotation: f32,
) -> Vec<Vec2> {
    let local_center = Vec2::from_array(offset);
    points
        .iter()
        .chain(points.first())
        .map(|p| center + rotate_2d(local_center + Vec2::from_array(*p), rotation))
        .collect()
}

pub(crate) fn circle_outline(
    center: Vec2,
    offset: [f32; 2],
    radius: f32,
    rotation: f32,
) -> (Vec<Vec2>, [Vec2; 2]) {
    let world_center = center + rotate_2d(Vec2::from_array(offset), rotation);
    const SEGMENTS: usize = 32;
    let ring = (0..=SEGMENTS)
        .map(|i| {
            let angle = rotation + TAU * (i as f32) / (SEGMENTS as f32);
            let (s, c) = angle.sin_cos();
            world_center + Vec2::new(c * radius, s * radius)
        })
        .collect();
    let spoke_tip = world_center + rotate_2d(Vec2::new(radius, 0.0), rotation);
    (ring, [world_center, spoke_tip])
}

pub(crate) fn resolve_joint_geometry(
    joint: &Joint2d,
    bodies: &BTreeMap<String, (Vec2, f32)>,
) -> JointGeometry {
    let mut missing_targets = Vec::new();
    let first = match bodies.get(&joint.first) {
        Some(&(pos, rot)) => {
            let anchor = pos + rotate_2d(Vec2::from_array(joint.anchor_first), rot);
            Some((pos, anchor))
        }
        None => {
            missing_targets.push(joint.first.clone());
            None
        }
    };
    let second = match bodies.get(&joint.second) {
        Some(&(pos, rot)) => {
            let anchor = pos + rotate_2d(Vec2::from_array(joint.anchor_second), rot);
            Some((pos, anchor))
        }
        None => {
            missing_targets.push(joint.second.clone());
            None
        }
    };
    JointGeometry {
        first,
        second,
        missing_targets,
    }
}

fn extract_rotation_rad(values: &BTreeMap<String, Value>) -> f32 {
    values
        .get("engine.transform")
        .and_then(|t| t.get("rotation_deg"))
        .and_then(Value::as_f64)
        .map_or(0.0, |deg| (deg as f32).to_radians())
}

pub(crate) fn collect_scene_physics(studio: &StudioState) -> ScenePhysicsGizmos {
    let mut live_poses: BTreeMap<SceneEntityId, (Vec2, f32)> = BTreeMap::new();
    if let Some(pie) = &studio.pie {
        for (&sid, &ecs_e) in &pie.session.map.scene_to_ecs {
            if let Ok(tf) = pie.session.world().get::<&Transform>(ecs_e) {
                live_poses.insert(sid, (tf.position.truncate(), tf.rotation_2d()));
            }
        }
    }

    let mut bodies = Vec::new();
    let mut body_poses: BTreeMap<String, (Vec2, f32)> = BTreeMap::new();
    let mut raw_joints: Vec<(SceneEntityId, Vec2, Joint2d)> = Vec::new();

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
        let (position, rotation) = live_poses
            .get(&id)
            .copied()
            .unwrap_or_else(|| (extract_xy(&values), extract_rotation_rad(&values)));

        if let Some(raw_body) = values.get(RIGID_BODY_COMPONENT)
            && let Some(settings) = raw_body.get("settings")
            && let Ok(body) = serde_json::from_value::<RigidBody2d>(settings.clone())
            && body.validate().is_ok()
        {
            body_poses.insert(body.id.clone(), (position, rotation));
            bodies.push(BodyGizmo {
                entity: id,
                position,
                rotation,
                body,
            });
        }

        if let Some(raw_joint) = values.get(JOINT_COMPONENT)
            && let Some(settings) = raw_joint.get("settings")
            && let Ok(joint) = serde_json::from_value::<Joint2d>(settings.clone())
            && joint.validate().is_ok()
        {
            raw_joints.push((id, position, joint));
        }
    }

    let joints = raw_joints
        .into_iter()
        .map(|(entity, fallback_pos, joint)| {
            let geometry = resolve_joint_geometry(&joint, &body_poses);
            JointGizmo {
                entity,
                fallback_pos,
                joint,
                geometry,
            }
        })
        .collect();

    ScenePhysicsGizmos { bodies, joints }
}

fn body_palette(body: &RigidBody2d) -> (Color32, Color32) {
    if body.collider.sensor {
        return (
            Color32::from_rgba_unmultiplied(214, 140, 255, 240),
            Color32::from_rgba_unmultiplied(214, 140, 255, 36),
        );
    }
    match body.kind {
        BodyKind::Dynamic => (
            Color32::from_rgba_unmultiplied(245, 164, 66, 240),
            Color32::from_rgba_unmultiplied(245, 164, 66, 40),
        ),
        BodyKind::Kinematic => (
            Color32::from_rgba_unmultiplied(79, 195, 247, 240),
            Color32::from_rgba_unmultiplied(79, 195, 247, 40),
        ),
        BodyKind::Fixed => (
            Color32::from_rgba_unmultiplied(126, 200, 164, 230),
            Color32::from_rgba_unmultiplied(126, 200, 164, 30),
        ),
    }
}

fn body_kind_label(body: &RigidBody2d) -> &'static str {
    if body.collider.sensor {
        "sensor"
    } else {
        match body.kind {
            BodyKind::Fixed => "fixed",
            BodyKind::Kinematic => "kinematic",
            BodyKind::Dynamic => "dynamic",
        }
    }
}

pub(crate) struct PhysicsGizmos {
    pub visible: bool,
}

impl Default for PhysicsGizmos {
    fn default() -> Self {
        Self { visible: true }
    }
}

impl PhysicsGizmos {
    pub fn draw(&self, ui: &Ui, studio: &StudioState, rect: Rect, viewport: Vec2, ppp: f32) {
        if !self.visible {
            return;
        }
        let tile = studio.doc.tile_size.max(1) as f32;
        let painter = ui.painter().with_clip_rect(rect);
        let project = |p: Vec2| -> Pos2 {
            let screen = studio.camera().world_to_screen(p, viewport, tile) / ppp;
            rect.min + egui::vec2(screen.x, screen.y)
        };
        for (colour, outline) in destruction_outlines(studio) {
            let [r, g, b, _] = colour;
            let pts: Vec<Pos2> = outline.iter().map(|&p| project(p)).collect();
            painter.add(egui::Shape::line(
                pts,
                Stroke::new(1.2, Color32::from_rgb(r, g, b)),
            ));
        }

        let snapshot = collect_scene_physics(studio);
        if snapshot.bodies.is_empty() && snapshot.joints.is_empty() {
            return;
        }

        for item in &snapshot.bodies {
            let selected = studio.selected_entity == Some(item.entity) && studio.pie.is_none();
            let (stroke_col, fill_col) = body_palette(&item.body);
            let width = if selected { 2.2 } else { 1.5 };
            let offset = item.body.collider.offset;

            match &item.body.collider.shape {
                Shape::Polygon { points } => {
                    let outline = polygon_outline(item.position, offset, points, item.rotation);
                    let pts: Vec<Pos2> = outline.iter().map(|&p| project(p)).collect();
                    let poly = pts[..pts.len().saturating_sub(1)].to_vec();
                    painter.add(egui::Shape::convex_polygon(poly, fill_col, Stroke::NONE));
                    if selected {
                        painter.add(egui::Shape::line(
                            pts.clone(),
                            Stroke::new(3.6, Color32::from_rgba_unmultiplied(255, 255, 255, 210)),
                        ));
                    }
                    painter.add(egui::Shape::line(pts, Stroke::new(width, stroke_col)));
                }
                &Shape::Box { half } => {
                    let outline = box_outline(item.position, offset, half, item.rotation);
                    let pts: Vec<Pos2> = outline.iter().map(|&p| project(p)).collect();
                    let poly = pts[..4].to_vec();
                    painter.add(egui::Shape::convex_polygon(poly, fill_col, Stroke::NONE));
                    if selected {
                        painter.add(egui::Shape::line(
                            pts.clone(),
                            Stroke::new(3.6, Color32::from_rgba_unmultiplied(255, 255, 255, 210)),
                        ));
                    }
                    painter.add(egui::Shape::line(pts, Stroke::new(width, stroke_col)));
                }
                &Shape::Circle { radius } => {
                    let (ring, spoke) =
                        circle_outline(item.position, offset, radius, item.rotation);
                    let pts: Vec<Pos2> = ring.iter().map(|&p| project(p)).collect();
                    let poly = pts[..pts.len().saturating_sub(1)].to_vec();
                    painter.add(egui::Shape::convex_polygon(poly, fill_col, Stroke::NONE));
                    if selected {
                        painter.add(egui::Shape::line(
                            pts.clone(),
                            Stroke::new(3.6, Color32::from_rgba_unmultiplied(255, 255, 255, 210)),
                        ));
                    }
                    painter.add(egui::Shape::line(pts, Stroke::new(width, stroke_col)));
                    painter.line_segment(
                        [project(spoke[0]), project(spoke[1])],
                        Stroke::new(1.2, stroke_col),
                    );
                }
            }

            // Show initial velocity arrow in Edit mode when authored non-zero.
            if studio.pie.is_none() {
                let vel = Vec2::from_array(item.body.velocity);
                if vel.length_squared() > 0.01 {
                    let start = project(item.position);
                    let end = project(item.position + vel * 0.25);
                    painter.line_segment(
                        [start, end],
                        Stroke::new(1.6, Color32::from_rgb(255, 214, 96)),
                    );
                    painter.circle_filled(end, 2.5, Color32::from_rgb(255, 214, 96));
                }
            }

            if selected {
                let label = format!("{} ({})", item.body.id, body_kind_label(&item.body));
                painter.text(
                    project(item.position) + egui::vec2(6.0, -14.0),
                    egui::Align2::LEFT_BOTTOM,
                    label,
                    egui::FontId::proportional(11.5),
                    Color32::WHITE,
                );
            }
        }

        for item in &snapshot.joints {
            let selected = studio.selected_entity == Some(item.entity) && studio.pie.is_none();
            let tether = Color32::from_rgba_unmultiplied(255, 224, 130, 125);
            let pin_ok = Color32::from_rgb(255, 214, 96);
            let pin_err = Color32::from_rgb(255, 107, 107);

            if let Some((body_a, anchor_a)) = item.geometry.first {
                painter.line_segment(
                    [project(body_a), project(anchor_a)],
                    Stroke::new(1.1, tether),
                );
            }
            if let Some((body_b, anchor_b)) = item.geometry.second {
                painter.line_segment(
                    [project(body_b), project(anchor_b)],
                    Stroke::new(1.1, tether),
                );
            }

            match (item.geometry.first, item.geometry.second) {
                (Some((_, anchor_a)), Some((_, anchor_b))) => {
                    let pa = project(anchor_a);
                    let pb = project(anchor_b);
                    let misaligned = anchor_a.distance(anchor_b) > 2.5;
                    let link_col = if misaligned { pin_err } else { pin_ok };
                    painter.line_segment(
                        [pa, pb],
                        Stroke::new(if selected { 2.4 } else { 1.6 }, link_col),
                    );
                    let radius = if selected { 4.5 } else { 3.2 };
                    for p in [pa, pb] {
                        if selected {
                            painter.circle_stroke(
                                p,
                                radius + 1.8,
                                Stroke::new(1.5, Color32::WHITE),
                            );
                        }
                        painter.circle_stroke(p, radius, Stroke::new(1.6, link_col));
                        painter.circle_filled(p, 1.4, Color32::WHITE);
                    }
                    if selected {
                        let mid = project((anchor_a + anchor_b) * 0.5);
                        painter.text(
                            mid + egui::vec2(6.0, -8.0),
                            egui::Align2::LEFT_BOTTOM,
                            format!(
                                "{} ({} <-> {})",
                                item.joint.id, item.joint.first, item.joint.second
                            ),
                            egui::FontId::proportional(11.5),
                            Color32::WHITE,
                        );
                    }
                }
                _ => {
                    let marker = project(item.geometry.midpoint().unwrap_or(item.fallback_pos));
                    painter.circle_stroke(marker, 5.0, Stroke::new(2.0, pin_err));
                    if selected || !item.geometry.missing_targets.is_empty() {
                        painter.text(
                            marker + egui::vec2(7.0, -7.0),
                            egui::Align2::LEFT_BOTTOM,
                            format!(
                                "Joint '{}': missing {}",
                                item.joint.id,
                                item.geometry.missing_targets.join(", ")
                            ),
                            egui::FontId::proportional(11.0),
                            pin_err,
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
    use engine_scene::SceneDocument;

    #[test]
    fn rotated_box_and_circle_gizmos_transform_offset_and_orientation() {
        let half_turn = std::f32::consts::FRAC_PI_2;
        let box_pts = box_outline(Vec2::new(10.0, 20.0), [4.0, 0.0], [6.0, 2.0], half_turn);
        assert_eq!(box_pts[0], box_pts[4]);
        // Local offset (4, 0) rotated +90 deg becomes (0, 4) -> world center (10, 24).
        let avg = (box_pts[0] + box_pts[1] + box_pts[2] + box_pts[3]) * 0.25;
        assert!((avg - Vec2::new(10.0, 24.0)).length() < 1e-4);
        // Box width/height swap under 90 deg rotation: span X is 4, span Y is 12.
        let min_x = box_pts.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
        let max_x = box_pts
            .iter()
            .map(|p| p.x)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = box_pts.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        let max_y = box_pts
            .iter()
            .map(|p| p.y)
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(((max_x - min_x) - 4.0).abs() < 1e-4);
        assert!(((max_y - min_y) - 12.0).abs() < 1e-4);

        let (ring, spoke) = circle_outline(Vec2::new(10.0, 20.0), [0.0, 2.0], 5.0, half_turn);
        assert_eq!(ring.len(), 33);
        // Local offset (0, 2) rotated +90 deg is (-2, 0) -> center (8, 20), spoke tip (8, 25).
        assert!((spoke[0] - Vec2::new(8.0, 20.0)).length() < 1e-4);
        assert!((spoke[1] - Vec2::new(8.0, 25.0)).length() < 1e-4);
    }

    #[test]
    fn a_polygon_gizmo_closes_its_authored_corners_under_offset_and_rotation() {
        let half_turn = std::f32::consts::FRAC_PI_2;
        let wedge = [[-7.0, 5.0], [7.0, 5.0], [2.0, -6.0]];
        let pts = polygon_outline(Vec2::new(10.0, 20.0), [4.0, 0.0], &wedge, half_turn);
        assert_eq!(pts.len(), 4);
        assert_eq!(pts[0], pts[3], "closed");
        // Local (4 - 7, 5) = (-3, 5) rotated +90 deg is (-5, -3), so world (5, 17).
        assert!(
            (pts[0] - Vec2::new(5.0, 17.0)).length() < 1e-4,
            "{:?}",
            pts[0]
        );
        // Every authored corner is drawn, in order.
        let unrotated = polygon_outline(Vec2::ZERO, [0.0, 0.0], &wedge, 0.0);
        let corners: Vec<[f32; 2]> = unrotated[..3].iter().map(|p| p.to_array()).collect();
        assert_eq!(corners, wedge);
    }

    #[test]
    fn joint_geometry_resolves_rotated_anchors_and_reports_missing_targets() {
        let mut bodies = BTreeMap::new();
        bodies.insert("dock".to_owned(), (Vec2::new(100.0, 50.0), 0.0));
        bodies.insert(
            "plank".to_owned(),
            (Vec2::new(110.0, 50.0), std::f32::consts::FRAC_PI_2),
        );
        let ok_joint = Joint2d {
            id: "hinge".into(),
            first: "dock".into(),
            second: "plank".into(),
            anchor_first: [10.0, 0.0],
            anchor_second: [0.0, -4.0],
        };
        let geom = resolve_joint_geometry(&ok_joint, &bodies);
        assert!(geom.missing_targets.is_empty());
        assert!((geom.first.unwrap().1 - Vec2::new(110.0, 50.0)).length() < 1e-4);
        // (0, -4) rotated +90 deg is (+4, 0) -> (114, 50).
        assert!((geom.second.unwrap().1 - Vec2::new(114.0, 50.0)).length() < 1e-4);

        let broken_joint = Joint2d {
            id: "broken".into(),
            first: "dock".into(),
            second: "missing-body".into(),
            anchor_first: [0.0, 0.0],
            anchor_second: [0.0, 0.0],
        };
        let broken = resolve_joint_geometry(&broken_joint, &bodies);
        assert_eq!(broken.missing_targets, vec!["missing-body"]);
        assert!(broken.second.is_none());
    }

    #[test]
    fn depot_scene_resolves_all_nineteen_bodies_and_seven_hinges() {
        let doc =
            SceneDocument::from_json(include_str!("../../../testdata/dynamics/depot.scene.json"))
                .expect("load depot.scene.json");
        let mut studio = StudioState::new_with_sample();
        studio.doc = doc;
        let snapshot = collect_scene_physics(&studio);
        assert_eq!(snapshot.bodies.len(), 19);
        assert_eq!(snapshot.joints.len(), 7);
        assert!(
            snapshot
                .joints
                .iter()
                .all(|j| j.geometry.missing_targets.is_empty())
        );
        // Verify hinge-0 connects dock (52+54, 155-8) = (106, 147) to plank-0 (115-9, 147) = (106, 147).
        let h0 = snapshot
            .joints
            .iter()
            .find(|j| j.joint.id == "hinge-0")
            .unwrap();
        assert!((h0.geometry.first.unwrap().1 - Vec2::new(106.0, 147.0)).length() < 1e-4);
        assert!((h0.geometry.second.unwrap().1 - Vec2::new(106.0, 147.0)).length() < 1e-4);
    }

    #[test]
    fn studio_play_steps_dynamic_physics_without_mutating_authored_scene() {
        let doc =
            SceneDocument::from_json(include_str!("../../../testdata/dynamics/depot.scene.json"))
                .expect("load depot.scene.json");
        let mut studio = StudioState::new_with_sample();
        studio.doc = doc.clone();
        studio.start_play().expect("start Play on depot");
        for _ in 0..45 {
            studio.step_play(1.0 / 60.0, Vec2::ZERO);
        }
        assert_eq!(studio.pie.as_ref().unwrap().dynamics_tick, 45);
        let live = collect_scene_physics(&studio);
        let plank = live
            .bodies
            .iter()
            .find(|b| b.body.id == "plank-2")
            .expect("plank-2 live gizmo");
        assert!(
            plank.position.y > 147.5,
            "expected dynamic drawbridge plank-2 to sag under gravity, got y={}",
            plank.position.y
        );
        assert_eq!(studio.doc, doc);
        studio.stop_play();
        assert_eq!(studio.doc, doc);
    }
}
