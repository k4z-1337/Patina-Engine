//! Map viewport geometry for the scene's lighting components and fitted sidecar primitives.
use crate::{StudioState, state::extract_xy};
use egui::{Color32, Pos2, Rect, Stroke, Ui};
use engine_assets::{AssetServer, Handle};
use engine_core::{lights2d::SpotLight, world_space::from_plane};
use engine_render::lighting::{GableAxis, PartShape};
use engine_scene::{
    SceneProxySource,
    lights2d::{point_light, spot_light},
};
use engine_sprite::{ProxySidecarAsset, proxy_sidecar::Object};
use glam::{Vec2, Vec3};
use std::{
    collections::BTreeMap,
    f32::consts::{FRAC_PI_2, TAU},
    path::{Component, Path, PathBuf},
    time::{Duration, Instant},
};

/// A small set of world-space polylines suitable for the 2D viewport and geometry tests.
type Wires = Vec<Vec<Vec3>>;
fn ellipse(c: Vec3, u: Vec3, v: Vec3) -> Vec<Vec3> {
    (0..=32)
        .map(|i| {
            let (s, k) = (TAU * i as f32 / 32.).sin_cos();
            c + u * k + v * s
        })
        .collect()
}
fn box_wires(lo: Vec3, hi: Vec3) -> Wires {
    let ring = |z| {
        vec![
            Vec3::new(lo.x, lo.y, z),
            Vec3::new(hi.x, lo.y, z),
            Vec3::new(hi.x, hi.y, z),
            Vec3::new(lo.x, hi.y, z),
            Vec3::new(lo.x, lo.y, z),
        ]
    };
    let bottom = ring(lo.z);
    let top = ring(hi.z);
    let mut out: Wires = bottom
        .iter()
        .zip(&top)
        .take(4)
        .map(|(&a, &b)| vec![a, b])
        .collect();
    out.extend([bottom, top]);
    out
}
fn cylinder(center: Vec2, radii: Vec2, h: [f32; 2]) -> Wires {
    let u = Vec3::X * radii.x;
    let v = Vec3::Y * radii.y;
    let mut lines: Wires = h
        .into_iter()
        .map(|z| ellipse(center.extend(z), u, v))
        .collect();
    for offset in [u, v, -u, -v] {
        lines.push(vec![
            center.extend(h[0]) + offset,
            center.extend(h[1]) + offset,
        ]);
    }
    lines
}
fn shape_wires(shape: PartShape) -> Wires {
    match shape {
        PartShape::Box { min, max } => box_wires(min, max),
        PartShape::Silhouette {
            plane_y,
            thickness,
            x,
            h,
            ..
        } => box_wires(
            Vec3::new(x[0], plane_y - thickness, h[0]),
            Vec3::new(x[1], plane_y, h[1]),
        ),
        PartShape::Gable {
            min,
            max,
            eave,
            ridge,
            axis,
        } => {
            let mut out = box_wires(min.extend(0.), max.extend(eave));
            let mid = (min + max) * 0.5;
            let (a, b, dx) = match axis {
                GableAxis::X => (
                    Vec3::new(min.x, mid.y, ridge),
                    Vec3::new(max.x, mid.y, ridge),
                    Vec3::Y * (max.y - mid.y),
                ),
                GableAxis::Y => (
                    Vec3::new(mid.x, min.y, ridge),
                    Vec3::new(mid.x, max.y, ridge),
                    Vec3::X * (max.x - mid.x),
                ),
            };
            for tip in [a, b] {
                let base = tip.truncate().extend(eave);
                out.push(vec![base - dx, tip, base + dx]);
            }
            out.push(vec![a, b]);
            out
        }
        PartShape::Cylinder { center, radii, h } => cylinder(center, radii, h),
        PartShape::Ellipsoid { center, radii } => {
            let (x, y, z) = (Vec3::X * radii.x, Vec3::Y * radii.y, Vec3::Z * radii.z);
            vec![
                ellipse(center, x, y),
                ellipse(center, x, z),
                ellipse(center, y, z),
            ]
        }
        PartShape::Capsule { center, radius, h } => {
            let equator = h[1] - radius;
            let base = equator.max(h[0]);
            let start = ((base - equator) / radius).clamp(0., 1.).asin();
            let mut out = if equator > h[0] {
                cylinder(center, Vec2::splat(radius), [h[0], equator])
            } else {
                vec![ellipse(
                    center.extend(base),
                    Vec3::X * radius * start.cos(),
                    Vec3::Y * radius * start.cos(),
                )]
            };
            for dir in [Vec3::X, Vec3::Y, Vec3::NEG_X, Vec3::NEG_Y] {
                out.push(
                    (0..=12)
                        .map(|i| {
                            let (s, c) = (start + (FRAC_PI_2 - start) * i as f32 / 12.).sin_cos();
                            center.extend(equator) + (dir * c + Vec3::Z * s) * radius
                        })
                        .collect(),
                );
            }
            out
        }
    }
}
fn cone_wires(plane: Vec2, spot: &SpotLight) -> Wires {
    let origin = from_plane(plane, spot.height);
    let axis = spot.direction;
    let u = axis.any_orthonormal_vector();
    let v = axis.cross(u);
    let mut out = vec![vec![origin, origin + axis * spot.radius]];
    for deg in [spot.inner_deg, spot.outer_deg] {
        let (s, c) = deg.to_radians().sin_cos();
        let ring = ellipse(
            origin + axis * (spot.radius * c),
            u * spot.radius * s,
            v * spot.radius * s,
        );
        if deg == spot.outer_deg {
            for i in [0, 8, 16, 24] {
                out.push(vec![origin, ring[i]]);
            }
        }
        out.push(ring);
    }
    out
}

#[derive(Default)]
pub(crate) struct LightingGizmos {
    pub visible: bool,
    root: PathBuf,
    assets: AssetServer,
    handles: BTreeMap<String, Handle<ProxySidecarAsset>>,
    last_pump: Option<Instant>,
}
impl LightingGizmos {
    fn switch_project(&mut self, root: &Path) {
        if self.root != root {
            self.root = root.to_path_buf();
            self.assets = AssetServer::new(root.to_string_lossy());
            self.handles.clear();
            self.last_pump = None;
        }
    }
    fn proxy(&mut self, source: &SceneProxySource) -> Result<Option<&Object>, String> {
        let path = Path::new(&source.sidecar);
        if source.sidecar.is_empty()
            || !path.components().all(|x| matches!(x, Component::Normal(_)))
        {
            return Err("Select a project-relative lighting sidecar".into());
        }
        let h = self
            .handles
            .entry(source.sidecar.clone())
            .or_insert_with(|| ProxySidecarAsset::load(&mut self.assets, &source.sidecar));
        if let Some(a) = self.assets.get(h) {
            return a
                .object(&source.object)
                .map(Some)
                .ok_or_else(|| format!("No proxy object '{}'", source.object));
        }
        match self.assets.state(h) {
            engine_assets::AssetLoadState::Failed(e) => Err(e),
            _ => Ok(None),
        }
    }
    pub fn draw(&mut self, ui: &Ui, studio: &StudioState, rect: Rect, viewport: Vec2, ppp: f32) {
        let root = studio.files.project_root.clone().unwrap_or_else(|| {
            crate::ScriptWorkspaceState::project_root_for_scene(&studio.scene_path)
        });
        self.switch_project(&root);
        if self
            .last_pump
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(200))
        {
            self.assets.pump(&mut engine_core::Resources::new());
            self.last_pump = Some(Instant::now());
        }
        let tile = studio.doc.tile_size.max(1) as f32;
        let painter = ui.painter().with_clip_rect(rect);
        let project = |p: Vec3| {
            // A change in H lifts the point vertically after projecting its ground position.
            let ground = studio
                .camera()
                .world_to_screen(p.truncate(), viewport, tile);
            let v = (ground - Vec2::Y * p.z * studio.camera().effective_px_scale()) / ppp;
            rect.min + egui::vec2(v.x, v.y)
        };
        let stroke = |lines: Wires, origin: Vec3, scale: Vec3, color: Color32| {
            for line in lines {
                let points = line
                    .into_iter()
                    .map(|v| project(origin + v * scale))
                    .collect::<Vec<Pos2>>();
                painter.add(egui::Shape::line(points, Stroke::new(1.3, color)));
            }
        };
        for (id, record) in &studio.doc.entities {
            let Ok(values) = record.resolve_components(&studio.registry, &studio.prefabs) else {
                continue;
            };
            if values
                .get("engine.visibility")
                .and_then(|v| v["visible"].as_bool())
                == Some(false)
            {
                continue;
            }
            let xy = extract_xy(&values);
            let selected = studio.selected_entity == Some(*id);
            if let Some(light) = values
                .get("engine.point_light2d")
                .and_then(|v| point_light(v).ok())
            {
                let line = ellipse(
                    xy.extend(0.),
                    Vec3::X * light.radius,
                    Vec3::Y * light.radius,
                );
                stroke(vec![line], Vec3::ZERO, Vec3::ONE, Color32::GOLD);
            }
            if let Some(light) = values
                .get("engine.spot_light2d")
                .and_then(|v| spot_light(v).ok())
            {
                stroke(cone_wires(xy, &light), Vec3::ZERO, Vec3::ONE, Color32::GOLD);
            }
            if let Some(v) = values.get("engine.proxy_sidecar")
                && let Ok(source) = serde_json::from_value(v.clone())
            {
                match self.proxy(&source) {
                    Ok(Some(obj)) => {
                        let scale_xy = values
                            .get("engine.transform")
                            .and_then(|t| {
                                serde_json::from_value::<Vec2>(t["scale_xy"].clone()).ok()
                            })
                            .unwrap_or(Vec2::ONE);
                        let scale = Vec3::new(scale_xy.x, scale_xy.y, scale_xy.y);
                        for part in &obj.proxy {
                            let color = if !part.flags().casts || !obj.casts {
                                Color32::LIGHT_BLUE
                            } else if selected {
                                Color32::WHITE
                            } else {
                                Color32::LIGHT_GREEN
                            };
                            stroke(shape_wires(part.shape()), xy.extend(0.), scale, color);
                        }
                        for anchor in &obj.lights {
                            let q = xy.extend(0.)
                                + Vec3::from_array(anchor.pos.map(|f| f as f32)) * scale;
                            painter.circle_stroke(project(q), 4., Stroke::new(1.5, Color32::GOLD));
                        }
                    }
                    Err(e) if selected => {
                        painter.text(
                            project(xy.extend(0.)),
                            egui::Align2::LEFT_TOP,
                            e,
                            egui::FontId::proportional(12.),
                            Color32::LIGHT_RED,
                        );
                    }
                    _ => {}
                }
            }
        }
        ui.ctx().request_repaint_after(Duration::from_millis(200));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::{Color, world_space::to_plane};
    use serde_json::json;
    #[test]
    fn sidecar_loader_and_cone_geometry_share_scene_world_bounds() {
        let doc = json!({"version":1,"units":"world_px","objects":{"post":{"image":"post.png","image_sha256":"fixture","pivot_px":[3,8],"class":"small_prop","fit":"reviewed","reviewed":true,"proxy":[{"type":"capsule","center":[0,0],"radius":4,"h":[10,13]},{"type":"gable","x0":-4,"x1":4,"y0":-2,"y1":2,"eave":2,"ridge":5}]}}});
        let asset = ProxySidecarAsset::decode("post.proxy.json", &doc.to_string()).unwrap();
        let object = asset.object("post").unwrap();
        let cap = shape_wires(object.proxy[0].shape());
        let points = cap.iter().flatten().collect::<Vec<_>>();
        assert!(points.iter().all(|p| p.z >= 10. && p.z <= 13.0001));
        assert!(points.iter().any(|p| p.z == 13.));
        let gable = shape_wires(object.proxy[1].shape());
        assert!(
            gable
                .iter()
                .any(|r| r == &vec![Vec3::new(0., -2., 5.), Vec3::new(0., 2., 5.)])
        );
        let spot = SpotLight::new(Color::WHITE, 50., Vec3::new(2., 1., -1.).normalize())
            .with_height(12.)
            .with_cone(12., 35.);
        let anchor = Vec2::new(16., 8.);
        let lines = cone_wires(anchor, &spot);
        assert_eq!(to_plane(lines[0][0]), anchor);
        let outer = lines.last().unwrap();
        for p in outer {
            let ray = *p - lines[0][0];
            assert!((ray.length() - 50.).abs() < 0.0001);
            assert!(
                (ray.normalize().dot(spot.direction) - 35_f32.to_radians().cos()).abs() < 0.0001
            );
        }
    }
    #[test]
    fn scene_and_prefab_lights_instantiate_the_renderer_components() {
        use engine_render::{PointLight2d, lighting::SpotLight};
        use engine_scene::{
            ComponentRegistry, EntityRecord, PrefabDocument, PrefabRegistry, SceneDocument,
        };
        let registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::default();
        prefabs.register(
            PrefabDocument::new("lamp", "Lamp", "Lights").with_component(
                "engine.spot_light2d",
                json!({"direction":[0,2,-2],"radius":80,"height":13}),
            ),
        );
        let mut scene = SceneDocument::new_template("yard", 16);
        let id = scene.allocate_entity_id();
        let rec = EntityRecord {
            extra: Default::default(),
            id,
            prefab: Some("lamp".into()),
            components: BTreeMap::from([
                ("engine.point_light2d".into(), json!({"color":[1,0,0,1]})),
                ("engine.spot_light2d".into(), json!({"radius":60})),
            ]),
        };
        scene.entities.insert(id, rec);
        let mut world = engine_core::World::new();
        let placed = scene
            .instantiate(&mut world, &registry, &prefabs)
            .unwrap()
            .scene_to_ecs[&id];
        let cone = world.get::<&SpotLight>(placed).unwrap();
        assert_eq!((cone.height, cone.radius), (13., 60.));
        assert!((cone.direction.length() - 1.).abs() < 1e-6);
        assert_eq!(
            world.get::<&PointLight2d>(placed).unwrap().color,
            Color::rgb(1., 0., 0.)
        );
        assert!(spot_light(&json!({"direction":[0,0,0]})).is_err());
    }
}
