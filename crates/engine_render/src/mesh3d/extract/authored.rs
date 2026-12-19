//! Authored render order belongs to the source document. The legacy route
//! intentionally uses ECS ordering only if no authored contract is present.
use engine_core::{
    Entity, InheritedVisibility, RenderOrderAudit3d, RenderOrderContract3d, RenderOrderError3d,
    RenderOrderKey3d, Resources, Transform, Visibility, World,
};
use engine_mesh::{Camera3d, Light3d, LightKind3d, Mesh3d};

use super::{
    DirectionalLight, ExtractedDirLight3d, ExtractedLocalLight3d, ExtractedLocalLightKind3d,
    ExtractedScene3d, PointLight2d, SpotLight, hidden, resolve_interpolated_world_matrix_3d,
};

/// A non-document camera for one editor view or capture only. Pass it in the
/// extraction resources for that view. It never joins the simulation world.
#[derive(Debug, Clone, PartialEq)]
pub struct Camera3dOverride {
    pub camera: Camera3d,
    pub transform: Transform,
}

impl Camera3dOverride {
    /// Editor lens settings are independent of the active game camera.
    pub fn editor(transform: Transform) -> Self {
        Self {
            camera: Camera3d::editor(),
            transform,
        }
    }
}

impl Default for Camera3dOverride {
    fn default() -> Self {
        Self::editor(engine_core::editor_camera3d::default_transform())
    }
}

/// Only authored keys are portable. An unkeyed camera is a code-owned view
/// with a process-local handle, never a scene ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraRef3d {
    Authored(RenderOrderKey3d),
    Editor,
    Unkeyed(u64),
}

impl CameraRef3d {
    /// Identifier for capture metadata, preserving all 64 scene ID bits.
    pub fn camera_id(self) -> Option<String> {
        match self {
            Self::Authored(key) => Some(key.scene_entity.to_string()),
            Self::Editor => Some("editor".to_owned()),
            Self::Unkeyed(_) => None,
        }
    }
}

/// Counts before view-dependent culling. Even a world without an eligible
/// camera reports binding failures, so a capture cannot reuse a prior frame.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ExtractionReport3d {
    pub authored: bool,
    pub render_order_rejected: u32,
    pub first_error: Option<RenderOrderError3d>,
    pub camera: Option<CameraRef3d>,
    pub cameras: u64,
    pub eligible_cameras: u64,
    pub meshes: u64,
    pub eligible_meshes: u64,
    pub directionals: u64,
    pub eligible_directionals: u64,
    pub locals: u64,
    pub eligible_locals: u64,
    pub invalid_transforms: u64,
    pub invalid_lights: u64,
}

/// The key is independent of component iteration and asset arrival. Query the
/// union before selecting the camera since a duplicate can be on another role.
pub(super) struct Order {
    audit: Option<RenderOrderAudit3d>,
    pub report: ExtractionReport3d,
}

impl Order {
    pub fn inspect(world: &World, res: &Resources) -> Result<Self, RenderOrderError3d> {
        let mut report = ExtractionReport3d::default();
        let mut audit = None;
        if res.get::<RenderOrderContract3d>().is_some() {
            report.authored = true;
            let mut entities = Vec::new();
            macro_rules! role {
                ($ty:ty) => {
                    entities.extend(world.query::<(Entity, &$ty)>().iter().map(|(e, _)| e));
                };
            }
            role!(Camera3d);
            role!(Mesh3d);
            role!(DirectionalLight);
            role!(PointLight2d);
            role!(SpotLight);
            role!(Light3d);
            let checked = RenderOrderAudit3d::inspect(entities, |e| {
                world.get::<&RenderOrderKey3d>(e).ok().map(|key| *key)
            })?;
            report.render_order_rejected = checked.rejected;
            report.first_error = checked.first_error;
            audit = Some(checked);
        }
        Ok(Self { audit, report })
    }

    pub fn key(&self, entity: Entity) -> Option<RenderOrderKey3d> {
        match &self.audit {
            Some(checked) => checked.key(entity),
            None => Some(RenderOrderKey3d::root(entity.to_bits().get())),
        }
    }

    pub fn camera(&mut self, world: &World, res: &Resources) -> Option<CameraChoice> {
        let mut best: Option<(i32, RenderOrderKey3d, Entity, Camera3d)> = None;
        let mut q = world.query::<(
            Entity,
            &Camera3d,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, camera, vis, inh) in q.iter() {
            self.report.cameras += 1;
            if !camera.active || hidden(vis, inh) {
                continue;
            }
            let Some(key) = self.key(entity) else {
                continue;
            };
            self.report.eligible_cameras += 1;
            if best
                .as_ref()
                .is_none_or(|(order, prior, ..)| (camera.order, key) < (*order, *prior))
            {
                best = Some((camera.order, key, entity, camera.clone()));
            }
        }
        let selected = if let Some(view) = res.get::<Camera3dOverride>() {
            CameraChoice {
                reference: CameraRef3d::Editor,
                source: CameraSource::Override(view.transform),
                camera: view.camera.clone(),
            }
        } else {
            let (_, key, entity, camera) = best?;
            let reference = if self.report.authored {
                CameraRef3d::Authored(key)
            } else {
                CameraRef3d::Unkeyed(key.scene_entity)
            };
            CameraChoice {
                reference,
                source: CameraSource::World(entity),
                camera,
            }
        };
        self.report.camera = Some(selected.reference);
        Some(selected)
    }

    pub fn lights(&mut self, world: &World, alpha: f32, scene: &mut ExtractedScene3d) {
        let mut query = world.query::<(
            Entity,
            &Light3d,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, light, vis, inh) in query.iter() {
            match light.kind() {
                LightKind3d::Directional => self.report.directionals += 1,
                LightKind3d::Point | LightKind3d::Spot => self.report.locals += 1,
            }
            if hidden(vis, inh) || light.intensity() <= 0.0 {
                continue;
            }
            let Some(key) = self.key(entity) else {
                continue;
            };
            let Some(frame) = resolve_interpolated_world_matrix_3d(
                entity,
                world,
                alpha,
                self.report.authored,
                &mut scene.interp_cache,
                &mut scene.scratch_chain,
            )
            .filter(|frame| {
                let m = frame.matrix;
                m.is_finite() && m.determinant().is_finite() && m.determinant() != 0.0
            }) else {
                self.report.invalid_transforms += 1;
                continue;
            };
            let position_yup = frame.matrix.w_axis.truncate();
            let rotation = if self.report.authored {
                frame.rotation
            } else {
                frame.matrix.to_scale_rotation_translation().1
            };
            if !rotation.is_finite() || rotation.length_squared() <= 0.0 {
                self.report.invalid_transforms += 1;
                continue;
            };
            let Ok(direction_yup) = light.world_direction(rotation.normalize()) else {
                self.report.invalid_lights += 1;
                continue;
            };
            let color_times_intensity = light.linear_rgb() * light.intensity();
            if !color_times_intensity.is_finite() {
                self.report.invalid_lights += 1;
                continue;
            }
            let kind = match light.kind() {
                LightKind3d::Directional => {
                    self.report.eligible_directionals += 1;
                    scene.lights.directionals.push(ExtractedDirLight3d {
                        order_key: key,
                        stable_id: key.scene_entity,
                        direction_yup,
                        color_times_intensity,
                        intensity: light.intensity(),
                        shadows: light.casts_shadows(),
                    });
                    continue;
                }
                LightKind3d::Point => ExtractedLocalLightKind3d::Point,
                LightKind3d::Spot => {
                    let (cos_inner, cos_outer) = light.cone_cosines();
                    ExtractedLocalLightKind3d::Spot {
                        direction_yup,
                        cos_inner,
                        cos_outer,
                    }
                }
            };
            self.report.eligible_locals += 1;
            scene.lights.locals.push(ExtractedLocalLight3d {
                order_key: key,
                stable_id: key.scene_entity,
                position_yup,
                color_times_intensity,
                radius_m: light.radius_m(),
                bands: 0,
                kind,
            });
        }
    }
}

pub(super) fn unit(q: glam::Quat) -> bool {
    q.is_finite() && (q.as_dquat().length_squared() - 1.0).abs() <= 1e-4
}

pub(super) fn valid_pose(transform: Transform) -> bool {
    unit(transform.rotation)
        && transform.position.is_finite()
        && transform.scale.is_finite()
        && transform.scale.min_element() > 0.0
        && Camera3d::view_matrix(&transform).is_finite()
}

pub(super) enum CameraSource {
    World(Entity),
    Override(Transform),
}

pub(super) struct CameraChoice {
    pub reference: CameraRef3d,
    pub source: CameraSource,
    pub camera: Camera3d,
}
