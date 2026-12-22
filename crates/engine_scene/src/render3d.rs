//! GPU-free parameters shared by Studio, captures, validation and players.
//! Resolve the camera first. An editor view never mutates a game entity.

use engine_core::{
    Entity, GlobalTransform, InheritedVisibility, RenderOrderKey3d, Transform, Visibility, World,
};
use engine_ecs::Parent;
use engine_mesh::{AuthoredRenderResources3d, Camera3d, Light3d};
use glam::{Quat, Vec3};

use crate::SceneEntityId;
use crate::viewport::{ViewError, geometry3d::EditorPose3d};

/// Winning active, visible 3D game camera in an instantiated [`World`].
#[derive(Debug, Clone)]
pub struct ActiveCamera3d {
    pub id: SceneEntityId,
    pub entity: Entity,
    pub camera: Camera3d,
    pub world_transform: Transform,
}

/// The camera's sky mode determines whether the procedural dome is present.
/// The camera itself owns the aperture clear colour, independently of the bars.
#[must_use]
pub fn authored_3d_render_resources(camera: &Camera3d) -> AuthoredRenderResources3d {
    AuthoredRenderResources3d::v1(camera.sky_mode)
}

/// Validate the reversible viewport pose before narrowing for extraction.
/// A renderer can supply this pair as its frame-local camera override.
pub fn editor_camera_3d(pose: EditorPose3d) -> Result<(Camera3d, Transform), ViewError> {
    let (position, rotation) = pose.as_f32()?;
    Ok((
        Camera3d::editor(),
        Transform {
            position: Vec3::from_array(position),
            rotation: Quat::from_array(rotation),
            ..Transform::IDENTITY
        },
    ))
}

/// Select the winning active, visible [`Camera3d`] in an instantiated 3D [`World`], breaking
/// ties by `(camera.order, RenderOrderKey3d)` identically to `engine_render`'s authored extractor.
#[must_use]
pub fn select_active_camera_3d(world: &World) -> Option<ActiveCamera3d> {
    let mut best: Option<((i32, RenderOrderKey3d), ActiveCamera3d)> = None;
    for (entity, id, key, camera, tf, global, parent, vis, inh) in world
        .query::<(
            Entity,
            &SceneEntityId,
            &RenderOrderKey3d,
            &Camera3d,
            Option<&Transform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>()
        .iter()
    {
        if !camera.active || vis.is_some_and(|v| !v.visible) || inh.is_some_and(|v| !v.0) {
            continue;
        }
        let world_transform = if parent.is_some()
            && let Some(g) = global
            && g.0.is_finite()
        {
            let (scale, rotation, translation) = g.0.to_scale_rotation_translation();
            if rotation.is_finite() && rotation.length_squared() > 0.0 {
                Transform {
                    position: translation,
                    rotation: rotation.normalize(),
                    scale,
                }
            } else {
                tf.copied().unwrap_or(Transform::IDENTITY)
            }
        } else {
            tf.copied().unwrap_or(Transform::IDENTITY)
        };
        let rank = (camera.order, *key);
        if best.as_ref().is_none_or(|(prev_rank, _)| rank < *prev_rank) {
            best = Some((
                rank,
                ActiveCamera3d {
                    id: *id,
                    entity,
                    camera: camera.clone(),
                    world_transform,
                },
            ));
        }
    }
    best.map(|(_, active)| active)
}

/// Returns `true` when `world` contains at least one visible [`Light3d`] with finite positive
/// intensity (`intensity > 0.0`).
#[must_use]
pub fn has_active_light_3d(world: &World) -> bool {
    world
        .query::<(&Light3d, Option<&Visibility>, Option<&InheritedVisibility>)>()
        .iter()
        .any(|(light, vis, inh)| {
            light.intensity().is_finite()
                && light.intensity() > 0.0
                && !vis.is_some_and(|v| !v.visible)
                && !inh.is_some_and(|v| !v.0)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_mesh::{AuthoredCamera3d, AuthoredResolution3d, SkyMode3d};

    #[test]
    fn interactive_and_headless_views_have_identical_v1_defaults() {
        let (camera, transform) = editor_camera_3d(EditorPose3d::default()).unwrap();
        assert_eq!(
            camera,
            AuthoredCamera3d {
                resolution: AuthoredResolution3d::Native,
                ..Default::default()
            }
            .derive_camera()
            .unwrap()
        );
        assert_eq!(transform, engine_core::editor_camera3d::default_transform());
        assert!(
            (transform.rotation * Vec3::NEG_Z).abs_diff_eq(-transform.position.normalize(), 1e-6)
        );
        assert_eq!(authored_3d_render_resources(&camera).version(), 1);
        assert!(authored_3d_render_resources(&camera).sky_dome().is_some());
    }

    #[test]
    fn an_override_validates_both_precisions_and_does_not_derive_from_game_sky() {
        let pose = EditorPose3d {
            rotation_xyzw: [0., 0., 0., 2.],
            ..Default::default()
        };
        assert!(editor_camera_3d(pose).is_err());
        let mut game = Camera3d {
            sky_mode: SkyMode3d::Transparent,
            ..Default::default()
        };
        let resources = authored_3d_render_resources(&game);
        assert!(resources.sky_dome().is_none());
        let (editor, _) = editor_camera_3d(EditorPose3d::default()).unwrap();
        assert_ne!(
            authored_3d_render_resources(&editor).sha256(),
            resources.sha256()
        );
        game.sky_mode = SkyMode3d::SolidColor(engine_core::Color::rgba(0.1, 0.5, 0.7, 1.));
        assert_eq!(authored_3d_render_resources(&game), resources);
    }
}
