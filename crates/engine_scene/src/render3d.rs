//! GPU-free parameters shared by Studio, captures, validation and players.
//! Resolve the camera first. An editor view never mutates a game entity.

use engine_core::Transform;
use engine_mesh::{AuthoredRenderResources3d, Camera3d};
use glam::{Quat, Vec3};

use crate::viewport::{ViewError, geometry3d::EditorPose3d};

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
