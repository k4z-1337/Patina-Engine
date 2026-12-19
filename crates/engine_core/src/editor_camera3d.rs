//! One initial editor view for interactive and headless clients.
//! Viewport operations retain f64. The renderer receives the same values
//! rounded once to the engine's f32 transform.

/// From (0, 5, 10) metres towards the origin in the right-handed +Y-up frame.
#[must_use]
#[inline]
pub fn default_pose() -> ([f64; 3], [f64; 4]) {
    let (x, w) = libm::sincos(libm::atan2(-5., 10.) * 0.5);
    ([0., 5., 10.], [x, 0., 0., w])
}

/// All components of this constant view are bounded by ten.
#[cfg(feature = "mesh3d")]
#[must_use]
pub fn default_transform() -> crate::Transform {
    use crate::Transform;
    use glam::{DQuat, DVec3};
    let (position, rotation) = default_pose();
    Transform {
        position: DVec3::from_array(position).as_vec3(),
        rotation: DQuat::from_array(rotation).as_quat(),
        ..Transform::IDENTITY
    }
}
