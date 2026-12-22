//! Initial 3D eye pose for interactive and headless clients, in f64.

/// From (0, 5, 10) metres towards the origin in the right-handed +Y-up frame.
/// Returns the position followed by the rotation in `[x, y, z, w]` order.
#[must_use]
#[inline]
pub fn default_pose() -> ([f64; 3], [f64; 4]) {
    let (x, w) = libm::sincos(libm::atan2(-5., 10.) * 0.5);
    ([0., 5., 10.], [x, 0., 0., w])
}

/// Convert the default pose once for runtime extraction. The literal axes stay
/// exact in `f32`, and normalizing preserves a unit rotation.
#[cfg(feature = "mesh3d")]
#[must_use]
pub fn default_transform() -> crate::Transform {
    let (p, r) = default_pose();
    crate::Transform {
        position: glam::DVec3::from_array(p).as_vec3(),
        rotation: glam::DQuat::from_array(r).as_quat().normalize(),
        scale: glam::Vec3::ONE,
    }
}
