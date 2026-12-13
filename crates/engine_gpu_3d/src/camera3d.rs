//! Camera-relative `f64` 3D camera, directional sun light, and local point light math.
//!
//! World positions are authored in `f64` so large worlds (tens or hundreds of kilometers from
//! origin) never suffer single-precision jitter: every mesh, point light, and shadow focus is
//! translated relative to [`Camera3d::position_world`] in `f64` *before* narrowing to `f32`
//! matrices for GPU upload.

use glam::{Mat3, Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

fn orthogonal_right_for_forward(f: Vec3, up: Vec3) -> Vec3 {
    let c = f.cross(up);
    if c.is_finite() && c.length_squared() > 1.0e-12 {
        return c.normalize();
    }
    let alt_up = if f.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
    f.cross(alt_up).normalize_or(Vec3::X)
}

pub(crate) fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Mat4 {
    let f = dir.normalize_or(Vec3::NEG_Z);
    let s = orthogonal_right_for_forward(f, up);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

pub(crate) fn normalize_vec3_f64_or(raw: [f32; 3], fallback: Vec3) -> Vec3 {
    if !raw.iter().all(|v| v.is_finite()) {
        return fallback;
    }
    let max_abs = raw[0].abs().max(raw[1].abs()).max(raw[2].abs());
    if max_abs <= 0.0 {
        return fallback;
    }
    let inv_max = 1.0 / f64::from(max_abs);
    let dx = f64::from(raw[0]) * inv_max;
    let dy = f64::from(raw[1]) * inv_max;
    let dz = f64::from(raw[2]) * inv_max;
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if len.is_finite() && len > 1e-12 {
        #[allow(clippy::cast_possible_truncation)]
        Vec3::new((dx / len) as f32, (dy / len) as f32, (dz / len) as f32)
    } else {
        fallback
    }
}

pub(crate) fn perspective_rh_zo(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y * 0.5).tan();
    let inv_nf = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, far * inv_nf, -1.0),
        Vec4::new(0.0, 0.0, far * near * inv_nf, 0.0),
    )
}

fn orthographic_rh_zo(left: f32, right: f32, bottom: f32, top: f32, near: f32, far: f32) -> Mat4 {
    let rl = 1.0 / (right - left);
    let tb = 1.0 / (top - bottom);
    let fn_inv = 1.0 / (near - far);
    Mat4::from_cols(
        Vec4::new(2.0 * rl, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * tb, 0.0, 0.0),
        Vec4::new(0.0, 0.0, fn_inv, 0.0),
        Vec4::new(
            -(right + left) * rl,
            -(top + bottom) * tb,
            near * fn_inv,
            1.0,
        ),
    )
}

/// Height half-range (in world pixels) used by the 2.5D oblique projection depth mapping,
/// matching `engine_mesh::projection::OBLIQUE_HEIGHT_RANGE_3D` (`4_096.0` px).
pub const OBLIQUE_HEIGHT_RANGE_3D: f32 = 4_096.0;

/// 3D camera projection mode mapping right-handed Y-up metres onto WebGPU `[0, 1]` NDC depth.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ProjectionMode3d {
    /// Symmetric perspective frustum driven by [`Camera3d::fov_y_radians`], `near`, and `far`.
    #[default]
    Perspective,
    /// Symmetric orthographic frustum using [`Camera3d::near`] and [`Camera3d::far`].
    Orthographic {
        /// Full vertical frustum height in world metres (`> 0.0`, clamped to `0.05..=1.0e6`).
        vertical_size: f32,
    },
    /// 2.5D top-down oblique projection (`ADR-0010` §2.2 Mode 2) preserving `FrontFace::Ccw`
    /// NDC winding and mapping `+Y` elevation up screen `+Y` and `+Z` south down screen `-Y`.
    Oblique2p5d {
        /// Full vertical frustum span in world metres (`> 0.0`).
        vertical_size: f32,
        /// Elevation half-range in world metres (`OBLIQUE_HEIGHT_RANGE_3D / pixels_per_meter`).
        height_range_meters: f32,
    },
}

impl ProjectionMode3d {
    pub(crate) fn sanitized_ortho_vertical_size(vertical_size: f32) -> f32 {
        if vertical_size.is_finite() {
            vertical_size.abs().clamp(0.05, 1.0e6)
        } else {
            10.0
        }
    }

    pub(crate) fn sanitized_oblique_params(
        vertical_size: f32,
        height_range_meters: f32,
    ) -> (f32, f32) {
        let v_size = Self::sanitized_ortho_vertical_size(vertical_size);
        let h_range = if height_range_meters.is_finite() {
            height_range_meters.abs().clamp(1.0, 1.0e6)
        } else {
            128.0
        };
        (v_size, h_range)
    }
}

fn clamp_f64_finite_f32(v: f64) -> f32 {
    if v.is_finite() {
        #[allow(clippy::cast_possible_truncation)]
        {
            v.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
        }
    } else {
        0.0
    }
}

fn oblique_view_proj_xyh_dmat4(
    camera_xy_px: [f32; 2],
    zoom: u32,
    logical_size: [u32; 2],
) -> glam::DMat4 {
    let z = zoom.max(1);
    let logical_w = logical_size[0].max(1);
    let logical_h = logical_size[1].max(1);
    let zf = f64::from(z);
    let half_x = f64::from(logical_w / 2);
    let half_y = f64::from(logical_h / 2);
    let cx = if camera_xy_px[0].is_finite() {
        f64::from(camera_xy_px[0])
    } else {
        0.0
    };
    let cy = if camera_xy_px[1].is_finite() {
        f64::from(camera_xy_px[1])
    } else {
        0.0
    };
    let texel_x = cx * zf - half_x;
    let texel_y = cy * zf - half_y;
    let orig_x = if texel_x.is_finite() {
        texel_x.floor() - 1.0
    } else {
        -1.0
    };
    let orig_y = if texel_y.is_finite() {
        texel_y.floor() - 1.0
    } else {
        -1.0
    };
    let target_w = logical_w.saturating_add(2);
    let target_h = logical_h.saturating_add(2);

    let size_x = f64::from(target_w);
    let size_y = f64::from(target_h);

    let top = orig_y / zf;
    let bottom = (orig_y + size_y) / zf;
    let reach = 2.0 * f64::from(OBLIQUE_HEIGHT_RANGE_3D);
    let near = bottom + reach;
    let span = (bottom - top) + 2.0 * reach;

    let sx = 2.0 * zf / size_x;
    let sy = -2.0 * zf / size_y;
    let tx = -2.0 * orig_x / size_x - 1.0;
    let ty = 2.0 * orig_y / size_y + 1.0;
    let dz = -1.0 / span;
    let tz = near / span;

    glam::DMat4::from_cols(
        glam::DVec4::new(sx, 0.0, 0.0, 0.0),
        glam::DVec4::new(0.0, sy, dz, 0.0),
        glam::DVec4::new(0.0, -sy, dz, 0.0),
        glam::DVec4::new(tx, ty, tz, 1.0),
    )
}

/// Exact GPU-free equivalent of `engine_mesh::projection::oblique_view_proj_xyh` mapping
/// `ADR-0008` `(X, Y, H)` world pixels onto `[0, 1]` clip space for a target of `logical_size`
/// (with `SceneTarget`'s `+2` texel margin) centred on `camera_xy_px` at integer `zoom`.
#[must_use]
pub fn oblique_view_proj_xyh(camera_xy_px: [f32; 2], zoom: u32, logical_size: [u32; 2]) -> Mat4 {
    let base = oblique_view_proj_xyh_dmat4(camera_xy_px, zoom, logical_size);
    Mat4::from_cols_array_2d(
        &base
            .to_cols_array_2d()
            .map(|col| col.map(clamp_f64_finite_f32)),
    )
}

/// Composes [`oblique_view_proj_xyh`] with the right-handed Y-up metres -> `(X, Y, H)` scale
/// (`ADR-0010` §2.2 Mode 2), projecting Y-up mesh vertices directly into `[0, 1]` clip space
/// while preserving `FrontFace::Ccw` NDC winding.
#[must_use]
pub fn oblique_view_proj_yup_meters(
    camera_xy_px: [f32; 2],
    zoom: u32,
    logical_size: [u32; 2],
    pixels_per_meter: f32,
) -> Mat4 {
    let s = if pixels_per_meter.is_finite() && pixels_per_meter > 0.0 {
        f64::from(pixels_per_meter)
    } else {
        32.0
    };
    let base = oblique_view_proj_xyh_dmat4(camera_xy_px, zoom, logical_size);
    let yup_to_xyh_px = glam::DMat4::from_cols(
        glam::DVec4::new(s, 0.0, 0.0, 0.0),
        glam::DVec4::new(0.0, 0.0, s, 0.0),
        glam::DVec4::new(0.0, s, 0.0, 0.0),
        glam::DVec4::W,
    );
    let prod = base * yup_to_xyh_px;
    Mat4::from_cols_array_2d(
        &prod
            .to_cols_array_2d()
            .map(|col| col.map(clamp_f64_finite_f32)),
    )
}

/// Narrows a camera-relative `f64` delta (within view frustum precision) to `f32` for GPU matrices.
#[allow(clippy::cast_possible_truncation)]
#[inline]
pub(crate) fn f64_to_f32_camera_rel(delta: f64) -> f32 {
    if delta.is_finite() {
        (delta as f32).clamp(-1.0e18, 1.0e18)
    } else {
        0.0
    }
}

/// Perspective 3D camera with `f64` world-space origin for jitter-free camera-relative rendering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Camera3d {
    /// Camera eye position in double-precision world coordinates.
    pub position_world: [f64; 3],
    /// Look-at target in double-precision world coordinates.
    pub target_world: [f64; 3],
    /// World up axis (normalized automatically).
    pub up: [f32; 3],
    /// Vertical field of view in radians (clamped to `0.1..=2.8`).
    pub fov_y_radians: f32,
    /// Positive near clip plane distance (`> 0.0`).
    pub near: f32,
    /// Positive far clip plane distance (`> near`).
    pub far: f32,
}

impl Default for Camera3d {
    fn default() -> Self {
        Self {
            position_world: [0.0, 2.2, 6.2],
            target_world: [0.0, 0.85, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 42.0_f32.to_radians(),
            near: 0.2,
            far: 80.0,
        }
    }
}

impl Camera3d {
    /// Converts a double-precision world position into single-precision camera-relative space.
    #[must_use]
    pub fn relative_position(&self, world_pos: [f64; 3]) -> Vec3 {
        Vec3::new(
            f64_to_f32_camera_rel(world_pos[0] - self.position_world[0]),
            f64_to_f32_camera_rel(world_pos[1] - self.position_world[1]),
            f64_to_f32_camera_rel(world_pos[2] - self.position_world[2]),
        )
    }

    /// Clamped vertical FOV in radians.
    #[must_use]
    pub fn safe_fov_y(&self) -> f32 {
        let fov = if self.fov_y_radians.is_finite() {
            self.fov_y_radians
        } else {
            std::f32::consts::FRAC_PI_3
        };
        fov.clamp(0.1, 2.8)
    }

    /// Clamped `(near, far)` clip planes ensuring `0 < near < far` with ULP-safe separation.
    #[must_use]
    pub fn safe_clip_planes(&self) -> (f32, f32) {
        let near = if self.near.is_finite() {
            self.near.clamp(0.01, 1.0e6)
        } else {
            0.1
        };
        let min_far = (near + 0.5).max(near * 1.01);
        let far = if self.far.is_finite() {
            self.far.clamp(min_far, 1.0e8)
        } else {
            (near * 1000.0).max(min_far)
        };
        (near, far)
    }

    fn look_direction_f64(&self) -> Vec3 {
        let dx = self.target_world[0] - self.position_world[0];
        let dy = self.target_world[1] - self.position_world[1];
        let dz = self.target_world[2] - self.position_world[2];
        if dx.is_finite() && dy.is_finite() && dz.is_finite() {
            let max_abs = dx.abs().max(dy.abs()).max(dz.abs());
            if max_abs > 0.0 {
                let (sx, sy, sz) = (dx / max_abs, dy / max_abs, dz / max_abs);
                let len = (sx * sx + sy * sy + sz * sz).sqrt();
                if len.is_finite() && len > 0.0 {
                    #[allow(clippy::cast_possible_truncation)]
                    return Vec3::new((sx / len) as f32, (sy / len) as f32, (sz / len) as f32);
                }
            }
        }
        Vec3::NEG_Z
    }

    /// Camera-relative right-handed view matrix (camera placed at origin `Vec3::ZERO`).
    #[must_use]
    pub fn view_matrix_camera_relative(&self) -> Mat4 {
        let target = self.look_direction_f64();
        let up = normalize_vec3_f64_or(self.up, Vec3::Y);
        look_to_rh(Vec3::ZERO, target, up)
    }

    /// Right-handed perspective projection matrix using WebGPU `[0, 1]` NDC depth.
    #[must_use]
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        self.proj_matrix_with_projection(aspect, ProjectionMode3d::Perspective)
    }

    /// Right-handed projection matrix for `mode` (`Perspective`, `Orthographic`, or `Oblique2p5d`)
    /// using WebGPU `[0, 1]` NDC depth.
    #[must_use]
    pub fn proj_matrix_with_projection(&self, aspect: f32, mode: ProjectionMode3d) -> Mat4 {
        let clean_aspect = if aspect.is_finite() {
            aspect.clamp(0.05, 100.0)
        } else {
            1.0
        };
        match mode {
            ProjectionMode3d::Perspective => {
                let (near, far) = self.safe_clip_planes();
                perspective_rh_zo(self.safe_fov_y(), clean_aspect, near, far)
            }
            ProjectionMode3d::Orthographic { vertical_size } => {
                let (near, far) = self.safe_clip_planes();
                let half_h = 0.5 * ProjectionMode3d::sanitized_ortho_vertical_size(vertical_size);
                let half_w = half_h * clean_aspect;
                orthographic_rh_zo(-half_w, half_w, -half_h, half_h, near, far)
            }
            ProjectionMode3d::Oblique2p5d {
                vertical_size,
                height_range_meters,
            } => {
                let (v_size, h_range) =
                    ProjectionMode3d::sanitized_oblique_params(vertical_size, height_range_meters);
                let half_h = 0.5 * v_size;
                let half_w = half_h * clean_aspect;
                let reach_m = 2.0 * h_range;
                let near_m = half_h + reach_m;
                let span_m = 2.0 * half_h + 2.0 * reach_m;
                Mat4::from_cols(
                    Vec4::new(1.0 / half_w, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, 1.0 / half_h, -1.0 / span_m, 0.0),
                    Vec4::new(0.0, -1.0 / half_h, -1.0 / span_m, 0.0),
                    Vec4::new(0.0, 0.0, near_m / span_m, 1.0),
                )
            }
        }
    }

    /// Horizontal ground yaw frame `(rel_target, r_east, f_north)` centered on `target_world`
    /// for camera-relative [`ProjectionMode3d::Oblique2p5d`] evaluation.
    pub(crate) fn oblique_ground_frame(&self) -> (Vec3, Vec3, Vec3) {
        let rel_target = self.relative_position(self.target_world);
        let dx = self.target_world[0] - self.position_world[0];
        let dz = self.target_world[2] - self.position_world[2];
        let f_north = if dx.is_finite() && dz.is_finite() {
            let max_abs = dx.abs().max(dz.abs());
            if max_abs > 0.0 {
                let (sx, sz) = (dx / max_abs, dz / max_abs);
                let len = sx.hypot(sz);
                if len.is_finite() && len > 0.0 {
                    #[allow(clippy::cast_possible_truncation)]
                    Vec3::new((sx / len) as f32, 0.0, (sz / len) as f32)
                } else {
                    Vec3::NEG_Z
                }
            } else {
                Vec3::NEG_Z
            }
        } else {
            Vec3::NEG_Z
        };
        let r_east = f_north.cross(Vec3::Y).normalize_or(Vec3::X);
        (rel_target, r_east, f_north)
    }

    /// Combined `proj * view` in camera-relative coordinates.
    #[must_use]
    pub fn view_proj_camera_relative(&self, aspect: f32) -> Mat4 {
        self.view_proj_camera_relative_with_projection(aspect, ProjectionMode3d::Perspective)
    }

    /// Combined `proj * view` in camera-relative coordinates for `mode`
    /// (`Perspective`, `Orthographic`, or `Oblique2p5d`).
    #[must_use]
    pub fn view_proj_camera_relative_with_projection(
        &self,
        aspect: f32,
        mode: ProjectionMode3d,
    ) -> Mat4 {
        let proj = self.proj_matrix_with_projection(aspect, mode);
        match mode {
            ProjectionMode3d::Perspective | ProjectionMode3d::Orthographic { .. } => {
                proj * self.view_matrix_camera_relative()
            }
            ProjectionMode3d::Oblique2p5d { .. } => {
                let (rel_target, r_east, f_north) = self.oblique_ground_frame();
                let s_south = -f_north;
                let v_oblique_rel = Mat4::from_cols(
                    Vec4::new(r_east.x, 0.0, s_south.x, 0.0),
                    Vec4::new(0.0, 1.0, 0.0, 0.0),
                    Vec4::new(r_east.z, 0.0, s_south.z, 0.0),
                    Vec4::new(
                        -r_east.dot(rel_target),
                        -rel_target.y,
                        -s_south.dot(rel_target),
                        1.0,
                    ),
                );
                proj * v_oblique_rel
            }
        }
    }

    /// Exact double-precision (`f64`) camera-relative `proj * view` (`DMat4`) across
    /// [`ProjectionMode3d::Perspective`], [`ProjectionMode3d::Orthographic`], and
    /// [`ProjectionMode3d::Oblique2p5d`] so long-range (`far >= 1e6`) sky/depth unprojection and
    /// `+100 km` forward projection never suffer `f32` `1 + P[2][2] == 0` singularity.
    #[must_use]
    pub(crate) fn view_proj_camera_relative_f64(
        &self,
        aspect_f64: f64,
        mode: ProjectionMode3d,
    ) -> glam::DMat4 {
        use glam::{DMat4, DVec3, DVec4};

        let clean_aspect = if aspect_f64.is_finite() {
            aspect_f64.clamp(0.05, 100.0)
        } else {
            1.0
        };
        let (near_f32, far_f32) = self.safe_clip_planes();
        let near = f64::from(near_f32);
        let far = f64::from(far_f32);

        let look_d = {
            let dx = self.target_world[0] - self.position_world[0];
            let dy = self.target_world[1] - self.position_world[1];
            let dz = self.target_world[2] - self.position_world[2];
            if dx.is_finite() && dy.is_finite() && dz.is_finite() {
                let max_abs = dx.abs().max(dy.abs()).max(dz.abs());
                if max_abs > 0.0 {
                    let (sx, sy, sz) = (dx / max_abs, dy / max_abs, dz / max_abs);
                    let len = (sx * sx + sy * sy + sz * sz).sqrt();
                    if len.is_finite() && len > 0.0 {
                        DVec3::new(sx / len, sy / len, sz / len)
                    } else {
                        DVec3::NEG_Z
                    }
                } else {
                    DVec3::NEG_Z
                }
            } else {
                DVec3::NEG_Z
            }
        };
        let up_hint = {
            if self.up.iter().all(|v| v.is_finite()) {
                let max_abs = self.up[0].abs().max(self.up[1].abs()).max(self.up[2].abs());
                if max_abs > 0.0 {
                    let inv_max = 1.0 / f64::from(max_abs);
                    let (ux, uy, uz) = (
                        f64::from(self.up[0]) * inv_max,
                        f64::from(self.up[1]) * inv_max,
                        f64::from(self.up[2]) * inv_max,
                    );
                    let len = (ux * ux + uy * uy + uz * uz).sqrt();
                    if len.is_finite() && len > 1.0e-12 {
                        DVec3::new(ux / len, uy / len, uz / len)
                    } else {
                        DVec3::Y
                    }
                } else {
                    DVec3::Y
                }
            } else {
                DVec3::Y
            }
        };
        let right_d = {
            let c = look_d.cross(up_hint);
            if c.is_finite() && c.length_squared() > 1.0e-18 {
                c.normalize()
            } else {
                let alt_up = if look_d.y.abs() < 0.9 {
                    DVec3::Y
                } else {
                    DVec3::Z
                };
                look_d.cross(alt_up).try_normalize().unwrap_or(DVec3::X)
            }
        };
        let true_up_d = right_d.cross(look_d);
        let view_d = DMat4::from_cols(
            DVec4::new(right_d.x, true_up_d.x, -look_d.x, 0.0),
            DVec4::new(right_d.y, true_up_d.y, -look_d.y, 0.0),
            DVec4::new(right_d.z, true_up_d.z, -look_d.z, 0.0),
            DVec4::new(0.0, 0.0, 0.0, 1.0),
        );

        match mode {
            ProjectionMode3d::Perspective => {
                let fov_y = f64::from(self.safe_fov_y());
                let f = 1.0 / (fov_y * 0.5).tan();
                let inv_nf = 1.0 / (near - far);
                let proj_d = DMat4::from_cols(
                    DVec4::new(f / clean_aspect, 0.0, 0.0, 0.0),
                    DVec4::new(0.0, f, 0.0, 0.0),
                    DVec4::new(0.0, 0.0, far * inv_nf, -1.0),
                    DVec4::new(0.0, 0.0, far * near * inv_nf, 0.0),
                );
                proj_d * view_d
            }
            ProjectionMode3d::Orthographic { vertical_size } => {
                let half_h = 0.5
                    * f64::from(ProjectionMode3d::sanitized_ortho_vertical_size(
                        vertical_size,
                    ));
                let half_w = half_h * clean_aspect;
                let fn_inv = 1.0 / (near - far);
                let proj_d = DMat4::from_cols(
                    DVec4::new(1.0 / half_w, 0.0, 0.0, 0.0),
                    DVec4::new(0.0, 1.0 / half_h, 0.0, 0.0),
                    DVec4::new(0.0, 0.0, fn_inv, 0.0),
                    DVec4::new(0.0, 0.0, near * fn_inv, 1.0),
                );
                proj_d * view_d
            }
            ProjectionMode3d::Oblique2p5d {
                vertical_size,
                height_range_meters,
            } => {
                let (v_size, h_range) =
                    ProjectionMode3d::sanitized_oblique_params(vertical_size, height_range_meters);
                let half_h = 0.5 * f64::from(v_size);
                let half_w = half_h * clean_aspect;
                let reach_m = 2.0 * f64::from(h_range);
                let near_m = half_h + reach_m;
                let span_m = 2.0 * half_h + 2.0 * reach_m;
                let proj_d = DMat4::from_cols(
                    DVec4::new(1.0 / half_w, 0.0, 0.0, 0.0),
                    DVec4::new(0.0, 1.0 / half_h, -1.0 / span_m, 0.0),
                    DVec4::new(0.0, -1.0 / half_h, -1.0 / span_m, 0.0),
                    DVec4::new(0.0, 0.0, near_m / span_m, 1.0),
                );

                let rtx = self.target_world[0] - self.position_world[0];
                let rty = self.target_world[1] - self.position_world[1];
                let rtz = self.target_world[2] - self.position_world[2];
                let rel_target = if rtx.is_finite() && rty.is_finite() && rtz.is_finite() {
                    DVec3::new(rtx, rty, rtz)
                } else {
                    DVec3::ZERO
                };
                let f_north = {
                    let max_abs = rel_target.x.abs().max(rel_target.z.abs());
                    if max_abs > 0.0 {
                        let (sx, sz) = (rel_target.x / max_abs, rel_target.z / max_abs);
                        let len = sx.hypot(sz);
                        if len.is_finite() && len > 0.0 {
                            DVec3::new(sx / len, 0.0, sz / len)
                        } else {
                            DVec3::NEG_Z
                        }
                    } else {
                        DVec3::NEG_Z
                    }
                };
                let r_east = f_north.cross(DVec3::Y).try_normalize().unwrap_or(DVec3::X);
                let s_south = -f_north;
                let v_oblique_rel = DMat4::from_cols(
                    DVec4::new(r_east.x, 0.0, s_south.x, 0.0),
                    DVec4::new(0.0, 1.0, 0.0, 0.0),
                    DVec4::new(r_east.z, 0.0, s_south.z, 0.0),
                    DVec4::new(
                        -r_east.dot(rel_target),
                        -rel_target.y,
                        -s_south.dot(rel_target),
                        1.0,
                    ),
                );
                proj_d * v_oblique_rel
            }
        }
    }

    /// Builds a camera-relative model matrix (`T_rel * R_y * S`).
    #[must_use]
    pub fn model_matrix_camera_relative(
        &self,
        world_pos: [f64; 3],
        rotation_y_radians: f32,
        scale: [f32; 3],
    ) -> Mat4 {
        let rel = self.relative_position(world_pos);
        let rot_y = if rotation_y_radians.is_finite() {
            if rotation_y_radians.abs() > std::f32::consts::TAU {
                let (s_d, c_d) = f64::from(rotation_y_radians)
                    .rem_euclid(std::f64::consts::TAU)
                    .sin_cos();
                #[allow(clippy::cast_possible_truncation)]
                let (s, c) = (s_d as f32, c_d as f32);
                Mat4::from_cols(
                    Vec4::new(c, 0.0, -s, 0.0),
                    Vec4::Y,
                    Vec4::new(s, 0.0, c, 0.0),
                    Vec4::W,
                )
            } else {
                Mat4::from_rotation_y(rotation_y_radians)
            }
        } else {
            Mat4::IDENTITY
        };
        let clean_scale = Vec3::new(
            if scale[0].is_finite() { scale[0] } else { 1.0 },
            if scale[1].is_finite() { scale[1] } else { 1.0 },
            if scale[2].is_finite() { scale[2] } else { 1.0 },
        );
        Mat4::from_translation(rel) * rot_y * Mat4::from_scale(clean_scale)
    }

    /// Returns orthonormal camera basis `(right, up, forward)` in world/camera-relative axes.
    #[must_use]
    pub fn basis_vectors(&self) -> (Vec3, Vec3, Vec3) {
        let forward = self.look_direction_f64();
        let up_hint = normalize_vec3_f64_or(self.up, Vec3::Y);
        let right = orthogonal_right_for_forward(forward, up_hint);
        let up = right.cross(forward).normalize_or(Vec3::Y);
        (right, up, forward)
    }

    /// Returns `(tan_half_fov_x, tan_half_fov_y)` for frustum/froxel reconstruction.
    #[must_use]
    pub fn frustum_tangents(&self, aspect: f32) -> (f32, f32) {
        let tan_y = (self.safe_fov_y() * 0.5).tan();
        let clean_aspect = if aspect.is_finite() {
            aspect.clamp(0.05, 100.0)
        } else {
            1.0
        };
        let tan_x = tan_y * clean_aspect;
        (tan_x, tan_y)
    }

    /// Computes `(cull_view_matrix, frustum_vec4, mode_code)` for 3D froxel cluster culling
    /// across [`ProjectionMode3d::Perspective`] (`mode_code = 0`),
    /// [`ProjectionMode3d::Orthographic`] (`mode_code = 1`), and
    /// [`ProjectionMode3d::Oblique2p5d`] (`mode_code = 2`).
    ///
    /// For `Oblique2p5d`, `cull_view_matrix` is an exact rigid Euclidean isometry (`R^T R = I`)
    /// so world-space light spheres remain exact spheres without shear distortion while mapping
    /// `x = ndc_x * half_w`, `y = ndc_y * (half_h / sqrt(2))`, and
    /// `-z = ndc_z * (span_m / sqrt(2))`.
    #[must_use]
    pub fn cluster_cull_inputs_with_projection(
        &self,
        aspect: f32,
        mode: ProjectionMode3d,
    ) -> (Mat4, [f32; 4], u32) {
        let clean_aspect = if aspect.is_finite() {
            aspect.clamp(0.05, 100.0)
        } else {
            1.0
        };
        match mode {
            ProjectionMode3d::Perspective => {
                let (near, far) = self.safe_clip_planes();
                let (tan_x, tan_y) = self.frustum_tangents(clean_aspect);
                (
                    self.view_matrix_camera_relative(),
                    [near, far, tan_x, tan_y],
                    0,
                )
            }
            ProjectionMode3d::Orthographic { vertical_size } => {
                let (near, far) = self.safe_clip_planes();
                let half_h = 0.5 * ProjectionMode3d::sanitized_ortho_vertical_size(vertical_size);
                let half_w = half_h * clean_aspect;
                (
                    self.view_matrix_camera_relative(),
                    [near, far, half_w, half_h],
                    1,
                )
            }
            ProjectionMode3d::Oblique2p5d {
                vertical_size,
                height_range_meters,
            } => {
                let (v_size, h_range) =
                    ProjectionMode3d::sanitized_oblique_params(vertical_size, height_range_meters);
                let half_h = 0.5 * v_size;
                let half_w = half_h * clean_aspect;
                let reach_m = 2.0 * h_range;
                let near_m = half_h + reach_m;
                let span_m = 2.0 * half_h + 2.0 * reach_m;
                let (rel_target, r_east, f_north) = self.oblique_ground_frame();
                let s_south = -f_north;
                let k = std::f32::consts::FRAC_1_SQRT_2;
                let iso_view = Mat4::from_cols(
                    Vec4::new(r_east.x, -s_south.x * k, s_south.x * k, 0.0),
                    Vec4::new(0.0, k, k, 0.0),
                    Vec4::new(r_east.z, -s_south.z * k, s_south.z * k, 0.0),
                    Vec4::new(
                        -r_east.dot(rel_target),
                        -(rel_target.y - s_south.dot(rel_target)) * k,
                        -(rel_target.y + s_south.dot(rel_target) + near_m) * k,
                        1.0,
                    ),
                );
                (iso_view, [0.0, span_m * k, half_w, half_h * k], 2)
            }
        }
    }
}

/// Computes the exact column-major `3x3` normal matrix (`inverse(transpose(upper3x3(model)))`)
/// in `f64` so wide finite scales (`> 1.5e13`) never overflow `f32` determinants to `+Inf` or
/// collapse columns to `[0, 0, 0]` / `NaN`.
#[must_use]
pub fn normal_matrix_from_model(model: Mat4) -> [[f32; 3]; 3] {
    let upper = Mat3::from_mat4(model);
    if !upper.is_finite() {
        return Mat3::IDENTITY.to_cols_array_2d();
    }
    let cols = upper.to_cols_array_2d();
    let max_abs = cols
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(f64::from(v).abs()));
    if !(max_abs > 1e-35 && max_abs.is_finite()) {
        return Mat3::IDENTITY.to_cols_array_2d();
    }
    // Pre-scale only when magnitudes would otherwise overflow/underflow f32 inverse representation.
    let pre_scale = if !(1e-20..=1e20).contains(&max_abs) {
        1.0 / max_abs
    } else {
        1.0
    };
    let d_upper = glam::DMat3::from_cols_array_2d(&[
        [
            f64::from(cols[0][0]) * pre_scale,
            f64::from(cols[0][1]) * pre_scale,
            f64::from(cols[0][2]) * pre_scale,
        ],
        [
            f64::from(cols[1][0]) * pre_scale,
            f64::from(cols[1][1]) * pre_scale,
            f64::from(cols[1][2]) * pre_scale,
        ],
        [
            f64::from(cols[2][0]) * pre_scale,
            f64::from(cols[2][1]) * pre_scale,
            f64::from(cols[2][2]) * pre_scale,
        ],
    ]);
    let det = d_upper.determinant();
    if !det.is_finite() || det.abs() <= 1e-18 {
        return Mat3::IDENTITY.to_cols_array_2d();
    }
    let mut inv_t = d_upper.inverse().transpose().to_cols_array_2d();
    let inv_max = inv_t
        .iter()
        .flatten()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !inv_max.is_finite() || inv_max == 0.0 {
        return Mat3::IDENTITY.to_cols_array_2d();
    }
    if !(1e-25..=1e25).contains(&inv_max) {
        let s = 1.0 / inv_max;
        for col in &mut inv_t {
            for lane in col {
                *lane *= s;
            }
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let out = [
        [inv_t[0][0] as f32, inv_t[0][1] as f32, inv_t[0][2] as f32],
        [inv_t[1][0] as f32, inv_t[1][1] as f32, inv_t[1][2] as f32],
        [inv_t[2][0] as f32, inv_t[2][1] as f32, inv_t[2][2] as f32],
    ];
    if out.iter().flatten().all(|v| v.is_finite()) {
        out
    } else {
        Mat3::IDENTITY.to_cols_array_2d()
    }
}

/// Primary directional light (sun/moon) with 2-cascade texel-snapped orthographic CSM settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DirectionalLight3d {
    /// Vector pointing *toward* the light source (normalized automatically).
    pub direction_to_light: [f32; 3],
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Linear radiant intensity multiplier.
    pub intensity: f32,
    /// Half-width/height of Cascade 0 (near high-resolution shadow frustum) in world units.
    pub shadow_extent: f32,
    /// Half-width/height of Cascade 1 (far wide shadow frustum) in world units.
    pub shadow_far_extent: f32,
    /// View-space depth where Cascade 0 blends into Cascade 1.
    pub csm_split_distance: f32,
    /// View-space depth where Cascade 1 fades out smoothly.
    pub csm_max_distance: f32,
    /// Distance behind the shadow focus along `direction_to_light`.
    pub shadow_distance: f32,
    /// World-space shadow focus center (`f64`, shifted identically with camera-relative scenes).
    pub shadow_focus_world: [f64; 3],
    /// Snap each cascade's orthographic origin to exact shadow-texel increments to prevent
    /// edge swimming during smooth camera movement (default `true`).
    pub stabilize_texels: bool,
}

impl Default for DirectionalLight3d {
    fn default() -> Self {
        Self {
            direction_to_light: [0.52, 0.86, 0.42],
            color: [1.0, 0.96, 0.88],
            intensity: 2.35,
            shadow_extent: 4.5,
            shadow_far_extent: 13.5,
            csm_split_distance: 7.4,
            csm_max_distance: 26.0,
            shadow_distance: 14.0,
            shadow_focus_world: [0.0, 0.6, 0.0],
            stabilize_texels: true,
        }
    }
}

impl DirectionalLight3d {
    /// Normalized direction pointing toward the light.
    #[must_use]
    pub fn normalized_direction(&self) -> Vec3 {
        normalize_vec3_f64_or(self.direction_to_light, Vec3::Y)
    }

    /// Computes a single camera-relative orthographic cascade `proj * view` matrix (`[0, 1]` Z)
    /// with optional world-space texel-grid stabilization.
    #[must_use]
    pub fn cascade_view_proj_camera_relative(
        &self,
        camera: &Camera3d,
        extent: f32,
        shadow_tile_res: u32,
    ) -> Mat4 {
        let dir = self.normalized_direction();
        let dist = if self.shadow_distance.is_finite() {
            self.shadow_distance.clamp(2.0, 1.0e4)
        } else {
            14.0
        };
        let extent = if extent.is_finite() {
            extent.clamp(1.0, 1.0e4)
        } else {
            4.5
        };
        let up_hint = if dir.y.abs() > 0.97 { Vec3::Z } else { Vec3::Y };
        // Light basis (f = -dir looks FROM eye TOWARD focus; right = f x up; true_up = right x f).
        let f = -dir;
        let right = f.cross(up_hint).normalize_or(Vec3::X);
        let true_up = right.cross(f).normalize_or(Vec3::Y);

        let mut focus_rel = camera.relative_position(self.shadow_focus_world);
        if self.stabilize_texels
            && shadow_tile_res > 0
            && self.shadow_focus_world.iter().all(|v| v.is_finite())
        {
            let texel_world = (2.0 * f64::from(extent)) / f64::from(shadow_tile_res);
            // Project world-space focus onto light right/up in f64 and snap to integer texels!
            let lx = self.shadow_focus_world[0] * f64::from(right.x)
                + self.shadow_focus_world[1] * f64::from(right.y)
                + self.shadow_focus_world[2] * f64::from(right.z);
            let ly = self.shadow_focus_world[0] * f64::from(true_up.x)
                + self.shadow_focus_world[1] * f64::from(true_up.y)
                + self.shadow_focus_world[2] * f64::from(true_up.z);
            let dx = -lx.rem_euclid(texel_world);
            let dy = -ly.rem_euclid(texel_world);
            focus_rel += right * f64_to_f32_camera_rel(dx) + true_up * f64_to_f32_camera_rel(dy);
        }

        let eye = focus_rel + dir * dist;
        let view = look_to_rh(eye, -dir, up_hint);
        let proj = orthographic_rh_zo(-extent, extent, -extent, extent, 0.1, dist * 2.5);
        proj * view
    }

    /// Computes both camera-relative CSM cascade matrices `(near_cascade, far_cascade)`.
    #[must_use]
    pub fn csm_view_projs_camera_relative(
        &self,
        camera: &Camera3d,
        shadow_tile_res: u32,
    ) -> (Mat4, Mat4) {
        let near_ext = if self.shadow_extent.is_finite() {
            self.shadow_extent.clamp(1.0, 1.0e4)
        } else {
            4.5
        };
        let near_vp = self.cascade_view_proj_camera_relative(camera, near_ext, shadow_tile_res);
        let raw_far = if self.shadow_far_extent.is_finite() {
            self.shadow_far_extent.clamp(1.5, 1.0e4)
        } else {
            13.5
        };
        let far_extent = raw_far.max(near_ext * 1.5).min(1.0e4);
        let far_vp = self.cascade_view_proj_camera_relative(camera, far_extent, shadow_tile_res);
        (near_vp, far_vp)
    }

    /// Computes the 4 geometrically progressive orthographic half-extents `[C0, C1, C2, C3]`
    /// covering near detail through wide horizon distances.
    #[must_use]
    pub fn csm_4_extents(&self) -> [f32; 4] {
        let e0 = if self.shadow_extent.is_finite() {
            self.shadow_extent.clamp(1.0, 1.0e4)
        } else {
            4.5
        };
        let raw_far = if self.shadow_far_extent.is_finite() {
            self.shadow_far_extent.clamp(2.2, 1.0e4)
        } else {
            13.5
        };
        let e2 = raw_far.max(e0 * 2.2).min(1.0e4);
        let e1 = (e0 * e2).sqrt();
        let ratio = (e2 / e1).max(1.55);
        let max_d = if self.csm_max_distance.is_finite() {
            self.csm_max_distance.clamp(2.4, 1.0e4)
        } else {
            26.0
        };
        let e3 = (e2 * ratio).max(max_d * 0.72).min(1.0e5);
        [e0, e1, e2, e3]
    }

    /// Computes the 4 view-space split thresholds `[split_0_1, split_1_2, split_2_3, max_distance]`.
    #[must_use]
    pub fn csm_4_splits(&self) -> [f32; 4] {
        let s0 = if self.csm_split_distance.is_finite() {
            self.csm_split_distance.clamp(1.0, 1.0e4)
        } else {
            7.4
        };
        let raw_max_d = if self.csm_max_distance.is_finite() {
            self.csm_max_distance.clamp(2.4, 1.0e4)
        } else {
            26.0
        };
        let max_d = raw_max_d.max(s0 * 2.4);
        let span = max_d - s0;
        let s1 = s0 + span * 0.34;
        let s2 = s0 + span * 0.68;
        [s0, s1, s2, max_d]
    }

    /// Computes all 4 texel-snapped camera-relative CSM orthographic `proj * view` matrices
    /// `[C0, C1, C2, C3]` packed into a `2×2` shadow atlas (`C0` TL, `C1` TR, `C2` BL, `C3` BR).
    #[must_use]
    pub fn csm_4_view_projs_camera_relative(
        &self,
        camera: &Camera3d,
        shadow_tile_res: u32,
    ) -> [Mat4; 4] {
        let ext = self.csm_4_extents();
        [
            self.cascade_view_proj_camera_relative(camera, ext[0], shadow_tile_res),
            self.cascade_view_proj_camera_relative(camera, ext[1], shadow_tile_res),
            self.cascade_view_proj_camera_relative(camera, ext[2], shadow_tile_res),
            self.cascade_view_proj_camera_relative(camera, ext[3], shadow_tile_res),
        ]
    }

    /// Convenience alias returning Cascade 0's orthographic `proj * view` matrix.
    #[must_use]
    pub fn light_view_proj_camera_relative(&self, camera: &Camera3d) -> Mat4 {
        self.cascade_view_proj_camera_relative(camera, self.shadow_extent, 512)
    }
}

/// Local dynamic point light culled by the 3D froxel cluster grid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLight3d {
    /// Double-precision world-space light center.
    pub position_world: [f64; 3],
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Linear light intensity.
    pub intensity: f32,
    /// Maximum attenuation and cluster-culling radius (`> 0.0`).
    pub radius: f32,
    /// When `true`, renders an omnidirectional 6-face (`3×2`) perspective shadow atlas for this
    /// point light (up to [`crate::MAX_SHADOW_POINT_LIGHTS_3D`] = 2 simultaneous point lights).
    pub casts_shadow: bool,
    /// Depth comparison bias in light NDC `[0, 1]` space (default `0.0025`).
    pub shadow_bias: f32,
}

impl Default for PointLight3d {
    fn default() -> Self {
        Self {
            position_world: [0.0, 2.0, 0.0],
            color: [1.0, 0.95, 0.85],
            intensity: 8.0,
            radius: 10.0,
            casts_shadow: false,
            shadow_bias: 0.0025,
        }
    }
}

/// Local dynamic spotlight culled by the shared 3D froxel cluster grid alongside [`PointLight3d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpotLight3d {
    /// Double-precision world-space spotlight apex position.
    pub position_world: [f64; 3],
    /// Direction the spotlight beam shines toward (normalized automatically).
    pub direction: [f32; 3],
    /// Linear RGB light color.
    pub color: [f32; 3],
    /// Linear radiant intensity.
    pub intensity: f32,
    /// Maximum attenuation and cluster-culling range (`> 0.0`).
    pub range: f32,
    /// Inner full-brightness cone half-angle in radians (`0.01..=outer_angle_rad`).
    pub inner_angle_rad: f32,
    /// Outer zero-falloff cone half-angle in radians (`inner_angle_rad..=1.55`).
    pub outer_angle_rad: f32,
    /// Enable real perspective shadow mapping for this spotlight (`false` by default; up to 4 active per frame).
    pub casts_shadow: bool,
    /// Perspective shadow-map depth bias preventing surface acne (default `0.0025`).
    pub shadow_bias: f32,
}

impl Default for SpotLight3d {
    fn default() -> Self {
        Self {
            position_world: [0.0, 4.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 0.95, 0.85],
            intensity: 8.0,
            range: 16.0,
            inner_angle_rad: 0.30,
            outer_angle_rad: 0.52,
            casts_shadow: false,
            shadow_bias: 0.0025,
        }
    }
}

/// Exponential distance + height atmospheric fog with Mie sun in-scattering (`f64` height base).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Fog3dSettings {
    /// Whether atmospheric fog is active (default `false`).
    pub enabled: bool,
    /// Linear RGB base fog scatter color.
    pub color: [f32; 3],
    /// Linear RGB solar forward in-scattering tint.
    pub sun_inscatter_color: [f32; 3],
    /// Exponential distance extinction density (`>= 0.0`, e.g. `0.02..=0.15`).
    pub density: f32,
    /// Camera distance in meters before fog begins accumulating (`>= 0.0`).
    pub start_distance: f32,
    /// Double-precision world Y elevation of peak fog density (camera-relative on GPU).
    pub height_base_world: f64,
    /// Vertical exponential falloff above `height_base_world` (`0.0` = uniform distance fog).
    pub height_falloff: f32,
    /// Maximum fog blend factor (`0.0..=1.0`, default `0.92`).
    pub max_opacity: f32,
    /// Mie solar forward-scatter glow strength (`>= 0.0`, default `0.35`).
    pub sun_inscatter_strength: f32,
}

impl Default for Fog3dSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            color: [0.52, 0.64, 0.82],
            sun_inscatter_color: [1.0, 0.90, 0.72],
            density: 0.035,
            start_distance: 2.0,
            height_base_world: 0.0,
            height_falloff: 0.25,
            max_opacity: 0.92,
            sun_inscatter_strength: 0.35,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perspective_projection_maps_near_to_zero_and_far_to_one() {
        let cam = Camera3d::default();
        let proj = cam.proj_matrix(16.0 / 9.0);
        let near_clip = proj * glam::Vec4::new(0.0, 0.0, -cam.near, 1.0);
        let far_clip = proj * glam::Vec4::new(0.0, 0.0, -cam.far, 1.0);
        let z_near = near_clip.z / near_clip.w;
        let z_far = far_clip.z / far_clip.w;
        assert!(z_near.abs() < 1e-5, "expected near Z ~0.0, got {z_near}");
        assert!(
            (z_far - 1.0).abs() < 1e-5,
            "expected far Z ~1.0, got {z_far}"
        );
    }

    #[test]
    fn camera_relative_matrices_are_bit_identical_at_100km_world_offset() {
        let offset = [100_000.0, -25_000.0, 100_000.0];
        let origin_cam = Camera3d::default();
        let shifted_cam = Camera3d {
            position_world: [
                origin_cam.position_world[0] + offset[0],
                origin_cam.position_world[1] + offset[1],
                origin_cam.position_world[2] + offset[2],
            ],
            target_world: [
                origin_cam.target_world[0] + offset[0],
                origin_cam.target_world[1] + offset[1],
                origin_cam.target_world[2] + offset[2],
            ],
            ..origin_cam
        };

        let origin_vp = origin_cam.view_proj_camera_relative(16.0 / 9.0);
        let shifted_vp = shifted_cam.view_proj_camera_relative(16.0 / 9.0);
        assert_eq!(origin_vp.to_cols_array(), shifted_vp.to_cols_array());

        let mesh_origin = [-1.6, 0.9, 0.2];
        let mesh_shifted = [
            mesh_origin[0] + offset[0],
            mesh_origin[1] + offset[1],
            mesh_origin[2] + offset[2],
        ];
        assert_eq!(
            origin_cam
                .model_matrix_camera_relative(mesh_origin, 0.3, [1.0, 1.2, 1.0])
                .to_cols_array(),
            shifted_cam
                .model_matrix_camera_relative(mesh_shifted, 0.3, [1.0, 1.2, 1.0])
                .to_cols_array()
        );

        let sun_origin = DirectionalLight3d {
            stabilize_texels: false,
            ..DirectionalLight3d::default()
        };
        let sun_shifted = DirectionalLight3d {
            shadow_focus_world: [
                sun_origin.shadow_focus_world[0] + offset[0],
                sun_origin.shadow_focus_world[1] + offset[1],
                sun_origin.shadow_focus_world[2] + offset[2],
            ],
            ..sun_origin
        };
        assert_eq!(
            sun_origin
                .light_view_proj_camera_relative(&origin_cam)
                .to_cols_array(),
            sun_shifted
                .light_view_proj_camera_relative(&shifted_cam)
                .to_cols_array()
        );
    }

    #[test]
    fn texel_stabilized_csm_locks_shadow_texels_under_subtexel_camera_motion() {
        let tile = 512u32;
        let cam_a = Camera3d::default();
        let cam_b = Camera3d {
            position_world: [
                cam_a.position_world[0] + 0.004,
                cam_a.position_world[1],
                cam_a.position_world[2] - 0.003,
            ],
            target_world: [
                cam_a.target_world[0] + 0.004,
                cam_a.target_world[1],
                cam_a.target_world[2] - 0.003,
            ],
            ..cam_a
        };
        let sun_a = DirectionalLight3d {
            shadow_focus_world: [0.0, 0.5, 0.0],
            stabilize_texels: true,
            ..DirectionalLight3d::default()
        };
        let sun_b = DirectionalLight3d {
            shadow_focus_world: [0.004, 0.5, -0.003],
            ..sun_a
        };
        let vp_a = sun_a.cascade_view_proj_camera_relative(&cam_a, sun_a.shadow_extent, tile);
        let vp_b = sun_b.cascade_view_proj_camera_relative(&cam_b, sun_b.shadow_extent, tile);

        // Fixed world point P = (1.2, 0.8, -0.4): projected shadow texel shift MUST be an exact integer!
        let p_world = [1.2, 0.8, -0.4];
        let clip_a = vp_a * cam_a.relative_position(p_world).extend(1.0);
        let clip_b = vp_b * cam_b.relative_position(p_world).extend(1.0);
        let du_texels = ((clip_b.x * 0.5 + 0.5) - (clip_a.x * 0.5 + 0.5)) * 512.0;
        let dv_texels = ((0.5 - clip_b.y * 0.5) - (0.5 - clip_a.y * 0.5)) * 512.0;
        assert!(
            (du_texels - du_texels.round()).abs() < 1e-3,
            "expected integer U texel shift, got {du_texels}"
        );
        assert!(
            (dv_texels - dv_texels.round()).abs() < 1e-3,
            "expected integer V texel shift, got {dv_texels}"
        );
    }

    #[test]
    fn orthographic_and_oblique_projections_preserve_ccw_winding_and_100km_invariance() {
        let modes = [
            ProjectionMode3d::Perspective,
            ProjectionMode3d::Orthographic { vertical_size: 8.0 },
            ProjectionMode3d::Oblique2p5d {
                vertical_size: 11.3125,
                height_range_meters: OBLIQUE_HEIGHT_RANGE_3D / 32.0,
            },
        ];
        let shift = [100_000.0, -5_000.0, 100_000.0];
        let cam_near = Camera3d::default();
        let cam_far = Camera3d {
            position_world: [
                cam_near.position_world[0] + shift[0],
                cam_near.position_world[1] + shift[1],
                cam_near.position_world[2] + shift[2],
            ],
            target_world: [
                cam_near.target_world[0] + shift[0],
                cam_near.target_world[1] + shift[1],
                cam_near.target_world[2] + shift[2],
            ],
            ..cam_near
        };
        for mode in modes {
            let vp_near = cam_near.view_proj_camera_relative_with_projection(16.0 / 9.0, mode);
            let vp_far = cam_far.view_proj_camera_relative_with_projection(16.0 / 9.0, mode);
            assert_eq!(
                vp_near.to_cols_array(),
                vp_far.to_cols_array(),
                "projection mode {mode:?} must be bit-identical at +100 km"
            );

            // Front-facing +Z quad triangle in Y-up world space must stay CCW (area > 0) in NDC.
            let tri = [[0.0, 0.85, 0.0], [1.0, 0.85, 0.0], [0.0, 1.85, 0.0]];
            let ndc: Vec<[f32; 2]> = tri
                .iter()
                .map(|&p| {
                    let c = vp_near * cam_near.relative_position(p).extend(1.0);
                    [c.x / c.w, c.y / c.w]
                })
                .collect();
            let area2 = (ndc[1][0] - ndc[0][0]) * (ndc[2][1] - ndc[0][1])
                - (ndc[1][1] - ndc[0][1]) * (ndc[2][0] - ndc[0][0]);
            assert!(
                area2 > 0.0,
                "CCW Y-up triangle must stay CCW in NDC under {mode:?}, got area2={area2}"
            );
        }

        // Verify oblique_view_proj_yup_meters matches canonical SceneTarget equations.
        let vp_yup = oblique_view_proj_yup_meters([0.0, 0.0], 2, [320, 180], 32.0);
        let origin_clip = vp_yup * Vec4::new(0.0, 0.0, 0.0, 1.0);
        assert!(origin_clip.x.abs() < 0.02 && origin_clip.y.abs() < 0.02);
        assert!(origin_clip.z >= 0.0 && origin_clip.z <= 1.0);
        let higher_clip = vp_yup * Vec4::new(0.0, 1.0, 0.0, 1.0);
        assert!(
            higher_clip.y > origin_clip.y && higher_clip.z < origin_clip.z,
            "+Y elevation must project higher on screen and closer in [0, 1] depth"
        );
    }
}
