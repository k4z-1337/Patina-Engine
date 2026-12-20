//! Geometry shared by 3D editor clients. World coordinates are right-handed
//! metres, +Y up, camera forward -Z. Screen positions use the same top-left,
//! Y-down units as the displayed aperture, independently of render resolution.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use glam::{DMat3, DQuat, DVec2, DVec3};

use super::ViewError;
use crate::{
    SceneEntityId,
    registry::f32_of,
    rotation::{QUAT_UNIT_TOLERANCE, check_unit_quat},
};

#[cfg(test)]
mod tests;

fn error(
    code: &'static str,
    path: &'static str,
    expected: &str,
    got: String,
    hint: &'static str,
) -> ViewError {
    ViewError {
        code,
        path,
        expected: expected.into(),
        got,
        hint,
    }
}

fn finite(path: &'static str, valid: bool, got: impl std::fmt::Display) -> Result<(), ViewError> {
    if !valid {
        return Err(error(
            "non_finite",
            path,
            "finite coordinates",
            got.to_string(),
            "Use only finite values.",
        ));
    }
    Ok(())
}

// Keep diagnostic coordinates explicit and independent of glam's formatting.
// The arguments are only turned into an owned string on the error path.
fn finite_xyz(path: &'static str, v: DVec3) -> Result<(), ViewError> {
    finite(
        path,
        v.is_finite(),
        format_args!("[{}, {}, {}]", v.x, v.y, v.z),
    )
}

// The caller already supplied finite inputs. Point at the calculation
// that failed, so a client can distinguish it from an invalid coordinate.
fn finite_result(
    path: &'static str,
    valid: bool,
    got: impl std::fmt::Display,
) -> Result<(), ViewError> {
    if !valid {
        return Err(error(
            "geometry_overflow",
            path,
            "a finite result in metres",
            got.to_string(),
            "Move the origin closer or reduce the coordinate range.",
        ));
    }
    Ok(())
}

fn finite_result_xyz(path: &'static str, v: DVec3) -> Result<(), ViewError> {
    finite_result(
        path,
        v.is_finite(),
        format_args!("[{}, {}, {}]", v.x, v.y, v.z),
    )
}

fn bounded(path: &'static str, v: f64, lo: f64, hi: f64) -> Result<f32, ViewError> {
    finite(path, v.is_finite(), v)?;
    if !(lo..=hi).contains(&v) {
        return Err(error(
            "out_of_range",
            path,
            &format!("a value in [{lo}, {hi}]"),
            v.to_string(),
            "Use a value within the inclusive bounds.",
        ));
    }
    f32_of(v).ok_or_else(|| {
        error(
            "f32_overflow",
            path,
            "a finite f32",
            v.to_string(),
            "Reduce the magnitude to fit a renderer field.",
        )
    })
}

/// A transient eye pose in metres and Hamilton quaternion order `[x, y, z, w]`.
/// Construction and projection leave the source values unchanged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EditorPose3d {
    pub position_m: [f64; 3],
    pub rotation_xyzw: [f64; 4],
}

// The default 2D client also links engine_scene. Keep the pose and projection
// entry points inline so their trigonometry is emitted where it is used.
impl Default for EditorPose3d {
    #[inline]
    fn default() -> Self {
        let (position_m, rotation_xyzw) = engine_core::editor_camera3d::default_pose();
        Self {
            position_m,
            rotation_xyzw,
        }
    }
}

impl EditorPose3d {
    pub fn validate(&self) -> Result<(), ViewError> {
        self.as_f32().map(|_| ())
    }

    /// Check both representations and return the exact rounded renderer inputs.
    /// No hemisphere change or normalization is applied to the supplied pose.
    pub fn as_f32(&self) -> Result<([f32; 3], [f32; 4]), ViewError> {
        let mut position = [0.; 3];
        let axes = ["position_m[0]", "position_m[1]", "position_m[2]"];
        for ((value, slot), path) in self.position_m.into_iter().zip(&mut position).zip(axes) {
            *slot = bounded(path, value, -10_000., 10_000.)?;
        }
        let mut rotation = [0.; 4];
        let axes = [
            "rotation_xyzw[0]",
            "rotation_xyzw[1]",
            "rotation_xyzw[2]",
            "rotation_xyzw[3]",
        ];
        for ((value, slot), path) in self.rotation_xyzw.into_iter().zip(&mut rotation).zip(axes) {
            *slot = bounded(path, value, f64::MIN, f64::MAX)?;
        }
        for (q, stage) in [
            (self.rotation_xyzw, "input"),
            (rotation.map(f64::from), "f32"),
        ] {
            if let Err(reason) = check_unit_quat(q) {
                return Err(error(
                    reason.code(),
                    reason.field(),
                    &format!("squared length 1 ± {QUAT_UNIT_TOLERANCE}"),
                    format!("{stage} {reason}"),
                    "Supply a unit [x,y,z,w] quaternion at both precisions.",
                ));
            }
        }
        Ok((position, rotation))
    }

    fn basis(self) -> Result<DMat3, ViewError> {
        self.validate()?;
        // Normalize the rotation matrix by the checked squared norm. For
        // exact axis permutations the paired squares cancel and the other
        // coefficients divide to ±1. Normalizing the quaternion first can
        // move a face one rounding step inside or outside its own box.
        let [x, y, z, w] = self.rotation_xyzw;
        let [xx, yy, zz, ww] = self.rotation_xyzw.map(|v| v * v);
        let basis = DMat3::from_cols(
            DVec3::new(
                (ww + xx) - (yy + zz),
                2. * (x * y + w * z),
                2. * (x * z - w * y),
            ),
            DVec3::new(
                2. * (x * y - w * z),
                (ww + yy) - (xx + zz),
                2. * (y * z + w * x),
            ),
            DVec3::new(
                2. * (x * z + w * y),
                2. * (y * z - w * x),
                (ww + zz) - (xx + yy),
            ),
        );
        Ok(basis / ((xx + yy) + (zz + ww)))
    }
}

/// The displayed scene rectangle excludes all letterbox and pillarbox bars.
/// Its continuous coordinates can be in logical points or physical pixels.
/// Use the logical scene size for pixel art and the visible destination size
/// before resolution scaling for native 3D. An 853 × 479 destination at half
/// render scale still uses `[853, 479]`, even with a 427 × 240 render target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aperture3d {
    pub origin: DVec2,
    pub size: DVec2,
    pub raster: [u32; 2],
}

impl Aperture3d {
    fn aspects(self) -> Result<(f64, f64), ViewError> {
        let [width, height] = self.raster;
        let end = self.origin + self.size;
        // Match the renderer's f32 division. A ratio barely above the cutoff
        // in f64 may round down and cause Projection3d to substitute 1.0.
        let size = glam::UVec2::from_array(self.raster).as_vec2();
        if !self.origin.is_finite()
            || !end.is_finite()
            || !end.cmpgt(self.origin).all()
            || height == 0
            || f64::from(width) <= 1e-4 * f64::from(height)
            || size.x / size.y <= 1e-4
        {
            return Err(error(
                "invalid_view_aperture",
                "aperture",
                "positive finite display dimensions and raster aspect > 0.0001 in f64 and f32",
                format!(
                    "origin [{}, {}], size [{}, {}], raster {width} × {height}",
                    self.origin.x, self.origin.y, self.size.x, self.size.y
                ),
                "Use the drawn scene rectangle and its nonempty render size.",
            ));
        }
        Ok((
            f64::from(width) / f64::from(height),
            f64::from(size.x / size.y),
        ))
    }

    fn contains(self, screen: DVec2) -> bool {
        screen.cmpge(self.origin).all() && screen.cmplt(self.origin + self.size).all()
    }
}

/// Vertical field of view in radians or full orthographic height in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lens3d {
    Perspective { fov_y_radians: f64 },
    Orthographic { vertical_size: f64 },
}

/// A projection and clipping interval for one displayed view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View3d {
    pub pose: EditorPose3d,
    pub lens: Lens3d,
    pub near: f64,
    pub far: f64,
    pub aperture: Aperture3d,
}

/// Snapshot for repeated queries with the camera inputs rounded to f32.
/// Geometry uses f64 after rounding. GPU matrix arithmetic and any later
/// clip-plane adjustment by the renderer can still differ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayedView3d {
    eye: DVec3,
    rotation: DQuat,
    unit: DVec2,
    perspective: bool,
    near: f64,
    far: f64,
    aperture: Aperture3d,
}

impl View3d {
    /// Construct a 50° vertical perspective view, clipped at 0.1 and 250 metres.
    /// [`Self::validate`] and all queries check the supplied pose and aperture.
    #[must_use]
    pub fn new(pose: EditorPose3d, aperture: Aperture3d) -> Self {
        Self {
            pose,
            aperture,
            lens: Lens3d::Perspective {
                fov_y_radians: 50_f64.to_radians(),
            },
            near: 0.1,
            far: 250.,
        }
    }

    pub fn validate(&self) -> Result<(), ViewError> {
        self.checked_inputs().map(|_| ())
    }

    /// Freeze a view at renderer input precision. Rounding can shorten a
    /// valid 0.001 m clip interval. This preserves both rounded endpoints.
    #[inline]
    pub fn displayed(&self) -> Result<DisplayedView3d, ViewError> {
        let (rounded, _, displayed_aspect) = self.checked_inputs()?;
        Ok(rounded.projection(displayed_aspect))
    }

    // Both paths must reject a view that degenerates at renderer precision.
    fn checked_inputs(&self) -> Result<(Self, f64, f64), ViewError> {
        let (eye, rotation) = self.pose.as_f32()?;
        let (aspect, displayed_aspect) = self.aperture.aspects()?;
        let near = bounded("near", self.near, 0.0001, f64::MAX)?;
        let far = bounded("far", self.far, 0.0001, f64::MAX)?;
        if self.far < self.near + 0.001 || far <= near {
            return Err(error(
                "field_order_violation",
                "far",
                "far ≥ near + 0.001 m and far > near as f32",
                format!("near {}, far {}", self.near, self.far),
                "Increase far or decrease near.",
            ));
        }
        // Projection3d::matrix uses this perspective depth coefficient.
        // Check it even with the orthographic lens active.
        let (n, f) = (f64::from(near), f64::from(far));
        if f32_of(n * f * (1. / (n - f))).is_none() {
            return Err(error(
                "f32_overflow",
                "far",
                &format!("finite projection coefficients for near = {}", self.near),
                self.far.to_string(),
                "Reduce near or move the clip planes farther apart.",
            ));
        }
        let lens = match self.lens {
            Lens3d::Perspective { fov_y_radians } => Lens3d::Perspective {
                fov_y_radians: f64::from(bounded(
                    "fov_y_radians",
                    fov_y_radians,
                    0.01,
                    std::f64::consts::PI - 0.01,
                )?),
            },
            Lens3d::Orthographic { vertical_size } => {
                let height = f64::from(bounded("vertical_size", vertical_size, 0.0001, f64::MAX)?);
                // A large height and wide raster can make the X scale round
                // to zero even when both dimensions separately fit in f32.
                let half_width = height * 0.5 * displayed_aspect;
                if f32_of(half_width.recip()) == Some(0.) {
                    return Err(error(
                        "f32_underflow",
                        "vertical_size",
                        "a positive horizontal projection scale in f32",
                        format!("height {height} at aspect {displayed_aspect}"),
                        "Reduce the height or use a narrower aperture.",
                    ));
                }
                Lens3d::Orthographic {
                    vertical_size: height,
                }
            }
        };
        let rounded = Self {
            pose: EditorPose3d {
                position_m: eye.map(f64::from),
                rotation_xyzw: rotation.map(f64::from),
            },
            near: n,
            far: f,
            lens,
            aperture: self.aperture,
        };
        Ok((rounded, aspect, displayed_aspect))
    }

    // Project already validated inputs. Never revalidate a rounded minimum
    // (e.g. 0.01 f32) as if it were a fresh user-supplied f64.
    #[inline]
    fn projection(&self, aspect: f64) -> DisplayedView3d {
        let half_y = match self.lens {
            Lens3d::Perspective { fov_y_radians } => libm::tan(fov_y_radians * 0.5),
            Lens3d::Orthographic { vertical_size } => vertical_size * 0.5,
        };
        DisplayedView3d {
            eye: DVec3::from_array(self.pose.position_m),
            rotation: DQuat::from_array(self.pose.rotation_xyzw).normalize(),
            unit: DVec2::new(half_y * aspect, half_y),
            perspective: matches!(self.lens, Lens3d::Perspective { .. }),
            near: self.near,
            far: self.far,
            aperture: self.aperture,
        }
    }

    #[inline]
    fn analytical(&self) -> Result<DisplayedView3d, ViewError> {
        let (_, aspect, _) = self.checked_inputs()?;
        Ok(self.projection(aspect))
    }

    /// Project at the original f64 precision. See [`Self::displayed`] for
    /// queries made against the rounded view.
    #[inline]
    pub fn world_to_screen(&self, point_m: DVec3) -> Result<Option<DVec2>, ViewError> {
        self.analytical()?.world_to_screen(point_m)
    }

    /// Unproject at the original f64 precision. See [`Self::displayed`] for
    /// queries made against the rounded view.
    #[inline]
    pub fn screen_to_ray(&self, screen: DVec2) -> Result<Option<PickRay3d>, ViewError> {
        self.analytical()?.screen_to_ray(screen)
    }
}

impl DisplayedView3d {
    // Form the axes before applying them in either direction. Rotating a
    // vector directly with a quaternion can add a tiny depth to a large
    // lateral coordinate and lose it, even for an exact axis permutation.
    fn basis(&self) -> DMat3 {
        let mut basis = DMat3::from_quat(self.rotation);
        // Use paired squares instead of 1 - 2(y² + z²) and its permutations.
        // Equal pairs cancel exactly even when the rounded norm differs
        // from one. A residual here would mix the long axis into depth.
        let [xx, yy, zz, ww] = self.rotation.to_array().map(|v| v * v);
        basis.x_axis.x = (ww + xx) - (yy + zz);
        basis.y_axis.y = (ww + yy) - (xx + zz);
        basis.z_axis.z = (ww + zz) - (xx + yy);
        basis
    }

    fn half_at(&self, depth: f64) -> DVec2 {
        if self.perspective {
            self.unit * depth
        } else {
            self.unit
        }
    }

    /// Project into the half-open aperture. The left and top edges belong
    /// to it. The right and bottom edges and points outside the frustum do not.
    pub fn world_to_screen(&self, point_m: DVec3) -> Result<Option<DVec2>, ViewError> {
        finite_xyz("point_m", point_m)?;
        // Invert the actual rounded axes. Their transpose can leak a
        // lateral coordinate into depth when two axes are almost exactly
        // aligned with world axes. A unit quaternion keeps det close to 1.
        let basis = self.basis();
        let inverse = basis.inverse();
        let offset = point_m - self.eye;
        let local = inverse * offset;
        finite_result_xyz("local_point_m", local)?;
        let depth = -local.z;
        // Subtracting the eye from a world-space ray endpoint can lose
        // low bits (10 - (10 - 0.1) < 0.1). Large terms can cancel
        // during ray construction, before the inverse sees the offset.
        // Bound both rotations with absolute terms, scaling first to avoid
        // overflow. Limit the extra depth error by depth and clip span.
        const RELATIVE_ERROR: f64 = 16. * f64::EPSILON;
        let baseline = RELATIVE_ERROR * self.eye.abs().max_element().max(depth.abs());
        let rotated = inverse.abs() * (basis.abs() * (local.abs() * RELATIVE_ERROR));
        let limit = f64::EPSILON.sqrt() * depth.abs().min(self.far - self.near);
        let roundoff = baseline.max(rotated.z.min(limit));
        if self.near - depth > roundoff || depth - self.far > roundoff {
            return Ok(None);
        }
        let half = self.half_at(depth);
        let plane = DVec2::new(local.x, -local.y);
        // A tilted eye mixes the translation error into both axes. In
        // perspective it also affects the half extents through depth. Treat
        // points within that roundoff of an edge as on the edge, with a
        // relative ceiling so a distant eye cannot erase a narrow aperture.
        let depth_error = if self.perspective {
            roundoff / depth
        } else {
            0.
        };
        let error =
            rotated.truncate().max(DVec2::splat(baseline)) + half * (RELATIVE_ERROR + depth_error);
        let error = error.min(half * f64::EPSILON.sqrt());
        if plane.cmplt(-half - error).any() || plane.cmpge(half - error).any() {
            return Ok(None);
        }
        let ndc = plane.max(-half) / half;
        let screen = self.aperture.origin + (ndc + DVec2::ONE) * 0.5 * self.aperture.size;
        Ok(self.aperture.contains(screen).then_some(screen))
    }

    /// Ray starts on the near plane. Its length also clips off-axis hits at
    /// the far plane, whose distance is longer than far - near off the centre.
    pub fn screen_to_ray(&self, screen: DVec2) -> Result<Option<PickRay3d>, ViewError> {
        finite(
            "screen",
            screen.is_finite(),
            format_args!("[{}, {}]", screen.x, screen.y),
        )?;
        if !self.aperture.contains(screen) {
            return Ok(None);
        }
        let uv = (screen - self.aperture.origin) / self.aperture.size;
        let ndc = DVec2::new(2. * uv.x - 1., 1. - 2. * uv.y);
        let start = (ndc * self.half_at(self.near)).extend(-self.near);
        let forward = if self.perspective {
            (ndc * self.unit).extend(-1.)
        } else {
            DVec3::NEG_Z
        };
        let basis = self.basis();
        let origin = self.eye + basis * start;
        let length = forward.length() * (self.far - self.near);
        PickRay3d::new(origin, basis * forward, length).map(Some)
    }
}

/// A local bounding box and the world transform of its authored root. Local
/// bounds need not be centred at the origin. Flat boxes are valid for planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickBox3d {
    pub entity: SceneEntityId,
    pub position_m: DVec3,
    pub rotation_xyzw: [f64; 4],
    pub scale: DVec3,
    pub local_min: DVec3,
    pub local_max: DVec3,
}

impl PickBox3d {
    fn basis(&self) -> Result<DMat3, ViewError> {
        for (path, value) in ["scale[0]", "scale[1]", "scale[2]"]
            .into_iter()
            .zip(self.scale.to_array())
        {
            bounded(path, value, 0.001, 10_000.)?;
        }
        if !self.local_min.cmple(self.local_max).all()
            || f32_of(self.local_min.abs().max_element()).is_none()
            || f32_of(self.local_max.abs().max_element()).is_none()
        {
            return Err(error(
                "invalid_local_bounds",
                "local_bounds",
                "ordered finite f32 corners",
                format!(
                    "[{}, {}, {}]..[{}, {}, {}]",
                    self.local_min.x,
                    self.local_min.y,
                    self.local_min.z,
                    self.local_max.x,
                    self.local_max.y,
                    self.local_max.z
                ),
                "Recompute the mesh's local bounds.",
            ));
        }
        EditorPose3d {
            position_m: self.position_m.to_array(),
            rotation_xyzw: self.rotation_xyzw,
        }
        .basis()
    }
}

/// A segment with unit direction, parametrized in metres from its origin.
/// Screen rays start at the near clip plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickRay3d {
    origin_m: DVec3,
    direction: DVec3,
    length_m: f64,
}

/// The nearest point on or inside a box. Distance starts at the ray origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit3d {
    pub entity: SceneEntityId,
    pub distance_m: f64,
    pub point_m: DVec3,
}

impl Hit3d {
    fn keep_nearest(self, best: &mut Option<Self>) {
        if best.is_none_or(|old| {
            self.distance_m < old.distance_m
                || (self.distance_m == old.distance_m && self.entity < old.entity)
        }) {
            *best = Some(self);
        }
    }
}

struct BoxHit {
    hit: Hit3d,
    contains_origin: bool,
}

/// A rejected box. The ID is separate from the offending value in `error.got`.
#[derive(Debug, thiserror::Error)]
#[error("entity {}: {error}", .entity.0)]
pub struct PickError3d {
    pub entity: SceneEntityId,
    #[source]
    pub error: ViewError,
}

impl PickError3d {
    // A caller may supply multiple boxes under one authored ID.
    fn order_key(&self) -> (SceneEntityId, &str, &str, &str, &str, &str) {
        let e = &self.error;
        (self.entity, e.path, e.code, &e.got, &e.expected, e.hint)
    }
}

/// Outcome of [`PickRay3d::pick_with_report`]. Valid misses are omitted.
#[derive(Debug)]
#[must_use]
pub struct PickReport3d {
    /// Nearest surface entry, falling back to a box containing the origin.
    pub hit: Option<Hit3d>,
    /// One error per unusable box, ordered by numeric ID and then diagnostic.
    pub rejected: Vec<PickError3d>,
}

fn direction(path: &'static str, vector: DVec3) -> Result<DVec3, ViewError> {
    let largest = vector.abs().max_element();
    if !vector.is_finite() || largest == 0. {
        return Err(error(
            "invalid_direction",
            path,
            "a nonzero finite vector",
            format!("[{}, {}, {}]", vector.x, vector.y, vector.z),
            "Provide a finite direction with nonzero length.",
        ));
    }
    // Keep the squared norm in [1, 3] even at the limits of f64.
    Ok((vector / largest).normalize())
}

impl PickRay3d {
    /// Direction magnitude is immaterial. The positive length is in world metres.
    pub fn new(origin_m: DVec3, vector: DVec3, length_m: f64) -> Result<Self, ViewError> {
        finite_xyz("origin_m", origin_m)?;
        let direction = direction("direction", vector)?;
        let end = origin_m + direction * length_m;
        if !(length_m > 0. && end.is_finite() && end != origin_m) {
            return Err(error(
                "invalid_ray_length",
                "length_m",
                "a positive length with a distinct finite endpoint",
                length_m.to_string(),
                "Use a bounded ray extending past its origin.",
            ));
        }
        Ok(Self {
            origin_m,
            direction,
            length_m,
        })
    }

    #[must_use]
    pub fn origin_m(self) -> DVec3 {
        self.origin_m
    }
    #[must_use]
    pub fn direction(self) -> DVec3 {
        self.direction
    }
    #[must_use]
    pub fn length_m(self) -> f64 {
        self.length_m
    }

    fn point_at(self, t: f64) -> DVec3 {
        self.origin_m + self.direction * t
    }

    fn on_segment(self, t: f64) -> Option<f64> {
        if (0. ..=self.length_m).contains(&t) {
            return Some(t);
        }
        // Recovered t can round past an endpoint (1.1 - 1 > 0.1).
        // Admit only the same representable point. Never merge nearby hits.
        let end = if t < 0. { 0. } else { self.length_m };
        (t.is_finite() && self.point_at(t) == self.point_at(end)).then_some(end)
    }

    /// Intersect a plane fixed at drag start. Almost parallel, behind and
    /// clipped intersections have no usable handle on this frame.
    pub fn plane_hit(self, point_m: DVec3, normal: DVec3) -> Result<Option<DVec3>, ViewError> {
        finite_xyz("point_m", point_m)?;
        let n = direction("normal", normal)?;
        let denom = n.dot(self.direction);
        if denom.abs() <= 1e-7 {
            return Ok(None);
        }
        let offset = point_m - self.origin_m;
        finite_result_xyz("plane_offset_m", offset)?;
        let t = n.dot(offset) / denom;
        finite_result("plane_distance_m", t.is_finite(), t)?;
        Ok(self.on_segment(t).map(|t| self.point_at(t)))
    }

    /// Closest signed coordinate, in metres, along the infinite handle line.
    /// Subtract the start ray's coordinate on the same frozen line to obtain
    /// an absolute drag delta. Nearly end-on handles are indeterminate.
    pub fn axis_parameter(self, point_m: DVec3, axis: DVec3) -> Result<Option<f64>, ViewError> {
        finite_xyz("point_m", point_m)?;
        let unit = direction("axis", axis)?;
        // Cross both vectors with the axis. This removes the component
        // along the line without subtracting two nearly equal directions.
        let transverse = unit.cross(self.direction);
        let denom = transverse.length_squared();
        if denom <= 1e-14 {
            return Ok(None);
        }
        let offset = point_m - self.origin_m;
        finite_result_xyz("axis_offset_m", offset)?;
        let t = transverse.dot(unit.cross(offset)) / denom;
        finite_result("axis_ray_distance_m", t.is_finite(), t)?;
        let Some(t) = self.on_segment(t) else {
            return Ok(None);
        };
        let distance = (self.direction * t - offset).dot(unit);
        finite_result("axis_parameter_m", distance.is_finite(), distance)?;
        Ok(Some(distance))
    }

    fn entry(self, item: &PickBox3d) -> Result<Option<BoxHit>, ViewError> {
        let inverse = item.basis()?.transpose();
        let origin = inverse * (self.origin_m - item.position_m);
        finite_result_xyz("local_origin_m", origin)?;
        let delta = inverse * self.direction;
        // Positive scales preserve ordering. Scale the bounds once, keeping
        // the ray in metres. Dividing both ray terms by scale can turn a
        // tie into two different distances even for coincident flat boxes.
        let lower = item.local_min * item.scale;
        let upper = item.local_max * item.scale;
        let (mut enter, mut exit) = (0_f64, f64::INFINITY);
        for axis in 0..3 {
            let (o, d) = (origin[axis], delta[axis]);
            let (lo, hi) = (lower[axis], upper[axis]);
            if d == 0. {
                // A normalized quarter turn can put a grazing ray a few
                // ulps outside the parallel slab. This comparison never
                // changes the entry distance or the order of hits.
                let nearest = o.clamp(lo, hi);
                if (o - nearest).abs() > 8. * f64::EPSILON * o.abs().max(nearest.abs()) {
                    return Ok(None);
                }
                continue;
            }
            let (a, b) = ((lo - o) / d, (hi - o) / d);
            enter = enter.max(a.min(b));
            exit = exit.min(a.max(b));
            if enter > exit {
                return Ok(None);
            }
        }
        Ok(self.on_segment(enter).map(|distance_m| BoxHit {
            hit: Hit3d {
                entity: item.entity,
                distance_m,
                point_m: self.point_at(distance_m),
            },
            // A zero distance alone includes faces and flat boxes. Only
            // the open interior of the scaled local bounds is a fallback.
            contains_origin: origin.cmpgt(lower).all() && origin.cmplt(upper).all(),
        }))
    }

    fn intersections(
        self,
        boxes: &[PickBox3d],
    ) -> impl Iterator<Item = Result<BoxHit, PickError3d>> + '_ {
        boxes.iter().filter_map(move |item| {
            self.entry(item)
                .map_err(|error| PickError3d {
                    entity: item.entity,
                    error,
                })
                .transpose()
        })
    }

    /// Pick the nearest eligible box supplied by the caller. Starting on a
    /// face or inside scores zero. For a screen ray the origin is on
    /// the near plane, so a box enclosing only the eye can miss.
    /// Equal distances prefer the lower ID.
    /// The first invalid box fails the entire query, even after a hit.
    /// Use [`Self::closest_detailed`] to get its ID separately or
    /// [`Self::pick_with_report`] to keep searching for a surface hit.
    pub fn closest(self, boxes: &[PickBox3d]) -> Result<Option<Hit3d>, ViewError> {
        self.closest_detailed(boxes).map_err(|failure| {
            // Keep the original ViewError signature and entity prefix.
            let mut error = failure.error;
            error.got = format!("entity {}: {}", failure.entity.0, error.got);
            error
        })
    }

    /// The same strict query as [`Self::closest`], with a typed ID on failure.
    pub fn closest_detailed(self, boxes: &[PickBox3d]) -> Result<Option<Hit3d>, PickError3d> {
        let mut best = None;
        for found in self.intersections(boxes) {
            found?.hit.keep_nearest(&mut best);
        }
        Ok(best)
    }

    /// Skip invalid boxes and report every rejection, even after a hit.
    /// Prefer the nearest surface entry so an enclosing room cannot hide
    /// its contents. Contacts at the origin, including flat boxes, count
    /// as surface hits. Only if none is found can a box strictly containing
    /// the origin win at distance zero. Equal distances within each group
    /// prefer the lower numeric ID.
    pub fn pick_with_report(self, boxes: &[PickBox3d]) -> PickReport3d {
        let (mut surface, mut containing) = (None, None);
        let mut rejected = Vec::new();
        for found in self.intersections(boxes) {
            match found {
                Ok(entry) if entry.contains_origin => entry.hit.keep_nearest(&mut containing),
                Ok(entry) => entry.hit.keep_nearest(&mut surface),
                Err(error) => rejected.push(error),
            }
        }
        rejected.sort_unstable_by(|a, b| a.order_key().cmp(&b.order_key()));
        PickReport3d {
            hit: surface.or(containing),
            rejected,
        }
    }
}
