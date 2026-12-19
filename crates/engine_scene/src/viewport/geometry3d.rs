//! Geometry shared by 3D editor clients. World coordinates are right-handed
//! metres, +Y up, camera forward -Z. Screen positions use the same top-left,
//! Y-down units as the displayed aperture, independently of render resolution.
//! Navigation returns an absolute pose or view, without applying any edit.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use glam::{DQuat, DVec2, DVec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use super::ViewError;
use crate::{SceneEntityId, registry::f32_of, rotation::QUAT_UNIT_TOLERANCE};

#[cfg(test)]
mod tests;

fn error(
    code: &'static str,
    path: &'static str,
    expected: &str,
    got: impl std::fmt::Display,
    hint: &'static str,
) -> ViewError {
    ViewError {
        code,
        path,
        expected: expected.into(),
        got: got.to_string(),
        hint,
    }
}

fn finite(path: &'static str, valid: bool, got: impl std::fmt::Display) -> Result<(), ViewError> {
    if !valid {
        return Err(error(
            "non_finite",
            path,
            "finite coordinates",
            got,
            "Use only finite values.",
        ));
    }
    Ok(())
}

fn bounded(path: &'static str, v: f64, lo: f64, hi: f64) -> Result<f32, ViewError> {
    finite(path, v.is_finite(), v)?;
    if !(lo..=hi).contains(&v) {
        return Err(error(
            "out_of_range",
            path,
            &format!("a value in [{lo}, {hi}]"),
            v,
            "Use a value within the inclusive bounds.",
        ));
    }
    f32_of(v).ok_or_else(|| {
        error(
            "f32_overflow",
            path,
            "a finite f32",
            v,
            "Reduce the magnitude to fit a renderer field.",
        )
    })
}

/// The complete editor camera command payload. It belongs to transient view
/// history, never to the authored scene or its game camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EditorPose3d {
    pub position_m: [f64; 3],
    pub rotation_xyzw: [f64; 4],
}

// Like the other viewport operations, require named fields even with Serde
// readers that also accept a struct as a positional array.
#[derive(Serialize, Deserialize)]
#[serde(remote = "EditorPose3d", deny_unknown_fields)]
struct PoseFields {
    position_m: [f64; 3],
    rotation_xyzw: [f64; 4],
}

impl Serialize for EditorPose3d {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(serde::ser::Error::custom)?;
        PoseFields::serialize(self, serializer)
    }
}

impl<'de> Deserialize<'de> for EditorPose3d {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Object;
        impl<'de> de::Visitor<'de> for Object {
            type Value = EditorPose3d;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("an object with position_m and rotation_xyzw")
            }

            fn visit_map<M: de::MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                let pose = PoseFields::deserialize(de::value::MapAccessDeserializer::new(map))?;
                pose.validate().map_err(de::Error::custom)?;
                Ok(pose)
            }
        }
        deserializer.deserialize_map(Object)
    }
}

impl Default for EditorPose3d {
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
            let [x, y, z, w] = q;
            let squared = x * x + y * y + z * z + w * w;
            if (squared - 1.).abs() > QUAT_UNIT_TOLERANCE {
                return Err(error(
                    "quat_not_unit",
                    "rotation_xyzw",
                    "squared length 1 ± 0.0001",
                    format!("{stage} squared length {squared}"),
                    "Supply a unit [x,y,z,w] quaternion at both precisions.",
                ));
            }
        }
        Ok((position, rotation))
    }

    fn basis(self) -> Result<DQuat, ViewError> {
        self.validate()?;
        // Camera3d::view_matrix likewise constructs a rigid basis only after
        // validation. Deriving this basis does not change the stored quaternion.
        Ok(DQuat::from_array(self.rotation_xyzw).normalize())
    }

    fn at(mut self, position: DVec3) -> Result<Self, ViewError> {
        self.position_m = position.to_array();
        self.validate()?;
        Ok(self)
    }

    /// Rotate a frozen pose and its offset from the pivot. Yaw is about
    /// world +Y and pitch about camera +X. No Euler extraction at the poles.
    pub fn orbit(self, pivot_m: DVec3, yaw_rad: f64, pitch_rad: f64) -> Result<Self, ViewError> {
        let old = self.basis()?;
        finite("pivot_m", pivot_m.is_finite(), pivot_m)?;
        finite("yaw_rad", yaw_rad.is_finite(), yaw_rad)?;
        finite("pitch_rad", pitch_rad.is_finite(), pitch_rad)?;
        if yaw_rad == 0. && pitch_rad == 0. {
            return Ok(self);
        }
        let (sy, cy) = libm::sincos(0.5 * yaw_rad);
        let (sx, cx) = libm::sincos(0.5 * pitch_rad);
        let next = DQuat::from_xyzw(0., sy, 0., cy) * old * DQuat::from_xyzw(sx, 0., 0., cx);
        let offset = DVec3::from_array(self.position_m) - pivot_m;
        let position = pivot_m + next * (old.conjugate() * offset);
        let length = DQuat::from_array(self.rotation_xyzw).length();
        Self {
            rotation_xyzw: next.to_array().map(|v| v * length),
            ..self
        }
        .at(position)
    }

    /// Move the eye along its local right/up axes, in metres.
    pub fn pan(self, right_up_m: DVec2) -> Result<Self, ViewError> {
        finite("right_up_m", right_up_m.is_finite(), right_up_m)?;
        self.at(DVec3::from_array(self.position_m) + self.basis()? * right_up_m.extend(0.))
    }

    /// Positive distances travel forward along local -Z.
    pub fn dolly(self, forward_m: f64) -> Result<Self, ViewError> {
        finite("forward_m", forward_m.is_finite(), forward_m)?;
        self.at(DVec3::from_array(self.position_m) + self.basis()? * DVec3::NEG_Z * forward_m)
    }
}

/// The displayed scene rectangle excludes all letterbox and pillarbox bars.
/// Its continuous coordinates can be in logical points or physical pixels.
/// The camera aspect comes from the actual scene raster, before display scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aperture3d {
    pub origin: DVec2,
    pub size: DVec2,
    pub raster: [u32; 2],
}

impl Aperture3d {
    fn aspect(self) -> Result<f64, ViewError> {
        let [width, height] = self.raster;
        let end = self.origin + self.size;
        if !self.origin.is_finite()
            || !end.is_finite()
            || !end.cmpgt(self.origin).all()
            || height == 0
            || f64::from(width) <= 1e-4 * f64::from(height)
        {
            return Err(error(
                "invalid_view_aperture",
                "aperture",
                "finite, positive display dimensions and raster aspect > 0.0001",
                format!("{self:?}"),
                "Use the drawn scene rectangle and its nonempty render size.",
            ));
        }
        Ok(f64::from(width) / f64::from(height))
    }

    fn contains(self, screen: DVec2) -> bool {
        screen.cmpge(self.origin).all() && screen.cmplt(self.origin + self.size).all()
    }
}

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

/// A checked snapshot for the visible scene. Its camera inputs have crossed
/// the same f32 boundary as the renderer. Keep the original [`View3d`] for
/// navigation, gesture history and analytical calculations.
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

    /// Freeze the view used for picking and drawing handles. Validate before
    /// rounding, then widen the actual renderer inputs once for f64 ray math.
    /// A valid narrowed clip interval can be shorter than the authoring gap.
    pub fn displayed(&self) -> Result<DisplayedView3d, ViewError> {
        let (rounded, _) = self.checked_inputs()?;
        // As in the renderer, divide the validated positive raster dimensions
        // at f32 precision. Every u32 dimension is finite at this width.
        let raster = glam::UVec2::from_array(self.aperture.raster).as_vec2();
        Ok(rounded.projection(f64::from(raster.x / raster.y)))
    }

    // The rounded copy is an intermediate for projection only. The second
    // value is the original aspect ratio for analytical geometry.
    fn checked_inputs(&self) -> Result<(Self, f64), ViewError> {
        let (eye, rotation) = self.pose.as_f32()?;
        let aspect = self.aperture.aspect()?;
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
        // AuthoredCamera3d checks it even with the orthographic lens active.
        let (n, f) = (f64::from(near), f64::from(far));
        if f32_of(n * f * (1. / (n - f))).is_none() {
            return Err(error(
                "f32_overflow",
                "far",
                &format!("finite projection coefficients for near = {}", self.near),
                self.far,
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
            Lens3d::Orthographic { vertical_size } => Lens3d::Orthographic {
                vertical_size: f64::from(bounded(
                    "vertical_size",
                    vertical_size,
                    0.0001,
                    f64::MAX,
                )?),
            },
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
        Ok((rounded, aspect))
    }

    // Project already validated inputs. Never revalidate a rounded minimum
    // (e.g. 0.01 f32) as if it were a fresh user-supplied f64.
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

    fn analytical(&self) -> Result<DisplayedView3d, ViewError> {
        let (_, aspect) = self.checked_inputs()?;
        Ok(self.projection(aspect))
    }

    /// Project at command precision. For overlays on a rendered image use
    /// [`Self::displayed`] and project with that snapshot instead.
    pub fn world_to_screen(&self, point_m: DVec3) -> Result<Option<DVec2>, ViewError> {
        self.analytical()?.world_to_screen(point_m)
    }

    /// Unproject at command precision. Use [`Self::displayed`] for image picks.
    pub fn screen_to_ray(&self, screen: DVec2) -> Result<Option<PickRay3d>, ViewError> {
        self.analytical()?.screen_to_ray(screen)
    }

    /// Drag the scene under the pointer at the frozen anchor's depth. A
    /// downward drag moves the camera up. Use total drag from the start pose.
    pub fn pan_pixels(&self, drag: DVec2, anchor_m: DVec3) -> Result<EditorPose3d, ViewError> {
        let view = self.analytical()?;
        finite("anchor_m", anchor_m.is_finite(), anchor_m)?;
        finite("drag", drag.is_finite(), drag)?;
        let depth = view.depth(anchor_m);
        if !(self.near..=self.far).contains(&depth) {
            return Err(error(
                "anchor_clipped",
                "anchor_m",
                "an anchor between the clip planes",
                depth,
                "Choose an anchor at a visible depth.",
            ));
        }
        let metres = 2. * view.half_at(depth) / self.aperture.size;
        self.pose.pan(DVec2::new(-drag.x, drag.y) * metres)
    }

    /// Centre the camera-space envelope of the selected oriented boxes.
    /// Leave 10% breathing room when depth allows. A fixed orthographic
    /// eye cannot zoom, so return its fitted vertical size along with the pose.
    pub fn frame_selection(&self, selection: &[PickBox3d]) -> Result<Self, ViewError> {
        let view = self.analytical()?;
        if selection.is_empty() {
            return Err(error(
                "empty_selection",
                "selection",
                "at least one object",
                "empty",
                "Select an object to frame.",
            ));
        }
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for item in selection {
            let model = item.basis()?;
            for corner in item.corners() {
                let world = item.position_m + model * (corner * item.scale);
                let p = view.rotation.conjugate() * world;
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }

        let half = (hi - lo) * 0.5;
        let center = lo + half;
        let mut next = *self;
        let mut required = self.near;
        match self.lens {
            Lens3d::Perspective { .. } => {
                required = required.max((half.truncate() / view.unit).max_element());
            }
            Lens3d::Orthographic { .. } => {
                let height = half.y.max(half.x / self.aperture.aspect()?) * 2.2;
                if height > 0. {
                    // Keep the existing size for a point. For a tiny but
                    // nonempty selection use the smallest legal lens.
                    next.lens = Lens3d::Orthographic {
                        vertical_size: height.max(0.0001),
                    };
                }
            }
        }
        let clearance = self.far - 2. * half.z - required;
        if clearance <= 0. {
            return Err(error(
                "selection_clipped",
                "selection",
                "a selection inside both clip planes",
                format!(
                    "required depth {} m, far {} m",
                    required + 2. * half.z,
                    self.far
                ),
                "Reduce the selection or extend the camera's far plane.",
            ));
        }
        let distance = half.z + required + (required * 0.1).min(clearance * 0.5);
        next.pose = self
            .pose
            .at(view.rotation * (center + DVec3::Z * distance))?;
        next.validate()?;
        Ok(next)
    }
}

impl DisplayedView3d {
    fn depth(&self, point_m: DVec3) -> f64 {
        (self.rotation * DVec3::NEG_Z).dot(point_m - self.eye)
    }

    fn half_at(&self, depth: f64) -> DVec2 {
        if self.perspective {
            self.unit * depth
        } else {
            self.unit
        }
    }

    pub(super) fn metres_per_point_y(&self, point_m: DVec3) -> f64 {
        2. * self.half_at(self.depth(point_m)).y / self.aperture.size.y
    }

    /// Project into the half-open aperture. Points behind the camera or
    /// outside the frustum have no corresponding display position.
    pub fn world_to_screen(&self, point_m: DVec3) -> Result<Option<DVec2>, ViewError> {
        finite("point_m", point_m.is_finite(), point_m)?;
        let local = self.rotation.conjugate() * (point_m - self.eye);
        let depth = -local.z;
        if !(self.near..=self.far).contains(&depth) {
            return Ok(None);
        }
        let ndc = DVec2::new(local.x, -local.y) / self.half_at(depth);
        let screen = self.aperture.origin + (ndc + DVec2::ONE) * 0.5 * self.aperture.size;
        Ok(self.aperture.contains(screen).then_some(screen))
    }

    /// Ray starts on the near plane. Its length also clips off-axis hits at
    /// the far plane, whose distance is longer than far - near off the centre.
    pub fn screen_to_ray(&self, screen: DVec2) -> Result<Option<PickRay3d>, ViewError> {
        finite("screen", screen.is_finite(), screen)?;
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
        let origin = self.eye + self.rotation * start;
        let length = forward.length() * (self.far - self.near);
        PickRay3d::new(origin, self.rotation * forward, length).map(Some)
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
    fn basis(&self) -> Result<DQuat, ViewError> {
        let check = || {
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
                    format!("{}..{}", self.local_min, self.local_max),
                    "Recompute the mesh's local bounds.",
                ));
            }
            EditorPose3d {
                position_m: self.position_m.to_array(),
                rotation_xyzw: self.rotation_xyzw,
            }
            .basis()
        };
        check().map_err(|mut e| {
            e.got = format!("entity {}: {}", self.entity.0, e.got);
            e
        })
    }

    fn corners(&self) -> impl Iterator<Item = DVec3> {
        let [a, b, c] = self.local_min.to_array();
        let [x, y, z] = self.local_max.to_array();
        [a, x].into_iter().flat_map(move |i| {
            [b, y]
                .into_iter()
                .flat_map(move |j| [c, z].map(|k| DVec3::new(i, j, k)))
        })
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit3d {
    pub entity: SceneEntityId,
    pub distance_m: f64,
    pub point_m: DVec3,
}

fn direction(path: &'static str, vector: DVec3) -> Result<DVec3, ViewError> {
    vector.try_normalize().ok_or_else(|| {
        error(
            "invalid_direction",
            path,
            "a nonzero, normalizable vector",
            vector,
            "Provide a finite direction with nonzero length.",
        )
    })
}

impl PickRay3d {
    /// Direction magnitude is immaterial. The positive length is in world metres.
    pub fn new(origin_m: DVec3, vector: DVec3, length_m: f64) -> Result<Self, ViewError> {
        finite("origin_m", origin_m.is_finite(), origin_m)?;
        let direction = direction("direction", vector)?;
        if !(length_m > 0. && (origin_m + direction * length_m).is_finite()) {
            return Err(error(
                "invalid_ray_length",
                "length_m",
                "a positive length with a finite endpoint",
                length_m,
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

    fn contains(self, t: f64) -> bool {
        (0. ..=self.length_m).contains(&t)
    }

    /// Intersect a plane fixed at drag start. Almost parallel, behind and
    /// clipped intersections have no usable handle on this frame.
    pub fn plane_hit(self, point_m: DVec3, normal: DVec3) -> Result<Option<DVec3>, ViewError> {
        finite("point_m", point_m.is_finite(), point_m)?;
        let n = direction("normal", normal)?;
        let denom = n.dot(self.direction);
        if denom.abs() <= 1e-7 {
            return Ok(None);
        }
        let t = n.dot(point_m - self.origin_m) / denom;
        Ok(self.contains(t).then(|| self.origin_m + self.direction * t))
    }

    /// Closest signed coordinate, in metres, along the infinite handle line.
    /// Subtract the start ray's coordinate on the same frozen line to obtain
    /// an absolute drag delta. Nearly end-on handles are indeterminate.
    pub fn axis_parameter(self, point_m: DVec3, axis: DVec3) -> Result<Option<f64>, ViewError> {
        finite("point_m", point_m.is_finite(), point_m)?;
        let unit = direction("axis", axis)?;
        let transverse = self.direction - unit * unit.dot(self.direction);
        let denom = transverse.length_squared();
        if denom <= 1e-14 {
            return Ok(None);
        }
        let t = transverse.dot(point_m - self.origin_m) / denom;
        if !self.contains(t) {
            return Ok(None);
        }
        let distance = (self.origin_m - point_m + self.direction * t).dot(unit);
        finite("axis_parameter", distance.is_finite(), distance)?;
        Ok(Some(distance))
    }

    fn entry(self, item: &PickBox3d) -> Result<Option<f64>, ViewError> {
        let inverse = item.basis()?.conjugate();
        let origin = (inverse * (self.origin_m - item.position_m)) / item.scale;
        // Do not normalize here. The same t must remain in world metres,
        // especially when comparing objects at different nonuniform scales.
        let delta = (inverse * self.direction) / item.scale;
        let (mut enter, mut exit) = (0_f64, self.length_m);
        for axis in 0..3 {
            let (o, d) = (origin[axis], delta[axis]);
            let (lo, hi) = (item.local_min[axis], item.local_max[axis]);
            if d == 0. {
                if o < lo || o > hi {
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
        Ok(Some(enter))
    }

    /// Pick the nearest eligible box supplied by the caller. Touching a face
    /// counts, including at the origin. Equal distances prefer the lower ID.
    pub fn closest(self, boxes: &[PickBox3d]) -> Result<Option<Hit3d>, ViewError> {
        let mut best: Option<Hit3d> = None;
        for item in boxes {
            if let Some(distance_m) = self.entry(item)?
                && best.is_none_or(|old| {
                    distance_m < old.distance_m
                        || (distance_m == old.distance_m && item.entity < old.entity)
                })
            {
                best = Some(Hit3d {
                    entity: item.entity,
                    distance_m,
                    point_m: self.origin_m + self.direction * distance_m,
                });
            }
        }
        Ok(best)
    }
}
