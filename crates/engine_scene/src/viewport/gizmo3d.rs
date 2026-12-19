//! GPU-free selection and world-axis handles for the shared 3D editor view.
//! Points, strokes, and overlay rectangles use the displayed aperture's units.
//! A drag freezes the camera, pivot and snapping. The caller freezes selection,
//! root transforms, revision and origin, then submits absolute command values.
//!
//! Axis scale multiplies both the offset from the pivot in the common root
//! frame and the corresponding local scale channel. For a box rotated 90°
//! around Z, the X handle moves its centre along world X and stretches its
//! local X edge along world Y. The rotation stays fixed, so no shear is added.

use glam::{DVec2, DVec3};

use super::ViewError;
use super::geometry3d::{DisplayedView3d, Hit3d, PickBox3d, PickRay3d, View3d};
use crate::{PivotOp, rotation::quat_from_euler_yxz_deg};

#[cfg(test)]
mod tests;

const RADIUS: f64 = 64.;
const PICK_SLOP: f64 = 5.;
const CENTER: f64 = 6.;
const PLANE_MIN: f64 = 0.22;
const PLANE_MAX: f64 = 0.46;
// Hide axes nearly parallel to the sight line and rings/planes nearly edge-on.
const MIN_INCIDENCE: f64 = 0.1;
const RING_STEPS: u32 = 64;
// Within half a display unit of the pivot, normalizing a ray-plane round-off
// residual would manufacture an angle. Use the same radius for hover and drag.
const ROTATION_DEAD_RADIUS: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoTool3d {
    Select,
    Translate,
    Rotate,
    Scale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Axis3d {
    X,
    Y,
    Z,
}

impl Axis3d {
    fn unit(self) -> DVec3 {
        match self {
            Self::X => DVec3::X,
            Self::Y => DVec3::Y,
            Self::Z => DVec3::Z,
        }
    }

    fn ring(self) -> (DVec3, DVec3) {
        match self {
            Self::X => (DVec3::Y, DVec3::Z),
            Self::Y => (DVec3::Z, DVec3::X),
            Self::Z => (DVec3::X, DVec3::Y),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Plane3d {
    XY,
    XZ,
    YZ,
}

impl Plane3d {
    fn axes(self) -> (DVec3, DVec3) {
        match self {
            Self::XY => (DVec3::X, DVec3::Y),
            Self::XZ => (DVec3::X, DVec3::Z),
            Self::YZ => (DVec3::Y, DVec3::Z),
        }
    }
}

/// Equal-distance hits use declaration order, then X, Y, Z or XY, XZ, YZ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Handle3d {
    UniformScale,
    Translate(Axis3d),
    TranslatePlane(Plane3d),
    Rotate(Axis3d),
    Scale(Axis3d),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenRect3d {
    pub min: DVec2,
    pub max: DVec2,
}

impl ScreenRect3d {
    fn contains(self, p: DVec2) -> bool {
        p.cmpge(self.min).all() && p.cmplt(self.max).all()
    }
}

fn validate_overlays(overlays: &[ScreenRect3d]) -> Result<(), ViewError> {
    for rect in overlays {
        if !rect.min.is_finite() || !rect.max.is_finite() || !rect.min.cmple(rect.max).all() {
            return Err(ViewError {
                code: "invalid_view_overlay",
                path: "overlays",
                expected: "ordered finite screen corners".into(),
                got: format!("{rect:?}"),
                hint: "Use the drawn overlay rectangles in aperture coordinates.",
            });
        }
    }
    Ok(())
}

/// Draw exactly these clipped line segments, with the indicated handle identity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment3d {
    pub handle: Handle3d,
    pub a: DVec2,
    pub b: DVec2,
}

impl Segment3d {
    fn distance(self, p: DVec2) -> f64 {
        let d = self.b - self.a;
        let t = ((p - self.a).dot(d) / d.length_squared()).clamp(0., 1.);
        p.distance(self.a + t * d)
    }

    // Subtract the covered interval, retaining both visible portions. Allow
    // one display unit for stroke width at either side of the overlay.
    fn exclude(self, rect: ScreenRect3d, out: &mut Vec<Self>) {
        let d = self.b - self.a;
        let (mut lo, mut hi) = (0_f64, 1_f64);
        for axis in 0..2 {
            let min = rect.min[axis] - 1. - self.a[axis];
            let max = rect.max[axis] + 1. - self.a[axis];
            if d[axis] == 0. {
                if min > 0. || max < 0. {
                    out.push(self);
                    return;
                }
            } else {
                let (u, v) = (min / d[axis], max / d[axis]);
                lo = lo.max(u.min(v));
                hi = hi.min(u.max(v));
            }
        }
        if lo >= hi {
            out.push(self);
            return;
        }
        if lo > 0. {
            out.push(Self {
                b: self.a + d * lo,
                ..self
            });
        }
        if hi < 1. {
            out.push(Self {
                a: self.a + d * hi,
                ..self
            });
        }
    }
}

/// Snap the total displacement from the original grab. Omission leaves the
/// corresponding dimension continuous. Scale steps are relative to factor 1.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GizmoSnap3d {
    pub translation_m: Option<f64>,
    pub rotation_deg: Option<f64>,
    pub scale_step: Option<f64>,
}

impl GizmoSnap3d {
    fn validate(self) -> Result<(), ViewError> {
        for (path, step) in [
            ("translation_m", self.translation_m),
            ("rotation_deg", self.rotation_deg),
            ("scale_step", self.scale_step),
        ] {
            if let Some(value) = step
                && (!value.is_finite() || value <= 0.)
            {
                return Err(ViewError {
                    code: "invalid_gizmo_snap",
                    path,
                    expected: "a positive finite step".into(),
                    got: value.to_string(),
                    hint: "Supply a positive step or turn snapping off.",
                });
            }
        }
        Ok(())
    }
}

/// Frozen-start translation in metres or a root-frame pivot for [`crate::plan_pivot`].
/// Translation must be added to each original position once, before narrowing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GizmoDelta3d {
    Translate([f64; 3]),
    Pivot(PivotOp),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gizmo3d {
    view: View3d,
    tool: GizmoTool3d,
    pivot_m: DVec3,
}

#[derive(Clone, Copy)]
struct Frame {
    view: DisplayedView3d,
    center: DVec2,
    sight: DVec3,
    radius_m: f64,
}

impl Gizmo3d {
    #[must_use]
    pub fn new(view: View3d, tool: GizmoTool3d, pivot_m: DVec3) -> Self {
        Self {
            view,
            tool,
            pivot_m,
        }
    }

    fn frame(&self) -> Result<Option<Frame>, ViewError> {
        if self.tool == GizmoTool3d::Select {
            return Ok(None);
        }
        if !self.pivot_m.is_finite() || self.pivot_m.abs().max_element() > 10_000. {
            return Err(ViewError {
                code: "invalid_gizmo_pivot",
                path: "pivot_m",
                expected: "three finite coordinates within ±10000 m".into(),
                got: self.pivot_m.to_string(),
                hint: "Choose a scene-root pivot inside the world limits.",
            });
        }
        let view = self.view.displayed()?;
        let Some(center) = view.world_to_screen(self.pivot_m)? else {
            return Ok(None);
        };
        let Some(ray) = view.screen_to_ray(center)? else {
            return Ok(None);
        };
        let radius_m = RADIUS * view.metres_per_point_y(self.pivot_m);
        if !radius_m.is_finite() || radius_m <= 0. {
            return Err(ViewError {
                code: "invalid_view_aperture",
                path: "aperture",
                expected: "a representable handle radius".into(),
                got: radius_m.to_string(),
                hint: "Use the active display aperture and camera.",
            });
        }
        Ok(Some(Frame {
            view,
            center,
            sight: ray.direction(),
            radius_m,
        }))
    }

    fn axis_segment(&self, frame: Frame, axis: Axis3d) -> Result<Option<Segment3d>, ViewError> {
        let unit = axis.unit();
        if frame.sight.cross(unit).length() < MIN_INCIDENCE {
            return Ok(None);
        }
        let project = |distance: f64| frame.view.world_to_screen(self.pivot_m + unit * distance);
        let b = if let Some(tip) = project(frame.radius_m)? {
            tip
        } else {
            // The pivot is visible. The frustum is convex, so the remaining
            // visible part ends at a single aperture or depth boundary.
            let (mut near, mut far, mut tip) = (0., frame.radius_m, frame.center);
            for _ in 0..24 {
                let mid = (near + far) * 0.5;
                if let Some(point) = project(mid)? {
                    near = mid;
                    tip = point;
                } else {
                    far = mid;
                }
            }
            tip
        };
        let delta = b - frame.center;
        let gap = CENTER + PICK_SLOP;
        if delta.length() <= gap + PICK_SLOP {
            return Ok(None);
        }
        let a = frame.center + delta.normalize() * gap;
        let handle = if self.tool == GizmoTool3d::Scale {
            Handle3d::Scale(axis)
        } else {
            Handle3d::Translate(axis)
        };
        Ok(Some(Segment3d { handle, a, b }))
    }

    fn segments_in(
        &self,
        frame: Frame,
        overlays: &[ScreenRect3d],
    ) -> Result<Vec<Segment3d>, ViewError> {
        let mut lines = Vec::new();
        for axis in [Axis3d::X, Axis3d::Y, Axis3d::Z] {
            if self.tool == GizmoTool3d::Rotate {
                if frame.sight.dot(axis.unit()).abs() < MIN_INCIDENCE {
                    continue;
                }
                let (u, v) = axis.ring();
                let mut previous = None;
                for i in 0..=RING_STEPS {
                    let angle =
                        std::f64::consts::TAU * f64::from(i % RING_STEPS) / f64::from(RING_STEPS);
                    let (s, c) = libm::sincos(angle);
                    let point = frame
                        .view
                        .world_to_screen(self.pivot_m + frame.radius_m * (u * c + v * s))?;
                    if let (Some(a), Some(b)) = (previous, point) {
                        lines.push(Segment3d {
                            handle: Handle3d::Rotate(axis),
                            a,
                            b,
                        });
                    }
                    // Never join arcs across an offscreen or clipped portion.
                    previous = point;
                }
            } else if let Some(line) = self.axis_segment(frame, axis)? {
                lines.push(line);
            }
        }
        if self.tool == GizmoTool3d::Translate {
            for plane in [Plane3d::XY, Plane3d::XZ, Plane3d::YZ] {
                let (u, v) = plane.axes();
                if frame.sight.dot(u.cross(v)).abs() < MIN_INCIDENCE {
                    continue;
                }
                let mut corners = [DVec2::ZERO; 4];
                let mut visible = true;
                for (corner, [x, y]) in corners.iter_mut().zip([
                    [PLANE_MIN, PLANE_MIN],
                    [PLANE_MAX, PLANE_MIN],
                    [PLANE_MAX, PLANE_MAX],
                    [PLANE_MIN, PLANE_MAX],
                ]) {
                    let Some(p) = frame
                        .view
                        .world_to_screen(self.pivot_m + frame.radius_m * (u * x + v * y))?
                    else {
                        visible = false;
                        break;
                    };
                    *corner = p;
                }
                if visible {
                    outline(&mut lines, Handle3d::TranslatePlane(plane), corners);
                }
            }
        }
        if self.tool == GizmoTool3d::Scale {
            let corners = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
                .map(|(x, y)| frame.center + DVec2::new(x, y) * CENTER);
            if corners.iter().all(|&p| self.visible_in_aperture(p)) {
                outline(&mut lines, Handle3d::UniformScale, corners);
            }
        }
        let mut scratch = Vec::new();
        for &rect in overlays {
            if !rect.min.cmplt(rect.max).all() {
                continue;
            }
            for line in lines.drain(..) {
                line.exclude(rect, &mut scratch);
            }
            std::mem::swap(&mut lines, &mut scratch);
        }
        lines.retain(|segment| segment.a != segment.b);
        Ok(lines)
    }

    fn visible_in_aperture(&self, point: DVec2) -> bool {
        let a = self.view.aperture;
        point.cmpge(a.origin).all() && point.cmplt(a.origin + a.size).all()
    }

    pub fn segments(&self, overlays: &[ScreenRect3d]) -> Result<Vec<Segment3d>, ViewError> {
        validate_overlays(overlays)?;
        let Some(frame) = self.frame()? else {
            return Ok(Vec::new());
        };
        self.segments_in(frame, overlays)
    }

    fn pointer_ray(
        &self,
        screen: DVec2,
        overlays: &[ScreenRect3d],
    ) -> Result<Option<PickRay3d>, ViewError> {
        validate_overlays(overlays)?;
        let ray = self.view.displayed()?.screen_to_ray(screen)?;
        Ok(ray.filter(|_| !overlays.iter().any(|r| r.contains(screen))))
    }

    /// Call after handle testing, with the visible/selectable boxes of this scene.
    pub fn pick(
        &self,
        screen: DVec2,
        boxes: &[PickBox3d],
        overlays: &[ScreenRect3d],
    ) -> Result<Option<Hit3d>, ViewError> {
        let Some(ray) = self.pointer_ray(screen, overlays)? else {
            return Ok(None);
        };
        ray.closest(boxes)
    }

    pub fn hit(
        &self,
        screen: DVec2,
        overlays: &[ScreenRect3d],
    ) -> Result<Option<Handle3d>, ViewError> {
        let Some(ray) = self.pointer_ray(screen, overlays)? else {
            return Ok(None);
        };
        let Some(frame) = self.frame()? else {
            return Ok(None);
        };
        if self.tool == GizmoTool3d::Rotate && screen.distance(frame.center) <= ROTATION_DEAD_RADIUS
        {
            return Ok(None);
        }
        let mut best: Option<(f64, Handle3d)> = None;
        for line in self.segments_in(frame, overlays)? {
            let inside = match line.handle {
                Handle3d::UniformScale => (screen - frame.center).abs().max_element() <= CENTER,
                Handle3d::TranslatePlane(plane) => {
                    let (u, v) = plane.axes();
                    ray.plane_hit(self.pivot_m, u.cross(v))?
                        .is_some_and(|point| {
                            let rel = (point - self.pivot_m) / frame.radius_m;
                            [u, v]
                                .into_iter()
                                .all(|a| (PLANE_MIN..=PLANE_MAX).contains(&a.dot(rel)))
                        })
                }
                _ => false,
            };
            let d = if inside { 0. } else { line.distance(screen) };
            if d <= PICK_SLOP && best.is_none_or(|old| (d, line.handle) < old) {
                best = Some((d, line.handle));
            }
        }
        Ok(best.map(|(_, handle)| handle))
    }

    pub fn begin_drag(
        &self,
        screen: DVec2,
        overlays: &[ScreenRect3d],
        snap: GizmoSnap3d,
    ) -> Result<Option<GizmoDrag3d>, ViewError> {
        snap.validate()?;
        let Some(handle) = self.hit(screen, overlays)? else {
            return Ok(None);
        };
        let Some(ray) = self.view.displayed()?.screen_to_ray(screen)? else {
            return Ok(None);
        };
        let drag = GizmoDrag3d {
            gizmo: *self,
            handle,
            screen,
            ray,
            snap,
        };
        Ok(drag.delta(screen, ray)?.map(|_| drag))
    }
}

fn outline(out: &mut Vec<Segment3d>, handle: Handle3d, [a, b, c, d]: [DVec2; 4]) {
    for (a, b) in [(a, b), (b, c), (c, d), (d, a)] {
        out.push(Segment3d { handle, a, b });
    }
}

/// A geometry-only grab. No reference to a mutable scene or previous sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GizmoDrag3d {
    gizmo: Gizmo3d,
    handle: Handle3d,
    screen: DVec2,
    ray: PickRay3d,
    snap: GizmoSnap3d,
}

fn snapped(value: f64, step: Option<f64>, path: &'static str) -> Result<f64, ViewError> {
    let value = step.map_or(value, |size| libm::round(value / size) * size);
    if !value.is_finite() {
        return Err(ViewError {
            code: "non_finite",
            path,
            expected: "a finite drag delta".into(),
            got: value.to_string(),
            hint: "Use a larger snap interval or a shorter displacement.",
        });
    }
    Ok(value)
}

impl GizmoDrag3d {
    #[must_use]
    pub fn handle(&self) -> Handle3d {
        self.handle
    }

    /// A clipped, occluded or geometrically indeterminate sample contributes
    /// no edit. An invalid scale refuses only that frame. Neither changes the grab.
    pub fn sample(
        &self,
        screen: DVec2,
        overlays: &[ScreenRect3d],
    ) -> Result<Option<GizmoDelta3d>, ViewError> {
        let Some(ray) = self.gizmo.pointer_ray(screen, overlays)? else {
            return Ok(None);
        };
        self.delta(screen, ray)
    }

    fn delta(&self, screen: DVec2, ray: PickRay3d) -> Result<Option<GizmoDelta3d>, ViewError> {
        let pivot = self.gizmo.pivot_m;
        let mut op = PivotOp {
            pivot_m: pivot.to_array(),
            ..Default::default()
        };
        let translate = |x| snapped(x, self.snap.translation_m, "translation_m");
        let factor = |x: f64| {
            let check = |v: f64| {
                if v.is_finite() && v > 0. {
                    Ok(v)
                } else {
                    Err(ViewError {
                        code: "out_of_range",
                        path: "scale",
                        expected: "a positive finite scale factor".into(),
                        got: v.to_string(),
                        hint: "Drag to the positive side of the pivot or reduce the snap step.",
                    })
                }
            };
            check(x)?;
            if self.snap.scale_step.is_some() {
                check(1. + snapped(x - 1., self.snap.scale_step, "scale_step")?)
            } else {
                Ok(x)
            }
        };
        match self.handle {
            Handle3d::Translate(axis) | Handle3d::Scale(axis) => {
                let unit = axis.unit();
                let (Some(a), Some(b)) = (
                    self.ray.axis_parameter(pivot, unit)?,
                    ray.axis_parameter(pivot, unit)?,
                ) else {
                    return Ok(None);
                };
                if matches!(self.handle, Handle3d::Translate(_)) {
                    return Ok(Some(GizmoDelta3d::Translate(
                        (unit * translate(b - a)?).to_array(),
                    )));
                }
                if a <= 0. {
                    return Ok(None);
                }
                let scale = factor(b / a)?;
                op.scale = Some(
                    DVec3::select(unit.cmpeq(DVec3::ONE), DVec3::splat(scale), DVec3::ONE)
                        .to_array(),
                );
            }
            Handle3d::TranslatePlane(plane) => {
                let (u, v) = plane.axes();
                let normal = u.cross(v);
                let (Some(a), Some(b)) = (
                    self.ray.plane_hit(pivot, normal)?,
                    ray.plane_hit(pivot, normal)?,
                ) else {
                    return Ok(None);
                };
                let d = b - a;
                let shifted = u * translate(u.dot(d))? + v * translate(v.dot(d))?;
                return Ok(Some(GizmoDelta3d::Translate(shifted.to_array())));
            }
            Handle3d::Rotate(axis) => {
                let Some(center) = self.gizmo.view.displayed()?.world_to_screen(pivot)? else {
                    return Ok(None);
                };
                if screen.distance(center) <= ROTATION_DEAD_RADIUS {
                    return Ok(None);
                }
                let n = axis.unit();
                let radial = |r: PickRay3d| {
                    Ok::<_, ViewError>(
                        r.plane_hit(pivot, n)?
                            .and_then(|p| (p - pivot).try_normalize()),
                    )
                };
                let (Some(a), Some(b)) = (radial(self.ray)?, radial(ray)?) else {
                    return Ok(None);
                };
                let angle = libm::atan2(n.dot(a.cross(b)), a.dot(b)).to_degrees();
                let degrees = snapped(angle, self.snap.rotation_deg, "rotation_deg")?;
                let angles = match axis {
                    Axis3d::X => [0., degrees, 0.],
                    Axis3d::Y => [degrees, 0., 0.],
                    Axis3d::Z => [0., 0., degrees],
                };
                op.rotation_xyzw =
                    Some(quat_from_euler_yxz_deg(angles).map_err(|e| ViewError {
                        code: e.code(),
                        path: e.field(),
                        expected: "a finite rotation in degrees".into(),
                        got: e.to_string(),
                        hint: e.fix_hint(),
                    })?);
            }
            Handle3d::UniformScale => {
                // Moving right or up by one handle radius doubles every axis.
                let displacement = screen - self.screen;
                op.scale = Some([factor(1. + (displacement.x - displacement.y) / RADIUS)?; 3]);
            }
        }
        Ok(Some(GizmoDelta3d::Pivot(op)))
    }
}
