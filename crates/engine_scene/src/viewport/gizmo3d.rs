//! Pure, GPU-free 3D translate, rotate, and scale gizmo projection, handle hit-testing,
//! drag-start snapshot evaluation, and shared [`SceneEdit`] command planning (`E4`).
//!
//! Studio's 3D viewport gizmos are commands with a mouse attached (`AGENTS.md` Rule 2): every
//! drag frame computes absolute target values from the frozen drag-start snapshot (`#4565` B1)
//! and emits ordered [`SceneEdit::Set`] edits applied through `SceneEdit::execute_all` with a
//! watched gesture ID. Agents over MCP apply the exact same reflected [`SceneEdit::Set`] edits
//! through `transaction_apply`.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeMap;

use glam::{DMat3, DQuat, DVec2, DVec3};
use serde_json::{Value, json};

use super::{
    ViewError,
    geometry3d::{DisplayedView3d, Lens3d, View3d},
    studio::GizmoSpace,
};
use crate::{
    ComponentRegistry, FieldKind, PrefabRegistry, SceneDocument, SceneEntityId,
    command_bus::SceneEdit,
    document::Space,
    registry::f32_of,
    rotation::{
        EulerDraft, QUAT_UNIT_TOLERANCE, align_hemisphere, check_unit_quat, euler_yxz_deg_from_quat,
    },
};

const POS_MIN_M: f64 = -10_000.0;
const POS_MAX_M: f64 = 10_000.0;
const SCALE_MIN: f64 = 0.001;
const END_ON_AXIS_COS: f64 = 0.985;
const RING_SEGMENTS: u32 = 48;

const fn field_kind_bounds(kind: FieldKind) -> (Option<f64>, Option<f64>) {
    match kind {
        FieldKind::Float { min, max }
        | FieldKind::BoundedVec2 { min, max }
        | FieldKind::Vec3 { min, max } => (min, max),
        _ => (None, None),
    }
}

fn view_error(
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

fn checked_f32_as_f64(path: &'static str, v: f64, lo: f64, hi: f64) -> Result<f64, ViewError> {
    if !v.is_finite() {
        return Err(view_error(
            "non_finite",
            path,
            "finite number",
            v.to_string(),
            "Keep transform coordinates finite.",
        ));
    }
    if !(lo..=hi).contains(&v) {
        return Err(view_error(
            "out_of_range",
            path,
            &format!("a value in [{lo}, {hi}]"),
            v.to_string(),
            "Keep transform values within the authored bounds.",
        ));
    }
    let narrowed = f32_of(v).ok_or_else(|| {
        view_error(
            "f32_overflow",
            path,
            "a finite f32",
            v.to_string(),
            "Reduce the transform magnitude to fit f32.",
        )
    })?;
    let rounded = f64::from(narrowed);
    if !(lo..=hi).contains(&rounded) {
        return Err(view_error(
            "out_of_range",
            path,
            &format!("a rounded f32 value in [{lo}, {hi}]"),
            rounded.to_string(),
            "Keep transform values within the authored bounds after f32 rounding.",
        ));
    }
    Ok(rounded)
}

/// Active 3D gizmo manipulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoMode3d {
    Translate,
    Rotate,
    Scale,
}

/// Principal 3D gizmo axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GizmoAxis3d {
    X,
    Y,
    Z,
}

impl GizmoAxis3d {
    pub const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    #[must_use]
    pub const fn unit(self) -> DVec3 {
        match self {
            Self::X => DVec3::X,
            Self::Y => DVec3::Y,
            Self::Z => DVec3::Z,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
        }
    }

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::X => 0,
            Self::Y => 1,
            Self::Z => 2,
        }
    }
}

/// Principal 3D gizmo work plane (`XY`, `XZ`, `YZ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GizmoPlane3d {
    XY,
    XZ,
    YZ,
}

impl GizmoPlane3d {
    pub const ALL: [Self; 3] = [Self::XY, Self::XZ, Self::YZ];

    #[must_use]
    pub const fn normal_axis(self) -> GizmoAxis3d {
        match self {
            Self::XY => GizmoAxis3d::Z,
            Self::XZ => GizmoAxis3d::Y,
            Self::YZ => GizmoAxis3d::X,
        }
    }

    #[must_use]
    pub const fn tangent_axes(self) -> (GizmoAxis3d, GizmoAxis3d) {
        match self {
            Self::XY => (GizmoAxis3d::X, GizmoAxis3d::Y),
            Self::XZ => (GizmoAxis3d::X, GizmoAxis3d::Z),
            Self::YZ => (GizmoAxis3d::Y, GizmoAxis3d::Z),
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::XY => "XY",
            Self::XZ => "XZ",
            Self::YZ => "YZ",
        }
    }
}

/// Interactive handle on a 3D gizmo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GizmoHandle3d {
    Axis(GizmoAxis3d),
    Plane(GizmoPlane3d),
    Center,
}

impl GizmoHandle3d {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Axis(a) => a.label(),
            Self::Plane(p) => p.label(),
            Self::Center => "XYZ",
        }
    }
}

/// Optional deterministic snapping increments applied during a 3D gizmo drag.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GizmoSnap3d {
    /// Grid step in metres for translation (`None` or `<= 0.0` disables).
    pub translate_step_m: Option<f64>,
    /// Angle step in degrees for rotation (`None` or `<= 0.0` disables).
    pub rotate_step_deg: Option<f64>,
    /// Scale multiplier step (`None` or `<= 0.0` disables).
    pub scale_step: Option<f64>,
}

fn snap_value(v: f64, step: Option<f64>) -> f64 {
    match step {
        Some(s) if s.is_finite() && s > 0.0 => libm::round(v / s) * s,
        _ => v,
    }
}

/// Projected 2D screen-space geometry for one axis stalk/arrow.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedAxisHandle3d {
    pub axis: GizmoAxis3d,
    pub origin_screen: DVec2,
    pub tip_screen: DVec2,
    pub world_dir: DVec3,
}

/// Projected 2D screen-space quad for one planar translate handle.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedPlaneHandle3d {
    pub plane: GizmoPlane3d,
    pub corners_screen: [DVec2; 4],
}

/// Projected 2D screen-space polyline segments for one rotation ring.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedRingHandle3d {
    pub axis: GizmoAxis3d,
    pub segments_screen: Vec<(DVec2, DVec2)>,
    pub world_axis: DVec3,
}

/// Complete projected 2D screen-space gizmo visual ready for painting and hit-testing.
#[derive(Debug, Clone, PartialEq)]
pub struct GizmoVisual3d {
    pub mode: GizmoMode3d,
    pub space: GizmoSpace,
    pub origin_m: DVec3,
    pub origin_screen: DVec2,
    pub radius_m: f64,
    pub center_radius_pts: f64,
    pub axes: Vec<ProjectedAxisHandle3d>,
    pub planes: Vec<ProjectedPlaneHandle3d>,
    pub rings: Vec<ProjectedRingHandle3d>,
}

fn check_quat_f64_and_f32(rotation_xyzw: [f64; 4]) -> Result<(), ViewError> {
    check_unit_quat(rotation_xyzw).map_err(|e| {
        view_error(
            e.code(),
            e.field(),
            &format!("squared length 1 ± {QUAT_UNIT_TOLERANCE}"),
            e.to_string(),
            e.fix_hint(),
        )
    })?;
    let mut narrowed = [0.0; 4];
    for (slot, comp) in narrowed.iter_mut().zip(rotation_xyzw) {
        let f = f32_of(comp).ok_or_else(|| {
            view_error(
                "f32_overflow",
                "rotation_xyzw",
                "finite f32 quaternion component",
                comp.to_string(),
                "Keep quaternion components finite.",
            )
        })?;
        *slot = f64::from(f);
    }
    check_unit_quat(narrowed).map(|_| ()).map_err(|e| {
        view_error(
            e.code(),
            e.field(),
            &format!("squared length 1 ± {QUAT_UNIT_TOLERANCE} after f32 rounding"),
            e.to_string(),
            e.fix_hint(),
        )
    })
}

fn rigid_basis(rotation_xyzw: [f64; 4]) -> Result<DMat3, ViewError> {
    check_quat_f64_and_f32(rotation_xyzw)?;
    let q = DQuat::from_array(rotation_xyzw).normalize();
    let mut basis = DMat3::from_quat(q);
    let [xx, yy, zz, ww] = q.to_array().map(|v| v * v);
    basis.x_axis.x = (ww + xx) - (yy + zz);
    basis.y_axis.y = (ww + yy) - (xx + zz);
    basis.z_axis.z = (ww + zz) - (xx + yy);
    Ok(basis)
}

fn gizmo_basis(
    mode: GizmoMode3d,
    space: GizmoSpace,
    rotation_xyzw: [f64; 4],
) -> Result<DMat3, ViewError> {
    // Local scale is always along the entity's own axes (`#4565` B2).
    if mode == GizmoMode3d::Scale || space == GizmoSpace::Local {
        rigid_basis(rotation_xyzw)
    } else {
        Ok(DMat3::IDENTITY)
    }
}

/// World metres corresponding to one vertical screen point at `point_m`'s depth in `view`.
/// Returns `Ok(None)` when `point_m` lies outside `[near, far]`.
#[inline]
pub fn metres_per_point_at(view: &View3d, point_m: DVec3) -> Result<Option<f64>, ViewError> {
    view.validate()?;
    if !point_m.is_finite() {
        return Err(view_error(
            "non_finite",
            "point_m",
            "finite coordinates",
            format!("[{}, {}, {}]", point_m.x, point_m.y, point_m.z),
            "Use finite world coordinates.",
        ));
    }
    let camera_basis = rigid_basis(view.pose.rotation_xyzw)?;
    let eye = DVec3::from_array(view.pose.position_m);
    let local = camera_basis.inverse() * (point_m - eye);
    let depth = -local.z;
    if depth < view.near || depth > view.far || view.aperture.size.y <= 0.0 {
        return Ok(None);
    }
    let world_height = match view.lens {
        Lens3d::Perspective { fov_y_radians } => 2.0 * depth * libm::tan(fov_y_radians * 0.5),
        Lens3d::Orthographic { vertical_size } => vertical_size,
    };
    let mpp = world_height / view.aperture.size.y;
    Ok((mpp.is_finite() && mpp > 0.0).then_some(mpp))
}

/// Returns `(writable_axes, allow_center)` for `mode` across `targets` so unwritable handles
/// (such as X/Y rotation rings on 2D `rotation_deg`-only targets or Z scale on `scale_xy`-only
/// targets) are omitted from both gizmo projection and drag activation (`#5470` Item 12).
#[must_use]
pub fn writable_handles_for_targets(
    mode: GizmoMode3d,
    targets: &[TransformTarget3d],
) -> ([bool; 3], bool) {
    if targets.is_empty() {
        return ([false; 3], false);
    }
    let multi_with_pos = targets.len() > 1 && targets.iter().any(|t| t.pos_binding.is_some());
    match mode {
        GizmoMode3d::Translate => {
            let any_pos = targets.iter().any(|t| t.pos_binding.is_some());
            ([any_pos; 3], any_pos)
        }
        GizmoMode3d::Rotate => {
            let any_3d = multi_with_pos
                || targets
                    .iter()
                    .any(|t| matches!(t.rot_binding, Some(RotationBinding3d::Quat { .. })));
            if any_3d {
                ([true, true, true], false)
            } else if targets
                .iter()
                .any(|t| matches!(t.rot_binding, Some(RotationBinding3d::YawZDeg2d { .. })))
            {
                ([false, false, true], false)
            } else {
                ([false, false, false], false)
            }
        }
        GizmoMode3d::Scale => {
            let any_xy = multi_with_pos || targets.iter().any(|t| t.scale_binding.is_some());
            let any_z = multi_with_pos
                || targets.iter().any(|t| {
                    matches!(
                        t.scale_binding,
                        Some(
                            ScaleBinding3d::Vec3 { .. }
                                | ScaleBinding3d::SplitXyZ {
                                    z_field: Some(_),
                                    ..
                                }
                        )
                    )
                });
            ([any_xy, any_xy, any_z], any_xy || any_z)
        }
    }
}

/// Projects a 3D gizmo at `(origin_m, rotation_xyzw)` into `view` with screen-constant size
/// `handle_radius_pts` (in aperture points). Returns `Ok(None)` when `origin_m` is clipped.
#[inline]
pub fn project_gizmo3d(
    view: &View3d,
    mode: GizmoMode3d,
    space: GizmoSpace,
    origin_m: DVec3,
    rotation_xyzw: [f64; 4],
    handle_radius_pts: f64,
) -> Result<Option<GizmoVisual3d>, ViewError> {
    project_gizmo3d_filtered(
        view,
        mode,
        space,
        origin_m,
        rotation_xyzw,
        handle_radius_pts,
        [true, true, true],
        matches!(mode, GizmoMode3d::Translate | GizmoMode3d::Scale),
    )
}

/// Projects a 3D gizmo filtered to only the writable `(axes_mask, allow_center)` capabilities
/// of the active selection.
#[allow(clippy::too_many_arguments)]
pub fn project_gizmo3d_filtered(
    view: &View3d,
    mode: GizmoMode3d,
    space: GizmoSpace,
    origin_m: DVec3,
    rotation_xyzw: [f64; 4],
    handle_radius_pts: f64,
    axes_mask: [bool; 3],
    allow_center: bool,
) -> Result<Option<GizmoVisual3d>, ViewError> {
    let displayed: DisplayedView3d = view.displayed()?;
    let Some(origin_screen) = displayed.world_to_screen(origin_m)? else {
        return Ok(None);
    };
    let Some(mpp) = metres_per_point_at(view, origin_m)? else {
        return Ok(None);
    };
    let radius_pts = if handle_radius_pts.is_finite() && handle_radius_pts > 8.0 {
        handle_radius_pts
    } else {
        72.0
    };
    let radius_m = (mpp * radius_pts).clamp(1e-4, 2_500.0);
    let basis = gizmo_basis(mode, space, rotation_xyzw)?;
    let eye = DVec3::from_array(view.pose.position_m);
    let camera_basis = rigid_basis(view.pose.rotation_xyzw)?;
    let view_dir = {
        let to_origin = origin_m - eye;
        if to_origin.length_squared() > 1e-12 {
            to_origin.normalize()
        } else {
            -(camera_basis * DVec3::Z)
        }
    };

    let mut axes = Vec::new();
    let mut planes = Vec::new();
    let mut rings = Vec::new();

    match mode {
        GizmoMode3d::Translate | GizmoMode3d::Scale => {
            for axis in GizmoAxis3d::ALL {
                if !axes_mask[axis.index()] {
                    continue;
                }
                let dir = (basis * axis.unit()).normalize();
                if dir.dot(view_dir).abs() > END_ON_AXIS_COS {
                    continue;
                }
                let tip_m = origin_m + dir * radius_m;
                if let Some(tip_screen) = displayed.world_to_screen(tip_m)? {
                    axes.push(ProjectedAxisHandle3d {
                        axis,
                        origin_screen,
                        tip_screen,
                        world_dir: dir,
                    });
                }
            }
            if mode == GizmoMode3d::Translate {
                let lo = radius_m * 0.24;
                let hi = radius_m * 0.46;
                for plane in GizmoPlane3d::ALL {
                    let (a, b) = plane.tangent_axes();
                    if !axes_mask[a.index()] || !axes_mask[b.index()] {
                        continue;
                    }
                    let n = (basis * plane.normal_axis().unit()).normalize();
                    if n.dot(view_dir).abs() < 0.15 {
                        continue;
                    }
                    let ua = basis * a.unit();
                    let ub = basis * b.unit();
                    let world_corners = [
                        origin_m + ua * lo + ub * lo,
                        origin_m + ua * hi + ub * lo,
                        origin_m + ua * hi + ub * hi,
                        origin_m + ua * lo + ub * hi,
                    ];
                    let mut corners_screen = [DVec2::ZERO; 4];
                    let mut all_visible = true;
                    for (slot, wc) in corners_screen.iter_mut().zip(world_corners) {
                        if let Some(sc) = displayed.world_to_screen(wc)? {
                            *slot = sc;
                        } else {
                            all_visible = false;
                            break;
                        }
                    }
                    if all_visible {
                        planes.push(ProjectedPlaneHandle3d {
                            plane,
                            corners_screen,
                        });
                    }
                }
            }
        }
        GizmoMode3d::Rotate => {
            for axis in GizmoAxis3d::ALL {
                if !axes_mask[axis.index()] {
                    continue;
                }
                let world_axis = (basis * axis.unit()).normalize();
                let (t1, t2) = match axis {
                    GizmoAxis3d::X => (
                        (basis * DVec3::Y).normalize(),
                        (basis * DVec3::Z).normalize(),
                    ),
                    GizmoAxis3d::Y => (
                        (basis * DVec3::Z).normalize(),
                        (basis * DVec3::X).normalize(),
                    ),
                    GizmoAxis3d::Z => (
                        (basis * DVec3::X).normalize(),
                        (basis * DVec3::Y).normalize(),
                    ),
                };
                let mut segments_screen =
                    Vec::with_capacity(usize::try_from(RING_SEGMENTS).unwrap_or(48));
                let step = (2.0 * std::f64::consts::PI) / f64::from(RING_SEGMENTS);
                let mut prev = None;
                for i in 0..=RING_SEGMENTS {
                    let theta = f64::from(i) * step;
                    let pt_m =
                        origin_m + (t1 * libm::cos(theta) + t2 * libm::sin(theta)) * radius_m;
                    let curr = displayed.world_to_screen(pt_m)?;
                    if let (Some(a), Some(b)) = (prev, curr) {
                        segments_screen.push((a, b));
                    }
                    prev = curr;
                }
                if !segments_screen.is_empty() {
                    rings.push(ProjectedRingHandle3d {
                        axis,
                        segments_screen,
                        world_axis,
                    });
                }
            }
        }
    }

    let center_radius_pts =
        if allow_center && matches!(mode, GizmoMode3d::Translate | GizmoMode3d::Scale) {
            9.0
        } else {
            0.0
        };
    if center_radius_pts == 0.0 && axes.is_empty() && planes.is_empty() && rings.is_empty() {
        return Ok(None);
    }

    Ok(Some(GizmoVisual3d {
        mode,
        space,
        origin_m,
        origin_screen,
        radius_m,
        center_radius_pts,
        axes,
        planes,
        rings,
    }))
}

fn distance_to_segment_sq(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-12 {
        return p.distance_squared(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance_squared(a + ab * t)
}

fn point_in_quad(p: DVec2, corners: &[DVec2; 4]) -> bool {
    let mut pos = false;
    let mut neg = false;
    let mut area2 = 0.0;
    for i in 0..4 {
        let a = corners[i];
        let b = corners[(i + 1) % 4];
        area2 += a.x * b.y - b.x * a.y;
        let edge = b - a;
        let rel = p - a;
        let cross = edge.x * rel.y - edge.y * rel.x;
        if cross > 1e-9 {
            pos = true;
        } else if cross < -1e-9 {
            neg = true;
        }
        if pos && neg {
            return false;
        }
    }
    (pos || neg) && area2.is_finite() && area2.abs() > 1e-4
}

impl GizmoVisual3d {
    /// Deterministic screen-space handle hit-test in aperture points (`Center` -> `Plane` -> `Axis`).
    #[must_use]
    pub fn hit_test(&self, screen_pt: DVec2, tolerance_pts: f64) -> Option<GizmoHandle3d> {
        if !screen_pt.is_finite() {
            return None;
        }
        let tol = if tolerance_pts.is_finite() && tolerance_pts > 1.0 {
            tolerance_pts
        } else {
            8.0
        };
        if self.center_radius_pts > 0.0
            && matches!(self.mode, GizmoMode3d::Translate | GizmoMode3d::Scale)
            && screen_pt.distance_squared(self.origin_screen)
                <= self.center_radius_pts * self.center_radius_pts
        {
            return Some(GizmoHandle3d::Center);
        }
        for plane in &self.planes {
            if point_in_quad(screen_pt, &plane.corners_screen) {
                return Some(GizmoHandle3d::Plane(plane.plane));
            }
        }
        let tol_sq = tol * tol;
        let mut best: Option<(f64, GizmoAxis3d)> = None;
        match self.mode {
            GizmoMode3d::Translate | GizmoMode3d::Scale => {
                for axis in &self.axes {
                    // Exclude the center dead-zone so Center keeps clean priority.
                    let d_sq =
                        distance_to_segment_sq(screen_pt, axis.origin_screen, axis.tip_screen);
                    if d_sq <= tol_sq
                        && best.is_none_or(|(old_d, old_a)| {
                            d_sq < old_d || (d_sq == old_d && axis.axis < old_a)
                        })
                    {
                        best = Some((d_sq, axis.axis));
                    }
                }
            }
            GizmoMode3d::Rotate => {
                for ring in &self.rings {
                    for &(a, b) in &ring.segments_screen {
                        let d_sq = distance_to_segment_sq(screen_pt, a, b);
                        if d_sq <= tol_sq
                            && best.is_none_or(|(old_d, old_a)| {
                                d_sq < old_d || (d_sq == old_d && ring.axis < old_a)
                            })
                        {
                            best = Some((d_sq, ring.axis));
                        }
                    }
                }
            }
        }
        best.map(|(_, axis)| GizmoHandle3d::Axis(axis))
    }
}

/// How an entity's 3D position, rotation, and scale map onto reflected component fields.
#[derive(Debug, Clone, PartialEq)]
pub enum PositionBinding3d {
    /// One `FieldKind::Vec3` field `[x, y, z]`.
    Vec3 { component: String, field: String },
    /// Split `xy` (`Vec2`/`BoundedVec2`) + `z` (`Float`) fields (such as `engine.transform`).
    SplitXyZ {
        component: String,
        xy_field: String,
        z_field: String,
    },
}

/// How an entity's rotation maps onto reflected component fields.
#[derive(Debug, Clone, PartialEq)]
pub enum RotationBinding3d {
    /// Unit `[x, y, z, w]` `FieldKind::Quat` field.
    Quat { component: String, field: String },
    /// 2D Z-rotation fallback (`rotation_deg` in `[-360, 360]`) when no `Quat` field exists yet.
    YawZDeg2d {
        component: String,
        field: String,
        start_deg: f64,
    },
}

/// How an entity's 3D scale maps onto reflected component fields.
#[derive(Debug, Clone, PartialEq)]
pub enum ScaleBinding3d {
    /// One `FieldKind::Vec3` field `[sx, sy, sz]`.
    Vec3 { component: String, field: String },
    /// Split `scale_xy` (`Vec2`/`BoundedVec2`) + optional `scale_z` (`Float`) fields.
    SplitXyZ {
        component: String,
        xy_field: String,
        z_field: Option<String>,
    },
}

/// Frozen start transform and reflected field bindings for one entity participating in a 3D gizmo.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformTarget3d {
    pub entity: SceneEntityId,
    pub position_m: DVec3,
    pub rotation_xyzw: [f64; 4],
    pub scale: DVec3,
    pub pos_binding: Option<PositionBinding3d>,
    pub rot_binding: Option<RotationBinding3d>,
    pub scale_binding: Option<ScaleBinding3d>,
    pub scale_bounds: [(Option<f64>, Option<f64>); 3],
}

fn read_vec3(obj: &Value, key: &str, default: DVec3) -> DVec3 {
    obj.get(key)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 3)
        .and_then(|a| Some(DVec3::new(a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?)))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn read_vec2(obj: &Value, key: &str, default: DVec2) -> DVec2 {
    obj.get(key)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 2)
        .and_then(|a| Some(DVec2::new(a[0].as_f64()?, a[1].as_f64()?)))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn read_quat(obj: &Value, key: &str) -> [f64; 4] {
    obj.get(key)
        .and_then(Value::as_array)
        .filter(|a| a.len() == 4)
        .and_then(|a| {
            let q = [
                a[0].as_f64()?,
                a[1].as_f64()?,
                a[2].as_f64()?,
                a[3].as_f64()?,
            ];
            check_quat_f64_and_f32(q).ok().map(|()| q)
        })
        .unwrap_or([0.0, 0.0, 0.0, 1.0])
}

/// Reads the coordinate [`Space`] of `doc` via [`SceneDocument::space`], defaulting to
/// [`Space::TwoD`] if `doc` carries an unvalidated legacy conflict.
#[must_use]
pub fn document_space(doc: &SceneDocument) -> Space {
    doc.space().unwrap_or(Space::TwoD)
}

/// An object's resolved components and its place in 3D.
pub type ResolvedObject3d = (BTreeMap<String, Value>, TransformTarget3d);

/// Every object of `doc` that has a place in 3D, in ID order, for a frame that goes through them
/// more than once.
#[must_use]
pub fn resolved_objects_3d(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Vec<ResolvedObject3d> {
    let space = document_space(doc);
    doc.entities
        .iter()
        .filter_map(|(&id, rec)| {
            let components = rec.resolve_components_in(space, registry, prefabs).ok()?;
            let target = transform_target_3d(&components, registry, space, id)?;
            Some((components, target))
        })
        .collect()
}

/// Half the side of the square of ground the 3D view draws around the origin, in metres.
pub const GROUND_3D_HALF_M: f64 = 20.0;

/// Height of the ground the 3D view draws, and of the grid on it: `y` 0 in a 3D map. A 2D map
/// centres its objects at any height, so there the ground drops below each object over it and
/// cuts none. One further below it than [`GROUND_3D_HALF_M`] belongs to another part of the map
/// and leaves it where it is.
#[must_use]
pub fn reference_ground_m(space: Space, objects: &[ResolvedObject3d]) -> f64 {
    let mut ground_m: f64 = 0.0;
    if space == Space::ThreeD {
        return ground_m;
    }
    // The lowest and highest point of each object over the ground.
    let mut spans: Vec<[f64; 2]> = Vec::new();
    for (_, t) in objects {
        let Ok(basis) = rigid_basis(t.rotation_xyzw) else {
            continue;
        };
        // The box each object is drawn as.
        let half = t.scale.abs().clamp(DVec3::splat(0.15), DVec3::splat(500.0)) * 0.5;
        let reach = basis.abs() * half;
        let near = t.position_m.abs() - reach;
        if near.x < GROUND_3D_HALF_M && near.z < GROUND_3D_HALF_M {
            spans.push([t.position_m.y - reach.y, t.position_m.y + reach.y]);
        }
    }
    // From the highest top down: lowering the ground for one object can bring the next in reach.
    spans.sort_by(|a, b| b[1].total_cmp(&a[1]));
    for [low, high] in spans {
        if high < ground_m - GROUND_3D_HALF_M {
            break;
        }
        ground_m = ground_m.min(low);
    }
    ground_m
}

/// Computes the deterministic [`super::Camera3dFrameTarget`] framed around `selected` entities
/// (or all 3D-resolvable entities in `doc`, or [`super::Camera3dFrameTarget::DefaultPose`] when
/// empty), shared by Studio's `Home` / `ResetCameraView` and MCP `viewport.set_camera_3d`
/// `{"frame_selection": true}`.
#[must_use]
pub fn frame_camera_3d_target(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    selected: &[SceneEntityId],
) -> super::Camera3dFrameTarget {
    let space = document_space(doc);
    let mut ids = selected.to_vec();
    ids.sort_unstable();
    ids.dedup();
    let targets: Vec<TransformTarget3d> = ids
        .into_iter()
        .filter_map(|id| resolve_entity_transform_3d(doc, registry, prefabs, space, id))
        .collect();
    if !targets.is_empty() {
        let sum = targets
            .iter()
            .fold(DVec3::ZERO, |acc, t| acc + t.position_m);
        let count = f64::from(u32::try_from(targets.len()).unwrap_or(u32::MAX));
        let center = sum / count;
        let mut max_r: f64 = 1.5;
        for t in &targets {
            let d = (t.position_m - center).length() + t.scale.length() * 0.6;
            max_r = max_r.max(d);
        }
        return super::Camera3dFrameTarget::Sphere {
            center_m: center.to_array(),
            radius_m: max_r,
        };
    }
    let all: Vec<TransformTarget3d> = doc
        .entities
        .keys()
        .filter_map(|&id| resolve_entity_transform_3d(doc, registry, prefabs, space, id))
        .collect();
    if all.is_empty() {
        super::Camera3dFrameTarget::DefaultPose
    } else {
        let sum = all.iter().fold(DVec3::ZERO, |acc, t| acc + t.position_m);
        let count = f64::from(u32::try_from(all.len()).unwrap_or(u32::MAX));
        let center = sum / count;
        let mut max_r: f64 = 2.0;
        for t in &all {
            let d = (t.position_m - center).length() + 1.0;
            max_r = max_r.max(d);
        }
        super::Camera3dFrameTarget::Sphere {
            center_m: center.to_array(),
            radius_m: max_r,
        }
    }
}

/// Resolves `entity`'s 3D transform and writable reflected component bindings from `doc`.
///
/// Prefers explicit 3D `Vec3`/`Quat` fields on `engine.transform` or any registered component in
/// `space`, falling back cleanly to `engine.transform`'s split `(xy, z)` / `scale_xy` / `rotation_deg`
/// so both 3D scenes and mixed 2.5D/custom-component scenes work through the shared command bus.
#[must_use]
pub fn resolve_entity_transform_3d(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    space: Space,
    entity: SceneEntityId,
) -> Option<TransformTarget3d> {
    let resolved = doc
        .entities
        .get(&entity)?
        .resolve_components_in(space, registry, prefabs)
        .ok()?;
    transform_target_3d(&resolved, registry, space, entity)
}

/// [`resolve_entity_transform_3d`] for a caller that already holds the entity's resolved
/// components, such as one that draws each entity every frame.
#[must_use]
pub fn transform_target_3d(
    resolved: &BTreeMap<String, Value>,
    registry: &ComponentRegistry,
    space: Space,
    entity: SceneEntityId,
) -> Option<TransformTarget3d> {
    let mut position_m = DVec3::ZERO;
    let mut rotation_xyzw = [0.0, 0.0, 0.0, 1.0];
    let mut scale = DVec3::ONE;
    let mut pos_binding = None;
    let mut rot_binding = None;
    let mut scale_binding = None;
    let mut scale_bounds = [(None, None); 3];

    // 1. Check `engine.transform` first if present.
    if let (Some(tf_val), Some(tf_desc)) = (
        resolved.get("engine.transform"),
        registry.get("engine.transform"),
    ) {
        let has_field = |name: &str| tf_desc.effective_field(space, name).is_some();
        if has_field("xy") && has_field("z") {
            let xy = read_vec2(tf_val, "xy", DVec2::ZERO);
            let z = tf_val
                .get("z")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            position_m = DVec3::new(xy.x, xy.y, z);
            pos_binding = Some(PositionBinding3d::SplitXyZ {
                component: "engine.transform".to_owned(),
                xy_field: "xy".to_owned(),
                z_field: "z".to_owned(),
            });
        }
        if let Some((_, FieldKind::Quat)) = tf_desc.effective_field(space, "rotation_xyzw") {
            rotation_xyzw = read_quat(tf_val, "rotation_xyzw");
            rot_binding = Some(RotationBinding3d::Quat {
                component: "engine.transform".to_owned(),
                field: "rotation_xyzw".to_owned(),
            });
        }
        if let Some((_, xy_kind)) = tf_desc.effective_field(space, "scale_xy") {
            let sxy = read_vec2(tf_val, "scale_xy", DVec2::ONE);
            let xy_b = field_kind_bounds(xy_kind);
            scale_bounds[0] = xy_b;
            scale_bounds[1] = xy_b;
            let z_eff = tf_desc.effective_field(space, "scale_z");
            let has_sz = z_eff.is_some();
            if let Some((_, z_kind)) = z_eff {
                scale_bounds[2] = field_kind_bounds(z_kind);
            }
            let sz = if has_sz {
                tf_val
                    .get("scale_z")
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0)
            } else {
                1.0
            };
            scale = DVec3::new(sxy.x, sxy.y, sz);
            scale_binding = Some(ScaleBinding3d::SplitXyZ {
                component: "engine.transform".to_owned(),
                xy_field: "scale_xy".to_owned(),
                z_field: has_sz.then(|| "scale_z".to_owned()),
            });
        }
    }

    // 2. Scan registered components in deterministic `BTreeMap` ID order for `Vec3`/`Quat` fields
    // (covering 3D transform components and game-registered `FieldKind::Quat` / `FieldKind::Vec3`).
    for (comp_id, comp_val) in resolved {
        let Some(desc) = registry.get(comp_id) else {
            continue;
        };
        if !desc.spaces.allows(space) {
            continue;
        }
        for field in desc.fields {
            let Some((spec, kind)) = desc.effective_field(space, field.name) else {
                continue;
            };
            if !matches!(spec.edit, crate::registry::EditPolicy::Editable) {
                continue;
            }
            match kind {
                FieldKind::Quat if rot_binding.is_none() => {
                    let lname = field.name.to_ascii_lowercase();
                    if matches!(
                        lname.as_str(),
                        "rotation" | "rotation_xyzw" | "orientation" | "orientation_xyzw" | "quat"
                    ) {
                        rotation_xyzw = read_quat(comp_val, field.name);
                        rot_binding = Some(RotationBinding3d::Quat {
                            component: comp_id.clone(),
                            field: field.name.to_owned(),
                        });
                    }
                }
                FieldKind::Vec3 { .. } => {
                    let lname = field.name.to_ascii_lowercase();
                    if matches!(
                        lname.as_str(),
                        "position" | "position_m" | "translation" | "translation_m" | "origin"
                    ) && !matches!(pos_binding, Some(PositionBinding3d::Vec3 { .. }))
                    {
                        position_m = read_vec3(comp_val, field.name, position_m);
                        pos_binding = Some(PositionBinding3d::Vec3 {
                            component: comp_id.clone(),
                            field: field.name.to_owned(),
                        });
                    } else if matches!(lname.as_str(), "scale" | "scale_xyz")
                        && !matches!(scale_binding, Some(ScaleBinding3d::Vec3 { .. }))
                    {
                        scale = read_vec3(comp_val, field.name, DVec3::ONE);
                        scale_bounds = [field_kind_bounds(kind); 3];
                        scale_binding = Some(ScaleBinding3d::Vec3 {
                            component: comp_id.clone(),
                            field: field.name.to_owned(),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Fallback to 2D `engine.transform.rotation_deg` for Z-axis rotation if no `Quat` field is
    // present on the entity.
    if rot_binding.is_none()
        && let (Some(tf_val), Some(tf_desc)) = (
            resolved.get("engine.transform"),
            registry.get("engine.transform"),
        )
        && tf_desc.effective_field(space, "rotation_deg").is_some()
    {
        let deg = tf_val
            .get("rotation_deg")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(0.0);
        let half = deg.to_radians() * 0.5;
        rotation_xyzw = [0.0, 0.0, libm::sin(half), libm::cos(half)];
        rot_binding = Some(RotationBinding3d::YawZDeg2d {
            component: "engine.transform".to_owned(),
            field: "rotation_deg".to_owned(),
            start_deg: deg,
        });
    }

    if pos_binding.is_none() && rot_binding.is_none() && scale_binding.is_none() {
        return None;
    }

    Some(TransformTarget3d {
        entity,
        position_m,
        rotation_xyzw,
        scale,
        pos_binding,
        rot_binding,
        scale_binding,
        scale_bounds,
    })
}

/// Live status-line & inspection readout for an active 3D gizmo drag frame.
#[derive(Debug, Clone, PartialEq)]
pub struct GizmoReadout3d {
    pub mode: GizmoMode3d,
    pub handle: GizmoHandle3d,
    pub space: GizmoSpace,
    pub start_position_m: [f64; 3],
    pub current_position_m: [f64; 3],
    pub delta_position_m: [f64; 3],
    pub delta_angle_deg: f64,
    pub euler_yxz_deg: [f64; 3],
    pub scale_factor: [f64; 3],
    pub current_scale: [f64; 3],
}

/// Planned edits and readout for one 3D gizmo drag frame.
#[derive(Debug, Clone)]
pub struct GizmoFramePlan3d {
    pub edits: Vec<SceneEdit>,
    pub readout: GizmoReadout3d,
}

#[derive(Debug, Clone)]
enum DragAnchor3d {
    Axis {
        world_axis: DVec3,
        start_s: f64,
        ref_radius_m: f64,
    },
    Plane {
        plane_normal: DVec3,
        axis_u: Option<DVec3>,
        axis_v: Option<DVec3>,
        start_hit: DVec3,
    },
    RotateRing {
        axis: GizmoAxis3d,
        world_axis: DVec3,
        ring_plane_normal: DVec3,
        edge_on_tangent: Option<DVec3>,
        start_vec: Option<DVec3>,
        start_screen: DVec2,
    },
    UniformScale {
        start_screen: DVec2,
    },
}

#[derive(Debug, Clone, Default)]
struct LastEmitted3d {
    pos: Option<DVec3>,
    quat: Option<[f64; 4]>,
    deg_2d: Option<f64>,
    scale: Option<DVec3>,
}

/// Frozen drag-start state for a 3D translate, rotate, or scale gesture (`#4565` B1).
#[derive(Debug, Clone)]
pub struct GizmoDrag3d {
    pub mode: GizmoMode3d,
    pub handle: GizmoHandle3d,
    pub space: GizmoSpace,
    pub primary: SceneEntityId,
    pub pivot_m: DVec3,
    pub basis: DMat3,
    pub targets: Vec<TransformTarget3d>,
    pub euler_drafts: BTreeMap<SceneEntityId, EulerDraft>,
    last_emitted: BTreeMap<SceneEntityId, LastEmitted3d>,
    anchor: DragAnchor3d,
}

impl GizmoDrag3d {
    /// Freezes a 3D gizmo gesture at `start_screen` over `targets` (sorted deduplicated by
    /// ascending `SceneEntityId`). Returns `Ok(None)` when the start ray cannot engage `handle`.
    pub fn begin(
        view: &View3d,
        mode: GizmoMode3d,
        handle: GizmoHandle3d,
        space: GizmoSpace,
        primary: SceneEntityId,
        mut targets: Vec<TransformTarget3d>,
        start_screen: DVec2,
    ) -> Result<Option<Self>, ViewError> {
        if targets.is_empty() {
            return Ok(None);
        }
        targets.sort_by_key(|t| t.entity);
        targets.dedup_by_key(|t| t.entity);

        let (axes_mask, allow_center) = writable_handles_for_targets(mode, &targets);
        let handle_writable = match handle {
            GizmoHandle3d::Axis(a) => axes_mask[a.index()],
            GizmoHandle3d::Plane(p) => {
                let (u, v) = p.tangent_axes();
                axes_mask[u.index()] && axes_mask[v.index()]
            }
            GizmoHandle3d::Center => allow_center,
        };
        if !handle_writable {
            return Ok(None);
        }

        let primary_target = targets
            .iter()
            .find(|t| t.entity == primary)
            .unwrap_or(&targets[0])
            .clone();
        let pivot_m = if targets.len() == 1 {
            primary_target.position_m
        } else {
            let sum = targets
                .iter()
                .fold(DVec3::ZERO, |acc, t| acc + t.position_m);
            let count = f64::from(u32::try_from(targets.len()).unwrap_or(u32::MAX));
            sum / count
        };
        let basis = gizmo_basis(mode, space, primary_target.rotation_xyzw)?;
        let displayed = view.displayed()?;
        let Some(start_ray) = displayed.screen_to_ray(start_screen)? else {
            return Ok(None);
        };
        let Some(mpp) = metres_per_point_at(view, pivot_m)? else {
            return Ok(None);
        };
        let ref_radius_m = (mpp * 72.0).max(1e-3);
        let cam_basis = rigid_basis(view.pose.rotation_xyzw)?;
        let cam_forward = -(cam_basis * DVec3::Z);
        let cam_right = (cam_basis * DVec3::X).normalize();

        let anchor = match (mode, handle) {
            (GizmoMode3d::Translate, GizmoHandle3d::Axis(a)) => {
                let world_axis = (basis * a.unit()).normalize();
                let Some(start_s) = start_ray.axis_parameter(pivot_m, world_axis)? else {
                    return Ok(None);
                };
                DragAnchor3d::Axis {
                    world_axis,
                    start_s,
                    ref_radius_m,
                }
            }
            (GizmoMode3d::Translate, GizmoHandle3d::Plane(p)) => {
                let plane_normal = (basis * p.normal_axis().unit()).normalize();
                let (a_u, a_v) = p.tangent_axes();
                let Some(start_hit) = start_ray.plane_hit(pivot_m, plane_normal)? else {
                    return Ok(None);
                };
                DragAnchor3d::Plane {
                    plane_normal,
                    axis_u: Some((basis * a_u.unit()).normalize()),
                    axis_v: Some((basis * a_v.unit()).normalize()),
                    start_hit,
                }
            }
            (GizmoMode3d::Translate, GizmoHandle3d::Center) => {
                let Some(start_hit) = start_ray.plane_hit(pivot_m, cam_forward)? else {
                    return Ok(None);
                };
                DragAnchor3d::Plane {
                    plane_normal: cam_forward,
                    axis_u: None,
                    axis_v: None,
                    start_hit,
                }
            }
            (GizmoMode3d::Rotate, GizmoHandle3d::Axis(a)) => {
                let world_axis = (basis * a.unit()).normalize();
                let grazing = world_axis.dot(start_ray.direction()).abs() <= 0.15;
                if !grazing
                    && let Some(hit) = start_ray.plane_hit(pivot_m, world_axis)?
                    && (hit - pivot_m).length_squared() > 1e-12
                {
                    DragAnchor3d::RotateRing {
                        axis: a,
                        world_axis,
                        ring_plane_normal: world_axis,
                        edge_on_tangent: None,
                        start_vec: Some((hit - pivot_m).normalize()),
                        start_screen,
                    }
                } else {
                    let screen_tangent = {
                        // Determine whether the initial press hit the camera-facing near arc
                        // (`(hit - pivot_m) · cam_forward <= 0`) or the far arc (`> 0`) so both
                        // arcs rotate continuously with the plane-hit branch across `0.15`
                        // (`#5470` Item 3, `#5486` Item 5).
                        let is_far = if let Some(hit) = start_ray.plane_hit(pivot_m, world_axis)? {
                            (hit - pivot_m).dot(cam_forward) > 0.0
                        } else {
                            let radial_far = cam_forward - world_axis * cam_forward.dot(world_axis);
                            if radial_far.length_squared() > 1e-12 {
                                let r_vec = radial_far.normalize() * ref_radius_m.max(0.25);
                                match (
                                    displayed.world_to_screen(pivot_m - r_vec),
                                    displayed.world_to_screen(pivot_m + r_vec),
                                ) {
                                    (Ok(Some(ns)), Ok(Some(fs)))
                                        if (fs - ns).length_squared() > 1e-6 =>
                                    {
                                        (start_screen - fs).length_squared()
                                            < (start_screen - ns).length_squared()
                                    }
                                    _ => false,
                                }
                            } else {
                                false
                            }
                        };
                        let cross = if is_far {
                            world_axis.cross(cam_forward)
                        } else {
                            cam_forward.cross(world_axis)
                        };
                        if cross.length_squared() > 1e-12 {
                            cross.normalize()
                        } else {
                            cam_right
                        }
                    };
                    DragAnchor3d::RotateRing {
                        axis: a,
                        world_axis,
                        ring_plane_normal: world_axis,
                        edge_on_tangent: Some(screen_tangent),
                        start_vec: None,
                        start_screen,
                    }
                }
            }
            (GizmoMode3d::Scale, GizmoHandle3d::Axis(a)) => {
                let world_axis = (basis * a.unit()).normalize();
                let Some(start_s) = start_ray.axis_parameter(pivot_m, world_axis)? else {
                    return Ok(None);
                };
                DragAnchor3d::Axis {
                    world_axis,
                    start_s,
                    ref_radius_m,
                }
            }
            (GizmoMode3d::Scale, GizmoHandle3d::Center) => {
                DragAnchor3d::UniformScale { start_screen }
            }
            _ => return Ok(None),
        };

        let mut euler_drafts = BTreeMap::new();
        for t in &targets {
            if let Ok(draft) = EulerDraft::read(t.rotation_xyzw) {
                euler_drafts.insert(t.entity, draft);
            }
        }

        Ok(Some(Self {
            mode,
            handle,
            space,
            primary: primary_target.entity,
            pivot_m,
            basis,
            targets,
            euler_drafts,
            last_emitted: BTreeMap::new(),
            anchor,
        }))
    }

    /// Evaluates the absolute [`GizmoFramePlan3d`] for `screen` against the frozen drag-start
    /// state. Returns `Ok(None)` when the current pointer ray cannot intersect the active handle
    /// (so callers hold the last valid frame cleanly without committing bad values).
    pub fn evaluate(
        &mut self,
        view: &View3d,
        screen: DVec2,
        snap: GizmoSnap3d,
    ) -> Result<Option<GizmoFramePlan3d>, ViewError> {
        let displayed = view.displayed()?;
        let primary_start = self
            .targets
            .iter()
            .find(|t| t.entity == self.primary)
            .unwrap_or(&self.targets[0])
            .clone();

        let mut delta_pos = DVec3::ZERO;
        let mut delta_angle_deg = 0.0;
        let mut rot_delta_world = DQuat::IDENTITY;
        let mut rotate_axis_opt: Option<GizmoAxis3d> = None;
        let mut scale_factor = DVec3::ONE;

        match &self.anchor {
            DragAnchor3d::Axis {
                world_axis,
                start_s,
                ref_radius_m,
            } => {
                let Some(ray) = displayed.screen_to_ray(screen)? else {
                    return Ok(None);
                };
                let Some(curr_s) = ray.axis_parameter(self.pivot_m, *world_axis)? else {
                    return Ok(None);
                };
                let raw_delta = curr_s - *start_s;
                match self.mode {
                    GizmoMode3d::Translate => {
                        let snapped = snap_value(raw_delta, snap.translate_step_m);
                        delta_pos = *world_axis * snapped;
                    }
                    GizmoMode3d::Scale => {
                        let GizmoHandle3d::Axis(axis) = self.handle else {
                            return Ok(None);
                        };
                        let raw_ratio = 1.0 + raw_delta / ref_radius_m.max(1e-6);
                        let ratio = snap_value(raw_ratio, snap.scale_step).max(SCALE_MIN);
                        let mut f = [1.0; 3];
                        f[axis.index()] = ratio;
                        scale_factor = DVec3::from_array(f);
                    }
                    GizmoMode3d::Rotate => return Ok(None),
                }
            }
            DragAnchor3d::Plane {
                plane_normal,
                axis_u,
                axis_v,
                start_hit,
            } => {
                let Some(ray) = displayed.screen_to_ray(screen)? else {
                    return Ok(None);
                };
                let Some(hit) = ray.plane_hit(self.pivot_m, *plane_normal)? else {
                    return Ok(None);
                };
                let raw = hit - *start_hit;
                delta_pos = if let (Some(u), Some(v)) = (axis_u, axis_v) {
                    let du = snap_value(raw.dot(*u), snap.translate_step_m);
                    let dv = snap_value(raw.dot(*v), snap.translate_step_m);
                    *u * du + *v * dv
                } else if snap.translate_step_m.is_some() {
                    DVec3::new(
                        snap_value(raw.x, snap.translate_step_m),
                        snap_value(raw.y, snap.translate_step_m),
                        snap_value(raw.z, snap.translate_step_m),
                    )
                } else {
                    raw
                };
            }
            DragAnchor3d::RotateRing {
                axis,
                world_axis,
                ring_plane_normal,
                edge_on_tangent,
                start_vec,
                start_screen,
            } => {
                rotate_axis_opt = Some(*axis);
                let raw_deg = if let Some(sv) = start_vec {
                    let Some(ray) = displayed.screen_to_ray(screen)? else {
                        return Ok(None);
                    };
                    let Some(hit) = ray.plane_hit(self.pivot_m, *ring_plane_normal)? else {
                        return Ok(None);
                    };
                    let rel = hit - self.pivot_m;
                    if rel.length_squared() <= 1e-12 {
                        return Ok(None);
                    }
                    let cv = rel.normalize();
                    let sin_t = sv.cross(cv).dot(*world_axis);
                    let cos_t = sv.dot(cv);
                    libm::atan2(sin_t, cos_t).to_degrees()
                } else {
                    if !screen.is_finite() {
                        return Ok(None);
                    }
                    let cam_basis = rigid_basis(view.pose.rotation_xyzw)?;
                    let cam_right = (cam_basis * DVec3::X).normalize();
                    let cam_up = (cam_basis * DVec3::Y).normalize();
                    let dir = edge_on_tangent
                        .map(|t| DVec2::new(t.dot(cam_right), -t.dot(cam_up)))
                        .filter(|v| v.length_squared() > 1e-12)
                        .map(DVec2::normalize)
                        .unwrap_or_else(|| DVec2::new(1.0, -1.0).normalize());
                    let delta_pts = (screen - *start_screen).dot(dir);
                    if !delta_pts.is_finite() {
                        return Ok(None);
                    }
                    delta_pts * 0.75
                };
                delta_angle_deg = snap_value(raw_deg, snap.rotate_step_deg);
                let half_rad = delta_angle_deg.to_radians() * 0.5;
                let s = libm::sin(half_rad);
                let c = libm::cos(half_rad);
                let u = world_axis.normalize();
                rot_delta_world = DQuat::from_xyzw(u.x * s, u.y * s, u.z * s, c);
            }
            DragAnchor3d::UniformScale { start_screen } => {
                if !screen.is_finite() {
                    return Ok(None);
                }
                let delta_pts = (screen.x - start_screen.x) - (screen.y - start_screen.y);
                let raw_ratio = 1.0 + delta_pts / 120.0;
                let ratio = snap_value(raw_ratio, snap.scale_step).max(SCALE_MIN);
                scale_factor = DVec3::splat(ratio);
            }
        }

        let mut edits = Vec::new();
        let mut primary_pos_out = primary_start.position_m;
        let mut primary_euler_out =
            euler_yxz_deg_from_quat(primary_start.rotation_xyzw, None).unwrap_or([0.0; 3]);
        let mut primary_scale_out = primary_start.scale;

        let multi = self.targets.len() > 1;
        for target in &self.targets {
            let mut next_pos = target.position_m;
            let mut next_quat = target.rotation_xyzw;
            let mut next_deg_2d = None;

            match self.mode {
                GizmoMode3d::Translate => {
                    next_pos = target.position_m + delta_pos;
                }
                GizmoMode3d::Rotate => {
                    if multi {
                        next_pos =
                            self.pivot_m + rot_delta_world * (target.position_m - self.pivot_m);
                    }
                    match &target.rot_binding {
                        Some(RotationBinding3d::Quat { .. }) => {
                            let start_q = DQuat::from_array(target.rotation_xyzw).normalize();
                            let composed = (rot_delta_world * start_q).normalize();
                            let aligned =
                                align_hemisphere(composed.to_array(), target.rotation_xyzw);
                            let mut narrowed = [0.0; 4];
                            for (slot, comp) in narrowed.iter_mut().zip(aligned) {
                                let f = f32_of(comp).ok_or_else(|| {
                                    view_error(
                                        "f32_overflow",
                                        "rotation_xyzw",
                                        "finite f32 quaternion component",
                                        comp.to_string(),
                                        "Keep quaternion components finite.",
                                    )
                                })?;
                                *slot = f64::from(f);
                            }
                            check_unit_quat(narrowed).map_err(|e| {
                                view_error(
                                    e.code(),
                                    e.field(),
                                    &format!("squared length 1 ± {QUAT_UNIT_TOLERANCE}"),
                                    e.to_string(),
                                    e.fix_hint(),
                                )
                            })?;
                            next_quat = narrowed;
                            if let Some(draft) = self.euler_drafts.get_mut(&target.entity) {
                                let _ = draft.follow(next_quat);
                                if target.entity == self.primary {
                                    primary_euler_out = draft.angles();
                                }
                            } else if target.entity == self.primary
                                && let Ok(a) = euler_yxz_deg_from_quat(next_quat, None)
                            {
                                primary_euler_out = a;
                            }
                        }
                        Some(RotationBinding3d::YawZDeg2d { start_deg, .. })
                            if rotate_axis_opt == Some(GizmoAxis3d::Z) =>
                        {
                            let mut wrapped = (*start_deg + delta_angle_deg) % 360.0;
                            if wrapped > 360.0 {
                                wrapped -= 360.0;
                            } else if wrapped < -360.0 {
                                wrapped += 360.0;
                            }
                            let rounded =
                                checked_f32_as_f64("rotation_deg", wrapped, -360.0, 360.0)?;
                            next_deg_2d = Some(rounded);
                            if target.entity == self.primary {
                                primary_euler_out = [0.0, 0.0, rounded];
                            }
                        }
                        _ => {}
                    }
                }
                GizmoMode3d::Scale => {
                    if multi {
                        let local_off = self.basis.transpose() * (target.position_m - self.pivot_m);
                        next_pos = self.pivot_m + self.basis * (local_off * scale_factor);
                    }
                }
            }

            let prev = self.last_emitted.entry(target.entity).or_default();

            // Emit position edits whenever position changed from the last emitted (or start) value.
            let prev_pos = prev.pos.unwrap_or(target.position_m);
            if next_pos != prev_pos
                && let Some(pos_bind) = &target.pos_binding
            {
                let rx = checked_f32_as_f64("position_m[0]", next_pos.x, POS_MIN_M, POS_MAX_M)?;
                let ry = checked_f32_as_f64("position_m[1]", next_pos.y, POS_MIN_M, POS_MAX_M)?;
                let rz = checked_f32_as_f64("position_m[2]", next_pos.z, POS_MIN_M, POS_MAX_M)?;
                let rounded_pos = DVec3::new(rx, ry, rz);
                if target.entity == self.primary {
                    primary_pos_out = rounded_pos;
                }
                if rounded_pos != prev_pos {
                    match pos_bind {
                        PositionBinding3d::Vec3 { component, field } => {
                            edits.push(SceneEdit::Set {
                                entity: target.entity,
                                component: component.clone(),
                                field: field.clone(),
                                value: json!([rx, ry, rz]),
                            });
                        }
                        PositionBinding3d::SplitXyZ {
                            component,
                            xy_field,
                            z_field,
                        } => {
                            if rx != prev_pos.x || ry != prev_pos.y {
                                edits.push(SceneEdit::Set {
                                    entity: target.entity,
                                    component: component.clone(),
                                    field: xy_field.clone(),
                                    value: json!([rx, ry]),
                                });
                            }
                            if rz != prev_pos.z {
                                edits.push(SceneEdit::Set {
                                    entity: target.entity,
                                    component: component.clone(),
                                    field: z_field.clone(),
                                    value: json!(rz),
                                });
                            }
                        }
                    }
                    prev.pos = Some(rounded_pos);
                }
            } else if target.entity == self.primary {
                primary_pos_out = prev_pos;
            }

            // Emit rotation edits whenever rotation changed from the last emitted (or start) value.
            if self.mode == GizmoMode3d::Rotate {
                match (&target.rot_binding, next_deg_2d) {
                    (Some(RotationBinding3d::Quat { component, field }), _) => {
                        let prev_quat = prev.quat.unwrap_or(target.rotation_xyzw);
                        if next_quat != prev_quat {
                            edits.push(SceneEdit::Set {
                                entity: target.entity,
                                component: component.clone(),
                                field: field.clone(),
                                value: json!(next_quat),
                            });
                            prev.quat = Some(next_quat);
                        }
                    }
                    (
                        Some(RotationBinding3d::YawZDeg2d {
                            component,
                            field,
                            start_deg,
                        }),
                        Some(d),
                    ) => {
                        let prev_deg = prev.deg_2d.unwrap_or(*start_deg);
                        if d != prev_deg {
                            edits.push(SceneEdit::Set {
                                entity: target.entity,
                                component: component.clone(),
                                field: field.clone(),
                                value: json!(d),
                            });
                            prev.deg_2d = Some(d);
                        }
                    }
                    _ => {}
                }
            }

            // Emit scale edits whenever scale changed from the last emitted (or start) value,
            // validating and clamping only changed & writable axes while preserving negative
            // signs on mirrored entities (`#5470` Items 7 & 12).
            let prev_scale = prev.scale.unwrap_or(target.scale);
            if self.mode == GizmoMode3d::Scale
                && let Some(scale_bind) = &target.scale_binding
            {
                let active_axes = match self.handle {
                    GizmoHandle3d::Axis(a) => {
                        let mut mask = [false; 3];
                        mask[a.index()] = true;
                        mask
                    }
                    GizmoHandle3d::Center => [true, true, true],
                    GizmoHandle3d::Plane(_) => [false, false, false],
                };
                let writable_axes = match scale_bind {
                    ScaleBinding3d::Vec3 { .. }
                    | ScaleBinding3d::SplitXyZ {
                        z_field: Some(_), ..
                    } => [true, true, true],
                    ScaleBinding3d::SplitXyZ { z_field: None, .. } => [true, true, false],
                };
                let round_scale_axis = |path: &'static str,
                                        start_v: f64,
                                        factor: f64,
                                        (field_min, field_max): (Option<f64>, Option<f64>)|
                 -> Result<f64, ViewError> {
                    if !start_v.is_finite() || !factor.is_finite() {
                        return Err(view_error(
                            "non_finite",
                            path,
                            "finite scale",
                            format!("{start_v} * {factor}"),
                            "Keep scale values finite.",
                        ));
                    }
                    // Identity `×1.00` leaves the exact authored `f64` untouched (`#5486` Item 3).
                    if (factor - 1.0).abs() == 0.0 {
                        return Ok(start_v);
                    }
                    let raw_signed = start_v * factor;
                    if !raw_signed.is_finite() {
                        return Err(view_error(
                            "non_finite",
                            path,
                            "finite scale",
                            raw_signed.to_string(),
                            "Keep scale values finite.",
                        ));
                    }
                    let mut clamped = raw_signed;
                    if let (Some(lo), Some(hi)) = (field_min, field_max) {
                        if lo <= hi {
                            clamped = clamped.clamp(lo, hi);
                        }
                    } else {
                        if let Some(lo) = field_min {
                            clamped = clamped.max(lo);
                        }
                        if let Some(hi) = field_max {
                            clamped = clamped.min(hi);
                        }
                    }
                    let mut f = f32_of(clamped).ok_or_else(|| {
                        view_error(
                            "f32_overflow",
                            path,
                            "a finite f32 scale",
                            clamped.to_string(),
                            "Reduce the scale magnitude to fit f32.",
                        )
                    })?;
                    // `0.001_f32 as f64` rounds slightly below `0.001_f64` in binary32; step into
                    // the bound field's own `[field_min, field_max]` (`#5486` Item 2).
                    if let Some(lo) = field_min
                        && f64::from(f) < lo
                    {
                        let up = f.next_up();
                        if field_max.is_none_or(|hi| f64::from(up) <= hi) {
                            f = up;
                        }
                    }
                    if let Some(hi) = field_max
                        && f64::from(f) > hi
                    {
                        let down = f.next_down();
                        if field_min.is_none_or(|lo| f64::from(down) >= lo) {
                            f = down;
                        }
                    }
                    Ok(f64::from(f))
                };
                let axis_paths = ["scale[0]", "scale[1]", "scale[2]"];
                let mut coords = prev_scale.to_array();
                for i in 0..3 {
                    if active_axes[i] && writable_axes[i] {
                        coords[i] = round_scale_axis(
                            axis_paths[i],
                            target.scale[i],
                            scale_factor[i],
                            target.scale_bounds[i],
                        )?;
                    }
                }
                let rounded_scale = DVec3::from_array(coords);
                if target.entity == self.primary {
                    primary_scale_out = rounded_scale;
                }
                if rounded_scale != prev_scale {
                    match scale_bind {
                        ScaleBinding3d::Vec3 { component, field } => {
                            edits.push(SceneEdit::Set {
                                entity: target.entity,
                                component: component.clone(),
                                field: field.clone(),
                                value: json!([rounded_scale.x, rounded_scale.y, rounded_scale.z]),
                            });
                        }
                        ScaleBinding3d::SplitXyZ {
                            component,
                            xy_field,
                            z_field,
                        } => {
                            if rounded_scale.x != prev_scale.x || rounded_scale.y != prev_scale.y {
                                edits.push(SceneEdit::Set {
                                    entity: target.entity,
                                    component: component.clone(),
                                    field: xy_field.clone(),
                                    value: json!([rounded_scale.x, rounded_scale.y]),
                                });
                            }
                            if let Some(zf) = z_field
                                && rounded_scale.z != prev_scale.z
                            {
                                edits.push(SceneEdit::Set {
                                    entity: target.entity,
                                    component: component.clone(),
                                    field: zf.clone(),
                                    value: json!(rounded_scale.z),
                                });
                            }
                        }
                    }
                    prev.scale = Some(rounded_scale);
                }
            } else if target.entity == self.primary {
                primary_scale_out = prev_scale;
            }
        }

        let primary_writable_scale = match &primary_start.scale_binding {
            Some(
                ScaleBinding3d::Vec3 { .. }
                | ScaleBinding3d::SplitXyZ {
                    z_field: Some(_), ..
                },
            ) => [true, true, true],
            Some(ScaleBinding3d::SplitXyZ { z_field: None, .. }) => [true, true, false],
            None => [false, false, false],
        };
        let readout_scale_factor = if self.mode == GizmoMode3d::Scale {
            let mut out = [1.0; 3];
            for i in 0..3 {
                let axis_active = match self.handle {
                    GizmoHandle3d::Axis(a) => a.index() == i,
                    GizmoHandle3d::Center => true,
                    GizmoHandle3d::Plane(_) => false,
                };
                if axis_active {
                    if primary_writable_scale[i] && primary_start.scale[i].abs() > 1e-12 {
                        out[i] = (primary_scale_out[i] / primary_start.scale[i]).abs();
                    } else if multi && primary_start.pos_binding.is_some() {
                        out[i] = scale_factor[i];
                    }
                }
            }
            out
        } else {
            [1.0, 1.0, 1.0]
        };

        let actual_delta = primary_pos_out - primary_start.position_m;
        Ok(Some(GizmoFramePlan3d {
            edits,
            readout: GizmoReadout3d {
                mode: self.mode,
                handle: self.handle,
                space: self.space,
                start_position_m: primary_start.position_m.to_array(),
                current_position_m: primary_pos_out.to_array(),
                delta_position_m: actual_delta.to_array(),
                delta_angle_deg,
                euler_yxz_deg: primary_euler_out,
                scale_factor: readout_scale_factor,
                current_scale: primary_scale_out.to_array(),
            },
        }))
    }
}
