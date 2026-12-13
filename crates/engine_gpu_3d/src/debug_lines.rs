//! Camera-relative `f64` 3D debug line, wireframe, skeleton, and gizmo renderer for `engine_gpu_3d`.
//!
//! Renders both depth-tested world wireframes (occluded by solid 3D scene depth) and X-ray
//! overlay gizmos (always visible on top of meshes) inside the shared Forward+ HDR pass
//! (automatically supporting MSAA 4×/1×, WebGPU, WebGL2, Vulkan, and GL).

use bytemuck::{Pod, Zeroable};
use engine_gpu::{VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode};
use glam::Mat4;
use serde::{Deserialize, Serialize};

use crate::camera3d::Camera3d;
use crate::skinning::{JointTransform3d, Skeleton3d};

/// Maximum debug line segments uploaded per frame (`4,096` segments = `8,192` vertices = `256 KiB`).
pub const MAX_DEBUG_LINE_SEGMENTS: u32 = 4096;

/// One camera-relative `f64` 3D line segment rendered by [`crate::Renderer3d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebugLine3d {
    /// Double-precision world-space start endpoint (translated camera-relative in `f64`).
    pub start_world: [f64; 3],
    /// Double-precision world-space end endpoint (translated camera-relative in `f64`).
    pub end_world: [f64; 3],
    /// Linear RGBA color (`a < 1.0` alpha-blends cleanly over the HDR scene).
    pub color: [f32; 4],
}

impl DebugLine3d {
    /// Constructs a new 3D debug line segment.
    #[must_use]
    pub const fn new(start_world: [f64; 3], end_world: [f64; 3], color: [f32; 4]) -> Self {
        Self {
            start_world,
            end_world,
            color,
        }
    }
}

/// GPU vertex record for 3D debug lines (`32` bytes, `PrimitiveTopology::LineList`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DebugLineVertex3d {
    /// Camera-relative `f32` world-space position (`@location(0)`).
    pub position: [f32; 3],
    /// Explicit 16-byte alignment padding.
    pub _pad0: f32,
    /// Linear RGBA vertex color (`@location(1)`).
    pub color: [f32; 4],
}

impl DebugLineVertex3d {
    /// Vertex buffer layout matching [`DEBUG_LINES_WGSL`] (`32` byte stride).
    #[must_use]
    pub fn layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 32,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x3,
                },
                VertexAttribute {
                    offset: 16,
                    shader_location: 1,
                    format: VertexFormat::Float32x4,
                },
            ],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<DebugLineVertex3d>() == 32);
};

/// Styling options for [`DebugLines3d::skeleton_bones`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkeletonDebugStyle3d {
    /// Linear RGBA color for parent->child bone segments.
    pub bone_color: [f32; 4],
    /// Linear RGBA color for 3D joint cross markers.
    pub joint_color: [f32; 4],
    /// Half-size of each 3D joint cross marker in world meters.
    pub joint_radius: f64,
    /// Whether to draw as always-on-top X-ray overlay (`true`) or depth-tested (`false`).
    pub overlay: bool,
}

impl Default for SkeletonDebugStyle3d {
    fn default() -> Self {
        Self {
            bone_color: [1.0, 0.88, 0.14, 1.0],
            joint_color: [1.0, 0.22, 0.18, 1.0],
            joint_radius: 0.06,
            overlay: true,
        }
    }
}

/// Batched 3D debug line, wireframe, skeleton, and gizmo geometry submitted via
/// [`crate::Scene3d::debug_lines`].
///
/// - [`Self::depth_tested`] segments test against the Forward+ scene depth buffer
///   (`CompareOp::LessEqual`, `depth_write: false`) so world grids, colliders, and AABBs
///   occlude naturally behind solid meshes.
/// - [`Self::overlay`] segments draw with `CompareOp::Always` on top of all scene geometry,
///   ideal for transform gizmos, bone skeletons, and IK target handles.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct DebugLines3d {
    /// Depth-tested world-space line segments.
    pub depth_tested: Vec<DebugLine3d>,
    /// Always-on-top X-ray overlay line segments.
    pub overlay: Vec<DebugLine3d>,
}

impl DebugLines3d {
    /// Returns `true` when neither depth-tested nor overlay lines are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.depth_tested.is_empty() && self.overlay.is_empty()
    }

    /// Total queued segments across both depth-tested and overlay lists.
    #[must_use]
    pub fn total_segments(&self) -> usize {
        self.depth_tested.len().saturating_add(self.overlay.len())
    }

    /// Clears all queued depth-tested and overlay line segments.
    pub fn clear(&mut self) {
        self.depth_tested.clear();
        self.overlay.clear();
    }

    /// Pushes a single depth-tested world-space line segment.
    pub fn line(&mut self, start_world: [f64; 3], end_world: [f64; 3], color: [f32; 4]) {
        self.depth_tested
            .push(DebugLine3d::new(start_world, end_world, color));
    }

    /// Pushes a single always-on-top X-ray overlay line segment.
    pub fn overlay_line(&mut self, start_world: [f64; 3], end_world: [f64; 3], color: [f32; 4]) {
        self.overlay
            .push(DebugLine3d::new(start_world, end_world, color));
    }

    fn push_segment(
        &mut self,
        start_world: [f64; 3],
        end_world: [f64; 3],
        color: [f32; 4],
        overlay: bool,
    ) {
        if overlay {
            self.overlay_line(start_world, end_world, color);
        } else {
            self.line(start_world, end_world, color);
        }
    }

    /// Appends the 12 wireframe edges of an axis-aligned world-space bounding box (`min..=max`).
    pub fn aabb(
        &mut self,
        min_world: [f64; 3],
        max_world: [f64; 3],
        color: [f32; 4],
        overlay: bool,
    ) {
        if !min_world.iter().all(|v| v.is_finite()) || !max_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let [x0, y0, z0] = min_world;
        let [x1, y1, z1] = max_world;
        let corners = [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        for (a, b) in EDGES {
            self.push_segment(corners[a], corners[b], color, overlay);
        }
    }

    /// Appends an RGB (+X red, +Y green, +Z blue) 3-axis transform gizmo triad.
    pub fn axes(&mut self, origin_world: [f64; 3], length: f64, overlay: bool) {
        if !origin_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let len = if length.is_finite() {
            length.clamp(1e-4, 1.0e8)
        } else {
            1.0
        };
        let [ox, oy, oz] = origin_world;
        self.push_segment(
            origin_world,
            [ox + len, oy, oz],
            [1.0, 0.15, 0.12, 1.0],
            overlay,
        );
        self.push_segment(
            origin_world,
            [ox, oy + len, oz],
            [0.14, 1.0, 0.22, 1.0],
            overlay,
        );
        self.push_segment(
            origin_world,
            [ox, oy, oz + len],
            [0.16, 0.45, 1.0, 1.0],
            overlay,
        );
    }

    /// Appends a horizontal XZ-plane wireframe circle (ideal for light/trigger radius indicators).
    pub fn circle_xz(
        &mut self,
        center_world: [f64; 3],
        radius: f64,
        segments: u32,
        color: [f32; 4],
        overlay: bool,
    ) {
        if !center_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let segs = segments.clamp(6, 128);
        let r = if radius.is_finite() {
            radius.abs().min(1.0e8)
        } else {
            1.0
        };
        let step = std::f64::consts::TAU / f64::from(segs);
        for i in 0..segs {
            let a0 = f64::from(i) * step;
            let a1 = f64::from(i + 1) * step;
            let p0 = [
                center_world[0] + r * a0.cos(),
                center_world[1],
                center_world[2] + r * a0.sin(),
            ];
            let p1 = [
                center_world[0] + r * a1.cos(),
                center_world[1],
                center_world[2] + r * a1.sin(),
            ];
            self.push_segment(p0, p1, color, overlay);
        }
    }

    /// Appends 3 orthogonal wireframe great circles (XY, YZ, XZ) outlining a world-space sphere.
    pub fn sphere_wireframe(
        &mut self,
        center_world: [f64; 3],
        radius: f64,
        segments: u32,
        color: [f32; 4],
        overlay: bool,
    ) {
        if !center_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let segs = segments.clamp(8, 96);
        let r = if radius.is_finite() {
            radius.abs().min(1.0e8)
        } else {
            1.0
        };
        let step = std::f64::consts::TAU / f64::from(segs);
        for i in 0..segs {
            let a0 = f64::from(i) * step;
            let a1 = f64::from(i + 1) * step;
            let (c0, s0) = (r * a0.cos(), r * a0.sin());
            let (c1, s1) = (r * a1.cos(), r * a1.sin());
            let [cx, cy, cz] = center_world;
            // XZ
            self.push_segment(
                [cx + c0, cy, cz + s0],
                [cx + c1, cy, cz + s1],
                color,
                overlay,
            );
            // XY
            self.push_segment(
                [cx + c0, cy + s0, cz],
                [cx + c1, cy + s1, cz],
                color,
                overlay,
            );
            // YZ
            self.push_segment(
                [cx, cy + c0, cz + s0],
                [cx, cy + c1, cz + s1],
                color,
                overlay,
            );
        }
    }

    /// Appends a depth-tested XZ editor ground grid centered at `origin_world`.
    pub fn grid_xz(
        &mut self,
        origin_world: [f64; 3],
        half_cells: u32,
        spacing: f64,
        grid_color: [f32; 4],
        axis_color_x: [f32; 4],
        axis_color_z: [f32; 4],
    ) {
        if !origin_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let n = half_cells.min(64);
        let step = if spacing.is_finite() {
            spacing.clamp(0.05, 1.0e6)
        } else {
            1.0
        };
        let extent = f64::from(n) * step;
        let [ox, oy, oz] = origin_world;
        let n_i32 = i32::try_from(n).unwrap_or(64);
        for k in -n_i32..=n_i32 {
            let off = f64::from(k) * step;
            let c_x = if k == 0 { axis_color_x } else { grid_color };
            let c_z = if k == 0 { axis_color_z } else { grid_color };
            self.line(
                [ox - extent, oy, oz + off],
                [ox + extent, oy, oz + off],
                c_x,
            );
            self.line(
                [ox + off, oy, oz - extent],
                [ox + off, oy, oz + extent],
                c_z,
            );
        }
    }

    /// Appends the 12 wireframe edges of a camera's perspective view frustum in `f64` world space.
    pub fn frustum_wireframe(
        &mut self,
        camera: &Camera3d,
        aspect: f32,
        color: [f32; 4],
        overlay: bool,
    ) {
        if !camera.position_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let (right, up, fwd) = camera.basis_vectors();
        let (near, far) = camera.safe_clip_planes();
        let (tan_x, tan_y) = camera.frustum_tangents(aspect);
        let right_d = glam::DVec3::new(f64::from(right.x), f64::from(right.y), f64::from(right.z));
        let up_d = glam::DVec3::new(f64::from(up.x), f64::from(up.y), f64::from(up.z));
        let fwd_d = glam::DVec3::new(f64::from(fwd.x), f64::from(fwd.y), f64::from(fwd.z));
        let tan_xd = f64::from(tan_x);
        let tan_yd = f64::from(tan_y);

        let corner = |d: f32, sx: f64, sy: f64| -> [f64; 3] {
            let dd = f64::from(d);
            let rel = fwd_d * dd + right_d * (sx * dd * tan_xd) + up_d * (sy * dd * tan_yd);
            [
                camera.position_world[0] + rel.x,
                camera.position_world[1] + rel.y,
                camera.position_world[2] + rel.z,
            ]
        };
        let n_bl = corner(near, -1.0, -1.0);
        let n_br = corner(near, 1.0, -1.0);
        let n_tr = corner(near, 1.0, 1.0);
        let n_tl = corner(near, -1.0, 1.0);
        let f_bl = corner(far, -1.0, -1.0);
        let f_br = corner(far, 1.0, -1.0);
        let f_tr = corner(far, 1.0, 1.0);
        let f_tl = corner(far, -1.0, 1.0);

        for (a, b) in [
            (n_bl, n_br),
            (n_br, n_tr),
            (n_tr, n_tl),
            (n_tl, n_bl),
            (f_bl, f_br),
            (f_br, f_tr),
            (f_tr, f_tl),
            (f_tl, f_bl),
            (n_bl, f_bl),
            (n_br, f_br),
            (n_tr, f_tr),
            (n_tl, f_tl),
        ] {
            self.push_segment(a, b, color, overlay);
        }
    }

    /// Visualizes a posed [`Skeleton3d`] (parent->child bone lines + 3D joint cross markers)
    /// anchored at `root_world`.
    pub fn skeleton_bones(
        &mut self,
        skeleton: &Skeleton3d,
        pose: &[JointTransform3d],
        root_world: [f64; 3],
        style: SkeletonDebugStyle3d,
    ) {
        let count = skeleton.joints.len();
        if count == 0 || !root_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let mut locals = Vec::with_capacity(count);
        for (i, j) in skeleton.joints.iter().enumerate() {
            let tr = pose.get(i).copied().unwrap_or(j.rest_local);
            locals.push(tr.to_mat4());
        }
        let mut globals = vec![Mat4::IDENTITY; count];
        let mut resolved = vec![false; count];
        for i in 0..count {
            let mut chain = Vec::new();
            let mut cur = Some(i);
            while let Some(idx) = cur {
                if resolved[idx] || chain.contains(&idx) {
                    break;
                }
                chain.push(idx);
                cur = skeleton.joints[idx]
                    .parent
                    .and_then(|p| usize::try_from(p).ok())
                    .filter(|&p| p < count);
            }
            for &idx in chain.iter().rev() {
                let parent_mat = skeleton.joints[idx]
                    .parent
                    .and_then(|p| usize::try_from(p).ok())
                    .filter(|&p| p < count && resolved[p])
                    .map_or(Mat4::IDENTITY, |p| globals[p]);
                globals[idx] = parent_mat * locals[idx];
                resolved[idx] = true;
            }
        }

        let pos_world = |idx: usize| -> [f64; 3] {
            let p = globals[idx].w_axis.truncate();
            [
                root_world[0] + f64::from(p.x),
                root_world[1] + f64::from(p.y),
                root_world[2] + f64::from(p.z),
            ]
        };

        let jr = if style.joint_radius.is_finite() {
            style.joint_radius.max(0.01)
        } else {
            0.06
        };
        for (i, joint) in skeleton.joints.iter().enumerate() {
            let jp = pos_world(i);
            if let Some(p_idx) = joint.parent.and_then(|p| usize::try_from(p).ok())
                && p_idx < count
            {
                self.push_segment(pos_world(p_idx), jp, style.bone_color, style.overlay);
            }
            // Small 3-axis joint diamond cross marker.
            self.push_segment(
                [jp[0] - jr, jp[1], jp[2]],
                [jp[0] + jr, jp[1], jp[2]],
                style.joint_color,
                style.overlay,
            );
            self.push_segment(
                [jp[0], jp[1] - jr, jp[2]],
                [jp[0], jp[1] + jr, jp[2]],
                style.joint_color,
                style.overlay,
            );
            self.push_segment(
                [jp[0], jp[1], jp[2] - jr],
                [jp[0], jp[1], jp[2] + jr],
                style.joint_color,
                style.overlay,
            );
        }
    }

    /// Appends a 3D hit crosshair and surface-normal arrow at a raycast [`crate::RayHit3d`] point.
    pub fn ray_hit_gizmo(
        &mut self,
        hit: &crate::picking::RayHit3d,
        radius: f64,
        cross_color: [f32; 4],
        normal_color: [f32; 4],
        overlay: bool,
    ) {
        if !hit.point_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let r = if radius.is_finite() {
            radius.abs().clamp(0.02, 1.0e8)
        } else {
            0.1
        };
        let [px, py, pz] = hit.point_world;
        self.push_segment([px - r, py, pz], [px + r, py, pz], cross_color, overlay);
        self.push_segment([px, py - r, pz], [px, py + r, pz], cross_color, overlay);
        self.push_segment([px, py, pz - r], [px, py, pz + r], cross_color, overlay);
        let n_len = r * 2.2;
        let nx = if hit.normal_world[0].is_finite() {
            f64::from(hit.normal_world[0])
        } else {
            0.0
        };
        let ny = if hit.normal_world[1].is_finite() {
            f64::from(hit.normal_world[1])
        } else {
            1.0
        };
        let nz = if hit.normal_world[2].is_finite() {
            f64::from(hit.normal_world[2])
        } else {
            0.0
        };
        let tip = [px + nx * n_len, py + ny * n_len, pz + nz * n_len];
        self.push_segment([px, py, pz], tip, normal_color, overlay);
    }

    /// Converts a slice of `f64` world-space line segments into camera-relative GPU vertices
    /// (up to `max_segments`), guaranteeing bit-exact stability at arbitrary world coordinates.
    #[must_use]
    pub fn build_vertices(
        lines: &[DebugLine3d],
        camera: &Camera3d,
        max_segments: usize,
    ) -> Vec<DebugLineVertex3d> {
        if max_segments == 0 {
            return Vec::new();
        }
        let mut verts = Vec::with_capacity(lines.len().min(max_segments).saturating_mul(2));
        let clean_pos = |v: glam::Vec3| -> [f32; 3] {
            [
                if v.x.is_finite() { v.x } else { 0.0 },
                if v.y.is_finite() { v.y } else { 0.0 },
                if v.z.is_finite() { v.z } else { 0.0 },
            ]
        };
        let clean_color = |c: [f32; 4]| -> [f32; 4] {
            [
                if c[0].is_finite() {
                    c[0].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[1].is_finite() {
                    c[1].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[2].is_finite() {
                    c[2].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[3].is_finite() {
                    c[3].clamp(0.0, 1.0)
                } else {
                    1.0
                },
            ]
        };
        let mut emitted = 0usize;
        for seg in lines {
            if !seg.start_world.iter().all(|v| v.is_finite())
                || !seg.end_world.iter().all(|v| v.is_finite())
            {
                continue;
            }
            let p0 = clean_pos(camera.relative_position(seg.start_world));
            let p1 = clean_pos(camera.relative_position(seg.end_world));
            let color = clean_color(seg.color);
            verts.push(DebugLineVertex3d {
                position: p0,
                _pad0: 0.0,
                color,
            });
            verts.push(DebugLineVertex3d {
                position: p1,
                _pad0: 0.0,
                color,
            });
            emitted += 1;
            if emitted >= max_segments {
                break;
            }
        }
        verts
    }
}

/// Camera-relative 3D debug line & gizmo shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const DEBUG_LINES_WGSL: &str = r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;

struct DebugLineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_debug_line(
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
) -> DebugLineVsOut {
    var out: DebugLineVsOut;
    out.clip_pos = frame.view_proj * vec4<f32>(position, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_debug_line(in: DebugLineVsOut) -> @location(0) vec4<f32> {
    let hdr_scale = frame.ground_ambient_hdr_scale.w;
    return vec4<f32>(in.color.rgb * hdr_scale, in.color.a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skinning::generate_articulated_pillar;

    #[test]
    fn debug_line_builders_emit_expected_segments_and_are_100km_invariant() {
        let mut lines = DebugLines3d::default();
        lines.aabb(
            [-1.0, 0.0, -1.0],
            [1.0, 2.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            false,
        );
        assert_eq!(lines.depth_tested.len(), 12);
        lines.axes([0.0, 1.0, 0.0], 1.5, true);
        assert_eq!(lines.overlay.len(), 3);
        lines.sphere_wireframe([0.0, 1.0, 0.0], 1.0, 16, [0.0, 1.0, 1.0, 1.0], false);
        assert_eq!(lines.depth_tested.len(), 12 + 48);

        let (_, skel, clip) = generate_articulated_pillar(1.8, 0.2, 8, 6);
        let pose = clip.sample_pose(&skel, 0.5, true);
        lines.skeleton_bones(
            &skel,
            &pose,
            [0.0, 0.0, 0.0],
            SkeletonDebugStyle3d {
                bone_color: [1.0, 0.9, 0.1, 1.0],
                joint_color: [1.0, 0.2, 0.2, 1.0],
                joint_radius: 0.05,
                overlay: true,
            },
        );
        // 3 joints -> 2 bone segments + 3 * 3 cross markers = 11 overlay segments
        assert_eq!(lines.overlay.len(), 3 + 11);

        // Camera-relative vertex generation at +100 km must be 100% bit-identical to origin!
        let cam_origin = Camera3d::default();
        let shift = [100_000.0, -5_000.0, 100_000.0];
        let cam_far = Camera3d {
            position_world: [
                cam_origin.position_world[0] + shift[0],
                cam_origin.position_world[1] + shift[1],
                cam_origin.position_world[2] + shift[2],
            ],
            target_world: [
                cam_origin.target_world[0] + shift[0],
                cam_origin.target_world[1] + shift[1],
                cam_origin.target_world[2] + shift[2],
            ],
            ..cam_origin
        };
        let mut far_lines = DebugLines3d::default();
        far_lines.aabb(
            [-1.0 + shift[0], shift[1], -1.0 + shift[2]],
            [1.0 + shift[0], 2.0 + shift[1], 1.0 + shift[2]],
            [1.0, 1.0, 0.0, 1.0],
            false,
        );
        let v_origin = DebugLines3d::build_vertices(&lines.depth_tested[..12], &cam_origin, 64);
        let v_far = DebugLines3d::build_vertices(&far_lines.depth_tested, &cam_far, 64);
        assert_eq!(v_origin, v_far);
    }
}
