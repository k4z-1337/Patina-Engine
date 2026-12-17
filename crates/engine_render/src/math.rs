//! GPU-free maths for the pixel-perfect pipeline: integer viewport layout, camera texel
//! snapping, the sub-pixel composite shift, the scene view-projection and the sprite sort key.

use engine_core::{RenderLayer, ViewportConfig, YSort};
use glam::{IVec2, Mat4, UVec2, Vec2, Vec4};

/// World `z` range mapped into the scene's `[0, 1]` depth (`z ∈ [-DEPTH_RANGE, DEPTH_RANGE]`,
/// larger `z` is nearer). 2D sprites do not depth-test; this keeps every quad inside the clip
/// volume and reserves the depth attachment for the Phase 2 3D path.
pub const DEPTH_RANGE: f32 = 65_536.0;

/// Heights (world px) for which [`SceneView::view_proj_oblique`] keeps the depth of every
/// visible point inside `[0, 1]`: `H ∈ [−OBLIQUE_HEIGHT_RANGE, OBLIQUE_HEIGHT_RANGE]`.
///
/// It equals the planned light-map height cap (16-bit heights at 1/16 px = 4096 px; lighting
/// ADR-0007, planned). The normalised span is about `view height + 4 × 4096` px, so a
/// `Depth24Plus` step is about 0.001 px; a `Depth16` attachment would need this re-tuned.
pub const OBLIQUE_HEIGHT_RANGE: f32 = 4096.0;

/// Where the scene lands on the surface for one frame (integer scale, ADR-0002 §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewportLayout {
    /// Physical surface size in pixels.
    pub surface_size: UVec2,
    /// Logical scene size `W × H` in world units (excluding the margin). Equals
    /// `ViewportConfig::internal_size` except in `Expand` mode, where it grows to fill the
    /// window in whole logical units.
    pub logical_size: UVec2,
    /// Whole-number logical upscale factor `S >= 1`.
    pub scale: u32,
    /// Internal `SceneTarget` sample density per logical world unit (`1` by default; `2` for
    /// opt-in `2×` HD world rendering).
    pub scene_density: u32,
    /// Top-left of the `W*S × H*S` aperture on the surface (negative when cropped).
    pub dst_origin: IVec2,
    /// Aperture size `logical_size * scale` in physical pixels (or fitted aspect size).
    pub dst_size: UVec2,
}

impl ViewportLayout {
    /// Computes the layout for `surface_size` using `ViewportConfig::compute_viewport`
    /// (`Letterbox`: largest fitting scale with bars; `Expand`: same scale, logical size grown to
    /// cover the window rounded up to whole texels; `IntegerCrop`: smallest covering scale,
    /// edges cropped). The scale never drops below `1`.
    pub fn compute(config: &ViewportConfig, surface_size: UVec2) -> Self {
        let surface_size = surface_size.max(UVec2::ONE);
        let vp = config.compute_viewport(surface_size);
        Self {
            surface_size,
            logical_size: vp.logical_size.max(UVec2::ONE),
            scale: vp.scale_factor.max(1),
            scene_density: config.scene_density.max(1),
            dst_origin: vp.dst_origin_px,
            dst_size: vp.dst_size_px,
        }
    }

    /// Same as [`compute`](Self::compute), but clamps the logical size so the
    /// `(W*D + 2) × (H*D + 2)` scene target fits in `max_texture_dimension` texels.
    pub fn compute_clamped(
        config: &ViewportConfig,
        surface_size: UVec2,
        max_texture_dimension: u32,
    ) -> Self {
        let mut layout = Self::compute(config, surface_size);
        let density = layout.scene_density.max(1);
        let max_logical = UVec2::splat((max_texture_dimension.saturating_sub(2) / density).max(1));
        if layout.logical_size.cmpgt(max_logical).any() {
            let clamped = layout.logical_size.min(max_logical);
            let old_dst = layout.dst_size;
            let new_dst = if layout.is_fractional_upscale() {
                UVec2::new(
                    ((u64::from(old_dst.x) * u64::from(clamped.x))
                        / u64::from(layout.logical_size.x.max(1)))
                    .max(1) as u32,
                    ((u64::from(old_dst.y) * u64::from(clamped.y))
                        / u64::from(layout.logical_size.y.max(1)))
                    .max(1) as u32,
                )
            } else {
                clamped * layout.scale
            };
            let shrink = old_dst.as_ivec2() - new_dst.as_ivec2();
            layout.logical_size = clamped;
            layout.dst_size = new_dst;
            layout.dst_origin += shrink / 2;
        }
        layout
    }

    /// Whether `dst_size` differs from `logical_size * scale` (fractional sharp-bilinear upscale).
    pub fn is_fractional_upscale(&self) -> bool {
        self.dst_size != self.logical_size * self.scale.max(1)
    }

    /// Interior `SceneTarget` resolution in texels (`logical_size * scene_density`, excluding the
    /// 1-texel margin on each side).
    pub fn scene_size(&self) -> UVec2 {
        self.logical_size.max(UVec2::ONE) * self.scene_density.max(1)
    }

    /// Whole-number physical pixels per `SceneTarget` texel when `dst_size` is an exact integer
    /// multiple of [`scene_size`](Self::scene_size), or `None` when fractional / downsampling
    /// composite filtering is required.
    pub fn texel_upscale(&self) -> Option<u32> {
        let density = self.scene_density.max(1);
        (!self.is_fractional_upscale() && self.scale.is_multiple_of(density))
            .then(|| (self.scale / density).max(1))
    }

    /// Size of the scene target including the 1-texel margin on every edge.
    pub fn scene_target_size(&self) -> UVec2 {
        self.scene_size() + UVec2::splat(2)
    }

    /// `[min, max)` of the aperture clipped to the surface: the surface pixels the scene covers
    /// (empty when `min` is not below `max` on both axes).
    ///
    /// While the renderer draws a zoom step, the zoomed aperture can overflow this layout's
    /// aperture by less than `S'` px; the composite and the post passes are scissored to the
    /// **unzoomed** layout's `visible_rect`, so that band shows the bar colour. A game that
    /// mirrors the composite for picking (pixel to world point) can reject the band with
    /// `layout.visible_rect()` of the unzoomed layout.
    pub fn visible_rect(&self) -> (IVec2, IVec2) {
        let surface = IVec2::try_from(self.surface_size).unwrap_or(IVec2::MAX);
        let size = IVec2::try_from(self.dst_size).unwrap_or(IVec2::MAX);
        (
            self.dst_origin.clamp(IVec2::ZERO, surface),
            self.dst_origin
                .saturating_add(size)
                .clamp(IVec2::ZERO, surface),
        )
    }

    /// The [`visible_rect`](Self::visible_rect) as a scissor `[x, y, width, height]`, or `None`
    /// when it is empty.
    pub(crate) fn visible_scissor(&self) -> Option<[u32; 4]> {
        let (lo, hi) = self.visible_rect();
        let size = (hi - lo).max(IVec2::ZERO).as_uvec2();
        (size.x > 0 && size.y > 0).then_some([lo.x as u32, lo.y as u32, size.x, size.y])
    }

    /// The allowed zoomed composite scales `S'` (ascending): multiples of the render density
    /// `D` with `S < S' <= S · max_ratio`, so every zoomed frame keeps the exact texel upscale
    /// `S'/D` (camera ADR-0009, C2 A). Empty on the fractional small-window fallback.
    pub fn zoom_scales(&self, max_ratio: f32) -> impl Iterator<Item = u32> + use<> {
        if self.is_fractional_upscale() {
            engine_camera::ZoomScales::empty()
        } else {
            engine_camera::allowed_zoom_scales(self.scale, self.scene_density, max_ratio)
        }
    }

    /// The layout after `steps` integer composite-scale steps: `S' = D · (S/D + steps)`, the
    /// logical view shrinks to `ceil(aperture / S')` and is centred and cropped in the same
    /// aperture (as `IntegerCrop` does). Every scene texel becomes an `(S'/D)²` block.
    ///
    /// Identity for 0 steps, a fractional layout, or overflow: `S'` beyond `u32`, or a zoomed
    /// aperture size or origin beyond `i32` (surface pixel coordinates are `i32`). The
    /// `max_ratio` bound lives in [`zoom_scales`](Self::zoom_scales); `zoomed` itself accepts
    /// any step count. (`engine_camera::ViewInfo::zoomed` has no surface coordinates and only
    /// treats `u32` overflow as identity; the two agree for every `S'` up to `i32::MAX`.)
    #[must_use]
    pub fn zoomed(&self, steps: u32) -> Self {
        if steps == 0 || self.is_fractional_upscale() {
            return *self;
        }
        let d = self.scene_density.max(1);
        let Some(s2) = engine_camera::zoomed_scale(self.scale, d, steps) else {
            return *self;
        };
        // On the integer path the aperture is `logical_size * scale`.
        let aperture = self.dst_size;
        let logical = UVec2::new(aperture.x.div_ceil(s2), aperture.y.div_ceil(s2)).max(UVec2::ONE);
        // `logical * S'` in `i32` (a `u32` product always fits in `u64`).
        let size = |l: u32| i32::try_from(u64::from(l) * u64::from(s2)).ok();
        // i32 truncation toward zero, as `compute_viewport` centres its aperture (the same
        // value as the `i32` expression whenever it does not overflow).
        let origin = |o: i32, a: u32, z: i32| {
            i32::try_from(i64::from(o) + (i64::from(a) - i64::from(z)) / 2).ok()
        };
        let (Some(w), Some(h)) = (size(logical.x), size(logical.y)) else {
            return *self;
        };
        let (Some(ox), Some(oy)) = (
            origin(self.dst_origin.x, aperture.x, w),
            origin(self.dst_origin.y, aperture.y, h),
        ) else {
            return *self;
        };
        Self {
            surface_size: self.surface_size,
            logical_size: logical,
            scale: s2,
            scene_density: self.scene_density,
            dst_origin: IVec2::new(ox, oy),
            dst_size: UVec2::new(w.unsigned_abs(), h.unsigned_abs()),
        }
    }
}

/// Split of a texel-space camera position into a whole-texel origin and a sub-texel remainder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraSnap {
    /// `floor(position)`: the scene is rendered with the camera snapped here.
    pub texel_origin: IVec2,
    /// `position - floor(position)`, always in `[0, 1)`; applied at upscale.
    pub frac: Vec2,
}

impl CameraSnap {
    /// Splits `texel_position` per axis (`floor` + remainder, also for negative values).
    pub fn split(texel_position: Vec2) -> Self {
        let mut origin = texel_position.floor();
        let mut frac = texel_position - origin;
        // `x - floor(x)` can round up to exactly 1.0 for tiny negative x; keep frac in [0, 1).
        if frac.x >= 1.0 {
            origin.x += 1.0;
            frac.x = 0.0;
        }
        if frac.y >= 1.0 {
            origin.y += 1.0;
            frac.y = 0.0;
        }
        Self {
            texel_origin: origin.as_ivec2(),
            frac: frac.max(Vec2::ZERO),
        }
    }
}

/// Physical-pixel shift applied at upscale: `round(frac * scale)` per axis, in `[0, scale]`.
/// The composite samples `(d + shift) / scale`, i.e. the image moves by `-shift` pixels.
pub fn sub_pixel_shift(frac: Vec2, scale: u32) -> IVec2 {
    let s = scale.max(1);
    let shift = (frac.clamp(Vec2::ZERO, Vec2::ONE) * s as f32)
        .round()
        .as_ivec2();
    shift.clamp(IVec2::ZERO, IVec2::splat(s as i32))
}

/// Scene texel sampled by physical pixel `pixel` during integer `CompositeUpscale`, or `None`
/// for a letterbox bar. Mirrors the exact integer branch of `composite.wgsl`.
pub fn composite_source_texel(
    layout: &ViewportLayout,
    shift: IVec2,
    pixel: IVec2,
) -> Option<IVec2> {
    let d = pixel - layout.dst_origin;
    let size = layout.dst_size.as_ivec2();
    if d.x < 0 || d.y < 0 || d.x >= size.x || d.y >= size.y {
        return None;
    }
    let scale = layout.texel_upscale().unwrap_or(layout.scale.max(1)) as i32;
    let max = layout.scene_target_size().as_ivec2() - IVec2::ONE;
    Some(((d + shift) / scale + IVec2::ONE).clamp(IVec2::ZERO, max))
}

/// 4-tap sharp-bilinear (or linear-light bilinear downsample when `dst_size < scene_size`) sample
/// coordinates `(t0, t1, blend)` in `SceneTarget` texel space for physical pixel `pixel`, or
/// `None` for a letterbox bar. Mirrors the filtered branch of `composite.wgsl`.
pub fn composite_sharp_bilinear_sample(
    layout: &ViewportLayout,
    sub_texel_frac: Vec2,
    pixel: IVec2,
) -> Option<(IVec2, IVec2, Vec2)> {
    let d = pixel - layout.dst_origin;
    let dst = layout.dst_size.as_ivec2();
    if d.x < 0 || d.y < 0 || d.x >= dst.x || d.y >= dst.y {
        return None;
    }
    let scene = layout.scene_size().max(UVec2::ONE).as_ivec2();
    let raw_scale_xy = (dst.as_vec2() / scene.as_vec2()).max(Vec2::splat(0.0001));
    let sharpness = raw_scale_xy.max(Vec2::ONE);
    let frac = sub_texel_frac.clamp(Vec2::ZERO, Vec2::ONE);
    let src = (d.as_vec2() + Vec2::splat(0.5)) / raw_scale_xy + frac;
    let centered = src - Vec2::splat(0.5);
    let base_floor = centered.floor();
    let f = centered - base_floor;
    let f_sharp =
        ((f - Vec2::splat(0.5)) * sharpness + Vec2::splat(0.5)).clamp(Vec2::ZERO, Vec2::ONE);
    let min_t = IVec2::ONE;
    let max_t = IVec2::new(
        if frac.x > 0.0 { scene.x + 1 } else { scene.x },
        if frac.y > 0.0 { scene.y + 1 } else { scene.y },
    );
    let base_i = base_floor.as_ivec2();
    let t0 = (base_i + IVec2::ONE).clamp(min_t, max_t);
    let t1 = (base_i + IVec2::splat(2)).clamp(min_t, max_t);
    Some((t0, t1, f_sharp))
}

/// The camera as seen by the low-resolution scene for one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneView {
    /// Logical scene size `W × H` (excluding the margin).
    pub logical_size: UVec2,
    /// Whole-number camera zoom (`>= 1`).
    pub zoom: u32,
    /// Texel snap of the view's top-left corner.
    pub snap: CameraSnap,
}

impl SceneView {
    /// View of `logical_size` texels centred on `camera_position` (world pixels) at `zoom`.
    ///
    /// The top-left of the view sits at `camera_position * zoom - floor(logical_size / 2)` in
    /// world-texel units; its integer part becomes the render origin and its fraction the
    /// composite shift.
    pub fn new(camera_position: Vec2, zoom: u32, logical_size: UVec2) -> Self {
        let zoom = zoom.max(1);
        let logical_size = logical_size.max(UVec2::ONE);
        let half = (logical_size / 2).as_vec2();
        let texel_position = camera_position * zoom as f32 - half;
        Self {
            logical_size,
            zoom,
            snap: CameraSnap::split(texel_position),
        }
    }

    /// Scene target size including the 1-texel margin.
    pub fn target_size(&self) -> UVec2 {
        self.logical_size + UVec2::splat(2)
    }

    /// World-texel coordinate of scene-target texel `(0, 0)` (the top-left margin texel).
    pub fn target_origin_texels(&self) -> IVec2 {
        self.snap.texel_origin - IVec2::ONE
    }

    /// Maps a world point (pixels) to scene-target texel coordinates.
    pub fn world_to_target(&self, world: Vec2) -> Vec2 {
        world * self.zoom as f32 - self.target_origin_texels().as_vec2()
    }

    /// World-space rectangle `(min, max)` covered by the scene target, margin included.
    pub fn world_bounds(&self) -> (Vec2, Vec2) {
        let z = self.zoom as f32;
        let min = self.target_origin_texels().as_vec2() / z;
        let max = (self.target_origin_texels() + self.target_size().as_ivec2()).as_vec2() / z;
        (min, max)
    }

    /// Orthographic `view_proj` for the `CameraUniform`: world pixels (+Y down, `z` in
    /// `[-DEPTH_RANGE, DEPTH_RANGE]`) to the scene target's clip space (depth `[0, 1]`).
    pub fn view_proj(&self) -> Mat4 {
        let size = self.target_size().as_dvec2();
        let origin = self.target_origin_texels().as_dvec2();
        let z = f64::from(self.zoom);
        let sx = 2.0 * z / size.x;
        let sy = -2.0 * z / size.y;
        let tx = -2.0 * origin.x / size.x - 1.0;
        let ty = 2.0 * origin.y / size.y + 1.0;
        let sz = -0.5 / f64::from(DEPTH_RANGE);
        Mat4::from_cols(
            Vec4::new(sx as f32, 0.0, 0.0, 0.0),
            Vec4::new(0.0, sy as f32, 0.0, 0.0),
            Vec4::new(0.0, 0.0, sz as f32, 0.0),
            Vec4::new(tx as f32, ty as f32, 0.5, 1.0),
        )
    }

    /// Oblique 2.5D projection for lighting-space points `(X, Y, H)` (`engine_core::world_space`,
    /// ADR-0008), reserved for the 3D mesh path:
    /// - clip x as [`view_proj`](Self::view_proj);
    /// - clip y from the plane y `Y − H` (a point is drawn at `(X, Y − H)`);
    /// - depth [`oblique_depth`](Self::oblique_depth)`(Y + H)`: every point whose plane y lies in
    ///   [`world_bounds`](Self::world_bounds) with `|H| <= OBLIQUE_HEIGHT_RANGE` gets a depth in
    ///   `[0, 1]`, and a larger `Y + H` (nearer the viewer) gives a smaller depth, like
    ///   `view_proj`'s larger `z`.
    ///
    /// Orthographic (`w = 1`). At `H = 0`, clip x, y and w equal `view_proj`'s for `(X, Y, any z)`;
    /// only the depth differs. Sprites keep `view_proj`.
    pub fn view_proj_oblique(&self) -> Mat4 {
        // Starting from `view_proj` keeps the x, y and w terms bit-identical.
        let mut m = self.view_proj();
        let (near, span) = self.oblique_depth_params();
        let dz = (-1.0 / span) as f32;
        // Y feeds the depth; H moves clip y by `-sy` per px (up the screen) and feeds the depth.
        m.y_axis.z = dz;
        m.z_axis = Vec4::new(0.0, -m.y_axis.y, dz, 0.0);
        m.w_axis.z = (near / span) as f32;
        m
    }

    /// Depth that [`view_proj_oblique`](Self::view_proj_oblique) assigns to a point with depth
    /// key `Y + H` (`engine_core::world_space::depth_key`), evaluated in `f64`. Sprites that
    /// write their own depth against oblique meshes use this exact mapping.
    ///
    /// The key `bottom + 2R` maps to `0` and `top − 2R` to `1`, where `top`/`bottom` are the
    /// plane y bounds of [`world_bounds`](Self::world_bounds) and `R = OBLIQUE_HEIGHT_RANGE`.
    pub fn oblique_depth(&self, depth_key: f32) -> f32 {
        let (near, span) = self.oblique_depth_params();
        ((near - f64::from(depth_key)) / span) as f32
    }

    /// `(near, span)`: the depth key mapped to depth 0 and the key range mapped onto `[0, 1]`.
    fn oblique_depth_params(&self) -> (f64, f64) {
        let z = f64::from(self.zoom);
        let origin_y = f64::from(self.target_origin_texels().y);
        let top = origin_y / z;
        let bottom = (origin_y + f64::from(self.target_size().y)) / z;
        let reach = 2.0 * f64::from(OBLIQUE_HEIGHT_RANGE);
        let near = bottom + reach;
        let span = (bottom - top) + 2.0 * reach;
        (near, span)
    }
}

/// Maps an `f32` to a `u32` whose unsigned order matches the float's numeric order
/// (`-0.0` is folded into `0.0`, NaN is treated as `0.0`).
pub fn ordered_f32_bits(value: f32) -> u32 {
    let v = if value.is_nan() { 0.0 } else { value + 0.0 };
    let bits = v.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// Deterministic draw-order key: `RenderLayer`, then `elevation`, then foot-pivot `y`
/// (larger `y` = nearer the viewer = drawn later), then `z_bias`.
///
/// When an entity belongs to a [`engine_core::SortingGroup`], the outer `(layer, elevation,
/// foot_y, z_bias)` comes from the group root/anchor, `group_token` keeps every member of the
/// group atomic (even against another group at the exact same outer key), and the inner key
/// orders members strictly inside the group. Ungrouped sprites carry `group_token = 0` and
/// zeroed inner fields, preserving bit-identical legacy sorting.
///
/// Floats are compared exactly (no quantisation), and negative coordinates sort correctly.
/// Projected maps keep scene order at equal depth, then each map's layer order.
/// Remaining ties use the batcher's texture id and then a stable per-entity id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpriteSortKey {
    layer: i16,
    elevation: u32,
    foot_y: u32,
    z_bias: i16,
    group_token: u64,
    inner_layer: i16,
    inner_elevation: u32,
    inner_foot_y: u32,
    inner_z_bias: i16,
    scene_order: u64,
    diamond_layer: Option<u32>,
}

impl SpriteSortKey {
    /// Builds an ungrouped key from raw parts.
    pub fn from_parts(layer: i16, elevation: f32, foot_y: f32, z_bias: i16) -> Self {
        Self {
            layer,
            elevation: ordered_f32_bits(elevation),
            foot_y: ordered_f32_bits(foot_y),
            z_bias,
            group_token: 0,
            inner_layer: 0,
            inner_elevation: 0,
            inner_foot_y: 0,
            inner_z_bias: 0,
            scene_order: 0,
            diamond_layer: None,
        }
    }

    /// Key for an ungrouped entity at world `y`. Without a `YSort` the sprite still sorts by its
    /// `y` with elevation `0` and no bias; with one, `foot_offset_y`, `elevation` and `z_bias`
    /// apply.
    pub fn new(layer: RenderLayer, ysort: Option<&YSort>, world_y: f32) -> Self {
        match ysort {
            Some(ys) => {
                Self::from_parts(layer.0, ys.elevation, world_y + ys.foot_offset_y, ys.z_bias)
            }
            None => Self::from_parts(layer.0, 0.0, world_y, 0),
        }
    }

    /// Builds an atomic [`engine_core::SortingGroup`] key: sorts against the outside world using
    /// `outer` and `group_token` (clamped to `>= 1` so grouped entries never share token `0` with
    /// ungrouped sprites), then sorts members inside the group by `inner`.
    pub fn in_group(outer: Self, group_token: u64, inner: Self) -> Self {
        Self {
            layer: outer.layer,
            elevation: outer.elevation,
            foot_y: outer.foot_y,
            z_bias: outer.z_bias,
            group_token: group_token.max(1),
            inner_layer: inner.layer,
            inner_elevation: inner.elevation,
            inner_foot_y: inner.foot_y,
            inner_z_bias: inner.z_bias,
            scene_order: inner.scene_order,
            diamond_layer: inner.diamond_layer,
        }
    }

    pub(crate) fn with_scene_order(mut self, scene_id: u64) -> Self {
        self.scene_order = scene_id;
        self
    }

    /// Keeps an isometric tilemap's bottom-to-top atlas layers together within
    /// the entity's key. Its cells share vertices, so the packer must retain
    /// their fractional origins even when the camera snaps to whole texels.
    #[must_use]
    pub fn with_diamond_layer(mut self, draw_index: u32) -> Self {
        self.diamond_layer = Some(draw_index);
        self
    }

    pub(crate) fn is_diamond(self) -> bool {
        self.diamond_layer.is_some()
    }

    /// Render layer component of the key (outer group layer when grouped).
    pub fn layer(&self) -> i16 {
        self.layer
    }

    /// Z-bias component of the outer key (group order when grouped).
    pub fn z_bias(&self) -> i16 {
        self.z_bias
    }

    /// Atomic sorting-group token (`0` for ungrouped sprites, `>= 1` for grouped members).
    pub fn group_token(&self) -> u64 {
        self.group_token
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::ScalingMode;
    use engine_core::world_space;
    use glam::Vec3;

    /// Art frame (ADR-0006): 640x360 with 32 px tiles.
    const ART: UVec2 = UVec2::new(640, 360);

    fn config(mode: ScalingMode) -> ViewportConfig {
        ViewportConfig {
            internal_size: ART,
            scaling_mode: mode,
            ..ViewportConfig::default()
        }
    }

    fn layout(mode: ScalingMode, w: u32, h: u32) -> ViewportLayout {
        ViewportLayout::compute(&config(mode), UVec2::new(w, h))
    }

    #[test]
    fn letterbox_scale_selection_at_640x360() {
        let cases = [
            ((1920, 1080), 3, (0, 0)),
            ((2560, 1440), 4, (0, 0)),
            ((3840, 2160), 6, (0, 0)),
            // Steam Deck: x2 (1280x720) with 40 px bars top and bottom.
            ((1280, 800), 2, (0, 40)),
            // Phone portrait, narrower than the art frame: the scale floors at 1 and the
            // centre of the frame is shown.
            ((390, 844), 1, (-125, 242)),
        ];
        for ((w, h), scale, origin) in cases {
            let l = layout(ScalingMode::Letterbox, w, h);
            assert_eq!(l.scale, scale, "{w}x{h}");
            assert_eq!(l.logical_size, ART, "{w}x{h}");
            assert_eq!(l.dst_size, ART * scale, "{w}x{h}");
            assert_eq!(l.dst_origin, IVec2::new(origin.0, origin.1), "{w}x{h}");
            assert_eq!(l.scene_target_size(), UVec2::new(642, 362));
        }
    }

    #[test]
    fn expand_scale_selection_at_640x360() {
        let cases = [
            ((1920, 1080), 3, (640, 360), (0, 0)),
            ((2560, 1440), 4, (640, 360), (0, 0)),
            ((3840, 2160), 6, (640, 360), (0, 0)),
            // Steam Deck: x2 and 40 more texel rows of world instead of bars.
            ((1280, 800), 2, (640, 400), (0, 0)),
            ((390, 844), 1, (640, 844), (-125, 0)),
        ];
        for ((w, h), scale, logical, origin) in cases {
            let l = layout(ScalingMode::Expand, w, h);
            assert_eq!(l.scale, scale, "{w}x{h}");
            assert_eq!(l.logical_size, UVec2::new(logical.0, logical.1), "{w}x{h}");
            assert_eq!(l.dst_size, l.logical_size * scale, "{w}x{h}");
            assert_eq!(l.dst_origin, IVec2::new(origin.0, origin.1), "{w}x{h}");
            // Expand always covers the whole surface in whole texels.
            assert!(l.dst_size.x >= w && l.dst_size.y >= h, "{w}x{h}");
        }
        // A non-multiple surface rounds the logical size up to whole texels.
        let l = layout(ScalingMode::Expand, 1921, 1081);
        assert_eq!((l.scale, l.logical_size), (3, UVec2::new(641, 361)));
    }

    #[test]
    fn integer_crop_scale_selection_at_640x360() {
        let cases = [
            ((1920, 1080), 3, (0, 0)),
            ((2560, 1440), 4, (0, 0)),
            ((3840, 2160), 6, (0, 0)),
            ((1280, 800), 3, (-320, -140)),
            ((390, 844), 3, (-765, -118)),
        ];
        for ((w, h), scale, origin) in cases {
            let l = layout(ScalingMode::IntegerCrop, w, h);
            assert_eq!(l.scale, scale, "{w}x{h}");
            assert_eq!(l.logical_size, ART, "{w}x{h}");
            assert_eq!(l.dst_origin, IVec2::new(origin.0, origin.1), "{w}x{h}");
            assert!(l.dst_size.x >= w && l.dst_size.y >= h, "{w}x{h}");
        }
    }

    #[test]
    fn clamped_layout_fits_max_texture_dimension() {
        let cfg = ViewportConfig {
            internal_size: UVec2::new(100, 100),
            scaling_mode: ScalingMode::Expand,
            ..ViewportConfig::default()
        };
        let l = ViewportLayout::compute_clamped(&cfg, UVec2::new(5000, 150), 2048);
        assert_eq!(l.scale, 1);
        assert_eq!(l.logical_size, UVec2::new(2046, 150));
        assert_eq!(l.scene_target_size().x, 2048);
        assert_eq!(l.dst_size, UVec2::new(2046, 150));
    }

    #[test]
    fn camera_snap_splits_integer_and_fraction() {
        let s = CameraSnap::split(Vec2::new(10.25, -3.75));
        assert_eq!(s.texel_origin, IVec2::new(10, -4));
        assert_eq!(s.frac, Vec2::new(0.25, 0.25));

        let s = CameraSnap::split(Vec2::new(7.0, 0.0));
        assert_eq!(s.texel_origin, IVec2::new(7, 0));
        assert_eq!(s.frac, Vec2::ZERO);

        // Tiny negatives must not produce frac == 1.0.
        let s = CameraSnap::split(Vec2::new(-1.0e-9, -0.5));
        assert!(s.frac.x < 1.0 && s.frac.x >= 0.0);
        assert_eq!(s.texel_origin.x as f32 + s.frac.x, 0.0);
        assert_eq!(s.texel_origin.y, -1);
        assert_eq!(s.frac.y, 0.5);
    }

    #[test]
    fn scene_view_centres_camera_and_keeps_fraction() {
        // 640x360 view centred on (100.25, 50.5) at zoom 1: top-left = (-219.75, -129.5).
        let v = SceneView::new(Vec2::new(100.25, 50.5), 1, ART);
        assert_eq!(v.snap.texel_origin, IVec2::new(-220, -130));
        assert_eq!(v.snap.frac, Vec2::new(0.25, 0.5));
        assert_eq!(v.target_size(), UVec2::new(642, 362));
        // World point at the snapped origin lands on target texel (1, 1) (after the margin).
        assert_eq!(v.world_to_target(Vec2::new(-220.0, -130.0)), Vec2::ONE);

        // Zoom 2: the camera position is measured in half-pixel texels.
        let v = SceneView::new(Vec2::new(10.25, 0.0), 2, UVec2::new(8, 6));
        assert_eq!(v.snap.texel_origin, IVec2::new(16, -3));
        assert_eq!(v.snap.frac, Vec2::new(0.5, 0.0));
        assert_eq!(v.world_to_target(Vec2::new(8.0, -1.5)), Vec2::ONE);
    }

    #[test]
    fn view_proj_maps_target_texels_to_clip_space() {
        let v = SceneView::new(Vec2::new(4.0, 3.0), 1, UVec2::new(8, 6));
        let m = v.view_proj();
        let origin = v.target_origin_texels().as_vec2();
        // Target top-left corner -> clip (-1, 1); bottom-right -> (1, -1).
        let tl = m * Vec4::new(origin.x, origin.y, 0.0, 1.0);
        let br = m * Vec4::new(origin.x + 10.0, origin.y + 8.0, 0.0, 1.0);
        assert!((tl.truncate().truncate() - Vec2::new(-1.0, 1.0)).length() < 1e-6);
        assert!((br.truncate().truncate() - Vec2::new(1.0, -1.0)).length() < 1e-6);
        assert!((tl.z - 0.5).abs() < 1e-6);
        let near = m * Vec4::new(0.0, 0.0, DEPTH_RANGE, 1.0);
        let far = m * Vec4::new(0.0, 0.0, -DEPTH_RANGE, 1.0);
        assert!(near.z.abs() < 1e-6 && (far.z - 1.0).abs() < 1e-6);
        let (min, max) = v.world_bounds();
        assert_eq!((min, max), (origin, origin + Vec2::new(10.0, 8.0)));
    }

    /// Views for the oblique tests: zoom 1, 2 and 3, fractional cameras, odd sizes, all within
    /// a few thousand px of the origin (see `oblique_far_from_origin_stays_sub_texel`).
    fn oblique_views() -> [SceneView; 4] {
        [
            SceneView::new(Vec2::new(4.0, 3.0), 1, UVec2::new(8, 6)),
            SceneView::new(Vec2::new(100.25, 50.5), 1, ART),
            SceneView::new(Vec2::new(-37.4, 812.6), 3, UVec2::new(880, 400)),
            SceneView::new(Vec2::new(1_500.0, -2_250.75), 2, UVec2::new(641, 361)),
        ]
    }

    fn far_view() -> SceneView {
        SceneView::new(Vec2::new(98_765.5, -70_123.25), 1, ART)
    }

    /// Plane-y extent of the view plus `4 × OBLIQUE_HEIGHT_RANGE`: the key range mapped onto
    /// depth `[0, 1]`, used to express depth tolerances in world px.
    fn oblique_span(v: &SceneView) -> f32 {
        let (min, max) = v.world_bounds();
        (max.y - min.y) + 4.0 * OBLIQUE_HEIGHT_RANGE
    }

    #[test]
    fn oblique_matches_view_proj_at_ground_level() {
        for v in oblique_views().into_iter().chain([far_view()]) {
            let flat = v.view_proj();
            let ob = v.view_proj_oblique();
            assert_eq!(ob.x_axis, flat.x_axis);
            assert_eq!(
                (ob.y_axis.x, ob.y_axis.y, ob.y_axis.w),
                (flat.y_axis.x, flat.y_axis.y, flat.y_axis.w)
            );
            assert_eq!(
                (ob.w_axis.x, ob.w_axis.y, ob.w_axis.w),
                (flat.w_axis.x, flat.w_axis.y, flat.w_axis.w)
            );
            let dz = ob.y_axis.z;
            assert!(dz < 0.0);
            assert_eq!(ob.z_axis, Vec4::new(0.0, -flat.y_axis.y, dz, 0.0));

            let (min, max) = v.world_bounds();
            for fx in [0.0f32, 0.25, 0.5, 1.0] {
                for fy in [0.0f32, 0.3, 0.75, 1.0] {
                    let p = min + (max - min) * Vec2::new(fx, fy) + Vec2::new(0.3, -0.7);
                    let a = ob * Vec4::new(p.x, p.y, 0.0, 1.0);
                    for z in [0.0, 123.0, -DEPTH_RANGE] {
                        let b = flat * Vec4::new(p.x, p.y, z, 1.0);
                        assert_eq!((a.x, a.y, a.w), (b.x, b.y, b.w), "{v:?} {p:?} z {z}");
                    }
                }
            }
        }
    }

    #[test]
    fn oblique_clip_y_uses_plane_y_minus_h() {
        let heights = [
            -OBLIQUE_HEIGHT_RANGE,
            -200.0,
            -1.5,
            0.0,
            0.5,
            16.0,
            270.0,
            OBLIQUE_HEIGHT_RANGE,
        ];
        for v in oblique_views() {
            let flat = v.view_proj();
            let ob = v.view_proj_oblique();
            let sy = flat.y_axis.y.abs();
            let (min, max) = v.world_bounds();
            let x = min.x + 0.4 * (max.x - min.x);
            for fy in [0.0f32, 0.3, 0.5, 1.0] {
                let plane_y = min.y + fy * (max.y - min.y);
                for h in heights {
                    let p = world_space::from_plane(Vec2::new(x, plane_y), h);
                    let a = ob * p.extend(1.0);
                    let b = flat * Vec4::new(x, plane_y, 0.0, 1.0);
                    // Compared in world px: clip y moves by |sy| per px.
                    assert!(
                        (a.y - b.y).abs() / sy < 1.0 / 64.0,
                        "{v:?} plane y {plane_y} h {h}: {} vs {}",
                        a.y,
                        b.y
                    );
                    assert_eq!(a.x, b.x);
                }
            }
        }
    }

    #[test]
    fn oblique_depth_decreases_monotonically_with_depth_key() {
        for v in oblique_views() {
            let ob = v.view_proj_oblique();
            let (min, max) = v.world_bounds();
            let x = 0.5 * (min.x + max.x);
            let depth_at = |y: f32, h: f32| (ob * Vec4::new(x, y, h, 1.0)).z;
            // Moving toward the viewer along Y at a fixed height ...
            for h in [-300.0f32, 0.0, 64.0] {
                let mut last = f32::INFINITY;
                for i in 0..=40 {
                    let y = min.y + h + (max.y - min.y) * i as f32 / 40.0;
                    let d = depth_at(y, h);
                    assert!(d < last, "{v:?} y {y} h {h}");
                    last = d;
                }
            }
            // ... or rising at a fixed ground Y lowers the depth.
            for y in [min.y, 0.5 * (min.y + max.y), max.y] {
                let mut last = f32::INFINITY;
                for i in -20..=20 {
                    let h = i as f32 * 5.0;
                    let d = depth_at(y, h);
                    assert!(d < last, "{v:?} y {y} h {h}");
                    last = d;
                }
            }
            // Equal Y + H gives equal depth (within 1/64 px).
            let span = oblique_span(&v);
            let mid = 0.5 * (min.y + max.y);
            let reference = depth_at(mid, 0.0);
            for h in [-1_000.0f32, -16.0, 7.5, 300.0, 2_048.0] {
                let d = depth_at(mid - h, h);
                assert!((d - reference).abs() * span < 1.0 / 64.0, "{v:?} h {h}");
            }
        }
    }

    #[test]
    fn oblique_depth_inside_unit_range_over_documented_heights() {
        let r = OBLIQUE_HEIGHT_RANGE;
        for v in oblique_views().into_iter().chain([far_view()]) {
            let ob = v.view_proj_oblique();
            let (min, max) = v.world_bounds();
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for i in 0..=16 {
                let plane_y = min.y + (max.y - min.y) * i as f32 / 16.0;
                for j in 0..=16 {
                    let h = -r + 2.0 * r * j as f32 / 16.0;
                    let p = world_space::from_plane(Vec2::new(min.x, plane_y), h);
                    let d = (ob * p.extend(1.0)).z;
                    assert!((-1e-5..=1.0 + 1e-5).contains(&d), "{v:?} {p:?}: {d}");
                    lo = lo.min(d);
                    hi = hi.max(d);
                }
            }
            // The extremes are used: the nearest key at depth 0, the farthest at depth 1.
            assert!(
                lo.abs() < 1e-5 && (hi - 1.0).abs() < 1e-5,
                "{v:?}: {lo} {hi}"
            );
            assert!(v.oblique_depth(max.y + 2.0 * r).abs() < 1e-6);
            assert!((v.oblique_depth(min.y - 2.0 * r) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn oblique_depth_fn_matches_matrix_depth() {
        for v in oblique_views() {
            let ob = v.view_proj_oblique();
            let span = oblique_span(&v);
            let (min, max) = v.world_bounds();
            for fy in [0.0f32, 0.5, 1.0] {
                for h in [
                    -OBLIQUE_HEIGHT_RANGE,
                    -33.0,
                    0.0,
                    12.5,
                    OBLIQUE_HEIGHT_RANGE,
                ] {
                    let p =
                        world_space::from_plane(Vec2::new(max.x, min.y + fy * (max.y - min.y)), h);
                    let from_matrix = (ob * p.extend(1.0)).z;
                    let from_fn = v.oblique_depth(world_space::depth_key(p));
                    assert!(
                        (from_matrix - from_fn).abs() * span < 1.0 / 64.0,
                        "{v:?} {p:?}: {from_matrix} vs {from_fn}"
                    );
                }
            }
        }
    }

    #[test]
    fn oblique_is_orthographic() {
        for v in oblique_views().into_iter().chain([far_view()]) {
            let ob = v.view_proj_oblique();
            for p in [
                Vec3::ZERO,
                Vec3::new(-50.0, 300.0, 64.0),
                Vec3::new(1e4, -2e4, -4096.0),
            ] {
                assert_eq!((ob * p.extend(1.0)).w, 1.0);
            }
        }
    }

    #[test]
    fn oblique_far_from_origin_stays_sub_texel() {
        // Clip values are differences of large terms here, so f32 rounding is larger than near
        // the origin; it must still stay well inside one world px.
        let v = far_view();
        let flat = v.view_proj();
        let ob = v.view_proj_oblique();
        let sy = flat.y_axis.y.abs();
        let span = oblique_span(&v);
        let (min, max) = v.world_bounds();
        let x = 0.5 * (min.x + max.x);
        let mid = 0.5 * (min.y + max.y);
        let reference = (ob * Vec4::new(x, mid, 0.0, 1.0)).z;
        for h in [
            -OBLIQUE_HEIGHT_RANGE,
            -100.0,
            0.0,
            33.0,
            OBLIQUE_HEIGHT_RANGE,
        ] {
            let p = world_space::from_plane(Vec2::new(x, mid), h);
            let a = ob * p.extend(1.0);
            let b = flat * Vec4::new(x, mid, 0.0, 1.0);
            assert!((a.y - b.y).abs() / sy < 1.0 / 16.0, "h {h}");
            let d = v.oblique_depth(world_space::depth_key(p));
            assert!((a.z - d).abs() * span < 1.0 / 16.0, "h {h}");
            // Same key, same depth.
            let same_key = (ob * Vec4::new(x, mid - h, h, 1.0)).z;
            assert!((same_key - reference).abs() * span < 1.0 / 16.0, "h {h}");
        }
    }

    #[test]
    fn sub_pixel_shift_rounds_fraction_times_scale() {
        assert_eq!(sub_pixel_shift(Vec2::new(0.0, 0.0), 3), IVec2::ZERO);
        assert_eq!(sub_pixel_shift(Vec2::new(0.5, 0.25), 3), IVec2::new(2, 1));
        assert_eq!(sub_pixel_shift(Vec2::new(0.99, 0.1), 4), IVec2::new(4, 0));
        assert_eq!(sub_pixel_shift(Vec2::new(0.49, 0.51), 1), IVec2::new(0, 1));
    }

    #[test]
    fn composite_keeps_whole_blocks_and_moves_by_minus_shift() {
        let cfg = ViewportConfig {
            internal_size: UVec2::new(8, 6),
            scaling_mode: ScalingMode::Letterbox,
            ..ViewportConfig::default()
        };
        let l = ViewportLayout::compute(&cfg, UVec2::new(26, 20));
        assert_eq!((l.scale, l.dst_origin), (3, IVec2::new(1, 1)));
        // Bars outside the aperture.
        assert_eq!(
            composite_source_texel(&l, IVec2::ZERO, IVec2::new(0, 5)),
            None
        );
        assert_eq!(
            composite_source_texel(&l, IVec2::ZERO, IVec2::new(25, 5)),
            None
        );
        // Without shift, every 3x3 block maps to one texel, starting after the margin.
        for p in 1..4 {
            assert_eq!(
                composite_source_texel(&l, IVec2::ZERO, IVec2::new(p, p)),
                Some(IVec2::ONE)
            );
        }
        assert_eq!(
            composite_source_texel(&l, IVec2::ZERO, IVec2::new(4, 1)),
            Some(IVec2::new(2, 1))
        );
        // A shift of 2 moves the image 2 pixels left: pixel 1 now shows the third column of
        // texel 1, pixel 2 already shows texel 2.
        let shift = IVec2::new(2, 0);
        assert_eq!(
            composite_source_texel(&l, shift, IVec2::new(1, 1)),
            Some(IVec2::new(1, 1))
        );
        assert_eq!(
            composite_source_texel(&l, shift, IVec2::new(2, 1)),
            Some(IVec2::new(2, 1))
        );
        // Full-scale shift reaches into the right margin texel (index W + 1 = 9).
        let full = IVec2::new(3, 3);
        assert_eq!(
            composite_source_texel(&l, full, IVec2::new(24, 18)),
            Some(IVec2::new(9, 7))
        );
    }

    #[test]
    fn ordered_bits_preserve_float_order() {
        let values = [-1.0e9, -2.5, -1.0, -0.0, 0.0, 1.0e-6, 0.5, 1.0, 3.0e8];
        for pair in values.windows(2) {
            assert!(
                ordered_f32_bits(pair[0]) <= ordered_f32_bits(pair[1]),
                "{pair:?}"
            );
        }
        assert_eq!(ordered_f32_bits(-0.0), ordered_f32_bits(0.0));
        assert_eq!(ordered_f32_bits(f32::NAN), ordered_f32_bits(0.0));
    }

    #[test]
    fn sort_key_orders_layer_then_elevation_then_foot_y_then_bias() {
        let ys = |foot: f32, elevation: f32, z_bias: i16| YSort {
            foot_offset_y: foot,
            elevation,
            z_bias,
        };
        let ground_far_below = SpriteSortKey::new(RenderLayer::GROUND, None, 10_000.0);
        let actor_neg = SpriteSortKey::new(RenderLayer::ACTORS, Some(&ys(0.0, 0.0, 0)), -50.0);
        let actor_a = SpriteSortKey::new(RenderLayer::ACTORS, Some(&ys(16.0, 0.0, 0)), 0.0);
        let actor_b = SpriteSortKey::new(RenderLayer::ACTORS, Some(&ys(0.0, 0.0, 0)), 20.0);
        let actor_b_bias = SpriteSortKey::new(RenderLayer::ACTORS, Some(&ys(0.0, 0.0, 1)), 20.0);
        let bridge = SpriteSortKey::new(RenderLayer::ACTORS, Some(&ys(0.0, 1.0, -5)), -100.0);
        let overhead = SpriteSortKey::new(RenderLayer::OVERHEAD, None, -10_000.0);

        let mut keys = vec![
            overhead,
            bridge,
            actor_b_bias,
            actor_b,
            actor_a,
            actor_neg,
            ground_far_below,
        ];
        keys.sort();
        assert_eq!(
            keys,
            vec![
                ground_far_below,
                actor_neg,
                actor_a,
                actor_b,
                actor_b_bias,
                bridge,
                overhead
            ]
        );
        // The foot pivot, not the transform y, decides: (0 + 16) < (20 + 0).
        assert!(actor_a < actor_b);
        assert_eq!(actor_b_bias.z_bias(), 1);
        assert_eq!(overhead.layer(), RenderLayer::OVERHEAD.0);
    }

    #[test]
    fn sorting_group_keys_stay_atomic_against_outside_sprites_and_tied_groups() {
        let outer_a = SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 100.0, 0);
        let cape_a = SpriteSortKey::in_group(
            outer_a,
            10,
            SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 92.0, -1),
        );
        let body_a = SpriteSortKey::in_group(
            outer_a,
            10,
            SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 100.0, 0),
        );
        let hat_a = SpriteSortKey::in_group(
            outer_a,
            10,
            SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 108.0, 1),
        );
        let outside_pillar = SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 102.0, 0);

        // Entire group A stays strictly before the outside pillar at y=102, even though hat_a is at y=108.
        assert!(cape_a < body_a);
        assert!(body_a < hat_a);
        assert!(hat_a < outside_pillar);

        // Two groups tied at the exact same outer (layer, elevation, foot_y, order) never interleave.
        let cape_b = SpriteSortKey::in_group(
            outer_a,
            20,
            SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 50.0, -5),
        );
        let hat_b = SpriteSortKey::in_group(
            outer_a,
            20,
            SpriteSortKey::from_parts(RenderLayer::ACTORS.0, 0.0, 140.0, 5),
        );
        assert!(hat_a < cape_b);
        assert!(cape_b < hat_b);
        assert!(hat_b < outside_pillar);
    }

    /// Generic Expand config of the zoom tests: 640×360, min 568×320, max 880×400, sharp
    /// bilinear below scale 2, at render density `density`.
    fn zoom_config(density: u32) -> ViewportConfig {
        ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Expand,
            min_view_size: Some(UVec2::new(568, 320)),
            max_view_size: Some(UVec2::new(880, 400)),
            sharp_upscale_below_scale: Some(2),
            scene_density: density,
            ..ViewportConfig::default()
        }
    }

    /// (surface, S, allowed S' at D 1, allowed S' at D 2, zoomed logical per allowed S').
    type ZoomRow = (
        (u32, u32),
        u32,
        &'static [u32],
        &'static [u32],
        &'static [(u32, (u32, u32))],
    );

    const ZOOM_TABLE: [ZoomRow; 6] = [
        ((1280, 720), 2, &[3], &[], &[(3, (427, 240))]),
        ((1280, 800), 2, &[3], &[], &[(3, (427, 267))]),
        ((1600, 900), 2, &[3], &[], &[(3, (534, 267))]),
        ((1920, 1080), 3, &[4], &[4], &[(4, (480, 270))]),
        (
            (2560, 1440),
            4,
            &[5, 6],
            &[6],
            &[(5, (512, 288)), (6, (427, 240))],
        ),
        (
            (3840, 2160),
            6,
            &[7, 8, 9],
            &[8],
            &[(7, (549, 309)), (8, (480, 270)), (9, (427, 240))],
        ),
    ];

    #[test]
    fn zoom_layout_integer_blocks() {
        for ((w, h), s, d1, d2, logicals) in ZOOM_TABLE {
            for (density, allowed) in [(1u32, d1), (2, d2)] {
                let l = ViewportLayout::compute(&zoom_config(density), UVec2::new(w, h));
                assert_eq!(l.scale, s, "{w}x{h}");
                let scales: Vec<u32> = l.zoom_scales(1.6).collect();
                assert_eq!(scales, allowed, "{w}x{h} D {density}");
                for (k, s2) in scales.iter().enumerate() {
                    let z = l.zoomed(k as u32 + 1);
                    assert_eq!(z.scale, *s2);
                    let ts = s2 / density;
                    assert_eq!(z.texel_upscale(), Some(ts), "{w}x{h} D {density} S' {s2}");
                    let want = logicals.iter().find(|(x, _)| x == s2).expect("row").1;
                    assert_eq!(
                        z.logical_size,
                        UVec2::new(want.0, want.1),
                        "{w}x{h} S' {s2}"
                    );
                    assert_eq!(z.dst_size, z.logical_size * s2);
                    assert_eq!(z.surface_size, l.surface_size);
                    // Every pixel of the unzoomed aperture samples the texel of its (S'/D)²
                    // block (the zoomed aperture covers it; the renderer scissors the zoomed
                    // frame to it).
                    let ts = ts as i32;
                    let lo = l.dst_origin.max(IVec2::ZERO);
                    let hi =
                        (l.dst_origin + l.dst_size.as_ivec2()).min(IVec2::new(w as i32, h as i32));
                    for py in (lo.y..hi.y).step_by(37) {
                        for px in (lo.x..hi.x).step_by(41) {
                            let p = IVec2::new(px, py);
                            let d = p - z.dst_origin;
                            let got = composite_source_texel(&z, IVec2::ZERO, p);
                            assert_eq!(got, Some(d / ts + IVec2::ONE), "{w}x{h} S' {s2} {p}");
                            // The whole block maps to the same texel.
                            let corner = z.dst_origin + (d / ts) * ts;
                            for o in [IVec2::ZERO, IVec2::new(ts - 1, 0), IVec2::splat(ts - 1)] {
                                assert_eq!(
                                    composite_source_texel(&z, IVec2::ZERO, corner + o),
                                    got
                                );
                            }
                        }
                    }
                }
            }
        }
        // At D 2, 720p, Deck and 900p have no step at all.
        for (w, h) in [(1280, 720), (1280, 800), (1600, 900)] {
            let l = ViewportLayout::compute(&zoom_config(2), UVec2::new(w, h));
            assert_eq!(l.zoom_scales(1.6).count(), 0, "{w}x{h}");
        }
    }

    /// `visible_rect` is the aperture clipped to the surface. A zoom step's aperture contains
    /// the unzoomed one and overflows it by less than `S'` px; in the D 1 and D 2 tables at max
    /// ratio 1.6 the only overflow on screen is row 850 at 1600×900, D 1 (`S'` = 3).
    #[test]
    fn visible_rect_and_the_zoom_overflow_band() {
        let l = ViewportLayout::compute(&zoom_config(1), UVec2::new(1600, 900));
        assert_eq!(l.visible_rect(), (IVec2::new(0, 50), IVec2::new(1600, 850)));
        assert_eq!(l.visible_scissor(), Some([0, 50, 1600, 800]));
        let z = l.zoomed(1);
        assert_eq!(
            (z.scale, z.dst_origin, z.dst_size),
            (3, IVec2::new(-1, 50), UVec2::new(1602, 801))
        );
        assert_eq!(z.visible_rect(), (IVec2::new(0, 50), IVec2::new(1600, 851)));
        let mut on_screen = Vec::new();
        for ((w, h), ..) in ZOOM_TABLE {
            for density in [1u32, 2] {
                let l = ViewportLayout::compute(&zoom_config(density), UVec2::new(w, h));
                for (k, s2) in l.zoom_scales(1.6).enumerate() {
                    let z = l.zoomed(k as u32 + 1);
                    let (a0, a1) = (l.dst_origin, l.dst_origin + l.dst_size.as_ivec2());
                    let (b0, b1) = (z.dst_origin, z.dst_origin + z.dst_size.as_ivec2());
                    assert!(b0.cmple(a0).all() && b1.cmpge(a1).all(), "{w}x{h} S' {s2}");
                    let s2 = s2 as i32;
                    assert!((a0 - b0).max_element() < s2 && (b1 - a1).max_element() < s2);
                    if z.visible_rect() != l.visible_rect() {
                        on_screen.push((w, h, density, z.visible_rect()));
                    }
                }
            }
        }
        assert_eq!(
            on_screen,
            [(1600, 900, 1, (IVec2::new(0, 50), IVec2::new(1600, 851)))]
        );
        // Letterbox bars, an IntegerCrop aperture larger than the surface, and an empty rect.
        let lb = ViewportLayout::compute(
            &ViewportConfig {
                internal_size: UVec2::new(640, 360),
                scaling_mode: ScalingMode::Letterbox,
                ..ViewportConfig::default()
            },
            UVec2::new(1930, 1090),
        );
        assert_eq!(
            lb.visible_rect(),
            (IVec2::new(5, 5), IVec2::new(1925, 1085))
        );
        let crop = ViewportLayout::compute(
            &ViewportConfig {
                internal_size: UVec2::new(640, 360),
                scaling_mode: ScalingMode::IntegerCrop,
                ..ViewportConfig::default()
            },
            UVec2::new(1366, 768),
        );
        assert!(crop.dst_origin.cmplt(IVec2::ZERO).all());
        assert_eq!(crop.visible_rect(), (IVec2::ZERO, IVec2::new(1366, 768)));
        let off = ViewportLayout {
            dst_origin: IVec2::new(5000, 0),
            ..lb
        };
        assert_eq!(off.visible_scissor(), None);
    }

    #[test]
    fn zoomed_zero_is_identity() {
        for ((w, h), ..) in ZOOM_TABLE {
            for density in [1, 2] {
                let l = ViewportLayout::compute(&zoom_config(density), UVec2::new(w, h));
                assert_eq!(l.zoomed(0), l);
            }
        }
    }

    #[test]
    fn zoomed_overflow_is_identity() {
        // 720p at D 1: scale 2, aperture 1280x720 at the origin.
        let l = ViewportLayout::compute(&zoom_config(1), UVec2::new(1280, 720));
        assert_eq!((l.scale, l.dst_origin), (2, IVec2::ZERO));
        // S' = 2^31 (beyond i32) and S' = u32::MAX (fits u32, its aperture does not fit i32):
        // the identity, with no overflow panic in debug builds.
        assert_eq!(l.zoomed((1 << 31) - 2), l);
        assert_eq!(l.zoomed(u32::MAX - 2), l);
        // S' beyond u32.
        assert_eq!(l.zoomed(u32::MAX), l);
        // The largest S' whose aperture fits i32 still zooms: one logical px, centred.
        let z = l.zoomed(i32::MAX as u32 - 2);
        assert_eq!(z.scale, i32::MAX as u32);
        assert_eq!(z.logical_size, UVec2::ONE);
        assert_eq!(z.dst_size, UVec2::splat(i32::MAX as u32));
        assert_eq!(
            z.dst_origin,
            IVec2::new((1280 - i32::MAX) / 2, (720 - i32::MAX) / 2)
        );
        // An origin pushed beyond i32 by the centring is overflow too.
        let far = ViewportLayout {
            dst_origin: IVec2::splat(i32::MIN + 1),
            ..l
        };
        assert_eq!(far.zoomed(i32::MAX as u32 - 2), far);
        // Ordinary steps are unchanged by the overflow guard (also pinned by the zoom table).
        let z = l.zoomed(1);
        assert_eq!((z.scale, z.logical_size), (3, UVec2::new(427, 240)));
        assert_eq!(z.dst_origin, IVec2::new((1280 - 1281) / 2, 0));
    }

    #[test]
    fn zoom_skipped_on_fractional_layout() {
        for (w, h) in [(960, 540), (1024, 600)] {
            for density in [1, 2] {
                let l = ViewportLayout::compute(&zoom_config(density), UVec2::new(w, h));
                assert!(l.is_fractional_upscale(), "{w}x{h}");
                assert_eq!(l.zoom_scales(1.6).count(), 0);
                for k in 1..=3 {
                    assert_eq!(l.zoomed(k), l);
                }
            }
        }
    }

    #[test]
    fn scene_density_2x_preserves_logical_layout_while_doubling_scene_target() {
        let cfg = ViewportConfig {
            internal_size: UVec2::new(640, 360),
            scaling_mode: ScalingMode::Expand,
            min_view_size: Some(UVec2::new(568, 320)),
            max_view_size: Some(UVec2::new(880, 400)),
            sharp_upscale_below_scale: Some(2),
            scene_density: 2,
            ..ViewportConfig::default()
        };

        // 1280x720: logical 640x360, UI scale 2, SceneTarget 1280x720 -> exact 1:1 texel_upscale.
        let l_720 = ViewportLayout::compute(&cfg, UVec2::new(1280, 720));
        assert_eq!(l_720.logical_size, UVec2::new(640, 360));
        assert_eq!(l_720.scale, 2);
        assert_eq!(l_720.scene_size(), UVec2::new(1280, 720));
        assert_eq!(l_720.texel_upscale(), Some(1));

        // 1440x810 (960x540 @ 150% DPI): logical 720x400, SceneTarget 1440x800 -> exact 1:1 texel_upscale.
        let l_810 = ViewportLayout::compute(&cfg, UVec2::new(1440, 810));
        assert_eq!(l_810.logical_size, UVec2::new(720, 400));
        assert_eq!(l_810.scene_size(), UVec2::new(1440, 800));
        assert_eq!(l_810.texel_upscale(), Some(1));

        // 1920x1080: logical 640x360, UI scale 3, SceneTarget 1280x720 -> 1.5x sharp-bilinear.
        let l_1080 = ViewportLayout::compute(&cfg, UVec2::new(1920, 1080));
        assert_eq!(l_1080.scale, 3);
        assert_eq!(l_1080.scene_size(), UVec2::new(1280, 720));
        assert_eq!(l_1080.texel_upscale(), None);

        // 960x540: graceful 0.75x downsample of full 1280x720 SceneTarget into 960x540 (no crop).
        let l_540 = ViewportLayout::compute(&cfg, UVec2::new(960, 540));
        assert_eq!(l_540.scale, 1);
        assert_eq!(l_540.scene_size(), UVec2::new(1280, 720));
        assert_eq!(l_540.texel_upscale(), None);
        let (t0, t1, _) =
            composite_sharp_bilinear_sample(&l_540, Vec2::ZERO, IVec2::new(959, 539)).unwrap();
        assert_eq!((t0, t1), (IVec2::new(1279, 719), IVec2::new(1280, 720)));
    }
}
