//! Per-instance sprite vertex data (`VertexStepMode::Instance`, WebGL2-safe) and packing.

use bytemuck::{Pod, Zeroable};
use glam::{UVec2, Vec2};

use crate::components::SpriteRect;
use crate::extract::ExtractedSprite;

/// One sprite quad, 64 bytes, read by `sprite.wgsl` as per-instance vertex attributes.
///
/// The quad covers `origin + u * axis_x + v * axis_y` for `u, v ∈ [0, 1]` in world pixels.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SpriteInstance {
    /// World position of the quad's `(u, v) = (0, 0)` corner, kept fractional for diamond tiles.
    pub origin: [f32; 2],
    /// World-space edge from `u = 0` to `u = 1` (frame width after scale/rotation).
    pub axis_x: [f32; 2],
    /// World-space edge from `v = 0` to `v = 1` (frame height after scale/rotation).
    pub axis_y: [f32; 2],
    /// `[world z, palette row]` (the row is `0` and unused for plain RGBA sprites).
    pub depth: [f32; 2],
    /// Normalised UVs `[u0, v0, u1, v1]` for corners `(0,0)` and `(1,1)`; flips swap them.
    pub uv_rect: [f32; 4],
    /// Straight-alpha tint multiplied with the texel.
    pub tint: [f32; 4],
}

impl SpriteInstance {
    /// Vertex attributes at shader locations `0..=5`.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x2,
        1 => Float32x2,
        2 => Float32x2,
        3 => Float32x2,
        4 => Float32x4,
        5 => Float32x4,
    ];

    /// Instance-rate vertex buffer layout.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBUTES,
        }
    }

    /// Axis-aligned world bounds `(min, max)` of the quad.
    pub fn world_aabb(&self) -> (Vec2, Vec2) {
        let o = Vec2::from(self.origin);
        let ax = Vec2::from(self.axis_x);
        let ay = Vec2::from(self.axis_y);
        let corners = [o, o + ax, o + ay, o + ax + ay];
        let mut min = corners[0];
        let mut max = corners[0];
        for c in &corners[1..] {
            min = min.min(*c);
            max = max.max(*c);
        }
        (min, max)
    }
}

/// Clamps `rect` (or the whole image) to the image bounds; `None` when empty.
pub(crate) fn resolve_source_rect(
    rect: Option<SpriteRect>,
    image_size: UVec2,
) -> Option<SpriteRect> {
    let full = SpriteRect::new(0, 0, image_size.x, image_size.y);
    let r = rect.unwrap_or(full);
    let x0 = r.x.min(image_size.x);
    let y0 = r.y.min(image_size.y);
    let x1 = r.x.saturating_add(r.width).min(image_size.x);
    let y1 = r.y.saturating_add(r.height).min(image_size.y);
    (x1 > x0 && y1 > y0).then(|| SpriteRect::new(x0, y0, x1 - x0, y1 - y0))
}

/// Packs an extracted sprite into an instance for an image of `image_size` pixels.
///
/// The frame (`source_rect` or the whole image) is placed so that the pivot pixel sits at the
/// sprite's translation; flips mirror both the UVs and the pivot. The resulting top-left corner
/// is snapped to whole world pixels (`floor(x + 0.5)`) except on diamond tile layers.
/// Adjacent diamonds share edges even for odd cell sizes and transformed maps.
/// Returns `None` for empty frames or non-finite transforms.
pub fn pack_sprite_instance(sprite: &ExtractedSprite, image_size: UVec2) -> Option<SpriteInstance> {
    pack_sprite_instance_for_zoom(sprite, image_size, 1)
}

/// Same as [`pack_sprite_instance`], snapping the quad origin to `1 / zoom` world units (i.e.
/// whole `SceneTarget` texels when rendering at higher `scene_density` or camera `zoom`).
pub fn pack_sprite_instance_for_zoom(
    sprite: &ExtractedSprite,
    image_size: UVec2,
    zoom: u32,
) -> Option<SpriteInstance> {
    if image_size.x == 0 || image_size.y == 0 {
        return None;
    }
    let rect = resolve_source_rect(sprite.source_rect, image_size)?;
    let size = rect.size().as_vec2();

    let mut pivot = sprite.pivot;
    if sprite.flip_x {
        pivot.x = size.x - pivot.x;
    }
    if sprite.flip_y {
        pivot.y = size.y - pivot.y;
    }

    let linear = sprite.linear;
    let origin = sprite.translation.truncate() + linear * (-pivot);
    if !origin.is_finite() || !linear.is_finite() || !sprite.translation.z.is_finite() {
        return None;
    }
    let z = zoom.max(1) as f32;
    let origin = if sprite.sort_key.is_diamond() {
        origin
    } else {
        (origin * z + Vec2::splat(0.5)).floor() / z
    };
    let axis_x = linear * Vec2::new(size.x, 0.0);
    let axis_y = linear * Vec2::new(0.0, size.y);

    let inv = image_size.as_vec2().recip();
    let mut u0 = rect.x as f32 * inv.x;
    let mut u1 = (rect.x + rect.width) as f32 * inv.x;
    let mut v0 = rect.y as f32 * inv.y;
    let mut v1 = (rect.y + rect.height) as f32 * inv.y;
    if sprite.flip_x {
        std::mem::swap(&mut u0, &mut u1);
    }
    if sprite.flip_y {
        std::mem::swap(&mut v0, &mut v1);
    }

    Some(SpriteInstance {
        origin: origin.to_array(),
        axis_x: axis_x.to_array(),
        axis_y: axis_y.to_array(),
        depth: [
            sprite.translation.z,
            sprite.palette.as_ref().map_or(0.0, |p| p.row as f32),
        ],
        uv_rect: [u0, v0, u1, v1],
        tint: sprite.tint.to_array(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::SpriteSortKey;
    use engine_assets::{AssetServer, ImageAsset};
    use engine_core::Color;
    use glam::{Mat2, Vec3};

    fn extracted(server: &mut AssetServer) -> ExtractedSprite {
        let image = server.insert(ImageAsset::solid(4, 4, [255, 255, 255, 255]));
        ExtractedSprite {
            image,
            source_rect: None,
            flip_x: false,
            flip_y: false,
            tint: Color::WHITE,
            pivot: Vec2::ZERO,
            palette: None,
            translation: Vec3::ZERO,
            linear: Mat2::IDENTITY,
            sort_key: SpriteSortKey::from_parts(0, 0.0, 0.0, 0),
            stable_id: 0,
            mask_interaction: Default::default(),
        }
    }

    #[test]
    fn instance_is_64_bytes_and_16_byte_aligned_in_size() {
        assert_eq!(std::mem::size_of::<SpriteInstance>(), 64);
        assert_eq!(SpriteInstance::layout().array_stride, 64);
        let last = SpriteInstance::ATTRIBUTES[5];
        assert_eq!(last.offset + 16, 64);
    }

    #[test]
    fn packs_atlas_frame_with_pivot_snap_and_tint() {
        let mut server = AssetServer::new("assets");
        let mut s = extracted(&mut server);
        s.source_rect = Some(SpriteRect::new(16, 0, 16, 24));
        s.pivot = Vec2::new(8.0, 24.0);
        s.translation = Vec3::new(100.4, 50.6, 3.0);
        s.tint = Color::rgba(1.0, 0.5, 0.25, 0.75);

        let inst = pack_sprite_instance(&s, UVec2::new(64, 32)).unwrap();
        // (100.4 - 8, 50.6 - 24) = (92.4, 26.6) snaps to (92, 27).
        assert_eq!(inst.origin, [92.0, 27.0]);
        assert_eq!(inst.axis_x, [16.0, 0.0]);
        assert_eq!(inst.axis_y, [0.0, 24.0]);
        assert_eq!(inst.depth, [3.0, 0.0]);
        assert_eq!(inst.uv_rect, [0.25, 0.0, 0.5, 0.75]);
        assert_eq!(inst.tint, [1.0, 0.5, 0.25, 0.75]);
    }

    #[test]
    fn flips_swap_uvs_and_mirror_pivot() {
        let mut server = AssetServer::new("assets");
        let mut s = extracted(&mut server);
        s.source_rect = Some(SpriteRect::new(0, 0, 10, 4));
        s.pivot = Vec2::new(2.0, 4.0);
        s.translation = Vec3::new(20.0, 20.0, 0.0);
        s.flip_x = true;
        s.flip_y = true;
        let inst = pack_sprite_instance(&s, UVec2::new(10, 8)).unwrap();
        // Mirrored pivot: (10 - 2, 4 - 4) = (8, 0) -> origin (12, 20).
        assert_eq!(inst.origin, [12.0, 20.0]);
        assert_eq!(inst.uv_rect, [1.0, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn scale_and_rotation_shape_the_axes() {
        let mut server = AssetServer::new("assets");
        let mut s = extracted(&mut server);
        s.linear = Mat2::from_cols(Vec2::new(0.0, 2.0), Vec2::new(-2.0, 0.0)); // 90° and 2x
        s.pivot = Vec2::new(2.0, 2.0);
        let inst = pack_sprite_instance(&s, UVec2::new(4, 4)).unwrap();
        assert_eq!(inst.axis_x, [0.0, 8.0]);
        assert_eq!(inst.axis_y, [-8.0, 0.0]);
        assert_eq!(inst.origin, [4.0, -4.0]);
        let (min, max) = inst.world_aabb();
        assert_eq!((min, max), (Vec2::new(-4.0, -4.0), Vec2::new(4.0, 4.0)));
    }

    #[test]
    fn rejects_empty_or_out_of_bounds_frames_and_clamps_partial_ones() {
        let mut server = AssetServer::new("assets");
        let mut s = extracted(&mut server);
        s.source_rect = Some(SpriteRect::new(8, 0, 4, 4));
        assert!(pack_sprite_instance(&s, UVec2::new(8, 8)).is_none());
        s.source_rect = Some(SpriteRect::new(6, 6, 4, 4));
        let inst = pack_sprite_instance(&s, UVec2::new(8, 8)).unwrap();
        assert_eq!(inst.axis_x, [2.0, 0.0]);
        assert_eq!(inst.uv_rect, [0.75, 0.75, 1.0, 1.0]);
        s.source_rect = None;
        s.translation.x = f32::NAN;
        assert!(pack_sprite_instance(&s, UVec2::new(8, 8)).is_none());
    }

    #[test]
    fn palette_row_travels_in_the_instance() {
        let mut server = AssetServer::new("assets");
        let mut s = extracted(&mut server);
        let palette = server.insert(engine_assets::PaletteAsset {
            colors_per_row: 1,
            row_count: 8,
            rgba8: vec![0; 32],
        });
        s.palette = Some(crate::SpritePalette::new(palette, 5));
        let inst = pack_sprite_instance(&s, UVec2::new(4, 4)).unwrap();
        assert_eq!(inst.depth, [0.0, 5.0]);
    }
}
