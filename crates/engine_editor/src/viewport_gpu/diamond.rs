//! Projection happens once. Ground quads take both projected edge vectors,
//! while billboard sprites keep their own scale and rotation about the foot.
use super::QuadInstance;
pub(super) use engine_sprite::project::diamond::{billboard, linear, tile};
use glam::{IVec2, Mat2, Vec2};

pub(super) const AFFINE: f32 = 3.0;

/// The byte-space pass targets the gamma view directly, so encode the
/// clear colour that the sRGB render attachment normally converts for us.
pub(super) fn srgb_clear(c: wgpu::Color) -> wgpu::Color {
    let channel = |v: f64| {
        if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        }
    };
    wgpu::Color {
        r: channel(c.r),
        g: channel(c.g),
        b: channel(c.b),
        a: c.a,
    }
}

impl QuadInstance {
    /// Reuse the two spare shape parameters for the off-diagonal entries.
    /// The diagonal stays in world_size, preserving the 64-byte instance.
    pub(super) fn set_axes(&mut self, axes: Mat2) {
        self.world_size = [axes.x_axis.x, axes.y_axis.y];
        self.shape_flags = [AFFINE, axes.x_axis.y, 0., axes.y_axis.x];
    }
}

pub(super) fn extent(origin: Vec2, axes: Mat2) -> (Vec2, Vec2) {
    let lo = origin + axes.x_axis.min(Vec2::ZERO) + axes.y_axis.min(Vec2::ZERO);
    (lo, axes.x_axis.abs() + axes.y_axis.abs())
}

/// Translate view bounds back to the imported layer's grid. Round outwards
/// on both sides so sub-cell offsets keep cells straddling either edge.
pub(super) fn local_cells(first: IVec2, last: IVec2, offset: IVec2, grid: u32) -> (IVec2, IVec2) {
    let step = glam::I64Vec2::splat(i64::from(grid.max(1)));
    let offset = offset.as_i64vec2();
    let low = first.as_i64vec2() + (-offset).div_euclid(step);
    let high = last.as_i64vec2() - offset.div_euclid(step);
    if low.cmpgt(IVec2::MAX.as_i64vec2()).any() || high.cmplt(IVec2::MIN.as_i64vec2()).any() {
        return (IVec2::ONE, IVec2::ZERO);
    }
    // Intersection bounds each component to the signed 32-bit cell domain.
    (
        low.max(IVec2::MIN.as_i64vec2()).as_ivec2(),
        high.min(IVec2::MAX.as_i64vec2()).as_ivec2(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_cells_and_flipped_rotated_tiles_meet_at_their_edges() {
        let pos = Vec2::new(-13., 3.);
        let offset = Vec2::new(5., -9.);
        let size = Vec2::splat(17.);
        let turn = Mat2::from_angle(0.25) * Mat2::from_diagonal(Vec2::new(-1.5, 2.));
        let (origin, axes) = tile(pos, turn, offset, size);
        for edge in [Vec2::X, Vec2::Y] {
            let (neighbor, _) = tile(pos, turn, offset + edge * size, size);
            assert!((origin + axes * edge).abs_diff_eq(neighbor, 0.00001));
        }
        assert_eq!(
            billboard(Vec2::splat(-2.5), Mat2::IDENTITY, Vec2::ZERO, size).0,
            Vec2::splat(-2.)
        );
    }

    #[test]
    fn imported_layers_clip_without_wrapping_at_signed_limits() {
        let (lo, hi) = local_cells(IVec2::MIN, IVec2::MAX, IVec2::new(1, -1), 32);
        assert_eq!((lo, hi), (IVec2::MIN, IVec2::MAX));
        for (cell, offset) in [(IVec2::MAX, IVec2::MIN), (IVec2::MIN, IVec2::MAX)] {
            let (lo, hi) = local_cells(cell, cell, offset, 1);
            assert!(lo.cmpgt(hi).all());
        }
    }
}
