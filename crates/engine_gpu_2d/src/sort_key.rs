//! Deterministic 2D draw sort keys supporting both `Layer2d` (`u8`) and `engine_core::RenderLayer`-compatible signed
//! `RenderLayer2d(i16)` + `YSort2d` (`foot_offset_y`, `elevation`, `z_bias`) + `SortingGroup2d`.

use engine_gpu::BlendMode;
use serde::{Deserialize, Serialize};

/// Named 2D render layers (`u8`, lower values draw behind higher values).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Layer2d(pub u8);

impl Layer2d {
    /// Background / terrain tiles.
    pub const GROUND: Self = Self(16);
    /// Static world props / decals.
    pub const PROPS: Self = Self(48);
    /// Y-sorted characters and interactive entities.
    pub const ACTORS: Self = Self(96);
    /// Emissive / additive light glows and particles.
    pub const FX: Self = Self(160);
    /// Screen-space / world-space UI overlays.
    pub const UI: Self = Self(224);
}

/// Signed 2D / 2.5D coarse render layer (`i16`) mirroring `engine_core::RenderLayer`.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct RenderLayer2d(pub i16);

impl RenderLayer2d {
    /// Distant parallax / sky backdrop (`-20`).
    pub const PARALLAX_BG: Self = Self(-20);
    /// Ground tile layers (`-10`).
    pub const GROUND: Self = Self(-10);
    /// Main Y-sorted actors, props, and tall grass (`0`).
    pub const ACTORS: Self = Self(0);
    /// Overhead tree canopies / bridge roofs (`10`).
    pub const OVERHEAD: Self = Self(10);
    /// Weather / screen-space world VFX (`20`).
    pub const VFX: Self = Self(20);
    /// Unlit crisp UI overlay threshold (`128 == 224 - 96`, aligned with [`Layer2d::UI`]).
    pub const UI: Self = Self(128);
}

impl From<Layer2d> for RenderLayer2d {
    #[inline]
    fn from(layer: Layer2d) -> Self {
        Self(i16::from(layer.0) - 96)
    }
}

/// Top-down 2.5D depth and Y-sorting parameters mirroring `engine_core::YSort`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct YSort2d {
    /// Local Y offset from sprite reference `sort_y` to ground-contact foot pivot.
    pub foot_offset_y: f32,
    /// Ledge/bridge elevation tier (higher elevation sorts strictly above lower elevation).
    pub elevation: f32,
    /// Deterministic tie-breaker within identical `(elevation, foot_y)`.
    pub z_bias: i16,
}

impl YSort2d {
    /// Creates a [`YSort2d`] descriptor.
    #[must_use]
    pub const fn new(foot_offset_y: f32, elevation: f32, z_bias: i16) -> Self {
        Self {
            foot_offset_y,
            elevation,
            z_bias,
        }
    }

    /// Packed monotonic signed 64-bit sort key matching `engine_core::YSort::sort_key` bit-for-bit.
    #[must_use]
    pub fn sort_key(&self, layer: RenderLayer2d, world_y: f32) -> i64 {
        let l_i32 = i32::from(layer.0).clamp(-2048, 2047) + 2048;
        let l = u64::try_from(l_i32).unwrap_or(0);
        let e_f = if self.elevation.is_finite() {
            (f64::from(self.elevation) * 16.0)
                .round()
                .clamp(-32_768.0, 32_767.0)
        } else {
            0.0
        };
        let wy = if world_y.is_finite() {
            f64::from(world_y)
        } else {
            0.0
        };
        let fy = if self.foot_offset_y.is_finite() {
            f64::from(self.foot_offset_y)
        } else {
            0.0
        };
        let y_f = ((wy + fy) * 16.0)
            .round()
            .clamp(-134_217_728.0, 134_217_727.0);
        let b_i32 = i32::from(self.z_bias).clamp(-128, 127) + 128;
        let b = u64::try_from(b_i32).unwrap_or(0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (e, y) = ((e_f + 32_768.0) as u64, (y_f + 134_217_728.0) as u64);
        let packed = (l << 52) | (e << 36) | (y << 8) | b;
        i64::from_ne_bytes((packed ^ 0x8000_0000_0000_0000).to_ne_bytes())
    }
}

/// Atomic multi-sprite sorting group mirroring `engine_core::SortingGroup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct SortingGroup2d {
    /// Coarse outer render layer for the group.
    pub layer: RenderLayer2d,
    /// Outer `z_bias` order within `layer`.
    pub order: i16,
    /// `0` = per-entity/hierarchy group; `!= 0` = shared scene group across all sprites with `group_id`.
    pub group_id: u32,
    /// When `true`, all members share the deterministic group anchor's outer `(elevation, foot_y)`.
    pub sort_at_root: bool,
}

impl Default for SortingGroup2d {
    fn default() -> Self {
        Self {
            layer: RenderLayer2d::ACTORS,
            order: 0,
            group_id: 0,
            sort_at_root: true,
        }
    }
}

impl SortingGroup2d {
    /// Creates a hierarchy-scoped sorting group (`group_id = 0`, `sort_at_root = true`).
    #[must_use]
    pub const fn new(layer: RenderLayer2d, order: i16) -> Self {
        Self {
            layer,
            order,
            group_id: 0,
            sort_at_root: true,
        }
    }

    /// Creates a shared scene sorting group (`group_id != 0`, `sort_at_root = true`).
    #[must_use]
    pub const fn shared(group_id: u32, layer: RenderLayer2d, order: i16) -> Self {
        Self {
            layer,
            order,
            group_id,
            sort_at_root: true,
        }
    }

    /// Configures whether members sort together at the group anchor's outer Y/elevation.
    #[must_use]
    pub const fn with_sort_at_root(mut self, sort_at_root: bool) -> Self {
        self.sort_at_root = sort_at_root;
        self
    }
}

/// Order-preserving `f32 -> u32` bijection canonicalizing `-0.0` and non-finite values (`NaN`, `±Inf`)
/// to `0.0` (`0x8000_0000`).
#[inline]
#[must_use]
pub fn ordered_f32_bits(value: f32) -> u32 {
    let v = if value.is_finite() { value + 0.0 } else { 0.0 };
    let bits = v.to_bits();
    if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// Order-preserving `f64 -> u64` bijection canonicalizing `-0.0` and non-finite values (`NaN`, `±Inf`)
/// to `0.0` (`0x8000_0000_0000_0000`) so `+100 km` (`1.0e8 px`) Y-sort keys never suffer `f32` ULP collapse.
#[inline]
#[must_use]
pub fn ordered_f64_bits(value: f64) -> u64 {
    let v = if value.is_finite() { value + 0.0 } else { 0.0 };
    let bits = v.to_bits();
    if (bits & 0x8000_0000_0000_0000) != 0 {
        !bits
    } else {
        bits | 0x8000_0000_0000_0000
    }
}

#[inline]
const fn blend_bucket(blend: BlendMode) -> u8 {
    match blend {
        BlendMode::Opaque => 0,
        BlendMode::PremultipliedAlpha => 2,
        BlendMode::Additive => 3,
        _ => 1,
    }
}

/// Deterministic 2D sort key supporting legacy `Layer2d` painter keys, `RenderLayer2d` + `YSort2d`,
/// and two-level atomic `SortingGroup2d` ordering.
///
/// Spatial and group keys (`outer_layer -> outer_elevation -> outer_foot_y -> outer_z_bias -> group_token`
/// and `inner_layer -> inner_elevation -> inner_foot_y -> inner_z_bias -> sequence`) always take
/// precedence over blend mode so mixed-blend PSD layers and `SortingGroup2d` assemblies never reorder
/// lower `Additive` / `AlphaBlend` layers above upper occluding layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SortKey2d {
    outer_layer: i16,
    outer_elevation: u32,
    outer_foot_y: u64,
    outer_z_bias: i16,
    group_token: u64,
    inner_layer: i16,
    inner_elevation: u32,
    inner_foot_y: u64,
    inner_z_bias: i16,
    sequence: u16,
    blend_tie: u8,
    texture_bucket: u16,
    raw_legacy: u64,
}

impl SortKey2d {
    const ORDER_MAX: u32 = (1u32 << 21) - 1;
    const ORDER_BIAS: f32 = 16_384.0;
    const ORDER_SCALE: f32 = 16.0;

    /// Builds a deterministic sort key from a [`Layer2d`].
    #[must_use]
    pub fn new(
        layer: Layer2d,
        blend: BlendMode,
        sort_y: f32,
        texture_bucket: u16,
        sequence: u16,
    ) -> Self {
        let mut key = Self::from_ysort(
            RenderLayer2d::from(layer),
            blend,
            None,
            sort_y,
            texture_bucket,
            sequence,
        );
        let blend_bits = u64::from(blend_bucket(blend));
        let quantized = quantize_sort_y(sort_y);
        key.raw_legacy = (u64::from(layer.0) << 56)
            | (u64::from(quantized) << 35)
            | (blend_bits << 32)
            | (u64::from(sequence) << 16)
            | u64::from(texture_bucket);
        key
    }

    /// Builds a deterministic sort key from signed [`RenderLayer2d`] and optional [`YSort2d`].
    #[must_use]
    pub fn from_ysort(
        layer: RenderLayer2d,
        blend: BlendMode,
        ysort: Option<YSort2d>,
        world_y: f32,
        texture_bucket: u16,
        sequence: u16,
    ) -> Self {
        let b_bucket = blend_bucket(blend);
        let elev = ysort.map_or(0.0, |y| y.elevation);
        let wy = if world_y.is_finite() { world_y } else { 0.0 };
        let fy_off = ysort.map_or(0.0, |y| {
            if y.foot_offset_y.is_finite() {
                y.foot_offset_y
            } else {
                0.0
            }
        });
        let foot_y_f64 = f64::from(wy) + f64::from(fy_off);
        #[allow(clippy::cast_possible_truncation)]
        let foot_y_f32 = foot_y_f64.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
        let z_bias = ysort.map_or(0, |y| y.z_bias);
        let u8_layer = u8::try_from((i32::from(layer.0) + 96).clamp(0, 255)).unwrap_or(96);
        let quantized = quantize_sort_y(foot_y_f32);
        let raw_legacy = (u64::from(u8_layer) << 56)
            | (u64::from(quantized) << 35)
            | (u64::from(b_bucket) << 32)
            | (u64::from(sequence) << 16)
            | u64::from(texture_bucket);
        Self {
            outer_layer: layer.0,
            outer_elevation: ordered_f32_bits(elev),
            outer_foot_y: ordered_f64_bits(foot_y_f64),
            outer_z_bias: z_bias,
            group_token: 0,
            inner_layer: 0,
            inner_elevation: 0,
            inner_foot_y: 0,
            inner_z_bias: 0,
            sequence,
            blend_tie: b_bucket,
            texture_bucket,
            raw_legacy,
        }
    }

    /// Combines an outer group sort key with an inner member sort key under `group_token` (`>= 1`).
    #[must_use]
    pub fn in_group(outer: Self, group_token: u64, inner: Self) -> Self {
        Self {
            outer_layer: outer.outer_layer,
            outer_elevation: outer.outer_elevation,
            outer_foot_y: outer.outer_foot_y,
            outer_z_bias: outer.outer_z_bias,
            group_token: group_token.max(1),
            inner_layer: inner.outer_layer,
            inner_elevation: inner.outer_elevation,
            inner_foot_y: inner.outer_foot_y,
            inner_z_bias: inner.outer_z_bias,
            sequence: inner.sequence,
            blend_tie: inner.blend_tie,
            texture_bucket: inner.texture_bucket,
            raw_legacy: outer.raw_legacy,
        }
    }

    /// Resolved outer signed [`RenderLayer2d`] (`>= RenderLayer2d::UI` routes to the unlit UI pass).
    #[must_use]
    pub const fn outer_layer(self) -> RenderLayer2d {
        RenderLayer2d(self.outer_layer)
    }

    /// Raw packed 64-bit legacy sort key.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.raw_legacy
    }
}

fn quantize_sort_y(y: f32) -> u32 {
    let clean_y = if y.is_finite() { f64::from(y) } else { 0.0 };
    let shifted =
        ((clean_y + f64::from(SortKey2d::ORDER_BIAS)) * f64::from(SortKey2d::ORDER_SCALE)).round();
    let max_f = f64::from(SortKey2d::ORDER_MAX);
    let clamped = shifted.clamp(0.0, max_f);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out = clamped as u32;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_keys_order_layer_then_y_then_sequence_across_mixed_blends() {
        let ground = SortKey2d::new(Layer2d::GROUND, BlendMode::Opaque, 100.0, 2, 0);
        let actor_back = SortKey2d::new(Layer2d::ACTORS, BlendMode::AlphaBlend, 20.0, 1, 5);
        let actor_add_mid = SortKey2d::new(Layer2d::ACTORS, BlendMode::Additive, 25.0, 0, 0);
        let actor_front = SortKey2d::new(Layer2d::ACTORS, BlendMode::AlphaBlend, 30.0, 1, 1);
        let actor_tie_a = SortKey2d::new(Layer2d::ACTORS, BlendMode::Additive, 30.0, 0, 2);
        let actor_tie_b = SortKey2d::new(Layer2d::ACTORS, BlendMode::AlphaBlend, 30.0, 3, 3);
        let fx_add = SortKey2d::new(Layer2d::FX, BlendMode::Additive, 0.0, 0, 0);

        assert!(ground < actor_back);
        assert!(actor_back < actor_add_mid);
        assert!(actor_add_mid < actor_front);
        assert!(actor_front < actor_tie_a);
        assert!(actor_tie_a < actor_tie_b);
        assert!(actor_tie_b < fx_add);
        assert!(actor_add_mid.raw() < actor_front.raw());
    }

    #[test]
    fn non_finite_sort_y_never_panics_or_produces_nan_order() {
        let nan = SortKey2d::new(Layer2d::ACTORS, BlendMode::Opaque, f32::NAN, 0, 0);
        let inf = SortKey2d::new(Layer2d::ACTORS, BlendMode::Opaque, f32::INFINITY, 0, 0);
        assert_eq!(
            nan,
            SortKey2d::new(Layer2d::ACTORS, BlendMode::Opaque, f32::NAN, 0, 0)
        );
        assert_eq!(inf, nan);
    }

    #[test]
    fn signed_render_layer_ysort_elevation_and_sorting_group_order_atomically() {
        let parallax = SortKey2d::from_ysort(
            RenderLayer2d::PARALLAX_BG,
            BlendMode::AlphaBlend,
            None,
            500.0,
            0,
            0,
        );
        let low_bridge = SortKey2d::from_ysort(
            RenderLayer2d::ACTORS,
            BlendMode::AlphaBlend,
            Some(YSort2d::new(0.0, 0.0, 0)),
            200.0,
            0,
            0,
        );
        let high_bridge = SortKey2d::from_ysort(
            RenderLayer2d::ACTORS,
            BlendMode::AlphaBlend,
            Some(YSort2d::new(0.0, 1.0, 0)),
            10.0,
            0,
            1,
        );
        assert!(parallax < low_bridge);
        assert!(
            low_bridge < high_bridge,
            "higher YSort2d::elevation must sort above lower elevation regardless of Y"
        );
        assert!(
            YSort2d::new(4.0, 0.0, 0).sort_key(RenderLayer2d::ACTORS, 10.0)
                < YSort2d::new(4.0, 1.0, 0).sort_key(RenderLayer2d::ACTORS, 2.0)
        );

        // Two members of group_token=7 at anchor Y=50 stay strictly contiguous vs an ungrouped bystander at Y=50!
        let grp_outer = SortKey2d::from_ysort(
            RenderLayer2d::ACTORS,
            BlendMode::AlphaBlend,
            None,
            50.0,
            0,
            0,
        );
        let cape_back = SortKey2d::in_group(
            grp_outer,
            7,
            SortKey2d::from_ysort(
                RenderLayer2d::GROUND,
                BlendMode::AlphaBlend,
                None,
                999.0,
                1,
                0,
            ),
        );
        let hero_front = SortKey2d::in_group(
            grp_outer,
            7,
            SortKey2d::from_ysort(
                RenderLayer2d::OVERHEAD,
                BlendMode::Additive,
                None,
                -50.0,
                2,
                1,
            ),
        );
        let bystander_before = SortKey2d::from_ysort(
            RenderLayer2d::ACTORS,
            BlendMode::AlphaBlend,
            None,
            49.0,
            3,
            2,
        );
        let bystander_after = SortKey2d::from_ysort(
            RenderLayer2d::ACTORS,
            BlendMode::AlphaBlend,
            None,
            51.0,
            3,
            3,
        );
        assert!(bystander_before < cape_back);
        assert!(cape_back < hero_front);
        assert!(hero_front < bystander_after);
    }
}
