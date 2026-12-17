//! Look stack settings (ADR-0006): what games configure (`LookSettings`, a simulation resource),
//! what `extract_look` copies into the render world, and the activation gates every pass uses.

use engine_assets::{Handle, ImageAsset};
use engine_core::{
    Color, GlobalTransform, GridProjection, InheritedVisibility, PreviousTransform, RenderLayer,
    Resources, Time, Transform, ViewportConfig, Visibility, World,
};
use engine_ecs::Parent;
use glam::{Vec2, Vec3, Vec4};

use crate::components::{PointLight2d, ShadowCaster};
use crate::extract::interpolated_world_matrix;
use crate::lighting::{LightHeight, LightingFrameStats, LightingSettings, LightingTier, SpotLight};

/// Quality tier. Minimum tiers: shadows, grade, sway, palette cycles `Low`; lights, fog,
/// vignette `Medium`; bloom `High`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LookQuality {
    Off,
    Low,
    Medium,
    #[default]
    High,
}

/// The whole look. Games insert it into simulation `Resources` and mutate it in `Update`; it is
/// not inserted by default (no resource = no look).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LookSettings {
    pub quality: LookQuality,
    /// Caps GPU passes (not CPU effects) on the GL backend. Browser WebGPU uses the requested quality.
    pub gl_quality_cap: LookQuality,
    pub shadows: ShadowSettings,
    pub grade: GradeSettings,
    pub wind: WindSettings,
    pub lights: LightSettings,
    pub bloom: BloomSettings,
    pub fog: FogSettings,
    pub vignette: VignetteSettings,
    /// Lighting v1 (ADR-0007). Disabled by default.
    pub lighting: LightingSettings,
    /// Routes the frame through the PostTarget with every effect off (identity tests).
    #[doc(hidden)]
    pub debug_force_post_target: bool,
}

impl LookSettings {
    pub(crate) fn gpu_quality(&self, backend: Option<wgpu::Backend>) -> LookQuality {
        if backend == Some(wgpu::Backend::Gl) {
            self.quality.min(self.gl_quality_cap)
        } else {
            self.quality
        }
    }
}

/// `World2d` cast shadows.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowSettings {
    pub enabled: bool,
    /// Raw sRGB bytes, like the SceneTarget.
    pub color: Color,
    pub opacity: f32,
    /// World px of x per px of y (positive = down-right, light from the upper left).
    pub shear_x: f32,
    /// Silhouette top row relative to the foot line.
    pub anchor_offset_y: f32,
    pub contact_pad_x: f32,
    pub contact_height: f32,
    /// Top of a `contact_height` ellipse relative to the foot line; other heights keep its centre.
    pub contact_offset_y: f32,
    /// Draws with a layer below this receive shadows; this layer and above never do.
    pub receivers_below: RenderLayer,
}
impl Default for ShadowSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            color: Color::from_rgba8(0, 0, 0, 255),
            opacity: 0.35,
            shear_x: 0.9,
            anchor_offset_y: -3.0,
            contact_pad_x: 8.0,
            contact_height: 10.0,
            contact_offset_y: -6.0,
            receivers_below: RenderLayer::ACTORS,
        }
    }
}

/// `LightingAndGrade`: 3D-LUT colour grade of the world at internal resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeSettings {
    pub enabled: bool,
    /// LUT strip (`N*N` x `N` raw RGBA8, see `grade_lut_from_fn`). `None` skips the pass.
    pub lut: Option<Handle<ImageAsset>>,
    /// Second strip of the same `N`, mixed in by `blend` (time-of-day cross-fades).
    pub lut_b: Option<Handle<ImageAsset>>,
    /// `0` = `lut` only, `1` = `lut_b` only (clamped).
    pub blend: f32,
    /// `0` = ungraded, `1` = full grade (clamped).
    pub strength: f32,
}
impl Default for GradeSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            lut: None,
            lut_b: None,
            blend: 0.0,
            strength: 1.0,
        }
    }
}

/// Foliage sway (`SpriteSway`), applied on the CPU in extract.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindSettings {
    pub enabled: bool,
    /// Rad/s.
    pub frequency: f32,
    /// Rad per world px of the sprite's pivot x.
    pub spatial_frequency: f32,
}
impl Default for WindSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            frequency: 1.3,
            spatial_frequency: 0.05,
        }
    }
}

/// `PostLights` global multiplier. `intensity <= 0` records no pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightSettings {
    pub enabled: bool,
    pub intensity: f32,
}
impl Default for LightSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 1.0,
        }
    }
}

/// `PostBloom`: world-anchored dual-filter chain, added in PostResolve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BloomSettings {
    pub enabled: bool,
    /// Luma (Rec. 601, 0..1) a texel must exceed, measured on the graded + lit image.
    pub threshold: f32,
    pub intensity: f32,
    pub levels: u32,
    pub down_offset: f32,
    pub up_offset: f32,
}
impl Default for BloomSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 215.0 / 255.0,
            intensity: 0.35,
            levels: 3,
            down_offset: 2.0,
            up_offset: 0.5625,
        }
    }
}

/// `PostFog`: low-alpha tint, optionally modulated by a tileable noise image that drifts.
#[derive(Debug, Clone, PartialEq)]
pub struct FogSettings {
    pub enabled: bool,
    pub color: Color,
    pub opacity: f32,
    pub noise: Option<Handle<ImageAsset>>,
    /// World px per noise texel.
    pub noise_world_px: f32,
    /// World px per second.
    pub drift: Vec2,
}
impl Default for FogSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            color: Color::WHITE,
            opacity: 0.0,
            noise: None,
            noise_world_px: 8.0,
            drift: Vec2::ZERO,
        }
    }
}

/// Rectangular edge vignette (part of the `PostFog` resolve).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VignetteSettings {
    pub enabled: bool,
    pub color: Color,
    pub edge_opacity: f32,
    /// Ramp width in logical px.
    pub width: f32,
}
impl Default for VignetteSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            color: Color::BLACK,
            edge_opacity: 0.0,
            width: 40.0,
        }
    }
}

/// The single time source of the look. All zero without `Time` (deterministic tests).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FrameGlobals {
    pub time: f32,
    pub delta: f32,
    pub frame: u32,
}
impl FrameGlobals {
    pub fn from_time(time: Option<&Time>) -> Self {
        time.map_or_else(Self::default, |t| Self {
            time: t.elapsed_secs().rem_euclid(4096.0),
            delta: t.delta_secs(),
            frame: t.frame_count() as u32,
        })
    }
    pub fn to_vec4(self) -> Vec4 {
        Vec4::new(self.time, self.delta, self.frame as f32, 0.0)
    }
}

/// Render-world copy of the look for this frame (written by [`extract_look`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedLook {
    pub settings: LookSettings,
    pub globals: FrameGlobals,
    pub reduced_motion: bool,
}

/// A caster: `sprite` indexes `ExtractedSprites::sprites` (append-only after `extract_sprites`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedShadowCaster {
    pub sprite: u32,
    pub caster: ShadowCaster,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedShadowCasters {
    pub casters: Vec<ExtractedShadowCaster>,
}

/// `color` = rgb * the light's intensity, a = 1. Not culled or snapped here (`PostStack` does).
///
/// A point light glows in a disc around `position`, its plane position. A spot light (`cone`)
/// glows on the ground under it: `position` is the ground point `(X, Y)` of its lighting-space
/// centre, and the cone says how high above it the light is and where it points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedLight {
    pub position: Vec2,
    pub color: [f32; 4],
    pub radius: f32,
    pub bands: u32,
    pub cone: Option<LightCone>,
}

impl ExtractedLight {
    /// The glow of `light` at plane position `plane`, or `None` when it glows nowhere (no
    /// radius or intensity).
    pub fn point(light: &PointLight2d, plane: Vec2) -> Option<Self> {
        if !(light.radius > 0.0 && light.intensity > 0.0) {
            return None;
        }
        let i = light.intensity;
        Some(Self {
            position: plane,
            color: [light.color.r * i, light.color.g * i, light.color.b * i, 1.0],
            radius: light.radius,
            bands: light.bands.max(1),
            cone: None,
        })
    }

    /// The glow of `spot` drawn at plane position `plane`, placed in lighting space as the
    /// `Lit` tier places it (`height`, or the spot's own height with the `Screen` anchor), or
    /// `None` when it glows nowhere (no radius, intensity, direction or cone).
    pub fn spot(spot: &SpotLight, plane: Vec2, height: Option<LightHeight>) -> Option<Self> {
        if !(spot.radius > 0.0 && spot.intensity > 0.0) {
            return None;
        }
        let center = height
            .unwrap_or_else(|| LightHeight::screen(spot.height))
            .center(plane);
        let cone = LightCone::of(spot, center.z)?;
        let i = spot.intensity;
        Some(Self {
            position: center.truncate(),
            color: [spot.color.r * i, spot.color.g * i, spot.color.b * i, 1.0],
            radius: spot.radius,
            bands: spot.bands.max(1),
            cone: Some(cone),
        })
    }
}

/// A spot light's cone in the additive glow tier (ADR-0006 `PostLights`). Each art texel is
/// taken as a point on the ground, `H = 0`; it glows by the light's radial band at its
/// lighting-space distance from the light, times the cone falloff the `Lit` tier uses
/// (smoothstep between the outer and inner cosines, a hard edge when they meet). Unlike `Lit`
/// shading, no surface normal, sky or shadow takes part.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightCone {
    /// World px of the light above the ground.
    pub height: f32,
    /// Unit axis the cone points along, in lighting space.
    pub axis: Vec3,
    /// Cosine of the full-intensity half-angle.
    pub cos_inner: f32,
    /// Cosine of the zero-intensity half-angle.
    pub cos_outer: f32,
}

impl LightCone {
    /// The cone of `spot` at `height`, or `None` for one that cannot light anything (no
    /// direction, or no outer angle).
    pub fn of(spot: &SpotLight, height: f32) -> Option<Self> {
        let axis = spot.direction.try_normalize()?;
        if !(spot.outer_deg.is_finite()
            && spot.outer_deg > 0.0
            && spot.inner_deg.is_finite()
            && height.is_finite())
        {
            return None;
        }
        let outer = spot.outer_deg.min(180.0);
        let inner = spot.inner_deg.clamp(0.0, outer);
        Some(Self {
            height,
            axis,
            cos_inner: inner.to_radians().cos(),
            cos_outer: outer.to_radians().cos(),
        })
    }
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedLights {
    pub lights: Vec<ExtractedLight>,
}

/// Which effects run this frame. Every caller uses [`ActiveLook::resolve`]; nobody re-derives gates.
/// Per-frame inputs (casters present, lights surviving culling, LUT resident) are checked by the pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ActiveLook {
    pub shadows: bool,
    pub grade: bool,
    pub sway: bool,
    pub palette_cycle: bool,
    pub lights: bool,
    pub bloom: bool,
    pub fog: bool,
    pub vignette: bool,
    pub force_post_target: bool,
    /// Lighting tier (ADR-0007 §7): `Off` unless `LookSettings::lighting.enabled`; `Low` gives
    /// `ProxyMask`, `Medium` and `High` give `Lit`; capped by `gl_quality_cap` (GL and browser
    /// backends) and `LightingSettings::mode_cap`.
    pub lighting: LightingTier,
    /// The shadow mask draws flipped sprite silhouettes (ADR-0006 §3). The `ProxyMask` tier uses
    /// analytic proxy volumes in their place.
    pub silhouettes: bool,
}
impl ActiveLook {
    /// `backend: None` (extract-time callers) skips the GL/browser cap. CPU effects (sway,
    /// palette cycles) use `quality` alone and freeze under reduced motion.
    pub fn resolve(look: &ExtractedLook, backend: Option<wgpu::Backend>) -> Self {
        let s = &look.settings;
        let cpu = s.quality;
        let gpu = s.gpu_quality(backend);
        let still = look.reduced_motion;
        let mut active = Self {
            shadows: s.shadows.enabled && gpu >= LookQuality::Low && s.shadows.opacity > 0.0,
            grade: s.grade.enabled
                && gpu >= LookQuality::Low
                && s.grade.lut.is_some()
                && s.grade.strength > 0.0,
            sway: s.wind.enabled && cpu >= LookQuality::Low && !still,
            palette_cycle: cpu >= LookQuality::Low && !still,
            lights: s.lights.enabled && gpu >= LookQuality::Medium && s.lights.intensity > 0.0,
            bloom: s.bloom.enabled && gpu >= LookQuality::High && s.bloom.intensity > 0.0,
            fog: s.fog.enabled && gpu >= LookQuality::Medium && s.fog.opacity > 0.0,
            vignette: s.vignette.enabled
                && gpu >= LookQuality::Medium
                && s.vignette.edge_opacity > 0.0
                && s.vignette.width > 0.0,
            force_post_target: s.debug_force_post_target,
            lighting: s.lighting.tier(gpu),
            silhouettes: false,
        };
        active.silhouettes = active.shadows && active.lighting == LightingTier::Off;
        active.shadows |= active.lighting != LightingTier::Off;
        active
    }
    pub fn needs_post_target(&self) -> bool {
        self.lights || self.bloom || self.fog || self.vignette || self.force_post_target
    }
}

/// What the look did last frame. `render_system` inserts it into `RenderResources` next to
/// `RenderFrameStats` (which is not extended).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookFrameStats {
    pub active: ActiveLook,
    pub shadow_casters: u32,
    /// Silhouettes + contact rows uploaded.
    pub shadow_quads: u32,
    pub shadow_culled: u32,
    /// Mask draws + 1 resolve.
    pub shadow_draws: u32,
    pub graded: bool,
    pub post_target_used: bool,
    pub lights_drawn: u32,
    pub bloom_levels: u32,
    /// Render passes recorded on top of today's frame (mask, grade, lights, bloom, resolve).
    pub extra_passes: u32,
    /// Lighting data extracted this frame; all zero while `active.lighting` is `Off`.
    pub lighting: LightingFrameStats,
}

/// Extract system (register BEFORE `extract_sprites`): writes `ExtractedLook` and `ExtractedLights`.
pub fn extract_look(world: &World, res: &Resources, render_world: &mut Resources) {
    let lights = render_world.get_or_insert_default::<ExtractedLights>();
    lights.lights.clear();
    let Some(settings) = res.get::<LookSettings>() else {
        render_world.remove::<ExtractedLook>();
        return;
    };
    let mut settings = settings.clone();
    if res.contains::<engine_core::Atmosphere>()
        && let Some(env) = res.get::<engine_core::Environment>()
    {
        let weather = env.weather();
        settings.fog.opacity *= weather.fog_density;
        if let Some([r, g, b]) = weather.fog_tint {
            settings.fog.color = Color::from_rgba8(r, g, b, 255);
        }
    }
    let look = ExtractedLook {
        settings,
        globals: FrameGlobals::from_time(res.get::<Time>()),
        reduced_motion: res
            .get::<ViewportConfig>()
            .is_some_and(|v| v.reduced_motion),
    };
    if ActiveLook::resolve(&look, None).lights {
        let alpha = res.get::<Time>().map_or(1.0, Time::fixed_alpha);
        let projection = res.get::<GridProjection>().copied().unwrap_or_default();
        let mut query = world.query::<(
            &PointLight2d,
            Option<&Transform>,
            Option<&PreviousTransform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (light, transform, previous, global, parent, vis, inherited) in query.iter() {
            if vis.is_some_and(|v| !v.visible) || inherited.is_some_and(|v| !v.0) {
                continue;
            }
            let m = interpolated_world_matrix(transform, previous, global, parent, alpha);
            lights.lights.extend(ExtractedLight::point(
                light,
                projection.to_view(m.w_axis.truncate().truncate()),
            ));
        }
        drop(query);
        let mut query = world.query::<(
            &SpotLight,
            Option<&LightHeight>,
            Option<&Transform>,
            Option<&PreviousTransform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (spot, height, transform, previous, global, parent, vis, inherited) in query.iter() {
            if vis.is_some_and(|v| !v.visible) || inherited.is_some_and(|v| !v.0) {
                continue;
            }
            let m = interpolated_world_matrix(transform, previous, global, parent, alpha);
            lights.lights.extend(ExtractedLight::spot(
                spot,
                projection.to_view(m.w_axis.truncate().truncate()),
                height.copied(),
            ));
        }
    }
    render_world.insert(look);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use engine_assets::AssetServer;

    use super::*;

    fn all_enabled_settings(server: &mut AssetServer) -> LookSettings {
        let lut = server.insert(ImageAsset::solid(4, 2, [0, 0, 0, 255]));
        let mut s = LookSettings::default();
        s.shadows.enabled = true;
        s.grade.enabled = true;
        s.grade.lut = Some(lut);
        s.wind.enabled = true;
        s.lights.enabled = true;
        s.bloom.enabled = true;
        s.fog.enabled = true;
        s.fog.opacity = 0.2;
        s.vignette.enabled = true;
        s.vignette.edge_opacity = 0.165;
        s
    }

    #[test]
    fn defaults_are_off() {
        let s = LookSettings::default();
        assert_eq!(s.quality, LookQuality::High);
        assert_eq!(s.gl_quality_cap, LookQuality::High);
        assert!(!s.shadows.enabled);
        assert!(!s.grade.enabled);
        assert_eq!(s.grade.strength, 1.0);
        assert!(!s.wind.enabled);
        assert!(!s.lights.enabled);
        assert!(!s.bloom.enabled);
        assert_eq!(s.bloom.levels, 3);
        assert!(!s.fog.enabled);
        assert!(!s.vignette.enabled);
        assert!(!s.debug_force_post_target);
    }

    #[test]
    fn frame_globals_from_time() {
        assert_eq!(FrameGlobals::from_time(None), FrameGlobals::default());
        assert_eq!(FrameGlobals::default().to_vec4(), Vec4::ZERO);

        let mut single = Time::new(60.0);
        single.advance_by(Duration::from_secs(4100));
        assert!((FrameGlobals::from_time(Some(&single)).time - 0.25).abs() < 1e-5);

        let mut time = Time::new(60.0);
        for _ in 0..16_400 {
            time.advance_by(Duration::from_millis(250));
        }
        let g = FrameGlobals::from_time(Some(&time));
        assert!((g.time - 4.0).abs() < 1e-4, "got {}", g.time);
        assert!((g.delta - 0.25).abs() < 1e-6);
        assert_eq!(g.frame, 16_400);
    }

    #[test]
    fn active_look_tiers() {
        let mut server = AssetServer::new("assets");
        let mut look = ExtractedLook {
            settings: all_enabled_settings(&mut server),
            globals: FrameGlobals::default(),
            reduced_motion: false,
        };

        look.settings.quality = LookQuality::Off;
        assert_eq!(ActiveLook::resolve(&look, None), ActiveLook::default());

        look.settings.quality = LookQuality::Low;
        let low = ActiveLook::resolve(&look, None);
        assert_eq!(
            low,
            ActiveLook {
                shadows: true,
                grade: true,
                sway: true,
                palette_cycle: true,
                lights: false,
                bloom: false,
                fog: false,
                vignette: false,
                force_post_target: false,
                lighting: LightingTier::Off,
                silhouettes: true,
            }
        );
        assert!(!low.needs_post_target());

        look.settings.quality = LookQuality::Medium;
        let med = ActiveLook::resolve(&look, None);
        assert_eq!(
            med,
            ActiveLook {
                shadows: true,
                grade: true,
                sway: true,
                palette_cycle: true,
                lights: true,
                bloom: false,
                fog: true,
                vignette: true,
                force_post_target: false,
                lighting: LightingTier::Off,
                silhouettes: true,
            }
        );
        assert!(med.needs_post_target());

        look.settings.quality = LookQuality::High;
        let high = ActiveLook::resolve(&look, None);
        assert!(high.bloom);

        // Zero opacity / strength / intensity disables its effect.
        look.settings.shadows.opacity = 0.0;
        look.settings.grade.strength = 0.0;
        look.settings.lights.intensity = 0.0;
        look.settings.bloom.intensity = 0.0;
        look.settings.fog.opacity = 0.0;
        look.settings.vignette.edge_opacity = 0.0;
        let zeroed = ActiveLook::resolve(&look, None);
        assert!(!zeroed.shadows);
        assert!(!zeroed.grade);
        assert!(!zeroed.lights);
        assert!(!zeroed.bloom);
        assert!(!zeroed.fog);
        assert!(!zeroed.vignette);
    }

    #[test]
    fn webgpu_keeps_authored_quality_while_gl_uses_its_cap() {
        let mut server = AssetServer::new("assets");
        let mut settings = all_enabled_settings(&mut server);
        settings.quality = LookQuality::High;
        settings.gl_quality_cap = LookQuality::Medium;
        let look = ExtractedLook {
            settings,
            globals: FrameGlobals::default(),
            reduced_motion: false,
        };

        assert!(!ActiveLook::resolve(&look, Some(wgpu::Backend::Gl)).bloom);
        assert!(ActiveLook::resolve(&look, Some(wgpu::Backend::BrowserWebGpu)).bloom);
        assert!(ActiveLook::resolve(&look, Some(wgpu::Backend::Gl)).lights);
        assert!(ActiveLook::resolve(&look, Some(wgpu::Backend::Vulkan)).bloom);
        assert!(ActiveLook::resolve(&look, None).bloom);
    }

    #[test]
    fn cpu_gates_ignore_gl_cap_and_freeze_under_reduced_motion() {
        let mut server = AssetServer::new("assets");
        let mut settings = all_enabled_settings(&mut server);
        settings.quality = LookQuality::High;
        settings.gl_quality_cap = LookQuality::Off;
        let mut look = ExtractedLook {
            settings,
            globals: FrameGlobals::default(),
            reduced_motion: false,
        };

        let capped = ActiveLook::resolve(&look, Some(wgpu::Backend::Gl));
        assert!(capped.sway);
        assert!(capped.palette_cycle);
        assert!(!capped.shadows);
        assert!(!capped.grade);
        assert!(!capped.lights);
        assert!(!capped.bloom);
        assert!(!capped.fog);
        assert!(!capped.vignette);

        look.reduced_motion = true;
        let still = ActiveLook::resolve(&look, Some(wgpu::Backend::Gl));
        assert!(!still.sway);
        assert!(!still.palette_cycle);

        look.reduced_motion = false;
        look.settings.quality = LookQuality::Off;
        let off = ActiveLook::resolve(&look, None);
        assert!(!off.sway);
        assert!(!off.palette_cycle);
    }

    #[test]
    fn needs_post_target_includes_the_debug_flag() {
        let s = LookSettings {
            quality: LookQuality::Off,
            debug_force_post_target: true,
            ..LookSettings::default()
        };
        let look = ExtractedLook {
            settings: s,
            globals: FrameGlobals::default(),
            reduced_motion: false,
        };
        let active = ActiveLook::resolve(&look, Some(wgpu::Backend::Gl));
        assert!(active.force_post_target);
        assert!(active.needs_post_target());
    }

    const QUALITIES: [LookQuality; 4] = [
        LookQuality::Off,
        LookQuality::Low,
        LookQuality::Medium,
        LookQuality::High,
    ];
    const BACKENDS: [Option<wgpu::Backend>; 4] = [
        None,
        Some(wgpu::Backend::Vulkan),
        Some(wgpu::Backend::Gl),
        Some(wgpu::Backend::BrowserWebGpu),
    ];
    const TIERS: [LightingTier; 3] = [
        LightingTier::Off,
        LightingTier::ProxyMask,
        LightingTier::Lit,
    ];

    fn expected_tier(s: &LookSettings, backend: Option<wgpu::Backend>) -> LightingTier {
        let gpu = match backend {
            Some(wgpu::Backend::Gl) => s.quality.min(s.gl_quality_cap),
            _ => s.quality,
        };
        let by_quality = match (s.lighting.enabled, gpu) {
            (false, _) | (true, LookQuality::Off) => LightingTier::Off,
            (true, LookQuality::Low) => LightingTier::ProxyMask,
            (true, LookQuality::Medium | LookQuality::High) => LightingTier::Lit,
        };
        by_quality.min(s.lighting.mode_cap)
    }

    /// Every lighting setting x quality x GL cap x backend x mode cap gives the table's tier.
    #[test]
    fn lighting_tier_follows_quality_gl_cap_and_mode_cap() {
        let mut server = AssetServer::new("assets");
        let mut look = ExtractedLook {
            settings: all_enabled_settings(&mut server),
            globals: FrameGlobals::default(),
            reduced_motion: false,
        };
        for quality in QUALITIES {
            for cap in QUALITIES {
                for backend in BACKENDS {
                    for enabled in [false, true] {
                        for mode_cap in TIERS {
                            let s = &mut look.settings;
                            s.quality = quality;
                            s.gl_quality_cap = cap;
                            s.lighting.enabled = enabled;
                            s.lighting.mode_cap = mode_cap;
                            let got = ActiveLook::resolve(&look, backend).lighting;
                            assert_eq!(
                                got,
                                expected_tier(&look.settings, backend),
                                "{quality:?} cap {cap:?} {backend:?} enabled {enabled} \
                                 mode_cap {mode_cap:?}"
                            );
                        }
                    }
                }
            }
        }

        // Spot checks of the table.
        let s = &mut look.settings;
        s.lighting.enabled = true;
        s.lighting.mode_cap = LightingTier::Lit;
        s.quality = LookQuality::High;
        s.gl_quality_cap = LookQuality::Low;
        assert_eq!(
            ActiveLook::resolve(&look, Some(wgpu::Backend::Gl)).lighting,
            LightingTier::ProxyMask
        );
        assert_eq!(
            ActiveLook::resolve(&look, Some(wgpu::Backend::Vulkan)).lighting,
            LightingTier::Lit
        );
        assert_eq!(ActiveLook::resolve(&look, None).lighting, LightingTier::Lit);
        look.settings.gl_quality_cap = LookQuality::Off;
        assert_eq!(
            ActiveLook::resolve(&look, Some(wgpu::Backend::BrowserWebGpu)).lighting,
            LightingTier::Lit
        );
        look.settings.lighting.mode_cap = LightingTier::ProxyMask;
        assert_eq!(
            ActiveLook::resolve(&look, None).lighting,
            LightingTier::ProxyMask
        );
        look.settings.lighting.mode_cap = LightingTier::Off;
        assert_eq!(ActiveLook::resolve(&look, None).lighting, LightingTier::Off);
    }

    #[test]
    fn lighting_disabled_or_quality_off_resolves_off() {
        let mut server = AssetServer::new("assets");
        let mut look = ExtractedLook {
            settings: all_enabled_settings(&mut server),
            globals: FrameGlobals::default(),
            reduced_motion: false,
        };
        assert!(!look.settings.lighting.enabled);
        for backend in BACKENDS {
            assert_eq!(
                ActiveLook::resolve(&look, backend).lighting,
                LightingTier::Off
            );
        }
        look.settings.lighting.enabled = true;
        look.settings.quality = LookQuality::Off;
        assert_eq!(ActiveLook::resolve(&look, None), ActiveLook::default());
        let default_look = ExtractedLook {
            settings: LookSettings::default(),
            globals: FrameGlobals::default(),
            reduced_motion: false,
        };
        let a = ActiveLook::resolve(&default_look, None);
        assert_eq!(a.lighting, LightingTier::Off);
        assert!(!a.silhouettes);
        assert_eq!(ActiveLook::default().lighting, LightingTier::Off);
        assert!(!ActiveLook::default().silhouettes);
    }

    /// The nine ADR-0006 gates as `ActiveLook::resolve` computed them before lighting existed
    /// (frozen copy; it must never be edited to follow `resolve`).
    #[derive(Debug, PartialEq)]
    struct LegacyGates([bool; 9]);

    fn legacy_resolve(look: &ExtractedLook, backend: Option<wgpu::Backend>) -> LegacyGates {
        let s = &look.settings;
        let cpu = s.quality;
        let gpu = match backend {
            Some(wgpu::Backend::Gl) => s.quality.min(s.gl_quality_cap),
            _ => s.quality,
        };
        let still = look.reduced_motion;
        LegacyGates([
            s.shadows.enabled && gpu >= LookQuality::Low && s.shadows.opacity > 0.0,
            s.grade.enabled
                && gpu >= LookQuality::Low
                && s.grade.lut.is_some()
                && s.grade.strength > 0.0,
            s.wind.enabled && cpu >= LookQuality::Low && !still,
            cpu >= LookQuality::Low && !still,
            s.lights.enabled && gpu >= LookQuality::Medium && s.lights.intensity > 0.0,
            s.bloom.enabled && gpu >= LookQuality::High && s.bloom.intensity > 0.0,
            s.fog.enabled && gpu >= LookQuality::Medium && s.fog.opacity > 0.0,
            s.vignette.enabled
                && gpu >= LookQuality::Medium
                && s.vignette.edge_opacity > 0.0
                && s.vignette.width > 0.0,
            s.debug_force_post_target,
        ])
    }

    fn legacy_fields(a: &ActiveLook) -> LegacyGates {
        LegacyGates([
            a.shadows,
            a.grade,
            a.sway,
            a.palette_cycle,
            a.lights,
            a.bloom,
            a.fog,
            a.vignette,
            a.force_post_target,
        ])
    }

    type Switch = fn(&mut LookSettings, bool, &Handle<ImageAsset>);

    /// Every input of the legacy gates, each settable to "on" or "off".
    const SWITCHES: [Switch; 16] = [
        |s, on, _| s.shadows.enabled = on,
        |s, on, _| s.shadows.opacity = if on { 0.35 } else { 0.0 },
        |s, on, _| s.grade.enabled = on,
        |s, on, lut| s.grade.lut = on.then(|| lut.clone()),
        |s, on, _| s.grade.strength = if on { 1.0 } else { 0.0 },
        |s, on, _| s.wind.enabled = on,
        |s, on, _| s.lights.enabled = on,
        |s, on, _| s.lights.intensity = if on { 1.0 } else { 0.0 },
        |s, on, _| s.bloom.enabled = on,
        |s, on, _| s.bloom.intensity = if on { 0.35 } else { 0.0 },
        |s, on, _| s.fog.enabled = on,
        |s, on, _| s.fog.opacity = if on { 0.2 } else { 0.0 },
        |s, on, _| s.vignette.enabled = on,
        |s, on, _| s.vignette.edge_opacity = if on { 0.165 } else { 0.0 },
        |s, on, _| s.vignette.width = if on { 40.0 } else { 0.0 },
        |s, on, _| s.debug_force_post_target = on,
    ];

    /// Proof that lighting changes none of the existing gates: every legacy gate depends only on
    /// its own effect's switches plus quality, GL cap, backend and reduced motion, so each switch
    /// is flipped alone from an all-on and an all-off baseline, crossed with the full lighting x
    /// quality x GL cap x backend x reduced-motion product.
    #[test]
    fn legacy_gates_are_unchanged_by_lighting() {
        let mut server = AssetServer::new("assets");
        let lut = server.insert(ImageAsset::solid(4, 2, [0, 0, 0, 255]));
        let mut configs = Vec::new();
        for baseline in [true, false] {
            let mut base = LookSettings::default();
            for switch in SWITCHES {
                switch(&mut base, baseline, &lut);
            }
            configs.push(base.clone());
            for switch in SWITCHES {
                let mut flipped = base.clone();
                switch(&mut flipped, !baseline, &lut);
                configs.push(flipped);
            }
        }
        assert_eq!(configs.len(), 34);

        let mut checked = 0u32;
        for config in &configs {
            for quality in QUALITIES {
                for cap in QUALITIES {
                    for reduced_motion in [false, true] {
                        let mut look = ExtractedLook {
                            settings: config.clone(),
                            globals: FrameGlobals::default(),
                            reduced_motion,
                        };
                        look.settings.quality = quality;
                        look.settings.gl_quality_cap = cap;
                        for backend in BACKENDS {
                            let legacy = legacy_resolve(&look, backend);
                            let legacy_post = legacy.0[4..].iter().any(|&b| b);
                            for enabled in [false, true] {
                                for mode_cap in TIERS {
                                    look.settings.lighting.enabled = enabled;
                                    look.settings.lighting.mode_cap = mode_cap;
                                    let got = ActiveLook::resolve(&look, backend);
                                    let mut expected = LegacyGates(legacy.0);
                                    expected.0[0] |= got.lighting != LightingTier::Off;
                                    assert_eq!(
                                        legacy_fields(&got),
                                        expected,
                                        "{look:?} {backend:?}"
                                    );
                                    assert_eq!(got.needs_post_target(), legacy_post);
                                    assert_eq!(
                                        got.silhouettes,
                                        got.shadows && got.lighting == LightingTier::Off
                                    );
                                    assert_eq!(
                                        got.lighting,
                                        expected_tier(&look.settings, backend)
                                    );
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 34 * 4 * 4 * 2 * 4 * 2 * 3);
    }

    #[test]
    fn look_frame_stats_lighting_defaults_to_zero() {
        assert_eq!(
            LookFrameStats::default().lighting,
            LightingFrameStats::default()
        );
        assert_eq!(LookFrameStats::default().active.lighting, LightingTier::Off);
    }
}
