//! Render-world copies of the lighting data (ADR-0007 §7) and the per-frame lighting counters.
//!
//! Everything here exists only while the extract-time lighting tier is not `Off`: with lighting
//! off, [`extract_lighting`] removes [`ExtractedLighting`] and returns without a query or an
//! allocation, and `extract_sprites` removes [`ExtractedLitSprites`].

use std::sync::atomic::{AtomicBool, Ordering};

use engine_core::{
    Color, Entity, GlobalTransform, GridProjection, InheritedVisibility, PreviousTransform,
    Resources, Time, Transform, Visibility, World,
};
use engine_ecs::Parent;
use glam::Vec3;

use super::components::{
    DirectionalLight, LightGlow, LightGroup, LightHeight, LightReference, LitSurface, SkyLight,
    SpotLight, SpriteEmissive,
};
use super::proxy::LightProxy;
use super::settings::{LightingSettings, LightingTier};
use crate::components::PointLight2d;
use crate::extract::interpolated_world_matrix;
use crate::look::{ActiveLook, ExtractedLook};

/// A visible directional light with a positive, finite intensity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedDirectionalLight {
    /// Entity bits; lights are sorted by it.
    pub stable_id: u64,
    pub direction: Vec3,
    /// Linear RGB.
    pub color: Vec3,
    pub intensity: f32,
    pub shadows: bool,
}

/// A visible `PointLight2d` placed in lighting space (`Lit` tier only). Not snapped or culled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedLitPointLight {
    /// Entity bits; lights are sorted by it.
    pub stable_id: u64,
    /// Lighting-space centre from [`LightHeight::center`].
    pub center: Vec3,
    /// sRGB as authored; consumers decode it through the exact sRGB table.
    pub color: Color,
    pub intensity: f32,
    pub radius: f32,
    pub bands: u32,
    pub glow: Option<LightGlow>,
}

/// A visible [`SpotLight`] placed in lighting space (`Lit` tier only).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedSpotLight {
    /// Entity bits; lights are sorted by it.
    pub stable_id: u64,
    pub center: Vec3,
    pub direction: Vec3,
    /// sRGB as authored.
    pub color: Color,
    pub intensity: f32,
    pub radius: f32,
    pub inner_deg: f32,
    pub outer_deg: f32,
    pub bands: u32,
    pub glow: Option<LightGlow>,
}

/// The light rig of this frame (written by [`extract_lighting`]). Present only while the
/// extract-time tier is not `Off`; consumers resolve their own tier with
/// [`ActiveLook::resolve`] and their backend.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedLighting {
    /// Visible directional lights, sorted by entity.
    pub directionals: Vec<ExtractedDirectionalLight>,
    /// The `SkyLight` resource, or "no sky".
    pub sky: SkyLight,
    /// The `LightReference` resource.
    pub reference: Option<LightReference>,
    /// The rig equals the reference bit for bit (exactly one directional light whose direction,
    /// colour and intensity equal the reference sun, the same sky) and `exposure == 1`. Lit
    /// receivers may then pass their painted bytes through (ADR-0007 §2).
    pub rig_is_reference: bool,
    /// `Lit` tier only.
    pub point_lights: Vec<ExtractedLitPointLight>,
    /// `Lit` tier only.
    pub spot_lights: Vec<ExtractedSpotLight>,
}

/// Lighting data of one extracted sprite. `sprite` indexes `ExtractedSprites::sprites` (append
/// only after `extract_sprites`, like `ExtractedShadowCaster::sprite`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedLitSprite {
    pub sprite: u32,
    /// The sprite's `LitSurface`, or the default.
    pub surface: LitSurface,
    /// The sprite's `LightProxy` if it passed [`LightProxy::validate`].
    pub proxy: Option<LightProxy>,
    pub emissive: Option<SpriteEmissive>,
    pub group: Option<LightGroup>,
}

/// Sprites carrying any lighting component, in ascending `sprite` order. A sprite without an
/// entry (tiles included) uses `LitSurface::default()` with no proxy. Present only while the
/// extract-time tier is not `Off`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedLitSprites {
    pub sprites: Vec<ExtractedLitSprite>,
    /// Proxies dropped by [`LightProxy::validate`] this frame.
    pub invalid_proxies: u32,
}

static WARNED_INVALID_PROXY: AtomicBool = AtomicBool::new(false);

impl ExtractedLitSprites {
    /// Records `sprite`'s lighting components; a sprite with none gets no entry.
    pub(crate) fn push_components(
        &mut self,
        sprite: u32,
        (proxy, surface, emissive, group): (
            Option<&LightProxy>,
            Option<&LitSurface>,
            Option<&SpriteEmissive>,
            Option<&LightGroup>,
        ),
    ) {
        if proxy.is_none() && surface.is_none() && emissive.is_none() && group.is_none() {
            return;
        }
        let proxy = proxy.and_then(|p| match p.validate() {
            Ok(()) => Some(p.clone()),
            Err(err) => {
                self.invalid_proxies += 1;
                if !WARNED_INVALID_PROXY.swap(true, Ordering::Relaxed) {
                    log::warn!(
                        "engine_render: ignoring an invalid LightProxy ({err}); the sprite will be \
                         lit as a card once the lighting passes land. Later ones are only counted \
                         in LookFrameStats::lighting.invalid_proxies"
                    );
                }
                None
            }
        });
        self.sprites.push(ExtractedLitSprite {
            sprite,
            surface: surface.copied().unwrap_or_default(),
            proxy,
            emissive: emissive.cloned(),
            group: group.copied(),
        });
    }
}

/// The extract-time lighting tier: no GL cap (`backend: None`), like the caster gate.
pub(crate) fn extract_tier(render_world: &Resources) -> LightingTier {
    render_world
        .get::<ExtractedLook>()
        .map_or(LightingTier::Off, |look| {
            ActiveLook::resolve(look, None).lighting
        })
}

/// Extract system (register after `extract_look`, before `extract_sprites`): writes
/// [`ExtractedLighting`] while the extract-time lighting tier is not `Off`.
///
/// - Directional lights: visible, finite, intensity `> 0`, sorted by entity.
/// - `SkyLight` and `LightReference` resources, and `rig_is_reference`.
/// - `Lit` only: visible `PointLight2d`s (with `LightHeight` and `LightGlow`) and
///   [`SpotLight`]s with a positive radius and intensity, sorted by entity. This query is
///   independent of `LookSettings::lights`.
pub fn extract_lighting(world: &World, res: &Resources, render_world: &mut Resources) {
    let tier = extract_tier(render_world);
    if tier == LightingTier::Off {
        render_world.remove::<ExtractedLighting>();
        return;
    }
    let settings = render_world
        .get::<ExtractedLook>()
        .map_or_else(LightingSettings::default, |look| look.settings.lighting);
    let mut out = render_world
        .remove::<ExtractedLighting>()
        .unwrap_or_default();
    out.directionals.clear();
    out.point_lights.clear();
    out.spot_lights.clear();

    let mut query = world.query::<(
        Entity,
        &DirectionalLight,
        Option<&Visibility>,
        Option<&InheritedVisibility>,
    )>();
    for (entity, light, vis, inherited) in query.iter() {
        if hidden(vis, inherited)
            || light.intensity <= 0.0
            || !light.intensity.is_finite()
            || !light.direction.is_finite()
            || !light.color.is_finite()
        {
            continue;
        }
        out.directionals.push(ExtractedDirectionalLight {
            stable_id: entity.to_bits().get(),
            direction: light.direction,
            color: light.color,
            intensity: light.intensity,
            shadows: light.shadows,
        });
    }
    drop(query);
    out.directionals.sort_unstable_by_key(|d| d.stable_id);
    out.sky = res.get::<SkyLight>().copied().unwrap_or_default();
    out.reference = res.get::<LightReference>().copied();
    out.rig_is_reference = rig_is_reference(&out, &settings);

    if tier == LightingTier::Lit {
        let alpha = res.get::<Time>().map_or(1.0, Time::fixed_alpha);
        let default_height = LightHeight::screen(settings.default_point_height);
        let projection = res.get::<GridProjection>().copied().unwrap_or_default();
        let mut query = world.query::<(
            Entity,
            &PointLight2d,
            Option<&LightHeight>,
            Option<&LightGlow>,
            Option<&Transform>,
            Option<&PreviousTransform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, light, height, glow, transform, previous, global, parent, vis, inherited) in
            query.iter()
        {
            if hidden(vis, inherited) || !positive(light.radius) || !positive(light.intensity) {
                continue;
            }
            let m = interpolated_world_matrix(transform, previous, global, parent, alpha);
            let plane = projection.to_view(m.w_axis.truncate().truncate());
            out.point_lights.push(ExtractedLitPointLight {
                stable_id: entity.to_bits().get(),
                center: height.copied().unwrap_or(default_height).center(plane),
                color: light.color,
                intensity: light.intensity,
                radius: light.radius,
                bands: light.bands.max(1),
                glow: glow.copied(),
            });
        }
        drop(query);
        out.point_lights.sort_unstable_by_key(|l| l.stable_id);

        let mut query = world.query::<(
            Entity,
            &SpotLight,
            Option<&LightHeight>,
            Option<&LightGlow>,
            Option<&Transform>,
            Option<&PreviousTransform>,
            Option<&GlobalTransform>,
            Option<&Parent>,
            Option<&Visibility>,
            Option<&InheritedVisibility>,
        )>();
        for (entity, spot, height, glow, transform, previous, global, parent, vis, inherited) in
            query.iter()
        {
            if hidden(vis, inherited)
                || !positive(spot.radius)
                || !positive(spot.intensity)
                || !positive(spot.outer_deg)
                || !spot.inner_deg.is_finite()
                || !spot.direction.is_finite()
                || spot.direction.length_squared() == 0.0
            {
                continue;
            }
            let m = interpolated_world_matrix(transform, previous, global, parent, alpha);
            let plane = projection.to_view(m.w_axis.truncate().truncate());
            let height = height
                .copied()
                .unwrap_or_else(|| LightHeight::screen(spot.height));
            out.spot_lights.push(ExtractedSpotLight {
                stable_id: entity.to_bits().get(),
                center: height.center(plane),
                direction: spot.direction,
                color: spot.color,
                intensity: spot.intensity,
                radius: spot.radius,
                inner_deg: spot.inner_deg.clamp(0.0, spot.outer_deg.min(180.0)),
                outer_deg: spot.outer_deg.min(180.0),
                glow: glow.copied(),
                bands: spot.bands.max(1),
            });
        }
        drop(query);
        out.spot_lights.sort_unstable_by_key(|l| l.stable_id);
    }
    render_world.insert(out);
}

fn positive(n: f32) -> bool {
    n.is_finite() && n > 0.0
}

fn hidden(vis: Option<&Visibility>, inherited: Option<&InheritedVisibility>) -> bool {
    vis.is_some_and(|v| !v.visible) || inherited.is_some_and(|v| !v.0)
}

fn same_bits3(a: Vec3, b: Vec3) -> bool {
    a.to_array().map(f32::to_bits) == b.to_array().map(f32::to_bits)
}

fn rig_is_reference(l: &ExtractedLighting, settings: &LightingSettings) -> bool {
    let Some(r) = l.reference else {
        return false;
    };
    let [sun] = l.directionals.as_slice() else {
        return false;
    };
    settings.exposure.to_bits() == 1.0f32.to_bits()
        && same_bits3(l.sky.sky, r.sky.sky)
        && same_bits3(l.sky.ground_bounce, r.sky.ground_bounce)
        && l.sky.intensity.to_bits() == r.sky.intensity.to_bits()
        && same_bits3(sun.direction, r.sun_direction)
        && same_bits3(sun.color, r.sun_color)
        && sun.intensity.to_bits() == r.sun_intensity.to_bits()
}

/// What the lighting extract produced this frame (`LookFrameStats::lighting`). All zero while
/// the render-time lighting tier is `Off`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LightingFrameStats {
    /// Sprites with any lighting component.
    pub lit_sprites: u32,
    /// Valid proxies.
    pub proxies: u32,
    pub proxy_parts: u32,
    pub receiver_masks: u32,
    pub emissive_sprites: u32,
    pub invalid_proxies: u32,
    pub directional_lights: u32,
    pub shadowed_directional_lights: u32,
    pub point_lights: u32,
    /// Point and spot lights with a `LightGlow`.
    pub glow_lights: u32,
    pub spot_lights: u32,
    /// Light-space maps rendered this frame (one at Medium, up to two at High).
    pub occlusion_maps: u32,
    /// Shadow directions raised towards vertical to fit the device limit.
    pub elevation_adjustments: u32,
    /// Even the vertical map would exceed the device texture limit.
    pub oversized_maps: u32,
    pub has_reference: bool,
    pub rig_is_reference: bool,
}

impl LightingFrameStats {
    /// Counts the extracted lighting data (pure; `None, None` gives the default).
    pub fn from_extracted(
        lighting: Option<&ExtractedLighting>,
        sprites: Option<&ExtractedLitSprites>,
    ) -> Self {
        let mut s = Self::default();
        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        if let Some(l) = lighting {
            s.directional_lights = count(l.directionals.len());
            s.shadowed_directional_lights =
                count(l.directionals.iter().filter(|d| d.shadows).count());
            s.point_lights = count(l.point_lights.len());
            s.glow_lights = count(
                l.point_lights.iter().filter(|p| p.glow.is_some()).count()
                    + l.spot_lights.iter().filter(|p| p.glow.is_some()).count(),
            );
            s.spot_lights = count(l.spot_lights.len());
            s.has_reference = l.reference.is_some();
            s.rig_is_reference = l.rig_is_reference;
        }
        if let Some(lit) = sprites {
            s.lit_sprites = count(lit.sprites.len());
            for sprite in &lit.sprites {
                if let Some(p) = &sprite.proxy {
                    s.proxies += 1;
                    s.proxy_parts += count(p.parts.len());
                    s.receiver_masks += u32::from(p.receiver_mask.is_some());
                }
                s.emissive_sprites += u32::from(sprite.emissive.is_some());
            }
            s.invalid_proxies = lit.invalid_proxies;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use engine_assets::{AssetServer, ImageAsset};
    use engine_core::RenderLayer;
    use glam::{IVec2, Vec2};

    use super::*;
    use crate::components::{ShadowCaster, Sprite};
    use crate::extract::{ExtractedSprites, extract_sprites};
    use crate::lighting::components::{EmissiveRect, LitMode};
    use crate::lighting::proxy::{ExitGroup, PartShape, ProxyPart, ReceiverMask};
    use crate::look::{
        ExtractedLights, ExtractedShadowCasters, LookQuality, LookSettings, extract_look,
    };

    fn run_extract(world: &World, res: &Resources, rw: &mut Resources) {
        extract_look(world, res, rw);
        extract_lighting(world, res, rw);
        extract_sprites(world, res, rw);
    }

    fn lighting_on(quality: LookQuality) -> LookSettings {
        let mut s = LookSettings {
            quality,
            ..LookSettings::default()
        };
        s.lighting.enabled = true;
        s
    }

    fn tree_proxy() -> LightProxy {
        LightProxy::new(vec![
            ProxyPart::new(PartShape::Cylinder {
                center: Vec2::new(0.0, -3.0),
                radii: Vec2::new(2.0, 1.5),
                h: [0.0, 10.0],
            })
            .in_exit_group(ExitGroup(1)),
            ProxyPart::new(PartShape::Ellipsoid {
                center: Vec3::new(0.0, -2.0, 14.0),
                radii: Vec3::new(6.0, 4.0, 4.0),
            })
            .carved()
            .in_exit_group(ExitGroup(0)),
            ProxyPart::new(PartShape::Box {
                min: Vec3::new(-3.0, -2.0, 0.0),
                max: Vec3::new(3.0, 0.0, 2.0),
            })
            .receiver_only()
            .in_exit_group(ExitGroup(1)),
        ])
    }

    #[test]
    fn extract_lighting_absent_when_lighting_off() {
        let mut world = World::new();
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(4, 4, [255; 4]));
        world.spawn((
            Sprite::new(image),
            Transform::from_xy(5.0, 5.0),
            tree_proxy(),
            LitSurface::new(LitMode::Card),
        ));
        world.spawn((DirectionalLight::from_shadow_screen_angle(14.0, 60.0),));
        world.spawn((
            PointLight2d::new(Color::WHITE, 20.0),
            Transform::from_xy(1.0, 1.0),
        ));
        let mut res = Resources::new();
        res.insert(SkyLight::new(Vec3::ONE, Vec3::splat(0.5)));
        let mut rw = Resources::new();

        // No LookSettings.
        run_extract(&world, &res, &mut rw);
        assert!(rw.get::<ExtractedLighting>().is_none());
        assert!(rw.get::<ExtractedLitSprites>().is_none());

        let disabled = LookSettings::default();
        let quality_off = lighting_on(LookQuality::Off);
        let mut capped = lighting_on(LookQuality::High);
        capped.lighting.mode_cap = LightingTier::Off;
        for (label, off) in [
            ("disabled", disabled),
            ("quality Off", quality_off),
            ("mode_cap Off", capped),
        ] {
            // A Lit frame first, so the Off frame must remove stale data.
            res.insert(lighting_on(LookQuality::High));
            run_extract(&world, &res, &mut rw);
            assert!(rw.get::<ExtractedLighting>().is_some(), "{label}");
            assert_eq!(rw.get::<ExtractedLitSprites>().unwrap().sprites.len(), 1);

            res.insert(off);
            run_extract(&world, &res, &mut rw);
            assert!(rw.get::<ExtractedLighting>().is_none(), "{label}");
            assert!(rw.get::<ExtractedLitSprites>().is_none(), "{label}");
            assert_eq!(rw.get::<ExtractedSprites>().unwrap().sprites.len(), 1);
        }
    }

    #[test]
    fn extract_lighting_copies_rig_and_flags_reference() {
        let mut world = World::new();
        let reference_sun = DirectionalLight::from_shadow_screen_angle(14.0, 60.0)
            .with_color(Vec3::new(1.0, 0.98, 0.94));
        let sky = SkyLight::new(Vec3::new(0.4, 0.45, 1.5), Vec3::new(0.24, 0.27, 0.9));
        let sun = world.spawn((reference_sun,));
        // Hidden, zero-intensity and non-finite lights are skipped.
        world.spawn((reference_sun, Visibility::HIDDEN));
        world.spawn((reference_sun, InheritedVisibility(false)));
        world.spawn((reference_sun.with_intensity(0.0),));
        world.spawn((DirectionalLight::new(Vec3::new(f32::NAN, 0.0, 1.0)),));

        let mut res = Resources::new();
        res.insert(lighting_on(LookQuality::Low));
        res.insert(sky);
        res.insert(LightReference::new(&reference_sun, sky));
        let mut rw = Resources::new();
        run_extract(&world, &res, &mut rw);
        {
            let l = rw.get::<ExtractedLighting>().unwrap();
            assert_eq!(l.directionals.len(), 1);
            assert_eq!(l.directionals[0].stable_id, sun.to_bits().get());
            assert_eq!(l.directionals[0].direction, reference_sun.direction);
            assert!(l.directionals[0].shadows);
            assert_eq!(l.sky, sky);
            assert!(l.reference.is_some());
            assert!(l.rig_is_reference);
            // ProxyMask extracts no point or spot lights.
            assert!(l.point_lights.is_empty() && l.spot_lights.is_empty());
        }

        // Exposure != 1, a different sky, a different sun, or a second light: not the reference.
        let mut exposed = lighting_on(LookQuality::Low);
        exposed.lighting.exposure = 0.75;
        res.insert(exposed);
        run_extract(&world, &res, &mut rw);
        assert!(!rw.get::<ExtractedLighting>().unwrap().rig_is_reference);

        res.insert(lighting_on(LookQuality::Low));
        res.insert(sky.with_intensity(0.5));
        run_extract(&world, &res, &mut rw);
        assert!(!rw.get::<ExtractedLighting>().unwrap().rig_is_reference);

        res.insert(sky);
        world.get::<&mut DirectionalLight>(sun).unwrap().intensity = 0.7;
        run_extract(&world, &res, &mut rw);
        assert!(!rw.get::<ExtractedLighting>().unwrap().rig_is_reference);

        world.get::<&mut DirectionalLight>(sun).unwrap().intensity = 1.0;
        run_extract(&world, &res, &mut rw);
        assert!(rw.get::<ExtractedLighting>().unwrap().rig_is_reference);

        let moon = world.spawn((DirectionalLight::from_shadow_screen_angle(30.0, 50.0)
            .with_intensity(0.25)
            .with_shadows(false),));
        run_extract(&world, &res, &mut rw);
        {
            let l = rw.get::<ExtractedLighting>().unwrap();
            assert_eq!(l.directionals.len(), 2);
            assert!(l.directionals[0].stable_id < l.directionals[1].stable_id);
            assert!(!l.rig_is_reference);
            let stats = LightingFrameStats::from_extracted(Some(l), None);
            assert_eq!(stats.directional_lights, 2);
            assert_eq!(stats.shadowed_directional_lights, 1);
            assert!(stats.has_reference && !stats.rig_is_reference);
        }
        world.despawn(moon).unwrap();

        // No reference resource: never the reference; no sky resource: "no sky".
        res.remove::<LightReference>();
        res.remove::<SkyLight>();
        run_extract(&world, &res, &mut rw);
        let l = rw.get::<ExtractedLighting>().unwrap();
        assert!(l.reference.is_none() && !l.rig_is_reference);
        assert_eq!(l.sky, SkyLight::default());
    }

    #[test]
    fn extract_lighting_point_lights_only_in_lit() {
        let mut world = World::new();
        let warm = Color::rgb(1.0, 0.93, 0.55);
        let a = world.spawn((
            PointLight2d::new(warm, 10.0).with_intensity(0.6),
            Transform::from_xy(40.0, 60.0),
            LightHeight::screen(4.0),
            LightGlow::default(),
        ));
        let b = world.spawn((
            PointLight2d::new(Color::WHITE, 28.0).with_bands(4),
            Transform::from_xy(10.0, 20.0),
            LightHeight::ground(3.0),
        ));
        let c = world.spawn((
            PointLight2d::new(Color::WHITE, 48.0),
            Transform::from_xy(-5.0, 7.0),
        ));
        world.spawn((
            PointLight2d::new(Color::WHITE, 48.0),
            Transform::from_xy(0.0, 0.0),
            Visibility::HIDDEN,
        ));
        world.spawn((
            PointLight2d::new(Color::WHITE, 0.0),
            Transform::from_xy(0.0, 0.0),
        ));
        let spot = world.spawn((
            SpotLight::new(Color::WHITE, 30.0, Vec3::new(0.0, 1.0, -1.0)).with_height(9.0),
            Transform::from_xy(2.0, 3.0),
        ));
        let grounded_spot = world.spawn((
            SpotLight::new(Color::WHITE, 30.0, Vec3::NEG_Z).with_height(9.0),
            Transform::from_xy(2.0, 3.0),
            LightHeight::ground(5.0),
            LightGlow::default(),
        ));

        for outer in [0.0, f32::NAN, f32::INFINITY] {
            world.spawn((SpotLight::new(Color::WHITE, 30.0, Vec3::Z).with_cone(12.0, outer),));
        }
        let mut res = Resources::new();
        // `LookSettings::lights` stays disabled: the lighting query does not depend on it.
        let mut settings = lighting_on(LookQuality::High);
        settings.lighting.default_point_height = 12.0;
        res.insert(settings);
        let mut rw = Resources::new();
        run_extract(&world, &res, &mut rw);
        assert!(rw.get::<ExtractedLights>().unwrap().lights.is_empty());
        {
            let l = rw.get::<ExtractedLighting>().unwrap();
            let ids: Vec<u64> = l.point_lights.iter().map(|p| p.stable_id).collect();
            let mut expected = [a, b, c]
                .into_iter()
                .map(|e| e.to_bits().get())
                .collect::<Vec<_>>();
            expected.sort_unstable();
            assert_eq!(ids, expected);
            let find = |e: Entity| {
                l.point_lights
                    .iter()
                    .find(|p| p.stable_id == e.to_bits().get())
                    .unwrap()
            };
            let pa = find(a);
            assert_eq!(pa.center, Vec3::new(40.0, 64.0, 4.0));
            assert_eq!(pa.color, warm);
            assert_eq!(pa.intensity, 0.6);
            assert_eq!(pa.radius, 10.0);
            assert_eq!(pa.glow, Some(LightGlow::default()));
            let pb = find(b);
            assert_eq!(pb.center, Vec3::new(10.0, 20.0, 3.0));
            assert_eq!(pb.bands, 4);
            assert!(pb.glow.is_none());
            // Default height with the Screen anchor.
            assert_eq!(find(c).center, Vec3::new(-5.0, 19.0, 12.0));

            assert_eq!(l.spot_lights.len(), 2);
            let s = l
                .spot_lights
                .iter()
                .find(|s| s.stable_id == spot.to_bits().get())
                .unwrap();
            assert_eq!(s.center, Vec3::new(2.0, 12.0, 9.0));
            assert_eq!(s.direction, Vec3::new(0.0, 1.0, -1.0));
            assert_eq!((s.inner_deg, s.outer_deg, s.bands), (20.0, 30.0, 4));
            let g = l
                .spot_lights
                .iter()
                .find(|s| s.stable_id == grounded_spot.to_bits().get())
                .unwrap();
            assert_eq!(g.center, Vec3::new(2.0, 3.0, 5.0));
            assert!(g.glow.is_some());

            let stats = LightingFrameStats::from_extracted(Some(l), None);
            assert_eq!(stats.point_lights, 3);
            assert_eq!(stats.glow_lights, 2);
            assert_eq!(stats.spot_lights, 2);
        }

        // ProxyMask: rig only.
        res.insert(lighting_on(LookQuality::Low));
        run_extract(&world, &res, &mut rw);
        let l = rw.get::<ExtractedLighting>().unwrap();
        assert!(l.point_lights.is_empty() && l.spot_lights.is_empty());
    }

    #[test]
    fn extract_sprites_fills_lit_sprites_sparse_in_sprite_order() {
        let mut world = World::new();
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(4, 4, [255; 4]));
        let mask = server.insert(ImageAsset::solid(4, 4, [255, 255, 255, 255]));
        world.spawn((Sprite::new(image.clone()), Transform::from_xy(0.0, 0.0)));
        world.spawn((
            Sprite::new(image.clone()),
            Transform::from_xy(1.0, 0.0),
            tree_proxy().with_receiver_mask(ReceiverMask::new(mask, ExitGroup(1))),
            LightGroup(7),
        ));
        world.spawn((
            Sprite::new(image.clone()),
            Transform::from_xy(2.0, 0.0),
            LitSurface::new(LitMode::Card).with_readability_floor(0.15),
        ));
        world.spawn((
            Sprite::new(image.clone()),
            Transform::from_xy(3.0, 0.0),
            SpriteEmissive::new(vec![EmissiveRect::new(IVec2::ZERO, IVec2::ONE)])
                .with_tint(Color::WHITE),
            RenderLayer::GROUND,
        ));
        // Too many parts: dropped and counted, the entry stays (with its group).
        world.spawn((
            Sprite::new(image.clone()),
            Transform::from_xy(4.0, 0.0),
            LightProxy::new(vec![
                ProxyPart::new(PartShape::Box {
                    min: Vec3::ZERO,
                    max: Vec3::ONE,
                });
                9
            ]),
            LightGroup(9),
        ));
        // Lighting components without a Sprite: ignored.
        world.spawn((tree_proxy(), Transform::from_xy(9.0, 9.0)));

        let mut res = Resources::new();
        res.insert(lighting_on(LookQuality::Medium));
        let mut rw = Resources::new();
        for _ in 0..2 {
            run_extract(&world, &res, &mut rw);
            let sprites = &rw.get::<ExtractedSprites>().unwrap().sprites;
            let lit = rw.get::<ExtractedLitSprites>().unwrap();
            assert_eq!(sprites.len(), 5);
            assert_eq!(lit.sprites.len(), 4, "re-extracting replaces");
            assert_eq!(lit.invalid_proxies, 1);
            assert!(lit.sprites.windows(2).all(|w| w[0].sprite < w[1].sprite));
            for entry in &lit.sprites {
                let x = sprites[entry.sprite as usize].translation.x;
                match x as i32 {
                    1 => {
                        let p = entry.proxy.as_ref().unwrap();
                        assert_eq!(p.parts.len(), 3);
                        assert_eq!(p.receiver_mask.as_ref().unwrap().group, ExitGroup(1));
                        assert_eq!(entry.group, Some(LightGroup(7)));
                        assert_eq!(entry.surface, LitSurface::default());
                    }
                    2 => {
                        assert!(entry.proxy.is_none());
                        assert_eq!(entry.surface.readability_floor, 0.15);
                        assert_eq!(entry.surface.mode, LitMode::Card);
                    }
                    3 => {
                        let e = entry.emissive.as_ref().unwrap();
                        assert_eq!(e.tint, Some(Color::WHITE));
                    }
                    4 => {
                        assert!(entry.proxy.is_none());
                        assert_eq!(entry.group, Some(LightGroup(9)));
                    }
                    other => panic!("unexpected lit sprite at x = {other}"),
                }
            }
            let stats = LightingFrameStats::from_extracted(None, Some(lit));
            assert_eq!(stats.lit_sprites, 4);
            assert_eq!(stats.proxies, 1);
            assert_eq!(stats.proxy_parts, 3);
            assert_eq!(stats.receiver_masks, 1);
            assert_eq!(stats.emissive_sprites, 1);
            assert_eq!(stats.invalid_proxies, 1);
            assert_eq!(stats.directional_lights, 0);
        }
    }

    #[test]
    fn lit_gating_keeps_caster_extraction() {
        let mut world = World::new();
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(4, 8, [255; 4]));
        world.spawn((Sprite::new(image.clone()), Transform::from_xy(0.0, 0.0)));
        let tree = world.spawn((
            Sprite::new(image.clone()).with_pivot(Vec2::new(2.0, 8.0)),
            Transform::from_xy(20.0, 30.0),
            ShadowCaster::new(0.5),
            tree_proxy(),
        ));
        world.spawn((
            Sprite::new(image),
            Transform::from_xy(40.0, 30.0),
            ShadowCaster::new(0.5),
        ));

        let mut res = Resources::new();
        let mut rw = Resources::new();
        for (quality, tier) in [
            (LookQuality::High, LightingTier::Lit),
            (LookQuality::Medium, LightingTier::Lit),
            (LookQuality::Low, LightingTier::ProxyMask),
        ] {
            let mut settings = lighting_on(quality);
            settings.shadows.enabled = true;
            res.insert(settings);
            run_extract(&world, &res, &mut rw);

            let active = ActiveLook::resolve(rw.get::<ExtractedLook>().unwrap(), None);
            assert_eq!(active.lighting, tier);
            assert!(active.shadows, "{tier:?} must keep the shadow mask gate");
            // Silhouettes keep their ADR-0006 meaning until a pass honours the flag (ADR-0007 §7).
            assert_eq!(
                active.silhouettes,
                active.shadows && tier == LightingTier::Off
            );

            let sprites = &rw.get::<ExtractedSprites>().unwrap().sprites;
            let casters = &rw.get::<ExtractedShadowCasters>().unwrap().casters;
            assert_eq!(casters.len(), 2, "{tier:?}: casters still extracted");
            let lit = rw.get::<ExtractedLitSprites>().unwrap();
            assert_eq!(lit.sprites.len(), 1);
            let idx = lit.sprites[0].sprite;
            assert_eq!(sprites[idx as usize].stable_id, tree.to_bits().get());
            assert!(
                casters.iter().any(|c| c.sprite == idx),
                "{tier:?}: the proxied caster and its lit entry share one sprite index"
            );
        }

        // An uncapped Lit extract retains casters because the renderer can cap it to ProxyMask on GL.
        let mut settings = lighting_on(LookQuality::High);
        settings.shadows.enabled = false;
        res.insert(settings);
        run_extract(&world, &res, &mut rw);
        let active = ActiveLook::resolve(rw.get::<ExtractedLook>().unwrap(), None);
        assert_eq!(active.lighting, LightingTier::Lit);
        assert!(active.shadows && !active.silhouettes);
        assert_eq!(rw.get::<ExtractedShadowCasters>().unwrap().casters.len(), 2);
    }

    #[test]
    fn lighting_frame_stats_from_extracted() {
        assert_eq!(
            LightingFrameStats::from_extracted(None, None),
            LightingFrameStats::default()
        );
        let lighting = ExtractedLighting {
            directionals: vec![
                ExtractedDirectionalLight {
                    stable_id: 1,
                    direction: Vec3::Z,
                    color: Vec3::ONE,
                    intensity: 1.0,
                    shadows: true,
                },
                ExtractedDirectionalLight {
                    stable_id: 2,
                    direction: Vec3::Z,
                    color: Vec3::ONE,
                    intensity: 0.2,
                    shadows: false,
                },
            ],
            reference: None,
            rig_is_reference: false,
            point_lights: vec![ExtractedLitPointLight {
                stable_id: 3,
                center: Vec3::ZERO,
                color: Color::WHITE,
                intensity: 1.0,
                radius: 8.0,
                bands: 4,
                glow: Some(LightGlow::default()),
            }],
            ..ExtractedLighting::default()
        };
        let s = LightingFrameStats::from_extracted(Some(&lighting), None);
        assert_eq!(s.directional_lights, 2);
        assert_eq!(s.shadowed_directional_lights, 1);
        assert_eq!(s.point_lights, 1);
        assert_eq!(s.glow_lights, 1);
        assert_eq!(s.spot_lights, 0);
        assert!(!s.has_reference);
        assert_eq!(s.lit_sprites, 0);
    }
}
