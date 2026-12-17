//! `Stage::Extract`: copies visible sprites, the active camera and its zoom into the
//! `RenderWorld`.

use std::collections::BTreeMap;

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::{
    Color, Entity, GlobalTransform, GridProjection, InheritedVisibility, PreviousTransform,
    RenderLayer, Resources, SortingGroup, SpriteMask, SpriteMaskInteraction, Time, Transform,
    ViewportConfig, Visibility, World, YSort,
};
use engine_ecs::Parent;
use engine_platform::WindowResource;
use glam::{Mat2, Mat4, UVec2, Vec2, Vec3};

use crate::DEFAULT_INTERNAL_SIZE;
use crate::camera_rig::CameraZoom;
use crate::components::{Camera2d, ShadowCaster, Sprite, SpritePalette, SpriteRect, SpriteSway};
use crate::lighting::{
    ExtractedLitSprites, LightGroup, LightProxy, LightingTier, LitSurface, SpriteEmissive,
    extract_tier,
};
use crate::look::{ActiveLook, ExtractedLook, ExtractedShadowCaster, ExtractedShadowCasters};
use crate::math::{SceneView, SpriteSortKey, ViewportLayout};
use crate::sway::{SwayClock, sway_sprite};

/// Render-only placement for an entity from an isometric scene. The game keeps
/// its transform, colliders and animation in logical coordinates.
#[derive(Debug, Clone, Copy)]
pub struct ProjectedEntity2d {
    /// Persistent scene ID, used before texture batching for ties at the same depth.
    pub scene_id: u64,
    /// Offset from the logical origin to the art pivot. Starter characters stand
    /// at cell centres. Imported sprites use their animated pivot at the origin.
    pub foot_offset: Vec2,
}

/// A sprite snapshot ready for sorting and instancing.
#[derive(Debug, Clone)]
pub struct ExtractedSprite {
    /// Image to sample.
    pub image: Handle<ImageAsset>,
    /// Optional atlas frame.
    pub source_rect: Option<SpriteRect>,
    /// Horizontal mirror.
    pub flip_x: bool,
    /// Vertical mirror.
    pub flip_y: bool,
    /// Tint colour.
    pub tint: Color,
    /// Pivot in frame pixels.
    pub pivot: Vec2,
    /// Indexed palette remap (`image` is then an index image).
    pub palette: Option<SpritePalette>,
    /// World translation of the pivot (`z` is carried for the depth attachment).
    pub translation: Vec3,
    /// 2×2 linear part (rotation and scale) of the world transform.
    pub linear: Mat2,
    /// Draw-order key.
    pub sort_key: SpriteSortKey,
    /// Stable tie-breaker (entity bits for ECS sprites), so equal keys never flicker.
    pub stable_id: u64,
    /// Hardware stencil mask interaction (`None` by default).
    pub mask_interaction: SpriteMaskInteraction,
}

impl ExtractedSprite {
    /// Builds a snapshot of `sprite` placed by the world matrix `world`.
    pub fn new(sprite: &Sprite, world: &Mat4, sort_key: SpriteSortKey, stable_id: u64) -> Self {
        Self {
            image: sprite.image.clone(),
            source_rect: sprite.source_rect,
            flip_x: sprite.flip_x,
            flip_y: sprite.flip_y,
            tint: sprite.tint,
            pivot: sprite.pivot,
            palette: sprite.palette.clone(),
            translation: world.w_axis.truncate(),
            linear: Mat2::from_cols(
                world.x_axis.truncate().truncate(),
                world.y_axis.truncate().truncate(),
            ),
            sort_key,
            stable_id,
            mask_interaction: SpriteMaskInteraction::NONE,
        }
    }

    /// Builder: sets the sprite's stencil mask interaction.
    #[must_use]
    pub const fn with_mask_interaction(mut self, interaction: SpriteMaskInteraction) -> Self {
        self.mask_interaction = interaction;
        self
    }
}

/// One extracted 2D sprite mask cutout writing a hardware stencil bit (`1 << channel`).
#[derive(Debug, Clone)]
pub struct ExtractedSpriteMask {
    /// Sprite geometry and image/palette defining the mask silhouette (`tint.a` holds `alpha_cutoff`).
    pub sprite: ExtractedSprite,
    /// Alpha threshold (`0.0..=1.0`, exclusive).
    pub alpha_cutoff: f32,
    /// Hardware stencil bit channel (`0..=7`).
    pub channel: u8,
}

/// All active 2D sprite masks extracted for the current frame.
#[derive(Debug, Clone, Default)]
pub struct ExtractedSpriteMasks {
    /// Extracted stencil cutout sprites.
    pub masks: Vec<ExtractedSpriteMask>,
}

/// All sprites extracted this frame. [`extract_sprites`] clears and refills it; other plugins'
/// extract systems registered after `RenderPlugin` may push more (tiles, text glyphs, …).
#[derive(Debug, Clone, Default)]
pub struct ExtractedSprites {
    /// Unsorted sprite snapshots.
    pub sprites: Vec<ExtractedSprite>,
}

/// Camera snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedCamera {
    /// Centre of the view in world pixels.
    pub position: Vec2,
    /// Whole-number zoom (`>= 1`).
    pub zoom: u32,
}

impl From<Camera2d> for ExtractedCamera {
    fn from(c: Camera2d) -> Self {
        Self {
            position: c.position,
            zoom: c.zoom.max(1),
        }
    }
}

/// Per-frame view snapshot: camera plus the viewport configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedView {
    /// Active camera.
    pub camera: ExtractedCamera,
    /// Internal resolution, scaling mode, clear colour.
    pub viewport: ViewportConfig,
}

impl ExtractedView {
    /// World rectangle the scene will cover when presented to an output of `output_size`
    /// physical pixels (margin texels included), or to the bare internal resolution when the
    /// output size is unknown.
    pub fn world_bounds(&self, output_size: Option<UVec2>) -> ExtractedViewBounds {
        let logical = output_size.map_or(self.viewport.internal_size, |size| {
            ViewportLayout::compute(&self.viewport, size).logical_size
        });
        let logical = logical.max(self.viewport.internal_size);
        let (min, max) =
            SceneView::new(self.camera.position, self.camera.zoom, logical).world_bounds();
        ExtractedViewBounds { min, max }
    }
}

/// World-space rectangle visible this frame, written by [`extract_sprites`] next to
/// [`ExtractedView`] so later extract systems (tile chunks, particles) can cull coarse work
/// before pushing sprites. It is computed for the platform window; external targets of a
/// different size may see slightly more or less, so callers should cull with a margin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractedViewBounds {
    /// Top-left world corner (pixels, +Y down).
    pub min: Vec2,
    /// Bottom-right world corner.
    pub max: Vec2,
}

impl ExtractedViewBounds {
    /// The rectangle grown by `margin` world pixels on every side.
    #[must_use]
    pub fn expanded(self, margin: f32) -> Self {
        Self {
            min: self.min - Vec2::splat(margin),
            max: self.max + Vec2::splat(margin),
        }
    }

    /// Whether the rectangle `[min, max)` overlaps these bounds.
    pub fn overlaps(&self, min: Vec2, max: Vec2) -> bool {
        min.x < self.max.x && max.x > self.min.x && min.y < self.max.y && max.y > self.min.y
    }
}

/// Extract system: writes [`ExtractedSprites`], [`ExtractedView`] and [`ExtractedViewBounds`]
/// into the `RenderWorld`, plus [`ExtractedLitSprites`] while the lighting tier is not `Off`
/// (register it after `extract_look` and `extract_lighting`).
///
/// A sprite is skipped when its `Visibility` is hidden or its `InheritedVisibility` is false.
/// Root entities use their `Transform`, interpolated with `PreviousTransform` and
/// `Time::fixed_alpha()` when present; parented entities use `GlobalTransform` (plus the same
/// interpolated local offset).
pub fn extract_sprites(world: &World, res: &Resources, render_world: &mut Resources) {
    let alpha = res.get::<Time>().map_or(1.0, Time::fixed_alpha);

    let view = ExtractedView {
        camera: find_camera(world, res).into(),
        viewport: res
            .get::<ViewportConfig>()
            .cloned()
            .unwrap_or_else(|| ViewportConfig {
                internal_size: DEFAULT_INTERNAL_SIZE,
                ..ViewportConfig::default()
            }),
    };
    let sway_clock = render_world.get::<ExtractedLook>().and_then(|look| {
        ActiveLook::resolve(look, None).sway.then(|| SwayClock {
            time: look.globals.time,
            frequency: look.settings.wind.frequency,
            spatial_frequency: look.settings.wind.spatial_frequency,
            texel_zoom: view
                .camera
                .zoom
                .max(1)
                .saturating_mul(view.viewport.scene_density.max(1)) as f32,
        })
    });
    let assets = res.get::<AssetServer>();
    let window_size = res.get::<WindowResource>().map(|w| w.physical_size);
    render_world.insert(view.world_bounds(window_size));
    render_world.insert(view);

    // `extract_look` ran first (registered before this system). Zero work while shadows are off.
    let want_casters = render_world.get::<ExtractedLook>().is_some_and(|look| {
        let active = ActiveLook::resolve(look, None);
        active.shadows || active.lighting != LightingTier::Off
    });
    let mut casters = render_world
        .remove::<ExtractedShadowCasters>()
        .unwrap_or_default();
    casters.casters.clear();
    // Lighting data only while the lighting tier is not `Off`; otherwise nothing is allocated.
    let mut lit = render_world.remove::<ExtractedLitSprites>();
    if extract_tier(render_world) == LightingTier::Off
        && render_world
            .get::<crate::oblique::ExtractedObliqueMeshes>()
            .is_none()
    {
        lit = None;
    } else {
        let l = lit.get_or_insert_with(ExtractedLitSprites::default);
        l.sprites.clear();
        l.invalid_proxies = 0;
    }

    #[cfg(feature = "materials")]
    let mut surfaces = render_world
        .remove::<crate::material::ExtractedSurfaces>()
        .unwrap_or_default();
    #[cfg(feature = "materials")]
    surfaces.clear();
    #[cfg(feature = "materials")]
    let materials = res.get::<crate::material::MaterialLibrary>();
    let mut sprite_masks = render_world
        .remove::<ExtractedSpriteMasks>()
        .unwrap_or_default();
    sprite_masks.masks.clear();
    let out = render_world.get_or_insert_default::<ExtractedSprites>();
    out.sprites.clear();

    // Shared-ID sorting groups (`group_id != 0`) pick a deterministic anchor (lowest entity bits)
    // across all entities carrying that `group_id` so flat scene documents group atomically too.
    let projection = res.get::<GridProjection>().copied().unwrap_or_default();
    let order = ExtractedSpriteOrder::new(world, alpha, projection);

    let mut query = world.query::<(
        Entity,
        &Sprite,
        Option<&Transform>,
        Option<&PreviousTransform>,
        Option<&GlobalTransform>,
        Option<&Parent>,
        Option<&Visibility>,
        Option<&InheritedVisibility>,
        Option<&RenderLayer>,
        Option<&YSort>,
        Option<&ShadowCaster>,
        Option<&SpriteSway>,
        (
            Option<&LightProxy>,
            Option<&LitSurface>,
            Option<&SpriteEmissive>,
            Option<&LightGroup>,
        ),
        (Option<&SpriteMask>, Option<&SpriteMaskInteraction>),
    )>();
    for (
        entity,
        sprite,
        transform,
        previous,
        global,
        parent,
        vis,
        inherited,
        layer,
        ysort,
        caster,
        sway,
        lighting,
        (mask, mask_interaction),
    ) in query.iter()
    {
        if vis.is_some_and(|v| !v.visible) || inherited.is_some_and(|v| !v.0) {
            continue;
        }
        let world_matrix = interpolated_world_matrix(transform, previous, global, parent, alpha);
        let position = world_matrix.w_axis.truncate().truncate();
        let (pivot, key) = order.placement(
            world,
            entity,
            position,
            layer.copied().unwrap_or_default(),
            ysort,
        );
        let resolved_mask_interaction = resolve_mask_interaction(world, entity, mask_interaction);
        let mut extracted =
            ExtractedSprite::new(sprite, &world_matrix, key, entity.to_bits().get())
                .with_mask_interaction(resolved_mask_interaction);
        // Keep rotation and scale around the current (possibly trimmed or
        // flipped) animation pivot. The same snapshot feeds masks and shadows.
        extracted.translation = pivot.extend(extracted.translation.z);
        if let (Some(clock), Some(sway)) = (&sway_clock, sway) {
            sway_sprite(&mut extracted, sway.amplitude, clock, assets);
        }
        if let Some(mask) = mask {
            if mask.enabled {
                let cutoff = mask.clamped_alpha_cutoff();
                let mut mask_sprite = extracted.clone();
                mask_sprite.tint = Color::rgba(1.0, 1.0, 1.0, cutoff);
                mask_sprite.mask_interaction = SpriteMaskInteraction::NONE;
                sprite_masks.masks.push(ExtractedSpriteMask {
                    sprite: mask_sprite,
                    alpha_cutoff: cutoff,
                    channel: mask.clamped_channel(),
                });
            }
            if !mask.draw_sprite {
                continue;
            }
        }
        #[cfg(feature = "materials")]
        if let Some(binding) = materials.and_then(|m| m.entity_surface(entity)) {
            let i = out.sprites.len();
            surfaces.bind(i..i + 1, binding);
        }
        out.sprites.push(extracted);
        if want_casters && let Some(caster) = caster {
            casters.casters.push(ExtractedShadowCaster {
                sprite: (out.sprites.len() - 1) as u32, // stays valid: ExtractedSprites is append-only
                caster: *caster,
            });
        }
        if let Some(lit) = lit.as_mut() {
            lit.push_components((out.sprites.len() - 1) as u32, lighting);
        }
    }
    #[cfg(feature = "materials")]
    render_world.insert(surfaces);
    render_world.insert(casters);
    render_world.insert(sprite_masks);
    if projection == GridProjection::Isometric2to1 {
        render_world.insert(order);
    } else {
        render_world.remove::<ExtractedSpriteOrder>();
    }
    if let Some(lit) = lit {
        render_world.insert(lit);
    }
}

const MAX_GROUP_ANCESTOR_DEPTH: u32 = 64;

#[derive(Debug, Clone, Copy)]
struct SharedGroupAnchor {
    id: u64,
    outer_key: SpriteSortKey,
}

/// Ordering for this frame's sprites and authored tilemaps. A map belongs to
/// the same sorting groups as its neighbouring sprites, regardless of which
/// extract system runs or when its atlas finished loading.
#[derive(Debug)]
pub struct ExtractedSpriteOrder {
    projection: GridProjection,
    alpha: f32,
    anchors: BTreeMap<u32, SharedGroupAnchor>,
}

impl ExtractedSpriteOrder {
    fn new(world: &World, alpha: f32, projection: GridProjection) -> Self {
        let mut order = Self {
            projection,
            alpha,
            anchors: BTreeMap::new(),
        };
        for (entity, group, vis, inherited) in world
            .query::<(
                Entity,
                &SortingGroup,
                Option<&Visibility>,
                Option<&InheritedVisibility>,
            )>()
            .iter()
        {
            if group.group_id == 0
                || vis.is_some_and(|v| !v.visible)
                || inherited.is_some_and(|v| !v.0)
            {
                continue;
            }
            let id = order.id(world, entity);
            if order.anchors.get(&group.group_id).is_none_or(|a| id < a.id) {
                let outer_key = order.group_key(world, entity, group);
                order
                    .anchors
                    .insert(group.group_id, SharedGroupAnchor { id, outer_key });
            }
        }
        order
    }

    fn projected(&self, world: &World, entity: Entity) -> Option<ProjectedEntity2d> {
        if self.projection == GridProjection::Orthogonal {
            return None;
        }
        world.get::<&ProjectedEntity2d>(entity).ok().map(|e| *e)
    }

    fn id(&self, world: &World, entity: Entity) -> u64 {
        self.projected(world, entity)
            .map_or_else(|| entity.to_bits().get(), |p| p.scene_id)
    }

    fn pivot_and_depth(
        &self,
        position: Vec2,
        projected: Option<ProjectedEntity2d>,
        ysort: Option<&YSort>,
    ) -> (Vec2, f32) {
        let pivot = projected.map_or(position, |p| position + p.foot_offset);
        let pivot = self.projection.to_view(pivot);
        // Explicit YSort offsets are in logical pixels relative to the transform.
        let depth = ysort.map_or(pivot.y, |s| {
            self.projection
                .to_view(position + Vec2::new(0.0, s.foot_offset_y))
                .y
        });
        (pivot, depth)
    }

    fn placement(
        &self,
        world: &World,
        entity: Entity,
        position: Vec2,
        layer: RenderLayer,
        ysort: Option<&YSort>,
    ) -> (Vec2, SpriteSortKey) {
        let projected = self.projected(world, entity);
        let (pivot, depth) = self.pivot_and_depth(position, projected, ysort);
        let inner = SpriteSortKey::from_parts(
            layer.0,
            ysort.map_or(0.0, |s| s.elevation),
            depth,
            ysort.map_or(0, |s| s.z_bias),
        );
        let key = self.grouped(world, entity, inner);
        (
            pivot,
            projected.map_or(key, |p| key.with_scene_order(p.scene_id)),
        )
    }

    /// An authored Aseprite map is a single ordered stack above painted ground.
    /// Without authored placement the tilemap keeps its configured per-layer keys.
    pub fn tilemap_key(
        &self,
        world: &World,
        entity: Entity,
        position: Vec2,
    ) -> Option<SpriteSortKey> {
        self.projected(world, entity)?;
        let ysort = world.get::<&YSort>(entity).ok();
        let layer = world
            .get::<&RenderLayer>(entity)
            .map(|l| *l)
            .unwrap_or_else(|_| {
                if ysort.is_some() || world.get::<&SortingGroup>(entity).is_ok() {
                    RenderLayer::ACTORS
                } else {
                    RenderLayer::GROUND
                }
            });
        Some(
            self.placement(world, entity, position, layer, ysort.as_deref())
                .1,
        )
    }

    fn group_key(&self, world: &World, entity: Entity, group: &SortingGroup) -> SpriteSortKey {
        let transform = world.get::<&Transform>(entity).ok();
        let previous = world.get::<&PreviousTransform>(entity).ok();
        let global = world.get::<&GlobalTransform>(entity).ok();
        let parent = world.get::<&Parent>(entity).ok();
        let position = interpolated_world_matrix(
            transform.as_deref(),
            previous.as_deref(),
            global.as_deref(),
            parent.as_deref(),
            self.alpha,
        )
        .w_axis
        .truncate()
        .truncate();
        let ysort = world.get::<&YSort>(entity).ok();
        let (_, depth) =
            self.pivot_and_depth(position, self.projected(world, entity), ysort.as_deref());
        SpriteSortKey::from_parts(
            group.layer.0,
            ysort.as_deref().map_or(0.0, |y| y.elevation),
            depth,
            group.order,
        )
    }

    fn grouped(&self, world: &World, entity: Entity, inner: SpriteSortKey) -> SpriteSortKey {
        let mut current = entity;
        for _ in 0..=MAX_GROUP_ANCESTOR_DEPTH {
            if let Ok(group) = world.get::<&SortingGroup>(current) {
                let token = if group.group_id == 0 {
                    (1u64 << 63) | self.id(world, current)
                } else {
                    u64::from(group.group_id)
                };
                let outer = if !group.sort_at_root {
                    self.group_key(world, entity, &group)
                } else if group.group_id == 0 {
                    self.group_key(world, current, &group)
                } else {
                    self.anchors
                        .get(&group.group_id)
                        .map_or(inner, |a| a.outer_key)
                };
                return SpriteSortKey::in_group(outer, token, inner);
            }
            let Ok(parent) = world.get::<&Parent>(current) else {
                break;
            };
            let next = parent.0;
            if next == current {
                break;
            }
            current = next;
        }
        inner
    }
}

fn resolve_mask_interaction(
    world: &World,
    entity: Entity,
    direct: Option<&SpriteMaskInteraction>,
) -> SpriteMaskInteraction {
    if let Some(inter) = direct {
        return *inter;
    }
    let mut current = entity;
    for _ in 0..MAX_GROUP_ANCESTOR_DEPTH {
        let Ok(parent) = world.get::<&Parent>(current) else {
            break;
        };
        let next = parent.0;
        if next == current {
            break;
        }
        if let Ok(inter) = world.get::<&SpriteMaskInteraction>(next) {
            return *inter;
        }
        current = next;
    }
    SpriteMaskInteraction::NONE
}

pub(crate) fn interpolated_world_matrix(
    transform: Option<&Transform>,
    previous: Option<&PreviousTransform>,
    global: Option<&GlobalTransform>,
    parent: Option<&Parent>,
    alpha: f32,
) -> Mat4 {
    let interpolated = match (transform, previous) {
        (Some(t), Some(p)) => Some(Transform::interpolate(&p.0, t, alpha)),
        (Some(t), None) => Some(*t),
        _ => None,
    };
    match (parent, global, interpolated) {
        (Some(_), Some(g), local) => {
            let mut m = g.0;
            if let (Some(local), Some(t)) = (local, transform) {
                let delta = local.position - t.position;
                m.w_axis += delta.extend(0.0);
            }
            m
        }
        (_, _, Some(local)) => local.compute_matrix(),
        (_, Some(g), None) => g.0,
        (_, None, None) => Mat4::IDENTITY,
    }
}

/// The `Camera2d` entity with the lowest id (`Entity::to_bits`): the camera
/// [`extract_sprites`] renders and [`extract_view_zoom`] reads the zoom of.
fn camera_entity(world: &World) -> Option<(Entity, Camera2d)> {
    let mut query = world.query::<(Entity, &Camera2d)>();
    query
        .iter()
        .min_by_key(|(e, _)| e.to_bits().get())
        .map(|(e, c)| (e, *c))
}

/// Entity camera with the lowest id, else a `Camera2d` resource, else the default camera.
fn find_camera(world: &World, res: &Resources) -> Camera2d {
    camera_entity(world)
        .map(|(_, c)| c)
        .or_else(|| res.get::<Camera2d>().copied())
        .unwrap_or_default()
}

/// The zoom of the rendered camera, in the `RenderWorld` only while it has a [`CameraZoom`]
/// with `steps > 0` (written by [`extract_view_zoom`]).
///
/// The renderer draws `min(steps, n)` integer composite-scale steps of the output's layout,
/// where `n` is the number of whole-texel steps within [`max_ratio`](Self::max_ratio); a step
/// count that leaves the layout unchanged draws the unzoomed frame (camera ADR-0009 §10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractedViewZoom {
    /// Zoom steps above the layout's scale (always above 0).
    pub steps: u32,
    /// `CameraZoom::max_ratio_milli` of the camera.
    pub max_ratio_milli: Option<u32>,
}

impl ExtractedViewZoom {
    /// The ratio the renderer clamps the steps to (`CameraZoom::max_ratio`).
    pub fn max_ratio(&self) -> f32 {
        CameraZoom {
            steps: self.steps,
            max_ratio_milli: self.max_ratio_milli,
        }
        .max_ratio()
    }
}

/// Extract system (registered by `RenderPlugin`): inserts [`ExtractedViewZoom`] when the
/// rendered camera (the `Camera2d` entity [`extract_sprites`] picks) has a [`CameraZoom`] with
/// `steps > 0`, and removes it otherwise (no camera entity, no component, or 0 steps), because
/// the `RenderWorld` keeps resources between frames. Without a zoomed camera the frame path is
/// unchanged.
pub fn extract_view_zoom(world: &World, _res: &Resources, render_world: &mut Resources) {
    let zoom = camera_entity(world)
        .and_then(|(e, _)| world.get::<&CameraZoom>(e).ok().map(|z| *z))
        .filter(|z| z.steps > 0);
    match zoom {
        Some(z) => {
            render_world.insert(ExtractedViewZoom {
                steps: z.steps,
                max_ratio_milli: z.max_ratio_milli,
            });
        }
        None => {
            render_world.remove::<ExtractedViewZoom>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_assets::AssetServer;

    #[test]
    fn extracts_visible_sprites_camera_and_viewport() {
        let mut world = World::new();
        let mut server = AssetServer::new("assets");
        let image = server.insert(ImageAsset::solid(2, 2, [1, 2, 3, 255]));

        world.spawn((Camera2d::new(Vec2::new(5.0, 6.0)).with_zoom(2),));
        world.spawn((
            Sprite::new(image.clone()),
            Transform::from_xyz(10.0, 20.0, 1.0),
            RenderLayer::OVERHEAD,
        ));
        world.spawn((Sprite::new(image.clone()), Visibility::HIDDEN));
        world.spawn((Sprite::new(image.clone()), InheritedVisibility(false)));
        world.spawn((
            Sprite::new(image),
            Transform::from_xy(30.0, 0.0),
            PreviousTransform(Transform::from_xy(10.0, 0.0)),
        ));

        let res = Resources::new();
        let mut render_world = Resources::new();
        extract_sprites(&world, &res, &mut render_world);

        let view = render_world.get::<ExtractedView>().unwrap();
        assert_eq!(view.camera.position, Vec2::new(5.0, 6.0));
        assert_eq!(view.camera.zoom, 2);
        assert_eq!(view.viewport.internal_size, DEFAULT_INTERNAL_SIZE);

        let sprites = &render_world.get::<ExtractedSprites>().unwrap().sprites;
        assert_eq!(sprites.len(), 2);
        let overhead = sprites
            .iter()
            .find(|s| s.sort_key.layer() == RenderLayer::OVERHEAD.0)
            .unwrap();
        assert_eq!(overhead.translation, Vec3::new(10.0, 20.0, 1.0));
        assert_eq!(overhead.linear, Mat2::IDENTITY);
        // No `Time` resource: alpha = 1, i.e. the current transform.
        assert!(sprites.iter().any(|s| s.translation.x == 30.0));

        // Re-extracting replaces, never accumulates.
        extract_sprites(&world, &res, &mut render_world);
        assert_eq!(
            render_world
                .get::<ExtractedSprites>()
                .unwrap()
                .sprites
                .len(),
            2
        );
    }

    #[test]
    fn diamond_billboards_cross_at_their_projected_feet_and_keep_the_animated_pivot() {
        let mut world = World::new();
        let mut assets = AssetServer::new("");
        let image = assets.insert(ImageAsset::solid(32, 64, [255; 4]));
        let mut actor = Sprite::new(image.clone());
        actor.pivot = Vec2::new(9.0, 29.0);
        actor.source_rect = Some(SpriteRect::new(0, 0, 18, 30));
        let mut pose = Transform::from_xy(48.0, 0.0);
        pose.scale.x = 2.0;
        let walker = world.spawn((
            actor,
            pose,
            ProjectedEntity2d {
                scene_id: 2,
                foot_offset: Vec2::ZERO,
            },
            SpriteMask::new(0).with_draw_sprite(true),
        ));
        // Actor and tall prop share projected Y at (48 + 0) == (0 + 16 + 16 + 16).
        let prop = world.spawn((
            Sprite::new(image),
            Transform::from_xy(0.0, 16.0),
            ProjectedEntity2d {
                scene_id: 1,
                foot_offset: Vec2::splat(16.0),
            },
        ));
        let mut res = Resources::new();
        let mut rw = Resources::new();
        res.insert(GridProjection::Isometric2to1);
        let get = |rw: &Resources, e: Entity| {
            rw.get::<ExtractedSprites>()
                .unwrap()
                .sprites
                .iter()
                .find(|s| s.stable_id == e.to_bits().get())
                .unwrap()
                .clone()
        };
        for (x, in_front) in [(44.0, false), (48.0, true), (52.0, true)] {
            world.get::<&mut Transform>(walker).unwrap().position.x = x;
            extract_sprites(&world, &res, &mut rw);
            let (a, p) = (get(&rw, walker), get(&rw, prop));
            assert_eq!(a.sort_key > p.sort_key, in_front);
            assert_eq!(p.translation, Vec3::new(-8.0, 12.0, 0.0));
            assert_eq!(a.translation, Vec3::new(x * 0.5, x * 0.25, 0.0));
            assert_eq!(a.linear, Mat2::from_diagonal(Vec2::new(2.0, 1.0)));
            assert_eq!(a.pivot, Vec2::new(9.0, 29.0));
            assert_eq!(
                rw.get::<ExtractedSpriteMasks>().unwrap().masks[0]
                    .sprite
                    .translation,
                a.translation
            );
        }
        {
            let mut next = world.get::<&mut Sprite>(walker).unwrap();
            next.source_rect = Some(SpriteRect::new(1, 32, 16, 24));
            next.pivot = Vec2::new(5.0, 20.0);
            next.flip_x = true;
        }
        extract_sprites(&world, &res, &mut rw);
        let a = get(&rw, walker);
        let quad = crate::pack_sprite_instance(&a, UVec2::new(32, 64)).unwrap();
        assert_eq!(quad.origin, [4.0, -7.0]); // (26 - 2 * (16-5), 13 - 20)
        assert_eq!(quad.axis_x, [32.0, 0.0]);
        assert_eq!(quad.axis_y, [0.0, 24.0]);
        // A scene switch restores the original camera space and clears frame state.
        res.remove::<GridProjection>();
        extract_sprites(&world, &res, &mut rw);
        assert_eq!(get(&rw, walker).translation, Vec3::new(52.0, 0.0, 0.0));
        assert!(!rw.contains::<ExtractedSpriteOrder>());
    }

    #[test]
    fn diamond_shared_group_uses_visible_scene_id_and_projects_explicit_offset_once() {
        let mut world = World::new();
        let mut assets = AssetServer::new("");
        let image = assets.insert(ImageAsset::solid(4, 4, [255; 4]));
        let group = SortingGroup::shared(7, RenderLayer::ACTORS, 0);
        let marker = |scene_id| ProjectedEntity2d {
            scene_id,
            foot_offset: Vec2::splat(8.0),
        };
        // Spawn out of scene order. The anchor sorts at (80 + 4 + 12) / 4 = 24,
        // although its drawn pivot is (80 + 4 + 16) / 4 = 25.
        world.spawn((
            Sprite::new(image.clone()),
            Transform::from_xy(180.0, 0.0),
            marker(4),
            group,
        ));
        world.spawn((
            Sprite::new(image.clone()),
            Transform::from_xy(80.0, 4.0),
            marker(2),
            group,
            YSort {
                foot_offset_y: 12.0,
                ..Default::default()
            },
        ));
        world.spawn((Transform::default(), marker(1), group, Visibility::HIDDEN));
        for x in [94.0, 98.0] {
            world.spawn((Sprite::new(image.clone()), Transform::from_xy(x, 0.0)));
        }
        let mut res = Resources::new();
        res.insert(GridProjection::Isometric2to1);
        let mut rw = Resources::new();
        extract_sprites(&world, &res, &mut rw);
        let sprites = &mut rw.get_mut::<ExtractedSprites>().unwrap().sprites;
        sprites.sort_by_key(|s| s.sort_key);
        assert_eq!(
            sprites
                .iter()
                .map(|s| s.sort_key.group_token())
                .collect::<Vec<_>>(),
            [0, 7, 7, 0]
        );
        assert_eq!(sprites[1].translation.y, 25.0);
        assert_eq!(sprites[2].translation.y, 49.0);
    }

    #[test]
    fn extract_look_only_with_settings() {
        let world = World::new();
        let mut res = Resources::new();
        let mut render_world = Resources::new();

        crate::look::extract_look(&world, &res, &mut render_world);
        assert!(render_world.get::<ExtractedLook>().is_none());
        assert!(
            render_world
                .get::<crate::look::ExtractedLights>()
                .unwrap()
                .lights
                .is_empty()
        );

        res.insert(crate::look::LookSettings::default());
        crate::look::extract_look(&world, &res, &mut render_world);
        assert!(render_world.get::<ExtractedLook>().is_some());

        res.remove::<crate::look::LookSettings>();
        crate::look::extract_look(&world, &res, &mut render_world);
        assert!(render_world.get::<ExtractedLook>().is_none());
    }

    #[test]
    fn extract_look_collects_visible_lights_at_medium_and_above() {
        use crate::components::PointLight2d;
        use crate::look::{ExtractedLights, LookQuality, LookSettings, extract_look};

        let mut world = World::new();
        world.spawn((
            PointLight2d::new(Color::rgb(1.0, 0.5, 0.25), 48.0)
                .with_intensity(0.5)
                .with_bands(4),
            Transform::from_xy(40.0, 60.0),
            PreviousTransform(Transform::from_xy(10.0, 20.0)),
        ));
        // Hidden light -> skipped
        world.spawn((
            PointLight2d::new(Color::WHITE, 32.0),
            Transform::from_xy(1.0, 2.0),
            Visibility { visible: false },
        ));
        // Inherited hidden -> skipped
        world.spawn((
            PointLight2d::new(Color::WHITE, 32.0),
            Transform::from_xy(3.0, 4.0),
            InheritedVisibility(false),
        ));
        // Zero radius & zero intensity -> skipped
        world.spawn((
            PointLight2d::new(Color::WHITE, 0.0),
            Transform::from_xy(5.0, 6.0),
        ));
        world.spawn((
            PointLight2d::new(Color::WHITE, 24.0).with_intensity(0.0),
            Transform::from_xy(7.0, 8.0),
        ));

        let mut res = Resources::new();
        let mut settings = LookSettings {
            quality: LookQuality::Medium,
            ..LookSettings::default()
        };
        settings.lights.enabled = true;
        res.insert(settings);

        let mut render_world = Resources::new();
        extract_look(&world, &res, &mut render_world);

        let lights = &render_world.get::<ExtractedLights>().unwrap().lights;
        assert_eq!(lights.len(), 1);
        assert_eq!(lights[0].position, Vec2::new(40.0, 60.0));
        assert_eq!(lights[0].color, [0.5, 0.25, 0.125, 1.0]);
        assert_eq!(lights[0].radius, 48.0);
        assert_eq!(lights[0].bands, 4);

        res.insert(GridProjection::Isometric2to1);
        extract_look(&world, &res, &mut render_world);
        let light = &render_world.get::<ExtractedLights>().unwrap().lights[0];
        assert_eq!(light.position, Vec2::new(-10.0, 25.0));
        assert_eq!(light.radius, 48.0);

        // Low quality extracts no lights.
        res.get_mut::<LookSettings>().unwrap().quality = LookQuality::Low;
        extract_look(&world, &res, &mut render_world);
        assert!(
            render_world
                .get::<ExtractedLights>()
                .unwrap()
                .lights
                .is_empty()
        );
    }

    /// A spot light glows at the ground point under it, from its height above, with its cone:
    /// placed as the `Lit` tier places it, by its own height or a `LightHeight`.
    #[test]
    fn extracts_spot_lights_for_the_glow_at_their_ground_point() {
        use crate::lighting::{LightHeight, SpotLight};
        use crate::look::{ExtractedLights, LookQuality, LookSettings, extract_look};

        let mut world = World::new();
        let warm = Color::rgb(1.0, 0.5, 0.25);
        world.spawn((
            SpotLight::new(warm, 30.0, Vec3::new(0.0, 0.0, -2.0))
                .with_height(10.0)
                .with_intensity(0.5)
                .with_cone(20.0, 40.0),
            Transform::from_xy(40.0, 50.0),
        ));
        world.spawn((
            SpotLight::new(Color::WHITE, 30.0, Vec3::X).with_height(10.0),
            Transform::from_xy(5.0, 6.0),
            LightHeight::ground(3.0),
        ));
        // Hidden, without intensity, or with no direction or cone, a spot glows nowhere.
        world.spawn((
            SpotLight::new(Color::WHITE, 30.0, Vec3::X),
            Transform::from_xy(0.0, 0.0),
            Visibility::HIDDEN,
        ));
        world.spawn((SpotLight::new(Color::WHITE, 30.0, Vec3::X).with_intensity(0.0),));
        world.spawn((SpotLight::new(Color::WHITE, 30.0, Vec3::ZERO),));
        world.spawn((SpotLight::new(Color::WHITE, 30.0, Vec3::X).with_cone(0.0, 0.0),));

        let mut res = Resources::new();
        let mut settings = LookSettings {
            quality: LookQuality::Medium,
            ..LookSettings::default()
        };
        settings.lights.enabled = true;
        res.insert(settings);
        let mut render_world = Resources::new();
        extract_look(&world, &res, &mut render_world);

        let mut lights = render_world
            .get::<ExtractedLights>()
            .unwrap()
            .lights
            .clone();
        lights.sort_by(|a, b| a.position.x.total_cmp(&b.position.x));
        assert_eq!(lights.len(), 2, "{lights:?}");
        // Drawn at (5, 6) on a pole 3 px high: its ground point is (5, 6).
        let pole = lights[0].cone.unwrap();
        assert_eq!(lights[0].position, Vec2::new(5.0, 6.0));
        assert_eq!((pole.height, pole.axis), (3.0, Vec3::X));
        // Drawn at (40, 50), 10 px up: its ground point is 10 px lower on screen.
        let lamp = lights[1].cone.unwrap();
        assert_eq!(lights[1].position, Vec2::new(40.0, 60.0));
        assert_eq!((lamp.height, lamp.axis), (10.0, Vec3::NEG_Z));
        assert!((lamp.cos_inner - 20f32.to_radians().cos()).abs() < 1e-6);
        assert!((lamp.cos_outer - 40f32.to_radians().cos()).abs() < 1e-6);
        assert_eq!(lights[1].color, [0.5, 0.25, 0.125, 1.0]);
        assert_eq!((lights[1].radius, lights[1].bands), (30.0, 4));

        res.insert(GridProjection::Isometric2to1);
        extract_look(&world, &res, &mut render_world);
        let lights = &render_world.get::<ExtractedLights>().unwrap().lights;
        assert!(lights.iter().any(|l| {
            l.position == Vec2::new(-5.0, 32.5)
                && l.cone
                    .is_some_and(|c| c.axis == Vec3::NEG_Z && c.height == 10.0)
        }));
    }

    #[test]
    fn extracts_shadow_casters_with_sprite_indices_only_when_enabled() {
        use crate::look::{LookSettings, extract_look};

        let mut world = World::new();
        let mut server = AssetServer::new("assets");
        let image = server.insert(ImageAsset::solid(4, 4, [255, 255, 255, 255]));

        world.spawn((Sprite::new(image.clone()), Transform::from_xy(12.0, 34.0)));
        world.spawn((
            Sprite::new(image),
            Transform::from_xy(56.0, 78.0),
            ShadowCaster::new(0.5),
        ));
        // ShadowCaster without Sprite -> ignored
        world.spawn((Transform::from_xy(90.0, 100.0), ShadowCaster::new(0.8)));

        let mut res = Resources::new();
        let mut render_world = Resources::new();

        // No LookSettings -> 0 casters.
        extract_look(&world, &res, &mut render_world);
        extract_sprites(&world, &res, &mut render_world);
        assert!(
            render_world
                .get::<ExtractedShadowCasters>()
                .unwrap()
                .casters
                .is_empty()
        );

        // Shadows enabled -> 1 caster pointing at the right sprite translation.
        let mut settings = LookSettings::default();
        settings.shadows.enabled = true;
        res.insert(settings);
        extract_look(&world, &res, &mut render_world);
        extract_sprites(&world, &res, &mut render_world);

        let casters = &render_world
            .get::<ExtractedShadowCasters>()
            .unwrap()
            .casters;
        assert_eq!(casters.len(), 1);
        let sprites = &render_world.get::<ExtractedSprites>().unwrap().sprites;
        let idx = casters[0].sprite as usize;
        assert_eq!(sprites[idx].translation.truncate(), Vec2::new(56.0, 78.0));
        assert_eq!(casters[0].caster, ShadowCaster::new(0.5));

        // Re-extracting replaces the list cleanly.
        extract_look(&world, &res, &mut render_world);
        extract_sprites(&world, &res, &mut render_world);
        assert_eq!(
            render_world
                .get::<ExtractedShadowCasters>()
                .unwrap()
                .casters
                .len(),
            1
        );
    }

    #[test]
    fn extract_shears_swaying_sprites_only_when_wind_is_active() {
        use crate::look::{FrameGlobals, LookQuality, LookSettings, WindSettings};

        let mut world = World::new();
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(4, 8, [255; 4]));

        let e_sway = world.spawn((
            Sprite::new(image.clone()).with_pivot(Vec2::new(2.0, 8.0)),
            Transform::from_xy(10.0, 20.0),
            SpriteSway::new(1.0),
        ));
        let e_still = world.spawn((
            Sprite::new(image).with_pivot(Vec2::new(2.0, 8.0)),
            Transform::from_xy(30.0, 20.0),
        ));

        let mut res = Resources::new();
        res.insert(server);
        let mut render_world = Resources::new();

        let make_look = |quality: LookQuality, enabled: bool, reduced_motion: bool| ExtractedLook {
            settings: LookSettings {
                quality,
                wind: WindSettings {
                    enabled,
                    frequency: 1.0,
                    spatial_frequency: 0.0,
                },
                ..LookSettings::default()
            },
            globals: FrameGlobals {
                time: std::f32::consts::FRAC_PI_2,
                ..FrameGlobals::default()
            },
            reduced_motion,
        };

        // 1. No look -> IDENTITY
        extract_sprites(&world, &res, &mut render_world);
        for s in &render_world.get::<ExtractedSprites>().unwrap().sprites {
            assert_eq!(s.linear, Mat2::IDENTITY);
        }

        // 2. Disabled, Off, or reduced_motion -> IDENTITY
        for look in [
            make_look(LookQuality::High, false, false),
            make_look(LookQuality::Off, true, false),
            make_look(LookQuality::High, true, true),
        ] {
            render_world.insert(look);
            extract_sprites(&world, &res, &mut render_world);
            for s in &render_world.get::<ExtractedSprites>().unwrap().sprites {
                assert_eq!(s.linear, Mat2::IDENTITY);
            }
        }

        // 3. Low + wind enabled + amp 1 -> swaying y_axis.x == -0.125, still == IDENTITY
        render_world.insert(make_look(LookQuality::Low, true, false));
        extract_sprites(&world, &res, &mut render_world);
        {
            let sprites = &render_world.get::<ExtractedSprites>().unwrap().sprites;
            let swayed = sprites
                .iter()
                .find(|s| s.stable_id == e_sway.to_bits().get())
                .unwrap();
            let still = sprites
                .iter()
                .find(|s| s.stable_id == e_still.to_bits().get())
                .unwrap();
            assert_eq!(swayed.linear.y_axis.x, -0.125);
            assert_eq!(still.linear, Mat2::IDENTITY);
        }

        // 4. scene_density 2 with amp 0.5 -> dx = 0.5, s = -0.5 / 8.0 == -0.0625
        world.get::<&mut SpriteSway>(e_sway).unwrap().amplitude = 0.5;
        res.insert(ViewportConfig {
            scene_density: 2,
            ..ViewportConfig::default()
        });
        extract_sprites(&world, &res, &mut render_world);
        let sprites = &render_world.get::<ExtractedSprites>().unwrap().sprites;
        let swayed = sprites
            .iter()
            .find(|s| s.stable_id == e_sway.to_bits().get())
            .unwrap();
        assert_eq!(swayed.linear.y_axis.x, -0.0625);
    }

    #[test]
    fn extract_resolves_hierarchy_and_shared_sorting_groups_and_sprite_masks() {
        let mut world = World::new();
        let res = Resources::new();
        let mut render_world = Resources::new();
        let mut server = AssetServer::new("assets");
        let img = server.insert(ImageAsset::solid(4, 4, [255, 255, 255, 255]));

        // 1. Hierarchy-scoped SortingGroup rooted at y=100 with children at y=90 and y=110.
        let root = world.spawn((
            Transform::from_xy(0.0, 100.0),
            SortingGroup::new(RenderLayer::ACTORS, 0),
            SpriteMaskInteraction::visible_inside(1),
        ));
        let cape = world.spawn((
            Sprite::new(img.clone()),
            Transform::from_xy(0.0, -10.0),
            GlobalTransform(Mat4::from_translation(Vec3::new(0.0, 90.0, 0.0))),
            Parent(root),
            YSort {
                z_bias: -1,
                ..Default::default()
            },
        ));
        let hat = world.spawn((
            Sprite::new(img.clone()),
            Transform::from_xy(0.0, 10.0),
            GlobalTransform(Mat4::from_translation(Vec3::new(0.0, 110.0, 0.0))),
            Parent(root),
            YSort {
                z_bias: 1,
                ..Default::default()
            },
            // Explicit NONE overrides inherited ancestor mask interaction.
            SpriteMaskInteraction::NONE,
        ));
        let pillar = world.spawn((Sprite::new(img.clone()), Transform::from_xy(0.0, 102.0)));

        // 2. Shared-ID SortingGroup (flat entities, no Parent) anchored at y=50.
        let shared_a = world.spawn((
            Sprite::new(img.clone()),
            Transform::from_xy(0.0, 50.0),
            SortingGroup::shared(7, RenderLayer::ACTORS, 0),
        ));
        let shared_b = world.spawn((
            Sprite::new(img.clone()),
            Transform::from_xy(0.0, 75.0),
            SortingGroup::shared(7, RenderLayer::ACTORS, 0),
        ));
        let mid_outside = world.spawn((Sprite::new(img.clone()), Transform::from_xy(0.0, 60.0)));

        // 3. Stencil-only SpriteMask (draw_sprite=false) + visible mask (draw_sprite=true).
        let stencil_only = world.spawn((
            Sprite::new(img.clone()),
            Transform::from_xy(10.0, 20.0),
            SpriteMask::new(1).with_alpha_cutoff(0.4),
        ));
        let visible_mask = world.spawn((
            Sprite::new(img),
            Transform::from_xy(30.0, 40.0),
            SpriteMask::new(2)
                .with_alpha_cutoff(0.25)
                .with_draw_sprite(true),
        ));

        extract_sprites(&world, &res, &mut render_world);
        let sprites = &render_world.get::<ExtractedSprites>().unwrap().sprites;
        let masks = &render_world.get::<ExtractedSpriteMasks>().unwrap().masks;

        assert_eq!(masks.len(), 2);
        assert!(
            masks
                .iter()
                .any(|m| m.channel == 1 && (m.alpha_cutoff - 0.4).abs() < 1e-6)
        );
        assert!(
            masks
                .iter()
                .any(|m| m.channel == 2 && (m.alpha_cutoff - 0.25).abs() < 1e-6)
        );
        // Stencil-only mask is excluded from color sprites; draw_sprite=true mask is kept.
        assert!(
            sprites
                .iter()
                .all(|s| s.stable_id != stencil_only.to_bits().get())
        );
        assert!(
            sprites
                .iter()
                .any(|s| s.stable_id == visible_mask.to_bits().get())
        );

        let by_entity = |e: Entity| {
            sprites
                .iter()
                .find(|s| s.stable_id == e.to_bits().get())
                .unwrap()
        };
        // Hierarchy group stays atomic before outside pillar at y=102.
        assert!(by_entity(cape).sort_key < by_entity(hat).sort_key);
        assert!(by_entity(hat).sort_key < by_entity(pillar).sort_key);
        assert_eq!(
            by_entity(cape).mask_interaction,
            SpriteMaskInteraction::visible_inside(1)
        );
        assert_eq!(by_entity(hat).mask_interaction, SpriteMaskInteraction::NONE);

        // Shared group_id=7 stays atomic before mid_outside at y=60.
        assert!(by_entity(shared_a).sort_key < by_entity(shared_b).sort_key);
        assert!(by_entity(shared_b).sort_key < by_entity(mid_outside).sort_key);
    }
}
