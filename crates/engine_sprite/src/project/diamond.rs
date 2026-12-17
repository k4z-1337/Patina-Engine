//! The same upright sprite and projected ground quads serve Studio and headless
//! hit tests. Resolve visual order before deciding which overlapping actor wins.

use super::{SpriteDocument, StillFrame};
use engine_core::{GridProjection, RenderLayer, SortingGroup};
use engine_render::SpriteSortKey;
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId,
    sorting_mask::{RENDER_LAYER_COMPONENT, SORTING_GROUP_COMPONENT, YSORT_COMPONENT},
    sprite_source::{COMPONENT, SpriteSource, TILE_COMPONENT, TileSource},
    starter::{self, AtlasRect, sprite_rects},
};
use engine_tilemap::aseprite::ImportedTilemap;
use glam::{Mat2, UVec2, Vec2};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path, sync::OnceLock};

type Components = BTreeMap<String, Value>;
type Anchors = BTreeMap<u32, SpriteSortKey>;
const ISO: GridProjection = GridProjection::Isometric2to1;

/// Color and stencil coverage are independent. Even a disabled sprite mask
/// hides the underlying sprite unless draw_sprite is set. Imported tilemaps
/// produce tile quads directly and never pass through sprite extraction.
pub fn draws_color(components: &Components) -> bool {
    components.contains_key(TILE_COMPONENT)
        || components
            .get(engine_scene::sorting_mask::SPRITE_MASK_COMPONENT)
            .is_none_or(|mask| mask["draw_sprite"] == true)
}

pub fn linear(transform: Option<&Value>) -> Mat2 {
    let Some(t) = transform else {
        return Mat2::IDENTITY;
    };
    let angle = serde_json::from_value::<f32>(t["rotation_deg"].clone()).unwrap_or_default();
    let scale = serde_json::from_value::<[f32; 2]>(t["scale_xy"].clone()).unwrap_or([1.; 2]);
    Mat2::from_angle(angle.to_radians()) * Mat2::from_diagonal(Vec2::from(scale))
}

pub fn billboard(foot: Vec2, linear: Mat2, offset: Vec2, size: Vec2) -> (Vec2, Mat2) {
    // Match pack_sprite_instance_for_zoom at the player's 1x internal scale,
    // including origins exactly halfway between two negative coordinates.
    let origin = (foot + linear * offset + Vec2::splat(0.5)).floor();
    (origin, linear * Mat2::from_diagonal(size))
}

pub fn tile(pos: Vec2, linear: Mat2, offset: Vec2, size: Vec2) -> (Vec2, Mat2) {
    let projection = GridProjection::Isometric2to1;
    let origin = projection.to_view(pos + linear * offset);
    let axes = projection.matrix() * linear * Mat2::from_diagonal(size);
    (origin, axes)
}

/// Sprite order at its ground contact, including an optional outer group.
pub struct DiamondDepth {
    inner: SpriteSortKey,
    group: Option<(SortingGroup, SpriteSortKey)>,
}

impl DiamondDepth {
    /// Compute from resolved components and the current logical (possibly live) position.
    pub fn new(resolved: &Components, pos: Vec2, tile_size: f32) -> Self {
        let sorting = resolved.get(YSORT_COMPONENT);
        let group = resolved
            .get(SORTING_GROUP_COMPONENT)
            .and_then(|value| SortingGroup::deserialize(value).ok());
        let layer = resolved
            .get(RENDER_LAYER_COMPONENT)
            .and_then(|value| i16::deserialize(&value["layer"]).ok())
            .unwrap_or_else(|| {
                if sorting.is_none() && group.is_none() && resolved.contains_key(TILE_COMPONENT) {
                    RenderLayer::GROUND.0
                } else {
                    RenderLayer::ACTORS.0
                }
            });
        let offset = if let Some(sort) = sorting {
            Vec2::new(
                0.0,
                f32::deserialize(&sort["foot_offset_y"]).unwrap_or_default(),
            )
        } else if starter_rect(resolved).is_some() {
            starter::game_foot_offset(ISO, tile_size)
        } else {
            Vec2::ZERO
        };
        let elevation = sorting
            .and_then(|s| f32::deserialize(&s["elevation"]).ok())
            .unwrap_or_default();
        let bias = sorting
            .and_then(|s| i16::deserialize(&s["z_bias"]).ok())
            .unwrap_or_default();
        let foot_y = ISO.to_view(pos + offset).y;
        Self {
            inner: SpriteSortKey::from_parts(layer, elevation, foot_y, bias),
            group: group.map(|g| {
                (
                    g,
                    SpriteSortKey::from_parts(g.layer.0, elevation, foot_y, g.order),
                )
            }),
        }
    }

    /// Retain the first visible scene ID in each nonzero group.
    pub fn shared_anchor(&self) -> Option<(u32, SpriteSortKey)> {
        let (group, anchor) = self.group?;
        (group.group_id != 0).then_some((group.group_id, anchor))
    }

    pub fn sort_key(&self, id: SceneEntityId, anchors: &Anchors) -> SpriteSortKey {
        let Some((group, mut outer)) = self.group else {
            return self.inner;
        };
        let token = if group.group_id == 0 {
            (1u64 << 63) | id.0
        } else {
            if group.sort_at_root
                && let Some(anchor) = anchors.get(&group.group_id)
            {
                outer = *anchor;
            }
            u64::from(group.group_id)
        };
        SpriteSortKey::in_group(outer, token, self.inner)
    }
}

fn starter_rect(resolved: &Components) -> Option<AtlasRect> {
    if resolved.contains_key("sample.player_spawn") {
        Some(sprite_rects::PLAYER_SOUTH)
    } else if let Some(npc) = resolved.get("sample.npc") {
        Some(starter::npc_sprite(npc["look"].as_str().unwrap_or("villager")).0)
    } else {
        starter::prop_sprite_rect(
            resolved.get("sample.prop")?["sprite_kind"]
                .as_str()
                .unwrap_or("oak_tree"),
        )
    }
}

/// Inverse of the affine quad. Bounds are half-open to disambiguate shared edges.
fn hit_uv((origin, axes): (Vec2, Mat2), point: Vec2) -> Option<Vec2> {
    if axes.determinant() == 0.0 {
        return None;
    }
    let uv = axes.inverse() * (point - origin);
    (uv.cmpge(Vec2::ZERO).all() && uv.cmplt(Vec2::ONE).all()).then_some(uv)
}

fn opaque(
    rgba: &[u8],
    stride: u32,
    [x, y, width, height]: AtlasRect,
    uv: Vec2,
    flip: [bool; 2],
) -> bool {
    let channel = |base: u32, len: u32, unit: f32, mirrored: bool| -> Option<u32> {
        // hit_uv guarantees 0 <= unit < 1. Widen first so the whole u32 range is safe.
        let cell = (f64::from(unit) * f64::from(len)).floor() as u32;
        let cell = if mirrored {
            len.checked_sub(1)?.checked_sub(cell)?
        } else {
            cell
        };
        base.checked_add(cell)
    };
    let Some(x) = channel(x, width, uv.x, flip[0]) else {
        return false;
    };
    let Some(y) = channel(y, height, uv.y, flip[1]) else {
        return false;
    };
    u64::from(y)
        .checked_mul(u64::from(stride))
        .and_then(|v| v.checked_add(u64::from(x)))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(3))
        .and_then(|v| usize::try_from(v).ok())
        .and_then(|index| rgba.get(index))
        .is_some_and(|alpha| *alpha > 0)
}

/// Share geometry and the animation frame across instances in one pick. Keep
/// only the last source of each kind so memory stays bounded even on a map
/// full of unique imports. A later click sees changes on disk immediately.
struct PickArt<'a> {
    root: Option<&'a Path>,
    elapsed_ms: u64,
    sheet_frame: Option<usize>,
    sprite: Option<(SpriteSource, Option<usize>, Option<StillFrame>)>,
    tiles: Option<(TileSource, Option<ImportedTilemap>)>,
}

impl PickArt<'_> {
    fn frame(&mut self, source: SpriteSource) -> Option<&StillFrame> {
        if self
            .sprite
            .as_ref()
            .is_none_or(|(key, index, _)| key != &source || *index != self.sheet_frame)
        {
            self.sprite = None;
            let image =
                super::frame_at(self.root?, &source, self.elapsed_ms, self.sheet_frame).ok();
            self.sprite = Some((source, self.sheet_frame, image));
        }
        self.sprite.as_ref()?.2.as_ref()
    }

    fn map(&mut self, source: TileSource) -> Option<&ImportedTilemap> {
        if self.tiles.as_ref().is_none_or(|(key, _)| key != &source) {
            self.tiles = None;
            let map = SpriteDocument::open(self.root?, &source.source)
                .and_then(|doc| doc.cooked_tilemap(source.frame, source.include_hidden, 8192))
                .ok()
                .map(|(tilemap, _)| tilemap);
            self.tiles = Some((source, map));
        }
        self.tiles.as_ref()?.1.as_ref()
    }
}

fn hits_tilemap(map: &ImportedTilemap, pos: Vec2, transform: Mat2, point: Vec2) -> bool {
    let Some(level) = map.project.levels().next() else {
        return false;
    };
    level.layers.iter().any(|layer| {
        let Some(image) = layer.tileset_uid.and_then(|id| map.images.get(&id)) else {
            return false;
        };
        let size = UVec2::splat(layer.grid_size).as_vec2();
        layer.opacity > 0.0
            && layer.tiles.iter().any(|cell| {
                let offset = layer.px_total_offset.as_vec2() + cell.px.as_vec2();
                let quad = tile(pos, transform, offset, size);
                let rect = [cell.src.x, cell.src.y, layer.grid_size, layer.grid_size];
                cell.alpha > 0.0
                    && hit_uv(quad, point).is_some_and(|uv| {
                        opaque(
                            &image.rgba8,
                            image.width,
                            rect,
                            uv,
                            [cell.flip_x, cell.flip_y],
                        )
                    })
            })
    })
}

fn visible_pixel(
    resolved: &Components,
    pos: Vec2,
    point: Vec2,
    size: f32,
    art: &mut PickArt<'_>,
) -> bool {
    let transform = linear(resolved.get("engine.transform"));
    if let Some(raw) = resolved.get(TILE_COMPONENT) {
        return TileSource::deserialize(raw)
            .ok()
            .and_then(|source| art.map(source))
            .is_some_and(|map| hits_tilemap(map, pos, transform, point));
    }
    if let Some(raw) = resolved.get(COMPONENT) {
        let Some(frame) = SpriteSource::deserialize(raw)
            .ok()
            .and_then(|s| art.frame(s))
        else {
            return false;
        };
        let im = &frame.image;
        let density = frame.pixels_per_unit.recip();
        if !density.is_finite() || density <= 0.0 || density > f64::from(f32::MAX) {
            return false;
        }
        // Positive finite density representable by the renderer, checked above.
        let density = density as f32;
        let extent = UVec2::new(im.width, im.height).as_vec2() * density;
        let quad = billboard(
            ISO.to_view(pos),
            transform,
            -Vec2::from(frame.pivot) * density,
            extent,
        );
        return hit_uv(quad, point).is_some_and(|uv| {
            opaque(
                &im.rgba8,
                im.width,
                [0, 0, im.width, im.height],
                uv,
                [false; 2],
            )
        });
    }
    let foot = ISO.to_view(pos + starter::game_foot_offset(ISO, size));
    let Some(rect) = starter_rect(resolved) else {
        // Marker-only entities use the small editor pin at the cell centre.
        return point.distance_squared(foot) <= 36.0;
    };
    let extent = UVec2::new(rect[2], rect[3]).as_vec2();
    let quad = billboard(foot, transform, -extent * Vec2::new(0.5, 1.0), extent);
    static ATLAS: OnceLock<Vec<u8>> = OnceLock::new();
    hit_uv(quad, point).is_some_and(|uv| {
        opaque(
            ATLAS.get_or_init(engine_scene::starter_art::compose_atlas),
            starter::STARTER_ATLAS_SIZE[0],
            rect,
            uv,
            [false; 2],
        )
    })
}

/// Pick the first frame of an authored map in projected world pixels.
pub fn pick_entity_at(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    root: Option<&Path>,
    projection: GridProjection,
    view_px: Vec2,
) -> Option<SceneEntityId> {
    pick_entity_at_time(doc, registry, prefabs, root, projection, view_px, 0)
}

/// Resolve painted pixels at the displayed time. Prefer the last visible
/// sprite in draw order. A keyboard user can still select a diamond by its
/// exact cell centre, without making nearby transparent pixels clickable.
pub fn pick_entity_at_time(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    root: Option<&Path>,
    projection: GridProjection,
    view_px: Vec2,
    elapsed_ms: u64,
) -> Option<SceneEntityId> {
    pick_entity_at_frames(
        doc,
        registry,
        prefabs,
        root,
        projection,
        view_px,
        (elapsed_ms, &BTreeMap::new()),
    )
}

/// Use the live player's current sheet-local frame for each animated entity.
/// The preview clock applies only when there is no live player for that ID.
pub fn pick_entity_at_frames(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    root: Option<&Path>,
    projection: GridProjection,
    view_px: Vec2,
    (elapsed_ms, frames): (u64, &BTreeMap<SceneEntityId, usize>),
) -> Option<SceneEntityId> {
    let logical = projection.logical_center(view_px).ok()?;
    let size = UVec2::splat(doc.tile_size.max(1)).as_vec2().x;
    let mut fallback = None;
    let mut art = PickArt {
        root,
        elapsed_ms,
        sheet_frame: None,
        sprite: None,
        tiles: None,
    };
    let mut top = None;
    let mut anchors = Anchors::new();
    let diamond_map = projection == ISO && doc.game_projection().is_ok_and(|p| p == ISO);
    for (&id, entity) in &doc.entities {
        let Ok(resolved) = entity.resolve_components(registry, prefabs) else {
            continue;
        };
        if resolved
            .get("engine.visibility")
            .is_some_and(|v| v["visible"] == false)
        {
            continue;
        }
        let pos = resolved
            .get("engine.transform")
            .and_then(|t| <[f32; 2]>::deserialize(&t["xy"]).ok())
            .map(Vec2::from)
            .unwrap_or_default();
        let distance = (pos + Vec2::splat(size * 0.5)).distance(logical);
        let handle = if projection == ISO {
            distance == 0.0
        } else {
            distance <= size * 0.72
        };
        let shown = !diamond_map || draws_color(&resolved);
        if shown && handle && fallback.is_none_or(|(_, best)| distance < best) {
            fallback = Some((id, distance));
        }
        if projection == ISO {
            let depth = DiamondDepth::new(&resolved, pos, size);
            if let Some((group, anchor)) = depth.shared_anchor() {
                anchors.entry(group).or_insert(anchor);
            }
            art.sheet_frame = frames.get(&id).copied();
            if shown && visible_pixel(&resolved, pos, view_px, size, &mut art) {
                let hit = (depth.sort_key(id, &anchors), id);
                top = Some(top.map_or(hit, |prior| std::cmp::max(prior, hit)));
            }
        }
    }
    top.map(|(_, id)| id).or_else(|| fallback.map(|(id, _)| id))
}
