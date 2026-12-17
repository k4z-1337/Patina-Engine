//! Projects a cooked PNG recipe onto the normal AnimationPlayer/Sprite path.
use crate::{
    AnimationSet, AsepriteFrame, AsepriteImportOptions, AsepriteSheet, AsepriteSlice,
    AsepriteSliceKey, AsepriteTag, FrameListFormat, PlayDirection,
};
use engine_assets::{AssetServer, ImageAsset};
use engine_render::SpriteRect;
use engine_sprite_import::{CookedSprite, Direction};
use glam::{IVec2, UVec2};

/// Uploads one nearest-sampled atlas and preserves named clips, authored ordering, pivots,
/// events and frame durations. In scenes the resolver maps stable clip IDs to display names.
pub fn build_animation_set(cooked: CookedSprite, assets: &mut AssetServer) -> AnimationSet {
    let hitboxes = crate::hitboxes::Tracks::prepare(
        &cooked.hitboxes,
        cooked.frames.iter().map(|f| f.id.clone()),
        cooked
            .clips
            .iter()
            .map(|c| (c.id.as_str(), c.name.as_str())),
    );
    let image = assets.insert(ImageAsset {
        width: cooked.width,
        height: cooked.height,
        rgba8: cooked.rgba,
    });
    assets.release_when_unused(&image);
    let mut frames = Vec::with_capacity(cooked.frames.len());
    let mut keys = Vec::new();
    for (index, f) in cooked.frames.into_iter().enumerate() {
        let [x, y, w, h] = f.rect;
        let size = UVec2::new(w, h);
        let pivot = Some(IVec2::from_array(f.pivot));
        if keys
            .last()
            .is_none_or(|k: &AsepriteSliceKey| k.pivot != pivot)
        {
            keys.push(AsepriteSliceKey {
                frame: index,
                position: IVec2::ZERO,
                size,
                pivot,
            });
        }
        frames.push(AsepriteFrame {
            name: Some(f.id),
            rect: SpriteRect::new(x, y, w, h),
            trimmed: false,
            trim_offset: IVec2::ZERO,
            source_size: size,
            duration_ms: f.duration_ms,
            events: f.events,
        });
    }
    #[cfg(feature = "animator")]
    let source_clips = cooked
        .clips
        .iter()
        .map(|c| (c.id.clone(), c.name.clone()))
        .collect();
    let tags = cooked
        .clips
        .into_iter()
        .map(|c| AsepriteTag {
            name: c.name,
            from: usize::from(c.from),
            to: usize::from(c.to),
            direction: match c.direction {
                Direction::Forward => PlayDirection::Forward,
                Direction::Reverse => PlayDirection::Reverse,
                Direction::PingPong => PlayDirection::PingPong,
                Direction::PingPongReverse => PlayDirection::PingPongReverse,
            },
            repeat: c.repeat,
            data: None,
        })
        .collect();
    let sheet = AsepriteSheet {
        format: FrameListFormat::Array,
        frames,
        tags,
        slices: vec![AsepriteSlice {
            name: "pivot".into(),
            data: None,
            keys,
        }],
        image: None,
        image_size: Some(UVec2::new(cooked.width, cooked.height)),
    };
    let mut set = AnimationSet::from_sheet(sheet, image, &AsepriteImportOptions::default());
    set.hitboxes = hitboxes;
    #[cfg(feature = "animator")]
    let set = {
        let mut set = set;
        set.source_clips = source_clips;
        set
    };
    set
}

#[cfg(feature = "scene")]
mod scene;
#[cfg(feature = "scene")]
pub(crate) use scene::install;
#[cfg(feature = "scene")]
pub use scene::{PngRecipeStatus, sync_scene_recipes};
