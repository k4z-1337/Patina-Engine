//! [`AnimationSet`]: an asset built from Aseprite JSON plus its atlas image.

use std::collections::HashMap;
use std::sync::Arc;

use engine_assets::{AnimationSetAsset, Asset, Handle, ImageAsset};
use engine_render::{Sprite, SpriteRect};
use glam::{UVec2, Vec2};

use crate::aseprite::{AsepriteError, AsepriteSheet, AsepriteSlice, PlayDirection};
use crate::fallback::{ClipFallbackTable, ResolvedClipName};

/// One animation frame.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationFrame {
    /// Frame pixels inside the atlas (trimmed when the sheet was trimmed).
    pub rect: SpriteRect,
    /// Top-left of `rect` inside the untrimmed frame.
    pub trim_offset: Vec2,
    /// Untrimmed frame size.
    pub source_size: UVec2,
    /// Duration in milliseconds (snapped to ticks at playback).
    pub duration_ms: u32,
    /// Per-frame event strings (cel user data), reported when the frame is entered.
    pub events: Vec<String>,
}

/// A named clip (an Aseprite frame tag).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimationClip {
    /// Clip name.
    pub name: Arc<str>,
    /// First frame (inclusive).
    pub from: usize,
    /// Last frame (inclusive).
    pub to: usize,
    /// Authored direction.
    pub direction: PlayDirection,
    /// Authored repeat count (`None` = loop forever).
    pub repeat: Option<u32>,
    /// Tag user data.
    pub data: Option<String>,
}

impl AnimationClip {
    /// Number of distinct frames in the clip.
    pub fn len(&self) -> usize {
        self.to + 1 - self.from
    }

    /// Always `false` (a clip has at least one frame).
    pub fn is_empty(&self) -> bool {
        false
    }
}

/// Pivot used for frames that have no pivot slice key, in untrimmed frame space.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum DefaultPivot {
    /// `(0, 0)`, the same default as `Sprite`.
    #[default]
    TopLeft,
    /// Centre of the untrimmed frame.
    Center,
    /// Middle of the bottom edge (a foot pivot for Y-sorting).
    BottomCenter,
    /// Fixed pixel position.
    Pixels(Vec2),
}

impl DefaultPivot {
    fn resolve(self, source_size: UVec2) -> Vec2 {
        let size = source_size.as_vec2();
        match self {
            Self::TopLeft => Vec2::ZERO,
            Self::Center => size * 0.5,
            Self::BottomCenter => Vec2::new(size.x * 0.5, size.y),
            Self::Pixels(p) => p,
        }
    }
}

/// How Aseprite data maps onto pivots.
#[derive(Debug, Clone, PartialEq)]
pub struct AsepriteImportOptions {
    /// Name of the slice whose per-frame keys give the sprite pivot (default `"pivot"`).
    /// `None` uses [`default_pivot`](Self::default_pivot) for every frame.
    pub pivot_slice: Option<String>,
    /// Pivot for frames without a pivot slice key.
    pub default_pivot: DefaultPivot,
}

impl Default for AsepriteImportOptions {
    fn default() -> Self {
        Self {
            pivot_slice: Some("pivot".to_owned()),
            default_pivot: DefaultPivot::TopLeft,
        }
    }
}

/// A clip after fallback resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedClip {
    /// Index into [`AnimationSet::clips`].
    pub clip: usize,
    /// Mirror horizontally (from the fallback chain).
    pub flip_x: bool,
    /// Mirror vertically (from the fallback chain).
    pub flip_y: bool,
}

/// Frames, clips, pivots, anchors and clip fallbacks of one sprite sheet, plus the handle of its
/// atlas image. Insert it into the `AssetServer` and point [`AnimationPlayer`]s at the handle.
///
/// Every point is in **untrimmed frame space** (pixels from the top-left of the original
/// Aseprite canvas), so trimming never moves pivots or anchors.
///
/// [`AnimationPlayer`]: crate::AnimationPlayer
#[derive(Debug, Clone)]
pub struct AnimationSet {
    pub(crate) hitboxes: crate::hitboxes::Tracks,
    /// Atlas image (an index image when the sprites use a `SpritePalette`).
    pub image: Handle<ImageAsset>,
    /// Clip fallbacks consulted when a requested clip is missing.
    pub fallbacks: ClipFallbackTable,
    #[cfg(feature = "aseprite-native")]
    frame_images: Vec<Handle<ImageAsset>>,
    #[cfg(feature = "aseprite-native")]
    imported_pixels_per_unit: f32,
    frames: Vec<AnimationFrame>,
    clips: Vec<AnimationClip>,
    clip_index: HashMap<Arc<str>, usize>,
    #[cfg(feature = "animator")]
    pub(crate) source_clips: std::collections::BTreeMap<String, String>,
    slices: Vec<AsepriteSlice>,
    pivots: Vec<Vec2>,
}

impl Asset for AnimationSet {}

impl AnimationSet {
    /// Builds a set from Aseprite JSON with default options (pivot slice `"pivot"`).
    pub fn from_aseprite(json: &str, image: Handle<ImageAsset>) -> Result<Self, AsepriteError> {
        Self::from_aseprite_with(json, image, &AsepriteImportOptions::default())
    }

    /// Builds a set from Aseprite JSON.
    pub fn from_aseprite_with(
        json: &str,
        image: Handle<ImageAsset>,
        options: &AsepriteImportOptions,
    ) -> Result<Self, AsepriteError> {
        Ok(Self::from_sheet(
            AsepriteSheet::parse(json)?,
            image,
            options,
        ))
    }

    /// Builds a set from a loaded [`AnimationSetAsset`] (its JSON) and the atlas image, which
    /// the caller loads from [`image_path`](Self::image_path).
    pub fn from_asset(
        asset: &AnimationSetAsset,
        image: Handle<ImageAsset>,
        options: &AsepriteImportOptions,
    ) -> Result<Self, AsepriteError> {
        Self::from_aseprite_with(&asset.json, image, options)
    }

    /// The atlas path named by `meta.image`, resolved relative to the JSON file's directory.
    pub fn image_path(asset: &AnimationSetAsset) -> Result<Option<String>, AsepriteError> {
        let sheet = AsepriteSheet::parse(&asset.json)?;
        Ok(sheet
            .image
            .map(|image| match asset.path.rfind(['/', '\\']) {
                Some(i) => format!("{}/{image}", &asset.path[..i]),
                None => image,
            }))
    }

    /// Builds a set from an already parsed sheet.
    pub fn from_sheet(
        sheet: AsepriteSheet,
        image: Handle<ImageAsset>,
        options: &AsepriteImportOptions,
    ) -> Self {
        let frames: Vec<AnimationFrame> = sheet
            .frames
            .into_iter()
            .map(|f| AnimationFrame {
                rect: f.rect,
                trim_offset: f.trim_offset.as_vec2(),
                source_size: f.source_size,
                duration_ms: f.duration_ms,
                events: f.events,
            })
            .collect();
        let clips: Vec<AnimationClip> = sheet
            .tags
            .into_iter()
            .map(|t| AnimationClip {
                name: Arc::from(t.name),
                from: t.from,
                to: t.to,
                direction: t.direction,
                repeat: t.repeat,
                data: t.data,
            })
            .collect();
        let mut clip_index = HashMap::with_capacity(clips.len());
        for (i, clip) in clips.iter().enumerate() {
            // Aseprite allows duplicate tag names; the first one wins.
            clip_index.entry(Arc::clone(&clip.name)).or_insert(i);
        }
        let pivot_slice = options
            .pivot_slice
            .as_deref()
            .and_then(|name| sheet.slices.iter().find(|s| s.name == name));
        let pivots = frames
            .iter()
            .enumerate()
            .map(|(i, f)| {
                pivot_slice
                    .and_then(|s| s.key_at(i))
                    .map_or_else(|| options.default_pivot.resolve(f.source_size), key_point)
            })
            .collect();
        Self {
            hitboxes: Default::default(),
            image,
            fallbacks: ClipFallbackTable::default(),
            #[cfg(feature = "aseprite-native")]
            frame_images: Vec::new(),
            #[cfg(feature = "aseprite-native")]
            imported_pixels_per_unit: 1.,
            frames,
            clips,
            clip_index,
            #[cfg(feature = "animator")]
            source_clips: Default::default(),
            slices: sheet.slices,
            pivots,
        }
    }

    /// A fixed-step collision player needs clip metadata and pivots only.
    /// Never retain handles from the temporary cook in another asset server.
    #[cfg(all(
        feature = "import-authoring",
        feature = "sprite-import",
        feature = "animator",
        not(target_family = "wasm")
    ))]
    pub(crate) fn collision_metadata(&self, image: Handle<ImageAsset>) -> Self {
        let mut set = self.clone();
        set.frame_images.clear();
        set.image = image;
        set
    }

    /// The page containing this frame (ordinary single-sheet sets always share one page).
    pub fn frame_image(&self, frame: usize) -> &Handle<ImageAsset> {
        #[cfg(feature = "aseprite-native")]
        if let Some(image) = self.frame_images.get(frame) {
            return image;
        }
        let _ = frame;
        &self.image
    }

    #[cfg(feature = "aseprite-native")]
    pub(crate) fn native_pages(
        &mut self,
        images: Vec<Handle<ImageAsset>>,
        pivots: Vec<Vec2>,
        pixels_per_unit: f32,
    ) {
        self.frame_images = images;
        self.imported_pixels_per_unit = pixels_per_unit;
        self.pivots = pivots;
    }

    #[cfg(feature = "aseprite-native")]
    pub fn pixels_per_unit(&self) -> f32 {
        self.imported_pixels_per_unit
    }

    /// Builder: sets the clip fallback table.
    #[must_use]
    pub fn with_fallbacks(mut self, fallbacks: ClipFallbackTable) -> Self {
        self.fallbacks = fallbacks;
        self
    }

    /// PNG recipes resolve stable clip IDs independently of display names. Native tags
    /// and fixed-grid clips use their game-authored names and configured fallbacks.
    #[cfg(feature = "animator")]
    pub fn state_clip<'a>(&'a self, key: &'a str) -> Option<&'a str> {
        if !self.source_clips.is_empty() {
            return self.source_clips.get(key).map(String::as_str);
        }
        self.resolve_clip(key).map(|_| key)
    }

    /// All frames in sheet order.
    pub fn frames(&self) -> &[AnimationFrame] {
        &self.frames
    }

    /// Frame `index`.
    pub fn frame(&self, index: usize) -> Option<&AnimationFrame> {
        self.frames.get(index)
    }

    /// All clips in tag order.
    pub fn clips(&self) -> &[AnimationClip] {
        &self.clips
    }

    /// Clip `name` (no fallback).
    pub fn clip(&self, name: &str) -> Option<&AnimationClip> {
        self.clip_index.get(name).map(|&i| &self.clips[i])
    }

    /// Whether the set has a clip called `name` (no fallback).
    pub fn has_clip(&self, name: &str) -> bool {
        self.clip_index.contains_key(name)
    }

    /// A static sprite from a named clip or packed atlas entry. It shares the
    /// atlas image and anchors the first frame in its original untrimmed canvas.
    pub fn sprite_for_clip(&self, name: &str) -> Option<Sprite> {
        let clip = self.resolve_clip(name)?;
        let frame = self.clips[clip.clip].from;
        Some(
            Sprite::new(self.frame_image(frame).clone())
                .with_source_rect(self.frame(frame)?.rect)
                .with_pivot(self.sprite_pivot(frame)?)
                .with_flip(clip.flip_x, clip.flip_y),
        )
    }

    /// Resolves `name` through the fallback table (an existing clip resolves to itself).
    pub fn resolve_clip(&self, name: &str) -> Option<ResolvedClip> {
        let ResolvedClipName {
            clip,
            flip_x,
            flip_y,
        } = self.fallbacks.resolve(name, |n| self.has_clip(n))?;
        Some(ResolvedClip {
            clip: self.clip_index[clip.as_str()],
            flip_x,
            flip_y,
        })
    }

    /// All slices (pivot slice included).
    pub fn slices(&self) -> &[AsepriteSlice] {
        &self.slices
    }

    /// Pivot of `frame` in untrimmed frame space (pivot slice key or the default pivot).
    pub fn pivot(&self, frame: usize) -> Option<Vec2> {
        self.pivots.get(frame).copied()
    }

    /// Pivot of `frame` relative to its trimmed atlas rectangle: the value for
    /// `Sprite::pivot`, so the untrimmed pivot lands on the entity's transform.
    pub fn sprite_pivot(&self, frame: usize) -> Option<Vec2> {
        Some(self.pivot(frame)? - self.frames.get(frame)?.trim_offset)
    }

    /// Anchor point `name` on `frame` in untrimmed frame space: the slice key's pivot when it
    /// has one, else the centre of its bounds. `None` when the slice has no key yet.
    pub fn anchor(&self, frame: usize, name: &str) -> Option<Vec2> {
        let slice = self.slices.iter().find(|s| s.name == name)?;
        slice.key_at(frame).map(key_point)
    }

    /// World offset of anchor `name` from the entity's transform (the pivot point) on
    /// `frame`, with the sprite's flips applied. Add it to the transform position to place a
    /// held item, rider or effect.
    pub fn anchor_offset(
        &self,
        frame: usize,
        name: &str,
        flip_x: bool,
        flip_y: bool,
    ) -> Option<Vec2> {
        let mut offset = self.anchor(frame, name)? - self.pivot(frame)?;
        if flip_x {
            offset.x = -offset.x;
        }
        if flip_y {
            offset.y = -offset.y;
        }
        Some(offset)
    }
}

/// Pivot (when given) or bounds centre of a slice key.
fn key_point(key: &crate::aseprite::AsepriteSliceKey) -> Vec2 {
    let origin = key.position.as_vec2();
    match key.pivot {
        Some(p) => origin + p.as_vec2(),
        None => origin + key.size.as_vec2() * 0.5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aseprite::tests::ARRAY_JSON;
    use crate::fallback::ClipFallback;
    use engine_assets::AssetServer;

    fn set() -> AnimationSet {
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(58, 24, [255; 4]));
        AnimationSet::from_aseprite(ARRAY_JSON, image).unwrap()
    }

    #[test]
    fn pivots_and_anchors_live_in_untrimmed_space() {
        let set = set();
        assert_eq!(set.frames().len(), 4);
        // Pivot slice key 0: bounds (4, 20) + pivot (4, 4) = (8, 24), the foot.
        assert_eq!(set.pivot(0), Some(Vec2::new(8.0, 24.0)));
        assert_eq!(set.pivot(1), Some(Vec2::new(8.0, 24.0)));
        // Key 2 moves the slice one pixel right.
        assert_eq!(set.pivot(3), Some(Vec2::new(9.0, 24.0)));
        // Frame 1 is trimmed by (3, 4): the sprite pivot is relative to the trimmed rect.
        assert_eq!(set.sprite_pivot(1), Some(Vec2::new(5.0, 20.0)));
        assert_eq!(set.sprite_pivot(0), Some(Vec2::new(8.0, 24.0)));

        // The hand slice has no pivot: centre of its 1x1 bounds.
        assert_eq!(set.anchor(2, "hand"), Some(Vec2::new(12.5, 10.5)));
        assert_eq!(set.anchor(2, "nope"), None);
        // Offset from the foot pivot, mirrored by a horizontal flip.
        assert_eq!(
            set.anchor_offset(0, "hand", false, false),
            Some(Vec2::new(4.5, -13.5))
        );
        assert_eq!(
            set.anchor_offset(0, "hand", true, false),
            Some(Vec2::new(-4.5, -13.5))
        );
    }

    #[test]
    fn default_pivot_applies_without_a_pivot_slice() {
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(1, 1, [255; 4]));
        let options = AsepriteImportOptions {
            pivot_slice: None,
            default_pivot: DefaultPivot::BottomCenter,
        };
        let set = AnimationSet::from_aseprite_with(ARRAY_JSON, image, &options).unwrap();
        assert_eq!(set.pivot(1), Some(Vec2::new(8.0, 24.0)));
        assert_eq!(set.sprite_pivot(1), Some(Vec2::new(5.0, 20.0)));
    }

    #[test]
    fn clips_resolve_directly_or_through_fallbacks() {
        let set = set().with_fallbacks(
            ClipFallbackTable::new()
                .with("walk_left", ClipFallback::new("walk_right", true, false)),
        );
        let walk = set.clip("walk_right").unwrap();
        assert_eq!((walk.from, walk.to, walk.len()), (0, 3, 4));
        assert_eq!(
            set.resolve_clip("walk_right"),
            Some(ResolvedClip {
                clip: 0,
                flip_x: false,
                flip_y: false
            })
        );
        let left = set.resolve_clip("walk_left").unwrap();
        assert_eq!((left.clip, left.flip_x), (0, true));
        assert_eq!(set.resolve_clip("swim"), None);
    }

    #[test]
    fn image_path_is_relative_to_the_json() {
        let asset = AnimationSetAsset {
            path: "chars/hero/hero.json".into(),
            json: ARRAY_JSON.into(),
        };
        assert_eq!(
            AnimationSet::image_path(&asset).unwrap().as_deref(),
            Some("chars/hero/hero.png")
        );
        let mut server = AssetServer::new("");
        let image = server.insert(ImageAsset::solid(1, 1, [255; 4]));
        let set = AnimationSet::from_asset(&asset, image, &AsepriteImportOptions::default());
        assert_eq!(set.unwrap().clips().len(), 4);
    }
}
