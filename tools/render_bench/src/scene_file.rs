//! A [`Scene`] on disk, so a scene made elsewhere (the real Meadowbrook template, through the
//! engine's own extract) reaches the renderer binary byte for byte: `DIR/scene.json` and one PNG per
//! image. A benchmark fixture, not a project format: it is rewritten whenever it is extracted.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::compare::{read_png, write_png};
use crate::scene::{Image, Light, Scene, Sprite, UiQuad};

/// Bumped when the file's shape or meaning changes.
pub const VERSION: u32 = 1;
const FORMAT: &str = "patina-render-bench-scene";

#[derive(Serialize, Deserialize)]
struct File {
    format: String,
    version: u32,
    name: String,
    width: u32,
    height: u32,
    clear: [u8; 4],
    images: Vec<ImageFile>,
    sprites: Vec<SpriteFile>,
    lights: Vec<LightFile>,
    ui: Vec<UiFile>,
}

#[derive(Serialize, Deserialize)]
struct UiFile {
    image: Option<u32>,
    src: [u32; 4],
    pos: [i32; 2],
    size: [u32; 2],
    tint: [u8; 4],
}

#[derive(Serialize, Deserialize)]
struct LightFile {
    pos: [i32; 2],
    radius: u32,
    bands: u32,
    color: [u8; 3],
}

#[derive(Serialize, Deserialize)]
struct ImageFile {
    file: String,
    width: u32,
    height: u32,
}

#[derive(Serialize, Deserialize)]
struct SpriteFile {
    image: u32,
    src: [u32; 4],
    pos: [i32; 2],
    layer: i16,
    sort_y: f32,
    id: u64,
}

/// Writes `scene` to `dir` (created if missing).
pub fn save(scene: &Scene, dir: impl AsRef<Path>) -> Result<(), String> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut images = Vec::with_capacity(scene.images.len());
    for (i, image) in scene.images.iter().enumerate() {
        let file = format!("image-{i}.png");
        write_png(
            &dir.join(&file).to_string_lossy(),
            image.width,
            image.height,
            &image.rgba8,
        )?;
        images.push(ImageFile {
            file,
            width: image.width,
            height: image.height,
        });
    }
    let file = File {
        format: FORMAT.to_owned(),
        version: VERSION,
        name: scene.name.clone(),
        width: scene.width,
        height: scene.height,
        clear: scene.clear,
        images,
        sprites: scene
            .sprites
            .iter()
            .map(|s| SpriteFile {
                image: s.image,
                src: s.src,
                pos: s.pos,
                layer: s.layer,
                sort_y: s.sort_y,
                id: s.id,
            })
            .collect(),
        lights: scene
            .lights
            .iter()
            .map(|l| LightFile {
                pos: l.pos,
                radius: l.radius,
                bands: l.bands,
                color: l.color,
            })
            .collect(),
        ui: scene
            .ui
            .iter()
            .map(|q| UiFile {
                image: q.image,
                src: q.src,
                pos: q.pos,
                size: q.size,
                tint: q.tint,
            })
            .collect(),
    };
    let json = serde_json::to_string(&file).map_err(|e| e.to_string())?;
    let path = dir.join("scene.json");
    std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads a scene [`save`] wrote, refusing another format or version and any sprite naming an
/// image the file does not hold.
pub fn load(dir: impl AsRef<Path>) -> Result<Scene, String> {
    let dir = dir.as_ref();
    let path = dir.join("scene.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file: File = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if file.format != FORMAT || file.version != VERSION {
        return Err(format!(
            "{}: expected {FORMAT} version {VERSION}; got {} version {}",
            path.display(),
            file.format,
            file.version
        ));
    }
    let mut images = Vec::with_capacity(file.images.len());
    for image in &file.images {
        let png = dir.join(&image.file);
        let (width, height, rgba8) = read_png(&png.to_string_lossy())?;
        if (width, height) != (image.width, image.height) {
            return Err(format!(
                "{}: expected {}x{}; got {width}x{height}",
                png.display(),
                image.width,
                image.height
            ));
        }
        images.push(Image {
            width,
            height,
            rgba8,
        });
    }
    let count = u32::try_from(images.len()).map_err(|_| "too many images".to_owned())?;
    let sprites = file
        .sprites
        .into_iter()
        .map(|s| {
            if s.image >= count {
                return Err(format!(
                    "{}: sprite {} names image {} of {count}",
                    path.display(),
                    s.id,
                    s.image
                ));
            }
            Ok(Sprite {
                image: s.image,
                src: s.src,
                pos: s.pos,
                layer: s.layer,
                sort_y: s.sort_y,
                id: s.id,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Scene {
        name: file.name,
        width: file.width,
        height: file.height,
        clear: file.clear,
        images,
        sprites,
        lights: file
            .lights
            .into_iter()
            .map(|l| Light {
                pos: l.pos,
                radius: l.radius,
                bands: l.bands,
                color: l.color,
            })
            .collect(),
        ui: file
            .ui
            .into_iter()
            .map(|q| match q.image {
                Some(image) if image >= count => Err(format!(
                    "{}: a UI quad names image {image} of {count}",
                    path.display()
                )),
                _ => Ok(UiQuad {
                    image: q.image,
                    src: q.src,
                    pos: q.pos,
                    size: q.size,
                    tint: q.tint,
                }),
            })
            .collect::<Result<Vec<_>, String>>()?,
    })
}

/// Turns the current renderer's own extract into a neutral scene, placing each sprite exactly
/// where `engine_render` packs it (`pack_sprite_instance`: pivot, snap) less `origin`, the
/// view's top-left. The sort key becomes its dense rank (`sort_y`), so the harness orders
/// sprites as `engine_render` does, ties excepted. Refuses, naming the sprite, anything the
/// neutral scene cannot carry: scaling, rotation, flips, tints, palettes, masks and sorting
/// groups.
#[cfg(feature = "current")]
pub fn from_extracted(
    name: &str,
    size: [u32; 2],
    clear: [u8; 4],
    origin: [i32; 2],
    sprites: &[engine_render::ExtractedSprite],
    assets: &engine_assets::AssetServer,
) -> Result<Scene, String> {
    use std::collections::HashMap;

    use engine_assets::{AssetId, ImageAsset};

    let mut keys: Vec<engine_render::SpriteSortKey> = sprites.iter().map(|s| s.sort_key).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut images: Vec<Image> = Vec::new();
    let mut image_index: HashMap<AssetId<ImageAsset>, u32> = HashMap::new();
    let mut out = Vec::with_capacity(sprites.len());
    for s in sprites {
        let why = |what: &str| {
            format!(
                "sprite {} has {what}, which the neutral scene cannot carry",
                s.stable_id
            )
        };
        if s.flip_x || s.flip_y {
            return Err(why("a flip"));
        }
        if s.tint != engine_core::Color::WHITE {
            return Err(why("a tint"));
        }
        if s.palette.is_some() {
            return Err(why("a palette"));
        }
        if s.mask_interaction != engine_core::SpriteMaskInteraction::NONE {
            return Err(why("a mask interaction"));
        }
        if s.sort_key.group_token() != 0 {
            return Err(why("a sorting group"));
        }
        if s.linear != glam::Mat2::IDENTITY {
            return Err(why("a scale or rotation"));
        }
        let image = assets.get(&s.image).ok_or_else(|| {
            format!(
                "sprite {} names an image the asset server lacks",
                s.stable_id
            )
        })?;
        let index = match image_index.get(&s.image.id()) {
            Some(&i) => i,
            None => {
                let i = u32::try_from(images.len()).map_err(|_| "too many images".to_owned())?;
                images.push(Image {
                    width: image.width,
                    height: image.height,
                    rgba8: image.rgba8.clone(),
                });
                image_index.insert(s.image.id(), i);
                i
            }
        };
        let packed =
            engine_render::pack_sprite_instance(s, glam::UVec2::new(image.width, image.height))
                .ok_or_else(|| why("an empty frame or a non-finite transform"))?;
        // The packed origin is snapped to whole pixels; uv_rect is the clamped frame.
        let whole = |v: f32, what: &str| -> Result<i32, String> {
            if v.fract() != 0.0 || v.abs() > 16_777_216.0 {
                return Err(why(what));
            }
            // Whole and within f32's exact range, checked above.
            #[allow(clippy::cast_possible_truncation)]
            Ok(v as i32)
        };
        let to_texel = |uv: f32, extent: u32| {
            // Texel coordinates far below 2^24: exact.
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let t = (uv * extent as f32).round() as u32;
            t
        };
        let [u0, v0, u1, v1] = packed.uv_rect;
        let src = [
            to_texel(u0, image.width),
            to_texel(v0, image.height),
            to_texel(u1, image.width) - to_texel(u0, image.width),
            to_texel(v1, image.height) - to_texel(v0, image.height),
        ];
        let x = whole(packed.origin[0], "a fractional position")?;
        let y = whole(packed.origin[1], "a fractional position")?;
        let rank = keys
            .binary_search(&s.sort_key)
            .map_err(|_| "sort key".to_owned())?;
        // Ranks are far below f32's 2^24: exact.
        #[allow(clippy::cast_precision_loss)]
        let sort_y = rank as f32;
        out.push(Sprite {
            image: index,
            src,
            pos: [
                x.checked_sub(origin[0])
                    .ok_or_else(|| why("an out-of-range position"))?,
                y.checked_sub(origin[1])
                    .ok_or_else(|| why("an out-of-range position"))?,
            ],
            layer: s.sort_key.layer(),
            sort_y,
            id: s.stable_id,
        });
    }
    Ok(Scene {
        name: name.to_owned(),
        width: size[0],
        height: size[1],
        clear,
        images,
        sprites: out,
        lights: Vec::new(),
        ui: Vec::new(),
    })
}
