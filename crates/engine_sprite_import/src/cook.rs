use crate::{
    CookedClip, CookedFrame, CookedSprite, Direction, Layout, MAX_SIDE, MAX_SIDE_WEBGL2,
    MAX_SOURCE_BYTES, PsdDocument, PsdSourceOptions, Recipe, SourceFrame, decode_psd, grid,
    is_psd_path,
};
use engine_assets::{ImageAsset, validate_png_chunk_framing};
use std::collections::{BTreeMap, BTreeSet};

const MAX_SOURCE_PIXELS: u64 = 16 * 1024 * 1024;

/// Decoded sprite recipe input: either a decoded PNG image or a decoded layered PSD document.
#[derive(Clone, Debug)]
pub enum DecodedSource {
    Image(ImageAsset),
    Psd(PsdDocument),
}

impl DecodedSource {
    #[must_use]
    pub const fn dimensions(&self) -> [u32; 2] {
        match self {
            Self::Image(im) => [im.width, im.height],
            Self::Psd(doc) => [doc.width, doc.height],
        }
    }

    #[must_use]
    pub fn decoded_bytes(&self) -> usize {
        match self {
            Self::Image(im) => im.rgba8.len(),
            Self::Psd(doc) => doc
                .layers
                .iter()
                .map(|l| l.rgba8.len())
                .fold(0usize, usize::saturating_add),
        }
    }
}

/// Decodes one sprite source using the engine's bounded PNG framing and image policy.
pub fn decode_png(data: &[u8]) -> Result<ImageAsset, String> {
    if data.len() > MAX_SOURCE_BYTES {
        return Err("PNG exceeds 24 MiB".into());
    }
    let h = validate_png_chunk_framing(data).map_err(|e| e.to_string())?;
    if h.width > MAX_SIDE || h.height > MAX_SIDE {
        return Err(format!("PNG exceeds {MAX_SIDE}x{MAX_SIDE}"));
    }
    ImageAsset::from_png_bytes(data).map_err(|e| e.to_string())
}

/// Decodes one `.png` or `.psd` sprite source under bounded size and dimension caps.
pub fn decode_source(path: &str, data: &[u8]) -> Result<DecodedSource, String> {
    if is_psd_path(path) {
        decode_psd(data).map(DecodedSource::Psd)
    } else {
        decode_png(data).map(DecodedSource::Image)
    }
}

fn load(
    recipe: &Recipe,
    mut read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<BTreeMap<String, DecodedSource>, String> {
    recipe.validate()?;
    let mut sources = BTreeMap::new();
    let mut bytes = 0usize;
    let mut pixels = 0u64;
    for src in &recipe.sources {
        if sources.contains_key(&src.path) {
            continue;
        }
        let data = read(&src.path).map_err(|e| format!("{}: {e}", src.path))?;
        if data.len() > MAX_SOURCE_BYTES {
            return Err(format!("source exceeds 24 MiB: {}", src.path));
        }
        bytes += data.len();
        if bytes > 64 * 1024 * 1024 {
            return Err("sprite inputs exceed 64 MiB".into());
        }
        let decoded = decode_source(&src.path, &data).map_err(|e| format!("{}: {e}", src.path))?;
        let [w, h] = decoded.dimensions();
        pixels += u64::from(w) * u64::from(h);
        if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE || pixels > MAX_SOURCE_PIXELS {
            return Err(format!("source {} exceeds image bounds", src.path));
        }
        sources.insert(src.path.clone(), decoded);
    }
    Ok(sources)
}

/// Inspects original source rectangles or PSD layers in authored order, before timeline picks.
pub fn catalog(
    recipe: &Recipe,
    read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<Vec<SourceFrame>, String> {
    let sources = load(recipe, read)?;
    catalog_with_sources(recipe, |path| sources.get(path))
}

/// Looks up source frames in PNG pixel buffers the caller has already decoded and bounded.
pub fn catalog_with_images<'a>(
    recipe: &Recipe,
    image: impl Fn(&str) -> Option<&'a ImageAsset>,
) -> Result<Vec<SourceFrame>, String> {
    recipe.validate()?;
    for source in &recipe.sources {
        let im =
            image(&source.path).ok_or_else(|| format!("missing PNG source {}", source.path))?;
        if im.width == 0 || im.height == 0 || im.width > MAX_SIDE || im.height > MAX_SIDE {
            return Err(format!("invalid PNG dimensions {}", source.path));
        }
    }
    grid::enumerate(recipe, image)
}

/// Looks up source frames in already-decoded `.png` / `.psd` sources.
pub fn catalog_with_sources<'a>(
    recipe: &Recipe,
    source: impl Fn(&str) -> Option<&'a DecodedSource>,
) -> Result<Vec<SourceFrame>, String> {
    recipe.validate()?;
    for src in &recipe.sources {
        let item = source(&src.path).ok_or_else(|| format!("missing source {}", src.path))?;
        let [w, h] = item.dimensions();
        if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
            return Err(format!("invalid source dimensions {}", src.path));
        }
    }
    if let Layout::PsdLayers {
        source: source_id,
        include_hidden,
        layers,
    } = &recipe.layout
    {
        let src = recipe
            .sources
            .iter()
            .find(|s| s.id == *source_id)
            .ok_or_else(|| format!("unknown source {source_id}"))?;
        let Some(DecodedSource::Psd(doc)) = source(&src.path) else {
            return Err(format!(
                "psd_layers layout requires decoded PSD source {}",
                src.path
            ));
        };
        let opts = PsdSourceOptions {
            include_hidden: *include_hidden,
            layers: layers.clone(),
        };
        let picked = doc.select_pixel_layers(&opts)?;
        if picked.is_empty() {
            return Err(format!(
                "PSD {} contains no matching pixel layers",
                src.path
            ));
        }
        return Ok(picked
            .into_iter()
            .map(|l| SourceFrame {
                id: format!("{source_id}@{}", l.key),
                source: source_id.clone(),
                rect: [0, 0, doc.width, doc.height],
            })
            .collect());
    }
    grid::enumerate_dims(recipe, |path| source(path).map(DecodedSource::dimensions))
}

pub fn cook(
    recipe: &Recipe,
    read: impl FnMut(&str) -> Result<Vec<u8>, String>,
) -> Result<CookedSprite, String> {
    let sources = load(recipe, read)?;
    cook_with_sources(recipe, |path| sources.get(path))
}

/// Uses already-decoded PNGs so hot reload and browser loading share the same atlas compiler.
pub fn cook_with_images<'a>(
    recipe: &Recipe,
    image: impl Fn(&str) -> Option<&'a ImageAsset>,
) -> Result<CookedSprite, String> {
    recipe.validate()?;
    let mut owned = BTreeMap::new();
    for src in &recipe.sources {
        if owned.contains_key(&src.path) {
            continue;
        }
        let im = image(&src.path).ok_or_else(|| format!("missing PNG source {}", src.path))?;
        owned.insert(src.path.clone(), DecodedSource::Image(im.clone()));
    }
    cook_with_sources(recipe, |path| owned.get(path))
}

fn clip_bound(index: usize) -> Result<u16, String> {
    u16::try_from(index).map_err(|_| "sprite clip frame index exceeds u16".into())
}

fn last_frame(count: usize) -> Result<u16, String> {
    clip_bound(count.checked_sub(1).ok_or("sprite clip has no frames")?)
}

/// Cooks already-decoded `.png` and `.psd` sources into one compact nearest-sampled RGBA8 atlas.
pub fn cook_with_sources<'a>(
    recipe: &Recipe,
    source: impl Fn(&str) -> Option<&'a DecodedSource>,
) -> Result<CookedSprite, String> {
    recipe.validate()?;
    let mut pixels = 0u64;
    let mut by_path = BTreeMap::new();
    for src in &recipe.sources {
        let item = source(&src.path).ok_or_else(|| format!("missing source {}", src.path))?;
        let [w, h] = item.dimensions();
        if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
            return Err(format!("invalid source dimensions {}", src.path));
        }
        if let DecodedSource::Image(im) = item
            && im.rgba8.len() != rgba_byte_len(im.width, im.height)?
        {
            return Err(format!("invalid RGBA image {}", src.path));
        }
        if !by_path.contains_key(src.path.as_str()) {
            pixels = pixels
                .checked_add(u64::from(w) * u64::from(h))
                .ok_or("decoded sprite pixel count overflow")?;
        }
        if pixels > MAX_SOURCE_PIXELS {
            return Err("decoded sprite inputs exceed 64 MiB".into());
        }
        by_path.insert(src.path.as_str(), item);
    }

    let catalog = catalog_with_sources(recipe, |p| by_path.get(p).copied())?;
    let by_id: BTreeMap<_, _> = catalog.iter().map(|f| (f.id.as_str(), f)).collect();
    let mut frames = Vec::new();
    let mut clips = Vec::new();
    let make_frame = |f: &SourceFrame, duration_ms, pivot, events| CookedFrame {
        id: f.id.clone(),
        source: f.source.clone(),
        rect: f.rect,
        duration_ms,
        pivot,
        events,
    };
    if recipe.clips.is_empty() {
        frames.extend(
            catalog
                .iter()
                .map(|f| make_frame(f, recipe.default_duration_ms, recipe.pivot, Vec::new())),
        );
        clips.push(CookedClip {
            id: "default".into(),
            name: recipe.name.clone(),
            from: 0,
            to: last_frame(frames.len())?,
            direction: Direction::Forward,
            repeat: None,
        });
    } else {
        for clip in &recipe.clips {
            let from = clip_bound(frames.len())?;
            for pick in &clip.frames {
                let f = by_id.get(pick.frame.as_str()).ok_or_else(|| {
                    format!(
                        "clip {:?} references missing frame {:?}",
                        clip.id, pick.frame
                    )
                })?;
                frames.push(make_frame(
                    f,
                    pick.duration_ms.unwrap_or(recipe.default_duration_ms),
                    pick.pivot.unwrap_or(recipe.pivot),
                    pick.events.clone(),
                ));
            }
            clips.push(CookedClip {
                id: clip.id.clone(),
                name: clip.name.clone(),
                from,
                to: last_frame(frames.len())?,
                direction: clip.direction,
                repeat: clip.repeat.filter(|&r| r != 0),
            });
        }
    }

    // Materialize images keyed per packing source identity:
    // - For `Layout::PsdLayers`, each selected layer gets its own rendered full-canvas image keyed
    //   by `frame.id` so distinct layers from one PSD pack cleanly into separate atlas rects.
    // - For `Images`/`Sheet`/`Rects`, each `PngSource` ID maps to either its PNG image or its
    //   composited PSD image (`src.psd`), allowing one PSD file to supply multiple layer combos.
    let mut rendered: BTreeMap<String, ImageAsset> = BTreeMap::new();
    let mut borrowed: BTreeMap<String, &ImageAsset> = BTreeMap::new();
    let mut frame_pack_keys: Vec<(String, [u32; 4])> = Vec::with_capacity(frames.len());

    if let Layout::PsdLayers {
        source: source_id, ..
    } = &recipe.layout
    {
        let src = recipe
            .sources
            .iter()
            .find(|s| s.id == *source_id)
            .ok_or_else(|| format!("unknown source {source_id}"))?;
        let Some(DecodedSource::Psd(doc)) = by_path.get(src.path.as_str()).copied() else {
            return Err(format!("missing decoded PSD {}", src.path));
        };
        let prefix = format!("{source_id}@");
        for f in &frames {
            if !rendered.contains_key(&f.id) {
                let layer_key =
                    f.id.strip_prefix(&prefix)
                        .ok_or_else(|| format!("invalid PSD layer frame ID {}", f.id))?;
                rendered.insert(f.id.clone(), doc.render_layer(layer_key)?);
            }
            frame_pack_keys.push((f.id.clone(), f.rect));
        }
    } else {
        let src_by_id: BTreeMap<&str, &crate::PngSource> =
            recipe.sources.iter().map(|s| (s.id.as_str(), s)).collect();
        for f in &frames {
            if !borrowed.contains_key(&f.source) && !rendered.contains_key(&f.source) {
                let src = src_by_id[f.source.as_str()];
                match by_path[src.path.as_str()] {
                    DecodedSource::Image(im) => {
                        borrowed.insert(f.source.clone(), im);
                    }
                    DecodedSource::Psd(doc) => {
                        rendered.insert(f.source.clone(), doc.composite(&src.psd)?);
                    }
                }
            }
            frame_pack_keys.push((f.source.clone(), f.rect));
        }
    }

    let mut unique: BTreeMap<(&str, [u32; 4]), &ImageAsset> = BTreeMap::new();
    for (pack_id, rect) in &frame_pack_keys {
        let im = borrowed
            .get(pack_id.as_str())
            .copied()
            .or_else(|| rendered.get(pack_id.as_str()))
            .ok_or_else(|| format!("missing materialized image for {pack_id}"))?;
        unique.insert((pack_id.as_str(), *rect), im);
    }

    let mut keys: Vec<_> = unique.keys().copied().collect();
    keys.sort_by_key(|&(p, r)| (std::cmp::Reverse(r[3]), std::cmp::Reverse(r[2]), p, r));
    let area: u64 = keys
        .iter()
        .map(|(_, r)| u64::from(r[2]) * u64::from(r[3]))
        .sum();
    if area > u64::from(MAX_SIDE).pow(2) {
        return Err(format!(
            "sprite frames exceed the {MAX_SIDE}x{MAX_SIDE} atlas budget"
        ));
    }
    // An atlas that fits the WebGL2 side is packed within it, so every backend can draw it;
    // only frames that cannot fit there use the larger WebGPU and desktop side.
    let Best {
        width,
        height,
        positions,
        ..
    } = pack(&keys, MAX_SIDE_WEBGL2)
        .or_else(|| pack(&keys, MAX_SIDE))
        .ok_or_else(|| format!("sprites do not fit within the {MAX_SIDE}x{MAX_SIDE} atlas"))?;
    let mut rgba = vec![0; rgba_byte_len(width, height)?];
    let mut mapped = BTreeMap::new();
    for (key, [dx, dy]) in keys.into_iter().zip(positions) {
        let im = unique[&key];
        let [x, y, w, h] = key.1;
        let span = rgba_byte_len(w, 1)?;
        for row in 0..h {
            let from = rgba_byte_offset(x, y.saturating_add(row), im.width)?;
            let to = rgba_byte_offset(dx, dy.saturating_add(row), width)?;
            let (Some(dst), Some(src)) = (
                rgba.get_mut(to..to.saturating_add(span)),
                im.rgba8.get(from..from.saturating_add(span)),
            ) else {
                return Err(format!("frame {} lies outside its source image", key.0));
            };
            dst.copy_from_slice(src);
        }
        mapped.insert(key, [dx, dy, w, h]);
    }
    for (f, (pack_id, orig_rect)) in frames.iter_mut().zip(&frame_pack_keys) {
        f.rect = mapped[&(pack_id.as_str(), *orig_rect)];
    }
    recipe.hitboxes.validate_targets(
        catalog.iter().map(|f| f.id.as_str()),
        clips.iter().map(|c| c.id.as_str()),
    )?;
    Ok(CookedSprite {
        hitboxes: recipe.hitboxes.clone(),
        id: recipe.id.clone(),
        name: recipe.name.clone(),
        width,
        height,
        rgba,
        frames,
        clips,
    })
}

struct Best {
    width: u32,
    height: u32,
    positions: Vec<[u32; 2]>,
    score: (u64, u32, u32),
}

/// The smallest shelf packing of `keys` within `max_side` on both axes, over candidate widths.
fn pack(keys: &[(&str, [u32; 4])], max_side: u32) -> Option<Best> {
    let widths: BTreeSet<_> = keys
        .iter()
        .map(|k| k.1[2])
        .max()
        .into_iter()
        .chain([32, 64, 128, 256, 512, 1024, 2048, 4096])
        .filter(|&w| w <= max_side)
        .collect();
    let mut best: Option<Best> = None;
    for limit in widths {
        if let Some((w, h, positions)) = place(keys, limit, max_side) {
            let score = (u64::from(w) * u64::from(h), w.max(h), w);
            if best.as_ref().is_none_or(|b| score < b.score) {
                best = Some(Best {
                    width: w,
                    height: h,
                    positions,
                    score,
                });
            }
        }
    }
    best
}

/// First-fit shelves, ordered by decreasing height, `limit` wide and at most `max_height` tall.
fn place(
    keys: &[(&str, [u32; 4])],
    limit: u32,
    max_height: u32,
) -> Option<(u32, u32, Vec<[u32; 2]>)> {
    let mut shelves: Vec<(u32, u32)> = Vec::new();
    let mut width = 0;
    let mut height: u32 = 0;
    let mut positions = Vec::with_capacity(keys.len());
    for (_, r) in keys {
        let [_, _, w, h] = *r;
        if w > limit {
            return None;
        }
        let fits = |used: u32| used.checked_add(w).is_some_and(|end| end <= limit);
        let row = if let Some(row) = shelves.iter_mut().find(|(used, _)| fits(*used)) {
            row
        } else {
            let next = height.checked_add(h).filter(|&end| end <= max_height)?;
            shelves.push((0, height));
            height = next;
            shelves.last_mut()?
        };
        positions.push([row.0, row.1]);
        row.0 = row.0.checked_add(w)?;
        width = width.max(row.0);
    }
    Some((width, height, positions))
}

/// Bytes in a `width`×`height` RGBA8 image, checked in `u64` before narrowing to `usize`.
pub(crate) fn rgba_byte_len(width: u32, height: u32) -> Result<usize, String> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|px| px.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| format!("a {width}x{height} RGBA image does not fit in memory"))
}

/// Byte offset of pixel (`x`, `y`) in an RGBA8 image `stride` pixels wide, checked in `u64`.
pub(crate) fn rgba_byte_offset(x: u32, y: u32, stride: u32) -> Result<usize, String> {
    u64::from(y)
        .checked_mul(u64::from(stride))
        .and_then(|row| row.checked_add(u64::from(x)))
        .and_then(|px| px.checked_mul(4))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| format!("pixel ({x}, {y}) at stride {stride} is out of range"))
}

#[cfg(test)]
mod tests {
    use super::{rgba_byte_len, rgba_byte_offset};

    #[test]
    fn cooked_clip_bounds_are_checked_and_have_identical_json_on_both_widths() {
        let clip = crate::CookedClip {
            id: "a".into(),
            name: "Walk".into(),
            from: super::clip_bound(crate::MAX_FRAMES - 1).unwrap(),
            to: super::last_frame(crate::MAX_PICKS).unwrap(),
            direction: crate::Direction::Forward,
            repeat: None,
        };
        assert_eq!(
            serde_json::to_string(&clip).unwrap(),
            r#"{"id":"a","name":"Walk","from":4095,"to":16383,"direction":"forward","repeat":null}"#
        );
        assert_eq!(super::last_frame(65_536), Ok(u16::MAX));
        assert!(super::clip_bound(65_536).is_err());
        assert!(super::last_frame(0).is_err());
    }

    #[test]
    fn rgba_sizes_and_offsets_are_checked_without_allocating() {
        assert_eq!(rgba_byte_len(4096, 4096), Ok(64 * 1024 * 1024));
        assert_eq!(rgba_byte_offset(3, 2, 10), Ok((2 * 10 + 3) * 4));
        // Past u64: refused on every target.
        assert!(rgba_byte_len(u32::MAX, u32::MAX).is_err());
        assert!(rgba_byte_offset(u32::MAX, u32::MAX, u32::MAX).is_err());
        // Exactly 4 GiB: representable only with a 64-bit usize.
        let four_gib = rgba_byte_len(65_536, 16_384);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(four_gib, Ok(1 << 32));
        #[cfg(target_pointer_width = "32")]
        assert!(four_gib.is_err());
    }
}
