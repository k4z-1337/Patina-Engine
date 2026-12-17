use super::{ImportSettings, Layers, Pivot, PivotSpace};
use crate::{
    AsepriteFrame, AsepriteSheet, AsepriteSlice, AsepriteSliceKey, AsepriteTag, FrameListFormat,
    PlayDirection,
};
use engine_aseprite::{Direction, LayerKind, PaletteEntry, SpriteFile, import::layer_identities};
use engine_assets::ImageAsset;
use engine_render::SpriteRect;
use glam::{IVec2, UVec2, Vec2};
use std::collections::BTreeSet;

const MAX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_VISITS: u64 = 64 * 1024 * 1024;
const MAX_OUTPUT_FRAMES: u64 = 65_536;
const MAX_METADATA_BYTES: u64 = 16 * 1024 * 1024;

fn check_import_budget(
    frames: u64,
    variants: u64,
    area: u64,
    mut entries: impl Iterator<Item = (u64, u64, u64)>,
) -> Result<(), &'static str> {
    if frames == 0 || variants == 0 || area == 0 {
        return Err("provide a non-empty sprite frame");
    }
    if frames
        .checked_mul(variants)
        .filter(|&outputs| outputs <= MAX_OUTPUT_FRAMES)
        .and_then(|outputs| outputs.checked_mul(area))
        .is_none_or(|pixels| pixels > MAX_VISITS)
    {
        return Err("import exceeds the 64 Mi pixel or 65536 output frame budget");
    }
    // Each tag costs 64 bytes and each slice costs 64 bytes per key.
    let metadata = entries.try_fold(0u64, |total, (name, text, records)| {
        total
            .checked_add(name)?
            .checked_add(text)?
            .checked_add(records.checked_mul(64)?)
    });
    if metadata
        .and_then(|size| size.checked_mul(variants))
        .is_none_or(|bytes| bytes > MAX_METADATA_BYTES)
    {
        return Err("derived tag/slice metadata exceeds 16 MiB");
    }
    Ok(())
}

pub struct CookedSheet {
    /// "merged" or a layer identity derived from the document.
    pub key: String,
    pub hitboxes: std::sync::Arc<engine_core::sprite_hitboxes::Hitboxes>,
    pub pages: Vec<ImageAsset>,
    pub frame_pages: Vec<usize>,
    pub sheet: AsepriteSheet,
    pub pixels_per_unit: f32,
    pub pivots: Vec<Vec2>,
}
/// Generate static, lossless, point-sampled RGBA pages. The original document remains intact.
pub fn cook(
    file: &SpriteFile,
    settings: &ImportSettings,
    page_limit: u32,
) -> Result<Vec<CookedSheet>, String> {
    cook_with_palette(file, settings, page_limit, None)
}
/// Repaint indexed cels through an alternate RGBA palette before blending.
pub fn cook_with_palette(
    file: &SpriteFile,
    settings: &ImportSettings,
    page_limit: u32,
    palette: Option<&[PaletteEntry]>,
) -> Result<Vec<CookedSheet>, String> {
    settings.validate().map_err(|e| e.to_string())?;
    if !settings.hitboxes.is_empty() {
        let ids = (0..file.frames.len())
            .map(|n| n.to_string())
            .collect::<Vec<_>>();
        let mut clips = file
            .tags
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>();
        if clips.is_empty() {
            clips.push("default");
        }
        settings
            .hitboxes
            .validate_targets(ids.iter().map(String::as_str), clips.into_iter())?;
    }
    let hitboxes = std::sync::Arc::new(settings.hitboxes.clone());
    if file.frames.is_empty() || page_limit == 0 || page_limit > 16384 {
        return Err("provide at least one frame and a texture limit between 1 and 16384".into());
    }
    if palette.is_some_and(|p| p.is_empty() || p.len() > 256)
        || palette.is_some() && file.format != engine_aseprite::PixelFormat::Indexed
    {
        return Err("palette overrides require an indexed source and 1 to 256 colors".into());
    }
    let mut variants = Vec::new();
    let ids = layer_identities(file).map_err(|e| e.to_string())?;
    match &settings.layers {
        Layers::Merged => variants.push(("merged".into(), None)),
        layers => {
            let selected: BTreeSet<_> = match layers {
                Layers::Selected(s) => s.iter().map(String::as_str).collect(),
                _ => BTreeSet::new(),
            };
            for l in ids {
                if file.layers[l.index].kind != LayerKind::Group
                    && !l.reference
                    && (l.visible || settings.include_hidden)
                    && (selected.is_empty() || selected.contains(l.key.as_str()))
                {
                    variants.push((l.key, Some(l.index)));
                }
            }
            if !selected.is_empty() && selected.len() != variants.len() {
                return Err(
                    "one or more selected layer IDs are missing, hidden or not drawable".into(),
                );
            }
        }
    }
    if variants.is_empty() {
        return Err("source contains no drawable layers with these import settings".into());
    }
    let count = |n: usize| u64::try_from(n).expect("supported host width");
    let area = u64::from(file.width) * u64::from(file.height);
    let entries = file
        .tags
        .iter()
        .map(|t| (&t.name, &t.user.text, 1))
        .chain(
            file.slices
                .iter()
                .map(|s| (&s.name, &s.user.text, count(s.keys.len()))),
        )
        .map(|(name, text, records)| {
            (
                count(name.len()),
                count(text.as_ref().map_or(0, String::len)),
                records,
            )
        });
    check_import_budget(
        count(file.frames.len()),
        count(variants.len()),
        area,
        entries,
    )?;
    let mut budget = MAX_BYTES;
    variants
        .into_iter()
        .map(|(key, layer)| {
            let mut images = Vec::with_capacity(file.frames.len());
            let mut remaining_source = budget;
            let mut frames = Vec::with_capacity(file.frames.len());
            let mut pivots = Vec::with_capacity(file.frames.len());
            for (i, frame) in file.frames.iter().enumerate() {
                let rgba = match palette {
                    Some(p) => file.render_frame_with_palette(i, settings.include_hidden, layer, p),
                    None => file.render_frame_with(i, settings.include_hidden, layer),
                }
                .map_err(|e| format!("frame {}: {e}", i + 1))?;
                // The canvas dimensions are u16, so its full RGBA size fits u64.
                if count(rgba.len()) != area * 4 {
                    return Err("rendered sprite frame does not match its canvas size".into());
                }
                let canvas = UVec2::new(file.width.into(), file.height.into());
                let local = opaque_bounds(&rgba, canvas.x);
                let bounds = if settings.trim {
                    local
                } else {
                    SpriteRect::new(0, 0, canvas.x, canvas.y)
                };
                const INVALID_CROP: &str = "sprite crop is outside the rendered frame";
                let index = |n: u64| usize::try_from(n).map_err(|_| INVALID_CROP);
                let row_bytes = u64::from(bounds.width) * 4;
                let crop_bytes = row_bytes
                    .checked_mul(u64::from(bounds.height))
                    .ok_or(INVALID_CROP)?;
                remaining_source = remaining_source
                    .checked_sub(crop_bytes)
                    .ok_or("trimmed frames exceed the 64 MiB working image budget")?;
                let mut cropped = Vec::with_capacity(index(crop_bytes)?);
                let bottom = bounds.y.checked_add(bounds.height).ok_or(INVALID_CROP)?;
                for y in bounds.y..bottom {
                    let at = (u64::from(y) * u64::from(canvas.x))
                        .checked_add(u64::from(bounds.x))
                        .and_then(|pixel| pixel.checked_mul(4))
                        .ok_or(INVALID_CROP)?;
                    let end = at.checked_add(row_bytes).ok_or(INVALID_CROP)?;
                    let row = rgba.get(index(at)?..index(end)?).ok_or(INVALID_CROP)?;
                    cropped.extend_from_slice(row);
                }
                images.push(ImageAsset {
                    width: bounds.width,
                    height: bounds.height,
                    rgba8: cropped,
                });
                let events = frame
                    .cels
                    .iter()
                    .filter(|(id, _)| layer.is_none_or(|l| l == usize::from(**id)))
                    .filter_map(|(_, cel)| cel.user.text.clone())
                    .collect();
                frames.push(AsepriteFrame {
                    name: None,
                    rect: bounds,
                    trimmed: bounds.size() != canvas,
                    trim_offset: IVec2::new(bounds.x as i32, bounds.y as i32),
                    source_size: canvas,
                    duration_ms: u32::from(frame.duration_ms),
                    events,
                });
                let supplied = settings
                    .pivot_slice
                    .as_deref()
                    .and_then(|s| file.slices.iter().find(|slice| slice.name == s))
                    .and_then(|s| s.keys.iter().rev().find(|k| k.frame <= i as u32))
                    .and_then(|k| {
                        k.pivot.map(|[x, y]| {
                            Vec2::new(k.bounds.x as f32 + x as f32, k.bounds.y as f32 + y as f32)
                        })
                    });
                pivots.push(supplied.unwrap_or_else(|| fallback_pivot(settings, canvas, local)));
            }
            let (pages, page_indices) = pack(
                &mut frames,
                &images,
                page_limit,
                u32::from(settings.padding),
                &mut budget,
            )?;
            let mut tags: Vec<_> = file
                .tags
                .iter()
                .map(|tag| AsepriteTag {
                    name: tag.name.clone(),
                    from: tag.from.into(),
                    to: tag.to.into(),
                    direction: match tag.direction {
                        Direction::Forward => PlayDirection::Forward,
                        Direction::Reverse => PlayDirection::Reverse,
                        Direction::PingPong => PlayDirection::PingPong,
                        Direction::PingPongReverse => PlayDirection::PingPongReverse,
                    },
                    repeat: (tag.repeat > 0).then_some(u32::from(tag.repeat)),
                    data: tag.user.text.clone(),
                })
                .collect();
            if tags.is_empty() {
                tags.push(AsepriteTag {
                    name: "default".into(),
                    from: 0,
                    to: frames.len() - 1,
                    direction: PlayDirection::Forward,
                    repeat: None,
                    data: None,
                });
            }
            if tags.iter().any(|t| t.from > t.to || t.to >= frames.len()) {
                return Err("tag references a missing frame".into());
            }
            let slices = file
                .slices
                .iter()
                .map(|s| AsepriteSlice {
                    name: s.name.clone(),
                    data: s.user.text.clone(),
                    keys: s
                        .keys
                        .iter()
                        .map(|k| AsepriteSliceKey {
                            frame: k.frame as usize,
                            position: IVec2::new(k.bounds.x, k.bounds.y),
                            size: UVec2::new(k.bounds.width, k.bounds.height),
                            pivot: k.pivot.map(IVec2::from),
                        })
                        .collect(),
                })
                .collect();
            let sheet = AsepriteSheet {
                format: FrameListFormat::Array,
                frames,
                tags,
                slices,
                image: None,
                image_size: (pages.len() == 1).then(|| UVec2::new(pages[0].width, pages[0].height)),
            };
            Ok(CookedSheet {
                hitboxes: hitboxes.clone(),
                key,
                pages,
                frame_pages: page_indices,
                sheet,
                pivots,
                pixels_per_unit: settings.pixels_per_unit,
            })
        })
        .collect()
}

fn opaque_bounds(bytes: &[u8], width: u32) -> SpriteRect {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    // The caller checks the exact canvas size and the 64 Mi pixel budget first.
    for (i, rgba) in (0u32..).zip(bytes.as_chunks::<4>().0) {
        if rgba[3] != 0 {
            let (x, y) = (i % width, i / width);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    if x0 == u32::MAX {
        SpriteRect::new(0, 0, 1, 1)
    } else {
        SpriteRect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1)
    }
}
fn fallback_pivot(s: &ImportSettings, canvas: UVec2, local: SpriteRect) -> Vec2 {
    let (origin, size) = match s.pivot_space {
        PivotSpace::Canvas => (Vec2::ZERO, canvas),
        PivotSpace::Local => (Vec2::new(local.x as f32, local.y as f32), local.size()),
    };
    let fraction = match s.pivot {
        Pivot::Pixels([x, y]) => return origin + Vec2::new(x as f32, y as f32),
        Pivot::TopLeft => [0., 0.],
        Pivot::Top => [0.5, 0.],
        Pivot::TopRight => [1., 0.],
        Pivot::Left => [0., 0.5],
        Pivot::Center => [0.5, 0.5],
        Pivot::Right => [1., 0.5],
        Pivot::BottomLeft => [0., 1.],
        Pivot::Bottom => [0.5, 1.],
        Pivot::BottomRight => [1., 1.],
    };
    origin + Vec2::from(fraction) * size.as_vec2()
}

fn pack(
    frames: &mut [AsepriteFrame],
    images: &[ImageAsset],
    limit: u32,
    pad: u32,
    budget: &mut u64,
) -> Result<(Vec<ImageAsset>, Vec<usize>), String> {
    let mut area = 0u64;
    let mut widest = 1;
    for img in images {
        let (w, h) = (img.width + 2 * pad, img.height + 2 * pad);
        if w.max(h) > limit {
            return Err(format!(
                "a trimmed {w} × {h} frame including padding exceeds this target's {limit} pixel texture limit"
            ));
        }
        area += u64::from(w) * u64::from(h);
        widest = widest.max(w);
    }
    if area > *budget / 4 {
        return Err("cooked sprite pages exceed the 64 MiB import budget".into());
    }
    let width = (area.isqrt() as u32)
        .max(widest)
        .next_power_of_two()
        .min(limit);
    let mut sizes = vec![UVec2::ZERO];
    let mut indices = Vec::with_capacity(frames.len());
    let (mut x, mut y, mut row) = (0, 0, 0);
    for (f, img) in frames.iter_mut().zip(images) {
        let (w, h) = (img.width + 2 * pad, img.height + 2 * pad);
        if x + w > width {
            x = 0;
            y += row;
            row = 0;
        }
        if y + h > limit {
            x = 0;
            y = 0;
            row = 0;
            sizes.push(UVec2::ZERO);
        }
        let page = sizes.len() - 1;
        sizes[page] = sizes[page].max(UVec2::new(x + w, y + h));
        f.rect = SpriteRect::new(x + pad, y + pad, img.width, img.height);
        indices.push(page);
        x += w;
        row = row.max(h);
    }
    let total = sizes
        .iter()
        .map(|s| u64::from(s.x) * u64::from(s.y) * 4)
        .sum();
    *budget = budget
        .checked_sub(total)
        .ok_or("cooked page allocations exceed the 64 MiB import budget")?;
    let mut pages: Vec<_> = sizes
        .into_iter()
        .map(|s| ImageAsset::solid(s.x, s.y, [0; 4]))
        .collect();
    for ((frame, img), page) in frames.iter().zip(images).zip(indices.iter().copied()) {
        let page = &mut pages[page];
        for (dy, row) in img.rgba8.chunks_exact(img.width as usize * 4).enumerate() {
            let at =
                ((frame.rect.y as usize + dy) * page.width as usize + frame.rect.x as usize) * 4;
            page.rgba8[at..at + row.len()].copy_from_slice(row);
        }
    }
    Ok((pages, indices))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn import_limits_reject_empty_frames_and_overflow_without_allocating_pixels() {
        // The two variants together reach both the pixel and metadata limits exactly.
        let entries = [(1, 63, 1), (0, 0, MAX_METADATA_BYTES / 128 - 2)];
        assert!(check_import_budget(1, 2, MAX_VISITS / 2, entries.into_iter()).is_ok());
        assert!(check_import_budget(0, 2, 1, entries.into_iter()).is_err());
        assert!(check_import_budget(1, 2, 0, entries.into_iter()).is_err());
        assert!(check_import_budget(1, 2, MAX_VISITS / 2 + 1, entries.into_iter()).is_err());
        let extra_byte = entries.into_iter().chain([(1, 0, 0)]);
        assert!(check_import_budget(1, 2, 1, extra_byte).is_err());
        assert!(check_import_budget(1 << 32, 1 << 32, 1, entries.into_iter()).is_err());
        for entry in [(1, u64::MAX, 0), (0, 0, 1 << 58), (1 << 63, 0, 0)] {
            assert!(check_import_budget(1, 2, 1, std::iter::once(entry)).is_err());
        }
    }
}
