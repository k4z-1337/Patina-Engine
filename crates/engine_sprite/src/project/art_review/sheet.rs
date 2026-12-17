//! Straight RGBA8 copies from the actual cooked atlas. Keep each frame's
//! orientation, scale and alpha, and separate cells with transparent gutters.
use super::{MAX_FRAMES, MAX_PIXELS, MAX_SIDE, Manifest, Preview, Review, issue, media_issue};
use crate::project::crop_frame;
use engine_assets::ImageAsset;
use engine_core::digest::sha256_hex;
use serde_json::{Value, json};
use std::collections::BTreeSet;

const GUTTER: u32 = 2;

fn large(got: Value) -> Value {
    issue(
        "art_sheet_too_large",
        "preview.frames",
        json!({
            "frames":MAX_FRAMES,"side":MAX_SIDE,"pixels":MAX_PIXELS.to_string()
        }),
        got,
        "Review fewer frames or split large sprites into separate imports.",
    )
}

fn shape(frame: u32) -> Value {
    media_issue(
        &format!("preview.frames[{frame}]"),
        "invalid cooked atlas frame",
    )
}

struct Frame<'a> {
    page: &'a ImageAsset,
    rect: [u32; 4],
    meta: &'a Value,
}

fn grid(n: u32, w: u32, h: u32) -> Result<(u32, u32, u32), Value> {
    // Try every column count. Prefer the most nearly square layout, then
    // fewer empty cells, then reading from left to right over top to bottom.
    (1..=n)
        .filter_map(|cols| {
            let side = |size: u32, count: u32| {
                let side = size
                    .checked_mul(count)?
                    .checked_add((count - 1).checked_mul(GUTTER)?)?;
                (side <= MAX_SIDE).then_some(side)
            };
            let width = side(w, cols)?;
            let height = side(h, n.div_ceil(cols))?;
            (u64::from(width) * u64::from(height) <= MAX_PIXELS).then_some((width, height, cols))
        })
        .min_by_key(|&(x, y, c)| {
            (
                x.abs_diff(y),
                u64::from(x) * u64::from(y),
                std::cmp::Reverse(c),
            )
        })
        .ok_or_else(|| large(json!({"frames":n,"cell":[w,h]})))
}

impl Manifest {
    fn frame<'a>(
        &self,
        preview: &'a Preview,
        index: u32,
        meta: &'a Value,
    ) -> Result<Frame<'a>, Value> {
        let page = meta["page"]
            .as_u64()
            .and_then(|p| usize::try_from(p).ok())
            .and_then(|p| preview.pages.get(p))
            .ok_or_else(|| shape(index))?;
        let [x, y, w, h]: [u32; 4] =
            serde_json::from_value(meta["rect"].clone()).map_err(|_| shape(index))?;
        let size = if let Some(canvas) = meta.get("source_size") {
            serde_json::from_value::<[u32; 2]>(canvas.clone()).map_err(|_| shape(index))?
        } else {
            [w, h]
        };
        if self.pivot[0] > size[0] || self.pivot[1] > size[1] {
            return Err(issue(
                "art_pivot_outside",
                "manifest.pivot",
                json!({"min":[0,0],"max":size,"frame":index}),
                json!(self.pivot),
                "Use a pivot within every untrimmed frame. Edge anchors are allowed.",
            ));
        }
        let observed: [f64; 2] =
            serde_json::from_value(meta["pivot"].clone()).map_err(|_| shape(index))?;
        if !observed
            .iter()
            .zip(self.pivot)
            .all(|(got, want)| got.total_cmp(&f64::from(want)).is_eq())
        {
            return Err(issue(
                "art_pivot_mismatch",
                &format!("preview.frames[{index}].pivot"),
                json!(self.pivot),
                meta["pivot"].clone(),
                "Match the recipe, clip override or Aseprite pivot slice to the approved anchor in canvas pixels.",
            ));
        }
        Ok(Frame {
            page,
            rect: [x, y, w, h],
            meta,
        })
    }

    pub(super) fn sheet(&self, preview: &Preview) -> Result<Review, Value> {
        let n = u32::try_from(preview.frames.len()).map_err(|_| large(json!("too many frames")))?;
        if n == 0 {
            return Err(media_issue("preview.frames", "no frames to review"));
        }
        if n > MAX_FRAMES {
            return Err(large(json!({"frames":n})));
        }
        let frames = (0..n)
            .zip(&preview.frames)
            .map(|(i, meta)| self.frame(preview, i, meta))
            .collect::<Result<Vec<_>, _>>()?;
        let cell_width = frames.iter().map(|f| f.rect[2]).max().unwrap_or_default();
        let cell_height = frames.iter().map(|f| f.rect[3]).max().unwrap_or_default();
        let (width, height, columns) = grid(n, cell_width, cell_height)?;
        // The grid bounds every cell by 1024x1024 and all cells together
        // by MAX_PIXELS before any frame pixels are copied.
        let bytes = |pixels: u64| {
            pixels
                .checked_mul(4)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| large(json!("pixel storage out of range")))
        };
        let mut rgba8 = vec![0; bytes(u64::from(width) * u64::from(height))?];
        let mut cells = Vec::new();
        let mut seen = BTreeSet::new();
        for (i, frame) in (0..n).zip(frames) {
            let [_, _, w, h] = frame.rect;
            let crop = crop_frame(frame.page, frame.rect)
                .map_err(|reason| media_issue(&format!("preview.frames[{i}].rect"), &reason))?;
            for pixel in crop.rgba8.as_chunks::<4>().0.iter().filter(|p| p[3] != 0) {
                let color = u32::from_be_bytes([0, pixel[0], pixel[1], pixel[2]]);
                if !self.palette.contains(&color) {
                    return Err(issue(
                        "art_palette_mismatch",
                        &format!("preview.frames[{i}]"),
                        json!("only visible colors from manifest.palette"),
                        json!(format!("#{color:06X}")),
                        "Correct this frame's pixels or review the new color before adding it to the brief.",
                    ));
                }
                seen.insert(color);
            }
            let x = i % columns * (cell_width + GUTTER);
            let y = i / columns * (cell_height + GUTTER);
            let row_bytes = bytes(u64::from(w))?;
            for (row, line) in (0..h).zip(crop.rgba8.chunks_exact(row_bytes)) {
                // Every row lies inside this checked grid cell.
                let start = bytes(u64::from(y + row) * u64::from(width) + u64::from(x))?;
                let end = start.checked_add(row_bytes).ok_or_else(|| shape(i))?;
                rgba8
                    .get_mut(start..end)
                    .ok_or_else(|| shape(i))?
                    .copy_from_slice(line);
            }
            cells.push(json!({
                "frame":i, "id":frame.meta["id"], "sheet":frame.meta["sheet"],
                "rect":[x,y,w,h], "pivot":self.pivot,
                "trim_offset":frame.meta.get("trim_offset").cloned().unwrap_or_else(||json!([0,0]))
            }));
        }
        if let Some(absent) = self.palette.difference(&seen).next() {
            return Err(issue(
                "art_palette_unused",
                "manifest.palette",
                json!(format!("#{absent:06X}")),
                json!("absent from visible pixels"),
                "Check the source and clip selection or remove an unused color from the declared palette.",
            ));
        }
        let report = json!({
            "manifest": self.declared,
            "declared":["style","provider","provenance","license"],
            "verified":["name","sha256","size","palette","pivot"],
            "source_digest":preview.source_digest(),
            "contact_sheet":{"size":[width,height],"columns":columns,"frames":cells,"rgba_sha256":sha256_hex(&rgba8)}
        });
        Ok(Review {
            sheet: ImageAsset {
                width,
                height,
                rgba8,
            },
            report,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheet_dimensions_fail_before_allocating_and_respect_both_caps() {
        assert_eq!(grid(1, 512, 512).unwrap(), (512, 512, 1));
        assert_eq!(grid(2, 1024, 125).unwrap(), (1024, 252, 1));
        for (n, w, h) in [
            (1, 513, 512),
            (1, 1025, 1),
            (2, u32::MAX, 1),
            (32, 1, u32::MAX),
        ] {
            assert_eq!(grid(n, w, h).unwrap_err()["code"], "art_sheet_too_large");
        }
    }
}
