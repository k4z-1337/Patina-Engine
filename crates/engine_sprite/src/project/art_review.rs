//! A transient art brief for Studio's sprite importer. The creator declares
//! authorship, rights and intended style. The checker can verify exact source
//! identity and the pixels in a cook. It cannot certify rights or taste.
use serde_json::{Value, json};

const MAX_IMAGES: u32 = 16;
const MAX_COLORS: u32 = 256;
const MAX_NAME: u32 = 180;
const MAX_STYLE: u32 = 256;
const MAX_PROVIDER: u32 = 128;
const MAX_PROVENANCE: u32 = 512;
const MAX_LICENSE: u32 = 256;
const MAX_MANIFEST_BYTES: u64 = 32 * 1024;
const MAX_FRAMES: u32 = 32;
const MAX_SIDE: u32 = 1024;
const MAX_PIXELS: u64 = 256 * 1024;

/// The installed import commands and sprite_import_schema use this same
/// schema. A manifest is a request, never a new field in a saved recipe.
#[must_use]
pub fn schema() -> Value {
    let text = |limit: u32| json!({"type":"string","minLength":1,"maxLength":limit});
    let pair = |min: u32, max: u32| {
        json!({
            "type":"array","minItems":2,"maxItems":2,
            "items":{"type":"integer","minimum":min,"maximum":max}
        })
    };
    let image = json!({
        "type":"object","additionalProperties":false,
        "required":["name","provider","provenance","license","sha256","size"],
        "properties":{
            "name":text(MAX_NAME), "provider":text(MAX_PROVIDER),
            "provenance":text(MAX_PROVENANCE), "license":text(MAX_LICENSE),
            "sha256":{"type":"string","pattern":"^[0-9a-f]{64}$"}, "size":pair(1,u32::MAX)
        }
    });
    json!({
        "type":"object","additionalProperties":false,
        "description":format!("Creator declarations and unique file basenames. At most {MAX_MANIFEST_BYTES} JSON bytes. Review up to {MAX_FRAMES} cooked frames, {MAX_SIDE}px per sheet side, {MAX_PIXELS} total sheet pixels."),
        "required":["style","images","palette","pivot"],
        "properties":{
            "style":text(MAX_STYLE),
            "images":{"type":"array","minItems":1,"maxItems":MAX_IMAGES,"items":image},
            "palette":{"type":"array","minItems":1,"maxItems":MAX_COLORS,"uniqueItems":true,
                "description":"Exact set of visible RGB colors across cooked frames. Ignore fully transparent pixels.",
                "items":{"type":"string","pattern":"^#[0-9a-fA-F]{6}$"}},
            "pivot":pair(0,i32::MAX.unsigned_abs())
        }
    })
}

mod sheet;
mod validate;

use super::{Preview, SpriteDocument};
use engine_assets::ImageAsset;
use engine_scene::sprite_source::native;
use std::{collections::BTreeSet, path::Path};

/// Source declarations are kept only for this review. A manifest has to
/// match the exact preview that the importer will apply.
#[derive(Debug)]
pub struct Manifest {
    declared: Value,
    palette: BTreeSet<u32>,
    pivot: [u32; 2],
}

/// Every frame appears once at its cooked resolution. The report provides
/// the frame order and exact sheet rectangles, including transparent pixels.
#[derive(Debug)]
pub struct Review {
    pub sheet: ImageAsset,
    pub report: Value,
}

fn issue(code: &str, path: &str, expected: Value, got: Value, hint: &str) -> Value {
    json!({
        "code":code, "path":path, "mutated":false,
        "message":format!("Sprite art review failed at {path}."),
        "expected":expected,"got":got,"hint":hint,
    })
}

fn malformed(path: &str, expected: &str, got: Value) -> Value {
    issue(
        "art_manifest_invalid",
        path,
        json!(expected),
        got,
        "Read sprite_import_schema with format manifest and correct this declaration before importing.",
    )
}

fn media_issue(path: &str, message: &str) -> Value {
    issue(
        "art_source_unavailable",
        path,
        json!("a complete sprite preview"),
        json!(message),
        "Check the paths, source files and sprite import settings, then retry the review.",
    )
}

impl Manifest {
    /// Prepare a new draft using the brief's initial pivot. The document is
    /// still private to this operation, with no applied edit or file writes.
    /// Its first commit goes through the normal undoable Replace command.
    pub fn stage_project_files(
        &self,
        root: &Path,
        name: &str,
        paths: &[String],
    ) -> Result<(SpriteDocument, Preview, Review), Value> {
        if !u32::try_from(paths.len()).is_ok_and(|n| n <= MAX_IMAGES) {
            return Err(issue(
                "art_manifest_invalid",
                "paths",
                json!(MAX_IMAGES),
                json!("too many images"),
                "Split the input into smaller batches before reviewing the art.",
            ));
        }
        let mut doc = SpriteDocument::stage_project_files(root, name, paths)
            .map_err(|e| media_issue("paths", &e))?;
        let is_native = native(doc.source());
        let bundle = doc
            .bundle
            .as_mut()
            .ok_or_else(|| media_issue("paths", "missing staged media"))?;
        bundle.initial["pivot"] = if is_native {
            json!({"pixels":self.pivot})
        } else {
            json!(self.pivot)
        };
        let preview = doc.preview().map_err(|e| media_issue(name, &e))?;
        let review = self.review(&preview)?;
        Ok((doc, preview, review))
    }

    /// Compare the actual source hashes and dimensions, then check every
    /// cooked frame, including per-clip pivot overrides.
    pub fn review(&self, preview: &Preview) -> Result<Review, Value> {
        self.check_sources(preview)?;
        self.sheet(preview)
    }
}
