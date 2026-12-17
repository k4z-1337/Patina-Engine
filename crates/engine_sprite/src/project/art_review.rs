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
    let pair = |min: u32| {
        json!({
            "type":"array","minItems":2,"maxItems":2,
            "items":{"type":"integer","minimum":min,"maximum":u32::MAX}
        })
    };
    let image = json!({
        "type":"object","additionalProperties":false,
        "required":["name","provider","provenance","license","sha256","size"],
        "properties":{
            "name":text(MAX_NAME), "provider":text(MAX_PROVIDER),
            "provenance":text(MAX_PROVENANCE), "license":text(MAX_LICENSE),
            "sha256":{"type":"string","pattern":"^[0-9a-f]{64}$"}, "size":pair(1)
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
            "pivot":pair(0)
        }
    })
}
