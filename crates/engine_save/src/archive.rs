use crate::{SaveError, WorldSnapshot};
use engine_core::digest::{canonical_bytes, sha256_bytes};
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 8] = b"PATNSAVE";
const FORMAT_VERSION: u32 = 1;
// Magic, version, JSON length, thumbnail width/height, then canonical body and raw RGBA8.
const PREFIX: usize = 24;
const HASH_LEN: usize = 32;
const MAX_JSON: u64 = 16 * 1024 * 1024;
const MAX_THUMB_SIDE: u16 = 512;
pub const MAX_SAVE_BYTES: u64 = 16 * 1024 * 1024 + 512 * 512 * 4 + 24 + 32;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaveHeader {
    pub game_id: String,
    pub game_version: String,
    /// Game-defined payload version. Container and game migrations are independent.
    pub schema_version: u32,
    pub label: String,
    pub saved_unix_seconds: i64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Thumbnail {
    pub width: u16,
    pub height: u16,
    pub rgba8: Vec<u8>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SaveArchive {
    pub header: SaveHeader,
    pub world: WorldSnapshot,
    pub thumbnail: Option<Thumbnail>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Body<H, W> {
    header: H,
    world: W,
}

fn thumbnail_len(width: u16, height: u16) -> Result<u64, SaveError> {
    if (width == 0) != (height == 0) || width > MAX_THUMB_SIDE || height > MAX_THUMB_SIDE {
        return Err(SaveError::Format(
            "invalid thumbnail size (up to 512×512 RGBA8)".into(),
        ));
    }
    Ok(u64::from(width) * u64::from(height) * 4)
}
fn check_header(header: &SaveHeader) -> Result<(), SaveError> {
    if header.game_id.trim().is_empty()
        || header.game_id.len() > 128
        || header.game_version.len() > 128
        || header.label.len() > 256
    {
        return Err(SaveError::Format(
            "invalid game ID, version or label length".into(),
        ));
    }
    Ok(())
}
impl SaveArchive {
    /// Portable export bytes are identical to both backend records.
    pub fn encode(&self) -> Result<Vec<u8>, SaveError> {
        check_header(&self.header)?;
        let body = canonical_bytes(serde_json::to_value(Body {
            header: &self.header,
            world: &self.world,
        })?)?;
        let json_len = u64::try_from(body.len())
            .map_err(|_| SaveError::Format("save length overflows u64".into()))?;
        if json_len > MAX_JSON {
            return Err(SaveError::Format("JSON exceeds 16 MiB limit".into()));
        }
        let (width, height, pixels) = match &self.thumbnail {
            None => (0, 0, &[][..]),
            Some(image) => {
                let expected = thumbnail_len(image.width, image.height)?;
                if expected == 0 || Some(expected) != u64::try_from(image.rgba8.len()).ok() {
                    return Err(SaveError::Format(
                        "RGBA8 thumbnail byte count mismatch".into(),
                    ));
                }
                (image.width, image.height, image.rgba8.as_slice())
            }
        };
        let mut bytes = Vec::with_capacity(PREFIX + body.len() + pixels.len() + HASH_LEN);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&json_len.to_le_bytes());
        bytes.extend_from_slice(&width.to_le_bytes());
        bytes.extend_from_slice(&height.to_le_bytes());
        bytes.extend_from_slice(&body);
        bytes.extend_from_slice(pixels);
        let checksum = sha256_bytes(&bytes);
        bytes.extend_from_slice(&checksum);
        Ok(bytes)
    }
    /// Validate lengths and integrity before parsing JSON or allocating image storage.
    pub fn decode(bytes: &[u8]) -> Result<Self, SaveError> {
        let bad = |reason: &str| SaveError::Format(reason.to_owned());
        let total = u64::try_from(bytes.len()).map_err(|_| bad("length overflow"))?;
        if total > MAX_SAVE_BYTES || bytes.len() < PREFIX + HASH_LEN || &bytes[..8] != MAGIC {
            return Err(bad("invalid size or magic"));
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().expect("fixed header"));
        if version != FORMAT_VERSION {
            return Err(SaveError::UnsupportedFormat {
                generation: None,
                version,
            });
        }
        let len = u64::from_le_bytes(bytes[12..20].try_into().expect("fixed header"));
        let width = u16::from_le_bytes(bytes[20..22].try_into().expect("fixed header"));
        let height = u16::from_le_bytes(bytes[22..24].try_into().expect("fixed header"));
        let thumb = thumbnail_len(width, height)?;
        if len > MAX_JSON || len + thumb + 56 != total {
            return Err(bad("body length mismatch or exceeds limit"));
        }
        let (content, checksum) = bytes.split_at(bytes.len() - HASH_LEN);
        if sha256_bytes(content) != checksum {
            return Err(SaveError::Checksum);
        }
        let end =
            PREFIX + usize::try_from(len).map_err(|_| bad("body does not fit address space"))?;
        let Body { header, world } = serde_json::from_slice(&content[PREFIX..end])?;
        check_header(&header)?;
        let thumbnail = (thumb > 0).then(|| Thumbnail {
            width,
            height,
            rgba8: content[end..].to_vec(),
        });
        Ok(Self {
            header,
            world,
            thumbnail,
        })
    }
}

impl SaveArchive {
    /// Inspect portable metadata and the deterministic digest without returning captured pixels
    /// or game-specific data. Shared by file-transfer clients and MCP.
    pub fn summary(&self) -> Result<serde_json::Value, SaveError> {
        Ok(serde_json::json!({
            "game_id": self.header.game_id, "game_version": self.header.game_version,
            "schema_version": self.header.schema_version, "format_version": FORMAT_VERSION,
            "label": self.header.label, "saved_unix_seconds": self.header.saved_unix_seconds,
            "ticks": self.world.ticks.to_string(), "active_area": self.world.active_area,
            "areas": self.world.areas.keys().collect::<Vec<_>>(), "state_digest": self.world.digest()?,
            "thumbnail_size": self.thumbnail.as_ref().map(|t| [t.width, t.height]),
        }))
    }
}
