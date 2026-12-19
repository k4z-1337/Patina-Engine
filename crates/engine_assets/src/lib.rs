#![forbid(unsafe_code)]
//! Asset server, ref-counted typed `Handle<T>`s, PNG/palette/LDtk/BMFont/audio asset payloads,
//! `AssetManifest` with cache-busting filenames, per-area streaming bundles, and desktop hot-reload
//! (`engine-seams-v1` seam `(e)`).

#[cfg(any(target_family = "wasm", test))]
mod browser_png;

#[cfg(feature = "upgrade")]
pub mod upgrade;
use std::any::{Any, TypeId};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(not(target_family = "wasm"))]
use std::time::SystemTime;

use engine_core::{App, Plugin, Resources, Stage};
use serde::{Deserialize, Serialize};
use thiserror::Error;

mod bounded;

/// Marker trait implemented by all typed engine and game assets.
pub trait Asset: Send + Sync + 'static {}

/// Strongly-typed numeric asset identifier.
pub struct AssetId<T: Asset> {
    raw: u64,
    _marker: PhantomData<fn() -> T>,
}

impl<T: Asset> Copy for AssetId<T> {}
impl<T: Asset> Clone for AssetId<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Asset> PartialEq for AssetId<T> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}
impl<T: Asset> Eq for AssetId<T> {}
impl<T: Asset> Hash for AssetId<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.hash(state);
    }
}
impl<T: Asset> std::fmt::Debug for AssetId<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AssetId<{}>({})", std::any::type_name::<T>(), self.raw)
    }
}

impl<T: Asset> AssetId<T> {
    /// Raw numeric identifier.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.raw
    }
}

/// Reference-counted typed handle to an asset managed by `AssetServer`.
pub struct Handle<T: Asset> {
    id: AssetId<T>,
    ref_guard: Arc<()>,
}

impl<T: Asset> Clone for Handle<T> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            ref_guard: Arc::clone(&self.ref_guard),
        }
    }
}
impl<T: Asset> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl<T: Asset> Eq for Handle<T> {}
impl<T: Asset> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}
impl<T: Asset> std::fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Handle<{}>({})", std::any::type_name::<T>(), self.id.raw)
    }
}

impl<T: Asset> Handle<T> {
    fn new(raw: u64) -> Self {
        Self {
            id: AssetId {
                raw,
                _marker: PhantomData,
            },
            ref_guard: Arc::new(()),
        }
    }

    /// Underlying `AssetId<T>`.
    #[inline]
    pub const fn id(&self) -> AssetId<T> {
        self.id
    }

    /// Active strong handle count (including `AssetServer`'s internal tracking entry if retained).
    #[inline]
    pub fn strong_count(&self) -> usize {
        Arc::strong_count(&self.ref_guard)
    }
}

/// Lifecycle state of a requested asset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetLoadState {
    /// Async fetch / disk decode is in progress.
    Loading,
    /// Decoded and ready in `AssetServer::get`.
    Loaded,
    /// Failed to load or decode.
    Failed(String),
    /// Unknown or evicted handle.
    NotFound,
}

/// Lifecycle event emitted into `Events<AssetEvent<T>>` so `engine_render` and `engine_audio`
/// can upload GPU textures / audio buffers and hot-reload modified files automatically.
#[derive(Debug, Clone)]
pub enum AssetEvent<T: Asset> {
    /// Asset finished initial loading or was inserted procedurally.
    Loaded(Handle<T>),
    /// Asset was hot-reloaded on desktop after file modification on disk.
    Modified(Handle<T>),
    /// Asset was explicitly unloaded / evicted.
    Unloaded(AssetId<T>),
    /// Asset failed to load or parse.
    Failed {
        /// Handle of the failed asset.
        handle: Handle<T>,
        /// Human-readable error message.
        error: String,
    },
}

/// Errors produced when decoding built-in asset formats.
#[derive(Debug, Error)]
pub enum AssetDecodeError {
    /// Invalid PNG data.
    #[error("PNG decode error: {0}")]
    Png(String),
    /// Invalid UTF-8 text payload.
    #[error("UTF-8 decode error: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    /// I/O or HTTP fetch error.
    #[error("Asset I/O error: {0}")]
    Io(String),
}

// ---------------- Standard Engine Seam Asset Types (Seam `e`) ----------------

/// Straight-alpha `RGBA8` image decoded from PNG (non-sRGB raw bytes so pixel-art hex colours
/// and palette-remap indices survive bit-exact).
#[derive(Debug, Clone)]
pub struct ImageAsset {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Tightly-packed `width * height * 4` straight-alpha RGBA8 bytes.
    pub rgba8: Vec<u8>,
}
impl Asset for ImageAsset {}

impl ImageAsset {
    /// Creates a solid-colour `width × height` RGBA8 image (ideal for procedural placeholder art).
    pub fn solid(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let mut rgba8 = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..(width * height) {
            rgba8.extend_from_slice(&rgba);
        }
        Self {
            width,
            height,
            rgba8,
        }
    }

    /// Decodes a PNG byte slice into straight-alpha `RGBA8` (ignoring `iCCP`/text metadata).
    /// Ancillary chunks `> 64 KiB` (`eXIf`, `iCCP`, text, etc.) fail decode by design (`ADR-0010`).
    pub fn from_png_bytes(bytes: &[u8]) -> Result<Self, AssetDecodeError> {
        let mut decoder = new_bounded_png_decoder(bytes, 4)?;
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder
            .read_info()
            .map_err(|e| AssetDecodeError::Png(e.to_string()))?;
        let buf_len = reader
            .output_buffer_size()
            .ok_or_else(|| AssetDecodeError::Png("PNG output buffer size overflow".into()))?;
        let mut buf = vec![0u8; buf_len];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| AssetDecodeError::Png(e.to_string()))?;
        buf.truncate(info.buffer_size());
        let rgba8 = match info.color_type {
            png::ColorType::Rgba => buf,
            png::ColorType::Rgb => {
                let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
                for px in buf.as_chunks::<3>().0 {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
                for &g in &buf {
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity((info.width * info.height * 4) as usize);
                for px in buf.as_chunks::<2>().0 {
                    out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
                out
            }
            png::ColorType::Indexed => {
                return Err(AssetDecodeError::Png(
                    "Indexed PNG was not expanded by Transformations::EXPAND".into(),
                ));
            }
        };

        Ok(Self {
            width: info.width,
            height: info.height,
            rgba8,
        })
    }
}

/// Raw `R8` palette-indexed image asset (ADR-0003 §2),
/// preserving 1-byte-per-texel PNG-8 colour indices (`0..=255`) without expanding to RGBA8!
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexedImageAsset {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Tightly-packed `width * height` `R8` palette index bytes (`0..=255`).
    pub indices_r8: Vec<u8>,
    /// Embedded `PLTE` + `tRNS` RGBA8 palette entries (`<= 256`), when present in the PNG.
    pub embedded_palette: Vec<[u8; 4]>,
}
impl Asset for IndexedImageAsset {}

impl IndexedImageAsset {
    /// Decodes an indexed (`ColorType::Indexed`, 1/2/4/8-bit) or grayscale PNG into `1 byte/px` `R8` indices.
    /// Ancillary chunks `> 64 KiB` (`eXIf`, `iCCP`, text, etc.) fail decode by design (`ADR-0010`).
    pub fn from_png_bytes(bytes: &[u8]) -> Result<Self, AssetDecodeError> {
        let mut decoder = new_bounded_png_decoder(bytes, 1)?;
        // Keep `Transformations::IDENTITY` so `png` does NOT expand indexed palettes into RGB!
        decoder.set_transformations(png::Transformations::IDENTITY);
        let mut reader = decoder
            .read_info()
            .map_err(|e| AssetDecodeError::Png(e.to_string()))?;

        let embedded_palette = {
            let info = reader.info();
            match info.palette.as_deref() {
                Some(plte) => {
                    let trns = info.trns.as_deref().unwrap_or(&[]);
                    plte.as_chunks::<3>()
                        .0
                        .iter()
                        .enumerate()
                        .map(|(idx, rgb)| {
                            let a = trns.get(idx).copied().unwrap_or(255);
                            [rgb[0], rgb[1], rgb[2], a]
                        })
                        .collect()
                }
                None => Vec::new(),
            }
        };

        let buf_len = reader
            .output_buffer_size()
            .ok_or_else(|| AssetDecodeError::Png("PNG output buffer size overflow".into()))?;
        let mut buf = vec![0u8; buf_len];
        let out_info = reader
            .next_frame(&mut buf)
            .map_err(|e| AssetDecodeError::Png(e.to_string()))?;
        buf.truncate(out_info.buffer_size());
        if !matches!(
            out_info.color_type,
            png::ColorType::Indexed | png::ColorType::Grayscale
        ) {
            return Err(AssetDecodeError::Png(format!(
                "Expected Indexed or Grayscale PNG for IndexedImageAsset, found {:?}",
                out_info.color_type
            )));
        }

        let w = out_info.width as usize;
        let h = out_info.height as usize;
        let indices_r8 = match out_info.bit_depth {
            png::BitDepth::Eight => buf,
            png::BitDepth::Four => unpack_subbyte_rows(&buf, w, h, 4),
            png::BitDepth::Two => unpack_subbyte_rows(&buf, w, h, 2),
            png::BitDepth::One => unpack_subbyte_rows(&buf, w, h, 1),
            other => {
                return Err(AssetDecodeError::Png(format!(
                    "Unsupported bit depth {other:?} for IndexedImageAsset"
                )));
            }
        };

        Ok(Self {
            width: out_info.width,
            height: out_info.height,
            indices_r8,
            embedded_palette,
        })
    }
}

fn unpack_subbyte_rows(raw: &[u8], width: usize, height: usize, bits: usize) -> Vec<u8> {
    let row_bytes = (width * bits).div_ceil(8);
    let mask = ((1u16 << bits) - 1) as u8;
    let pixels_per_byte = 8 / bits;
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        for x in 0..width {
            let byte = row[x / pixels_per_byte];
            let shift = 8 - bits * ((x % pixels_per_byte) + 1);
            out.push((byte >> shift) & mask);
        }
    }
    out
}

/// Palette-strip texture asset (`colors_per_row` columns wide × `row_count` palette rows tall).
/// Row `0` is the base/reference palette; rows `1..row_count` are alternate palettes.
#[derive(Debug, Clone)]
pub struct PaletteAsset {
    /// Number of colour swatches per palette row.
    pub colors_per_row: u32,
    /// Number of palette rows in the strip.
    pub row_count: u32,
    /// Raw `RGBA8` strip texels (`colors_per_row * row_count * 4` bytes).
    pub rgba8: Vec<u8>,
}
impl Asset for PaletteAsset {}

impl PaletteAsset {
    /// Decodes a palette strip from PNG bytes.
    pub fn from_png_bytes(bytes: &[u8]) -> Result<Self, AssetDecodeError> {
        let img = ImageAsset::from_png_bytes(bytes)?;
        Ok(Self {
            colors_per_row: img.width,
            row_count: img.height,
            rgba8: img.rgba8,
        })
    }
}

/// Texture atlas metadata container (JSON or custom atlas descriptor).
#[derive(Debug, Clone)]
pub struct AtlasAsset {
    /// Logical asset path.
    pub path: String,
    /// Raw atlas descriptor bytes (e.g. JSON).
    pub bytes: Vec<u8>,
}
impl Asset for AtlasAsset {}

/// Aseprite JSON animation sheet container (`frames` + `meta.frameTags`).
#[derive(Debug, Clone)]
pub struct AnimationSetAsset {
    /// Logical asset path.
    pub path: String,
    /// Raw UTF-8 Aseprite JSON string.
    pub json: String,
}
impl Asset for AnimationSetAsset {}

/// LDtk tilemap project container.
#[derive(Debug, Clone)]
pub struct TilemapAsset {
    /// Logical asset path.
    pub path: String,
    /// Parent directory for resolving relative PNG tilesets.
    pub base_dir: String,
    /// Raw UTF-8 `.ldtk` JSON string.
    pub ldtk_json: String,
}
impl Asset for TilemapAsset {}

/// AngelCode BMFont `.fnt` descriptor container.
#[derive(Debug, Clone)]
pub struct FontAsset {
    /// Logical asset path.
    pub path: String,
    /// Parent directory for resolving font page PNGs.
    pub base_dir: String,
    /// Raw `.fnt` content.
    pub fnt_text: String,
}
impl Asset for FontAsset {}

/// Supported streaming/SFX audio container formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioFormat {
    /// OGG Vorbis (`.ogg`).
    OggVorbis,
    /// Uncompressed PCM WAV (`.wav`).
    Wav,
}

/// The `<track>.meta.json` sidecar version this build writes, and the newest Studio and MCP
/// edit. A sidecar with no `version` is version 0, the same keys from before versions were
/// recorded; the shared project upgrade records the version ([`upgrade`]).
pub const AUDIO_LOOP_META_VERSION: u32 = 1;

fn unversioned(v: &u64) -> bool {
    *v == 0
}

/// Optional sidecar `<track>.meta.json` loop-point metadata next to an audio file. Keys this
/// build does not know are ignored when playing and kept when Studio or MCP save the loop.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioLoopMeta {
    /// The sidecar's version ([`AUDIO_LOOP_META_VERSION`]); 0 when it records none. `u64`, so
    /// any whole-number version from a newer file reads and is refused in plain words.
    #[serde(default, skip_serializing_if = "unversioned")]
    pub version: u64,
    /// Optional loop start point in seconds.
    pub loop_start_secs: Option<f64>,
    /// Optional loop end point in seconds.
    pub loop_end_secs: Option<f64>,
    /// Optional exact sample-index loop start.
    pub loop_start_samples: Option<u64>,
    /// Optional exact sample-index loop end.
    pub loop_end_samples: Option<u64>,
    /// Optional default gain adjustment in decibels.
    pub volume_db: Option<f32>,
}

/// Parse a present loop sidecar for playback or export. Report the logical project
/// path even when a manifest maps the file to a different name.
pub fn parse_audio_loop_meta(sidecar: &str, bytes: &[u8]) -> Result<AudioLoopMeta, String> {
    serde_json::from_slice(bytes).map_err(|error| format!("{sidecar}: {error}"))
}

/// Sampling required by procedurally generated text atlas pages.
#[cfg(feature = "glyph-atlas")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlyphImageKind {
    Raster,
    Msdf,
}
/// Raw encoded audio asset plus optional sidecar loop metadata.
#[derive(Debug, Clone)]
pub struct AudioAsset {
    /// Logical asset path.
    pub path: String,
    /// Detected codec (`OggVorbis` or `Wav`).
    pub format: AudioFormat,
    /// Raw file bytes.
    pub bytes: Vec<u8>,
    /// Optional loop-point metadata loaded from `<path>.meta.json`.
    pub loop_meta: Option<AudioLoopMeta>,
}
impl Asset for AudioAsset {}

/// Convenience handle aliases matching `engine-seams-v1` seam `(e)`.
pub type ImageHandle = Handle<ImageAsset>;
/// Handle to a `1 byte/px` `R8` `IndexedImageAsset` (ADR-0003 §2).
pub type IndexedImageHandle = Handle<IndexedImageAsset>;
/// Handle to a `PaletteAsset`.
pub type PaletteHandle = Handle<PaletteAsset>;
/// Handle to an `AtlasAsset`.
pub type AtlasHandle = Handle<AtlasAsset>;
/// Handle to an `AnimationSetAsset`.
pub type AnimationSetHandle = Handle<AnimationSetAsset>;
/// Handle to a `TilemapAsset`.
pub type TilemapHandle = Handle<TilemapAsset>;
/// Handle to a `FontAsset`.
pub type FontHandle = Handle<FontAsset>;
/// Handle to an `AudioAsset`.
pub type AudioHandle = Handle<AudioAsset>;

// ---------------- Manifest & Per-Area Bundles ----------------

/// Raw content of an explicitly enrolled project file.
pub struct EnrolledBytes(pub Vec<u8>);
impl Asset for EnrolledBytes {}

/// Maps logical asset paths and per-area bundle names to cache-busted URLs (`zone.a1b2c3d4.png`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AssetManifest {
    /// Logical path -> cache-busted relative URL or filename.
    pub files: HashMap<String, String>,
    /// Area/zone bundle ID -> list of logical asset paths preloaded together.
    pub bundles: HashMap<String, Vec<String>>,
}

impl AssetManifest {
    /// Resolves `logical_path` to its cache-busted path if mapped, otherwise returns `logical_path`.
    pub fn resolve<'a>(&'a self, logical_path: &'a str) -> &'a str {
        self.files
            .get(logical_path)
            .map(String::as_str)
            .unwrap_or(logical_path)
    }

    /// Returns the list of logical asset paths belonging to `bundle_name`.
    pub fn bundle_paths(&self, bundle_name: &str) -> Option<&[String]> {
        self.bundles.get(bundle_name).map(Vec::as_slice)
    }
}

// ---------------- AssetServer Storage & Async Queue ----------------

struct TypedStorage<T: Asset> {
    items: HashMap<u64, T>,
    revisions: HashMap<u64, u64>,
    handles: HashMap<u64, Handle<T>>,
    states: HashMap<u64, AssetLoadState>,
    by_path: HashMap<String, AssetId<T>>,
    retire: HashSet<u64>,
    #[cfg(feature = "glyph-atlas")]
    glyph_kinds: HashMap<u64, GlyphImageKind>,
    pending_events: Vec<AssetEvent<T>>,
}

impl<T: Asset> Default for TypedStorage<T> {
    fn default() -> Self {
        Self {
            items: HashMap::new(),
            revisions: HashMap::new(),
            handles: HashMap::new(),
            states: HashMap::new(),
            by_path: HashMap::new(),
            retire: HashSet::new(),
            #[cfg(feature = "glyph-atlas")]
            glyph_kinds: HashMap::new(),
            pending_events: Vec::new(),
        }
    }
}

impl<T: Asset> TypedStorage<T> {
    fn remove(&mut self, id: AssetId<T>) -> bool {
        if self.handles.remove(&id.raw).is_none() {
            return false;
        }
        #[cfg(feature = "glyph-atlas")]
        self.glyph_kinds.remove(&id.raw);
        self.items.remove(&id.raw);
        self.revisions.remove(&id.raw);
        self.states.remove(&id.raw);
        self.by_path.retain(|_, cached| *cached != id);
        self.retire.remove(&id.raw);
        self.pending_events.push(AssetEvent::Unloaded(id));
        true
    }
}

trait ErasedStorage: Send + Sync {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn flush_events(&mut self, resources: &mut Resources);
    fn collect_unused(&mut self, removed: &mut Vec<u64>);
}

impl<T: Asset> ErasedStorage for TypedStorage<T> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn collect_unused(&mut self, removed: &mut Vec<u64>) {
        let start = removed.len();
        for &raw in &self.retire {
            if self
                .handles
                .get(&raw)
                .is_some_and(|h| h.strong_count() == 1)
            {
                removed.push(raw);
            }
        }
        for &raw in &removed[start..] {
            self.remove(AssetId {
                raw,
                _marker: PhantomData,
            });
        }
    }

    fn flush_events(&mut self, resources: &mut Resources) {
        for ev in self.pending_events.drain(..) {
            resources.send_event(ev);
        }
    }
}

type CompletedFetch = Box<dyn FnOnce(&mut AssetServer) + Send>;

#[cfg(not(target_family = "wasm"))]
type ReloadFn = Box<dyn FnMut(&Path, Option<&Path>) -> Option<CompletedFetch> + Send + Sync>;

#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    modified: SystemTime,
    len: u64,
}

#[cfg(not(target_family = "wasm"))]
fn file_stamps(path: &Path, sidecar: Option<&Path>) -> [Option<FileStamp>; 2] {
    let stamp = |p: &Path| {
        let meta = std::fs::metadata(p).ok()?;
        Some(FileStamp {
            modified: meta.modified().ok()?,
            len: meta.len(),
        })
    };
    [stamp(path), sidecar.and_then(stamp)]
}

/// A file changed this recently may change again within its timestamp's resolution (coarse on
/// Windows, FAT and some network shares) without its size changing, so a modification time and
/// length read then cannot prove the file unchanged later. Hot reload checks such a file's
/// content once after this long; Studio's project checks wait as long before trusting a stamp.
pub const HOT_RELOAD_SETTLE: std::time::Duration = std::time::Duration::from_secs(2);

/// A stamp observed before its files settled: when they will have, and their content then.
#[cfg(not(target_family = "wasm"))]
struct Recheck {
    due: SystemTime,
    content: u64,
}

/// In-memory hash of the primary file and sidecar, streamed through a fixed buffer so a large
/// file costs one read and no allocation of its size. Never stored or sent.
#[cfg(not(target_family = "wasm"))]
fn content_hash(path: &Path, sidecar: Option<&Path>) -> u64 {
    use std::hash::Hasher;
    use std::io::Read;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for file in [Some(path), sidecar].into_iter().flatten() {
        match std::fs::File::open(file) {
            Ok(mut f) => {
                hasher.write_u8(1);
                let mut buf = [0u8; 64 * 1024];
                loop {
                    match f.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => hasher.write(&buf[..n]),
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(_) => {
                            hasher.write_u8(2);
                            break;
                        }
                    }
                }
            }
            Err(_) => hasher.write_u8(0),
        }
    }
    hasher.finish()
}

/// For stamps observed at `now`: `None` once every file is [`HOT_RELOAD_SETTLE`] old, else the
/// content to compare when they are. Called before the files are read for loading, so a save
/// between the two reads is caught by the later check.
#[cfg(not(target_family = "wasm"))]
fn recheck_for(
    stamps: &[Option<FileStamp>; 2],
    path: &Path,
    sidecar: Option<&Path>,
    now: SystemTime,
) -> Option<Recheck> {
    let due = stamps
        .iter()
        .flatten()
        .map(|s| s.modified + HOT_RELOAD_SETTLE)
        .max()?;
    (due > now).then(|| Recheck {
        due,
        content: content_hash(path, sidecar),
    })
}

#[cfg(not(target_family = "wasm"))]
struct WatchedFile {
    asset_id: u64,
    disk_path: PathBuf,
    sidecar: Option<PathBuf>,
    observed: [Option<FileStamp>; 2],
    /// Set while `observed` is too recent to prove the files unchanged.
    recheck: Option<Recheck>,
    reload: ReloadFn,
}

/// Cross-platform asset manager supporting procedural insertion, async web `fetch` / native disk loading,
/// per-area `AssetManifest` resolution, reference-counted handles, and desktop hot-reload.
pub struct AssetServer {
    base_dir: String,
    manifest: AssetManifest,
    next_id: AtomicU64,
    storages: HashMap<TypeId, Box<dyn ErasedStorage>>,
    completed_queue: Arc<Mutex<Vec<CompletedFetch>>>,
    #[cfg(not(target_family = "wasm"))]
    watched_files: Vec<WatchedFile>,
}

impl Default for AssetServer {
    fn default() -> Self {
        Self::new("assets")
    }
}

impl std::fmt::Debug for AssetServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("AssetServer");
        s.field("base_dir", &self.base_dir)
            .field("next_id", &self.next_id.load(Ordering::Relaxed))
            .field("asset_types_count", &self.storages.len());
        #[cfg(not(target_family = "wasm"))]
        s.field("watched_files_count", &self.watched_files.len());
        s.finish()
    }
}

impl AssetServer {
    /// Creates an `AssetServer` rooted at `base_dir` (filesystem directory on desktop, URL prefix on web).
    pub fn new(base_dir: impl Into<String>) -> Self {
        Self {
            base_dir: base_dir.into(),
            manifest: AssetManifest::default(),
            next_id: AtomicU64::new(1),
            storages: HashMap::new(),
            completed_queue: Arc::new(Mutex::new(Vec::new())),
            #[cfg(not(target_family = "wasm"))]
            watched_files: Vec::new(),
        }
    }

    /// Replaces the active `AssetManifest` (used for cache-busting and per-area bundle preloading).
    pub fn set_manifest(&mut self, manifest: AssetManifest) {
        self.manifest = manifest;
    }

    /// Active `AssetManifest`.
    pub fn manifest(&self) -> &AssetManifest {
        &self.manifest
    }

    /// Allocate a unique texture identity for a renderer-owned GPU image. The renderer
    /// stores and releases the texture; it has no CPU image payload or load events.
    pub fn gpu_image_handle(&self) -> Handle<ImageAsset> {
        Handle::new(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    /// Inserts a constructed asset and immediately queues `AssetEvent::Loaded`.
    pub fn insert<T: Asset>(&mut self, asset: T) -> Handle<T> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let handle = Handle::new(id);
        let store = self.storage_mut::<T>();
        store.items.insert(id, asset);
        store.revisions.insert(id, 1);
        store.handles.insert(id, handle.clone());
        store.states.insert(id, AssetLoadState::Loaded);
        store
            .pending_events
            .push(AssetEvent::Loaded(handle.clone()));
        handle
    }

    #[cfg(feature = "glyph-atlas")]
    pub fn insert_glyph_page(
        &mut self,
        image: ImageAsset,
        kind: GlyphImageKind,
    ) -> Handle<ImageAsset> {
        let h = self.insert(image);
        self.storage_mut::<ImageAsset>()
            .glyph_kinds
            .insert(h.id().raw(), kind);
        self.release_when_unused(&h);
        h
    }
    #[cfg(feature = "glyph-atlas")]
    pub fn glyph_page_kind(&self, image: &Handle<ImageAsset>) -> Option<GlyphImageKind> {
        self.storage::<ImageAsset>()?
            .glyph_kinds
            .get(&image.id().raw())
            .copied()
    }
    /// Borrows a loaded asset `T` by handle.
    pub fn get<T: Asset>(&self, handle: &Handle<T>) -> Option<&T> {
        self.storage::<T>()?.items.get(&handle.id.raw)
    }

    /// Borrows a loaded asset `T` mutably and emits `AssetEvent::Modified`.
    pub fn get_mut<T: Asset>(&mut self, handle: &Handle<T>) -> Option<&mut T> {
        let store = self.storage_mut::<T>();
        if let Some(revision) = store.revisions.get_mut(&handle.id.raw) {
            *revision += 1;
            store
                .pending_events
                .push(AssetEvent::Modified(handle.clone()));
        }
        store.items.get_mut(&handle.id.raw)
    }

    /// Changes whenever a new value is published or mutably borrowed. Failed reloads
    /// leave the last good value and its revision intact.
    pub fn revision<T: Asset>(&self, handle: &Handle<T>) -> Option<u64> {
        self.storage::<T>()?.revisions.get(&handle.id.raw).copied()
    }

    /// Queries the current `AssetLoadState` for `handle`.
    pub fn state<T: Asset>(&self, handle: &Handle<T>) -> AssetLoadState {
        self.storage::<T>()
            .and_then(|s| s.states.get(&handle.id.raw).cloned())
            .unwrap_or(AssetLoadState::NotFound)
    }

    /// Unloads an asset explicitly and queues `AssetEvent::Unloaded`.
    pub fn unload<T: Asset>(&mut self, id: AssetId<T>) -> bool {
        let removed = self.storage_mut::<T>().remove(id);
        #[cfg(not(target_family = "wasm"))]
        if removed {
            self.watched_files.retain(|watch| watch.asset_id != id.raw);
        }
        removed
    }

    /// Allows an explicit retry to request a fresh handle for a failed path. Existing users
    /// retain the failed handle, including its last good value after a malformed hot reload.
    pub fn retry_failed_on_next_load<T: Asset>(&mut self, handle: &Handle<T>) {
        let store = self.storage_mut::<T>();
        if matches!(
            store.states.get(&handle.id.raw),
            Some(AssetLoadState::Failed(_))
        ) {
            store.by_path.retain(|_, cached| *cached != handle.id);
            store.retire.insert(handle.id.raw);
        }
    }

    /// Marks a bundle asset for eviction when its last consumer releases it. Handles held
    /// by other areas, ECS components, pending events and the game keep it usable. The
    /// server collects marked assets during a subsequent pump, including pending loads.
    pub fn release_when_unused<T: Asset>(&mut self, handle: &Handle<T>) {
        let store = self.storage_mut::<T>();
        if store.handles.contains_key(&handle.id.raw) {
            store.retire.insert(handle.id.raw);
        }
    }

    /// Loads a PNG `ImageAsset` asynchronously (web `fetch` or desktop disk + hot-reload).
    pub fn load_image(&mut self, logical_path: &str) -> ImageHandle {
        #[cfg(not(target_family = "wasm"))]
        {
            self.load_with_decoder(logical_path, None, |bytes, _meta, _path| {
                ImageAsset::from_png_bytes(&bytes).map_err(|e| e.to_string())
            })
        }
        #[cfg(target_family = "wasm")]
        {
            let (handle, url) = match self.reserve_path(logical_path) {
                Ok(new) => new,
                Err(existing) => return existing,
            };
            let id = handle.id();
            let queue = Arc::clone(&self.completed_queue);
            wasm_bindgen_futures::spawn_local(async move {
                let result = browser_png::load(&url).await;
                queue.lock().unwrap().push(Box::new(move |server| {
                    server.finish_decoded(id, false, || result);
                }));
            });
            handle
        }
    }

    /// Loads a PNG-8 `IndexedImageAsset` (`R8` raw palette indices without RGBA expansion).
    pub fn load_indexed_image(&mut self, logical_path: &str) -> IndexedImageHandle {
        self.load_with_decoder(logical_path, None, |bytes, _meta, _path| {
            IndexedImageAsset::from_png_bytes(&bytes).map_err(|e| e.to_string())
        })
    }

    /// Loads a PNG `PaletteAsset` strip asynchronously.
    pub fn load_palette(&mut self, logical_path: &str) -> PaletteHandle {
        self.load_with_decoder(logical_path, None, |bytes, _meta, _path| {
            PaletteAsset::from_png_bytes(&bytes).map_err(|e| e.to_string())
        })
    }

    /// Loads an Aseprite JSON `AnimationSetAsset`.
    pub fn load_animation_set(&mut self, logical_path: &str) -> AnimationSetHandle {
        self.load_with_decoder(logical_path, None, |bytes, _meta, path| {
            let json = String::from_utf8(bytes).map_err(|e| e.to_string())?;
            Ok(AnimationSetAsset {
                path: path.to_owned(),
                json,
            })
        })
    }

    /// Loads an LDtk `.ldtk` `TilemapAsset`.
    pub fn load_tilemap(&mut self, logical_path: &str) -> TilemapHandle {
        self.load_with_decoder(logical_path, None, |bytes, _meta, path| {
            let ldtk_json = String::from_utf8(bytes).map_err(|e| e.to_string())?;
            let base_dir = parent_dir_str(path);
            Ok(TilemapAsset {
                path: path.to_owned(),
                base_dir,
                ldtk_json,
            })
        })
    }

    /// Loads an AngelCode BMFont `.fnt` `FontAsset`.
    pub fn load_font(&mut self, logical_path: &str) -> FontHandle {
        self.load_with_decoder(logical_path, None, |bytes, _meta, path| {
            let fnt_text = String::from_utf8(bytes).map_err(|e| e.to_string())?;
            let base_dir = parent_dir_str(path);
            Ok(FontAsset {
                path: path.to_owned(),
                base_dir,
                fnt_text,
            })
        })
    }

    /// Loads an OGG Vorbis or WAV `AudioAsset`, automatically checking `<logical_path>.meta.json` for loop points.
    /// A missing sidecar leaves `loop_meta` empty. Malformed metadata fails the load
    /// and preserves any previously loaded audio and its revision.
    pub fn load_audio(&mut self, logical_path: &str) -> AudioHandle {
        let sidecar = format!("{logical_path}.meta.json");
        self.load_with_decoder(logical_path, Some(&sidecar), |bytes, meta_bytes, path| {
            let format = if path.to_ascii_lowercase().ends_with(".wav") {
                AudioFormat::Wav
            } else {
                AudioFormat::OggVorbis
            };
            let loop_meta = meta_bytes
                .as_deref()
                .map(|meta| parse_audio_loop_meta(&format!("{path}.meta.json"), meta))
                .transpose()?;
            Ok(AudioAsset {
                path: path.to_owned(),
                format,
                bytes,
                loop_meta,
            })
        })
    }

    /// Generic custom loader hook so downstream crates (`engine_render`, `engine_ui`, etc.) can load custom `Asset` types.
    pub fn load_with_decoder<T, F>(
        &mut self,
        logical_path: &str,
        optional_sidecar: Option<&str>,
        decoder: F,
    ) -> Handle<T>
    where
        T: Asset,
        F: Fn(Vec<u8>, Option<Vec<u8>>, &str) -> Result<T, String> + Send + Sync + 'static,
    {
        self.load_decoder(logical_path, optional_sidecar, None, false, decoder)
    }

    /// Streams or reads at most the given primary/sidecar byte limits before invoking the
    /// decoder. A missing optional sidecar selects defaults; an unreadable or oversized one
    /// fails the reload and preserves the last good asset.
    pub fn load_with_bounded_decoder<T, F>(
        &mut self,
        logical_path: &str,
        optional_sidecar: Option<&str>,
        limits: [usize; 2],
        decoder: F,
    ) -> Handle<T>
    where
        T: Asset,
        F: Fn(Vec<u8>, Option<Vec<u8>>, &str) -> Result<T, String> + Send + Sync + 'static,
    {
        self.load_decoder(logical_path, optional_sidecar, Some(limits), false, decoder)
    }

    /// Read an explicitly enrolled dependency under a byte limit. The manifest selects
    /// the physical project-relative file, and desktop paths are checked against the
    /// project root on the first read and every reload.
    pub fn load_enrolled_bytes(
        &mut self,
        logical_path: &str,
        limit: usize,
    ) -> Result<Handle<EnrolledBytes>, String> {
        let path = self.manifest.files.get(logical_path).ok_or_else(|| {
            format!("asset {logical_path:?} is not enrolled in the project manifest")
        })?;
        for name in [logical_path, path] {
            if name.split('/').any(|part| matches!(part, "" | "." | ".."))
                || name.contains(['\\', ':', '?', '#', '%'])
                || name.chars().any(char::is_control)
            {
                return Err("enrolled asset must be a project-relative path".into());
            }
        }
        Ok(
            self.load_decoder(logical_path, None, Some([limit, 0]), true, |bytes, _, _| {
                Ok(EnrolledBytes(bytes))
            }),
        )
    }
    fn load_decoder<T, F>(
        &mut self,
        logical_path: &str,
        optional_sidecar: Option<&str>,
        limits: Option<[usize; 2]>,
        confined: bool,
        decoder: F,
    ) -> Handle<T>
    where
        T: Asset,
        F: Fn(Vec<u8>, Option<Vec<u8>>, &str) -> Result<T, String> + Send + Sync + 'static,
    {
        let (handle, full_url_or_path) = match self.reserve_path(logical_path) {
            Ok(new) => new,
            Err(existing) => return existing,
        };
        let sidecar_full =
            optional_sidecar.map(|s| join_base(&self.base_dir, self.manifest.resolve(s)));
        let decoder = Arc::new(decoder);
        let logical_owned = logical_path.to_owned();

        #[cfg(not(target_family = "wasm"))]
        {
            let disk_path = PathBuf::from(&full_url_or_path);
            let sidecar_path = sidecar_full.as_ref().map(PathBuf::from);
            let observed = file_stamps(&disk_path, sidecar_path.as_deref());
            let recheck = recheck_for(
                &observed,
                &disk_path,
                sidecar_path.as_deref(),
                SystemTime::now(),
            );
            let root = confined.then(|| {
                PathBuf::from(if self.base_dir.is_empty() {
                    "."
                } else {
                    &self.base_dir
                })
            });
            let initial_res =
                bounded::disk_pair(&disk_path, sidecar_path.as_deref(), limits, root.as_deref());

            let handle_init = handle.id();
            let decoder_init = Arc::clone(&decoder);
            let path_init = logical_owned.clone();
            self.completed_queue
                .lock()
                .unwrap()
                .push(Box::new(move |server| {
                    server.finish_decoded(handle_init, false, || {
                        initial_res.and_then(|(b, m)| decoder_init(b, m, &path_init))
                    });
                }));

            let handle_watch = handle.id();
            let decoder_watch = Arc::clone(&decoder);
            let path_watch = logical_owned;
            self.watched_files.push(WatchedFile {
                asset_id: handle.id().raw,
                disk_path,
                sidecar: sidecar_path,
                observed,
                recheck,
                reload: Box::new(move |p: &Path, sidecar: Option<&Path>| {
                    let result = bounded::disk_pair(p, sidecar, limits, root.as_deref());
                    let h = handle_watch;
                    let dec = Arc::clone(&decoder_watch);
                    let pw = path_watch.clone();
                    Some(Box::new(move |server| {
                        server.finish_decoded(h, true, || {
                            result.and_then(|(bytes, meta)| dec(bytes, meta, &pw))
                        });
                    }))
                }),
            });
        }

        #[cfg(target_family = "wasm")]
        {
            let _ = confined; // Both logical and manifest URL paths were checked before reservation.
            let queue = Arc::clone(&self.completed_queue);
            let handle_web = handle.id();
            wasm_bindgen_futures::spawn_local(async move {
                let full_res =
                    bounded::pair(&full_url_or_path, sidecar_full.as_deref(), limits).await;
                queue.lock().unwrap().push(Box::new(move |server| {
                    server.finish_decoded(handle_web, false, || {
                        full_res.and_then(|(b, m)| decoder(b, m, &logical_owned))
                    });
                }));
            });
        }

        handle
    }

    /// Reserve a new id and resolved URL, or reuse the pending/resident handle at this path.
    fn reserve_path<T: Asset>(
        &mut self,
        logical_path: &str,
    ) -> Result<(Handle<T>, String), Handle<T>> {
        if let Some(existing) = self
            .storage::<T>()
            .and_then(|s| s.handles.get(&s.by_path.get(logical_path)?.raw).cloned())
        {
            return Err(existing);
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let handle = Handle::new(id);
        let full_url_or_path = join_base(&self.base_dir, self.manifest.resolve(logical_path));

        {
            let store = self.storage_mut::<T>();
            store.handles.insert(id, handle.clone());
            store.states.insert(id, AssetLoadState::Loading);
            store.by_path.insert(logical_path.to_owned(), handle.id());
        }

        Ok((handle, full_url_or_path))
    }

    fn finish_decoded<T: Asset>(
        &mut self,
        id: AssetId<T>,
        is_reload: bool,
        decode: impl FnOnce() -> Result<T, String>,
    ) {
        let store = self.storage_mut::<T>();
        let Some(handle) = store.handles.get(&id.raw).cloned() else {
            return;
        };
        match decode() {
            Ok(asset) => {
                store.items.insert(handle.id.raw, asset);
                *store.revisions.entry(handle.id.raw).or_default() += 1;
                store.states.insert(handle.id.raw, AssetLoadState::Loaded);
                let ev = if is_reload {
                    AssetEvent::Modified(handle.clone())
                } else {
                    AssetEvent::Loaded(handle.clone())
                };
                store.pending_events.push(ev);
            }
            Err(error) => {
                log::warn!("Asset load failed for {:?}: {}", handle, error);
                store
                    .states
                    .insert(handle.id.raw, AssetLoadState::Failed(error.clone()));
                store.pending_events.push(AssetEvent::Failed {
                    handle: handle.clone(),
                    error,
                });
            }
        }
    }

    /// Processes completed async fetches, desktop hot-reload file changes, and flushes `AssetEvent<T>`s.
    pub fn pump(&mut self, resources: &mut Resources) {
        let mut removed = Vec::new();
        for storage in self.storages.values_mut() {
            storage.collect_unused(&mut removed);
        }
        #[cfg(not(target_family = "wasm"))]
        if !removed.is_empty() {
            removed.sort_unstable();
            self.watched_files
                .retain(|watch| removed.binary_search(&watch.asset_id).is_err());
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let mut reloads = Vec::new();
            let now = SystemTime::now();
            for wf in &mut self.watched_files {
                let stamp = file_stamps(&wf.disk_path, wf.sidecar.as_deref());
                if stamp == wf.observed {
                    // Unchanged stamps prove nothing until the files settle; then compare the
                    // content once, to catch a same-length save inside the observed tick.
                    let Some(recheck) = &wf.recheck else { continue };
                    if now < recheck.due {
                        continue;
                    }
                    if content_hash(&wf.disk_path, wf.sidecar.as_deref()) == recheck.content {
                        wf.recheck = None;
                        continue;
                    }
                }
                if stamp[0].is_none() {
                    // Keep a resident asset while its primary file is being replaced.
                    wf.observed = stamp;
                    wf.recheck = None;
                    continue;
                }
                let recheck = recheck_for(&stamp, &wf.disk_path, wf.sidecar.as_deref(), now);
                if let Some(done) = (wf.reload)(&wf.disk_path, wf.sidecar.as_deref()) {
                    wf.observed = stamp;
                    wf.recheck = recheck;
                    reloads.push(done);
                }
            }
            if !reloads.is_empty() {
                self.completed_queue.lock().unwrap().extend(reloads);
            }
        }

        let completed: Vec<CompletedFetch> =
            self.completed_queue.lock().unwrap().drain(..).collect();
        for job in completed {
            job(self);
        }

        for storage in self.storages.values_mut() {
            storage.flush_events(resources);
        }
    }

    fn storage<T: Asset>(&self) -> Option<&TypedStorage<T>> {
        self.storages
            .get(&TypeId::of::<T>())
            .and_then(|b| b.as_any().downcast_ref::<TypedStorage<T>>())
    }

    fn storage_mut<T: Asset>(&mut self) -> &mut TypedStorage<T> {
        self.storages
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(TypedStorage::<T>::default()))
            .as_any_mut()
            .downcast_mut::<TypedStorage<T>>()
            .expect("TypedStorage downcast mismatch")
    }
}

/// Joins a file reference to its logical asset directory, resolving dot segments before
/// manifest lookup so a hashed atlas is shared by scenes in neighbouring folders.
pub fn relative_asset_path(dir: &str, reference: &str) -> String {
    if reference.contains("://") || reference.starts_with('/') {
        return reference.to_owned();
    }
    let mut parts = Vec::new();
    for s in dir.split('/').chain(reference.split('/')) {
        match s {
            "" | "." => {}
            ".." if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            _ => parts.push(s),
        }
    }
    let joined = parts.join("/");
    if dir.starts_with('/') {
        format!("/{joined}")
    } else {
        joined
    }
}

fn parent_dir_str(path: &str) -> String {
    match path.rfind(['/', '\\']) {
        Some(idx) => path[..idx].to_owned(),
        None => String::new(),
    }
}

fn join_base(base: &str, rel: &str) -> String {
    let b = base.trim_end_matches(['/', '\\']);
    let r = rel.trim_start_matches(['/', '\\']);
    if b.is_empty() {
        r.to_owned()
    } else {
        format!("{b}/{r}")
    }
}

#[cfg(target_family = "wasm")]
async fn fetch_bytes_web(url: &str) -> Result<Vec<u8>, String> {
    Ok(fetch_web_array(url).await?.to_vec())
}

#[cfg(target_family = "wasm")]
async fn fetch_web_array(url: &str) -> Result<js_sys::Uint8Array, String> {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;

    let window = web_sys::window().ok_or_else(|| "no window".to_owned())?;
    let resp_val = JsFuture::from(window.fetch_with_str(url))
        .await
        .map_err(|e| format!("{e:?}"))?;
    let resp: web_sys::Response = resp_val.dyn_into().map_err(|e| format!("{e:?}"))?;
    if !resp.ok() {
        return Err(format!("HTTP {} for {}", resp.status(), url));
    }
    let buf_promise = resp.array_buffer().map_err(|e| format!("{e:?}"))?;
    let buf_val = JsFuture::from(buf_promise)
        .await
        .map_err(|e| format!("{e:?}"))?;
    Ok(js_sys::Uint8Array::new(&buf_val))
}

/// Plugin registering `AssetServer` and pumping async completions + hot-reload every `PreUpdate`.
#[derive(Debug, Clone)]
pub struct AssetPlugin {
    /// Root asset directory / URL prefix.
    pub base_dir: String,
}

impl Default for AssetPlugin {
    fn default() -> Self {
        Self {
            base_dir: "assets".to_owned(),
        }
    }
}

impl Plugin for AssetPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(AssetServer::new(self.base_dir.clone()));
        app.add_event::<AssetEvent<ImageAsset>>();
        app.add_event::<AssetEvent<IndexedImageAsset>>();
        app.add_event::<AssetEvent<PaletteAsset>>();
        app.add_event::<AssetEvent<EnrolledBytes>>();
        app.add_event::<AssetEvent<AtlasAsset>>();
        app.add_event::<AssetEvent<AnimationSetAsset>>();
        app.add_event::<AssetEvent<TilemapAsset>>();
        app.add_event::<AssetEvent<FontAsset>>();
        app.add_event::<AssetEvent<AudioAsset>>();

        app.add_system(Stage::PreUpdate, |_world, resources| {
            if let Some(mut server) = resources.remove::<AssetServer>() {
                server.pump(resources);
                resources.insert(server);
            }
        });
    }
}

/// Maximum byte length of any single ancillary PNG chunk (`eXIf`, `iCCP`, text, etc.: `64 KiB`).
///
/// Enforced pre-decode by [`validate_png_chunk_framing`] so `png::Decoder` never streams or
/// CRC-checks multi-megabyte skipped metadata payloads (`ADR-0010` §3.2).
pub const MAX_PNG_ANCILLARY_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum number of ancillary PNG chunks permitted in a single PNG container (`64`).
pub const MAX_PNG_ANCILLARY_CHUNKS: usize = 64;

/// Maximum total PNG chunks (`IHDR` + `PLTE` + `IDAT`s + ancillary + `IEND`: `8,256`), sized to
/// admit a maximum-budget `4096×4096` uncompressible `RGBA8` PNG chunked at `libpng`'s `8 KiB`
/// default (`8,192` `IDAT` chunks) while rejecting chunk-spam containers in microseconds.
pub const MAX_PNG_TOTAL_CHUNKS: usize = 8_256;

/// Pre-validated PNG container framing metadata returned by [`validate_png_chunk_framing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PngFramingInfo {
    /// Non-zero `IHDR` image width in pixels.
    pub width: u32,
    /// Non-zero `IHDR` image height in pixels.
    pub height: u32,
    /// Total chunk count including `IHDR` and `IEND`.
    pub total_chunks: usize,
    /// Ancillary chunk count (`(chunk_type[0] & 0x20) != 0`).
    pub ancillary_chunks: usize,
    /// `IDAT` chunk count (`>= 1`).
    pub idat_chunks: usize,
    /// Sum of `IDAT` payload bytes (`>= 1`).
    pub total_idat_bytes: usize,
}

/// Walks the 8-byte PNG signature and `(u32 len, [u8; 4] type, len data, u32 crc)` chunk framing
/// in `O(chunks)` **before** `png::Decoder` runs (`ADR-0010` §3.2):
///
/// - Verifies chunk 0 is a 13-byte non-zero-dimension `IHDR` and the final chunk is a 0-byte `IEND`
///   at exact EOF (zero truncation and zero trailing bytes).
/// - Rejects unknown critical chunks (`(type[0] & 0x20) == 0` outside `IHDR`/`PLTE`/`IDAT`/`IEND`),
///   ancillary chunks exceeding [`MAX_PNG_ANCILLARY_CHUNK_BYTES`] (`64 KiB`), ancillary counts
///   exceeding [`MAX_PNG_ANCILLARY_CHUNKS`] (`64`), total chunks exceeding [`MAX_PNG_TOTAL_CHUNKS`]
///   (`8,256`), empty/non-contiguous `IDAT` chunks, and degenerate micro-chunk `IDAT` spam.
pub fn validate_png_chunk_framing(bytes: &[u8]) -> Result<PngFramingInfo, AssetDecodeError> {
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if bytes.len() < 33 || bytes[0..8] != PNG_SIG {
        return Err(AssetDecodeError::Png(
            "invalid or truncated PNG signature".into(),
        ));
    }

    let mut pos: usize = 8;
    let mut total_chunks: usize = 0;
    let mut ancillary_chunks: usize = 0;
    let mut idat_chunks: usize = 0;
    let mut total_idat_bytes: usize = 0;
    let mut width: u32 = 0;
    let mut height: u32 = 0;
    let mut saw_plte = false;
    let mut saw_idat = false;
    let mut after_idat = false;
    let mut saw_iend = false;

    while pos < bytes.len() {
        total_chunks = total_chunks.saturating_add(1);
        if total_chunks > MAX_PNG_TOTAL_CHUNKS {
            return Err(AssetDecodeError::Png(format!(
                "PNG chunk count {total_chunks} exceeds maximum {MAX_PNG_TOTAL_CHUNKS}"
            )));
        }
        let header_end = pos
            .checked_add(8)
            .ok_or_else(|| AssetDecodeError::Png("PNG chunk header offset overflow".into()))?;
        if header_end > bytes.len() {
            return Err(AssetDecodeError::Png("truncated PNG chunk header".into()));
        }
        let len_u32 =
            u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        let len = usize::try_from(len_u32)
            .map_err(|_| AssetDecodeError::Png("PNG chunk length overflows usize".into()))?;
        let chunk_type: [u8; 4] = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        if !chunk_type.iter().all(u8::is_ascii_alphabetic) {
            return Err(AssetDecodeError::Png(
                "invalid non-ASCII PNG chunk type".into(),
            ));
        }
        let data_end = header_end
            .checked_add(len)
            .ok_or_else(|| AssetDecodeError::Png("PNG chunk payload length overflow".into()))?;
        let chunk_end = data_end
            .checked_add(4)
            .ok_or_else(|| AssetDecodeError::Png("PNG chunk CRC offset overflow".into()))?;
        if chunk_end > bytes.len() {
            return Err(AssetDecodeError::Png(
                "truncated PNG chunk payload or CRC".into(),
            ));
        }

        if total_chunks == 1 {
            if &chunk_type != b"IHDR" || len != 13 {
                return Err(AssetDecodeError::Png(
                    "missing or invalid 13-byte PNG IHDR chunk".into(),
                ));
            }
            width = u32::from_be_bytes([
                bytes[header_end],
                bytes[header_end + 1],
                bytes[header_end + 2],
                bytes[header_end + 3],
            ]);
            height = u32::from_be_bytes([
                bytes[header_end + 4],
                bytes[header_end + 5],
                bytes[header_end + 6],
                bytes[header_end + 7],
            ]);
            if width == 0 || height == 0 {
                return Err(AssetDecodeError::Png(format!(
                    "zero-dimension PNG ({width}x{height})"
                )));
            }
        } else {
            match &chunk_type {
                b"IHDR" => {
                    return Err(AssetDecodeError::Png("duplicate PNG IHDR chunk".into()));
                }
                b"PLTE" => {
                    if saw_plte || saw_idat || len == 0 || len > 768 || !len.is_multiple_of(3) {
                        return Err(AssetDecodeError::Png(
                            "invalid or misplaced PNG PLTE chunk".into(),
                        ));
                    }
                    saw_plte = true;
                }
                b"IDAT" => {
                    if len == 0 {
                        return Err(AssetDecodeError::Png("empty PNG IDAT chunk".into()));
                    }
                    if after_idat {
                        return Err(AssetDecodeError::Png(
                            "non-contiguous PNG IDAT chunk".into(),
                        ));
                    }
                    saw_idat = true;
                    idat_chunks = idat_chunks.saturating_add(1);
                    total_idat_bytes = total_idat_bytes
                        .checked_add(len)
                        .ok_or_else(|| AssetDecodeError::Png("PNG IDAT size overflow".into()))?;
                }
                b"IEND" => {
                    if len != 0 {
                        return Err(AssetDecodeError::Png("non-empty PNG IEND chunk".into()));
                    }
                    if !saw_idat {
                        return Err(AssetDecodeError::Png(
                            "PNG IEND encountered before any IDAT chunk".into(),
                        ));
                    }
                    if chunk_end != bytes.len() {
                        return Err(AssetDecodeError::Png(
                            "trailing bytes after PNG IEND chunk".into(),
                        ));
                    }
                    saw_iend = true;
                    pos = chunk_end;
                    break;
                }
                _ => {
                    if saw_idat {
                        after_idat = true;
                    }
                    if (chunk_type[0] & 0x20) == 0 {
                        return Err(AssetDecodeError::Png(
                            "unknown critical PNG chunk rejected".into(),
                        ));
                    }
                    ancillary_chunks = ancillary_chunks.saturating_add(1);
                    if ancillary_chunks > MAX_PNG_ANCILLARY_CHUNKS {
                        return Err(AssetDecodeError::Png(format!(
                            "PNG ancillary chunk count {ancillary_chunks} exceeds maximum {MAX_PNG_ANCILLARY_CHUNKS}"
                        )));
                    }
                    if len > MAX_PNG_ANCILLARY_CHUNK_BYTES {
                        return Err(AssetDecodeError::Png(format!(
                            "PNG ancillary chunk length {len} exceeds maximum {MAX_PNG_ANCILLARY_CHUNK_BYTES}"
                        )));
                    }
                }
            }
        }
        pos = chunk_end;
    }

    if !saw_iend || pos != bytes.len() {
        return Err(AssetDecodeError::Png(
            "missing PNG IEND terminator chunk".into(),
        ));
    }
    let max_reasonable_idat_chunks = (total_idat_bytes / 1024).saturating_add(16);
    if idat_chunks > max_reasonable_idat_chunks {
        return Err(AssetDecodeError::Png(format!(
            "degenerate PNG IDAT fragmentation ({idat_chunks} chunks for {total_idat_bytes} bytes exceeds maximum {max_reasonable_idat_chunks})"
        )));
    }

    Ok(PngFramingInfo {
        width,
        height,
        total_chunks,
        ancillary_chunks,
        idat_chunks,
        total_idat_bytes,
    })
}

/// Pre-validates PNG chunk framing via [`validate_png_chunk_framing`] and bounds `png::Decoder`
/// auxiliary memory to `width * height * bytes_per_pixel + 64 KiB` while ignoring `iCCP`/text.
fn new_bounded_png_decoder(
    bytes: &[u8],
    bytes_per_pixel: u64,
) -> Result<png::Decoder<std::io::Cursor<&[u8]>>, AssetDecodeError> {
    let framing = validate_png_chunk_framing(bytes)?;
    let expected_bytes = u64::from(framing.width)
        .checked_mul(u64::from(framing.height))
        .and_then(|px| px.checked_mul(bytes_per_pixel))
        .and_then(|b| usize::try_from(b).ok())
        .ok_or_else(|| AssetDecodeError::Png("PNG output buffer size overflow".into()))?;
    let limits = png::Limits {
        bytes: expected_bytes.saturating_add(64 * 1024),
    };
    let mut decoder = png::Decoder::new_with_limits(std::io::Cursor::new(bytes), limits);
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_ignore_text_chunk(true);
    Ok(decoder)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_loop_metadata_reports_the_sidecar_and_parse_error() {
        let path = "music/theme.ogg.meta.json";
        let parse =
            |bytes: Option<&[u8]>| bytes.map(|b| parse_audio_loop_meta(path, b)).transpose();
        assert_eq!(parse(None), Ok(None));
        let valid = br#"{"version":99,"extra":true,"loop_start_samples":42}"#;
        let meta = parse(Some(valid)).unwrap().unwrap();
        assert_eq!((meta.version, meta.loop_start_samples), (99, Some(42)));
        for (input, problem) in [
            ("{", "EOF"),
            (r#"{"loop_start_samples":"bad"}"#, "invalid type"),
        ] {
            let error = parse(Some(input.as_bytes())).unwrap_err();
            assert!(error.starts_with(&format!("{path}: {problem}")), "{error}");
            assert!(error.contains("line 1 column"), "{error}");
        }
    }

    fn tiny_rgba_png() -> Vec<u8> {
        let mut png_bytes = Vec::new();
        let mut enc = png::Encoder::new(&mut png_bytes, 2, 2);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer
            .write_image_data(&[
                10, 20, 30, 255, 40, 50, 60, 128, 70, 80, 90, 255, 100, 110, 120, 64,
            ])
            .unwrap();
        drop(writer);
        png_bytes
    }

    fn splice_chunk_after_ihdr(base_png: &[u8], chunk_type: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let len_u32 = u32::try_from(payload.len()).unwrap();
        let mut out = Vec::with_capacity(base_png.len() + 12 + payload.len());
        out.extend_from_slice(&base_png[..33]);
        out.extend_from_slice(&len_u32.to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(payload);
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&base_png[33..]);
        out
    }

    #[test]
    fn procedural_image_insert_emits_loaded_event() {
        let mut res = Resources::new();
        let mut server = AssetServer::new("assets");
        let handle = server.insert(ImageAsset::solid(16, 16, [255, 64, 32, 255]));
        server.pump(&mut res);

        assert_eq!(server.state(&handle), AssetLoadState::Loaded);
        let img = server.get(&handle).unwrap();
        assert_eq!((img.width, img.height), (16, 16));
        assert_eq!(res.events::<AssetEvent<ImageAsset>>().unwrap().len(), 1);
        assert!(format!("{server:?}").contains("AssetServer"));
    }

    #[test]
    fn indexed_png8_preserves_raw_r8_palette_indices_without_rgba_expansion() {
        let mut png_bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut png_bytes, 4, 1);
            enc.set_color(png::ColorType::Indexed);
            enc.set_depth(png::BitDepth::Eight);
            // Palette with duplicate RGB entries at indices 1 and 3 — raw indices must still survive!
            enc.set_palette(&[0, 0, 0, 20, 40, 60, 200, 100, 50, 20, 40, 60]);
            enc.set_trns(&[0, 255, 255, 128]);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&[0, 1, 2, 3]).unwrap();
        }

        let indexed = IndexedImageAsset::from_png_bytes(&png_bytes).unwrap();
        assert_eq!((indexed.width, indexed.height), (4, 1));
        assert_eq!(indexed.indices_r8, vec![0, 1, 2, 3]);
        assert_eq!(indexed.embedded_palette.len(), 4);
        assert_eq!(indexed.embedded_palette[0], [0, 0, 0, 0]);
        assert_eq!(indexed.embedded_palette[3], [20, 40, 60, 128]);
    }

    #[test]
    fn png_framing_rejects_oversized_ancillary_unknown_chunks_spam_and_trailing_bytes() {
        let base = tiny_rgba_png();
        let ok_img = ImageAsset::from_png_bytes(&base).expect("valid RGBA8 PNG decodes");
        assert_eq!((ok_img.width, ok_img.height), (2, 2));
        assert_eq!(&ok_img.rgba8[0..4], &[10, 20, 30, 255]);

        // 1. Oversized ancillary (`iCCP`, `eXIf`, unknown `foOb`) > 64 KiB rejected pre-decode:
        let big_payload = vec![0u8; MAX_PNG_ANCILLARY_CHUNK_BYTES + 1];
        for tag in [b"iCCP", b"eXIf", b"foOb"] {
            let bad = splice_chunk_after_ihdr(&base, tag, &big_payload);
            assert!(ImageAsset::from_png_bytes(&bad).is_err());
            assert!(IndexedImageAsset::from_png_bytes(&bad).is_err());
        }

        // 2. Unknown critical chunk (`FOOB`, uppercase first byte) rejected even when 4 bytes:
        let bad_crit = splice_chunk_after_ihdr(&base, b"FOOB", &[1, 2, 3, 4]);
        assert!(ImageAsset::from_png_bytes(&bad_crit).is_err());

        // 3. Ancillary chunk spam (> 64 ancillary chunks) rejected pre-decode:
        let mut spam = Vec::with_capacity(base.len() + 80 * 16);
        spam.extend_from_slice(&base[..33]);
        for _ in 0..(MAX_PNG_ANCILLARY_CHUNKS + 1) {
            spam.extend_from_slice(&4u32.to_be_bytes());
            spam.extend_from_slice(b"foOb");
            spam.extend_from_slice(&[0, 0, 0, 0]);
            spam.extend_from_slice(&0u32.to_be_bytes());
        }
        spam.extend_from_slice(&base[33..]);
        assert!(ImageAsset::from_png_bytes(&spam).is_err());

        // 4. Micro-IDAT chunk spam (64 x 1-byte IDAT chunks) rejected pre-decode:
        let mut idat_spam = Vec::new();
        idat_spam.extend_from_slice(&base[..33]);
        for _ in 0..64 {
            idat_spam.extend_from_slice(&1u32.to_be_bytes());
            idat_spam.extend_from_slice(b"IDAT");
            idat_spam.push(0x78);
            idat_spam.extend_from_slice(&0u32.to_be_bytes());
        }
        idat_spam.extend_from_slice(&0u32.to_be_bytes());
        idat_spam.extend_from_slice(b"IEND");
        idat_spam.extend_from_slice(&0u32.to_be_bytes());
        assert!(validate_png_chunk_framing(&idat_spam).is_err());

        // 5. Missing IEND (truncated) and trailing garbage after IEND rejected:
        assert!(ImageAsset::from_png_bytes(&base[..base.len() - 4]).is_err());
        let mut trailing = base.clone();
        trailing.push(0);
        assert!(ImageAsset::from_png_bytes(&trailing).is_err());
    }
}

#[cfg(feature = "mesh3d")]
mod cache_scope;
#[cfg(feature = "mesh3d")]
pub use cache_scope::AssetCacheScope;
