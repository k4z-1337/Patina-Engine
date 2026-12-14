//! Native Aseprite documents. The decoded model retains the original pixel mode, palette
//! indices, hierarchy, cel links and frame metadata for runtime playback and editor reimport.
#![forbid(unsafe_code)]
use std::{collections::BTreeMap, fmt, sync::Arc};
mod composite;
mod decode;
#[cfg(feature = "import")]
pub mod import;
mod metadata;
#[cfg(feature = "import")]
pub mod upgrade;
pub use decode::decode;
pub use metadata::{Property, UserData};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);
impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PixelFormat {
    Rgba,
    Gray,
    Indexed,
}
impl PixelFormat {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba => 4,
            Self::Gray => 2,
            Self::Indexed => 1,
        }
    }
}
#[derive(Debug)]
pub struct SpriteFile {
    pub width: u16,
    pub height: u16,
    pub format: PixelFormat,
    pub flags: u32,
    pub transparent_index: u8,
    pub pixel_ratio: [u8; 2],
    pub grid_origin: [i16; 2],
    pub grid_size: [u16; 2],
    pub frames: Vec<Frame>,
    pub layers: Vec<Layer>,
    pub tags: Vec<Tag>,
    pub slices: Vec<Slice>,
    pub tilesets: Vec<Tileset>,
    pub externals: BTreeMap<u32, ExternalFile>,
    pub user: UserData,
    pub color_profile: Option<ColorProfile>,
}
#[derive(Debug)]
pub struct Frame {
    pub duration_ms: u16,
    pub cels: BTreeMap<u16, Cel>,
    pub palette: Arc<Vec<PaletteEntry>>,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PaletteEntry {
    pub rgba: [u8; 4],
    pub name: Option<Arc<str>>,
}
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum LayerKind {
    Image,
    Group,
    Tilemap(u32),
}
#[derive(Debug)]
pub struct Layer {
    pub name: String,
    pub kind: LayerKind,
    pub depth: u16,
    pub blend: u16,
    pub flags: u16,
    pub opacity: u8,
    pub uuid: Option<[u8; 16]>,
    pub user: UserData,
}
#[derive(Debug)]
pub struct Cel {
    pub x: i16,
    pub y: i16,
    pub z: i16,
    pub opacity: u8,
    pub data: CelData,
    pub user: UserData,
    /// Signed 16.16 source bounds, as recorded on reference cels.
    pub precise_bounds: Option<[i32; 4]>,
}
#[derive(Debug)]
pub enum CelData {
    Pixels {
        width: u16,
        height: u16,
        bytes: Vec<u8>,
    },
    Link(u16),
    Tiles {
        width: u16,
        height: u16,
        bits: u16,
        masks: [u32; 4],
        bytes: Vec<u8>,
    },
}
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Direction {
    Forward,
    Reverse,
    PingPong,
    PingPongReverse,
}
#[derive(Debug)]
pub struct Tag {
    pub name: String,
    pub from: u16,
    pub to: u16,
    pub direction: Direction,
    pub repeat: u16,
    pub legacy_color: [u8; 3],
    pub user: UserData,
}
#[derive(Debug)]
pub struct Slice {
    pub name: String,
    pub keys: Vec<SliceKey>,
    pub user: UserData,
}
#[derive(Debug, Eq, PartialEq)]
pub struct SliceKey {
    pub frame: u32,
    pub bounds: Rect,
    pub center: Option<Rect>,
    pub pivot: Option<[i32; 2]>,
}
#[derive(Debug, Eq, PartialEq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}
#[derive(Debug)]
pub struct Tileset {
    pub id: u32,
    pub flags: u32,
    pub count: u32,
    pub width: u16,
    pub height: u16,
    pub base: i16,
    pub name: String,
    pub external: Option<[u32; 2]>,
    pub pixels: Option<Vec<u8>>,
    pub user: UserData,
    pub tile_user: BTreeMap<u32, UserData>,
}
#[derive(Debug)]
pub struct ExternalFile {
    pub kind: u8,
    pub path: String,
}
#[derive(Debug)]
pub struct ColorProfile {
    pub kind: u16,
    pub flags: u16,
    pub gamma: i32,
    pub icc: Vec<u8>,
}
