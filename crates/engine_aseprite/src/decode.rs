//! Checked little-endian container reader. Chunk boundaries are established before dispatch.
use super::*;
use flate2::{Decompress, FlushDecompress, Status};
const MAX_FILE: usize = 64 << 20;
const MAX_DECODED: usize = 128 << 20;
const MAX_CHUNKS: usize = 65_536;
const MAX_ENTRIES: usize = 65_536;
/// Decoded-memory charge per palette entry: a fixed policy cost, never `size_of`, so a
/// document is accepted or refused identically on 32- and 64-bit targets. It covers the
/// in-memory entry on every target this builds for.
const PALETTE_ENTRY_COST: usize = 24;
const _: () = assert!(std::mem::size_of::<PaletteEntry>() <= PALETTE_ENTRY_COST);
/// Decoded-memory charge per slice key, fixed for the same reason.
const SLICE_KEY_COST: usize = 52;
const _: () = assert!(std::mem::size_of::<SliceKey>() <= SLICE_KEY_COST);

pub(crate) struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (data, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| Error::new("truncated field"))?;
        self.0 = rest;
        Ok(data)
    }
    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("fixed slice"))
    }
    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }
    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.array()?))
    }
    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub(crate) fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.array()?))
    }
    pub(crate) fn string(&mut self) -> Result<String> {
        let n = self.u16()?;
        std::str::from_utf8(self.take(n.into())?)
            .map(str::to_owned)
            .map_err(|_| Error::new("invalid UTF-8 name or text"))
    }
    pub(crate) fn sized(&mut self, header: u32) -> Result<Self> {
        let n = self
            .u32()?
            .checked_sub(header)
            .ok_or_else(|| Error::new("record smaller than header"))?;
        Ok(Self(self.take(n as usize)?))
    }
    pub(crate) fn done(&self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(Error::new("unexpected trailing record data"))
        }
    }
    fn rect(&mut self) -> Result<Rect> {
        Ok(Rect {
            x: self.i32()?,
            y: self.i32()?,
            width: self.u32()?,
            height: self.u32()?,
        })
    }
}
fn size(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .filter(|&v| v <= MAX_DECODED)
            .ok_or_else(|| Error::new("image dimensions exceed decoded memory limit"))
    })
}
pub(crate) struct Budget(usize);
impl Budget {
    pub(crate) fn charge(&mut self, n: usize) -> Result<()> {
        self.0 = self
            .0
            .checked_sub(n)
            .ok_or_else(|| Error::new("document decoded memory budget exceeded"))?;
        Ok(())
    }
    fn pixels(&mut self, src: &[u8], length: usize, compressed: bool) -> Result<Vec<u8>> {
        self.charge(length)?;
        if !compressed {
            if src.len() != length {
                return Err(Error::new("raw pixels do not match declared dimensions"));
            }
            return Ok(src.to_vec());
        }
        // One spare byte distinguishes a full valid stream from excess decoded pixels.
        let mut out = vec![0; length + 1];
        let mut z = Decompress::new(true);
        let status = z
            .decompress(src, &mut out, FlushDecompress::Finish)
            .map_err(|_| Error::new("invalid compressed pixels"))?;
        if status != Status::StreamEnd
            || z.total_out() != length as u64
            || z.total_in() != src.len() as u64
        {
            return Err(Error::new(
                "compressed pixels do not match declared dimensions or stream length",
            ));
        }
        out.truncate(length);
        Ok(out)
    }
}
#[derive(Clone, Copy)]
enum Owner {
    Sprite,
    Layer(usize),
    Cel(u16),
    Tags(usize, usize),
    Slice(usize),
    Tileset(usize, Option<u32>),
    None,
}
/// Decode a complete .ase/.aseprite in memory. External link names are data only. The
/// importer never opens a file or a URL while decoding. Limits apply on native and Wasm.
pub fn decode(bytes: &[u8]) -> Result<SpriteFile> {
    if bytes.len() > MAX_FILE {
        return Err(Error::new("file exceeds 64 MiB"));
    }
    let mut input = Reader(bytes);
    let mut h = Reader(input.take(128)?);
    if h.u32()? as usize != bytes.len() || h.u16()? != 0xa5e0 {
        return Err(Error::new("invalid Aseprite file header"));
    }
    let count = h.u16()?;
    let width = h.u16()?;
    let height = h.u16()?;
    if count == 0 || width == 0 || height == 0 {
        return Err(Error::new("empty document or canvas"));
    }
    size(&[width.into(), height.into(), 4])?;
    let format = match h.u16()? {
        8 => PixelFormat::Indexed,
        16 => PixelFormat::Gray,
        32 => PixelFormat::Rgba,
        _ => return Err(Error::new("unknown color depth")),
    };
    let flags = h.u32()?;
    let speed = h.u16()?;
    h.take(8)?;
    let transparent_index = h.u8()?;
    h.take(3)?;
    let colors = h.u16()?;
    let mut pixel_ratio = h.array::<2>()?;
    if pixel_ratio.contains(&0) {
        pixel_ratio = [1, 1]
    }
    let mut doc = SpriteFile {
        width,
        height,
        format,
        flags,
        transparent_index,
        pixel_ratio,
        grid_origin: [h.i16()?, h.i16()?],
        grid_size: [h.u16()?, h.u16()?],
        frames: vec![],
        layers: vec![],
        tags: vec![],
        slices: vec![],
        tilesets: vec![],
        externals: BTreeMap::new(),
        user: UserData::default(),
        color_profile: None,
    };
    let mut palette = Arc::new(vec![
        PaletteEntry {
            rgba: [0, 0, 0, 255],
            name: None
        };
        if colors == 0 { 256 } else { colors as usize }
    ]);
    let mut budget = Budget(MAX_DECODED);
    let mut chunks = 0;
    for i in 0..count {
        let mut frame = input.sized(4)?;
        if frame.u16()? != 0xf1fa {
            return Err(Error::new("invalid frame signature"));
        }
        let old = frame.u16()?;
        let duration = frame.u16()?;
        frame.take(2)?;
        let new = frame.u32()?;
        let n = if new != 0 { new as usize } else { old as usize };
        chunks = usize::checked_add(chunks, n)
            .filter(|&v| v <= MAX_CHUNKS)
            .ok_or_else(|| Error::new("too many chunks"))?;
        let mut cels = BTreeMap::new();
        let mut owner = Owner::None;
        // Modern records take precedence even when a legacy palette occurs first.
        let mut scan = Reader(frame.0);
        let mut modern_palette = false;
        for _ in 0..n {
            if scan.sized(4)?.u16()? == 0x2019 {
                modern_palette = true;
                break;
            }
        }
        for _ in 0..n {
            let mut r = frame.sized(4)?;
            let kind = r.u16()?;
            parse_chunk(
                &mut doc,
                &mut cels,
                &mut palette,
                &mut owner,
                modern_palette,
                &mut budget,
                i,
                count,
                kind,
                &mut r,
            )
            .map_err(|e| Error::new(format!("frame {i}, chunk {kind:#06x}: {e}")))?;
        }
        frame.done()?;
        doc.frames.push(Frame {
            duration_ms: if duration != 0 { duration } else { speed },
            cels,
            palette: Arc::clone(&palette),
        });
    }
    input.done()?;
    validate(&doc)?;
    Ok(doc)
}
#[allow(clippy::too_many_arguments)]
fn parse_chunk(
    doc: &mut SpriteFile,
    cels: &mut BTreeMap<u16, Cel>,
    palette: &mut Arc<Vec<PaletteEntry>>,
    owner: &mut Owner,
    modern_palette: bool,
    budget: &mut Budget,
    frame: u16,
    frame_count: u16,
    kind: u16,
    r: &mut Reader<'_>,
) -> Result<()> {
    match kind {
        0x2004 => {
            if frame != 0 || doc.layers.len() >= u16::MAX as usize {
                return Err(Error::new("invalid layer table"));
            }
            let flags = r.u16()?;
            let ty = r.u16()?;
            let depth = r.u16()?;
            r.take(4)?;
            let blend = r.u16()?;
            let opacity = r.u8()?;
            r.take(3)?;
            let name = r.string()?;
            let kind = match ty {
                0 => LayerKind::Image,
                1 => LayerKind::Group,
                2 => LayerKind::Tilemap(r.u32()?),
                _ => return Err(Error::new("unknown layer kind")),
            };
            let uuid = if doc.flags & 4 != 0 {
                Some(r.array()?)
            } else {
                None
            };
            *owner = Owner::Layer(doc.layers.len());
            doc.layers.push(Layer {
                name,
                kind,
                depth,
                blend,
                flags,
                opacity,
                uuid,
                user: UserData::default(),
            })
        }
        0x2005 => {
            let layer = r.u16()?;
            let x = r.i16()?;
            let y = r.i16()?;
            let opacity = r.u8()?;
            let ty = r.u16()?;
            let z = r.i16()?;
            r.take(5)?;
            let data = match ty {
                1 => CelData::Link(r.u16()?),
                0 | 2 => {
                    let width = r.u16()?;
                    let height = r.u16()?;
                    let n = size(&[width.into(), height.into(), doc.format.bytes_per_pixel()])?;
                    CelData::Pixels {
                        width,
                        height,
                        bytes: budget.pixels(r.0, n, ty == 2)?,
                    }
                }
                3 => {
                    let width = r.u16()?;
                    let height = r.u16()?;
                    let bits = r.u16()?;
                    if !matches!(bits, 8 | 16 | 32) {
                        return Err(Error::new("unsupported tile width"));
                    }
                    let masks = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
                    r.take(10)?;
                    let n = size(&[width.into(), height.into(), usize::from(bits / 8)])?;
                    CelData::Tiles {
                        width,
                        height,
                        bits,
                        masks,
                        bytes: budget.pixels(r.0, n, true)?,
                    }
                }
                _ => return Err(Error::new("unknown cel kind")),
            };
            if cels
                .insert(
                    layer,
                    Cel {
                        x,
                        y,
                        z,
                        opacity,
                        data,
                        user: UserData::default(),
                        precise_bounds: None,
                    },
                )
                .is_some()
            {
                return Err(Error::new("duplicate cel for layer"));
            }
            *owner = Owner::Cel(layer);
        }
        0x2006 => {
            let Owner::Cel(id) = *owner else {
                return Err(Error::new("cel extra without cel"));
            };
            let flags = r.u32()?;
            let bounds = [r.i32()?, r.i32()?, r.i32()?, r.i32()?];
            r.take(16)?;
            if flags & 1 != 0 {
                cels.get_mut(&id).expect("current cel").precise_bounds = Some(bounds)
            }
        }
        0x2018 => {
            let count = r.u16()?;
            r.take(8)?;
            let start = doc.tags.len();
            if start + usize::from(count) > MAX_ENTRIES {
                return Err(Error::new("too many tags"));
            }
            for _ in 0..count {
                let from = r.u16()?;
                let to = r.u16()?;
                if from > to || to >= frame_count {
                    return Err(Error::new("tag references missing frame"));
                }
                let direction = match r.u8()? {
                    0 => Direction::Forward,
                    1 => Direction::Reverse,
                    2 => Direction::PingPong,
                    3 => Direction::PingPongReverse,
                    _ => return Err(Error::new("invalid tag direction")),
                };
                let repeat = r.u16()?;
                r.take(6)?;
                let legacy_color = r.array()?;
                r.take(1)?;
                doc.tags.push(Tag {
                    name: r.string()?,
                    from,
                    to,
                    direction,
                    repeat,
                    legacy_color,
                    user: UserData::default(),
                })
            }
            *owner = Owner::Tags(start, doc.tags.len());
        }
        0x2019 | 0x0004 | 0x0011 => {
            if kind == 0x2019 || !modern_palette {
                read_palette(palette, budget, kind, r)?;
            }
            *owner = if frame == 0 {
                Owner::Sprite
            } else {
                Owner::None
            };
        }
        0x2020 => {
            let user = metadata::read_user(r, budget)?;
            match *owner {
                Owner::Sprite => doc.user = user,
                Owner::Layer(i) => doc.layers[i].user = user,
                Owner::Cel(id) => cels.get_mut(&id).expect("current cel").user = user,
                Owner::Slice(i) => doc.slices[i].user = user,
                Owner::Tags(i, end) if i < end => {
                    doc.tags[i].user = user;
                    *owner = Owner::Tags(i + 1, end);
                    return Ok(());
                }
                Owner::Tileset(i, None) => {
                    doc.tilesets[i].user = user;
                    *owner = Owner::Tileset(i, Some(0));
                    return Ok(());
                }
                Owner::Tileset(i, Some(n)) if n < doc.tilesets[i].count => {
                    doc.tilesets[i].tile_user.insert(n, user);
                    *owner = Owner::Tileset(i, n.checked_add(1));
                    return Ok(());
                }
                _ => {}
            }
            *owner = Owner::None;
        }
        0x2022 => {
            let n = r.u32()?;
            let flags = r.u32()?;
            r.take(4)?;
            let name = r.string()?;
            let mut keys = Vec::new();
            if n as usize > MAX_ENTRIES {
                return Err(Error::new("too many slice keys"));
            }
            budget.charge(size(&[n as usize, SLICE_KEY_COST])?)?;
            for _ in 0..n {
                let frame = r.u32()?;
                if frame >= u32::from(frame_count)
                    || keys.last().is_some_and(|k: &SliceKey| k.frame >= frame)
                {
                    return Err(Error::new("invalid slice key frame order"));
                }
                keys.push(SliceKey {
                    frame,
                    bounds: r.rect()?,
                    center: if flags & 1 != 0 {
                        Some(r.rect()?)
                    } else {
                        None
                    },
                    pivot: if flags & 2 != 0 {
                        Some([r.i32()?, r.i32()?])
                    } else {
                        None
                    },
                })
            }
            *owner = Owner::Slice(doc.slices.len());
            doc.slices.push(Slice {
                name,
                keys,
                user: UserData::default(),
            });
        }
        0x2023 => {
            let id = r.u32()?;
            let flags = r.u32()?;
            let count = r.u32()?;
            let width = r.u16()?;
            let height = r.u16()?;
            let base = r.i16()?;
            r.take(14)?;
            let name = r.string()?;
            let external = if flags & 1 != 0 {
                Some([r.u32()?, r.u32()?])
            } else {
                None
            };
            let pixels = if flags & 2 != 0 {
                let n = r.u32()?;
                let len = size(&[
                    width.into(),
                    height.into(),
                    count as usize,
                    doc.format.bytes_per_pixel(),
                ])?;
                Some(budget.pixels(r.take(n as usize)?, len, true)?)
            } else {
                None
            };
            *owner = Owner::Tileset(doc.tilesets.len(), None);
            doc.tilesets.push(Tileset {
                id,
                flags,
                count,
                width,
                height,
                base,
                name,
                external,
                pixels,
                user: UserData::default(),
                tile_user: BTreeMap::new(),
            });
        }
        0x2008 => {
            let n = r.u32()?;
            r.take(8)?;
            if n as usize > MAX_ENTRIES - doc.externals.len() {
                return Err(Error::new("too many external files"));
            }
            for _ in 0..n {
                let id = r.u32()?;
                let kind = r.u8()?;
                r.take(7)?;
                let path = r.string()?;
                if path.is_empty()
                    || path
                        .split('/')
                        .any(|p| p.is_empty() || matches!(p, "." | ".."))
                    || path.contains(['\\', ':'])
                    || path.chars().any(char::is_control)
                {
                    return Err(Error::new("unsafe external path"));
                }
                if doc
                    .externals
                    .insert(id, ExternalFile { kind, path })
                    .is_some()
                {
                    return Err(Error::new("duplicate external ID"));
                }
            }
            *owner = Owner::None;
        }
        0x2007 => {
            let kind = r.u16()?;
            let flags = r.u16()?;
            let gamma = r.i32()?;
            r.take(8)?;
            let icc = if kind == 2 {
                let n = r.u32()?;
                r.take(n as usize)?.to_vec()
            } else {
                vec![]
            };
            doc.color_profile = Some(ColorProfile {
                kind,
                flags,
                gamma,
                icc,
            });
            *owner = Owner::None
        }
        _ => *owner = Owner::None,
    }
    Ok(())
}
fn read_palette(
    pal: &mut Arc<Vec<PaletteEntry>>,
    budget: &mut Budget,
    kind: u16,
    r: &mut Reader<'_>,
) -> Result<()> {
    let default = PaletteEntry {
        rgba: [0, 0, 0, 255],
        name: None,
    };
    if Arc::strong_count(pal) > 1 {
        budget.charge(size(&[pal.len(), PALETTE_ENTRY_COST])?)?;
    }
    let entries = Arc::make_mut(pal);
    if kind == 0x2019 {
        let n = r.u32()? as usize;
        let first = r.u32()? as usize;
        let last = r.u32()? as usize;
        if n > MAX_ENTRIES || first > last || last >= n {
            return Err(Error::new("invalid palette range"));
        }
        r.take(8)?;
        if n > entries.len() {
            budget.charge(size(&[n - entries.len(), PALETTE_ENTRY_COST])?)?
        }
        entries.resize(n, default);
        for entry in &mut entries[first..=last] {
            let flags = r.u16()?;
            entry.rgba = r.array()?;
            entry.name = if flags & 1 != 0 {
                Some(Arc::from(r.string()?))
            } else {
                None
            };
        }
    } else {
        let packets = r.u16()?;
        let mut index = 0usize;
        for _ in 0..packets {
            index += usize::from(r.u8()?);
            let n = match r.u8()? {
                0 => 256,
                v => usize::from(v),
            };
            if index + n > 256 {
                return Err(Error::new("invalid legacy palette range"));
            }
            if entries.len() < index + n {
                entries.resize(index + n, default.clone())
            }
            for entry in &mut entries[index..index + n] {
                let rgb = r.array::<3>()?;
                let [red, green, blue] = if kind == 0x0011 {
                    if rgb.iter().any(|&v| v > 63) {
                        return Err(Error::new("invalid six-bit palette channel"));
                    }
                    rgb.map(|v| (v << 2) | (v >> 4))
                } else {
                    rgb
                };
                *entry = PaletteEntry {
                    rgba: [red, green, blue, 255],
                    name: None,
                };
            }
            index += n;
        }
    }
    Ok(())
}
fn validate(doc: &SpriteFile) -> Result<()> {
    let tileset_ids: std::collections::BTreeSet<_> = doc.tilesets.iter().map(|t| t.id).collect();
    if tileset_ids.len() != doc.tilesets.len() {
        return Err(Error::new("duplicate tileset ID"));
    }
    for t in &doc.tilesets {
        if let Some([file, _]) = t.external
            && !doc.externals.get(&file).is_some_and(|f| f.kind == 1)
        {
            return Err(Error::new("unresolved external tileset file ID"));
        }
    }
    let mut parents = Vec::new();
    for l in &doc.layers {
        let depth = usize::from(l.depth);
        if depth > 128
            || depth > parents.len()
            || (depth > 0 && parents[depth - 1] != LayerKind::Group)
        {
            return Err(Error::new("invalid layer group hierarchy"));
        }
        parents.truncate(depth);
        parents.push(l.kind);
        if let LayerKind::Tilemap(i) = l.kind
            && !tileset_ids.contains(&i)
        {
            return Err(Error::new("missing tileset ID"));
        }
    }
    for f in &doc.frames {
        for (&id, c) in &f.cels {
            let l = doc
                .layers
                .get(usize::from(id))
                .ok_or_else(|| Error::new("cel references missing layer"))?;
            match (&c.data, l.kind) {
                (CelData::Pixels { .. }, LayerKind::Image)
                | (CelData::Tiles { .. }, LayerKind::Tilemap(_)) => (),
                (CelData::Link(i), k)
                    if k != LayerKind::Group
                        && doc
                            .frames
                            .get(usize::from(*i))
                            .is_some_and(|f| f.cels.contains_key(&id)) => {}
                _ => return Err(Error::new("invalid cel content or missing link target")),
            }
        }
    }
    // A link may reference a later frame. Walk each chain once and reject cycles,
    // independent of the order in which frames were authored.
    let mut resolved = std::collections::BTreeSet::new();
    for (frame_index, frame) in doc.frames.iter().enumerate() {
        for (&layer, cel) in &frame.cels {
            if !matches!(cel.data, CelData::Link(_)) || resolved.contains(&(frame_index, layer)) {
                continue;
            }
            let mut pending = std::collections::BTreeSet::new();
            let mut index = frame_index;
            while let CelData::Link(next) = doc.frames[index].cels[&layer].data {
                if resolved.contains(&(index, layer)) {
                    break;
                }
                if !pending.insert((index, layer)) {
                    return Err(Error::new("cyclic linked cels"));
                }
                index = usize::from(next);
            }
            resolved.append(&mut pending);
        }
    }
    Ok(())
}
