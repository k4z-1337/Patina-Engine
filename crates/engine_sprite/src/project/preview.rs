//! Convert the two shared runtime cooks to native Studio textures and paginated tool metadata.

use super::OpenError;
use engine_aseprite::import::{ImportSettings, layer_identities};
use engine_assets::ImageAsset;
use engine_core::digest::sha256_hex;
use engine_scene::sprite_source::native;
use engine_sprite_import::Recipe;
use serde_json::{Value, json};
use std::collections::BTreeMap;

const SOURCE_BYTE_LIMIT: u64 = 64 * 1024 * 1024;
const SOURCE_PIXEL_LIMIT: u64 = 16 * 1024 * 1024;

fn read_limit(bytes: u64) -> Result<usize, &'static str> {
    usize::try_from(bytes).map_err(|_| "sprite read limit exceeds the addressable range")
}

// Collection lengths and indices on all supported hosts fit a u64.
fn count(n: usize) -> u64 {
    u64::try_from(n).expect("supported host width")
}

// Each cooked sheet numbers its own pages and frames starting at zero.
// The preview exposes a single list of each across all sheets.
fn sheet_index(base: u64, local: usize, field: &str) -> Result<u32, OpenError> {
    base.checked_add(count(local))
        .and_then(|index| u32::try_from(index).ok())
        .ok_or_else(|| {
            OpenError::Sprite(format!(
                "sprite preview {field} exceeds the u32 index range. Import fewer layers."
            ))
        })
}

/// Ordered, cumulative frame-end times for one authored clip.
pub struct Playback {
    sequence: Vec<(u64, usize)>,
    repeat: u64,
}
impl Playback {
    pub fn at(&self, elapsed_ms: u64) -> usize {
        self.sequence[self.step_at(elapsed_ms)].1
    }
    pub fn step_count(&self) -> usize {
        self.sequence.len()
    }
    pub fn step_at(&self, elapsed_ms: u64) -> usize {
        let period = self.sequence.last().unwrap().0;
        let time = if self.repeat > 0 && elapsed_ms / period >= self.repeat {
            period - 1
        } else {
            elapsed_ms % period
        };
        self.sequence.partition_point(|(end, _)| *end <= time)
    }
    pub fn step_start_ms(&self, step: usize) -> u64 {
        if step == 0 {
            0
        } else {
            self.sequence.get(step - 1).map_or(0, |(end, _)| *end)
        }
    }
}

pub struct Preview {
    pub inputs: BTreeMap<String, ImageAsset>,
    pub native: Option<Value>,
    pub pages: Vec<ImageAsset>,
    pub frames: Vec<Value>,
    pub catalog: Vec<Value>,
    pub clips: Vec<Value>,
    pub layers: Vec<Value>,
    pub sources: BTreeMap<String, String>,
}
impl Preview {
    pub fn playback(&self, clip: usize) -> Option<Playback> {
        let info = self.clips.get(clip)?;
        let first = usize::try_from(info["from"].as_u64()?).ok()?;
        let last = usize::try_from(info["to"].as_u64()?).ok()?;
        if first > last || last >= self.frames.len() {
            return None;
        }
        let mut order: Vec<_> = (first..=last).collect();
        let dir = info["direction"]
            .as_str()?
            .to_ascii_lowercase()
            .replace('_', "");
        if dir == "reverse" || dir == "pingpongreverse" {
            order.reverse();
        }
        if dir.starts_with("pingpong") && order.len() > 2 {
            let back = order[1..order.len() - 1]
                .iter()
                .rev()
                .copied()
                .collect::<Vec<_>>();
            order.extend(back);
        }
        let mut t = 0u64;
        let mut sequence = Vec::with_capacity(order.len());
        for i in order {
            let duration = self.frames[i]["duration_ms"].as_u64().unwrap_or(100).max(1);
            t = t.checked_add(duration)?;
            sequence.push((t, i));
        }
        Some(Playback {
            sequence,
            repeat: info["repeat"].as_u64().unwrap_or_default(),
        })
    }
    fn new() -> Self {
        Self {
            inputs: BTreeMap::new(),
            native: None,
            pages: vec![],
            frames: vec![],
            catalog: vec![],
            clips: vec![],
            layers: vec![],
            sources: BTreeMap::new(),
        }
    }
    /// One note per cooked page larger than every WebGL2 device must accept. Such a page draws
    /// with WebGPU and on desktop, but a browser on the WebGL2 fallback whose texture limit is
    /// below it skips the sprite (with a logged warning).
    pub fn webgl2_warnings(&self) -> Vec<String> {
        self.pages
            .iter()
            .enumerate()
            .filter(|(_, p)| engine_sprite_import::exceeds_webgl2_texture_side(p.width, p.height))
            .map(|(i, p)| {
                let i = count(i);
                format!(
                    "Atlas page {i} is {}x{}, over the {}px WebGL2 floor: it needs WebGPU, \
                     desktop, or a WebGL2 device that supports textures this large.",
                    p.width,
                    p.height,
                    engine_sprite_import::MAX_SIDE_WEBGL2
                )
            })
            .collect()
    }
    pub fn source_digest(&self) -> String {
        sha256_hex(&serde_json::to_vec(&self.sources).expect("source digest map"))
    }
    pub fn report(&self, offset: usize, limit: usize) -> Value {
        let window = |v: &[Value]| {
            v.iter()
                .skip(offset)
                .take(limit.min(256))
                .cloned()
                .collect::<Vec<_>>()
        };
        json!({
            "native":self.native, "sources":self.sources, "source_digest":self.source_digest(),
            "pages":self.pages.iter().map(|p| json!({
                "size":[p.width,p.height], "rgba_sha256":sha256_hex(&p.rgba8),
                "webgl2_fallback_exceeded":engine_sprite_import::exceeds_webgl2_texture_side(p.width,p.height)
            })).collect::<Vec<_>>(),
            "warnings":self.webgl2_warnings(),
            "frames":window(&self.frames), "frame_count":count(self.frames.len()),
            "catalog":window(&self.catalog), "catalog_count":count(self.catalog.len()),
            "clips":window(&self.clips), "clip_count":count(self.clips.len()),
            "layers":window(&self.layers), "layer_count":count(self.layers.len())
        })
    }
}
pub(super) fn cook(
    source: &str,
    settings: &Value,
    bytes_at: impl Fn(&str, usize) -> Result<Vec<u8>, OpenError>,
) -> Result<Preview, OpenError> {
    let mut preview = Preview::new();
    if native(source) {
        let config: ImportSettings =
            serde_json::from_value(settings.clone()).map_err(|e| e.to_string())?;
        let file = native_file(source, &bytes_at, &mut preview.sources)?;
        let rect = |r: &engine_aseprite::Rect| json!([r.x, r.y, r.width, r.height]);
        preview.native = Some(json!({
            "canvas":[file.width,file.height], "format":format!("{:?}",file.format),
            "grid_origin":file.grid_origin, "grid_size":file.grid_size,
            "tag_count":count(file.tags.len()), "frame_count":count(file.frames.len()),
            "palette_entries":file.frames.first().map_or(0, |f| count(f.palette.len())),
            "slices":file.slices.iter().take(256).map(|s| json!({
                "name":s.name, "key_count":count(s.keys.len()),
                "keys":s.keys.iter().take(128).map(|k| json!({
                    "frame":k.frame, "bounds":rect(&k.bounds),
                    "nine_patch":k.center.as_ref().map(rect), "pivot":k.pivot
                })).collect::<Vec<_>>()
            })).collect::<Vec<_>>(),
            "slice_count":count(file.slices.len()),
            "tilesets":file.tilesets.iter().take(256).map(|t| json!({
                "id":t.id, "name":t.name, "count":t.count, "tile_size":[t.width,t.height]
            })).collect::<Vec<_>>()
        }));
        for layer in layer_identities(&file).map_err(|e| e.to_string())? {
            preview.layers.push(json!({"key":layer.key,"name":file.layers[layer.index].name,"depth":file.layers[layer.index].depth,"kind":format!("{:?}",file.layers[layer.index].kind),"opacity":file.layers[layer.index].opacity,"blend":file.layers[layer.index].blend,"visible":layer.visible,"reference":layer.reference}));
        }
        for sheet in crate::native::cook(&file, &config, 8192)? {
            let base = count(preview.pages.len());
            let first = count(preview.frames.len());
            for (i, frame) in sheet.sheet.frames.iter().enumerate() {
                let r = frame.rect;
                let id = sheet_index(0, i, "frame.id")?;
                let page = sheet_index(base, sheet.frame_pages[i], "frame.page")?;
                preview.frames.push(json!({
                    "id":id.to_string(), "sheet":sheet.key, "page":page,
                    "rect":[r.x,r.y,r.width,r.height], "duration_ms":frame.duration_ms,
                    "pivot":sheet.pivots[i].to_array(), "pixels_per_unit":sheet.pixels_per_unit,
                    "events":frame.events, "source_size":frame.source_size.to_array(),
                    "trim_offset":frame.trim_offset.to_array()
                }));
            }
            for tag in &sheet.sheet.tags {
                let from = sheet_index(first, tag.from, "clip.from")?;
                let to = sheet_index(first, tag.to, "clip.to")?;
                preview.clips.push(json!({
                    "id":tag.name, "name":tag.name, "sheet":sheet.key, "from":from, "to":to,
                    "direction":format!("{:?}",tag.direction), "repeat":tag.repeat
                }));
            }
            preview.pages.extend(sheet.pages);
        }
    } else {
        let recipe: Recipe = serde_json::from_value(settings.clone()).map_err(|e| e.to_string())?;
        // Read each source once, so frame catalog, cooked pixels and receipts describe the same revision.
        recipe.validate()?;
        let mut decoded_sources = BTreeMap::new();
        let mut bytes_left = SOURCE_BYTE_LIMIT;
        let mut pixels_left = SOURCE_PIXEL_LIMIT;
        for src in &recipe.sources {
            if !decoded_sources.contains_key(&src.path) {
                let bytes = bytes_at(
                    &src.path,
                    engine_sprite_import::MAX_SOURCE_BYTES.min(read_limit(bytes_left)?),
                )?;
                bytes_left = bytes_left
                    .checked_sub(count(bytes.len()))
                    .ok_or("combined sprite sources exceed 64 MiB")?;
                let decoded = engine_sprite_import::decode_source(&src.path, &bytes)?;
                let [w, h] = decoded.dimensions();
                pixels_left = pixels_left
                    .checked_sub(u64::from(w) * u64::from(h))
                    .ok_or("combined sprite sources exceed 16 Mi pixels")?;
                preview.sources.insert(src.path.clone(), sha256_hex(&bytes));
                match &decoded {
                    engine_sprite_import::DecodedSource::Image(im) => {
                        preview.inputs.insert(src.path.clone(), im.clone());
                    }
                    engine_sprite_import::DecodedSource::Psd(doc) => {
                        let preview_img = doc.composite(&src.psd)?;
                        preview.inputs.insert(src.path.clone(), preview_img);
                        for layer in &doc.layers {
                            preview.layers.push(json!({
                                "source": src.id,
                                "key": layer.key,
                                "name": layer.name,
                                "depth": layer.depth,
                                "kind": format!("{:?}", layer.kind),
                                "opacity": layer.opacity,
                                "blend": layer.blend.as_str(),
                                "visible": layer.visible,
                                "self_visible": layer.self_visible,
                                "bounds": layer.bounds,
                            }));
                        }
                    }
                }
                decoded_sources.insert(src.path.clone(), decoded);
            }
        }
        let sources_ref = |path: &str| decoded_sources.get(path);
        preview.catalog = engine_sprite_import::catalog_with_sources(&recipe, sources_ref)?
            .into_iter()
            .map(|f| json!(f))
            .collect();
        let atlas = engine_sprite_import::cook_with_sources(&recipe, sources_ref)?;
        for clip in &atlas.clips {
            let mut value = serde_json::to_value(clip).map_err(|e| e.to_string())?;
            value["sheet"] = json!("merged");
            preview.clips.push(value);
        }
        preview.frames = atlas
            .frames
            .iter()
            .map(|f| {
                let mut v = json!(f);
                v["page"] = json!(0u32);
                v["sheet"] = json!("merged");
                v
            })
            .collect();
        preview.pages.push(ImageAsset {
            width: atlas.width,
            height: atlas.height,
            rgba8: atlas.rgba,
        });
    }
    Ok(preview)
}

pub(super) fn native_file<E: From<String> + From<&'static str>>(
    source: &str,
    bytes_at: impl Fn(&str, usize) -> Result<Vec<u8>, E>,
    sources: &mut BTreeMap<String, String>,
) -> Result<engine_aseprite::SpriteFile, E> {
    use engine_scene::sprite_source::tile_asset_path;
    if !tile_asset_path(source) {
        return Err("expected a project-relative Aseprite document".into());
    }
    let bytes = bytes_at(source, read_limit(SOURCE_BYTE_LIMIT)?)?;
    sources.insert(source.into(), sha256_hex(&bytes));
    let mut file = engine_aseprite::decode(&bytes).map_err(|e| e.to_string())?;
    let mut libs = BTreeMap::new();
    let mut left = SOURCE_BYTE_LIMIT;
    for set in &file.tilesets {
        if set.pixels.is_some() {
            continue;
        }
        let [id, _] = set.external.ok_or("missing tileset data")?;
        let path = &file
            .externals
            .get(&id)
            .filter(|r| r.kind == 1)
            .ok_or("missing tileset link")?
            .path;
        if !tile_asset_path(path) {
            return Err("invalid external tileset document path".into());
        }
        if libs.contains_key(path) {
            continue;
        }
        if count(libs.len()) >= 64 {
            return Err("more than 64 external tileset documents".into());
        }
        let name = source
            .rsplit_once('/')
            .map_or_else(|| path.clone(), |(dir, _)| format!("{dir}/{path}"));
        let raw = bytes_at(&name, read_limit(left)?)?;
        left = left
            .checked_sub(count(raw.len()))
            .ok_or("external tilesets exceed 64 MiB")?;
        sources.insert(name, sha256_hex(&raw));
        libs.insert(path.clone(), raw);
    }
    engine_aseprite::import::resolve_external_tilesets(
        &mut file,
        &libs
            .iter()
            .map(|(k, bytes)| (k.clone(), bytes.as_slice()))
            .collect(),
    )
    .map_err(|e| e.to_string())?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_preview_keeps_local_frame_ids_and_global_page_and_clip_indices() {
        let bytes = include_bytes!("../../../../testdata/aseprite/layers_and_tags.aseprite");
        let preview = cook(
            "hero.aseprite",
            &json!({"layers":"individual", "include_hidden":true}),
            |_, _| Ok(bytes.to_vec()),
        )
        .unwrap();
        let report = preview.report(0, 1);
        assert_eq!(report["native"]["frame_count"], 4);
        assert_eq!(report["native"]["tag_count"], 3);
        assert_eq!(report["layer_count"], 6);
        assert_eq!(report["frames"].as_array().unwrap().len(), 1);
        assert_eq!(report["frame_count"], count(preview.frames.len()));
        assert_eq!(report["clip_count"], count(preview.clips.len()));

        // The same four source frames and three tags repeat on each layer.
        let frame = &preview.frames[4];
        assert_ne!(frame["sheet"], preview.frames[0]["sheet"]);
        assert_eq!(frame["id"], "0");
        assert_eq!(frame["page"], 1);
        let clip = &preview.clips[3];
        assert_eq!(clip["sheet"], frame["sheet"]);
        assert_eq!(clip["id"], "T1");
        assert_eq!(clip["from"], 4);
        assert_eq!(clip["to"], 5);
        assert_eq!(preview.playback(3).unwrap().at(0), 4);
    }

    #[test]
    fn recipe_preview_keeps_clip_json_and_unpaged_catalog_count() {
        let png = include_bytes!("../../../../testdata/aseprite/basic-16x16.png");
        let preview = cook(
            "hero.sprite.json",
            &json!({"version":1, "id":"hero", "name":"Hero", "layout":{"kind":"images"},
                "sources":[{"id":"idle","path":"hero.png"}]}),
            |_, _| Ok(png.to_vec()),
        )
        .unwrap();
        let report = preview.report(0, 1);
        assert_eq!(report["frames"][0]["page"], 0);
        assert_eq!(
            report["clips"],
            json!([{
                "id":"default", "name":"Hero", "from":0, "to":0, "direction":"forward",
                "repeat":null, "sheet":"merged"
            }])
        );
        let past_end = preview.report(1, 1);
        assert_eq!(past_end["catalog"], json!([]));
        assert_eq!(past_end["catalog_count"], 1);
    }

    #[test]
    fn sheet_indices_reject_overflow_before_serialization() {
        let max = u64::from(u32::MAX);
        assert_eq!(sheet_index(max - 1, 1, "frame.page").unwrap(), u32::MAX);
        for base in [max, max + 1, u64::MAX] {
            let error = sheet_index(base, 1, "clip.to").unwrap_err();
            assert!(error.message().contains("clip.to"));
        }
    }

    #[test]
    fn preview_rejects_a_wrapping_clip_duration() {
        let mut preview = Preview::new();
        preview.frames = vec![json!({"duration_ms":u64::MAX}), json!({"duration_ms":1})];
        preview
            .clips
            .push(json!({"from":0,"to":1,"direction":"forward"}));
        assert!(preview.playback(0).is_none());
    }
}
