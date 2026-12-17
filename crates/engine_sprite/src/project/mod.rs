//! Project sprite documents shared by the Studio drop wizard and MCP authoring sessions.
//! Native settings sit beside their .ase/.aseprite source; PNG .sprite.json files reference
//! ordinary PNGs by project-relative path. The runtime cooks the same authoritative inputs.
#[cfg(all(feature = "animator", feature = "sprite-import"))]
pub mod animator;
#[cfg(all(feature = "animator", feature = "sprite-import"))]
pub use animator::hitbox_player;
pub mod art_review;
mod bundle;
pub mod diamond;
pub use diamond::{DiamondDepth, pick_entity_at, pick_entity_at_frames, pick_entity_at_time};
mod drafts;
pub use drafts::{SpriteDraft, SpriteDrafts};
pub mod export;
mod files;
pub use bundle::SourceFile;
mod preview;
#[cfg(feature = "sound-loop")]
pub mod sound_loop;
mod tilemap;
use engine_aseprite::import::ImportSettings;
use engine_scene::{
    ComponentRegistry, EditorCommand, PrefabRegistry, SceneSdkError, UndoStack,
    sprite_source::{asset_path, native},
};
use engine_sprite_import::{Clip, Recipe};
pub use preview::{Playback, Preview};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    any::Any,
    path::{Path, PathBuf},
};
pub use tilemap::{place as place_tilemap, tile_sources};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Edit {
    SetHitboxes {
        scope: HitboxScope,
        key: String,
        rectangles: Option<Vec<Hitbox>>,
    },
    Replace {
        definition: Value,
    },
    SetClip {
        clip: Clip,
    },
    RemoveClip {
        id: String,
    },
}
pub use engine_core::sprite_hitboxes::{Hitbox, Hitboxes};
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HitboxScope {
    #[default]
    Frame,
    Clip,
}

/// Edit the same draft data used by the Studio drag controls and the command host.
/// None removes a rule; an explicit empty list suppresses a clip fallback on this frame.
pub fn set_hitboxes(
    value: &mut Value,
    scope: HitboxScope,
    key: String,
    rectangles: Option<Vec<Hitbox>>,
) -> Result<(), String> {
    let doc = value
        .as_object_mut()
        .ok_or("choose a sprite source before editing hitboxes")?;
    let mut rules: Hitboxes = doc
        .get("hitboxes")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| e.to_string())?
        .unwrap_or_default();
    let list = match scope {
        HitboxScope::Frame => &mut rules.frames,
        HitboxScope::Clip => &mut rules.clips,
    };
    if let Some(rects) = rectangles {
        list.insert(key, rects);
    } else {
        list.remove(&key);
    }
    rules.validate()?;
    if rules.is_empty() {
        doc.remove("hitboxes");
    } else {
        doc.insert("hitboxes".into(), json!(rules));
    }
    Ok(())
}
struct Replace {
    before: Option<Value>,
    after: Value,
}
impl EditorCommand<Option<Value>> for Replace {
    fn label(&self) -> &str {
        "Edit sprite import"
    }
    fn apply(
        &mut self,
        doc: &mut Option<Value>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if *doc != self.before {
            return Err(SceneSdkError::Io("sprite import document changed".into()));
        }
        *doc = Some(self.after.clone());
        Ok(())
    }
    fn undo(
        &mut self,
        doc: &mut Option<Value>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if doc.as_ref() != Some(&self.after) {
            return Err(SceneSdkError::Io("sprite import document changed".into()));
        }
        doc.clone_from(&self.before);
        Ok(())
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
#[derive(Debug)]
enum OpenError {
    File(files::ReadError),
    Sprite(String),
}

impl OpenError {
    fn message(self) -> String {
        match self {
            Self::File(e) => e.message,
            Self::Sprite(message) => message,
        }
    }
}

impl From<files::ReadError> for OpenError {
    fn from(error: files::ReadError) -> Self {
        Self::File(error)
    }
}

impl From<String> for OpenError {
    fn from(message: String) -> Self {
        Self::Sprite(message)
    }
}

impl From<&str> for OpenError {
    fn from(message: &str) -> Self {
        Self::Sprite(message.into())
    }
}

pub struct SpriteDocument {
    root: PathBuf,
    source: String,
    metadata: String,
    baseline: Option<Vec<u8>>,
    value: Option<Value>,
    history: UndoStack<Option<Value>>,
    verified_sources: Option<String>,
    bundle: Option<bundle::Bundle>,
}
impl SpriteDocument {
    pub fn open(root: &Path, source: &str) -> Result<Self, String> {
        Self::open_checked(root, source).map_err(OpenError::message)
    }
    fn open_checked(root: &Path, source: &str) -> Result<Self, OpenError> {
        if !asset_path(source) {
            return Err(files::ReadError::new(
                files::ReadKind::BadPath,
                source,
                "expected a project-relative .sprite.json, .ase or .aseprite",
            )
            .into());
        }
        let root = root
            .canonicalize()
            .map_err(|e| files::ReadError::io(source, &e, e.to_string()))?;
        let metadata = if native(source) {
            files::resolve_checked(&root, source, false)?;
            ImportSettings::sidecar_path(source)
        } else {
            source.into()
        };
        let baseline = files::json_checked(&root, &metadata)?;
        let value = baseline
            .as_deref()
            .map(serde_json::from_slice)
            .transpose()
            .map_err(|e| format!("{metadata}: {e}"))?;
        Ok(Self {
            root,
            source: source.into(),
            metadata,
            baseline,
            value,
            history: UndoStack::new(),
            verified_sources: None,
            bundle: None,
        })
    }
    pub fn revision(&self) -> u64 {
        self.history.revision()
    }
    pub fn definition(&self) -> Option<Value> {
        self.value
            .clone()
            .or_else(|| self.bundle.as_ref().map(|b| b.initial.clone()))
            .or_else(|| native(&self.source).then(|| json!(ImportSettings::default())))
    }
    pub fn inspect(&self) -> Value {
        // A live history entry occupies addressable memory. Every supported
        // host can therefore represent the number of entries as a u64.
        fn count(n: usize) -> u64 {
            u64::try_from(n).expect("a history count fits in 64 bits on supported hosts")
        }
        json!({
            "source":self.source,"metadata":self.metadata,"revision":self.revision().to_string(),
            "dirty":self.history.is_dirty(),"definition":self.definition(),
            "undo_count":count(self.history.undo_len()),"redo_count":count(self.history.redo_len())
        })
    }
    pub fn preview(&self) -> Result<Preview, String> {
        self.preview_checked().map_err(OpenError::message)
    }
    fn preview_checked(&self) -> Result<Preview, OpenError> {
        let definition = self.definition().ok_or_else(|| {
            files::ReadError::new(
                files::ReadKind::Missing,
                &self.metadata,
                "choose a PNG layout before previewing the sprite",
            )
        })?;
        self.cook_checked(&definition)
    }
    fn cook(&self, definition: &Value) -> Result<Preview, String> {
        self.cook_checked(definition).map_err(OpenError::message)
    }
    fn cook_checked(&self, definition: &Value) -> Result<Preview, OpenError> {
        preview::cook(&self.source, definition, |name, max| {
            self.read_source_checked(name, max)
        })
    }
    #[cfg(all(feature = "animator", feature = "sprite-import"))]
    fn read_source(&self, name: &str, max: usize) -> Result<Vec<u8>, String> {
        self.read_source_checked(name, max)
            .map_err(OpenError::message)
    }
    fn read_source_checked(&self, name: &str, max: usize) -> Result<Vec<u8>, OpenError> {
        if let Some(b) = &self.bundle
            && !b.installed
            && let Some(bytes) = b.media.get(name)
        {
            if bytes.len() > max {
                return Err(format!("{name} exceeds source limit").into());
            }
            return Ok(bytes.clone());
        }
        files::read_checked(&self.root, name, max).map_err(OpenError::File)
    }
    fn require(&self, revision: u64) -> Result<(), String> {
        if self.revision() != revision {
            return Err(format!(
                "stale sprite revision; expected {revision}, current {}",
                self.revision()
            ));
        }
        Ok(())
    }
    fn revised(&self, edit: Edit) -> Result<Value, String> {
        let mut value = match edit {
            Edit::Replace { definition } => definition,
            Edit::SetHitboxes {
                scope,
                key,
                rectangles,
            } => {
                let mut value = self
                    .definition()
                    .ok_or("choose a sprite source before editing hitboxes")?;
                set_hitboxes(&mut value, scope, key, rectangles)?;
                value
            }
            other => {
                if native(&self.source) {
                    return Err("native clips are the source file’s frame tags; edit custom clips in a PNG recipe".into());
                }
                let mut recipe: Recipe = serde_json::from_value(
                    self.value
                        .clone()
                        .ok_or("create a PNG recipe before editing its clips")?,
                )
                .map_err(|e| e.to_string())?;
                match other {
                    Edit::SetClip { clip } => {
                        if let Some(current) = recipe.clips.iter_mut().find(|c| c.id == clip.id) {
                            *current = clip;
                        } else {
                            recipe.clips.push(clip);
                        }
                    }
                    Edit::RemoveClip { id } => {
                        let index = recipe
                            .clips
                            .iter()
                            .position(|c| c.id == id)
                            .ok_or("unknown clip ID")?;
                        recipe.clips.remove(index);
                    }
                    Edit::Replace { .. } | Edit::SetHitboxes { .. } => unreachable!(),
                }
                json!(recipe)
            }
        };
        if native(&self.source) {
            let typed: ImportSettings = serde_json::from_value(value).map_err(|e| e.to_string())?;
            typed.validate().map_err(|e| e.to_string())?;
            value = json!(typed);
        } else {
            let typed: Recipe = serde_json::from_value(value).map_err(|e| e.to_string())?;
            typed.validate()?;
            value = json!(typed);
        }
        if serde_json::to_vec(&value).map_err(|e| e.to_string())?.len()
            > engine_sprite_import::MAX_RECIPE_BYTES
        {
            return Err("import settings exceed 1 MiB".into());
        }
        Ok(value)
    }
    pub fn edit(
        &mut self,
        revision: u64,
        edit: Edit,
        dry_run: bool,
        expected_sources: Option<&str>,
    ) -> Result<Preview, String> {
        self.require(revision)?;
        let after = self.revised(edit)?;
        let preview = self.cook(&after)?;
        let digest = preview.source_digest();
        if expected_sources.is_some_and(|s| s != digest) {
            return Err("source media changed since preview; preview the import again".into());
        }
        if !dry_run {
            if self.value.as_ref() != Some(&after) {
                let cmd = Replace {
                    before: self.value.clone(),
                    after,
                };
                self.history
                    .execute(
                        &mut self.value,
                        &ComponentRegistry::new(),
                        &PrefabRegistry::new(),
                        cmd,
                    )
                    .map_err(|e| e.to_string())?;
            }
            self.verified_sources = Some(digest);
        }
        Ok(preview)
    }
    pub fn undo_redo(&mut self, revision: u64, redo: bool) -> Result<(), String> {
        self.require(revision)?;
        let reg = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let op = if redo {
            self.history.redo(&mut self.value, &reg, &prefabs)
        } else {
            self.history.undo(&mut self.value, &reg, &prefabs)
        };
        op.map_err(|e| e.to_string())?
            .ok_or("no sprite history in that direction")?;
        self.verified_sources = None;
        Ok(())
    }
    /// Whether applied revisions are not yet saved.
    pub fn dirty(&self) -> bool {
        self.history.is_dirty()
    }
    pub fn save(&mut self, revision: u64) -> Result<(), String> {
        self.require(revision)?;
        let _lock = files::lock(&self.root)?;
        if self.value.is_some() {
            let digest = self.preview()?.source_digest();
            if self.verified_sources.as_ref().is_some_and(|s| s != &digest) {
                return Err(
                    "source media changed since editing; preview and apply the revision again"
                        .into(),
                );
            }
        }
        let next = self
            .value
            .as_ref()
            .map(|v| -> Result<Vec<u8>, String> {
                let mut text = serde_json::to_vec_pretty(v).map_err(|e| e.to_string())?;
                text.push(b'\n');
                if text.len() > engine_sprite_import::MAX_RECIPE_BYTES {
                    return Err("formatted sprite recipe exceeds 1 MiB".into());
                }
                Ok(text)
            })
            .transpose()?;
        if let Some(bundle) = &mut self.bundle
            && bundle.persist(&self.root, &self.metadata, &self.baseline, &next)?
        {
            self.baseline = next;
            self.history.mark_saved();
            return Ok(());
        }
        self.baseline = files::save(&self.root, &self.metadata, &self.baseline, next)?;
        self.history.mark_saved();
        Ok(())
    }
}

pub fn schema(native: bool) -> Value {
    if !native {
        return engine_sprite_import::schema();
    }
    let png = engine_sprite_import::schema();
    json!({"type":"object","additionalProperties":false,"$defs":{"hitbox":png["$defs"]["hitbox"]},"properties":{
        "hitboxes":png["properties"]["hitboxes"],"schema_version":{"const":1},"layers":{"oneOf":[{"enum":["merged","individual"]},{"type":"object","required":["selected"],"additionalProperties":false,"properties":{"selected":{"type":"array","minItems":1,"maxItems":4096,"uniqueItems":true,"items":{"type":"string"}}}}]},
        "include_hidden":{"type":"boolean"},"trim":{"type":"boolean"},"padding":{"type":"integer","minimum":0,"maximum":64},"pixels_per_unit":{"type":"number","exclusiveMinimum":0},
        "pivot_space":{"enum":["canvas","local"]},"pivot":{"oneOf":[{"enum":["top_left","top","top_right","left","center","right","bottom_left","bottom","bottom_right"]},{"type":"object","required":["pixels"],"additionalProperties":false,"properties":{"pixels":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"integer"}}}}]},
        "pivot_slice":{"type":["string","null"]}}})
}

/// Validate a persistent reference against the on-disk inputs used by games, then emit one
/// atomic scene transaction. A renamed PNG display clip still binds by its authored ID.
pub fn binding(
    root: &Path,
    entity: engine_scene::SceneEntityId,
    selection: &engine_scene::sprite_source::SpriteSource,
) -> Result<Vec<engine_scene::command_bus::SceneEdit>, String> {
    validate_binding(root, selection)?;
    Ok([
        ("source", &selection.source),
        ("sheet", &selection.sheet),
        ("clip", &selection.clip),
    ]
    .map(|(field, v)| engine_scene::command_bus::SceneEdit::Set {
        entity,
        component: engine_scene::sprite_source::COMPONENT.into(),
        field: field.into(),
        value: json!(v),
    })
    .into())
}

pub fn validate_binding(
    root: &Path,
    selection: &engine_scene::sprite_source::SpriteSource,
) -> Result<(), String> {
    binding_sources(root, selection).map(|_| ())
}

/// Check a sprite binding as [`validate_binding`] does, and return the project-relative files
/// the import read (its source images and settings), so a caller can check again when they
/// change.
pub fn binding_sources(
    root: &Path,
    selection: &engine_scene::sprite_source::SpriteSource,
) -> Result<Vec<String>, String> {
    selection.validate()?;
    let doc = SpriteDocument::open(root, &selection.source)?;
    let preview = doc.preview()?;
    if !preview
        .clips
        .iter()
        .any(|c| c["sheet"] == selection.sheet && c["id"] == selection.clip)
    {
        return Err(format!(
            "no clip {} on sheet {} in {}",
            selection.clip, selection.sheet, selection.source
        ));
    }
    let mut files: Vec<String> = preview.sources.into_keys().collect();
    files.push(selection.source.clone());
    files.push(doc.metadata.clone());
    files.sort();
    files.dedup();
    Ok(files)
}

pub fn place_sprite(
    root: &Path,
    position: [f32; 2],
    sprite: engine_scene::sprite_source::SpriteSource,
) -> Result<engine_scene::command_bus::SceneEdit, String> {
    validate_binding(root, &sprite)?;
    Ok(engine_scene::command_bus::SceneEdit::PlaceSprite { position, sprite })
}

fn crop_frame(
    page: &engine_assets::ImageAsset,
    [x, y, w, h]: [u32; 4],
) -> Result<engine_assets::ImageAsset, String> {
    let inside = |at: u32, len: u32, side: u32| at.checked_add(len).is_some_and(|end| end <= side);
    if w == 0 || h == 0 || !inside(x, w, page.width) || !inside(y, h, page.height) {
        return Err(format!(
            "frame {x},{y} {w}x{h} lies outside its {}x{} page",
            page.width, page.height
        ));
    }
    let (width, height) = (w, h);
    let to = |v: u32| usize::try_from(v).map_err(|e| e.to_string());
    let (x, y, w, h, stride) = (to(x)?, to(y)?, to(w)?, to(h)?, to(page.width)?);
    let bytes = w
        .checked_mul(4)
        .ok_or("frame row exceeds addressable memory")?;
    let len = h
        .checked_mul(bytes)
        .ok_or("frame exceeds addressable memory")?;
    if len > page.rgba8.len() {
        return Err("frame exceeds page storage".into());
    }
    let mut rgba8 = Vec::with_capacity(len);
    for row in y..y.checked_add(h).ok_or("frame row overflow")? {
        let start = row
            .checked_mul(stride)
            .and_then(|v| v.checked_add(x))
            .and_then(|v| v.checked_mul(4))
            .ok_or("frame offset overflow")?;
        let end = start.checked_add(bytes).ok_or("frame end overflow")?;
        rgba8.extend_from_slice(
            page.rgba8
                .get(start..end)
                .ok_or("frame row exceeds page storage")?,
        );
    }
    Ok(engine_assets::ImageAsset {
        width,
        height,
        rgba8,
    })
}

/// The frame an entity's sprite reference shows before it animates: the first frame of its
/// clip, cropped from its page.
#[derive(Debug, Clone)]
pub struct StillFrame {
    pub image: engine_assets::ImageAsset,
    /// The pixel, from the frame's top-left, that sits at the entity's position.
    pub pivot: [f32; 2],
    /// Source pixels per world pixel: 1 draws the frame at its own size.
    pub pixels_per_unit: f64,
}

/// Read `reference`'s still frame from the project at `root`. Refuses a reference whose sheet
/// and clip the source does not have, or a frame outside its page.
pub fn still_frame(
    root: &Path,
    reference: &engine_scene::sprite_source::SpriteSource,
) -> Result<StillFrame, String> {
    frame_at(root, reference, 0, None)
}

fn frame_at(
    root: &Path,
    reference: &engine_scene::sprite_source::SpriteSource,
    elapsed_ms: u64,
    sheet_frame: Option<usize>,
) -> Result<StillFrame, String> {
    let data = SpriteDocument::open(root, &reference.source)?.preview()?;
    let clip = data
        .clips
        .iter()
        .position(|c| c["sheet"] == reference.sheet.as_str() && c["id"] == reference.clip.as_str())
        .ok_or_else(|| {
            format!(
                "{} has no clip {} in sheet {}",
                reference.source, reference.clip, reference.sheet
            )
        })?;
    let frame = match sheet_frame {
        Some(index) => data
            .frames
            .iter()
            .filter(|f| f["sheet"] == reference.sheet.as_str())
            .nth(index)
            .ok_or("current animation frame is outside its source sheet")?,
        None => {
            let index = data
                .playback(clip)
                .ok_or("invalid animation sequence")?
                .at(elapsed_ms);
            data.frames.get(index).ok_or("invalid animation frame")?
        }
    };
    let page = frame["page"]
        .as_u64()
        .and_then(|p| usize::try_from(p).ok())
        .and_then(|p| data.pages.get(p))
        .ok_or("missing frame texture")?;
    let [x, y, w, h]: [u32; 4] =
        serde_json::from_value(frame["rect"].clone()).map_err(|e| e.to_string())?;
    let image = crop_frame(page, [x, y, w, h])?;
    let vector =
        |key: &str| serde_json::from_value::<[f32; 2]>(frame[key].clone()).unwrap_or_default();
    let (pivot, trim) = (vector("pivot"), vector("trim_offset"));
    let pixels_per_unit = if frame["pixels_per_unit"].is_null() {
        1.0
    } else {
        frame["pixels_per_unit"]
            .as_f64()
            .ok_or("pixels_per_unit must be a number")?
    };
    Ok(StillFrame {
        image,
        pivot: [pivot[0] - trim[0], pivot[1] - trim[1]],
        pixels_per_unit,
    })
}
