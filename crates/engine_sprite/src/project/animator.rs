//! Silent fixed-tick preview for imported native or PNG scenes. Uses the same cook,
//! clip player, authored frame events and decision machine as the game's fixed update.
use super::{SpriteDocument, preview};
use crate::{
    AnimationEventKind, AnimationPlayer, AnimationSet,
    animator::{self, Controller, Definition, Instance, Snapshot, Value},
    native::{NativeSource, NativeSpriteLibrary},
};
use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::digest::sha256_hex;
use engine_scene::sprite_source::{SpriteSource, native};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cue {
    pub tick: u32,
    pub parameter: String,
    pub value: Input,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Input {
    Bool(bool),
    Int(i32),
    Trigger(Edge),
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    Fire,
    Clear,
}
#[derive(Debug, Serialize)]
pub struct Signal {
    pub tick: u32,
    pub kind: &'static str,
    pub clip: String,
    pub frame: Option<u32>,
    pub names: Vec<String>,
}
#[derive(Debug, Serialize)]
pub struct Sample {
    pub state: Snapshot,
    pub clip: String,
    pub frame: u32,
    pub signals: Vec<Signal>,
    pub rect: [u32; 4],
    pub pixels_sha256: String,
}
pub struct Playback {
    pub sample: Sample,
    pub image: ImageAsset,
}
impl SpriteDocument {
    fn player_set(
        &self,
        sheet: &str,
        assets: &mut AssetServer,
    ) -> Result<Handle<AnimationSet>, String> {
        let settings = self.definition().ok_or("missing sprite import settings")?;
        let read = |path: &str, n| self.read_source(path, n);
        if native(self.source()) {
            let file = preview::native_file(self.source(), read, &mut BTreeMap::new())?;
            let mut library = NativeSpriteLibrary::default();
            let input = assets.insert(NativeSource {
                file: Arc::new(file),
                settings: serde_json::from_value(settings).map_err(|e| e.to_string())?,
            });
            library.track(input.clone());
            library.sync(assets);
            return library.animation(&input, sheet).cloned().ok_or_else(|| {
                library
                    .error(&input)
                    .unwrap_or("unknown native sprite sheet")
                    .to_owned()
            });
        }
        if sheet != "merged" {
            return Err("a PNG animator requires the merged sheet".into());
        }
        let recipe = serde_json::from_value(settings).map_err(|e| e.to_string())?;
        let cooked = engine_sprite_import::cook(&recipe, |path| {
            read(path, engine_sprite_import::MAX_SOURCE_BYTES)
        })?;
        let set = crate::png_import::build_animation_set(cooked, assets);
        Ok(assets.insert(set))
    }
}
/// Resolve a project's sprite collision tracks for fixed-step Play. The same
/// animation set and clip resolution as the player keep trims, pivots and
/// frame overrides in sync. Multiply the authored XY scale by the returned
/// world units per source pixel exactly once when computing collision shapes.
/// Sources without collision tracks need no extra player or decoded atlas.
pub fn hitbox_player(
    root: &Path,
    source: &SpriteSource,
    assets: &mut AssetServer,
) -> Result<Option<(AnimationPlayer, engine_render::Sprite, f32)>, String> {
    source.validate()?;
    let doc = SpriteDocument::open(root, &source.source)?;
    let definition = doc.definition().ok_or("missing sprite import settings")?;
    let Some(raw) = definition.get("hitboxes") else {
        return Ok(None);
    };
    let boxes: engine_core::sprite_hitboxes::Hitboxes =
        serde_json::from_value(raw.clone()).map_err(|e| e.to_string())?;
    if boxes.is_empty() {
        return Ok(None);
    }
    boxes.validate()?;
    // Keep only the collision metadata in the preview session. The viewport
    // already has an image cache. The temporary cook owns all atlas pages.
    let mut cook = AssetServer::new("");
    let cooked = doc.player_set(&source.sheet, &mut cook)?;
    let metadata = cook
        .get(&cooked)
        .ok_or("missing cooked animation set")?
        .collision_metadata(assets.gpu_image_handle());
    let handle = assets.insert(metadata);
    let set = assets.get(&handle).ok_or("missing collision metadata")?;
    let clip = set.state_clip(&source.clip).ok_or_else(|| {
        format!(
            "no clip {} on sheet {} in {}",
            source.clip, source.sheet, source.source
        )
    })?;
    let scale = set.pixels_per_unit().recip();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "{} requires a finite positive sprite scale",
            source.source
        ));
    }
    let mut player = AnimationPlayer::new(handle.clone()).with_clip(clip);
    let mut sprite = engine_render::Sprite::new(set.image.clone());
    player.resolve(set);
    player.apply(set, &mut sprite);
    Ok(Some((player, sprite, scale)))
}

/// Drives one selected source and reports frame events at the same tick as live gameplay.
/// Inputs are applied before the decision at their tick. Equal-tick inputs retain list order.
pub fn sample(
    root: &Path,
    source: &SpriteSource,
    def: Definition,
    ticks: u32,
    hz: u16,
    inputs: &[Cue],
) -> Result<Playback, String> {
    if !(1..=3600).contains(&ticks) || !(1..=240).contains(&hz) || inputs.len() > 512 {
        return Err("expected 1..3600 ticks, 1..240 Hz and up to 512 inputs".into());
    }
    if inputs.iter().any(|i| i.tick == 0 || i.tick > ticks)
        || inputs.windows(2).any(|p| p[0].tick > p[1].tick)
    {
        return Err("inputs must be in ascending order in the sampled tick range".into());
    }
    let checks = def.transitions.iter().try_fold(0_u64, |sum, t| {
        sum.checked_add(1)?
            .checked_add(u64::try_from(t.conditions.len()).ok()?)
    });
    let steps = checks.and_then(|n| n.checked_mul(u64::from(ticks)));
    if steps.is_none_or(|n| n > 4_000_000) {
        return Err("animator replay exceeds the decision budget; choose fewer ticks".into());
    }
    let mut state = Instance::new(Controller::new(def)?);
    let mut assets = AssetServer::new("");
    let handle =
        SpriteDocument::open(root, &source.source)?.player_set(&source.sheet, &mut assets)?;
    let set = assets.get(&handle).ok_or("missing cooked animation set")?;
    for (id, s) in &state.controller().definition().states {
        if set.state_clip(&s.clip).is_none() {
            return Err(format!("states.{id} references missing clip {}", s.clip));
        }
    }
    let mut player = AnimationPlayer::new(handle.clone());
    let mut cues = inputs.iter().peekable();
    let mut signals = Vec::new();
    let mut event_bytes = 0_u64;
    for tick in 1..=ticks {
        while let Some(cue) = cues.next_if(|i| i.tick == tick) {
            match &cue.value {
                Input::Bool(v) => state.set(&cue.parameter, Value::Bool(*v))?,
                Input::Int(v) => state.set(&cue.parameter, Value::Int(*v))?,
                Input::Trigger(Edge::Fire) => state.trigger(&cue.parameter)?,
                Input::Trigger(Edge::Clear) => state.clear_trigger(&cue.parameter)?,
            }
        }
        if state.step(player.is_finished()) {
            animator::enter(&mut player, set, state.state());
        }
        player.tick(set, f32::from(hz));
        for e in player.drain_events() {
            let (kind, frame, names) = match e.kind {
                AnimationEventKind::FrameEntered { frame, events, .. } => (
                    "frame",
                    Some(u32::try_from(frame).map_err(|_| "animation frame exceeds u32")?),
                    events,
                ),
                AnimationEventKind::Looped => ("loop", None, Vec::new()),
                AnimationEventKind::Finished => ("finished", None, Vec::new()),
            };
            let header = event_bytes
                .checked_add(64)
                .and_then(|n| n.checked_add(u64::try_from(e.clip.len()).ok()?))
                .ok_or("animator event size overflow")?;
            event_bytes = names
                .iter()
                .try_fold(header, |n, name| {
                    n.checked_add(4)?
                        .checked_add(u64::try_from(name.len()).ok()?)
                })
                .ok_or("animator event size overflow")?;
            if event_bytes > 192 * 1024 {
                return Err("animator event report exceeds 192 KiB; choose fewer ticks".into());
            }
            signals.push(Signal {
                tick,
                kind,
                frame,
                names,
                clip: e.clip.to_string(),
            });
        }
    }
    let frame = player.current_frame().ok_or("missing current frame")?;
    let r = set.frames()[frame].rect;
    let atlas = assets
        .get(set.frame_image(frame))
        .ok_or("missing sprite page")?;
    let image = super::crop_frame(atlas, [r.x, r.y, r.width, r.height])?;
    let frame = u32::try_from(frame).map_err(|_| "animation frame exceeds u32")?;
    Ok(Playback {
        sample: Sample {
            state: state.snapshot().clone(),
            clip: player.clip().unwrap_or_default().into(),
            frame,
            signals,
            rect: [r.x, r.y, r.width, r.height],
            pixels_sha256: sha256_hex(&image.rgba8),
        },
        image,
    })
}
