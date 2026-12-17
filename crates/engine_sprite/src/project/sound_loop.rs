//! A sound's loop points, as Studio's loop tab and MCP's `sound_loop` tool read and save them:
//! one definition of where they live (the track's `<sound>.meta.json` sidecar, in sample
//! frames), of what is usable, and of the limits. The track and its sidecar are read as export
//! reads them ([`export::sound_bytes`], [`export::sound_sidecar_bytes`]): bounded by export's
//! limits, confined to the project, and refused, in export's words, wherever export refuses
//! them.
mod draft;
use super::export;
pub use draft::{DiscardError, LoopDraft, LoopDraftError, LoopDrafts, unsaved};
use engine_assets::{AUDIO_LOOP_META_VERSION, AudioFormat};
use engine_audio::{Sound, decode_audio};
use std::path::Path;

/// What the loop tab says of metadata that is not UTF-8, as it said before its read was bounded.
const NOT_UTF8: &str = "stream did not contain valid UTF-8";

/// Refuses a sidecar from a newer Patina, which this build must not rewrite.
fn refuse_newer(version: u64) -> Result<(), String> {
    if version > u64::from(AUDIO_LOOP_META_VERSION) {
        return Err(format!(
            "This audio metadata was saved by a newer Patina (version {version}; this build edits up to {AUDIO_LOOP_META_VERSION}). Open the project with that Patina or a newer one."
        ));
    }
    Ok(())
}
/// A track decoded for loop editing, with the sidecar text it was read with.
pub struct Track {
    pub sound: Sound,
    /// The sidecar's text as read, or `None` when the track has none.
    pub metadata: Option<String>,
}

impl Track {
    /// The loop the track plays, in sample frames: its sidecar's loop, or the whole track.
    pub fn range(&self) -> [u64; 2] {
        let (start, end) = self.sound.loop_frames.unwrap_or((0, self.sound.frames()));
        [start, end]
    }
}

/// Track `sound`'s sidecar text in the project at `root`, read as export reads it, or `None`
/// when it has none. Refused when export refuses the file, or when it is not UTF-8.
pub fn metadata(root: &Path, sound: &str) -> Result<Option<String>, String> {
    export::sound_sidecar_bytes(root, sound)?
        .map(|bytes| String::from_utf8(bytes).map_err(|_| NOT_UTF8.to_owned()))
        .transpose()
}

/// Track `sound` in the project at `root`, decoded with its loop: the sidecar first, then the
/// track, each read as export reads it. Refused when a file is refused, the sidecar does not
/// parse, or the track does not decode.
pub fn read(root: &Path, sound: &str) -> Result<Track, String> {
    let (bytes, meta) = export::sound_sidecar_data(root, sound)?
        .map(|sidecar| (sidecar.bytes, sidecar.meta))
        .unzip();
    let metadata = bytes
        .map(|bytes| String::from_utf8(bytes).map_err(|_| NOT_UTF8.to_owned()))
        .transpose()?;
    if let Some(m) = &meta {
        refuse_newer(m.version)?;
    }
    let format = if Path::new(sound)
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("wav"))
    {
        AudioFormat::Wav
    } else {
        AudioFormat::OggVorbis
    };
    let bytes = export::sound_bytes(root, sound)?;
    let sound = decode_audio(&bytes, format, meta.as_ref()).map_err(|e| e.to_string())?;
    Ok(Track { sound, metadata })
}

/// Whether `range` is a loop a track of `frames` sample frames can play: positive and within it.
pub fn check(range: [u64; 2], frames: u64) -> Result<(), String> {
    if range[0] < range[1] && range[1] <= frames {
        Ok(())
    } else {
        Err("Choose a positive loop within the track".into())
    }
}

/// A sidecar's revision: its text's SHA-256, or `none` when the track has no sidecar.
pub fn revision(metadata: Option<&str>) -> String {
    metadata.map_or_else(
        || "none".to_owned(),
        |text| engine_core::digest::sha256_hex(text.as_bytes()),
    )
}

/// Saves loop `range` into track `sound`'s sidecar in the project at `root`, which was read as
/// `original`: refused, writing nothing, when the sidecar on disk is no longer `original` or
/// is refused, or when `original` is not a metadata object. Every other key is kept; the loop
/// is written in sample frames, replacing one in seconds. Returns the text written. The caller
/// checks `range` against the track first ([`check`]).
pub fn save(
    root: &Path,
    sound: &str,
    original: Option<&str>,
    range: [u64; 2],
) -> Result<String, String> {
    use std::io::Write;
    if metadata(root, sound)?.as_deref() != original {
        return Err("Audio metadata changed on disk. Reopen the tab to reload it.".into());
    }
    let mut meta: serde_json::Value =
        serde_json::from_str(original.unwrap_or("{}")).map_err(|e| e.to_string())?;
    if let Some(v) = meta.get("version") {
        refuse_newer(
            v.as_u64()
                .ok_or("Audio metadata: `version` is not a whole number.")?,
        )?;
    }
    let obj = meta
        .as_object_mut()
        .ok_or("Expected an audio metadata object")?;
    obj.insert("version".into(), AUDIO_LOOP_META_VERSION.into());
    obj.remove("loop_start_secs");
    obj.remove("loop_end_secs");
    obj.insert("loop_start_samples".into(), range[0].into());
    obj.insert("loop_end_samples".into(), range[1].into());
    let json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    engine_scene::document::write_replacement(&sidecar_path(root, sound), |writer| {
        writer.write_all(json.as_bytes())
    })
    .map_err(|e| e.to_string())?;
    Ok(json)
}

/// Puts track `sound`'s sidecar back to `before` (removing it when `before` is `None`), undoing
/// a save that wrote `saved`: refused, writing nothing, when the sidecar on disk is no longer
/// `saved` or is refused.
pub fn restore(root: &Path, sound: &str, saved: &str, before: Option<&str>) -> Result<(), String> {
    use std::io::Write;
    if metadata(root, sound)?.as_deref() != Some(saved) {
        return Err("Audio metadata changed on disk. Reopen the tab to reload it.".into());
    }
    let path = sidecar_path(root, sound);
    match before {
        Some(text) => {
            engine_scene::document::write_replacement(&path, |w| w.write_all(text.as_bytes()))
        }
        None => std::fs::remove_file(&path),
    }
    .map_err(|e| e.to_string())
}

fn sidecar_path(root: &Path, sound: &str) -> std::path::PathBuf {
    root.join(export::sound_sidecar(sound))
}
