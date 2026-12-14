//! Audio loop sidecars (`<track>.meta.json`) in the shared project upgrade registry
//! ([`engine_upgrade`]).
//!
//! Version 0 is every sidecar from before versions were recorded (Preview 1 among them): the
//! same keys with no `version`. This build still reads it, so the step only records the version;
//! every other key, known or not, is kept.
use crate::{AUDIO_LOOP_META_VERSION, AudioLoopMeta};
use engine_upgrade::{
    Format, FormatInfo, Step, StepContext, StepNotes, pretty_json, version_field,
};
use serde::Deserialize;
use serde_json::{Value, json};

/// `<track>.meta.json` beside a `.wav` or `.ogg` track.
pub struct AudioLoopMetaFormat;

/// Whether `path` is the loop sidecar of a track the audio loader reads.
fn sidecar_of_track(path: &str) -> bool {
    path.strip_suffix(".meta.json").is_some_and(|track| {
        let lower = track.to_ascii_lowercase();
        lower.ends_with(".wav") || lower.ends_with(".ogg")
    })
}

impl Format for AudioLoopMetaFormat {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "patina.audio_loop_sidecar",
            name: "Audio loop sidecar",
            current: AUDIO_LOOP_META_VERSION,
        }
    }
    fn owns(&self, path: &str) -> bool {
        sidecar_of_track(path)
    }
    /// Sidecars are assets, not proof of a project.
    fn marks_project(&self) -> bool {
        false
    }
    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        if !doc.is_object() {
            return Err("The audio loop sidecar is not a JSON object.".into());
        }
        version_field(doc, "version", 0)
    }
    fn set_version(&self, doc: &mut Value, version: u32) {
        if let Some(obj) = doc.as_object_mut() {
            obj.insert("version".into(), json!(version));
        }
    }
    fn steps(&self) -> Vec<Step> {
        vec![Step {
            from: 0,
            summary: "Record the audio loop sidecar version; the loop and every other key are kept.",
            apply: sidecar_v0_to_v1,
        }]
    }
    /// The sidecar reader must accept the result; every key is written back.
    fn finish(&self, doc: Value) -> Result<String, String> {
        AudioLoopMeta::deserialize(&doc).map_err(|e| e.to_string())?;
        pretty_json(&doc)
    }
}

fn sidecar_v0_to_v1(doc: &mut Value, _ctx: &StepContext<'_>) -> Result<StepNotes, String> {
    if !doc.is_object() {
        return Err("The audio loop sidecar is not a JSON object.".into());
    }
    Ok(StepNotes::change("Recorded audio loop sidecar version 1."))
}

#[cfg(test)]
mod tests {
    use super::sidecar_of_track;

    #[test]
    fn only_track_sidecars_are_owned() {
        for path in ["music/theme.ogg.meta.json", "sfx/Bell.WAV.meta.json"] {
            assert!(sidecar_of_track(path), "{path}");
        }
        for path in [
            "art/hero.png.meta.json",
            "theme.ogg.meta",
            "meta.json",
            "x.ogg.json",
        ] {
            assert!(!sidecar_of_track(path), "{path}");
        }
    }
}
