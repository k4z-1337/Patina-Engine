//! Asset tabs use the runtime image/clip and audio decoders. Sound loops are authored as
//! half-open source frame intervals, independent of device sample rate and channel count.
use crate::sprite_import::{ImportedSprite, draw_preview};
use crate::{ProjectItemKind, StudioState};
use egui::{TextureHandle, Ui};
use engine_assets::{AssetEvent, AssetServer, AudioAsset, AudioFormat, AudioLoopMeta};
use engine_audio::{Audio, AudioSettings, AudioStatus, Fade, Sound, encode_wav};
use engine_core::{EventReader, Resources};
use engine_sprite::project::sound_loop::LoopDraft;

use std::path::{Path, PathBuf};

#[derive(Default)]
pub(crate) struct MediaPreview {
    path: Option<PathBuf>,
    loaded: Option<Result<Media, String>>,
}
enum Media {
    Sprite(Box<ImportedSprite>, Option<TextureHandle>),
    Sound(Box<LoopPanel>),
}
struct LoopPlayback {
    range: [u64; 2],
    audio: Audio,
    res: Resources,
    reader: EventReader<AssetEvent<AudioAsset>>,
}
impl Drop for LoopPlayback {
    fn drop(&mut self) {
        self.audio.stop_all();
    }
}

struct LoopPanel {
    sound: Sound,

    playback: Option<LoopPlayback>,
    error: Option<String>,
}

impl LoopPanel {
    /// Track `sound` in the project at `root`, read and decoded as MCP's `sound_loop` reads it
    /// ([`engine_sprite::project::sound_loop::read`]): the track and its metadata bounded by
    /// export's limits and refused where export refuses them, in export's words.
    fn load(root: &Path, sound: &str) -> Result<(Self, LoopDraft), String> {
        let track = engine_sprite::project::sound_loop::read(root, sound)?;
        let draft = LoopDraft::from_track(&track, root, sound);
        Ok((
            Self {
                sound: track.sound,
                playback: None,
                error: None,
            },
            draft,
        ))
    }
    fn preview_asset(&self, draft: &LoopDraft) -> Result<AudioAsset, String> {
        draft.validate()?;
        if draft.range()[1] > self.sound.frames() {
            return Err("The source track length changed. Reopen the tab.".into());
        }
        let c = usize::from(self.sound.channels);
        let offset = |frame: u64| {
            usize::try_from(frame)
                .ok()
                .and_then(|f| f.checked_mul(c))
                .ok_or("Loop exceeds the sample buffer")
        };
        let [start, end] = draft.range();
        let samples = self
            .sound
            .samples
            .get(offset(start)?..offset(end)?)
            .ok_or("Loop exceeds the sample buffer")?;
        Ok(AudioAsset {
            path: "preview.wav".into(),
            format: AudioFormat::Wav,
            bytes: encode_wav(samples, self.sound.channels, self.sound.sample_rate),
            loop_meta: draft
                .original()
                .and_then(|s| serde_json::from_str::<AudioLoopMeta>(s).ok())
                .map(|m| AudioLoopMeta {
                    volume_db: m.volume_db,
                    ..Default::default()
                }),
        })
    }
    fn play(&mut self, draft: &LoopDraft) -> Result<(), String> {
        let asset = self.preview_asset(draft)?;
        let mut assets = AssetServer::default();
        let handle = assets.insert(asset);
        let mut res = Resources::new();
        res.insert(assets);
        let mut audio = Audio::new(AudioSettings {
            max_decoded_bytes: self.sound.samples.len() * size_of::<f32>(),
            ..Default::default()
        });
        audio.set_music(handle, Fade::NONE);
        self.playback = Some(LoopPlayback {
            range: draft.range(),
            audio,
            res,
            reader: Default::default(),
        });
        Ok(())
    }
    fn save_loop(studio: &mut StudioState, relative: &str) -> Result<(), String> {
        let _generation = studio.active_project_read().map_err(|e| e.to_string())?;
        studio
            .loop_drafts
            .get_mut(relative)
            .ok_or_else(|| format!("Reopen sound `{relative}` before saving."))?
            .save()
    }

    fn draw(&mut self, ui: &mut Ui, studio: &mut StudioState, relative: &str) {
        let Some(draft) = studio.loop_drafts.get_mut(relative) else {
            return;
        };
        ui.label(format!(
            "{} Hz · {} channel{} · {:.2} s",
            self.sound.sample_rate,
            self.sound.channels,
            if self.sound.channels == 1 { "" } else { "s" },
            self.sound.duration_secs()
        ));
        ui.horizontal(|ui| {
            for (i, label) in ["Start frame", "End frame (exclusive)"]
                .into_iter()
                .enumerate()
            {
                ui.label(label);
                let mut value = draft.range()[i];
                let response =
                    ui.add(egui::DragValue::new(&mut value).range(0..=self.sound.frames()));
                if response.changed() {
                    draft.edit(i, value, response.dragged());
                }
                if response.drag_stopped() {
                    draft.finish_drag();
                }
            }
        });
        let save = ui
            .horizontal(|ui| {
                if ui.button("Preview loop").clicked() {
                    self.error = self.play(draft).err();
                }
                if ui.button("Stop").clicked() {
                    self.playback = None;
                }
                ui.button("Save loop points").clicked()
            })
            .inner;
        if self
            .playback
            .as_ref()
            .is_some_and(|p| p.range != draft.range())
        {
            self.playback = None;
        }
        if save {
            self.error = Self::save_loop(studio, relative).err();
        }
        if let Some(play) = &mut self.playback {
            play.audio.update(&play.res, &mut play.reader);
            if play.audio.status() == AudioStatus::Silent {
                ui.label("No audio output device");
            }
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(20));
        }
        if let Some(e) = &self.error {
            ui.colored_label(ui.visuals().error_fg_color, e);
        }
    }
}
impl MediaPreview {
    pub fn leave(&mut self) {
        self.loaded = None;
        self.path = None;
    }
    pub fn show(
        &mut self,
        root: &mut Ui,
        studio: &mut StudioState,
        relative: &str,
        kind: ProjectItemKind,
        dt: f32,
    ) {
        let Some(project) = &studio.files.project_root else {
            return;
        };
        let project = project.clone();
        let path = project.join(relative);
        // A hosted discard can close the draft while this tab stays visible.
        if self.path.as_ref() != Some(&path)
            || (matches!(&self.loaded, Some(Ok(Media::Sound(_))))
                && !studio.loop_drafts.contains_key(relative))
        {
            self.loaded = Some(if kind == ProjectItemKind::Sound {
                LoopPanel::load(&project, relative).map(|(s, draft)| {
                    let (_, recovered) = studio.loop_drafts.open(relative, || draft);
                    if recovered {
                        studio.log(
                            crate::state::LogLevel::Warn,
                            format!(
                                "Recovered unsaved loop points for `{relative}` from their \
                                     autosave. Save to keep them, or discard to return to the \
                                     file on disk."
                            ),
                        );
                    }
                    Media::Sound(Box::new(s))
                })
            } else {
                let json = path.with_extension("json");
                ImportedSprite::load(&path, json.exists().then_some(json.as_path()))
                    .map(|s| Media::Sprite(Box::new(s), None))
            });
            self.path = Some(path);
        }
        egui::CentralPanel::default().show(root, |ui| {
            ui.heading(relative);
            match self.loaded.as_mut().expect("loaded preview") {
                Ok(Media::Sprite(s, texture)) => {
                    let t = texture.get_or_insert_with(|| {
                        ui.ctx().load_texture(
                            relative,
                            s.rgba.clone(),
                            egui::TextureOptions::NEAREST,
                        )
                    });
                    draw_preview(ui, s, t, dt);
                }
                Ok(Media::Sound(s)) => {
                    s.draw(ui, studio, relative);
                }
                Err(e) => {
                    ui.colored_label(ui.visuals().error_fg_color, e.as_str());
                }
            }
        });
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use engine_audio::decode_audio;
    use std::fs;
    #[test]
    fn stale_project_loop_save_keeps_the_unsaved_range_and_history() {
        use crate::state::studio_history_tests::{
            preview_before_upgrade, upgrade_in_another_window,
        };
        let (project, mut studio) = preview_before_upgrade();
        let root = project.path();
        let rel = "pond.wav";
        let path = root.join(rel);
        let sound = encode_wav(&[0.0; 8], 2, 8000);
        fs::write(&path, &sound).unwrap();
        let (_, draft) = LoopPanel::load(root, rel).unwrap();
        studio.loop_drafts.insert(rel.into(), draft);
        upgrade_in_another_window(root);
        let draft = studio.loop_drafts.get_mut(rel).unwrap();
        draft.edit(0, 2, true);
        draft.finish_drag();
        let reason = LoopPanel::save_loop(&mut studio, rel).unwrap_err();
        assert!(reason.contains("upgrade.generation_changed"), "{reason}");
        assert_eq!(fs::read(&path).unwrap(), sound);
        assert!(!path.with_added_extension("meta.json").exists());
        let draft = studio.loop_drafts.get_mut(rel).unwrap();
        assert!(draft.dirty());
        assert_eq!(draft.range(), [2, 4]);
        draft.undo().unwrap();
        assert_eq!(draft.range(), [0, 4]);
    }

    #[test]
    fn trash_keeps_unsaved_loop_points_and_their_history_in_the_tab() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let rel = "sounds/pond.wav";
        let src = root.join(rel);
        fs::create_dir_all(src.parent().unwrap()).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&root.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        fs::write(&src, encode_wav(&[0.0; 8], 2, 8000)).unwrap();
        studio.open_project_directory(root).unwrap();
        studio.open_project_file(rel);
        let (_, mut draft) = LoopPanel::load(root, rel).unwrap();
        draft.edit(0, 2, true);
        draft.finish_drag();
        studio.loop_drafts.insert(rel.into(), draft);
        assert!(studio.is_project_path_dirty(rel));
        let result = studio.trash_project_file(rel);
        if result.is_ok() {
            studio.undo_file_operation().unwrap();
        }
        assert!(studio.is_project_path_dirty(rel), "lost the loop edit");
        assert!(result.is_err());
        assert!(src.is_file());
        assert_eq!(studio.loop_drafts[rel].range(), [2, 4]);
        studio.undo().unwrap();
        assert_eq!(studio.loop_drafts[rel].range(), [0, 4]);
        studio.trash_project_file(rel).unwrap();
        assert!(!src.exists());
    }

    #[test]
    fn discard_refuses_changed_loop_recovery_and_keeps_the_close_prompt() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let rel = track(root, None);
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&root.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        studio.open_project_directory(root).unwrap();
        studio.open_project_file(rel);
        let index = studio.files.active_tab;
        let (_, mut draft) = LoopPanel::load(root, rel).unwrap();
        draft.set([1, 3]).unwrap();
        let revision = draft.revision();
        studio.loop_drafts.insert(rel.into(), draft);
        studio.tick_autosave(61.0);
        let metadata = Path::new(rel).with_added_extension("meta.json");
        let recovery = engine_scene::document::autosave_path_for(&metadata);
        let replacement = r#"{"loop_start_samples":2,"loop_end_samples":4}"#;
        let path = root.join(&recovery);
        assert_ne!(fs::read_to_string(&path).unwrap(), replacement);
        studio.request_close_tab(index);
        assert_eq!(studio.files.pending_close_dirty_tab, Some(index));
        fs::write(&path, replacement).unwrap();
        studio.force_discard_and_close_tab(index);

        assert_eq!(studio.files.pending_close_dirty_tab, Some(index));
        assert_eq!(studio.files.active_tab, index);
        assert_eq!(studio.files.open_tabs[index].canonical_path(), rel);
        assert!(studio.is_project_path_dirty(rel));
        let held = &studio.loop_drafts[rel];
        assert_eq!(held.revision(), revision);
        assert_eq!(held.range(), [1, 3]);
        assert_eq!(held.history(), (1, 0));
        assert_eq!(fs::read_to_string(path).unwrap(), replacement);
        assert!(!root.join(metadata).exists());
        let banner = studio.last_error_banner.as_deref().unwrap();
        assert!(banner.contains(recovery.to_str().unwrap()), "{banner}");
        assert!(banner.contains("Preserve the replacement"), "{banner}");
    }

    #[test]
    fn a_visible_loop_reopens_after_discard_and_undo_checks_the_saved_baseline() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let rel = track(root, None);
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&root.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        studio.open_project_directory(root).unwrap();
        studio.open_project_file(rel);
        let mut preview = MediaPreview::default();
        let ctx = egui::Context::default();
        let mut show = |studio: &mut StudioState| {
            let mut out = ctx.run_ui(Default::default(), |ui| {
                preview.show(ui, studio, rel, ProjectItemKind::Sound, 0.0);
            });
            out.textures_delta.clear();
        };
        show(&mut studio);
        studio
            .loop_drafts
            .get_mut(rel)
            .unwrap()
            .set([1, 3])
            .unwrap();
        studio.loop_drafts.discard(rel, false).unwrap();
        assert!(!studio.loop_drafts.contains_key(rel));
        show(&mut studio);
        assert_eq!(studio.loop_drafts[rel].range(), [0, 4]);
        studio.undo().unwrap();
        assert_eq!(studio.loop_drafts[rel].range(), [1, 3]);

        let index = studio
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == rel)
            .unwrap();
        studio.force_discard_and_close_tab(index);
        assert!(!studio.loop_drafts.contains_key(rel));
        fs::write(
            root.join(rel).with_added_extension("meta.json"),
            r#"{"volume_db":-2}"#,
        )
        .unwrap();
        studio.open_project_file(rel);
        show(&mut studio);
        assert_eq!(studio.loop_drafts[rel].history(), (0, 0));
    }

    #[test]
    fn discard_undo_follows_a_rename_and_never_transfers_to_a_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let rel = track(root, None);
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&root.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        studio.open_project_directory(root).unwrap();
        let reopen = |studio: &mut StudioState, path: &str| {
            studio
                .loop_drafts
                .open(path, || LoopPanel::load(root, path).unwrap().1);
        };
        reopen(&mut studio, rel);
        studio
            .loop_drafts
            .get_mut(rel)
            .unwrap()
            .set([1, 3])
            .unwrap();
        studio.loop_drafts.discard(rel, false).unwrap();
        let moved = studio.rename_project_file(rel, "chime").unwrap();
        track(root, None);
        reopen(&mut studio, rel);
        assert_eq!(studio.loop_drafts[rel].history(), (0, 0));
        reopen(&mut studio, &moved);
        let draft = studio.loop_drafts.get_mut(&moved).unwrap();
        assert!(draft.undo().is_some());
        assert_eq!(draft.range(), [1, 3]);
        studio.loop_drafts.discard(&moved, false).unwrap();
        studio.trash_project_file(&moved).unwrap();
        fs::copy(root.join(rel), root.join(&moved)).unwrap();
        reopen(&mut studio, &moved);
        assert_eq!(studio.loop_drafts[&moved].history(), (0, 0));
    }

    #[test]
    fn unsaved_loop_points_are_autosaved_recovered_and_cleared_by_save_or_discard() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let rel = "sounds/pond.wav";
        let src = root.join(rel);
        fs::create_dir_all(src.parent().unwrap()).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&root.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        fs::write(&src, encode_wav(&[0.0; 8], 2, 8000)).unwrap();
        studio.open_project_directory(root).unwrap();
        studio.open_project_file(rel);
        let (_, mut draft) = LoopPanel::load(root, rel).unwrap();
        draft.edit(0, 1, true);
        draft.edit(0, 2, true);
        draft.finish_drag();
        assert!(draft.dirty());
        studio.loop_drafts.insert(rel.into(), draft);
        assert!(!studio.undo.is_dirty());
        studio.tick_autosave(61.0);
        let sidecar =
            engine_scene::document::autosave_path_for(&src.with_added_extension("meta.json"));
        assert!(sidecar.is_file(), "dirty loop points need a recovery file");

        // Reopened after a crash: the loop comes back unsaved; Discard forgets it.
        let (_, mut again) = LoopPanel::load(root, rel).unwrap();
        assert!(again.recover());
        assert_eq!(again.range(), [2, 4]);
        assert!(again.dirty());
        again.discard();
        assert!(!sidecar.exists());
        let (_, mut fresh) = LoopPanel::load(root, rel).unwrap();
        assert!(!fresh.recover());

        // Saving clears it too.
        studio.tick_autosave(61.0);
        assert!(sidecar.is_file());
        studio.loop_drafts.get_mut(rel).unwrap().save().unwrap();
        assert!(!sidecar.exists());
    }

    #[test]
    fn loop_history_stays_in_its_tab_and_survives_files_rename_save_and_reopen() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("studio-audio-history-{}", std::process::id()));
        let original = "sounds/pond.wav";
        let renamed = "sounds/creek.wav";
        let src = root.join(original);
        let dst = root.join(renamed);
        fs::create_dir_all(src.parent().unwrap()).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&root.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        fs::write(&src, encode_wav(&[0.0; 8], 2, 8000)).unwrap();
        let meta = src.with_added_extension("meta.json");
        let new_meta = dst.with_added_extension("meta.json");
        fs::write(&meta, r#"{"volume_db":-2}"#).unwrap();
        studio.open_project_directory(&root).unwrap();
        studio
            .place_prefab_at("npc.villager", glam::Vec2::ZERO)
            .unwrap();
        let map_before = studio.doc.clone();
        studio.open_project_file(original);
        let (_, mut draft) = LoopPanel::load(&root, original).unwrap();
        draft.edit(0, 1, true);
        draft.edit(0, 2, true);
        draft.finish_drag();
        studio.loop_drafts.insert(original.into(), draft);
        assert_eq!(studio.document_history_counts(), (1, 0));
        assert_eq!(studio.document_history_labels(), ["Edit loop points"]);
        studio.undo().unwrap();
        assert_eq!(studio.loop_drafts[original].range(), [0, 4]);
        assert_eq!(studio.undo().unwrap(), None);
        assert_eq!(studio.doc, map_before);
        studio.redo().unwrap();
        assert_eq!(studio.loop_drafts[original].range(), [2, 4]);

        fs::write(&new_meta, "occupied").unwrap();
        assert!(studio.rename_project_file(original, "creek").is_err());
        assert!(src.is_file() && meta.is_file() && !dst.exists());
        assert_eq!(fs::read_to_string(&new_meta).unwrap(), "occupied");
        fs::remove_file(&new_meta).unwrap();
        assert_eq!(
            studio.rename_project_file(original, "creek").unwrap(),
            renamed
        );
        assert!(studio.is_project_path_dirty(renamed));
        assert!(new_meta.is_file() && !meta.exists());
        fs::write(&meta, "external file").unwrap();
        assert!(studio.undo_file_operation().is_err());
        assert!(dst.is_file() && new_meta.is_file());
        fs::remove_file(&meta).unwrap();
        studio.undo_file_operation().unwrap();
        assert!(studio.is_project_path_dirty(original));
        assert!(meta.is_file() && !new_meta.exists());
        studio.rename_project_file(original, "creek").unwrap();
        studio
            .confirm_save_and_close_tab(studio.files.active_tab)
            .unwrap();
        let saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&new_meta).unwrap()).unwrap();
        assert_eq!(saved["volume_db"], -2);
        let mut reopened = StudioState::new_with_sample();
        reopened.open_project_directory(&root).unwrap();
        reopened.open_project_file(renamed);
        assert_eq!(
            reopened.files.open_tabs[reopened.files.active_tab].canonical_path(),
            renamed
        );
        assert_eq!(
            LoopPanel::load(&root, renamed).unwrap().0.sound.loop_frames,
            Some((2, 4))
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn loop_preview_and_saved_runtime_sidecar_use_identical_stereo_frame_bounds() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        let name = format!("studio-loop-{}.wav", std::process::id());
        let p = dir.join(&name);
        fs::write(
            &p,
            encode_wav(&[0., 0.25, 0.5, -0.5, -0.25, 0.75, 0., 0.], 2, 8000),
        )
        .unwrap();
        let side = p.with_added_extension("meta.json");
        fs::write(
            &side,
            r#"{"volume_db":-2,"project_tag":"stream","loop_start_secs":0}"#,
        )
        .unwrap();
        let (panel, mut draft) = LoopPanel::load(&dir, &name).unwrap();
        draft.set([1, 3]).unwrap();
        let asset = panel.preview_asset(&draft).unwrap();
        let decoded = decode_audio(&asset.bytes, asset.format, asset.loop_meta.as_ref()).unwrap();
        assert_eq!((decoded.channels, decoded.frames()), (2, 2));
        for (a, b) in decoded.samples.iter().zip(&panel.sound.samples[2..6]) {
            assert!((a - b).abs() < 0.0001);
        }
        draft.save().unwrap();
        let json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&side).unwrap()).unwrap();
        assert_eq!(json["project_tag"], "stream");
        assert_eq!(json["volume_db"], -2);
        assert!(json.get("loop_start_secs").is_none());
        assert_eq!(
            LoopPanel::load(&dir, &name).unwrap().0.sound.loop_frames,
            Some((1, 3))
        );
        draft.edit(0, 3, false);
        assert!(draft.save().is_err());
        draft.set([1, 2]).unwrap();
        fs::write(&side, "{}").unwrap();
        assert!(draft.save().is_err());
        assert_eq!(fs::read_to_string(&side).unwrap(), "{}");
        fs::remove_file(side).unwrap();
        fs::remove_file(p).unwrap();
    }
    /// The project `dir` with a two-frame track `sounds/bell.wav` and, unless `None`, its
    /// metadata made by `side` at the path it is given.
    fn track(dir: &Path, side: Option<Make>) -> &'static str {
        let rel = "sounds/bell.wav";
        fs::create_dir_all(dir.join("sounds")).unwrap();
        fs::write(dir.join(rel), encode_wav(&[0.0; 8], 2, 8000)).unwrap();
        if let Some(side) = side {
            side(&dir.join(rel).with_added_extension("meta.json"));
        }
        rel
    }

    /// Makes a track's metadata at the path it is given.
    type Make<'a> = &'a dyn Fn(&Path);

    /// Metadata of exactly export's 1 MiB limit: a real loop sidecar padded with spaces.
    fn at_limit(side: &Path) {
        let mut text = String::from(r#"{"volume_db":-2}"#);
        let limit = engine_sprite_import::MAX_RECIPE_BYTES;
        text.extend(std::iter::repeat_n(' ', limit - text.len()));
        fs::write(side, text).unwrap();
    }

    /// Metadata one byte over export's limit, which takes no disk space.
    fn over_limit(side: &Path) {
        let len = u64::try_from(engine_sprite_import::MAX_RECIPE_BYTES).unwrap() + 1;
        fs::File::create(side).unwrap().set_len(len).unwrap();
    }

    /// The loop tab reads a track's metadata as export reads it: bounded by export's limit and
    /// refused where export refuses it, in export's words, so the tab and export agree. Missing,
    /// good and at-limit metadata load as before; metadata that does not parse or is not UTF-8
    /// is refused as before. The symlinked and unreadable metadata are Unix only: `std` makes a
    /// file unreadable only through Unix mode bits, and a link elsewhere needs a privilege a test
    /// cannot count on.
    #[test]
    fn the_loop_tab_reads_metadata_as_export_does() {
        use engine_sprite::project::export::sound_sidecar_refusal;
        #[cfg(unix)]
        use std::os::unix::fs::{PermissionsExt, symlink};
        let side = "sounds/bell.wav.meta.json";
        let loads: [(&str, Option<Make>, f32); 3] = [
            ("missing", None, 1.0),
            (
                "good",
                Some(&|p| fs::write(p, r#"{"volume_db":-2}"#).unwrap()),
                0.794_328_2,
            ),
            ("at the limit", Some(&at_limit), 0.794_328_2),
        ];
        for (what, make, gain) in loads {
            let dir = tempfile::tempdir().unwrap();
            let rel = track(dir.path(), make);
            let (panel, _) = LoopPanel::load(dir.path(), rel).expect(what);
            assert!((panel.sound.gain - gain).abs() < 1e-6, "{what}");
            assert_eq!(sound_sidecar_refusal(dir.path(), rel), None, "{what}");
        }
        #[cfg(unix)]
        let dir = tempfile::tempdir().unwrap();
        #[cfg(unix)]
        let real = dir.path().join("loop.json");
        #[cfg(unix)]
        fs::write(&real, r#"{"volume_db":-2}"#).unwrap();
        #[cfg(unix)]
        let link = |p: &Path| symlink(&real, p).unwrap();
        let refused: Vec<(&str, Make, String)> = vec![
            (
                "malformed",
                &|p| fs::write(p, "{ x").unwrap(),
                format!("{side}: key must be a string at line 1 column 3"),
            ),
            (
                "not UTF-8",
                &|p| fs::write(p, [0xff, 0xfe]).unwrap(),
                format!("{side}: expected value at line 1 column 1"),
            ),
            (
                "over the limit",
                &over_limit,
                format!("{side} exceeds the 1048576-byte sprite import limit"),
            ),
            (
                "a folder",
                &|p| fs::create_dir(p).unwrap(),
                format!("missing or invalid sprite file: {side}"),
            ),
            #[cfg(unix)]
            (
                "a symlink",
                &link,
                format!("sprite project paths may not contain symlinks: {side}"),
            ),
            #[cfg(unix)]
            (
                "unreadable",
                &|p| {
                    fs::write(p, "{}").unwrap();
                    fs::set_permissions(p, fs::Permissions::from_mode(0o000)).unwrap();
                },
                format!("{side}: Permission denied (os error 13)"),
            ),
        ];
        for (what, make, words) in refused {
            let dir = tempfile::tempdir().unwrap();
            let rel = track(dir.path(), Some(make));
            assert_eq!(
                LoopPanel::load(dir.path(), rel).err(),
                Some(words.clone()),
                "{what}"
            );
            assert_eq!(
                sound_sidecar_refusal(dir.path(), rel),
                Some(words),
                "{what}"
            );
            #[cfg(unix)]
            {
                let p = dir.path().join(side);
                if p.is_file() && !p.is_symlink() {
                    fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
                }
            }
        }
    }

    /// Saving checks the metadata on disk through the same bounded read: metadata grown over the
    /// limit since the tab opened is refused without reading it in full, nothing is written, and
    /// the unsaved loop points stay. Restoring the file lets the save go through; removing
    /// over-limit metadata lets the tab open again.
    #[test]
    fn saving_and_reopening_read_metadata_as_export_does() {
        let dir = tempfile::tempdir().unwrap();
        let good = r#"{"volume_db":-2}"#;
        let rel = track(dir.path(), Some(&|p| fs::write(p, good).unwrap()));
        let side = dir.path().join(rel).with_added_extension("meta.json");
        let (_, mut draft) = LoopPanel::load(dir.path(), rel).unwrap();
        draft.edit(0, 1, false);
        over_limit(&side);
        assert_eq!(
            draft.save().err().as_deref(),
            Some("sounds/bell.wav.meta.json exceeds the 1048576-byte sprite import limit")
        );
        let len = u64::try_from(engine_sprite_import::MAX_RECIPE_BYTES).unwrap() + 1;
        assert_eq!(fs::metadata(&side).unwrap().len(), len, "nothing written");
        assert!(draft.dirty() && draft.range() == [1, 4], "the edit stays");
        fs::write(&side, good).unwrap();
        draft.save().unwrap();
        assert!(!draft.dirty());
        let saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&side).unwrap()).unwrap();
        assert_eq!(saved["loop_start_samples"], 1);

        over_limit(&side);
        assert!(LoopPanel::load(dir.path(), rel).is_err());
        fs::remove_file(&side).unwrap();
        let (panel, draft) = LoopPanel::load(dir.path(), rel).unwrap();
        assert_eq!((panel.sound.loop_frames, draft.original()), (None, None));
    }

    /// The most export reads of a sound, and so of a track the loop tab opens.
    const TRACK_LIMIT: u64 = 64 << 20;

    /// Makes `rel` in `dir` a sparse file of `len` bytes, which takes no disk space.
    fn sparse_track(dir: &Path, rel: &str, len: u64) {
        let p = dir.join(rel);
        fs::remove_file(&p).unwrap();
        fs::File::create(p).unwrap().set_len(len).unwrap();
    }

    /// The loop tab reads the track itself as export reads it: bounded by export's 64 MiB limit
    /// and refused where export refuses it, in export's words (`export::over_cap` and
    /// `export::unreadable`, which preflight and validation report). A good track loads as
    /// before, and a track at the limit is judged by its decoder as before. The symlinked and
    /// unreadable tracks are Unix only, for the reason given on
    /// `the_loop_tab_reads_metadata_as_export_does`.
    #[test]
    fn the_loop_tab_reads_the_track_as_export_does() {
        use engine_sprite::project::export::{AUDIO_ASSET, over_cap, unreadable};
        #[cfg(unix)]
        use std::os::unix::fs::{PermissionsExt, symlink};
        let dir = tempfile::tempdir().unwrap();
        let rel = track(dir.path(), None);
        let (panel, draft) = LoopPanel::load(dir.path(), rel).unwrap();
        assert_eq!((panel.sound.frames(), draft.range()), (4, [0, 4]));
        assert_eq!(unreadable(dir.path(), rel), None);

        sparse_track(dir.path(), rel, TRACK_LIMIT);
        assert_eq!(over_cap(dir.path(), rel, AUDIO_ASSET), None, "at the limit");
        assert_eq!(
            LoopPanel::load(dir.path(), rel).err().as_deref(),
            Some("WAV decode error: Ill-formed WAVE file: no RIFF tag found"),
            "at the limit, the decoder judges it as before"
        );

        let limit = format!("{rel} exceeds the 67108864-byte sprite import limit");
        // One byte over, and past 2^32: each is refused after reading at most the limit plus
        // one byte, however large the file.
        for len in [TRACK_LIMIT + 1, (1 << 32) + 1] {
            let dir = tempfile::tempdir().unwrap();
            track(dir.path(), None);
            sparse_track(dir.path(), rel, len);
            assert_eq!(
                LoopPanel::load(dir.path(), rel).err(),
                Some(limit.clone()),
                "{len}"
            );
            assert_eq!(
                over_cap(dir.path(), rel, AUDIO_ASSET),
                Some((len, TRACK_LIMIT))
            );
        }

        let refused: Vec<(&str, Make, String)> = vec![
            (
                "missing",
                &|p| fs::remove_file(p).unwrap(),
                format!("missing or invalid sprite file: {rel}"),
            ),
            (
                "a folder",
                &|p| {
                    fs::remove_file(p).unwrap();
                    fs::create_dir(p).unwrap();
                },
                format!("missing or invalid sprite file: {rel}"),
            ),
            #[cfg(unix)]
            (
                "a symlink",
                &|p| {
                    let real = p.with_file_name("real.wav");
                    fs::rename(p, &real).unwrap();
                    symlink(real, p).unwrap();
                },
                format!("sprite project paths may not contain symlinks: {rel}"),
            ),
            #[cfg(unix)]
            (
                "unreadable",
                &|p| fs::set_permissions(p, fs::Permissions::from_mode(0o000)).unwrap(),
                format!("{rel}: Permission denied (os error 13)"),
            ),
        ];
        for (what, make, words) in refused {
            let dir = tempfile::tempdir().unwrap();
            track(dir.path(), None);
            let p = dir.path().join(rel);
            make(&p);
            assert_eq!(
                LoopPanel::load(dir.path(), rel).err(),
                Some(words.clone()),
                "{what}"
            );
            assert_eq!(
                unreadable(dir.path(), rel),
                Some(words),
                "{what}: export's words"
            );
            #[cfg(unix)]
            if p.is_file() && !p.is_symlink() {
                fs::set_permissions(&p, fs::Permissions::from_mode(0o644)).unwrap();
            }
        }
    }

    /// Opening a track that grew over the limit shows the refusal in the tab, keeps the unsaved
    /// loop points Studio holds for it, and writes nothing: neither the track nor its metadata
    /// changes. Restoring the track reopens it with those points, and saving them goes through.
    #[test]
    fn a_track_over_the_limit_is_refused_in_the_tab_and_the_held_loop_stays() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let good = r#"{"volume_db":-2}"#;
        let rel = track(root, Some(&|p| fs::write(p, good).unwrap()));
        let side = root.join(rel).with_added_extension("meta.json");
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&root.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        studio.open_project_directory(root).unwrap();
        let mut preview = MediaPreview::default();
        let ctx = egui::Context::default();
        let show = |preview: &mut MediaPreview, studio: &mut StudioState| {
            let mut out = ctx.run_ui(Default::default(), |ui| {
                preview.show(ui, studio, rel, ProjectItemKind::Sound, 0.0);
            });
            out.textures_delta.clear();
        };
        show(&mut preview, &mut studio);
        assert!(matches!(preview.loaded, Some(Ok(Media::Sound(_)))));
        studio.loop_drafts.get_mut(rel).unwrap().edit(0, 1, false);

        preview.leave();
        let bytes = fs::read(root.join(rel)).unwrap();
        sparse_track(root, rel, TRACK_LIMIT + 1);
        show(&mut preview, &mut studio);
        assert_eq!(
            preview
                .loaded
                .as_ref()
                .and_then(|l| l.as_ref().err())
                .map(String::as_str),
            Some("sounds/bell.wav exceeds the 67108864-byte sprite import limit")
        );
        let held = &studio.loop_drafts[rel];
        assert!(
            held.dirty() && held.range() == [1, 4],
            "the unsaved loop stays"
        );
        assert_eq!(fs::metadata(root.join(rel)).unwrap().len(), TRACK_LIMIT + 1);
        assert_eq!(fs::read_to_string(&side).unwrap(), good, "nothing written");

        preview.leave();
        fs::write(root.join(rel), bytes).unwrap();
        show(&mut preview, &mut studio);
        assert!(matches!(preview.loaded, Some(Ok(Media::Sound(_)))));
        let held = studio.loop_drafts.get_mut(rel).unwrap();
        assert_eq!(held.range(), [1, 4], "reopened with the held loop");
        held.save().unwrap();
        let saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&side).unwrap()).unwrap();
        assert_eq!(saved["loop_start_samples"], 1);
    }
}
