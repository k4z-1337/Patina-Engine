//! Desktop PNG/Aseprite import. The wizard previews the exact decoded bytes it later saves.
use std::fs;
use std::path::{Path, PathBuf};

use egui::{ColorImage, Pos2, Rect, TextureHandle, TextureOptions, Ui, vec2};
use engine_assets::{AssetServer, ImageAsset};
use engine_sprite::{AnimationPlayer, AnimationSet, AsepriteSheet, AsepriteTag, PlayDirection};

use crate::StudioState;
use crate::project_files::{LeftRailMode, ProjectFileEntry, ProjectItemKind};

pub(crate) struct ImportedSprite {
    filename: String,
    png: Vec<u8>,
    json: Option<String>,
    pub(crate) rgba: ColorImage,
    animations: Option<(AnimationSet, AnimationPlayer)>,
    ticks: f32,
}

impl ImportedSprite {
    pub(crate) fn load(png: &Path, json: Option<&Path>) -> Result<Self, String> {
        let png_name = png
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("Select a PNG file")?;
        let png_bytes = fs::read(png).map_err(|e| format!("{}: {e}", png.display()))?;
        let image = ImageAsset::from_png_bytes(&png_bytes).map_err(|e| e.to_string())?;
        let size = [image.width, image.height];
        if size.iter().any(|&n| n > 2048) {
            return Err("PNG exceeds the WebGL2 2048 px texture limit".into());
        }
        let rgba =
            ColorImage::from_rgba_unmultiplied([size[0] as usize, size[1] as usize], &image.rgba8);
        let mut filename = png_name.to_owned();
        let json = json
            .map(fs::read_to_string)
            .transpose()
            .map_err(|e| e.to_string())?;
        let mut animations = None;
        if let Some(raw) = &json {
            let mut sheet = AsepriteSheet::parse(raw).map_err(|e| e.to_string())?;
            if sheet.image_size.is_some_and(|s| s.to_array() != size)
                || sheet.frames.iter().any(|f| {
                    f.rect.width == 0
                        || f.rect.height == 0
                        || f.rect
                            .x
                            .checked_add(f.rect.width)
                            .is_none_or(|v| v > size[0])
                        || f.rect
                            .y
                            .checked_add(f.rect.height)
                            .is_none_or(|v| v > size[1])
                })
            {
                return Err("Aseprite frame or atlas dimensions do not match this PNG".into());
            }
            if let Some(name) = &sheet.image {
                filename.clone_from(name);
            }
            if sheet.tags.is_empty() {
                sheet.tags.push(AsepriteTag {
                    name: "All frames".into(),
                    from: 0,
                    to: sheet.frames.len() - 1,
                    direction: PlayDirection::Forward,
                    repeat: None,
                    data: None,
                });
            }
            let mut assets = AssetServer::new("");
            let set = AnimationSet::from_sheet(sheet, assets.insert(image), &Default::default());
            let set_handle = assets.insert(set.clone());
            let mut player = AnimationPlayer::new(set_handle).with_clip(&set.clips()[0].name);
            player.resolve(&set);
            animations = Some((set, player));
        }
        if !safe_png_name(&filename) {
            return Err(
                "The sprite image name must be a PNG basename in the sheet directory".into(),
            );
        }
        Ok(Self {
            filename,
            png: png_bytes,
            json,
            rgba,
            animations,
            ticks: 0.,
        })
    }

    fn clip(&mut self, name: &str) {
        if let Some((set, player)) = &mut self.animations {
            player.replay(name);
            player.resolve(set);
            self.ticks = 0.;
        }
    }

    fn advance(&mut self, dt: f32) {
        if let Some((set, player)) = &mut self.animations {
            self.ticks += dt.clamp(0., 0.25) * 60.;
            while self.ticks >= 1. {
                self.ticks -= 1.;
                player.tick(set, 60.);
                player.drain_events().for_each(drop);
            }
        }
    }

    /// A unique directory reserves both destination names. On failure only files from this
    /// import are removed. A second import never replaces an existing pair.
    fn install(&self, project: &Path) -> Result<String, String> {
        let stem = Path::new(&self.filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("Invalid PNG basename")?;
        let sprites = project.join("sprites");
        fs::create_dir_all(&sprites).map_err(|e| e.to_string())?;
        let dir = sprites.join(stem);
        fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let image = dir.join(&self.filename);
        let metadata = image.with_extension("json");
        if let Err(e) = fs::write(&image, &self.png).and_then(|()| {
            if let Some(s) = &self.json {
                fs::write(&metadata, s)
            } else {
                Ok(())
            }
        }) {
            let _ = fs::remove_file(&image);
            if self.json.is_some() {
                let _ = fs::remove_file(&metadata);
            }
            let _ = fs::remove_dir(&dir);
            return Err(e.to_string());
        }
        Ok(format!("sprites/{stem}/{}", self.filename))
    }
}

fn safe_png_name(name: &str) -> bool {
    !name.starts_with('.')
        && !name.contains(['/', '\\', ':'])
        && Path::new(name)
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("png"))
}

impl SpriteImportWizard {
    /// After Discard: forget the source panel's views of dropped sprite drafts.
    pub(crate) fn forget_dropped(&mut self, drafts: &engine_sprite::project::SpriteDrafts) {
        self.source_panel.forget_dropped(drafts);
    }
}

#[derive(Default)]
pub(crate) struct SpriteImportWizard {
    source_panel: super::sprite_author::Panel,
    legacy: bool,
    pub open: bool,
    png: String,
    json: String,
    sprite: Option<ImportedSprite>,
    texture: Option<TextureHandle>,
    error: Option<String>,
}
impl SpriteImportWizard {
    fn reload(&mut self) {
        self.texture = None;
        let parsed = ImportedSprite::load(
            Path::new(&self.png),
            (!self.json.is_empty()).then(|| Path::new(&self.json)),
        );
        match parsed {
            Ok(s) => {
                self.error = None;
                self.sprite = Some(s);
            }
            Err(e) => {
                self.error = Some(e);
                self.sprite = None;
            }
        }
    }

    fn drop_paths(&mut self, paths: &[PathBuf]) {
        let dropped_png = paths
            .iter()
            .find(|p| p.extension().is_some_and(|s| s.eq_ignore_ascii_case("png")));
        let dropped_json = paths.iter().find(|p| {
            p.extension()
                .is_some_and(|s| s.eq_ignore_ascii_case("json"))
        });
        if dropped_png.is_none() && dropped_json.is_none() {
            return;
        }
        self.open = true;
        if let Some(p) = dropped_png {
            self.png = p.to_string_lossy().into_owned();
            self.json.clear();
            let adjacent = p.with_extension("json");
            if adjacent.is_file() {
                self.json = adjacent.to_string_lossy().into_owned();
            }
        }
        if let Some(p) = dropped_json {
            self.json = p.to_string_lossy().into_owned();
            if dropped_png.is_none() && (self.png.is_empty() || p.with_extension("png").is_file()) {
                self.png = p.with_extension("png").to_string_lossy().into_owned();
            }
        }
        self.reload();
    }

    pub fn show(
        &mut self,
        ctx: &egui::Context,
        studio: &mut StudioState,
        dt: f32,
        drop_world: Option<glam::Vec2>,
    ) {
        let paths = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|d| d.path().to_owned())
                .collect::<Vec<_>>()
        });
        if !paths.is_empty() {
            self.source_panel.position = drop_world
                .unwrap_or_else(|| {
                    if studio.view_3d_active() {
                        glam::Vec2::ZERO
                    } else {
                        studio.cursor_cell_center()
                    }
                })
                .to_array();
            let legacy = paths.iter().any(|p| {
                p.extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("json"))
                    && !p.to_string_lossy().ends_with(".sprite.json")
            }) || (paths.len() == 1
                && paths[0]
                    .extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("png"))
                && paths[0].with_extension("json").is_file());
            self.legacy = legacy;
            if legacy {
                self.drop_paths(&paths);
            } else {
                self.open = true;
                if let Some(root) = studio.files.project_root.clone()
                    && let Err(e) =
                        self.source_panel
                            .drop_files(&mut studio.sprite_drafts, &root, &paths)
                {
                    self.source_panel.error(e);
                }
            }
        }
        if !self.open {
            return;
        }
        let mut visible = true;
        egui::Window::new("Import sprite")
            .open(&mut visible)
            .vscroll(true)
            .default_width(570.)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.legacy, false, "Source import");
                    ui.selectable_value(&mut self.legacy, true, "Exported PNG + JSON");
                });
                if !self.legacy {
                    self.source_panel.draw(ui, studio, dt);
                    return;
                }
                ui.label("Drop a PNG and optional Aseprite JSON, or enter their paths.");
                ui.label("PNG");
                let changed_png = ui.text_edit_singleline(&mut self.png).changed();
                ui.label("Aseprite JSON");
                let changed_json = ui.text_edit_singleline(&mut self.json).changed();
                if changed_png || changed_json {
                    self.sprite = None;
                    self.texture = None;
                    self.error = None;
                }
                if ui.button("Preview").clicked() {
                    self.reload();
                }
                if let Some(s) = &mut self.sprite {
                    let texture = self.texture.get_or_insert_with(|| {
                        ctx.load_texture(
                            "sprite-import-preview",
                            s.rgba.clone(),
                            TextureOptions::NEAREST,
                        )
                    });
                    draw_preview(ui, s, texture, dt);
                    if let Some(project) = &studio.files.project_root {
                        if ui.button("Import into project").clicked() {
                            match s.install(project) {
                                Ok(path) => {
                                    let entry = ProjectFileEntry {
                                        rel_path: path.clone(),
                                        parent_folder: "Sprites".into(),
                                        display_name: s.filename.clone(),
                                        kind: ProjectItemKind::Sprite,
                                        placeable_prefab: None,
                                        library_version: None,
                                        is_missing: false,
                                    };
                                    studio.files.entries.insert(path.clone(), entry);
                                    studio.files.rail_mode = LeftRailMode::Files;
                                    studio.files.selected_row_key = Some(format!("file:{path}"));
                                    studio.files.expanded_folders.insert("Sprites".into());
                                    self.open = false;
                                }
                                Err(e) => self.error = Some(e),
                            }
                        }
                    } else {
                        ui.label("Open a project folder to import this sprite.");
                    }
                }
                if let Some(e) = &self.error {
                    ui.colored_label(ui.visuals().error_fg_color, e);
                }
            });
        if !visible || !self.open {
            let panel = std::mem::take(&mut self.source_panel);
            *self = Self {
                source_panel: panel,
                ..Default::default()
            };
        }
    }
}

pub(crate) fn draw_preview(ui: &mut Ui, s: &mut ImportedSprite, texture: &TextureHandle, dt: f32) {
    if let Some((set, player)) = &s.animations {
        let mut clip = player.clip().unwrap_or_default().to_owned();
        egui::ComboBox::from_label("Clip")
            .selected_text(&clip)
            .show_ui(ui, |ui| {
                for c in set.clips() {
                    ui.selectable_value(&mut clip, c.name.to_string(), c.name.as_ref());
                }
            });
        if player.clip() != Some(&clip) {
            s.clip(&clip);
        }
        if let Some((_, player)) = &mut s.animations {
            ui.horizontal(|ui| {
                if ui
                    .button(if player.paused { "Play" } else { "Pause" })
                    .clicked()
                {
                    player.paused = !player.paused;
                }
                if ui.button("Restart").clicked() {
                    player.replay(&clip);
                }
                if let Some(i) = player.current_frame() {
                    ui.label(format!("Frame {}", i + 1));
                }
            });
        }
        s.advance(dt);
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(16));
    }
    let full = texture.size_vec2();
    let frame = s
        .animations
        .as_ref()
        .and_then(|(set, p)| set.frame(p.current_frame()?));
    let (uv, trim, size, offset) = frame.map_or(
        (
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
            full,
            full,
            egui::Vec2::ZERO,
        ),
        |f| {
            let min = vec2(f.rect.x as f32, f.rect.y as f32);
            let trim = vec2(f.rect.width as f32, f.rect.height as f32);
            (
                Rect::from_min_max((min / full).to_pos2(), ((min + trim) / full).to_pos2()),
                trim,
                vec2(f.source_size.x as f32, f.source_size.y as f32),
                vec2(f.trim_offset.x, f.trim_offset.y),
            )
        },
    );
    let scale = (192. / size.max_elem().max(1.)).clamp(0.01, 8.);
    let (canvas, _) = ui.allocate_exact_size(size * scale, egui::Sense::hover());
    ui.painter().image(
        texture.id(),
        Rect::from_min_size(canvas.min + offset * scale, trim * scale),
        uv,
        egui::Color32::WHITE,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target")
                .join(format!(
                    "studio-sprite-{}-{}",
                    std::process::id(),
                    NEXT.fetch_add(1, Ordering::Relaxed)
                ));
            fs::create_dir_all(&path).unwrap();
            let mut png = Vec::new();
            {
                let mut encoder = png::Encoder::new(&mut png, 2, 1);
                encoder.set_color(png::ColorType::Rgba);
                encoder.set_depth(png::BitDepth::Eight);
                encoder
                    .write_header()
                    .unwrap()
                    .write_image_data(&[255, 0, 0, 255, 0, 255, 0, 255])
                    .unwrap();
            }
            fs::write(path.join("test.png"), png).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
    const JSON: &str = r#"{"meta":{"image":"hero.png","size":{"w":2,"h":1},"frameTags":[{"name":"walk","from":0,"to":1,"direction":"reverse"}]},"frames":{"z":{"frame":{"x":0,"y":0,"w":1,"h":1},"duration":50},"a":{"frame":{"x":1,"y":0,"w":1,"h":1},"duration":100}}}"#;

    #[test]
    fn drop_pair_uses_runtime_clip_order_and_preserves_animation_source_and_existing_files() {
        let f = Fixture::new();
        let png = f.0.join("test.png");
        let json = f.0.join("test.json");
        fs::write(&json, JSON).unwrap();
        let mut wizard = SpriteImportWizard::default();
        wizard.drop_paths(&[json.clone(), png.clone()]);
        let sprite = wizard.sprite.as_mut().unwrap();
        assert_eq!(sprite.rgba.size, [2, 1]);
        assert_eq!(
            sprite.animations.as_ref().unwrap().1.current_frame(),
            Some(1)
        );
        sprite.advance(0.101);
        assert_eq!(
            sprite.animations.as_ref().unwrap().1.current_frame(),
            Some(0)
        );
        sprite.clip("walk");
        assert_eq!(
            sprite.animations.as_ref().unwrap().1.current_frame(),
            Some(1)
        );
        assert_eq!(sprite.install(&f.0).unwrap(), "sprites/hero/hero.png");
        assert_eq!(
            fs::read_to_string(f.0.join("sprites/hero/hero.json")).unwrap(),
            JSON
        );
        assert_eq!(
            fs::read(f.0.join("sprites/hero/hero.png")).unwrap(),
            fs::read(&png).unwrap()
        );
        assert!(sprite.install(&f.0).is_err());
        assert_eq!(
            fs::read_to_string(f.0.join("sprites/hero/hero.json")).unwrap(),
            JSON
        );
    }

    #[test]
    fn project_reopen_and_files_rename_preserve_sheet_image_frame_order_and_undo() {
        let f = Fixture::new();
        let source = f.0.join("test.json");
        fs::write(&source, JSON).unwrap();
        let sprite = ImportedSprite::load(&f.0.join("test.png"), Some(&source)).unwrap();
        let original = sprite.install(&f.0).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .doc
            .save_to_path(&f.0.join("scenes/meadowbrook.scene.json"))
            .unwrap();
        studio.open_project_directory(&f.0).unwrap();
        studio.open_project_file(&original);
        assert_eq!(studio.undo().unwrap(), None);
        let renamed = studio.rename_project_file(&original, "walk").unwrap();
        assert_eq!(renamed, "sprites/hero/walk.png");
        let new_json = f.0.join(&renamed).with_extension("json");
        let expected = JSON.replace("hero.png", "walk.png");
        assert_eq!(fs::read_to_string(&new_json).unwrap(), expected);
        let mut reopened = StudioState::new_with_sample();
        reopened.open_project_directory(&f.0).unwrap();
        assert!(reopened.files.entries.contains_key(&renamed));
        reopened.open_project_file(&renamed);
        assert_eq!(
            reopened.files.open_tabs[reopened.files.active_tab].canonical_path(),
            renamed
        );
        let atlas = ImportedSprite::load(&f.0.join(&renamed), Some(&new_json)).unwrap();
        assert_eq!(atlas.animations.unwrap().1.current_frame(), Some(1));
        studio.undo_file_operation().unwrap();
        assert!(f.0.join(&original).is_file() && !new_json.exists());
        assert_eq!(
            fs::read_to_string(f.0.join(&original).with_extension("json")).unwrap(),
            JSON
        );
    }

    #[test]
    fn plain_png_imports_and_invalid_or_mismatched_metadata_clears_previous_preview() {
        let f = Fixture::new();
        let png = f.0.join("test.png");
        let json = f.0.join("test.json");
        let mut wizard = SpriteImportWizard::default();
        wizard.drop_paths(std::slice::from_ref(&png));
        let sprite = wizard.sprite.as_ref().unwrap();
        assert!(sprite.animations.is_none());
        assert_eq!(sprite.install(&f.0).unwrap(), "sprites/test/test.png");
        for raw in [
            "{}".into(),
            JSON.replace("hero.png", "../hero.png"),
            JSON.replace("\"x\":1", "\"x\":9"),
        ] {
            fs::write(&json, raw).unwrap();
            wizard.drop_paths(std::slice::from_ref(&json));
            assert!(wizard.sprite.is_none());
            assert!(wizard.error.is_some());
        }
    }
}
