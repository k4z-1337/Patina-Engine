//! Project checks for a scene's assets, shared by Studio's Problems list and MCP's
//! `scene_validate`: imported sprites and tilemaps, LDtk entities' sprite references, and the
//! materials, sounds and images components name that export reads ([`ASSET_MISSING`]), and
//! material files that export refuses ([`MATERIAL_INVALID`]) or whose shader or texture is
//! missing ([`MATERIAL_FILE_MISSING`]), and files larger than export reads
//! ([`ASSET_TOO_LARGE`]), and destructibles' cooked structure files that their check refuses
//! ([`STRUCTURE_UNUSABLE`](engine_scene::preview::STRUCTURE_UNUSABLE)).
//!
//! An entity's `engine.sprite_source` / `engine.tile_source` names an Aseprite file or
//! `.sprite.json` that is imported when drawn. A broken import (missing file, bad settings, a
//! clip that no longer exists) used to show only as a blank entity. The check is the same one
//! MCP placement uses ([`crate::project::binding_sources`]), and its result is kept
//! until one of the files it read changes, so validating again is cheap.
use crate::project::export;
use engine_scene::document::Space;
use engine_scene::preview::{
    ASSET_MISSING, ASSET_TOO_LARGE, ASSET_UNREADABLE, MATERIAL_FILE_MISSING, MATERIAL_INVALID,
    ProblemDiagnostic, ProblemFinding, ProblemSeverity, ProblemSize, SOUND_SIDECAR_UNUSABLE,
    SceneValidator, ScriptCheck, TILESET_UNUSABLE, ValidationProblem, validate_scene,
};
use engine_scene::sprite_source::{self, SpriteSource, TileSource};
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument};
use engine_script::{CompileResult, CompiledBehavior};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// A file's modification time and size, or `None` if it is missing.
pub type Stamp = Option<(SystemTime, u64)>;

pub fn stamp(file: &Path) -> Stamp {
    let m = std::fs::metadata(file).ok()?;
    Some((m.modified().ok()?, m.len()))
}

/// A file changed this recently may change again within its timestamp's resolution without
/// its size changing, or may have been written while it was being read, so a stamp taken
/// then cannot prove the file unchanged later. The same window asset hot reload uses.
pub const SETTLE: Duration = engine_assets::HOT_RELOAD_SETTLE;

/// Whether every stamp in `files` is old enough, at `read_at`, to detect the next change.
pub fn settled(files: &[(PathBuf, Stamp)], read_at: SystemTime) -> bool {
    files.iter().all(|(_, t)| match t {
        Some((modified, _)) => read_at
            .duration_since(*modified)
            .is_ok_and(|age| age >= SETTLE),
        None => true,
    })
}

/// The files whose change could fix a failed import: the source, its import settings and the
/// folder holding them (which changes when a missing file appears).
pub fn failure_watch(root: &Path, source: &str) -> Vec<(PathBuf, Stamp)> {
    let source = root.join(source);
    let mut sidecar = source.clone().into_os_string();
    sidecar.push(".import.json");
    let mut watch = vec![source.clone(), PathBuf::from(sidecar)];
    if let Some(parent) = source.parent() {
        watch.push(parent.to_path_buf());
    }
    stamped(watch)
}

fn stamped(files: Vec<PathBuf>) -> Vec<(PathBuf, Stamp)> {
    files
        .into_iter()
        .map(|p| {
            let t = stamp(&p);
            (p, t)
        })
        .collect()
}

struct Checked<T> {
    files: Vec<(PathBuf, Stamp)>,
    settled: bool,
    result: T,
    used: bool,
}

/// The cached `entries[key]` if none of the files it read has changed since, else `run`'s
/// (the files it read, and its result), cached.
fn cached<T: Clone>(
    entries: &mut HashMap<String, Checked<T>>,
    key: String,
    run: impl FnOnce() -> (Vec<(PathBuf, Stamp)>, T),
) -> T {
    if let Some(e) = entries.get_mut(&key)
        && e.settled
        && e.files.iter().all(|(p, t)| stamp(p) == *t)
    {
        e.used = true;
        return e.result.clone();
    }
    let read_at = SystemTime::now();
    let (files, result) = run();
    let settled = settled(&files, read_at);
    entries.insert(
        key,
        Checked {
            files,
            settled,
            result: result.clone(),
            used: true,
        },
    );
    result
}

/// Cached import and structure checks for one project. Keep one across validations so
/// unchanged imports are not imported again, nor unchanged structures checked again.
#[derive(Default)]
pub struct ImportChecks {
    root: PathBuf,
    entries: HashMap<String, Checked<Option<String>>>,
    structures: HashMap<String, Checked<Result<u32, ProblemFinding>>>,
}

fn projection_problem(issue: export::ExportIssue, kind: Option<&'static str>) -> ValidationProblem {
    ValidationProblem {
        severity: ProblemSeverity::Error,
        entity: issue
            .entity
            .as_deref()
            .and_then(|v| v.parse().ok())
            .map(engine_scene::SceneEntityId),
        code: Some(issue.code),
        message: issue.message,
        finding: Some(ProblemFinding {
            code: issue.code.into(),
            path: issue.path,
            expected: issue.expected,
            got: issue.got,
            hint: issue.hint,
        }),
        asset_ref: issue.asset,
        diagnostic: None,
        asset_kind: kind,
        parameter: None,
        material: None,
        size: None,
    }
}

impl ImportChecks {
    /// Start a validation pass over the scene in `root`.
    pub fn begin(&mut self, root: &Path) {
        if self.root != root {
            self.entries.clear();
            self.structures.clear();
            root.clone_into(&mut self.root);
        }
        for e in self.entries.values_mut() {
            e.used = false;
        }
        for e in self.structures.values_mut() {
            e.used = false;
        }
    }

    /// Forget checks no reference used in this pass.
    pub fn finish(&mut self) {
        self.entries.retain(|_, e| e.used);
        self.structures.retain(|_, e| e.used);
    }

    /// The first error the check Studio's Play, MCP's `debug_session` and export stand
    /// destructible `id` with ([`engine_scene::destruction::cooked`]) finds in it, with settings
    /// `d`, placed at `place`, or else the bodies the 2D side view stands it as. Kept until the
    /// structure file or its folder changes, or the settings or placement do.
    #[cfg(feature = "destruction")]
    pub fn structure(
        &mut self,
        id: u64,
        d: &engine_scene::destruction::Destructible,
        place: Option<engine_scene::destruction::Placement2d>,
    ) -> Result<u32, ProblemFinding> {
        let Ok(settings) = serde_json::to_string(d) else {
            return Ok(0);
        };
        let key = format!("{id}\0{settings}\0{place:?}");
        let root = self.root.clone();
        cached(&mut self.structures, key, || {
            // An uncooked destructible's result turns on its settings alone.
            let mut watch = Vec::new();
            if !d.structure.is_empty() {
                let file = root.join(&d.structure);
                if let Some(parent) = file.parent() {
                    watch.push(parent.to_path_buf());
                }
                watch.insert(0, file);
            }
            let judged = match engine_scene::destruction::cooked(Some(&root), id, d, place) {
                Ok(def) => Ok(def.side_view_bodies_2d()),
                Err(findings) => findings
                    .into_iter()
                    .next()
                    .map(ProblemFinding::from)
                    .map_or(Ok(0), Err),
            };
            (stamped(watch), judged)
        })
    }

    /// Why `sprite` cannot be drawn, if it cannot.
    pub fn sprite(&mut self, sprite: &SpriteSource) -> Option<String> {
        let key = format!(
            "sprite\0{}\0{}\0{}",
            sprite.source, sprite.sheet, sprite.clip
        );
        let root = self.root.clone();
        self.check(key, &sprite.source, || {
            crate::project::binding_sources(&root, sprite)
        })
    }

    /// Why `tile` cannot be drawn, if it cannot.
    pub fn tile(&mut self, tile: &TileSource) -> Option<String> {
        let key = format!(
            "tile\0{}\0{}\0{}",
            tile.source, tile.frame, tile.include_hidden
        );
        let root = self.root.clone();
        self.check(key, &tile.source, || {
            crate::project::tile_sources(&root, tile)
        })
    }

    fn check(
        &mut self,
        key: String,
        source: &str,
        run: impl FnOnce() -> Result<Vec<String>, String>,
    ) -> Option<String> {
        let root = &self.root;
        cached(&mut self.entries, key, || match run() {
            Ok(files) => (
                stamped(files.into_iter().map(|f| root.join(f)).collect()),
                None,
            ),
            Err(error) => (failure_watch(root, source), Some(error)),
        })
    }
}

/// Read a menu effect with the same file limits as export and the same optional
/// loop metadata as the player's `AssetServer::load_audio`. Play decodes it on demand.
///
/// # Errors
/// The recording or its sidecar cannot be read inside this project, or the
/// sidecar fails the player's loop metadata parser.
pub fn menu_sound(root: &Path, path: &str) -> Result<engine_assets::AudioAsset, String> {
    let bytes = export::sound_bytes(root, path)?;
    let loop_meta = export::sound_sidecar_data(root, path)?.map(|sidecar| sidecar.meta);
    Ok(engine_assets::AudioAsset {
        path: path.to_owned(),
        bytes,
        format: menu_format(path),
        loop_meta,
    })
}

fn menu_format(path: &str) -> engine_assets::AudioFormat {
    if path.to_ascii_lowercase().ends_with(".wav") {
        engine_assets::AudioFormat::Wav
    } else {
        engine_assets::AudioFormat::OggVorbis
    }
}

#[cfg(feature = "sound-loop")]
pub(crate) fn check_menu_sound(path: &str, bytes: &[u8]) -> Result<(), String> {
    engine_audio::check_sfx(bytes, menu_format(path)).map_err(|e| e.to_string())
}

fn menu_sound_problems(
    root: &Path,
    doc: &SceneDocument,
    checks: &mut ImportChecks,
    out: &mut Vec<ValidationProblem>,
) {
    use engine_scene::{
        menu_cue_sounds::{FIELD, sounds},
        preview::MENU_SOUND_UNUSABLE,
    };
    let mut problem = |at: String, asset: Option<String>, reason: String| {
        let hint = "Map the cue to a playable WAV or Ogg Vorbis file inside the project.";
        out.push(ValidationProblem {
            code: Some(MENU_SOUND_UNUSABLE),
            severity: ProblemSeverity::Error,
            message: format!("{reason}. {hint}"),
            asset_kind: Some(export::AUDIO_ASSET),
            asset_ref: asset,
            finding: Some(ProblemFinding {
                code: MENU_SOUND_UNUSABLE.into(),
                path: format!("scene/properties/{at}"),
                expected: "a playable project sound".into(),
                got: reason,
                hint: hint.into(),
            }),
            diagnostic: None,
            entity: None,
            material: None,
            parameter: None,
            size: None,
        });
    };
    let mappings = match sounds(doc) {
        Ok(mappings) => mappings,
        Err(e) => return problem(FIELD.into(), None, e),
    };
    // Several captions can share a recording. Decode it once per pass even during
    // the settle window, when its stamp cannot yet be reused across passes.
    let mut checked = BTreeMap::new();
    for (cue, path) in &mappings {
        let error = checked.entry(path).or_insert_with(|| {
            cached(&mut checks.entries, format!("menu\0{path}"), || {
                let files = stamped(vec![
                    root.join(path),
                    root.join(export::sound_sidecar(path)),
                ]);
                let result = menu_sound(root, path);
                #[cfg(feature = "sound-loop")]
                let result = result.and_then(|asset| check_menu_sound(path, &asset.bytes));
                (files, result.err())
            })
        });
        if let Some(error) = error {
            let reason = format!("Game menu cue {cue:?} cannot play `{path}`: {error}");
            problem(format!("{FIELD}/{cue}"), Some(path.clone()), reason);
        }
    }
}

/// Everything Studio's Problems list shows for `doc`: [`validate_scene`] with `validators`
/// (Studio passes its registered validators, by default
/// [`engine_scene::starter::StarterSceneValidator`]), then, when the scene belongs to a project
/// at `root`, [`asset_problems`]. MCP's `scene_validate` calls this too.
///
/// Behavior scripts ([`engine_scene::preview::script_problems`]) and their parameter overrides
/// ([`engine_script::scene_play::param_validation`]): a script the host holds is judged by its
/// compiled copy `held` returns (Studio: the copy its Play registers; none in MCP). Any other
/// is missing unless it is a regular file in the project at `root`, which is read and compiled
/// as export reads and compiles it ([`crate::project::export::read_script`],
/// [`engine_script::scene_play::compiled_scripts`]). Layers drawn from their own tileset are
/// judged as export judges them ([`tileset_problems`]), from the map's folder in `place`.
pub fn scene_problems<'a>(
    place: ScenePlace<'_>,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    validators: &[&dyn SceneValidator],
    held: &dyn Fn(&str) -> Option<&'a CompileResult>,
    checks: &mut ImportChecks,
) -> Vec<ValidationProblem> {
    let mut problems = validate_scene(doc, registry, prefabs, validators);
    // The rest judges what only a 2D scene has (tiles, sprites, scripts, 2D physics), and what
    // export makes of it. A 3D scene is neither played nor exported yet: that is no fault of the
    // scene, so it is not reported as one.
    if doc.space().is_ok_and(|space| space == Space::ThreeD) {
        if let Some(root) = place.root.filter(|r| r.exists()) {
            model_problems(root, doc, registry, prefabs, &mut problems);
        }
        return problems;
    }
    if let Err(issue) = export::check_projection(doc, registry, prefabs) {
        problems.push(projection_problem(*issue, None));
    }
    let root = place.root.filter(|r| r.exists());
    let mut compiled = BTreeMap::new();
    let mut check = |used: &BTreeSet<String>| {
        let (known, disk) = project_scripts(root, used, held);
        compiled = disk;
        known
    };
    engine_scene::preview::script_problems(doc, registry, prefabs, &mut check, &mut problems);
    let behavior = |rel: &str| match held(rel) {
        Some(copy) => copy.artifact.as_ref(),
        None => compiled.get(rel),
    };
    engine_script::scene_play::param_validation(doc, registry, prefabs, &behavior, &mut problems);
    engine_script::camera::shake_validation(doc, registry, prefabs, &behavior, &mut problems);
    let tilesets = if let Some(root) = root {
        asset_problems(root, doc, registry, prefabs, checks, &mut problems);
        checked_images(root, place.folder, doc, &mut problems)
    } else {
        Vec::new()
    };
    tile_filter_problems_with_tilesets(doc, registry, prefabs, &tilesets, &mut problems);
    problems
}

/// The component of a 3D scene that draws a model file.
const MESH: &str = "engine.mesh3d";

/// One [`ASSET_MISSING`] problem for each entity of the 3D scene `doc` drawn from a model file
/// that the project at `root` does not have. Only looks for the file: `glb_inspect` reads it.
fn model_problems(
    root: &Path,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    out: &mut Vec<ValidationProblem>,
) {
    for (&id, rec) in &doc.entities {
        let Ok(resolved) = rec.resolve_components_in(Space::ThreeD, registry, prefabs) else {
            continue; // Reported by the built-in validator.
        };
        let text = |field: &str| resolved.get(MESH)?.get(field)?.as_str();
        // A built-in shape may keep the path of the model it replaced.
        let (Some("glb"), Some(path)) = (text("source"), text("glb")) else {
            continue;
        };
        if engine_scene::project_path::validate_rel(path).is_err()
            || export::asset_is_file(root, path)
        {
            continue;
        }
        out.push(ValidationProblem {
            severity: ProblemSeverity::Error,
            message: format!(
                "Entity #{}'s model `{path}` is missing. Restore the file, or choose another in the Inspector.",
                id.0
            ),
            entity: Some(id),
            asset_ref: Some(path.to_owned()),
            code: Some(ASSET_MISSING),
            diagnostic: None,
            asset_kind: Some("glb"),
            parameter: None,
            material: None,
            size: None,
            finding: None,
        });
    }
}

/// Check bindings without opening any project assets. To also check image cell
/// bounds, pass [`export::own_tilesets`] to [`tile_filter_problems_with_tilesets`].
pub fn tile_filter_problems(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    out: &mut Vec<ValidationProblem>,
) {
    tile_filter_problems_with_tilesets(doc, registry, prefabs, &[], out);
}

/// Report each filter export would refuse in scene ID order, reusing checked images.
pub fn tile_filter_problems_with_tilesets(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    tilesets: &[export::OwnTileset],
    out: &mut Vec<ValidationProblem>,
) {
    let mut filters = export::tile_filters::TileFilters::new(doc, tilesets);
    let space = doc.space().unwrap_or_default();
    for (&id, rec) in &doc.entities {
        let Ok(resolved) = rec.resolve_components_in(space, registry, prefabs) else {
            continue;
        };
        if let Err(issue) = filters.check(id.0, &resolved) {
            let e = issue.export;
            out.push(ValidationProblem {
                code: Some(issue.scene_code),
                diagnostic: None,
                asset_kind: None,
                parameter: None,
                material: None,
                size: None,
                finding: Some(ProblemFinding {
                    code: e.code.into(),
                    path: format!(
                        "{}/components/{}/{}",
                        e.path,
                        engine_scene::material::TILE_FILTER,
                        issue.field
                    ),
                    expected: e.expected,
                    got: e.got,
                    hint: e.hint,
                }),
                severity: ProblemSeverity::Error,
                message: e.message,
                entity: Some(id),
                asset_ref: e.asset,
            });
        }
    }
}

/// Where a map is: the root of the project it belongs to, if any, and its own project-relative
/// folder (`""` at the root), which its layers' tileset paths are relative to, when its file is
/// in the project.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScenePlace<'a> {
    /// The project's root folder.
    pub root: Option<&'a Path>,
    /// The map's folder in the project.
    pub folder: Option<&'a str>,
}

/// One [`TILESET_UNUSABLE`] problem when export would refuse `doc`'s own-tileset layers
/// ([`export::own_tilesets`], export's own reading and words), whose map is in `scene_folder`
/// of the project at `root` (`None`: not in the project).
pub fn tileset_problems(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
    out: &mut Vec<ValidationProblem>,
) {
    checked_images(root, scene_folder, doc, out);
}

fn checked_images(
    root: &Path,
    scene_folder: Option<&str>,
    doc: &SceneDocument,
    out: &mut Vec<ValidationProblem>,
) -> Vec<export::OwnTileset> {
    match export::own_tilesets(root, scene_folder, doc) {
        Ok(images) => images,
        Err(why) => {
            out.push(ValidationProblem {
                code: Some(TILESET_UNUSABLE),
                diagnostic: None,
                asset_kind: None,
                parameter: None,
                material: None,
                size: None,
                finding: None,
                severity: ProblemSeverity::Error,
                message: why,
                entity: None,
                asset_ref: None,
            });
            Vec::new()
        }
    }
}

/// What validation knows about each script in `used`: held ones as the host judges them, the
/// rest from the project at `root`, compiled together as an export compiles them, with what
/// those compile to.
fn project_scripts<'a>(
    root: Option<&Path>,
    used: &BTreeSet<String>,
    held: &dyn Fn(&str) -> Option<&'a CompileResult>,
) -> (
    BTreeMap<String, ScriptCheck>,
    BTreeMap<String, CompiledBehavior>,
) {
    let mut known = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for rel in used {
        if let Some(copy) = held(rel) {
            known.insert(rel.clone(), engine_script::scene_play::held_check(copy));
            continue;
        }
        match project_script(root, rel) {
            Ok(None) => {
                known.insert(rel.clone(), ScriptCheck::Missing);
            }
            Ok(Some(source)) => {
                sources.insert(rel.clone(), source);
            }
            Err(why) => {
                known.insert(
                    rel.clone(),
                    ScriptCheck::Fails(ProblemDiagnostic {
                        code: None,
                        title: why,
                        line: None,
                        column: None,
                    }),
                );
            }
        }
    }
    let (compiled, failing) = engine_script::scene_play::compiled_scripts(&sources);
    for rel in sources.into_keys() {
        let state = match failing.get(&rel) {
            Some(error) => ScriptCheck::Fails(engine_script::scene_play::problem_diagnostic(error)),
            None => ScriptCheck::Compiles,
        };
        known.insert(rel, state);
    }
    (known, compiled)
}

/// A script the host does not hold, as validation judges it in the project at `root`:
/// `Ok(None)` when there is no such project or file (the script is missing), its source when
/// export reads it, or export's reason when it cannot ([`crate::project::export::read_script`]:
/// unreadable, over its size cap, or not UTF-8 text; export puts the entity before the first
/// two). Studio's Play judges a script it does not hold with this too, so it never calls a file
/// validation reads "missing". The file is judged in the root's real folder, as [`open_script`]
/// judges it, so a root given through a link, a relative spelling or (on Windows) without the
/// `\\?\` prefix its real path has is not taken for a path outside the project.
pub fn project_script(root: Option<&Path>, rel: &str) -> Result<Option<String>, String> {
    let Some(root) = root.filter(|root| script_present(Some(root), rel)) else {
        return Ok(None);
    };
    let real = root.canonicalize();
    crate::project::export::read_script(real.as_deref().unwrap_or(root), rel).map(Some)
}

/// A script opened for its text ([`open_script`]): what Studio's Script view shows when it
/// opens a script it holds no copy of.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenedScript {
    /// The project-relative path, with `/` (Studio's Files key).
    pub path: String,
    /// The file's text, as validation and export read it.
    pub text: String,
    /// The unsaved source its crash-recovery copy holds, which Studio loads as an unsaved draft
    /// on opening ([`engine_scene::document::read_script_recovery`]); `None` when there is none.
    pub recovered: Option<String>,
}

/// Why [`open_script`] refuses, with a stable code, the reason in Studio's words and a fix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptOpenRefusal {
    /// Stable code: [`SCRIPT_PATH_OUTSIDE`], [`SCRIPT_FILE_MISSING`] or [`SCRIPT_UNLOADABLE`].
    pub code: &'static str,
    /// The reason, as Studio's banner or validation words it.
    pub message: String,
    /// What to do about it.
    pub hint: &'static str,
}

/// The path leaves the project (`..`, an absolute path, or a link out of it).
pub const SCRIPT_PATH_OUTSIDE: &str = "path_outside_project";
/// The project has no file at the path.
pub const SCRIPT_FILE_MISSING: &str = "script_missing";
/// The file is there but cannot be loaded: unreadable, over the size cap or not UTF-8 text.
pub const SCRIPT_UNLOADABLE: &str = "script_unloadable";

/// Opens script `rel` of the project at `root` for its text, as Studio loads, holds and opens a
/// script: `\` is read as `/` (Files' key); a path outside the project, through `..` or a
/// link, is refused in Studio's banner words; and the file is judged by [`project_script`], the
/// judgement validation, Play and export share, so a missing, unreadable, over-cap or non-UTF-8
/// script, a link, a path under a linked folder, or one export's paths refuse (`?`, `#`, `%`) is
/// refused in validation's words. Any extension: a behavior may name a file that is not a
/// `.pscript`. MCP's `script_read` opens with this.
///
/// # Errors
/// The refusal, with its code, reason and hint.
pub fn open_script(root: &Path, rel: &str) -> Result<OpenedScript, ScriptOpenRefusal> {
    // The project's reads confine against the root's real folder, so a project opened through a
    // link or a relative spelling is judged as the folder it is.
    let real = root.canonicalize();
    let root = real.as_deref().unwrap_or(root);
    let path = rel.replace('\\', "/");
    let outside = |reason: String| ScriptOpenRefusal {
        code: SCRIPT_PATH_OUTSIDE,
        message: format!("Project files stay inside the project: {reason}."),
        hint: "Use a project-relative path from project_files, without `..`, an absolute root or a link out of the project.",
    };
    engine_scene::project_path::validate_rel(&path).map_err(outside)?;
    engine_scene::project_path::confined_join(root, &path).map_err(outside)?;
    match project_script(Some(root), &path) {
        Ok(Some(text)) => Ok(OpenedScript {
            recovered: engine_scene::document::read_script_recovery(root, &path, Some(&text)),
            path,
            text,
        }),
        Ok(None) => Err(ScriptOpenRefusal {
            code: SCRIPT_FILE_MISSING,
            message: format!("The project has no script `{path}`."),
            hint: "Check the path against project_files, or create it with project_file_edit op `create`.",
        }),
        Err(reason) => Err(ScriptOpenRefusal {
            code: SCRIPT_UNLOADABLE,
            message: reason,
            hint: "Make the file readable UTF-8 text within the script size cap, or remove it; Studio refuses to open it too.",
        }),
    }
}

/// Whether the project at `root` has script file `rel`, whether or not it can be read or
/// compiled: the line between a missing script and one validation reads ([`project_script`]).
/// Studio's Files panel marks a script it holds no copy of as missing only when this is false,
/// so a file it could not load is listed as present, as MCP's `project_files` lists it.
pub fn script_present(root: Option<&Path>, rel: &str) -> bool {
    root.is_some_and(|root| {
        root.exists()
            && engine_scene::project_path::confined_join(root, rel).is_ok_and(|full| full.is_file())
    })
}

/// Asset problems in `doc`, whose project is `root`: imported sprites and tilemaps that cannot
/// be drawn, files components name that export would not find ([`ASSET_MISSING`]), and LDtk
/// entities whose `sprite` or `sheet` names a PNG the project lacks. Studio's
/// Problems list and MCP's `scene_validate` both add these after
/// [`engine_scene::preview::validate_scene`].
pub fn asset_problems(
    root: &Path,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    checks: &mut ImportChecks,
    out: &mut Vec<ValidationProblem>,
) {
    checks.begin(root);
    let diamond = doc
        .game_projection()
        .is_ok_and(|p| p == engine_core::GridProjection::Isometric2to1);
    menu_sound_problems(root, doc, checks, out);
    // Destructibles stand one after another in scene ID order, as every host stands them.
    #[cfg(feature = "destruction")]
    let mut standing = engine_scene::destruction::SideViewStanding::default();
    let space = doc.space().unwrap_or_default();
    for (&id, rec) in &doc.entities {
        let Ok(resolved) = rec.resolve_components_in(space, registry, prefabs) else {
            continue;
        };
        // Imported sprites and tilemaps: report what the viewport cannot draw.
        let reference = if let Some(t) = resolved.get(sprite_source::TILE_COMPONENT) {
            serde_json::from_value::<TileSource>(t.clone())
                .ok()
                .map(|t| (t.source.clone(), checks.tile(&t)))
        } else {
            resolved
                .get(sprite_source::COMPONENT)
                .and_then(|v| serde_json::from_value::<SpriteSource>(v.clone()).ok())
                .map(|s| (s.source.clone(), checks.sprite(&s)))
        };
        if let Some((source, Some(error))) = reference {
            out.push(ValidationProblem {
                code: None,
                diagnostic: None,
                asset_kind: None,
                parameter: None,
                material: None,
                size: None,
                finding: None,
                severity: ProblemSeverity::Warning,
                message: format!("Entity #{} cannot draw `{source}`: {error}", id.0),
                entity: Some(id),
                asset_ref: Some(source),
            });
        }
        missing_files(root, id, &resolved, diamond, checks, out);
        #[cfg(feature = "destruction")]
        structure_file(id, &resolved, checks, &mut standing, out);
        let Some(ldtk_ent) = resolved.get("engine.ldtk_entity") else {
            continue;
        };
        let ident = ldtk_ent
            .get("identifier")
            .and_then(Value::as_str)
            .unwrap_or("Entity");
        let fields = ldtk_ent.get("fields");
        for (field, what) in [("sprite", "prop sprite"), ("sheet", "sprite sheet")] {
            if let Some(stem) = fields
                .and_then(|f| f.get(field))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                && engine_scene::project_path::find_project_png(root, stem, false).is_none()
            {
                out.push(ValidationProblem {
                    code: None,
                    diagnostic: None,
                    asset_kind: None,
                    parameter: None,
                    material: None,
                    size: None,
                    finding: None,
                    severity: ProblemSeverity::Warning,
                    message: format!(
                        "{ident} (#{}) references missing {what} `{stem}.png` under `{}`.",
                        id.0,
                        root.display()
                    ),
                    entity: Some(id),
                    asset_ref: Some(format!("{stem}.png")),
                });
            }
        }
    }
    checks.finish();
}

/// One [`ASSET_MISSING`] problem for each file entity `id`'s `resolved` components name
/// ([`export::component_files`]) that export would not find ([`export::asset_is_file`]), so
/// validation and export agree on what is missing. A component whose settings do not read, and
/// a path outside the project, are left to the component's own validation, which reports them.
/// A material file export would find but refuses, because it does not parse or validate
/// ([`export::read_material_definition`], export's own judgement), is one
/// [`MATERIAL_INVALID`] problem. A shader or texture a material export accepts names
/// ([`export::material_files`]) that export would not find is one [`MATERIAL_FILE_MISSING`]
/// problem, unless one of the entity's components names the same file and it is reported as
/// such. A file export would find but refuses as larger than it reads for that kind
/// ([`export::over_cap`], export's own limits, from the file's metadata) is one
/// [`ASSET_TOO_LARGE`] problem instead. A file export would find but cannot open
/// ([`export::unreadable`], export's own open and words) is one [`ASSET_UNREADABLE`] problem
/// first, as export opens a file before it measures it or reads its sidecar. A sound export would read whose optional sidecar export
/// refuses ([`export::sound_sidecar_refusal`], export's own judgement and words) is one
/// [`SOUND_SIDECAR_UNUSABLE`] problem; export reads the sidecar only after the sound, so a
/// missing or oversized sound keeps its own problem alone.
fn missing_files(
    root: &Path,
    id: engine_scene::SceneEntityId,
    resolved: &BTreeMap<String, Value>,
    diamond: bool,
    checks: &mut ImportChecks,
    out: &mut Vec<ValidationProblem>,
) {
    let mut seen = BTreeSet::new();
    // Files the entity's materials name, judged after the files its components name.
    let mut named_by_materials = Vec::new();
    for (name, value) in resolved {
        let Ok(named) = export::component_files(name, value) else {
            continue;
        };
        for (kind, path) in named {
            if engine_scene::project_path::validate_rel(&path).is_err()
                || !seen.insert(path.clone())
            {
                continue;
            }
            if export::asset_is_file(root, &path) {
                if let Some(reason) = export::unreadable(root, &path) {
                    out.push(unreadable(id, &path, kind, &reason, None));
                    continue;
                }
                if let Some(size) = export::over_cap(root, &path, kind) {
                    out.push(too_large(id, &path, kind, size, None));
                    continue;
                }
                if diamond
                    && name == engine_scene::particles::COMPONENT
                    && kind == export::IMAGE_ASSET
                    && let Some(reason) = checks.check(format!("particle\0{path}"), &path, || {
                        export::particle_image(root, &path).map(|_| vec![path.clone()])
                    })
                {
                    let issue = export::particle_image_issue(id.0, &path, reason);
                    out.push(projection_problem(*issue, Some(kind)));
                    continue;
                }
                if kind == export::AUDIO_ASSET
                    && let Some(reason) = export::sound_sidecar_refusal(root, &path)
                {
                    let sidecar = export::sound_sidecar(&path);
                    out.push(ValidationProblem {
                        severity: ProblemSeverity::Error,
                        message: format!(
                            "Entity #{}'s sound `{path}` has a loop sidecar `{sidecar}` export cannot read ({reason}), so export refuses this map. Fix or remove the sidecar; a sound needs none.",
                            id.0
                        ),
                        entity: Some(id),
                        asset_ref: Some(sidecar),
                        code: Some(SOUND_SIDECAR_UNUSABLE),
                        diagnostic: None,
                        asset_kind: Some(export::SOUND_SIDECAR),
                        parameter: None,
                        material: None,
                        size: None,
                        finding: None,
                    });
                    continue;
                }
                if kind == export::MATERIAL_ASSET {
                    match export::read_material_definition(root, &path) {
                        Ok(def) => named_by_materials.extend(
                            export::material_files(&def)
                                .into_iter()
                                .map(|(kind, file)| (path.clone(), kind, file)),
                        ),
                        Err(Some(reason)) => out.push(ValidationProblem {
                            severity: ProblemSeverity::Error,
                            message: format!(
                                "Entity #{}'s material `{path}` is not a material export accepts ({reason}), so export refuses this map. Fix the file, or choose another material in the Inspector.",
                                id.0
                            ),
                            entity: Some(id),
                            asset_ref: Some(path),
                            code: Some(MATERIAL_INVALID),
                            diagnostic: None,
                            asset_kind: Some(kind),
                            parameter: None,
                            material: None,
                            size: None,
                            finding: None,
                        }),
                        Err(None) => {}
                    }
                }
                continue;
            }
            let what = if kind == export::AUDIO_ASSET {
                "sound"
            } else {
                kind
            };
            out.push(ValidationProblem {
                severity: ProblemSeverity::Error,
                message: format!(
                    "Entity #{}'s {what} `{path}` is missing, so export refuses this map. Restore the file, or choose another in the Inspector.",
                    id.0
                ),
                entity: Some(id),
                asset_ref: Some(path),
                code: Some(ASSET_MISSING),
                diagnostic: None,
                asset_kind: Some(kind),
                parameter: None,
                material: None,
                size: None,
                finding: None,
            });
        }
    }
    for (material, kind, file) in named_by_materials {
        if !seen.insert(file.clone()) {
            continue;
        }
        if export::asset_is_file(root, &file) {
            if let Some(reason) = export::unreadable(root, &file) {
                out.push(unreadable(id, &file, kind, &reason, Some(material)));
                continue;
            }
            if let Some(size) = export::over_cap(root, &file, kind) {
                out.push(too_large(id, &file, kind, size, Some(material)));
            }
            continue;
        }
        out.push(ValidationProblem {
            severity: ProblemSeverity::Error,
            message: format!(
                "Entity #{}'s material `{material}` names a {kind} `{file}` that is missing, so export refuses this map. Restore the file, or fix the material.",
                id.0
            ),
            entity: Some(id),
            asset_ref: Some(file),
            code: Some(MATERIAL_FILE_MISSING),
            diagnostic: None,
            asset_kind: Some(kind),
            parameter: None,
            material: Some(material),
            size: None,
            finding: None,
        });
    }
}

/// One [`STRUCTURE_UNUSABLE`] problem when the check Studio's Play, MCP's `debug_session` and
/// export stand entity `id`'s `resolved` `engine.destructible` with refuses its structure
/// ([`ImportChecks::structure`]): it names a cooked structure file, or names neither a file
/// nor a recipe (`destruction.not_cooked`). That check refuses a recipe set as well as a file
/// (`destruction.source_conflict`) before it reads the file; otherwise it reads the file
/// confined to the project and bounded by its cap, from its metadata first, so an oversized
/// file is not read, and every error it can give is about the file. An uncooked destructible
/// has no file to read. The problem carries the first error, as export reports it. Settings
/// that do not read are left to the component's own checks, and so is a recipe alone that does
/// not cook (`destruction.recipe_invalid`), which the component's recipe check reports. A
/// recipe that cooks is judged as a file is: its data (`destruction.absurd_mass`), its load
/// at rest for a structural preset (`destruction.overloaded_at_rest`, ...), then how the 2D
/// side view stands it. That check judges the destructible where its transform places it
/// (`destruction.out_of_range_2d`), then whether the 2D solver takes its bodies
/// (`destruction.solver_refused`) in the world the destructibles before it, in scene ID
/// order, stand in (`standing`, which each that stands adds to), whatever its source, after
/// everything else.
///
/// Export refuses a destructible with nowhere to stand ([`export::destructible_has_place`])
/// before it judges anything else about it, so that is its one problem instead,
/// [`DESTRUCTIBLE_NO_TRANSFORM`], whatever its settings.
#[cfg(feature = "destruction")]
fn structure_file(
    id: engine_scene::SceneEntityId,
    resolved: &BTreeMap<String, Value>,
    checks: &mut ImportChecks,
    standing: &mut engine_scene::destruction::SideViewStanding,
    out: &mut Vec<ValidationProblem>,
) {
    use engine_scene::destruction::{self, Destructible};
    use engine_scene::preview::{DESTRUCTIBLE_NO_TRANSFORM, STRUCTURE_UNUSABLE};
    if !resolved.contains_key(destruction::COMPONENT) {
        return;
    }
    if !export::destructible_has_place(resolved) {
        out.push(ValidationProblem {
            severity: ProblemSeverity::Error,
            message: format!(
                "Entity #{} is destructible but has no {}, so it has nowhere to stand: it does not stand in Play and export refuses this map. Give it a position.",
                id.0,
                export::DESTRUCTIBLE_PLACE
            ),
            entity: Some(id),
            asset_ref: None,
            code: Some(DESTRUCTIBLE_NO_TRANSFORM),
            diagnostic: None,
            asset_kind: None,
            parameter: None,
            material: None,
            size: None,
            // The finding every destruction host gives (`destruction::no_place`).
            finding: Some(destruction::no_place(id.0).into()),
        });
        return;
    }
    let Some(d) = resolved
        .get(destruction::COMPONENT)
        .and_then(|v| serde_json::from_value::<Destructible>(v.clone()).ok())
    else {
        return;
    };
    let recipe_alone = d.structure.is_empty() && d.recipe.is_some();
    let f = match checks.structure(id.0, &d, standing.place(resolved)) {
        Ok(bodies) => {
            standing.stood(bodies);
            return;
        }
        Err(f) => f,
    };
    // A recipe that does not cook is the component's own recipe check's to report, as it
    // does in both hosts; whatever else refuses a recipe that cooks is reported here.
    if recipe_alone && f.code == destruction::RECIPE_INVALID {
        return;
    }
    // An uncooked destructible names no file, nor does a recipe.
    let (subject, file) = if recipe_alone {
        ("recipe cannot be used".to_owned(), None)
    } else if d.structure.is_empty() {
        ("destructible has no structure".to_owned(), None)
    } else {
        (
            format!("cooked structure `{}` cannot be used", d.structure),
            Some(d.structure),
        )
    };
    out.push(ValidationProblem {
        severity: ProblemSeverity::Error,
        message: format!(
            "Entity #{}'s {subject}, so it does not stand in Play and export refuses this map: {} at {} (expected {}, got {}). {}",
            id.0, f.code, f.path, f.expected, f.got, f.hint
        ),
        entity: Some(id),
        asset_kind: file.as_ref().map(|_| "structure"),
        asset_ref: file,
        code: Some(STRUCTURE_UNUSABLE),
        diagnostic: None,
        parameter: None,
        material: None,
        size: None,
        finding: Some(f),
    });
}

/// One [`ASSET_UNREADABLE`] problem: entity `id`'s `kind` file `path`, named by `material`
/// when a material names it, cannot be opened, for export's `reason`.
fn unreadable(
    id: engine_scene::SceneEntityId,
    path: &str,
    kind: &'static str,
    reason: &str,
    material: Option<String>,
) -> ValidationProblem {
    let what = if kind == export::AUDIO_ASSET {
        "sound"
    } else {
        kind
    };
    let (subject, fix) = match &material {
        Some(m) => (
            format!("material `{m}` names a {what} `{path}` that"),
            "fix the material",
        ),
        None => (
            format!("{what} `{path}`"),
            "choose another in the Inspector",
        ),
    };
    ValidationProblem {
        severity: ProblemSeverity::Error,
        message: format!(
            "Entity #{}'s {subject} cannot be read ({reason}), so export refuses this map. Make the file readable, or {fix}.",
            id.0
        ),
        entity: Some(id),
        asset_ref: Some(path.to_owned()),
        code: Some(ASSET_UNREADABLE),
        diagnostic: None,
        asset_kind: Some(kind),
        parameter: None,
        material,
        size: None,
        finding: None,
    }
}

/// One [`ASSET_TOO_LARGE`] problem: entity `id`'s `kind` file `path`, named by `material`
/// when a material names it, is `size` = (bytes, export's limit).
fn too_large(
    id: engine_scene::SceneEntityId,
    path: &str,
    kind: &'static str,
    (bytes, cap): (u64, u64),
    material: Option<String>,
) -> ValidationProblem {
    let what = if kind == export::AUDIO_ASSET {
        "sound"
    } else {
        kind
    };
    let (subject, fix) = match &material {
        Some(m) => (
            format!("material `{m}` names a {what} `{path}` that"),
            "fix the material",
        ),
        None => (
            format!("{what} `{path}`"),
            "choose another in the Inspector",
        ),
    };
    ValidationProblem {
        severity: ProblemSeverity::Error,
        message: format!(
            "Entity #{}'s {subject} is {bytes} bytes, over export's {cap}-byte limit, so export refuses this map. Use a smaller file, or {fix}.",
            id.0
        ),
        entity: Some(id),
        asset_ref: Some(path.to_owned()),
        code: Some(ASSET_TOO_LARGE),
        diagnostic: None,
        asset_kind: Some(kind),
        parameter: None,
        material,
        size: Some(ProblemSize { bytes, cap }),
        finding: None,
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn fresh_stamps_are_not_trusted_until_they_settle() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("hero.png");
        std::fs::write(&file, b"x").unwrap();
        let files = vec![(file.clone(), stamp(&file))];
        let now = SystemTime::now();
        // Just written: a same-size rewrite within the timestamp resolution would be missed.
        assert!(!settled(&files, now));
        assert!(settled(&files, now + SETTLE + Duration::from_millis(10)));
        // Missing files are watched by presence, which is always reliable.
        assert!(settled(&[(dir.path().join("gone.png"), None)], now));
    }

    #[test]
    fn a_failed_import_watches_its_source_settings_and_folder() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("art")).unwrap();
        let watch = failure_watch(dir.path(), "art/hero.aseprite");
        let paths: Vec<_> = watch.iter().map(|(p, _)| p.clone()).collect();
        assert_eq!(
            paths,
            [
                dir.path().join("art/hero.aseprite"),
                dir.path().join("art/hero.aseprite.import.json"),
                dir.path().join("art"),
            ]
        );
        // The missing source is stamped as absent, so creating it is a change.
        assert_eq!(watch[0].1, None);
        std::fs::write(dir.path().join("art/hero.aseprite"), b"x").unwrap();
        assert_ne!(stamp(&watch[0].0), watch[0].1);
    }

    #[test]
    fn a_broken_reference_is_reported_and_checked_again_only_after_a_change() {
        let dir = tempfile::tempdir().unwrap();
        let mut checks = ImportChecks::default();
        checks.begin(dir.path());
        let sprite = SpriteSource {
            source: "art/hero.aseprite".into(),
            sheet: "main".into(),
            clip: "idle".into(),
        };
        let mut runs = 0;
        for _ in 0..2 {
            let got = checks.check("k".into(), &sprite.source, || {
                runs += 1;
                Err("missing".into())
            });
            assert_eq!(got.as_deref(), Some("missing"));
        }
        // Nothing it watches exists yet, so those stamps are reliable: checked once.
        assert_eq!(runs, 1);
        // The real check names the problem.
        assert!(checks.sprite(&sprite).is_some());
        checks.finish();
        assert_eq!(checks.entries.len(), 2);
        checks.begin(dir.path());
        checks.finish();
        assert!(checks.entries.is_empty(), "unused checks are dropped");
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod project_script_tests {
    use super::project_script;
    use std::path::Path;

    /// A project root that does not exist is no project: validation (`scene_problems`) and
    /// Studio's Play both call its scripts missing, even when the path resolves against the
    /// working directory, as the empty root a relative scene path gives does (tests run in the
    /// package directory, where `Cargo.toml` is a readable file).
    #[test]
    fn a_root_that_does_not_exist_has_no_scripts() {
        assert_eq!(project_script(Some(Path::new("")), "Cargo.toml"), Ok(None));
        assert_eq!(project_script(None, "Cargo.toml"), Ok(None));
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(project_script(Some(here), "Cargo.toml").unwrap().is_some());
        assert_eq!(project_script(Some(here), "no-such.pscript"), Ok(None));
    }

    /// A project root given through a link is judged as the folder it is: its script is read,
    /// not refused as outside the project (`resolve` compares the script's real folder with the
    /// root). On Windows every root that is not in its `\\?\` form failed alike.
    #[cfg(unix)]
    #[test]
    fn a_root_through_a_link_has_its_scripts() {
        let project = tempfile::tempdir().unwrap();
        let links = tempfile::tempdir().unwrap();
        std::fs::write(project.path().join("guide.pscript"), "object Guide\nend\n").unwrap();
        let link = links.path().join("project");
        std::os::unix::fs::symlink(project.path(), &link).unwrap();
        assert_eq!(
            project_script(Some(&link), "guide.pscript"),
            Ok(Some("object Guide\nend\n".to_owned()))
        );
    }

    /// A script swapped for a link to a file outside the project while it is opened is never
    /// read through the link: every open gives the script's own text or a refusal. A swap that
    /// lands between the path's check and its open used to read the other file.
    #[cfg(unix)]
    #[test]
    fn a_script_swapped_for_a_link_while_opened_is_never_read_through_it() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let project = tempfile::tempdir().unwrap();
        let elsewhere = tempfile::tempdir().unwrap();
        let root = project.path().canonicalize().unwrap();
        let secret = elsewhere.path().join("secret.txt");
        std::fs::write(&secret, "not the script").unwrap();
        let script = root.join("guide.pscript");
        let (real, link) = (root.join("real.tmp"), root.join("link.tmp"));
        std::fs::write(&script, "object Guide\nend\n").unwrap();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let swapper = {
            let (stop, script, real, link, secret) = (
                stop.clone(),
                script.clone(),
                real.clone(),
                link.clone(),
                secret.clone(),
            );
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    std::fs::write(&real, "object Guide\nend\n").unwrap();
                    std::fs::rename(&real, &script).unwrap();
                    let _ = std::fs::remove_file(&link);
                    std::os::unix::fs::symlink(&secret, &link).unwrap();
                    std::fs::rename(&link, &script).unwrap();
                }
            })
        };
        for _ in 0..20_000 {
            if let Ok(opened) = super::open_script(&root, "guide.pscript") {
                assert_eq!(opened.text, "object Guide\nend\n");
            }
        }
        stop.store(true, Ordering::Relaxed);
        swapper.join().unwrap();
    }
}
