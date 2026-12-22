//! Play-In-Editor (`PreviewSession`) isolated world fork (`S4`) and scene `Validator` API (`S9`).

use engine_core::{App, AppConfig, JobCancelToken, World};
use std::collections::{BTreeMap, BTreeSet};
use web_time::Instant;

use crate::document::{InstantiatedScene, PrefabRegistry, SceneDocument, SceneEntityId};
use crate::registry::{ComponentRegistry, SceneSdkError};

/// Isolated Play-In-Editor (PIE) runtime forked from an authoring `SceneDocument` (`S4`).
///
/// Gameplay systems can freely move, spawn, or despawn entities inside `self.app.world`;
/// dropping or calling `stop()` discards all Play-mode changes so the authoring `SceneDocument`
/// remains 100% untouched.
pub struct PreviewSession {
    /// Isolated runtime `App` (`world`, `resources`, `scenes`, fixed/render stages).
    pub app: App,
    /// Mapping between authoring `SceneEntityId`s and initial runtime `hecs::Entity` handles.
    pub map: InstantiatedScene,
    /// Measured wall-clock duration in microseconds taken to fork and instantiate the preview.
    pub fork_duration_us: u64,
    /// Banner message displayed in the Editor UI while Play mode is active.
    pub banner: &'static str,
    /// Preview-scoped cancellation token cancelled automatically on `stop()` or `Drop` (`T-23`).
    pub cancel_token: JobCancelToken,
}

impl Drop for PreviewSession {
    fn drop(&mut self) {
        self.cancel_token.cancel();
    }
}

impl PreviewSession {
    /// Forks a fresh isolated `PreviewSession` from `authoring_doc` without mutating `authoring_doc`.
    pub fn start(
        authoring_doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<Self, SceneSdkError> {
        let t0 = Instant::now();
        let mut app = App::new(AppConfig {
            title: format!("Preview — {}", authoring_doc.name),
            worker_threads: Some(1), // Lightweight 1-worker preview app so 56us fork stays instant!
            ..AppConfig::default()
        });
        let cancel_token = app.cancel_token().child_token();
        let map = authoring_doc.instantiate(&mut app.world, registry, prefabs)?;
        #[cfg(feature = "mesh3d")]
        if authoring_doc.space()? == crate::document::Space::ThreeD {
            app.resources.insert(engine_core::RenderOrderContract3d);
        }
        let fork_duration_us = t0.elapsed().as_micros() as u64;

        Ok(Self {
            app,
            map,
            fork_duration_us,
            banner: "Play Mode Active — runtime edits are temporary and discarded on Stop",
            cancel_token,
        })
    }

    /// Borrows the isolated preview `World` immutably.
    pub fn world(&self) -> &World {
        &self.app.world
    }

    /// Borrows the isolated preview `World` mutably.
    pub fn world_mut(&mut self) -> &mut World {
        &mut self.app.world
    }

    /// Stops Play-In-Editor and drops all temporary runtime state.
    pub fn stop(self) {}
}

// ---------------- Scene Validation (S9 — Problems Panel) ----------------

/// Severity level shown in the Editor's **Problems** badge and panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProblemSeverity {
    /// Non-blocking authoring warning (e.g. entity placed far from painted tiles).
    Warning,
    /// Blocking error (e.g. missing prefab, unregistered component, invalid property value).
    Error,
}

impl ProblemSeverity {
    /// Stable lowercase name, as MCP's `scene_validate` reports it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Actionable diagnostic returned by a `SceneValidator` (`EDITOR_DESIGN.md` `S9`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationProblem {
    /// Warning or Error.
    pub severity: ProblemSeverity,
    /// Clear, beginner-friendly explanation of the problem.
    pub message: String,
    /// Optional `SceneEntityId` to focus in the Viewport/Inspector when clicked.
    pub entity: Option<SceneEntityId>,
    /// Optional asset/prefab path associated with the issue.
    pub asset_ref: Option<String>,
    /// Stable code for a problem an agent or tool may act on, such as [`SCRIPT_MISSING`];
    /// `None` for problems identified by their message only.
    pub code: Option<&'static str>,
    /// For [`SCRIPT_UNCOMPILABLE`], the compiler's diagnostic.
    pub diagnostic: Option<ProblemDiagnostic>,
    /// For [`ASSET_MISSING`], the kind of file the entity names: `material`, `audio` or
    /// `image`; `material` for [`MATERIAL_INVALID`]; `shader` or `texture` for
    /// [`MATERIAL_FILE_MISSING`]; any of these for [`ASSET_TOO_LARGE`]; `structure` for
    /// [`STRUCTURE_UNUSABLE`].
    pub asset_kind: Option<&'static str>,
    /// For [`SCRIPT_PARAM_UNKNOWN`] and [`SCRIPT_PARAM_INVALID`], the parameter override.
    pub parameter: Option<ProblemParameter>,
    /// For [`MATERIAL_FILE_MISSING`], the material file that names the missing file; for
    /// [`ASSET_TOO_LARGE`], the material that names the file, when a material does.
    pub material: Option<String>,
    /// For [`ASSET_TOO_LARGE`], the file's size and export's limit for it.
    pub size: Option<ProblemSize>,
    /// For [`STRUCTURE_UNUSABLE`], destruction's finding about the structure file; for
    /// [`DESTRUCTIBLE_NO_TRANSFORM`], the finding the inspector, the `destruction` tool, Play and
    /// `debug_session` give for one with nowhere to stand.
    pub finding: Option<ProblemFinding>,
}

/// A structured finding from the check a problem reports, as that check words it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemFinding {
    /// The check's stable code, such as `destruction.structure_missing`.
    pub code: String,
    /// Where: a component field (`scene/entities/4/components/...`) or a value in the file
    /// (`<file>#bonds[3].area_m2`).
    pub path: String,
    /// What the check expected there.
    pub expected: String,
    /// What it found.
    pub got: String,
    /// How to fix it.
    pub hint: String,
}

/// A file's size and the most export reads for it, carried by a validation problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProblemSize {
    /// The file's length in bytes.
    pub bytes: u64,
    /// Export's limit for the file, in bytes.
    pub cap: u64,
}

/// A behavior's parameter override that Play and export refuse, carried by a validation problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemParameter {
    /// The override's name, as authored in `patina.behavior.params`.
    pub name: String,
    /// What the script takes there: the declared type (`Int`, `Text`, `Bool`, ...), or which
    /// values a parameter can hold; `None` when the script declares no such parameter.
    pub expected: Option<String>,
    /// The override as authored: its type when it has one, else its JSON text.
    pub got: String,
}

/// A compiler diagnostic carried by a validation problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProblemDiagnostic {
    /// The compiler's stable code, such as `PS0001`; `None` when the script could not be read
    /// as text, or compiled without a diagnostic but produced no behavior.
    pub code: Option<String>,
    /// The compiler's headline, or why the script could not be read.
    pub title: String,
    /// 1-based line, when the compiler gives a location.
    pub line: Option<u32>,
    /// 1-based column, when the compiler gives a location.
    pub column: Option<u32>,
}

/// Problem code: an entity's `patina.behavior` names a script that is present but does not
/// compile (or cannot be read as text), so Play and export refuse the scene. `asset_ref` is the
/// script's path and `diagnostic` the compiler's first error.
pub const SCRIPT_UNCOMPILABLE: &str = "scene.script_uncompilable";

/// What a host knows about one behavior script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptCheck {
    /// The project does not have it.
    Missing,
    /// It compiles.
    Compiles,
    /// It is present but does not compile, with the first error.
    Fails(ProblemDiagnostic),
}

/// Problem code: an entity's `patina.behavior` names a script the project does not have, so
/// Play and export refuse the scene. `asset_ref` is the script's path.
pub const SCRIPT_MISSING: &str = "scene.script_missing";

/// Problem code: one of an entity's components names a project file export reads, other than
/// a script or a sprite source (a material, a sound or an image), and the project has no such
/// file, so export refuses the scene. `asset_ref` is the file's path and `asset_kind` its kind.
pub const ASSET_MISSING: &str = "scene.asset_missing";

/// Problem code: an entity's `engine.material2d` names a material file that does not parse as
/// a material definition, or parses but does not validate, so export refuses the scene.
/// `asset_ref` is the material's path and `asset_kind` is `material`.
pub const MATERIAL_INVALID: &str = "scene.material_invalid";

/// Problem code: a material file an entity's `engine.material2d` names, which export accepts,
/// names a shader or texture the project does not have, so export refuses the scene.
/// `asset_ref` is the missing file, `asset_kind` `shader` or `texture`, and `material` the
/// material file that names it.
pub const MATERIAL_FILE_MISSING: &str = "scene.material_file_missing";

/// Problem code: a file one of an entity's components names, or that a material it names
/// names, is larger than export reads for it, so export refuses the scene. `asset_ref` is the
/// file, `asset_kind` its kind, `size` its size and export's limit, and `material` the
/// material that names it, when one does.
pub const ASSET_TOO_LARGE: &str = "scene.asset_too_large";

/// Problem code: an entity's `engine.destructible` has a structure its check refuses: a cooked
/// structure file with a recipe set as well, or missing, misnamed, too large, unreadable,
/// invalid, or not standing; or neither a file nor a recipe (uncooked); or a recipe alone that
/// cooks into a structure that does not stand; or a file or a recipe its transform places
/// beyond the 2D side view's range (`destruction.out_of_range_2d`), or whose bodies the 2D
/// solver would refuse after the destructibles before it (`destruction.solver_refused`). So
/// the destructible does not stand in Play and export refuses the scene. `asset_ref` is the
/// file and `asset_kind` `structure`, when it names one, and `finding` the check's first error,
/// as export reports it.
pub const STRUCTURE_UNUSABLE: &str = "scene.structure_unusable";

/// Problem code: a file an entity's component names, or that a material it names names, is in
/// the project but cannot be opened (for example, no read permission), so export refuses it
/// before it reads or measures it. `asset_ref` and `asset_kind` are the file's, `material`
/// names the material when one names it, and the message carries export's reason.
pub const ASSET_UNREADABLE: &str = "scene.asset_unreadable";

/// Problem code: export refuses the optional loop sidecar (`<sound>.meta.json`) of a sound an
/// entity's component names: a symlink, not a file, over the import-metadata limit, or
/// unreadable. A missing sidecar is fine. `asset_ref` is the sidecar, `asset_kind` is
/// `sound_sidecar`, and the message carries export's reason.
pub const SOUND_SIDECAR_UNUSABLE: &str = "scene.sound_sidecar_unusable";

/// Problem code for a game menu caption cue whose mapped sound cannot play.
/// The message names the cue and explains why the sound is unusable.
pub const MENU_SOUND_UNUSABLE: &str = "scene.menu_sound_unusable";

/// Problem code: an entity's behavior script shakes the camera
/// (`patina.camera_shake(preset: "name")`) with a written preset name that is not one of the
/// scene's camera shakes (the scene property `camera_shakes`), so Play and the exported game
/// report the cue and do not shake. A warning: the scene still plays and exports. `entity` is
/// the entity and `asset_ref` the script's path; the message names the preset and its line.
pub const CAMERA_SHAKE_UNKNOWN: &str = "scene.camera_shake_unknown";

/// Problem code: a painted layer drawn from its own tileset image (Set tileset) cannot be
/// exported as Studio draws it: the map is not in the project, or the image is missing,
/// unreadable, too large or not a PNG, or smaller than one tile, or a painted tile is not a cell
/// of it (Studio skips that tile). Export refuses the scene with the same words, which name the
/// layer and its tileset. Reported once, for the first such layer, as export reports it.
pub const TILESET_UNUSABLE: &str = "scene.tileset_unusable";

/// A tile surface filter targets its own entity without an Aseprite tilemap.
/// Filter problems carry the entity and the same field finding as export.
pub const TILE_FILTER_UNBOUND: &str = "scene.tile_filter_unbound";
/// A malformed selection or ID below -1.
pub const TILE_FILTER_INVALID: &str = "scene.tile_filter_invalid";
/// A second filter targets the scene's single painted tilemap.
pub const TILE_FILTER_DUPLICATE: &str = "scene.tile_filter_duplicate";
/// The painted target needs a layer name.
pub const TILE_FILTER_EMPTY_LAYER: &str = "scene.tile_filter_empty_layer";
/// The named painted layer does not exist.
pub const TILE_FILTER_UNKNOWN_LAYER: &str = "scene.tile_filter_unknown_layer";
/// Starter art has no selectable image cells.
pub const TILE_FILTER_STARTER: &str = "scene.tile_filter_starter";
/// The named layer is hidden, empty or reserved for gameplay.
pub const TILE_FILTER_NOT_DRAWN: &str = "scene.tile_filter_not_drawn";
/// The selected cell falls outside the layer's tileset image.
pub const TILE_FILTER_OUT_OF_RANGE: &str = "scene.tile_filter_out_of_range";

/// Problem code: an entity is destructible but has no `engine.transform`, so it has nowhere to
/// stand: Play does not stand it and export refuses the scene, before it judges anything else
/// about the destructible. `entity` is the entity.
pub const DESTRUCTIBLE_NO_TRANSFORM: &str = "scene.destructible_no_transform";

/// Problem code: an entity's authored rigid body or hinge joint is dropped by the solver Studio's
/// Play, MCP's `debug_session` and an exported game step: a body with no `engine.transform`, a
/// body or joint ID another entity shares, a body or hinge past the solver's limits, a body
/// placed beyond the solver's range, or a hinge naming a body that does not stand alone under
/// that ID. Export refuses the scene with the same words.
/// `entity` is the entity and `finding` the check's (`dynamics.*`) code, field, expected, got and
/// fix.
pub const DYNAMICS_DROPPED: &str = "scene.dynamics_dropped";

/// The component a destructible stands at, which export requires of it.
pub const DESTRUCTIBLE_PLACE: &str = "engine.transform";

/// Whether a destructible with these resolved `components` has somewhere to stand: one
/// without [`DESTRUCTIBLE_PLACE`] does not stand in Studio's Play, MCP's `debug_session` or the
/// game, and export, validation, Studio's inspector and the `destruction` tool refuse it
/// ([`DESTRUCTIBLE_NO_TRANSFORM`]) without judging its structure.
#[must_use]
pub fn destructible_has_place(components: &BTreeMap<String, serde_json::Value>) -> bool {
    components.contains_key(DESTRUCTIBLE_PLACE)
}

/// Problem code: an entity's `patina.behavior.params` names a parameter its script does not
/// declare, so Play and export refuse the scene. `asset_ref` is the script, `parameter` the
/// override.
pub const SCRIPT_PARAM_UNKNOWN: &str = "scene.script_param_unknown";

/// Problem code: an entity's `patina.behavior.params` gives a parameter a value Play and
/// export refuse: not a bool, whole number or text, or not the type the script declares. Also
/// a `params` that is not an object, with no `parameter`. `asset_ref` is the script.
pub const SCRIPT_PARAM_INVALID: &str = "scene.script_param_invalid";

/// A parameter's authored name is another parameter's stable ID. The script is
/// valid. Use the shadowed parameter's own ID to override it.
pub const SCRIPT_PARAM_SHADOWED: &str = "scene.script_param_shadowed";

/// Problem code: an entity's own asset path uses `\` between folders and its `/` form is a
/// valid project path, so "Use / in asset paths" ([`crate::asset_paths`]) fixes it. Play and
/// export refuse the scene until then. `asset_ref` is the path as written. A `\` path the fix
/// cannot change (still refused with `/`, or inherited from a prefab) has no code.
pub const ASSET_PATH_BACKSLASH: &str = "scene.asset_path_backslash";

/// One problem for each entity whose behavior script, resolved through its prefab as Play
/// resolves it, `check` reports missing ([`SCRIPT_MISSING`]) or failing to compile
/// ([`SCRIPT_UNCOMPILABLE`]). `check` is asked once, for every script the scene uses; the host
/// decides (Studio: the copy it holds, as its Play does, else the project file; MCP: the project
/// file, compiled as export compiles it). A path outside the project is left to the
/// component's own validation, which already reports it. Reports only; nothing is refused or
/// changed.
pub fn script_problems(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    check: &mut dyn FnMut(&BTreeSet<String>) -> BTreeMap<String, ScriptCheck>,
    out: &mut Vec<ValidationProblem>,
) {
    const BEHAVIOR: &str = "patina.behavior";
    let default = registry.get(BEHAVIOR).and_then(|d| {
        (d.default_json)()
            .get("asset")
            .and_then(|a| a.as_str().map(str::to_owned))
    });
    let mut attached = Vec::new();
    let space = doc.space().unwrap_or_default();
    for (&id, rec) in &doc.entities {
        let Ok(resolved) = rec.resolve_components_in(space, registry, prefabs) else {
            continue; // Reported by the built-in validator.
        };
        let Some(behavior) = resolved.get(BEHAVIOR) else {
            continue;
        };
        let asset = match behavior.get("asset") {
            Some(serde_json::Value::String(asset)) => asset.clone(),
            // What Play falls back to.
            None => match &default {
                Some(asset) => asset.clone(),
                None => continue,
            },
            Some(_) => continue, // Not a path: the component's validation reports it.
        };
        if !asset.is_empty() && crate::project_path::validate_rel(&asset).is_err() {
            continue; // Outside the project: the component's validation reports it.
        }
        attached.push((id, asset));
    }
    let used: BTreeSet<String> = attached
        .iter()
        .filter(|(_, asset)| !asset.is_empty())
        .map(|(_, asset)| asset.clone())
        .collect();
    let known = if used.is_empty() {
        BTreeMap::new()
    } else {
        check(&used)
    };
    for (id, asset) in attached {
        let state = if asset.is_empty() {
            &ScriptCheck::Missing
        } else {
            known.get(&asset).unwrap_or(&ScriptCheck::Missing)
        };
        let (code, message, diagnostic) = match state {
            ScriptCheck::Compiles => continue,
            ScriptCheck::Missing if asset.is_empty() => (
                SCRIPT_MISSING,
                format!(
                    "Entity #{} has a behavior with no script, so Play and export refuse this map. Choose a `.pscript` for it in the Inspector.",
                    id.0
                ),
                None,
            ),
            ScriptCheck::Missing => (
                SCRIPT_MISSING,
                format!(
                    "Entity #{}'s script `{asset}` is missing, so Play and export refuse this map. Restore or create it, or choose another script in the Inspector.",
                    id.0
                ),
                None,
            ),
            ScriptCheck::Fails(d) => {
                let what = match (&d.code, d.line) {
                    (Some(code), Some(line)) => format!("line {line}: {code} {}", d.title),
                    _ => d.title.clone(),
                };
                (
                    SCRIPT_UNCOMPILABLE,
                    format!(
                        "Entity #{}'s script `{asset}` does not compile ({what}), so Play and export refuse this map. Fix it in the Script Workspace.",
                        id.0
                    ),
                    Some(d.clone()),
                )
            }
        };
        out.push(ValidationProblem {
            severity: ProblemSeverity::Error,
            message,
            entity: Some(id),
            asset_ref: Some(asset),
            code: Some(code),
            diagnostic,
            asset_kind: None,
            parameter: None,
            material: None,
            size: None,
            finding: None,
        });
    }
}

/// Pluggable validator interface allowing games (like Keepkin) to add domain rules
/// alongside built-in engine scene checks (`S9`).
pub trait SceneValidator: Send + Sync {
    /// Inspects `doc` and appends any `ValidationProblem`s found.
    fn validate(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        out: &mut Vec<ValidationProblem>,
    );
}

/// Default engine scene validator checking prefab references, registered components, and field bounds.
#[derive(Debug, Default)]
pub struct BuiltInSceneValidator;

impl SceneValidator for BuiltInSceneValidator {
    fn validate(
        &self,
        doc: &SceneDocument,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        out: &mut Vec<ValidationProblem>,
    ) {
        let mut scratch = World::new();
        // A document whose space cannot be read does not open.
        let space = doc.space().unwrap_or_default();
        // Every own asset path "Use / in asset paths" fixes, from the planner the command uses,
        // so each one carries the code whatever else is wrong with its entity or component.
        let mut slash_fixes: std::collections::BTreeMap<SceneEntityId, Vec<_>> =
            std::collections::BTreeMap::new();
        for fix in crate::asset_paths::plan(doc, registry, prefabs).fixes {
            slash_fixes.entry(fix.entity).or_default().push(fix);
        }
        for (&id, rec) in &doc.entities {
            let own_fixes = slash_fixes.remove(&id).unwrap_or_default();
            for fix in &own_fixes {
                let reason = crate::project_path::validate_rel(&fix.from)
                    .err()
                    .unwrap_or_default();
                out.push(ValidationProblem {
                    code: Some(ASSET_PATH_BACKSLASH),
                    diagnostic: None,
                    asset_kind: None,
                    parameter: None,
                    material: None,
                    size: None,
                    finding: None,
                    severity: ProblemSeverity::Error,
                    message: crate::SceneSdkError::ValidationFailed {
                        component: fix.component.clone(),
                        field: fix.field.clone(),
                        reason,
                    }
                    .to_string(),
                    entity: Some(id),
                    asset_ref: Some(fix.from.clone()),
                });
            }
            if let Some(pid) = &rec.prefab
                && prefabs.get(pid).is_none()
            {
                out.push(ValidationProblem {
                    code: None,
                    diagnostic: None,
                    asset_kind: None,
                    parameter: None,
                    material: None,
                    size: None,
                    finding: None,
                    severity: ProblemSeverity::Error,
                    message: format!("Entity {} references missing prefab `{pid}`", id.0),
                    entity: Some(id),
                    asset_ref: Some(pid.clone()),
                });
                continue;
            }

            match rec.resolve_components_in(space, registry, prefabs) {
                Ok(resolved) => {
                    // Each component is judged as the scene loads it in Play and in an exported
                    // game (`ComponentDescriptor::attach`): its fields, then whether it applies.
                    // Attached to a scratch world dropped here, so nothing else is touched.
                    let entity = crate::spawn::spawn_marked(&mut scratch, space);
                    for (comp_id, val) in &resolved {
                        match registry.get(comp_id) {
                            Some(desc) => {
                                if let Err(err) = desc.attach(&mut scratch, entity, val) {
                                    // A behavior's `params` that is not an object: Play and
                                    // export refuse it, so it carries the parameter code.
                                    let params = matches!(&err,
                                        crate::SceneSdkError::ValidationFailed { component, field, .. }
                                            if component == "patina.behavior" && field == "params");
                                    // Already reported, with its code, from the planner.
                                    let slash_fix = matches!(&err,
                                        crate::SceneSdkError::ValidationFailed { component, field, .. }
                                            if own_fixes.iter().any(|f| &f.component == component && &f.field == field));
                                    if slash_fix {
                                        continue;
                                    }
                                    out.push(ValidationProblem {
                                        // A typed field refusal carries its stable code.
                                        code: params.then_some(SCRIPT_PARAM_INVALID).or_else(
                                            || err.field_refusal().map(|r| r.detail.code()),
                                        ),
                                        diagnostic: None,
                                        asset_kind: None,
                                        parameter: None,
                                        material: None,
                                        size: None,
                                        finding: None,
                                        severity: ProblemSeverity::Error,
                                        message: err.to_string(),
                                        entity: Some(id),
                                        asset_ref: params
                                            .then(|| val.get("asset").and_then(|a| a.as_str()))
                                            .flatten()
                                            .map(str::to_owned),
                                    });
                                }
                            }
                            None => out.push(ValidationProblem {
                                code: None,
                                diagnostic: None,
                                asset_kind: None,
                                parameter: None,
                                material: None,
                                size: None,
                                finding: None,
                                severity: ProblemSeverity::Error,
                                message: format!(
                                    "Entity {} uses unregistered component `{comp_id}`",
                                    id.0
                                ),
                                entity: Some(id),
                                asset_ref: None,
                            }),
                        }
                    }
                }
                Err(err) => {
                    let (code, message) = match &err {
                        crate::SceneSdkError::Space(refused) => (
                            Some(refused.code),
                            format!(
                                "Entity {} uses prefab `{}`: {refused}",
                                id.0,
                                rec.prefab.as_deref().unwrap_or_default()
                            ),
                        ),
                        _ => (None, err.to_string()),
                    };
                    out.push(ValidationProblem {
                        code,
                        diagnostic: None,
                        asset_kind: None,
                        parameter: None,
                        material: None,
                        size: None,
                        finding: None,
                        severity: ProblemSeverity::Error,
                        message,
                        entity: Some(id),
                        asset_ref: code.and(rec.prefab.clone()),
                    });
                }
            }
        }
        // Bodies and hinges judged together, as the solver stands them. They are 2D: one in a 3D
        // scene is refused above.
        #[cfg(feature = "dynamic-physics")]
        let dynamics = if space == crate::document::Space::TwoD {
            crate::dynamics::findings(doc, registry, prefabs)
        } else {
            Vec::new()
        };
        #[cfg(feature = "dynamic-physics")]
        for f in dynamics {
            out.push(ValidationProblem {
                code: Some(DYNAMICS_DROPPED),
                diagnostic: None,
                asset_kind: None,
                parameter: None,
                material: None,
                size: None,
                severity: ProblemSeverity::Error,
                message: format!(
                    "Entity #{}'s {} is dropped in Play, and export refuses this scene: {}",
                    f.entity.0,
                    f.component,
                    f.detail()
                ),
                entity: Some(f.entity),
                asset_ref: None,
                finding: Some(ProblemFinding {
                    code: f.code.to_owned(),
                    path: f.path,
                    expected: f.expected,
                    got: f.got,
                    hint: f.hint,
                }),
            });
        }
    }
}

/// Runs `BuiltInSceneValidator` plus any custom `extra_validators` against `doc`.
pub fn validate_scene(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    extra_validators: &[&dyn SceneValidator],
) -> Vec<ValidationProblem> {
    let mut problems = Vec::new();
    BuiltInSceneValidator.validate(doc, registry, prefabs, &mut problems);
    for v in extra_validators {
        v.validate(doc, registry, prefabs, &mut problems);
    }
    problems
}

/// Controlled or focused scene entity resolved in deterministic ascending [`SceneEntityId`] order
/// from an instantiated [`World`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayActor {
    /// Persistent authored scene entity ID.
    pub id: SceneEntityId,
    /// Instantiated runtime ECS handle in the preview [`World`].
    pub entity: engine_core::Entity,
    /// Logical 2D world position from the entity's [`engine_core::Transform`].
    pub position: glam::Vec2,
    /// `true` when matched via a fallback tier rather than an explicit
    /// [`crate::starter::PlayerSpawn`] component.
    pub needs_player_spawn: bool,
}

impl PreviewSession {
    /// Selects the default controlled Play actor for `doc` in this preview session.
    pub fn default_play_actor(
        &self,
        doc: &SceneDocument,
        fixed_controller: bool,
    ) -> Option<PlayActor> {
        doc.default_play_actor_with_controller(fixed_controller, self.world(), |id| {
            self.map.scene_to_ecs.get(&id).copied()
        })
    }
}

/// Whether `entity` has a dynamic or fixed rigid body, which the fixed Play controller must not
/// drive. Without `dynamic-physics` no entity has a body.
#[cfg(all(feature = "sprite-source", feature = "dynamic-physics"))]
fn has_non_kinematic_body(world: &World, entity: engine_core::Entity) -> bool {
    world
        .get::<&engine_physics_rapier2d::RigidBody2d>(entity)
        .is_ok_and(|b| b.kind != engine_physics_rapier2d::BodyKind::Kinematic)
}

#[cfg(all(feature = "sprite-source", not(feature = "dynamic-physics")))]
fn has_non_kinematic_body(_world: &World, _entity: engine_core::Entity) -> bool {
    false
}

impl SceneDocument {
    /// Whether Play and `debug_session` drive the controlled actor through the fixed isometric /
    /// platformer controller rather than the orthogonal top-down explorer controller.
    pub fn uses_fixed_play_controller_for(
        projection: engine_core::GridProjection,
        world: &World,
    ) -> bool {
        projection == engine_core::GridProjection::Isometric2to1
            || world
                .query::<(
                    &crate::starter::PlayerSpawn,
                    &crate::starter::platformer::Platformer,
                )>()
                .iter()
                .next()
                .is_some()
    }

    fn find_world_actor(
        &self,
        world: &World,
        to_ecs: &impl Fn(SceneEntityId) -> Option<engine_core::Entity>,
        needs_player_spawn: bool,
        mut pred: impl FnMut(engine_core::Entity, &World) -> bool,
    ) -> Option<PlayActor> {
        self.entities.keys().copied().find_map(|id| {
            let entity = to_ecs(id)?;
            let position = world
                .get::<&engine_core::Transform>(entity)
                .ok()?
                .position
                .truncate();
            pred(entity, world).then_some(PlayActor {
                id,
                entity,
                position,
                needs_player_spawn,
            })
        })
    }

    /// Default controlled Play actor in deterministic ascending [`SceneEntityId`] order, shared by
    /// Studio Play (`StudioState::start_play`) and MCP `debug_session` (`IsolatedSim`).
    pub fn default_play_actor(
        &self,
        world: &World,
        to_ecs: impl Fn(SceneEntityId) -> Option<engine_core::Entity>,
    ) -> Option<PlayActor> {
        let projection = self.game_projection().unwrap_or_default();
        let fixed = Self::uses_fixed_play_controller_for(projection, world);
        self.default_play_actor_with_controller(fixed, world, to_ecs)
    }

    /// Like [`Self::default_play_actor`] when `fixed_controller` has already been evaluated.
    pub fn default_play_actor_with_controller(
        &self,
        fixed_controller: bool,
        world: &World,
        to_ecs: impl Fn(SceneEntityId) -> Option<engine_core::Entity>,
    ) -> Option<PlayActor> {
        if !self
            .space()
            .is_ok_and(|s| s == crate::document::Space::TwoD)
        {
            return None;
        }
        if let Some(actor) = self.find_world_actor(world, &to_ecs, false, |e, w| {
            w.get::<&crate::starter::PlayerSpawn>(e).is_ok()
        }) {
            return Some(actor);
        }
        if fixed_controller {
            #[cfg(feature = "sprite-source")]
            {
                return self.find_world_actor(world, &to_ecs, true, |e, w| {
                    w.get::<&crate::sprite_source::SpriteSource>(e).is_ok()
                        && !has_non_kinematic_body(w, e)
                });
            }
            #[cfg(not(feature = "sprite-source"))]
            {
                return None;
            }
        }
        let found = self
            .find_world_actor(world, &to_ecs, true, |e, w| {
                w.get::<&crate::ldtk::LdtkEntityMeta>(e)
                    .is_ok_and(|m| m.identifier == "PlayerSpawn" || m.identifier == "Hero")
            })
            .or_else(|| {
                self.find_world_actor(world, &to_ecs, true, |e, w| {
                    w.get::<&engine_ecs::Name>(e).is_ok_and(|nm| {
                        nm.0 == "PlayerSpawn"
                            || nm.0 == "Player Spawn"
                            || nm.0.to_ascii_lowercase().contains("player_spawn")
                    })
                })
            });
        #[cfg(feature = "dynamic-physics")]
        let found = found.or_else(|| {
            self.find_world_actor(world, &to_ecs, true, |e, w| {
                w.get::<&engine_physics_rapier2d::RigidBody2d>(e)
                    .is_ok_and(|b| b.kind == engine_physics_rapier2d::BodyKind::Kinematic)
            })
        });
        found
    }

    /// Pre-Slice-2 actor fallback preserved for replaying older `isolated_preview_v1` journals
    /// whose recorded steps stored `"entity": null`, and for default camera/pin focus on
    /// playerless maps.
    pub fn legacy_default_play_actor(
        &self,
        world: &World,
        to_ecs: impl Fn(SceneEntityId) -> Option<engine_core::Entity>,
    ) -> Option<PlayActor> {
        if !self
            .space()
            .is_ok_and(|s| s == crate::document::Space::TwoD)
        {
            return None;
        }
        #[cfg(feature = "dynamic-physics")]
        if let Some(actor) = self.find_world_actor(world, &to_ecs, true, |e, w| {
            w.get::<&engine_physics_rapier2d::RigidBody2d>(e)
                .is_ok_and(|b| b.kind == engine_physics_rapier2d::BodyKind::Kinematic)
        }) {
            return Some(actor);
        }
        self.find_world_actor(world, &to_ecs, true, |_, _| true)
    }

    /// Default camera and pin focus when `position` and `entity` are omitted:
    /// [`Self::default_play_actor`], or [`Self::legacy_default_play_actor`] on playerless maps.
    pub fn default_focus_actor(
        &self,
        world: &World,
        to_ecs: impl Fn(SceneEntityId) -> Option<engine_core::Entity>,
    ) -> Option<PlayActor> {
        self.default_play_actor(world, &to_ecs)
            .or_else(|| self.legacy_default_play_actor(world, &to_ecs))
    }
}
