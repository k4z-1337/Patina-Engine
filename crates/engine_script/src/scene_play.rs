//! Runs a scene's attached behaviours (`patina.behavior`) the way Studio's Play mode does, for
//! exported games: the same compiler registry, the same 20 Hz authority tick, the same
//! interaction radius, and `say` lines delivered to the one local player.
#![forbid(unsafe_code)]

use crate::{
    BehaviorRegistry, CompiledBehavior, DiagnosticSeverity, InteractionIntent, ScriptRuntime,
    ScriptValue, TickOutcome, compile_package, compile_pscript,
};
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument};
use serde_json::Value;
use std::collections::BTreeMap;

/// Scripts tick at 20 Hz in Play mode and in games.
pub const SCRIPT_HZ: u32 = 20;
/// A player interacts with the nearest scripted entity within this many tiles.
pub const INTERACT_RADIUS_TILES: f32 = 1.85;
/// The single local player's session name.
pub const LOCAL_SESSION: &str = "local";
/// Largest `.pscript` source a scene may carry, in bytes.
pub const MAX_SCRIPT_BYTES: u64 = 256 * 1024;

/// The starter player's logical centre on the world grid, measured from
/// (0, 0) in scene tiles. Layer offsets and the camera affect drawing only.
/// At half-cell boundaries the cell on the right or below owns the point.
pub fn player_cell(
    world: &engine_core::World,
    player: engine_core::Entity,
    tile_size: f32,
) -> Option<[i32; 2]> {
    if !tile_size.is_finite() || tile_size <= 0. {
        return None;
    }
    let pos = world.get::<&engine_core::Transform>(player).ok()?.xy();
    let cell = (pos.as_dvec2() / f64::from(tile_size) + glam::DVec2::splat(0.5)).floor();
    cell.to_array()
        .iter()
        .all(|v| (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(v))
        .then(|| cell.as_ivec2().to_array())
}

/// Compiler registry for scene scripts: Patina's built-in verbs, as Studio's Script Workspace
/// uses.
pub fn script_registry() -> BehaviorRegistry {
    let mut registry = BehaviorRegistry::with_patina_defaults();
    registry.freeze();
    registry
}

/// A `patina.behavior` parameter override from scene JSON. Booleans, integers and strings
/// are the authored parameter types; anything else is an error naming what was found.
pub fn json_to_script_value(value: &Value) -> Result<ScriptValue, String> {
    match value {
        Value::Bool(b) => Ok(ScriptValue::Bool(*b)),
        Value::Number(n) => n
            .as_i64()
            .map(ScriptValue::Int)
            .ok_or_else(|| format!("expected a whole number, got {n}")),
        Value::String(s) => Ok(ScriptValue::Text(s.clone())),
        other => Err(format!(
            "expected a bool, whole number or text, got {other}"
        )),
    }
}

/// Why export refuses one override in `patina.behavior.params`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamFault {
    /// Not a bool, whole number or text ([`json_to_script_value`]'s error).
    NotAValue(String),
    /// Not a parameter of the script, or not of its type ([`crate::runtime::check_override`]).
    Override(crate::runtime::OverrideError),
}

/// One refused override: its name, its authored value and why.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamProblem {
    pub name: String,
    pub value: Value,
    pub fault: ParamFault,
}

impl ParamProblem {
    /// What export says when it refuses this override on `entity`, whose script is `asset`.
    pub fn refusal(&self, entity: u64, asset: &str) -> String {
        match &self.fault {
            ParamFault::NotAValue(e) => {
                format!("Entity {entity} behavior parameter {}: {e}", self.name)
            }
            ParamFault::Override(e) => format!("Entity {entity}: {}", e.message(&self.name, asset)),
        }
    }
}

/// Every override in `params` that export refuses for `behavior`, in name order: the
/// conversion [`attachments`] makes, then the rule [`ScriptRuntime::spawn_instance`] applies.
/// Judges only; compiles and runs nothing.
pub fn param_problems(
    behavior: &CompiledBehavior,
    params: &serde_json::Map<String, Value>,
) -> Vec<ParamProblem> {
    let mut out = Vec::new();
    for (name, value) in params {
        let fault = match json_to_script_value(value) {
            Err(e) => ParamFault::NotAValue(e),
            Ok(v) => match crate::runtime::check_override(behavior, name, &v) {
                Ok(()) => continue,
                Err(e) => ParamFault::Override(e),
            },
        };
        out.push(ParamProblem {
            name: name.clone(),
            value: value.clone(),
            fault,
        });
    }
    out
}

/// One problem for each override export refuses ([`param_problems`]), on each entity whose
/// `patina.behavior`, resolved through its prefab, has a script `behavior` returns: the host's
/// compiled copy (Studio: the one its Play registers; MCP: the project file, compiled as export
/// compiles it). A script it does not return is missing or does not compile, which is reported
/// already. An invalid `params` shape is reported by the component's validation.
/// After the refusals, warn once per shadowed name in each script with a valid attachment.
pub fn param_validation<'a>(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    behavior: &dyn Fn(&str) -> Option<&'a CompiledBehavior>,
    out: &mut Vec<engine_scene::preview::ValidationProblem>,
) {
    use crate::runtime::OverrideError;
    use engine_scene::preview::{
        ProblemParameter, ProblemSeverity, SCRIPT_PARAM_INVALID, SCRIPT_PARAM_SHADOWED,
        SCRIPT_PARAM_UNKNOWN, ValidationProblem,
    };
    let empty = serde_json::Map::new();
    let mut attached = BTreeMap::new();
    let default = registry.get("patina.behavior").and_then(|d| {
        (d.default_json)()
            .get("asset")
            .and_then(|a| a.as_str().map(str::to_owned))
    });
    for (&id, record) in &doc.entities {
        let Ok(resolved) = record.resolve_components(registry, prefabs) else {
            continue;
        };
        let Some(component) = resolved.get("patina.behavior") else {
            continue;
        };
        let params = match component.get("params") {
            Some(Value::Object(params)) => params,
            None | Some(Value::Null) => &empty,
            Some(_) => continue,
        };
        let asset = match component.get("asset") {
            Some(Value::String(asset)) => asset.clone(),
            None => match &default {
                Some(asset) => asset.clone(),
                None => continue,
            },
            Some(_) => continue,
        };
        let Some(compiled) = behavior(&asset) else {
            continue;
        };
        let refused = param_problems(compiled, params);
        if refused.is_empty() {
            // The name collision belongs to the script. Focus the first valid
            // attachment even if the script is shared by many prefab instances.
            if compiled.params.len() > 1 {
                attached.entry(asset).or_insert((id, compiled));
            }
            continue;
        }
        for p in refused {
            let name = &p.name;
            let (code, message, expected, got) = match &p.fault {
                ParamFault::NotAValue(e) => (
                    SCRIPT_PARAM_INVALID,
                    format!(
                        "Entity #{}'s parameter `{name}` for `{asset}` cannot be used: {e}. Play and export refuse this map; fix it in the Inspector.",
                        id.0
                    ),
                    Some(if p.value.is_number() {
                        "a whole number".to_owned()
                    } else {
                        "a bool, whole number or text".to_owned()
                    }),
                    p.value.to_string(),
                ),
                ParamFault::Override(OverrideError::Unknown) => (
                    SCRIPT_PARAM_UNKNOWN,
                    format!(
                        "Entity #{}'s script `{asset}` has no parameter `{name}`, so Play and export refuse this map. Remove it, or correct its name, in the Inspector.",
                        id.0
                    ),
                    None,
                    json_to_script_value(&p.value)
                        .map(|v| v.script_type().display_name())
                        .unwrap_or_default(),
                ),
                ParamFault::Override(OverrideError::WrongType { got, expected }) => (
                    SCRIPT_PARAM_INVALID,
                    format!(
                        "Entity #{}'s parameter `{name}` is {}, but `{asset}` declares it {}, so Play and export refuse this map. Fix it in the Inspector.",
                        id.0,
                        got.display_name(),
                        expected.display_name()
                    ),
                    Some(expected.display_name()),
                    got.display_name(),
                ),
            };
            out.push(ValidationProblem {
                severity: ProblemSeverity::Error,
                message,
                entity: Some(id),
                asset_ref: Some(asset.clone()),
                code: Some(code),
                diagnostic: None,
                asset_kind: None,
                parameter: Some(ProblemParameter {
                    name: name.clone(),
                    expected,
                    got,
                }),
                material: None,
                size: None,
                finding: None,
            });
        }
    }
    // Compiled parameters are keyed by authored name, including inherited fields.
    // Only a renamed parameter can own a stable ID matching another field's name.
    for (asset, (id, compiled)) in attached {
        for owner in compiled.params.values() {
            if owner.stable_id == owner.authored_name {
                continue;
            }
            let Some(field) = compiled.params.get(&owner.stable_id) else {
                continue;
            };
            out.push(ValidationProblem {
                severity: ProblemSeverity::Warning,
                code: Some(SCRIPT_PARAM_SHADOWED),
                entity: Some(id),
                asset_ref: Some(asset.clone()),
                message: format!(
                    "In `{asset}`, the override key `{name}` selects `{}` by stable ID. To override the parameter named `{name}`, use its own stable ID `{}`.",
                    owner.authored_name, field.stable_id, name = field.authored_name
                ),
                diagnostic: None,
                parameter: None,
                asset_kind: None,
                material: None,
                size: None,
                finding: None,
            });
        }
    }
}

/// One scripted entity: its scene ID, its `.pscript` asset and its parameter overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct Attachment {
    /// Stable scene entity ID, used as the script instance ID.
    pub entity: u64,
    /// Project-relative `.pscript` path.
    pub asset: String,
    /// Parameter overrides by authored name.
    pub params: BTreeMap<String, ScriptValue>,
}

/// A script attachment that could not be resolved, read or started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachmentError {
    /// Scene entity carrying the behavior.
    pub entity: u64,
    /// Script path, when the behavior has resolved to one.
    pub asset: Option<String>,
    /// The same refusal shown by [`attachments`] or [`ScenePlay::start`].
    pub message: String,
}

impl std::fmt::Display for AttachmentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AttachmentError {}

/// Every `patina.behavior` attached in `doc`, in scene order, with prefabs resolved.
pub fn attachments(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<Vec<Attachment>, String> {
    attachments_checked(doc, registry, prefabs).map_err(|e| e.message)
}

/// Resolve [`attachments`] with the entity and available asset path on failure.
pub fn attachments_checked(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<Vec<Attachment>, AttachmentError> {
    let mut out = Vec::new();
    for (id, record) in &doc.entities {
        let problem = |asset: Option<&str>, message| AttachmentError {
            entity: id.0,
            asset: asset.map(str::to_owned),
            message,
        };
        let resolved = record
            .resolve_components(registry, prefabs)
            .map_err(|e| problem(None, e.to_string()))?;
        let Some(behavior) = resolved.get("patina.behavior") else {
            continue;
        };
        let asset = behavior
            .get("asset")
            .and_then(Value::as_str)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                problem(
                    None,
                    format!("Entity {} has a behavior with no script asset", id.0),
                )
            })?;
        let mut params = BTreeMap::new();
        if let Some(value) = behavior
            .get("params")
            .filter(|v| !v.is_object() && !v.is_null())
        {
            // The field's own validation, as Studio's Play judges it.
            registry
                .validate_property("patina.behavior", "params", value)
                .map_err(|e| problem(Some(asset), format!("Entity {}: {e}", id.0)))?;
        }
        if let Some(obj) = behavior.get("params").and_then(Value::as_object) {
            for (name, value) in obj {
                let value = json_to_script_value(value).map_err(|e| {
                    problem(
                        Some(asset),
                        format!("Entity {} behavior parameter {name}: {e}", id.0),
                    )
                })?;
                params.insert(name.clone(), value);
            }
        }
        out.push(Attachment {
            entity: id.0,
            asset: asset.to_owned(),
            params,
        });
    }
    Ok(out)
}

/// Compile `sources` (path → `.pscript` text) as one package. Fails with the first error as
/// `path line N: CODE title`. The same check as [`check_scripts`], which says it in parts.
pub fn compile_scripts(
    sources: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, CompiledBehavior>, String> {
    check_scripts(sources).map_err(|e| e.to_string())
}

/// Why [`check_scripts`] refused a set of scripts: the first error, and where it is.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptsError {
    /// The script the error is in; `None` for an error found while linking the package.
    pub path: Option<String>,
    /// The compiler's diagnostic, with its code and location; `None` when a script compiled
    /// without one but produced no behavior.
    pub diagnostic: Option<Box<crate::ScriptDiagnostic>>,
    /// For a linking error, the scripts that extend another and so were linked, in path order.
    pub linked: Vec<String>,
}

impl std::fmt::Display for ScriptsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let place = self.path.as_deref().unwrap_or("script package");
        match &self.diagnostic {
            Some(e) => write!(f, "{place} line {}: {} {}", e.span.line, e.code, e.title),
            None => write!(f, "{place} did not compile"),
        }
    }
}

/// Compile `sources` (path → `.pscript` text) as one package, as Play in an exported game and
/// [`compile_scripts`] do. Each self-contained file is compiled alone first, so an error names
/// its file; then the package links `extends` hierarchies.
pub fn check_scripts(
    sources: &BTreeMap<String, String>,
) -> Result<BTreeMap<String, CompiledBehavior>, ScriptsError> {
    let registry = script_registry();
    let first_error = |diagnostics: &[crate::ScriptDiagnostic]| {
        diagnostics
            .iter()
            .find(|d| d.severity == DiagnosticSeverity::Error)
            .cloned()
    };
    let mut linked = Vec::new();
    for (path, source) in sources {
        let single = compile_pscript(path, source, &registry);
        let extends = single
            .ast
            .as_ref()
            .is_some_and(|ast| ast.object.extends.is_some());
        if extends {
            linked.push(path.clone());
        } else if let Some(error) = first_error(&single.diagnostics) {
            return Err(ScriptsError {
                path: Some(path.clone()),
                diagnostic: Some(Box::new(error)),
                linked: Vec::new(),
            });
        }
    }
    let package = compile_package(sources, &registry);
    if let Some(error) = first_error(&package.diagnostics) {
        return Err(ScriptsError {
            path: None,
            diagnostic: Some(Box::new(error)),
            linked,
        });
    }
    for path in sources.keys() {
        if !package.artifacts.contains_key(path) {
            return Err(ScriptsError {
                path: Some(path.clone()),
                diagnostic: None,
                linked: Vec::new(),
            });
        }
    }
    Ok(package.artifacts)
}

/// Every script in `sources` that [`check_scripts`] refuses, each with its first error. The
/// scripts are checked together as an export checks them; after each refusal the refused
/// script is set aside and the rest checked again, so one broken script does not hide another.
/// A linking error is charged to the scripts that were linked (`extends`).
pub fn failing_scripts(sources: &BTreeMap<String, String>) -> BTreeMap<String, ScriptsError> {
    compiled_scripts(sources).1
}

/// [`failing_scripts`], with what the rest compile to: each script export accepts, compiled
/// as export compiles it, and each it refuses, with why.
pub fn compiled_scripts(
    sources: &BTreeMap<String, String>,
) -> (
    BTreeMap<String, CompiledBehavior>,
    BTreeMap<String, ScriptsError>,
) {
    let mut left = sources.clone();
    let mut failing = BTreeMap::new();
    let mut compiled = BTreeMap::new();
    while !left.is_empty() {
        let error = match check_scripts(&left) {
            Ok(artifacts) => {
                compiled = artifacts;
                break;
            }
            Err(error) => error,
        };
        let blamed = match &error.path {
            Some(path) => vec![path.clone()],
            None if !error.linked.is_empty() => error.linked.clone(),
            None => left.keys().cloned().collect(),
        };
        for path in blamed {
            left.remove(&path);
            failing.insert(path, error.clone());
        }
    }
    (compiled, failing)
}

/// How a host's compiled copy of a script stands for validation: refused on its first error,
/// as Studio's Play refuses it, else compiling.
pub fn held_check(result: &crate::CompileResult) -> engine_scene::preview::ScriptCheck {
    match result
        .diagnostics
        .iter()
        .find(|d| d.severity == DiagnosticSeverity::Error)
    {
        Some(error) => engine_scene::preview::ScriptCheck::Fails(diagnostic_problem(error)),
        None => engine_scene::preview::ScriptCheck::Compiles,
    }
}

/// `error` as a validation problem's diagnostic: its compiler code and location when it has
/// them.
pub fn problem_diagnostic(error: &ScriptsError) -> engine_scene::preview::ProblemDiagnostic {
    match &error.diagnostic {
        Some(d) => diagnostic_problem(d),
        None => engine_scene::preview::ProblemDiagnostic {
            code: None,
            title: "did not compile".to_owned(),
            line: None,
            column: None,
        },
    }
}

/// Compiler diagnostic `d` as a validation problem's diagnostic.
pub fn diagnostic_problem(d: &crate::ScriptDiagnostic) -> engine_scene::preview::ProblemDiagnostic {
    engine_scene::preview::ProblemDiagnostic {
        code: Some(d.code.clone()),
        title: d.title.clone(),
        line: Some(d.span.line),
        column: Some(d.span.col),
    }
}

/// Why the scene's scripts could not start.
#[derive(Debug, Clone, PartialEq)]
pub enum StartError {
    /// A source or package failed compilation.
    Compile(ScriptsError),
    /// An entity's script instance could not be created.
    Attachment(AttachmentError),
}

impl std::fmt::Display for StartError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(error) => std::fmt::Display::fmt(error, f),
            Self::Attachment(error) => std::fmt::Display::fmt(error, f),
        }
    }
}

impl std::error::Error for StartError {}

/// A scene's running scripts.
pub struct ScenePlay {
    runtime: ScriptRuntime,
    tick: u64,
    next_sequence: u64,
    pending: Vec<u64>,
}

impl ScenePlay {
    /// Compile `sources`, register them, and start one instance per attachment. The player is
    /// `player` (its scene entity ID), the recipient of `say ... to player`.
    pub fn start(
        sources: &BTreeMap<String, String>,
        attachments: &[Attachment],
        player: u64,
    ) -> Result<Self, String> {
        Self::start_checked(sources, attachments, player).map_err(|e| e.to_string())
    }

    /// Start as [`Self::start`] does, retaining the compiler diagnostic or failing attachment.
    pub fn start_checked(
        sources: &BTreeMap<String, String>,
        attachments: &[Attachment],
        player: u64,
    ) -> Result<Self, StartError> {
        let artifacts = check_scripts(sources).map_err(StartError::Compile)?;
        let mut runtime = ScriptRuntime::new();
        runtime.register_session(LOCAL_SESSION, player);
        for artifact in artifacts.into_values() {
            runtime.register_behavior(artifact);
        }
        for a in attachments {
            runtime
                .spawn_instance(a.entity, &a.asset, a.params.clone())
                .map_err(|e| {
                    StartError::Attachment(AttachmentError {
                        entity: a.entity,
                        asset: Some(a.asset.clone()),
                        message: format!("Entity {}: {e}", a.entity),
                    })
                })?;
        }
        Ok(Self {
            runtime,
            tick: 0,
            next_sequence: 0,
            pending: Vec::new(),
        })
    }

    /// Publish the menu's kept text on close, as in [`ScriptRuntime::set_menu_answers`].
    pub fn set_menu_answers(&mut self, answers: BTreeMap<(String, String), String>) {
        self.runtime.set_menu_answers(answers);
    }

    /// Update the read-only position for `patina.player_in_area` before the next tick.
    pub fn set_player_cell(&mut self, cell: Option<[i32; 2]>) {
        self.runtime.set_player_cell(cell);
    }

    /// Whether `entity` runs a script.
    pub fn is_scripted(&self, entity: u64) -> bool {
        self.runtime.instances().contains_key(&entity)
    }

    /// Queue an interaction with `target` for the next tick.
    pub fn interact(&mut self, target: u64) {
        self.pending.push(target);
    }

    /// Run one 20 Hz authority tick with the queued interactions.
    pub fn step(&mut self) -> TickOutcome {
        let intents: Vec<_> = self
            .pending
            .drain(..)
            .map(|target| {
                // The runtime treats sequence 0 as already accepted; sessions count from 1.
                self.next_sequence += 1;
                let sequence = self.next_sequence;
                InteractionIntent {
                    session: LOCAL_SESSION.to_owned(),
                    sequence,
                    target,
                }
            })
            .collect();
        let tick = self.tick;
        self.tick += 1;
        self.runtime.step_tick(tick, &intents, None)
    }

    /// Ticks run so far.
    pub fn ticks(&self) -> u64 {
        self.tick
    }
}

/// The scripted entity nearest `player` within [`INTERACT_RADIUS_TILES`], by position (both
/// positions are tile top-left corners, as in Play mode). Ties go to the lower ID.
pub fn nearest_interactable(
    player: glam::Vec2,
    scripted: impl IntoIterator<Item = (u64, glam::Vec2)>,
    tile_size: f32,
) -> Option<u64> {
    let radius = tile_size * INTERACT_RADIUS_TILES;
    scripted
        .into_iter()
        .map(|(id, pos)| (pos.distance(player), id))
        .filter(|(d, _)| *d <= radius)
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, id)| id)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GUIDE: &str =
        include_str!("../../../tools/distribution/templates/Meadowbrook/behaviors/guide.pscript");

    #[test]
    fn player_area_uses_the_current_cell_including_negative_edges() {
        let mut world = engine_core::World::new();
        let actor = world.spawn((engine_core::Transform::from_xy(-48., 16.),));
        assert_eq!(player_cell(&world, actor, 32.), Some([-1, 1]));
        assert_eq!(player_cell(&world, actor, 0.), None);
        let distant = world.spawn((engine_core::Transform::from_xy(f32::MAX, 0.),));
        assert_eq!(player_cell(&world, distant, 1.), None);
        let watch = Attachment {
            entity: 2,
            asset: "watch.pscript".into(),
            params: BTreeMap::new(),
        };
        let source = r#"object Watch
  on interact(player)
    if patina.player_in_area(left: -1, top: -2, right: 2, bottom: 1)
      say "inside" to player
    else
      say "outside" to player
    end
  end
end"#;
        let start = |source: &str| {
            ScenePlay::start(
                &BTreeMap::from([(watch.asset.clone(), source.to_owned())]),
                std::slice::from_ref(&watch),
                1,
            )
            .unwrap()
        };
        let mut play = start(source);
        for (cell, expected) in [
            (None, "outside"),
            (player_cell(&world, actor, 32.), "inside"),
            (Some([2, -2]), "inside"),
            (Some([-2, 1]), "outside"),
            (Some([0, 2]), "outside"),
            (Some([i32::MIN, i32::MAX]), "outside"),
        ] {
            play.set_player_cell(cell);
            play.interact(2);
            let out = play.step();
            assert!(out.diagnostics.is_empty(), "{:?}", out.diagnostics);
            assert_eq!(out.dialogue[0].text, expected);
        }
        let mut invalid = start(&source.replace("left: -1", "left: 3"));
        invalid.interact(2);
        let refused = invalid.step();
        assert!(refused.dialogue.is_empty());
        assert_eq!(refused.diagnostics[0].code, "PS0201");
        assert!(refused.diagnostics[0].message.contains("left <= right"));
    }

    #[test]
    fn menu_answer_queries_share_the_latest_snapshot() {
        let registry = script_registry();
        for id in ["patina.has_menu_answer", "patina.menu_answer"] {
            assert_eq!(
                registry.query(id).unwrap().access,
                crate::AccessFootprint::SharedWorld
            );
        }
        let source = include_str!("../../../testdata/accessibility/menu_answers.pscript");
        let reader = Attachment {
            entity: 2,
            asset: "reader.pscript".into(),
            params: BTreeMap::new(),
        };
        let sources = BTreeMap::from([(reader.asset.clone(), source.to_owned())]);
        let mut play = ScenePlay::start(&sources, &[reader], 1).unwrap();
        let read = |play: &mut ScenePlay| {
            play.interact(2);
            let mut outcome = play.step();
            assert!(outcome.diagnostics.is_empty(), "{:?}", outcome.diagnostics);
            outcome.dialogue.remove(0).text
        };
        assert_eq!(read(&mut play), "absent");
        for (value, expected) in [("Ari", "Ari"), (" Zoë ", " Zoë "), ("", "cleared")] {
            play.set_menu_answers(BTreeMap::from([(
                ("welcome".into(), "name".into()),
                value.into(),
            )]));
            assert_eq!(read(&mut play), expected);
        }
        play.set_menu_answers(BTreeMap::new());
        assert_eq!(read(&mut play), "absent");
    }

    /// Its handler's `(` is left open (its first error, item 177), so the handler takes the
    /// object's `end` and the object is left open too.
    const BROKEN: &str = "object Broken\n  on oops(\nend\n";

    /// Export's refusal reads as before, and validation sees the same error in parts.
    #[test]
    fn check_scripts_says_in_parts_what_compile_scripts_says() {
        let sources = BTreeMap::from([
            ("behaviors/a.pscript".to_owned(), GUIDE.to_owned()),
            ("behaviors/b.pscript".to_owned(), BROKEN.to_owned()),
        ]);
        let said = compile_scripts(&sources).unwrap_err();
        assert_eq!(said, "behaviors/b.pscript line 2: PS0001 Expected `)`");
        let error = check_scripts(&sources).unwrap_err();
        assert_eq!(error.to_string(), said);
        assert_eq!(error.path.as_deref(), Some("behaviors/b.pscript"));
        assert_eq!(
            ScenePlay::start_checked(&sources, &[], 1).err(),
            Some(StartError::Compile(error.clone()))
        );
        assert_eq!(
            ScenePlay::start(&sources, &[], 1).err().as_ref(),
            Some(&said)
        );
        let d = problem_diagnostic(&error);
        assert_eq!(
            (d.code.as_deref(), d.line, d.column),
            (Some("PS0001"), Some(2), Some(11))
        );
        assert!(
            check_scripts(&BTreeMap::from([(
                "g.pscript".to_owned(),
                GUIDE.to_owned()
            )]))
            .is_ok()
        );
    }

    /// Every refused script is found, each with its own first error; a linking error is
    /// charged to the script that extends.
    #[test]
    fn failing_scripts_finds_every_refused_script() {
        let sources = BTreeMap::from([
            ("a.pscript".to_owned(), BROKEN.to_owned()),
            ("b.pscript".to_owned(), GUIDE.to_owned()),
            (
                "c.pscript".to_owned(),
                "object C\n  on interact(\nend\n".to_owned(),
            ),
            (
                "d.pscript".to_owned(),
                "object Child extends Nowhere\nend\n".to_owned(),
            ),
        ]);
        let failing = failing_scripts(&sources);
        assert_eq!(
            failing.keys().map(String::as_str).collect::<Vec<_>>(),
            ["a.pscript", "c.pscript", "d.pscript"]
        );
        assert_eq!(failing["a.pscript"].path.as_deref(), Some("a.pscript"));
        assert_eq!(failing["c.pscript"].path.as_deref(), Some("c.pscript"));
        assert_eq!(failing["d.pscript"].linked, ["d.pscript"]);
        assert!(
            failing_scripts(&BTreeMap::from([(
                "b.pscript".to_owned(),
                GUIDE.to_owned()
            )]))
            .is_empty()
        );
    }

    /// Validation's judgement of each override is the one export makes: the same refusals,
    /// in the same words, from `attachments` and `spawn_instance`.
    #[test]
    fn param_problems_refuse_what_play_and_export_refuse() {
        let source = "object P\n  param visits: Int = 0\n  param greeting: Text = \"Hi\"\nend\n";
        let sources = BTreeMap::from([("p.pscript".to_owned(), source.to_owned())]);
        let compiled = check_scripts(&sources)
            .unwrap()
            .remove("p.pscript")
            .unwrap();
        let params = |v: serde_json::Value| v.as_object().unwrap().clone();
        let mut registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::new();
        crate::register_authoring(&mut registry, &mut prefabs);
        assert!(
            param_problems(
                &compiled,
                &params(serde_json::json!({"visits": 2, "greeting": "Yo"}))
            )
            .is_empty()
        );
        for (given, said) in [
            (
                serde_json::json!({"vists": 2}),
                "Entity 7: Unknown parameter `vists` on behavior `p.pscript`.",
            ),
            (
                serde_json::json!({"visits": "2"}),
                "Entity 7: Invalid parameter `visits` on `p.pscript`: got `Text`, expected `Int`.",
            ),
            (
                serde_json::json!({"visits": 2.5}),
                "Entity 7 behavior parameter visits: expected a whole number, got 2.5",
            ),
        ] {
            let found = param_problems(&compiled, &params(given.clone()));
            assert_eq!(found.len(), 1, "{given}");
            assert_eq!(found[0].refusal(7, "p.pscript"), said);
            let doc: SceneDocument = serde_json::from_value(serde_json::json!({
                "schema_version": 1, "name": "Test", "tile_size": 16, "next_entity_id": 8,
                "tile_layers": [], "entities": {"7": {"id": 7, "components": {
                    "patina.behavior": {"asset": "p.pscript", "params": given}
                }}}
            }))
            .unwrap();
            let expected = AttachmentError {
                entity: 7,
                asset: Some("p.pscript".into()),
                message: said.into(),
            };
            let attached = attachments_checked(&doc, &registry, &prefabs);
            // What the runtime itself says, for the overrides it can be given.
            if let Ok(value) = json_to_script_value(&found[0].value) {
                let attached = attached.unwrap();
                assert_eq!(
                    ScenePlay::start_checked(&sources, &attached, 1).err(),
                    Some(StartError::Attachment(expected))
                );
                assert_eq!(
                    ScenePlay::start(&sources, &attached, 1).err().as_deref(),
                    Some(said)
                );
                let mut rt = ScriptRuntime::new();
                rt.register_behavior(compiled.clone());
                let overrides = BTreeMap::from([(found[0].name.clone(), value)]);
                let refused = rt.spawn_instance(7, "p.pscript", overrides).unwrap_err();
                assert_eq!(format!("Entity 7: {refused}"), said);
            } else {
                assert_eq!(attached.unwrap_err(), expected);
                assert_eq!(attachments(&doc, &registry, &prefabs).unwrap_err(), said);
            }
        }
    }

    #[test]
    fn the_guide_greets_once_then_gives_a_hint_on_the_next_interaction() {
        let sources = BTreeMap::from([("behaviors/guide.pscript".to_owned(), GUIDE.to_owned())]);
        let guide = Attachment {
            entity: 2,
            asset: "behaviors/guide.pscript".into(),
            params: BTreeMap::new(),
        };
        let mut play = ScenePlay::start(&sources, &[guide], 3).unwrap();
        assert!(play.is_scripted(2) && !play.is_scripted(3));
        assert!(play.step().dialogue.is_empty(), "nobody spoke unprompted");
        let mut said = Vec::new();
        for _ in 0..2 {
            play.interact(2);
            let out = play.step();
            let cue = &out.dialogue[0];
            assert_eq!((cue.from, cue.to), (2, 3), "the guide speaks to the player");
            said.push(cue.text.clone());
        }
        assert_eq!(
            said,
            [
                "Welcome to Meadowbrook! The old bridge is east of here.",
                "Take care near the tall grass north of the path!"
            ]
        );
        assert_eq!(play.ticks(), 3);
    }

    #[test]
    fn a_broken_script_names_its_file_and_line() {
        let sources = BTreeMap::from([(
            "behaviors/bad.pscript".to_owned(),
            "object Bad\n  on interact(player)\n    sayy \"hi\" to player\n  end\nend\n".to_owned(),
        )]);
        let err = compile_scripts(&sources).unwrap_err();
        assert!(err.starts_with("behaviors/bad.pscript line 3:"), "{err}");
    }

    #[test]
    fn interaction_picks_the_nearest_scripted_entity_in_reach() {
        use glam::Vec2;
        let near = [(5, Vec2::new(40.0, 0.0)), (4, Vec2::new(0.0, 50.0))];
        assert_eq!(nearest_interactable(Vec2::ZERO, near, 32.0), Some(5));
        // 1.85 tiles of 32 px is 59.2 px.
        assert_eq!(
            nearest_interactable(Vec2::ZERO, [(1, Vec2::new(60.0, 0.0))], 32.0),
            None
        );
        let tie = [(9, Vec2::new(10.0, 0.0)), (7, Vec2::new(-10.0, 0.0))];
        assert_eq!(nearest_interactable(Vec2::ZERO, tie, 32.0), Some(7));
    }

    #[test]
    fn parameter_overrides_must_be_authored_types() {
        assert_eq!(
            json_to_script_value(&serde_json::json!(3)).unwrap(),
            ScriptValue::Int(3)
        );
        assert!(json_to_script_value(&serde_json::json!(1.5)).is_err());
        assert!(json_to_script_value(&serde_json::json!([1])).is_err());
    }
}
