//! `scene_validate`: the scene's problems, from the same code as Studio's Problems list.
use crate::{
    navigation,
    session::{ToolResult, arguments, failure},
};
use engine_scene::preview::ValidationProblem;
use engine_scene::starter::StarterSceneValidator;
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument};
use engine_sprite::project_checks::{ImportChecks, scene_problems as shared_scene_problems};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

mod budget;
mod diagnostics;
mod journey;
mod routes;

/// Problems reported in one response; the rest are counted in `total`.
pub(crate) const MAX_REPORTED_PROBLEMS: usize = 256;

/// The problems Studio shows for `doc` with its default validators.
pub(crate) fn scene_problems(
    root: &Path,
    scene_folder: &str,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    scripts: &engine_script::drafts::ScriptDrafts,
    checks: &mut ImportChecks,
) -> Vec<ValidationProblem> {
    shared_scene_problems(
        engine_sprite::project_checks::ScenePlace {
            root: Some(root),
            folder: Some(scene_folder),
        },
        doc,
        registry,
        prefabs,
        &[&StarterSceneValidator],
        // A script the session holds a draft of is checked as that draft, as Studio checks its
        // own; any other is the project's file, compiled as export does.
        &|rel| scripts.documents.get(rel).map(|d| &d.compile),
        checks,
    )
}

/// One problem as JSON: entity IDs are decimal strings, as in every other tool.
/// A problem with a stable code (`engine_scene::preview::SCRIPT_MISSING`) carries it as `code`,
/// and one with a compiler diagnostic (`SCRIPT_UNCOMPILABLE`) carries it as `diagnostic`. One
/// a shared command fixes (`ASSET_PATH_BACKSLASH`) carries the call as `fix`.
pub(crate) fn problem_json(p: &ValidationProblem) -> Value {
    let mut out = json!({
        "severity": p.severity.as_str(),
        "message": p.message,
        "entity": p.entity.map(|id| id.0.to_string()),
        "asset_ref": p.asset_ref,
    });
    if let Some(code) = p.code {
        out["code"] = json!(code);
    }
    if p.code == Some(engine_scene::preview::ASSET_PATH_BACKSLASH) {
        out["fix"] = json!({"tool": "transaction_apply", "label": engine_scene::asset_paths::LABEL,
            "edits": [{"op": "asset_paths.use_slash"}]});
    }
    if let Some(d) = &p.diagnostic {
        out["diagnostic"] = json!({"code": d.code, "title": d.title, "line": d.line,
            "column": d.column});
    }
    if let Some(kind) = p.asset_kind {
        out["asset_kind"] = json!(kind);
    }
    if let Some(size) = &p.size {
        // Decimal strings, as revisions are: a u64 can exceed a JSON reader's exact integers.
        out["size"] = json!({"bytes": size.bytes.to_string(), "cap": size.cap.to_string()});
    }
    if let Some(material) = &p.material {
        out["material"] = json!(material);
    }
    if let Some(f) = &p.finding {
        out["finding"] = json!({"code": f.code, "path": f.path, "expected": f.expected,
            "got": f.got, "hint": f.hint});
    }
    if let Some(param) = &p.parameter {
        out["parameter"] =
            json!({"name": param.name, "expected": param.expected, "got": param.got});
    }
    out
}

pub(crate) fn report(problems: &[ValidationProblem], revision: u64) -> Value {
    with_checks(problems, revision, &[])
}

/// A slice of problems is limited by the in-memory scene and its sources.
/// Convert at the diagnostic boundary, including every truncated entry.
fn count(n: usize) -> u64 {
    u64::try_from(n).expect("a single allocated list on supported targets fits u64")
}

fn with_checks(problems: &[ValidationProblem], revision: u64, checks: &[Value]) -> Value {
    let severity_count = |s| count(problems.iter().filter(|p| p.severity == s).count());
    // Two independently allocated, non-zero-sized slices fit in u64 even at
    // the allocation limit on a 64-bit host. A request adds only bounded checks.
    let total = count(problems.len()) + count(checks.len());
    let rows = checks
        .iter()
        .cloned()
        .chain(problems.iter().map(problem_json))
        .take(MAX_REPORTED_PROBLEMS)
        .collect::<Vec<_>>();
    let diagnostics = diagnostics::collect(&rows, revision);
    // Diagnostics are a prefix of rows, which is a prefix of all findings.
    let omitted = total - count(diagnostics.len());
    json!({
        "problems":rows,"diagnostics":diagnostics,"omitted_diagnostics":omitted,"mutated":false,
        "total": total,
        "errors": severity_count(engine_scene::preview::ProblemSeverity::Error)+count(checks.len()),
        "warnings": severity_count(engine_scene::preview::ProblemSeverity::Warning),
        "truncated": total > count(MAX_REPORTED_PROBLEMS),
        "revision": revision.to_string(),
    })
}

pub(crate) fn routes_schema() -> Value {
    routes::schema()
}

pub(crate) fn input_schema() -> Value {
    json!({"type":"object","additionalProperties":false,"properties":{
        "routes":routes_schema(),"budget":budget::schema(),"journey":engine_playtest::journey::journey_schema()
    }})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checks {
    routes: Option<Vec<navigation::Request>>,
    budget: Option<budget::Request>,
    journey: Option<engine_playtest::journey::Journey>,
}

fn problem(
    code: &str,
    path: &str,
    message: &str,
    expected: Value,
    got: Value,
    hint: &str,
    repair: Value,
) -> Value {
    json!({
        "severity":"error","code":code,"path":path,"offender":path,"message":message,
        "expected":expected,"got":got,"alternatives":[expected],
        "hint":hint,"repair":repair,"mutated":false
    })
}

/// Reads either the active document or a transaction's fully staged copy.
/// Nothing in this path dispatches input, runs a game, or changes a document.
pub(crate) fn inspect(
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    problems: &[ValidationProblem],
    revision: u64,
    args: Value,
    budget: Option<&Value>,
) -> ToolResult {
    if args.as_object().is_some_and(|o| o.is_empty()) {
        return Ok(report(problems, revision));
    }
    if args
        .as_object()
        .is_some_and(|o| o.values().any(Value::is_null))
    {
        return Err(failure(
            "invalid_arguments",
            "A validation check cannot be null.",
            "arguments",
            "Omit checks you do not need.",
        ));
    }
    if args
        .get("routes")
        .and_then(Value::as_array)
        .is_some_and(|list| {
            list.iter()
                .any(|q| q.get("max_expansions").is_some_and(Value::is_null))
        })
    {
        return Err(failure(
            "invalid_arguments",
            "A route budget cannot be null.",
            "routes",
            "Omit max_expansions to use the default quota.",
        ));
    }
    if args
        .get("budget")
        .and_then(Value::as_object)
        .is_some_and(|o| o.values().any(Value::is_null))
    {
        return Err(failure(
            "invalid_arguments",
            "A budget option cannot be null.",
            "budget",
            "Omit limits that do not apply.",
        ));
    }
    let checks: Checks = arguments(args)?;
    // Routes cross 2D tiles, a journey plays the map, and a budget reads a journey's profile.
    if checks.routes.is_some() || checks.journey.is_some() || checks.budget.is_some() {
        doc.require_2d().map_err(crate::session::scene_error)?;
    }
    let mut issues = Vec::new();
    let routes = checks
        .routes
        .map(|list| routes::inspect(doc, &list, &mut issues))
        .transpose()?;
    let plan = checks
        .journey
        .map(|request| journey::inspect(doc, registry, prefabs, request, &mut issues))
        .transpose()?;
    let measured = checks
        .budget
        .map(|req| budget::inspect(req, revision, budget, &mut issues))
        .transpose()?;
    let mut out = with_checks(problems, revision, &issues);
    if let Some(plan) = plan {
        out["journey"] = plan;
    }
    if let Some(measured) = measured {
        out["budget"] = measured;
    }
    if let Some(routes) = routes {
        out["routes"] = routes;
    }
    Ok(out)
}
