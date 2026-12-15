//! `scene_validate`: the scene's problems, from the same code as Studio's Problems list.
use engine_scene::preview::ValidationProblem;
use engine_scene::starter::StarterSceneValidator;
use engine_scene::{ComponentRegistry, PrefabRegistry, SceneDocument};
use engine_sprite::project_checks::{ImportChecks, scene_problems as shared_scene_problems};
use serde_json::{Value, json};
use std::path::Path;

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
    let count = |s| problems.iter().filter(|p| p.severity == s).count();
    json!({
        "problems": problems.iter().take(MAX_REPORTED_PROBLEMS).map(problem_json).collect::<Vec<_>>(),
        "total": problems.len(),
        "errors": count(engine_scene::preview::ProblemSeverity::Error),
        "warnings": count(engine_scene::preview::ProblemSeverity::Warning),
        "truncated": problems.len() > MAX_REPORTED_PROBLEMS,
        "revision": revision.to_string(),
    })
}
