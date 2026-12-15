//! The read-only `destruction` tool: checks and sandboxed hit previews over the same
//! [`engine_scene::destruction`] functions Studio's inspector calls. Making something
//! destructible, cooking it (the `recipe` field) and every setting go through the generic
//! reflected tools (`engine.destructible`), so there is no write tool here.
use crate::{
    schema::{Access, Tool},
    session::{ToolResult, arguments, decimal},
};
use engine_destruction::{Hit, PieceId, journal::DamageKind};
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId,
    destruction::{LookupError, MAX_PREVIEW_HITS, Severity, inspect, preview},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Validate,
    Report,
    Preview,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    operation: Operation,
    entity: Option<String>,
    hits: Option<Vec<HitArgs>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HitArgs {
    kind: DamageKind,
    amount: f32,
    position: [f32; 3],
    #[serde(default)]
    piece: u32,
    #[serde(default)]
    direction: [f32; 3],
    #[serde(default)]
    source: u64,
}

fn lookup_failure(e: LookupError) -> Value {
    json!({"code":e.code,"message":e.message,"path":e.path,"hint":e.hint})
}

/// One tool for every destruction read, so tools/list stays inside its budget.
pub(crate) fn tools() -> Vec<Tool> {
    vec![Tool {
        name: "destruction",
        description: "Destructibles, one entity or all. validate: findings. report: supports, weak points, mass, centre, budgets. preview: hits on a sandbox copy; never edits.",
        access: Access::Read,
        input: json!({"type":"object","properties":{
            "operation":{"enum":["validate","report","preview"]},
            "entity":{"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"},
            "hits":{"type":"array","maxItems":MAX_PREVIEW_HITS,"items":{"type":"object","required":["kind","amount","position"]},
                "description":"kind (melee|bullet|explosive|impact|debris|{custom:n}), amount J, position/direction [x,y,z] m, piece, source"}},
            "required":["operation"],"additionalProperties":false}),
    }]
}

fn missing(field: &str) -> Value {
    json!({"code":"invalid_arguments","message":format!("preview needs {field}"),"path":field,
        "hint":"Pass entity (decimal string) and hits for operation preview."})
}

pub(crate) fn call(
    root: &Path,
    doc: &SceneDocument,
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
    args: Value,
) -> ToolResult {
    let a: Args = arguments(args)?;
    let entity = a
        .entity
        .as_deref()
        .map(|e| decimal(e, "entity").map(SceneEntityId))
        .transpose()?;
    if let Operation::Preview = a.operation {
        let entity = entity.ok_or_else(|| missing("entity"))?;
        let hits: Vec<Hit> = a
            .hits
            .ok_or_else(|| missing("hits"))?
            .into_iter()
            .map(|h| Hit {
                piece: PieceId(h.piece),
                kind: h.kind,
                amount: h.amount,
                position: h.position,
                direction: h.direction,
                source: h.source,
            })
            .collect();
        let out =
            preview(Some(root), doc, registry, prefabs, entity, &hits).map_err(lookup_failure)?;
        return Ok(json!(out));
    }
    if a.hits.is_some() {
        return Err(
            json!({"code":"invalid_arguments","message":"hits are only for preview","path":"hits",
            "hint":"Drop hits, or use operation preview."}),
        );
    }
    let reports = inspect(Some(root), doc, registry, prefabs, entity).map_err(lookup_failure)?;
    let errors = reports
        .iter()
        .flat_map(|r| &r.findings)
        .filter(|f| f.severity == Severity::Error)
        .count();
    let warnings = reports.iter().map(|r| r.findings.len()).sum::<usize>() - errors;
    if let Operation::Validate = a.operation {
        let findings: Vec<_> = reports.iter().flat_map(|r| &r.findings).collect();
        Ok(
            json!({"ok":errors == 0,"destructibles":reports.len(),"errors":errors,"warnings":warnings,"findings":findings}),
        )
    } else {
        Ok(json!({"ok":errors == 0,"errors":errors,"warnings":warnings,"structures":reports}))
    }
}
