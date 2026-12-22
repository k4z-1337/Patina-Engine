//! Discovery narrows presentation only. Named calls, including specialists,
//! use the complete host registry and its normal permission checks.
use crate::{
    Permissions,
    project::Host,
    schema::{self, Access, Tool},
    session::{ToolResult, failure},
};
use engine_core::digest::sha256_hex;
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::sync::OnceLock;

mod diagnostic;
mod docs;
pub(crate) use diagnostic::{alternatives, argument_shape, tool_error, unknown_tool};
pub(crate) use docs::docs;

const WORKFLOW: [&str; 10] = [
    "session_info",
    "scene_summary",
    "schema_describe",
    "transaction_apply",
    "scene_validate",
    "game_frame",
    "playtest_bot_run",
    "scene_save",
    "docs_search",
    "tool_search",
];
const LIST_BYTES: usize = 32 * 1024;
const SEARCH_BYTES: usize = 64 * 1024;
const ID_BYTES: usize = 1024;
const FULL_PAGE: usize = 16;
const MAX_RESULTS: u16 = 16;
const QUERY_CHARS: usize = 256;
pub(crate) const ID_ERROR: &str = "Use a JSON-RPC ID of at most 1024 encoded bytes for discovery.";

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Surface {
    Workflow,
    Full,
    Legacy,
}

impl Surface {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Workflow => "workflow",
            Self::Legacy => "legacy",
            Self::Full => "full",
        }
    }
    pub(crate) fn negotiate(capabilities: &Value) -> Result<Self, &'static str> {
        match capabilities["experimental"]["patina"].get("toolSurface") {
            None => Ok(Self::Workflow),
            Some(v) if v == "workflow" => Ok(Self::Workflow),
            Some(v) if v == "legacy" => Ok(Self::Legacy),
            Some(v) if v == "full" => Ok(Self::Full),
            _ => {
                Err("Set capabilities.experimental.patina.toolSurface to workflow, full or legacy.")
            }
        }
    }
}

pub(crate) fn bounded_id(id: &Value) -> bool {
    id.to_string().len() <= ID_BYTES
}

fn permissions(host: &Host) -> Permissions {
    Permissions {
        write: host.writable(),
        execute: host.executable(),
    }
}

/// List and search disclose the very same schemas and effective grant hints.
fn listed(tool: &Tool, grant: Permissions) -> Option<Value> {
    let read = match tool.access {
        Access::Write if !grant.write => return None,
        Access::Execute if !grant.execute => return None,
        Access::Read => true,
        Access::PreviewOrWrite => !grant.write,
        Access::ReadWriteExecute => !grant.write && !grant.execute,
        Access::Write | Access::Execute => false,
    };
    let annotations = if read {
        json!({"readOnlyHint":true,"openWorldHint":false})
    } else {
        json!({"destructiveHint":!schema::destructive_commands(tool.name).is_empty(),
               "openWorldHint":false})
    };
    Some(json!({
        "name":tool.name,"description":tool.description,"inputSchema":tool.input,
        "annotations":annotations
    }))
}

fn digest(mut input: Value) -> String {
    input.sort_all_objects();
    sha256_hex(input.to_string().as_bytes())
}

/// Everything the build fingerprint covers, held by value so the digest is a
/// pure function of it.
pub(crate) struct BuildInputs {
    version: &'static str,
    workflow: &'static [&'static str],
    signatures: Value,
    tool_docs: &'static [(&'static str, &'static str)],
    output_docs: &'static [(&'static str, &'static str, &'static str)],
    docs: Value,
}

/// The running interface's inputs. `docs` is the docs fingerprint, which a
/// test can replace to vary one input.
pub(crate) fn build_inputs_with(docs: Value) -> BuildInputs {
    let mut tools = schema::tools();
    tools.extend(crate::progress::tools());
    tools.extend(crate::project::cold_tools());
    tools.extend(crate::project::upgrade_tools());
    let signatures = tools
        .iter()
        .map(|t| {
            let grants = [false, true]
                .into_iter()
                .flat_map(|write| [false, true].map(|execute| Permissions { write, execute }));
            let access = grants
                .map(|grant| listed(t, grant).map(|v| v["annotations"].clone()))
                .collect::<Vec<_>>();
            json!([t.name, t.description, t.input, access])
        })
        .collect::<Vec<_>>();
    BuildInputs {
        version: env!("CARGO_PKG_VERSION"),
        workflow: &WORKFLOW,
        signatures: json!(signatures),
        tool_docs: schema::TOOL_DOCS,
        output_docs: schema::OUTPUT_DOCS,
        docs,
    }
}

pub(crate) fn build_inputs() -> BuildInputs {
    build_inputs_with(docs::fingerprint())
}

/// Sorted-key JSON hashed with SHA-256. The input holds no pointer-width,
/// address or capacity value, so the result is the same on every target.
pub(crate) fn build_digest(inputs: &BuildInputs) -> String {
    let hash = digest(json!([
        inputs.workflow,
        inputs.signatures,
        inputs.tool_docs,
        inputs.output_docs,
        inputs.docs
    ]));
    format!("{}+{}", inputs.version, hash)
}

/// Fingerprint the running interface. Distribution builds and local builds
/// can share a package version while carrying different tools.
pub(crate) fn build_id() -> String {
    static ID: OnceLock<String> = OnceLock::new();
    ID.get_or_init(|| build_digest(&build_inputs())).clone()
}

/// A cursor addresses only its original ordered, filtered result set. The
/// number is a fixed-width row index on the wire and a local index in memory.
struct Page {
    key: String,
    start: usize,
    total: u32,
}
impl Page {
    fn new(scope: Value, entries: &[Value], cursor: Option<&str>) -> Result<Self, &'static str> {
        let total = u32::try_from(entries.len()).map_err(|_| "Too many catalogue entries.")?;
        let key = digest(json!([build_id(), scope, entries]));
        let start = if let Some(cursor) = cursor {
            let index = cursor
                .strip_prefix(&key)
                .and_then(|s| s.strip_prefix('.'))
                .and_then(|s| s.parse::<u32>().ok().filter(|n| n.to_string() == s))
                .filter(|n| *n > 0 && *n < total)
                .ok_or("Invalid or stale cursor. Restart the same search without a cursor.")?;
            usize::try_from(index).map_err(|_| "Cursor exceeds this catalogue.")?
        } else {
            0
        };
        Ok(Self { key, start, total })
    }
    fn annotate(&self, page: &mut Value, end: usize) -> Result<(), &'static str> {
        let end = u32::try_from(end).map_err(|_| "Too many catalogue entries.")?;
        if end < self.total {
            page["nextCursor"] = json!(format!("{}.{end}", self.key));
        }
        Ok(())
    }
}

/// Measure the complete JSON-RPC response, including ID, optional cursor and
/// trailing newline. Never split a tool's schema across two MCP pages.
pub(crate) fn list(
    host: &Host,
    surface: Surface,
    id: &Value,
    params: Option<&Value>,
) -> Result<Value, &'static str> {
    let cursor = params
        .and_then(|p| p.get("cursor"))
        .map(|v| v.as_str().ok_or("Expected a string cursor."))
        .transpose()?;
    if cursor.is_some() && surface != Surface::Full {
        return Err("Only the full catalogue accepts a tools/list cursor.");
    }
    let grant = permissions(host);
    let entries: Vec<_> = if host.is_cold() || surface == Surface::Full {
        host.tools()
            .iter()
            .filter_map(|t| listed(t, grant))
            .collect()
    } else if surface == Surface::Legacy {
        static BASE: OnceLock<Vec<Tool>> = OnceLock::new();
        let mut entries: Vec<_> = BASE
            .get_or_init(schema::legacy_tools)
            .iter()
            .filter_map(|t| listed(t, grant))
            .collect();
        if host.has_archive() {
            entries.extend(
                crate::progress::tools()
                    .iter()
                    .filter_map(|t| listed(t, grant)),
            );
        }
        entries
    } else {
        WORKFLOW
            .iter()
            .filter_map(|&name| host.tools().iter().find(|t| t.name == name))
            .filter_map(|t| listed(t, grant))
            .collect()
    };
    let full = (surface == Surface::Full)
        .then(|| Page::new(json!("tools/list"), &entries, cursor))
        .transpose()?;
    let start = full.as_ref().map_or(0, |p| p.start);
    let mut end = full.as_ref().map_or(entries.len(), |_| {
        start.saturating_add(FULL_PAGE).min(entries.len())
    });
    loop {
        let mut result = json!({"tools":&entries[start..end]});
        if let Some(page) = &full {
            page.annotate(&mut result, end)?;
        }
        let wire = json!({"jsonrpc":"2.0","id":id,"result":result});
        if wire.to_string().len() < LIST_BYTES {
            return Ok(result);
        }
        if full.is_none() || end - start <= 1 {
            return Err(
                "Tool list too large. Use a short request ID and the full paged catalogue.",
            );
        }
        end -= 1;
    }
}

pub(crate) fn search_tool() -> Tool {
    Tool {
        name: "tool_search",
        access: Access::Read,
        description: "Find specialist schemas, then call the returned names directly.",
        input: json!({
            "type":"object","additionalProperties":false,
            "properties":{
                "name":{"type":"string","minLength":1,"maxLength":256},
                "query":{"type":"string","minLength":1,"maxLength":256},
                "limit":{"type":"integer","minimum":1,"maximum":MAX_RESULTS},
                "cursor":{"type":"string","maxLength":80}
            },
            "not":{"required":["name","query"]}
        }),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Search {
    name: Option<String>,
    query: Option<String>,
    limit: Option<u16>,
    cursor: Option<String>,
}

/// Serde accepts explicit null for Option and includes arbitrary unknown
/// field names in its errors. Match our public schemas and keep failed
/// lookups inside the same wire limit as successful ones.
pub(crate) fn search_args<T: DeserializeOwned>(args: Value) -> Result<T, Value> {
    let bad = || {
        failure(
            "invalid_arguments",
            "Invalid search options.",
            "arguments",
            "Use the published field names and types. Omit options you do not need.",
        )
    };
    if args
        .as_object()
        .is_none_or(|o| o.values().any(Value::is_null))
    {
        return Err(bad());
    }
    serde_json::from_value(args).map_err(|_| bad())
}

pub(crate) fn check_manual(query: &str, expected: Option<&str>) -> Result<(), Value> {
    if query.chars().count() > QUERY_CHARS {
        return Err(failure(
            "invalid_search",
            "Expected at most 256 characters.",
            "query",
            "Search for a shorter phrase.",
        ));
    }
    if let Some(expected) = expected
        && expected != build_id()
    {
        let mut err = failure(
            "docs.build_mismatch",
            "The requested documentation belongs to another build.",
            "expected_build",
            "Read the advertised build from initialize and repeat the search with that value.",
        );
        err["expected"] = json!(build_id());
        err["got"] = json!(expected.chars().take(128).collect::<String>());
        return Err(err);
    }
    Ok(())
}

pub(crate) fn search(host: &Host, args: Value) -> ToolResult {
    let a: Search = search_args(args)?;
    if a.name.is_some() && a.query.is_some()
        || a.name
            .iter()
            .chain(a.query.iter())
            .any(|s| s.trim().is_empty() || s.chars().count() > QUERY_CHARS)
    {
        return Err(failure(
            "invalid_search",
            "Expected one tool name or a search term of 1..256 characters.",
            "name/query",
            "Supply a name, a query or neither to browse.",
        ));
    }
    let grant = permissions(host);
    let needle = a.query.as_deref().unwrap_or_default().to_lowercase();
    let hits = host
        .tools()
        .iter()
        .filter(|t| a.name.as_deref().is_none_or(|name| name == t.name))
        .filter(|t| needle.is_empty() || schema::tool_hit(t, &needle).is_some())
        .filter_map(|t| listed(t, grant))
        .collect::<Vec<_>>();
    matches_page(
        hits,
        json!(["tool_search", a.name, needle, grant.write, grant.execute]),
        a.limit.unwrap_or(8),
        a.cursor.as_deref(),
    )
}

/// Both search tools send structured data and a textual copy for older clients.
/// Reserve the maximum discovery ID and the fixed JSON-RPC wrapper as well.
fn matches_page(hits: Vec<Value>, scope: Value, limit: u16, cursor: Option<&str>) -> ToolResult {
    if !(1..=MAX_RESULTS).contains(&limit) {
        return Err(failure(
            "invalid_page",
            "Expected limit in 1..=16.",
            "limit",
            "Use a smaller page or omit limit.",
        ));
    }
    let page = Page::new(scope, &hits, cursor).map_err(|e| {
        failure(
            "invalid_cursor",
            e,
            "cursor",
            "Restart the same query without a cursor.",
        )
    })?;
    let start = page.start;
    let mut end = start.saturating_add(usize::from(limit)).min(hits.len());
    loop {
        let mut out = json!({"matches":&hits[start..end],"total":page.total,"build":build_id()});
        page.annotate(&mut out, end)
            .map_err(|e| failure("invalid_page", e, "cursor", "Restart the query."))?;
        let wire = crate::protocol::tool_result(&out, None, false);
        if wire.to_string().len() < SEARCH_BYTES - ID_BYTES - 64 {
            return Ok(out);
        }
        if end - start <= 1 {
            return Err(failure(
                "result_too_large",
                "An individual result exceeds the 64 KiB response limit.",
                "matches",
                "Request the full paged catalogue or a more specific component schema.",
            ));
        }
        end -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::{ComponentRegistry, FieldKind, PrefabRegistry};

    fn digest_with(vocabulary: Value) -> String {
        build_digest(&build_inputs_with(docs::fingerprint_with(vocabulary)))
    }

    #[test]
    fn the_pure_digest_of_the_real_inputs_is_the_build_id() {
        let id = build_id();
        assert!(id.starts_with(concat!(env!("CARGO_PKG_VERSION"), "+")));
        // Recomputed from fresh inputs, not read back from the OnceLock.
        assert_eq!(build_digest(&build_inputs()), id);
        assert_eq!(digest_with(docs::field_vocabulary()), id);
    }

    #[test]
    fn a_vocabulary_change_moves_the_digest_with_no_registered_user() {
        let id = build_id();
        let version = docs::FIELD_SCHEMA_VERSION;
        let next = version.checked_add(1).expect("version below u32::MAX");
        assert_ne!(
            digest_with(docs::vocabulary(next, docs::CANONICAL_KINDS)),
            id
        );
        // The changed bounds appear in no registered field, so only the
        // vocabulary can move the digest.
        let unused = FieldKind::Int {
            min: Some(-7),
            max: Some(7),
        };
        let mut registry = ComponentRegistry::with_engine_defaults();
        engine_scene::starter::register_starter_pack(&mut registry, &mut PrefabRegistry::new());
        assert!(
            registry
                .iter()
                .flat_map(|c| c.fields)
                .chain(engine_scene::metadata::FIELDS)
                .all(|f| schema::field(f.kind) != schema::field(unused))
        );
        let mut kinds = docs::CANONICAL_KINDS.to_vec();
        let int = kinds.iter().position(|k| k.0 == "int").expect("int kind");
        kinds[int].2 = unused;
        assert_ne!(digest_with(docs::vocabulary(version, &kinds)), id);
        let mut renamed = docs::CANONICAL_KINDS.to_vec();
        renamed[0].0 = "number";
        assert_ne!(digest_with(docs::vocabulary(version, &renamed)), id);
        let fewer = &docs::CANONICAL_KINDS[1..];
        assert_ne!(digest_with(docs::vocabulary(version, fewer)), id);
    }

    #[test]
    fn a_second_registry_with_a_game_component_leaves_the_build_alone() {
        let id = build_id();
        let mut game = ComponentRegistry::with_engine_defaults();
        // Copy a built-in under a new ID rather than write a descriptor literal.
        let mut lantern = *game.get("engine.name").expect("built-in name");
        lantern.stable_id = "game.c15_lantern";
        lantern.display_name = "Lantern";
        game.register(lantern);
        assert_eq!(build_digest(&build_inputs()), id);
        assert_eq!(build_id(), id);
        let query = json!({"query":"game.c15_lantern","kind":"schema"});
        let found = docs(&game, false, query.clone()).expect("search");
        assert_eq!(found["build"], id);
        assert_eq!(found["matches"][0]["component"], "game.c15_lantern");
        let plain = docs(&ComponentRegistry::with_engine_defaults(), false, query);
        assert_eq!(plain.expect("search")["total"], 0);
    }

    /// Every `FieldKind` variant is in the vocabulary, so a schema change to a
    /// kind no registered field uses still moves build_id. The match has no
    /// wildcard: a new variant fails to compile here until it is placed.
    #[test]
    fn every_field_kind_is_in_the_vocabulary_or_excluded_by_name() {
        fn vocabulary_name(kind: FieldKind) -> Option<&'static str> {
            match kind {
                FieldKind::Float {
                    min: None,
                    max: None,
                } => Some("float"),
                FieldKind::Float { .. } => Some("float_bounded"),
                FieldKind::Int { .. } => Some("int"),
                FieldKind::IntOneOf(_) => Some("int_one_of"),
                FieldKind::Bool => Some("bool"),
                FieldKind::Vec2 => Some("vec2"),
                FieldKind::BoundedVec2 { .. } => Some("vec2_bounded"),
                FieldKind::Vec3 { .. } => Some("vec3"),
                FieldKind::Quat => Some("quat"),
                FieldKind::UnitVec3 => Some("vec3_unit"),
                FieldKind::IVec2 => Some("ivec2"),
                FieldKind::Color => Some("color"),
                FieldKind::String => Some("string"),
                FieldKind::Text => Some("text"),
                FieldKind::Enum(_) => Some("enum"),
                FieldKind::Asset { .. } => Some("asset"),
                FieldKind::Json => Some("json"),
                // Its schema is each field's own and is hashed with the
                // registered components.
                FieldKind::ValidatedJson(_) => None,
            }
        }
        let names: Vec<&str> = docs::CANONICAL_KINDS.iter().map(|k| k.0).collect();
        for &(name, _, kind) in docs::CANONICAL_KINDS {
            assert_eq!(
                vocabulary_name(kind),
                Some(name),
                "{name} is listed under another name"
            );
        }
        let mut registry = ComponentRegistry::with_engine_defaults();
        engine_scene::starter::register_starter_pack(&mut registry, &mut PrefabRegistry::new());
        for field in registry
            .iter()
            .flat_map(|c| c.fields)
            .chain(engine_scene::metadata::FIELDS)
        {
            if let Some(name) = vocabulary_name(field.kind) {
                assert!(
                    names.contains(&name),
                    "{} uses {name}, missing from the vocabulary",
                    field.name
                );
            }
        }
    }

    /// The exact vocabulary bytes. They hold no pointer-width value, and
    /// serde_json prints each f64 as its shortest round-trip form. MCP builds
    /// only for native targets, so this is not checked on Wasm. A change here
    /// changes build_id.
    #[test]
    fn the_field_vocabulary_bytes_are_pinned() {
        let mut vocabulary = docs::field_vocabulary();
        vocabulary.sort_all_objects();
        assert_eq!(vocabulary.to_string(), VOCABULARY_V1);
    }

    /// An editable field publishes exactly its kind's schema, so no registered or published
    /// field's bytes moved with the edit policy; a creation-only spec, such as the scene's
    /// `space`, adds readOnly and x-patina-creation-only, and the vocabulary's form is those
    /// keywords alone.
    #[test]
    fn only_a_creation_only_spec_adds_schema_keywords() {
        let mut registry = ComponentRegistry::with_engine_defaults();
        engine_scene::starter::register_starter_pack(&mut registry, &mut PrefabRegistry::new());
        for field in registry
            .iter()
            .flat_map(|c| c.fields)
            .chain(engine_scene::metadata::FIELDS)
            .filter(|f| f.name != engine_scene::metadata::SPACE.name)
        {
            assert_eq!(
                schema::spec(field),
                schema::field(field.kind),
                "{}",
                field.name
            );
        }
        for space in [
            engine_scene::metadata::SPACE,
            engine_scene::metadata::PREFAB_SPACE,
        ] {
            assert_eq!(
                schema::spec(&space),
                json!({"type":"string","enum":["2d","3d"],"readOnly":true,"x-patina-creation-only":true})
            );
        }
        let policies = &docs::field_vocabulary()[2];
        assert_eq!(policies[0][0], "creation_only");
        assert_eq!(
            policies[0][2],
            json!({"readOnly":true,"x-patina-creation-only":true})
        );
    }

    /// `schema_describe` marks a creation-only component field, and a creation-only component
    /// with all its fields, as the shared bus refuses them; an editable one keeps its kind's
    /// schema alone. The policy governs edits, so a stored value is still judged by its kind.
    #[test]
    fn a_creation_only_component_field_and_component_publish_their_keywords() {
        use engine_scene::{
            ComponentDescriptor, FieldSpec,
            document::Space,
            registry::{EditPolicy, FieldDetail},
        };
        const HEADING: FieldSpec = FieldSpec {
            name: "heading",
            kind: FieldKind::Float {
                min: None,
                max: None,
            },
            ..FieldSpec::BASE
        };
        static FIELDS: &[FieldSpec] = &[
            FieldSpec {
                edit: EditPolicy::CreationOnly(FieldDetail::FieldCreationOnly),
                ..HEADING
            },
            FieldSpec {
                name: "speed",
                ..HEADING
            },
        ];
        let locked = ComponentDescriptor {
            stable_id: "game.locked",
            fields: FIELDS,
            default_json: || json!({"heading": 0.0, "speed": 0.0}),
            ..ComponentDescriptor::BASE
        };
        let marked = json!({"type":"number","readOnly":true,"x-patina-creation-only":true});
        let published = schema::describe(&locked);
        assert_eq!(published["fields"][0]["schema"], marked);
        assert_eq!(published["fields"][1]["schema"], json!({"type":"number"}));
        assert!(published.get("readOnly").is_none());
        let marker = schema::describe(&ComponentDescriptor {
            edit: EditPolicy::CreationOnly(FieldDetail::ComponentCreationOnly),
            ..locked
        });
        assert_eq!(marker["readOnly"], true);
        assert_eq!(marker["x-patina-creation-only"], true);
        assert_eq!(marker["fields"][0]["schema"], marked);
        assert_eq!(marker["fields"][1]["schema"], marked);
        assert!(
            locked
                .check_set(Space::TwoD, "heading", None, &json!(1.0))
                .is_err()
        );
        assert!(
            locked
                .check_set(Space::TwoD, "speed", None, &json!(1.0))
                .is_ok()
        );
        let mut registry = ComponentRegistry::new();
        registry.register(locked);
        assert!(
            registry
                .validate_property("game.locked", "heading", &json!(1.0))
                .is_ok()
        );
    }

    const VOCABULARY_V1: &str = concat!(
        r#"[1,["#,
        r#"["float","Number with no bounds.",{"type":"number"}],"#,
        r#"["float_bounded","Number with an inclusive minimum and maximum.",{"maximum":1.0,"minimum":0.0,"type":"number"}],"#,
        r#"["int","Integer with no bounds.",{"type":"integer"}],"#,
        r#"["int_one_of","One of the listed integers.",{"enum":[1],"type":"integer"}],"#,
        r#"["bool","true or false.",{"type":"boolean"}],"#,
        r#"["vec2","Two numbers, [x, y].",{"items":{"type":"number"},"maxItems":2,"minItems":2,"type":"array"}],"#,
        r#"["vec2_bounded","Two numbers, [x, y], each within an inclusive minimum and maximum.",{"items":{"maximum":1.0,"minimum":0.0,"type":"number"},"maxItems":2,"minItems":2,"type":"array"}],"#,
        r#"["vec3","Three numbers, [x, y, z].",{"items":{"type":"number"},"maxItems":3,"minItems":3,"type":"array"}],"#,
        r#"["quat","Unit quaternion, [x, y, z, w], never normalized. x-patina-quat gives the order and the squared-norm tolerance.",{"items":{"type":"number"},"maxItems":4,"minItems":4,"type":"array","x-patina-quat":{"order":"xyzw","squared_norm_tolerance":0.0001}}],"#,
        r#"["vec3_unit","Direction of length 1, [x, y, z], never normalized. x-patina-unit-vector gives the squared-length tolerance.",{"items":{"type":"number"},"maxItems":3,"minItems":3,"type":"array","x-patina-unit-vector":{"squared_norm_tolerance":0.0001}}],"#,
        r#"["ivec2","Two integers, [x, y].",{"items":{"type":"integer"},"maxItems":2,"minItems":2,"type":"array"}],"#,
        r#"["color","Four numbers from 0 to 1, [r, g, b, a].",{"items":{"maximum":1,"minimum":0,"type":"number"},"maxItems":4,"minItems":4,"type":"array"}],"#,
        r#"["string","Single-line text.",{"type":"string"}],"#,
        r#"["text","Multi-line text.",{"type":"string"}],"#,
        r#"["enum","One name from the listed values.",{"enum":["a"],"type":"string"}],"#,
        r#"["asset","Project asset path. x-patina-asset names the asset family.",{"type":"string","x-patina-asset":"image"}],"#,
        r#"["json","Any JSON value.",{}]"#,
        r#"],["#,
        r#"["creation_only","Chosen when the document or entity is created (entity.spawn may set it) and never changed by an edit afterwards: readOnly is true and x-patina-creation-only marks it on the field's schema, or on the component when all of it is. Every later set or remove is refused with invalid_edit (prefab_field_invalid in prefab_edit) and a detail code such as scene_space_immutable or field_creation_only.",{"readOnly":true,"x-patina-creation-only":true}]"#,
        r#"],["#,
        r#"["2d","Used in 2d documents only: space is 2d on the component and each of its fields, or on a field alone when only that field is limited. A 3d document refuses it with detail code space_unsupported; component.remove always clears a stored one, with its whole component.",{"space":"2d"}],"#,
        r#"["3d","Used in 3d documents only: space is 3d on the component and each of its fields, or on a field alone when only that field is limited. A 2d document refuses it with detail code space_unsupported; component.remove always clears a stored one, with its whole component. A field used in both spaces whose values differ in a 3d document gives that document's schema as schema_3d.",{"space":"3d"}]"#,
        r#"]]"#,
    );
}
