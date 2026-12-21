//! The installed engine supplies the manual, reflection data and workflow
//! instructions. A project file can never add or replace a guide.
use super::{check_manual, matches_page, search_args};
use crate::{
    schema,
    session::{ToolResult, failure},
};
use engine_scene::{
    ComponentRegistry, FieldKind, FieldSpec, PrefabRegistry,
    registry::{EditPolicy, FieldDetail, Spaces},
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    query: String,
    kind: Option<String>,
    expected_build: Option<String>,
    limit: Option<u16>,
    cursor: Option<String>,
}

fn recipe(id: &str, title: &str, systems: &[&str], endings: &[&str]) -> Value {
    json!({
        "skill":format!("recipe_{id}"), "title":title, "systems":systems, "endings":endings,
        "recipe":format!("tools/distribution/recipes/{id}/recipe.json"),
        "steps":[
            {"tool":"session_info","arguments":{},"instruction":"Open the built example. Use tools/authoring_verify/run.py from the SDK to create a new copy in an empty directory."},
            {"tool":"scene_validate","instruction":"Use a journey from the recipe. Check its input digest and read any problems before play."},
            {"tool":"playtest_bot_run","instruction":"Provide the same journey and the current expected_revision. Verify the ending check, slot restore and restart."}
        ]
    })
}

/// Every step names an existing tool. Project-specific arguments come from
/// the previous read, so a guide cannot accidentally apply a canned edit.
fn skills() -> Vec<Value> {
    vec![
        recipe(
            "inventory",
            "Lantern Workshop",
            &["inventory", "crafting", "timers", "dialogue"],
            &["ferry_light"],
        ),
        recipe(
            "dialogue",
            "The Quiet Bell",
            &["dialogue", "branching", "timers"],
            &["west_lamp", "north_bell"],
        ),
        recipe(
            "boss",
            "Thorn Crown",
            &["boss", "combat", "timers", "dialogue"],
            &["east_gate"],
        ),
        recipe(
            "platformer",
            "Beacon Steps",
            &["platformer", "jumping", "gravity", "collision"],
            &["beacon_lit"],
        ),
        recipe(
            "combat",
            "River Watch",
            &["top-down", "combat", "dodging", "counterattacks"],
            &["bell_won"],
        ),
        recipe(
            "isometric",
            "Firefly Crossing at Dusk",
            &["isometric", "RPG", "quest", "dialogue", "branching"],
            &["bridge_keeper", "ferry_keeper"],
        ),
        json!({"skill":"inspect_scene","title":"Inspect a scene and one entity","steps":[
            {"tool":"session_info","arguments":{},"instruction":"Check the current map and revision."},
            {"tool":"scene_summary","arguments":{"limit":8},"instruction":"Choose an entity ID from the open map."},
            {"tool":"tool_search","arguments":{"name":"entity_get"},"instruction":"Read the input schema."},
            {"tool":"entity_get","instruction":"Pass the decimal ID in entity. Inspect the stored components and prefab."},
            {"tool":"schema_describe","instruction":"Pass a returned component ID to read its field types and defaults."}
        ]}),
        json!({"skill":"review_edit","title":"Preview, review and validate a repair","steps":[
            {"tool":"scene_validate","arguments":{},"instruction":"Read the problems and current revision."},
            {"tool":"transaction_apply","instruction":"Set expected_revision and a descriptive label. Send the proposed edits with dry_run true and review.diff true."},
            {"tool":"transaction_apply","instruction":"After checking the diff, use the same revision and edits with dry_run false and review.require_valid true. A commit needs write permission."},
            {"tool":"scene_validate","arguments":{},"instruction":"Confirm the repaired problem is gone before saving."}
        ]}),
        json!({"skill":"replay_journey","title":"Reproduce a checkpoint failure","steps":[
            {"tool":"session_info","arguments":{},"instruction":"Check the current revision and execute permission."},
            {"tool":"tool_search","arguments":{"name":"playtest_bot_run"},"instruction":"Read this build's accepted journey steps and limits."},
            {"tool":"scene_validate","instruction":"Check the journey's actor and input requirements without executing it. Retain its input digest."},
            {"tool":"playtest_bot_run","instruction":"Pass the revision and the journey. Retain the run ID, failing checkpoint, state and input digests."},
            {"tool":"playtest_bot_run","instruction":"Pass the run ID in replay and the matching revision. Use through_step to stop at a failing assertion."}
        ]}),
        json!({"skill":"review_sprite_art","title":"Review imported sprite art and its source","steps":[
            {"tool":"sprite_import_schema","arguments":{"format":"manifest"},"instruction":"Read the installed manifest fields and limits."},
            {"tool":"sprite_import_stage","instruction":"Supply the project paths and manifest. Check the source, license, dimensions, palette, pivot and contact sheet."},
            {"tool":"sprite_reimport","instruction":"Repeat the check with the same manifest when the source art changes."},
            {"tool":"sprite_import_history","instruction":"With write permission, persist the approved sprite using its source and expected revision."},
            {"tool":"sprite_bind","instruction":"Preview binding the sprite to an entity with dry_run true. Commit the reviewed binding with write permission."},
            {"tool":"game_frame","arguments":{"state":true},"instruction":"Inspect the bound sprite at the intended game scale in the shared Studio map."}
        ]}),
        json!({"skill":"capture_game","title":"Inspect a live game frame and the corresponding state","steps":[
            {"tool":"session_info","arguments":{},"instruction":"Check the shared map and Studio host."},
            {"tool":"game_frame","arguments":{"state":true},"instruction":"Read the PNG and camera together. Check the mode and tick before comparing actors."},
            {"tool":"game_frame","arguments":{"state":true,"crop":[160,90,320,180]},"instruction":"Inspect the centre. Only compare captures taken at the same checkpoint."}
        ]}),
    ]
}

fn fields(registry: &ComponentRegistry) -> Vec<Value> {
    registry
        .iter()
        .chain([&engine_scene::metadata::PROPERTIES])
        .flat_map(|c| {
            c.fields.iter().map(move |field| {
                let mut hit = json!({
                    "component":c.stable_id,"label":c.display_name,"field":field.name,
                    "description":field.tooltip
                });
                schema::mark_space(&mut hit, c.spaces_of(field.name));
                hit
            })
        })
        .collect()
}

fn manual() -> Vec<Value> {
    engine_script::scene_play::script_registry().offline_manual().into_iter().map(|entry|json!({
        "script":entry.symbol,"kind":entry.kind_badge,"signature":entry.signature,
        "description":entry.summary,"example":entry.example_pscript,"breadcrumb":entry.breadcrumb
    })).collect()
}

/// Version of the field-schema vocabulary. Bump it when a schema keyword's
/// meaning changes while the emitted JSON stays the same, so `build_id` moves.
pub(crate) const FIELD_SCHEMA_VERSION: u32 = 1;

/// A named, described field kind with concrete arguments.
pub(super) type CanonicalKind = (&'static str, &'static str, FieldKind);

/// One instance of each field kind, with concrete arguments where a kind
/// takes them, so the build fingerprint covers every schema form even when no
/// registered component uses it. `ValidatedJson` is absent: its schema is the
/// per-field `JsonField::schema`, fingerprinted through the components that
/// register it.
pub(super) const CANONICAL_KINDS: &[CanonicalKind] = &[
    (
        "float",
        "Number with no bounds.",
        FieldKind::Float {
            min: None,
            max: None,
        },
    ),
    (
        "float_bounded",
        "Number with an inclusive minimum and maximum.",
        FieldKind::Float {
            min: Some(0.0),
            max: Some(1.0),
        },
    ),
    (
        "int",
        "Integer with no bounds.",
        FieldKind::Int {
            min: None,
            max: None,
        },
    ),
    (
        "int_one_of",
        "One of the listed integers.",
        FieldKind::IntOneOf(&[1]),
    ),
    ("bool", "true or false.", FieldKind::Bool),
    ("vec2", "Two numbers, [x, y].", FieldKind::Vec2),
    (
        "vec2_bounded",
        "Two numbers, [x, y], each within an inclusive minimum and maximum.",
        FieldKind::BoundedVec2 {
            min: Some(0.0),
            max: Some(1.0),
        },
    ),
    (
        "vec3",
        "Three numbers, [x, y, z].",
        FieldKind::Vec3 {
            min: None,
            max: None,
        },
    ),
    (
        "quat",
        "Unit quaternion, [x, y, z, w], never normalized. x-patina-quat gives the order and the squared-norm tolerance.",
        FieldKind::Quat,
    ),
    (
        "vec3_unit",
        "Direction of length 1, [x, y, z], never normalized. x-patina-unit-vector gives the squared-length tolerance.",
        FieldKind::UnitVec3,
    ),
    ("ivec2", "Two integers, [x, y].", FieldKind::IVec2),
    (
        "color",
        "Four numbers from 0 to 1, [r, g, b, a].",
        FieldKind::Color,
    ),
    ("string", "Single-line text.", FieldKind::String),
    ("text", "Multi-line text.", FieldKind::Text),
    (
        "enum",
        "One name from the listed values.",
        FieldKind::Enum(&["a"]),
    ),
    (
        "asset",
        "Project asset path. x-patina-asset names the asset family.",
        FieldKind::Asset { kind: "image" },
    ),
    ("json", "Any JSON value.", FieldKind::Json),
];

/// A named, described edit policy, published as keywords on a field's schema.
pub(super) type CanonicalPolicy = (&'static str, &'static str, EditPolicy);

/// Each edit policy that adds schema keywords, so the build fingerprint covers
/// the form even while no published field uses it. `Editable` adds none.
pub(super) const CANONICAL_POLICIES: &[CanonicalPolicy] = &[(
    "creation_only",
    "Chosen when the document or entity is created (entity.spawn may set it) and never changed by an edit afterwards: readOnly is true and x-patina-creation-only marks it on the field's schema, or on the component when all of it is. Every later set or remove is refused with invalid_edit (prefab_field_invalid in prefab_edit) and a detail code such as scene_space_immutable or field_creation_only.",
    EditPolicy::CreationOnly(FieldDetail::SceneSpaceImmutable),
)];

/// The keywords `edit` adds, on an untyped field.
fn policy_schema(edit: EditPolicy) -> Value {
    schema::spec(&FieldSpec {
        edit,
        ..FieldSpec::BASE
    })
}

/// Each set of spaces that adds keys to a component or field, as [`CANONICAL_POLICIES`] does
/// for edit policies. `Any` adds none.
pub(super) const CANONICAL_SPACES: &[(&str, &str, Spaces)] = &[
    (
        "2d",
        "Used in 2d documents only: space is 2d on the component and each of its fields, or on a field alone when only that field is limited. A 3d document refuses it with detail code space_unsupported; component.remove always clears a stored one, with its whole component.",
        Spaces::TwoD,
    ),
    (
        "3d",
        "Used in 3d documents only: space is 3d on the component and each of its fields, or on a field alone when only that field is limited. A 2d document refuses it with detail code space_unsupported; component.remove always clears a stored one, with its whole component. A field used in both spaces whose values differ in a 3d document gives that document's schema as schema_3d.",
        Spaces::ThreeD,
    ),
];

/// The keys `spaces` adds.
fn space_schema(spaces: Spaces) -> Value {
    let mut out = json!({});
    schema::mark_space(&mut out, spaces);
    out
}

/// The vocabulary fingerprint for a given version and set of kinds. Pure, so
/// tests can change one input and watch the digest change.
pub(super) fn vocabulary(version: u32, kinds: &[CanonicalKind]) -> Value {
    let kinds = kinds
        .iter()
        .map(|&(name, description, kind)| json!([name, description, schema::field(kind)]))
        .collect::<Vec<_>>();
    let policies = CANONICAL_POLICIES
        .iter()
        .map(|&(name, description, edit)| json!([name, description, policy_schema(edit)]))
        .collect::<Vec<_>>();
    let spaces = CANONICAL_SPACES
        .iter()
        .map(|&(name, description, spaces)| json!([name, description, space_schema(spaces)]))
        .collect::<Vec<_>>();
    json!([version, kinds, policies, spaces])
}

pub(super) fn field_vocabulary() -> Value {
    vocabulary(FIELD_SCHEMA_VERSION, CANONICAL_KINDS)
}

/// The searchable form of the vocabulary, under `kind: "schema"`.
fn kind_entries() -> Vec<Value> {
    CANONICAL_KINDS
        .iter()
        .map(|&(name, description, kind)| {
            json!({
                "field_kind":name,"description":description,"schema":schema::field(kind),
                "schema_version":FIELD_SCHEMA_VERSION
            })
        })
        .collect()
}

/// The searchable form of the edit policies, under `kind: "schema"`.
fn policy_entries() -> Vec<Value> {
    CANONICAL_POLICIES
        .iter()
        .map(|&(name, description, edit)| {
            json!({
                "edit_policy":name,"description":description,"schema":policy_schema(edit),
                "schema_version":FIELD_SCHEMA_VERSION
            })
        })
        .collect()
}

/// The searchable form of the spaces, under `kind: "schema"`.
fn space_entries() -> Vec<Value> {
    CANONICAL_SPACES
        .iter()
        .map(|&(name, description, spaces)| {
            json!({
                "used_in":name,"description":description,"schema":space_schema(spaces),
                "schema_version":FIELD_SCHEMA_VERSION
            })
        })
        .collect()
}

/// Also include the reflected field schemas, the exact F1 vocabulary and the
/// field-kind vocabulary. Extra components registered by a game are searched
/// from the live registry and never change the fingerprint.
pub(super) fn fingerprint() -> Value {
    fingerprint_with(field_vocabulary())
}

pub(super) fn fingerprint_with(vocabulary: Value) -> Value {
    let mut registry = ComponentRegistry::with_engine_defaults();
    engine_scene::starter::register_starter_pack(&mut registry, &mut PrefabRegistry::new());
    let components = registry.iter().map(schema::describe).collect::<Vec<_>>();
    let properties = schema::describe(&engine_scene::metadata::PROPERTIES);
    json!([components, properties, manual(), skills(), vocabulary])
}

pub(crate) fn docs(registry: &ComponentRegistry, archive: bool, args: Value) -> ToolResult {
    let a: Request = search_args(args)?;
    check_manual(&a.query, a.expected_build.as_deref())?;
    let kinds = ["schema", "script", "skill", "tool"];
    if a.kind.as_deref().is_some_and(|kind| !kinds.contains(&kind)) {
        return Err(failure(
            "invalid_search",
            "Expected schema, script, skill or tool.",
            "kind",
            "Use a supported kind or omit it to search all sources.",
        ));
    }
    let include = |kind: &str| a.kind.as_deref().is_none_or(|k| k == kind);
    let needle = a.query.to_lowercase();
    let mut hits = Vec::new();
    if include("tool") {
        let mut tools = schema::tools();
        if archive {
            tools.extend(crate::progress::tools());
        }
        let names = tools.iter().map(|t| t.name).collect::<Vec<_>>();
        hits.extend(schema::tier_docs(&needle, &names));
        hits.extend(tools.iter().filter_map(|t| schema::tool_hit(t, &needle)));
        hits.extend(schema::output_docs(&needle, &names));
    }
    if include("schema") {
        hits.extend(fields(registry).into_iter().filter(|hit| {
            ["component", "label", "field", "description"]
                .iter()
                .any(|&k| contains(hit, k, &needle))
        }));
        hits.extend(kind_entries().into_iter().filter(|hit| {
            ["field_kind", "description"]
                .iter()
                .any(|&k| contains(hit, k, &needle))
        }));
        hits.extend(policy_entries().into_iter().filter(|hit| {
            ["edit_policy", "description"]
                .iter()
                .any(|&k| contains(hit, k, &needle))
        }));
        hits.extend(space_entries().into_iter().filter(|hit| {
            ["used_in", "description"]
                .iter()
                .any(|&k| contains(hit, k, &needle))
        }));
    }
    if include("script") {
        hits.extend(manual().into_iter().filter(|hit| {
            ["script", "description", "signature", "breadcrumb"]
                .iter()
                .any(|&k| contains(hit, k, &needle))
        }));
    }
    if include("skill") {
        hits.extend(
            skills()
                .into_iter()
                .filter(|hit| hit.to_string().to_lowercase().contains(&needle)),
        );
    }
    // Place exact identifiers before incidental mentions. Preserve catalogue
    // order within each rank, including the engine's permission tier order.
    hits.sort_by_key(|hit| {
        let fields = [
            "component",
            "field",
            "field_kind",
            "edit_policy",
            "used_in",
            "script",
            "tool",
            "output",
            "skill",
        ];
        let mut best = 2u8;
        for key in fields {
            if let Some(value) = hit[key].as_str() {
                let value = value.to_lowercase();
                if value == needle {
                    return 0;
                }
                if value.contains(&needle) {
                    best = 1;
                }
            }
        }
        best
    });
    matches_page(
        hits,
        json!(["docs_search", archive, a.kind, needle]),
        a.limit.unwrap_or(16),
        a.cursor.as_deref(),
    )
}

fn contains(hit: &Value, key: &str, needle: &str) -> bool {
    hit[key]
        .as_str()
        .is_some_and(|s| s.to_lowercase().contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_bundled_skill_step_names_a_registered_tool() {
        let tools = schema::tools();
        for guide in skills() {
            for step in guide["steps"].as_array().unwrap() {
                assert!(
                    tools
                        .iter()
                        .any(|t| t.name == step["tool"].as_str().unwrap()),
                    "{step}"
                );
            }
        }
    }
}
