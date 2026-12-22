use crate::schema::{self, Access};
use engine_scene::{
    ComponentRegistry, ConflictPath, PrefabRegistry, SceneDocument, SceneEntityId, SceneSdkError,
    UndoStack,
    command_bus::{SceneEdit, SceneTransaction, TransactionError},
    document::Space,
    drafts::UnsavedDraft,
    registry::FieldDetail,
    tier::Tier,
};
use engine_sprite::project::export::ExportIssue;
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs::File,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

pub(crate) const MAX_SCENE_BYTES: u64 = 32 * 1024 * 1024;
const AUDIT_LIMIT: usize = 128;
const RETRY_LIMIT: usize = 16;

/// Domain errors are returned in a successful MCP tool response with `isError` set.
pub type ToolResult = Result<Value, Value>;
use engine_scene::project::LockGuard;
pub(crate) fn failure(code: &str, message: impl ToString, path: &str, hint: &str) -> Value {
    json!({"code":code,"message":message.to_string(),"path":path,"hint":hint})
}

/// `transaction_apply`'s refusal of an edit that writes a tile layer locked in the map's Studio
/// view: the edit's `layer` path, the locked layer's name and index, and how to go on.
fn layer_locked(locked: &engine_scene::viewport::layers::LayerLocked) -> Value {
    let mut error = failure(
        "layer_locked",
        format!(
            "Layer '{}' is locked in this map's Studio view.",
            locked.layer
        ),
        &format!("edits[{}].layer", locked.edit),
        "Edit another layer, or unlock it with viewport viewport.studio locked_layers (read viewport layers first; ask the person if the audit shows studio locked it).",
    );
    error["expected"] = json!("a layer unlocked in this map's Studio view");
    error["got"] = json!(locked.layer);
    error["layer_index"] = json!(locked.index);
    if locked.via_terrain_display {
        error["via"] = json!("terrain display");
    }
    error
}

/// Takes the project's single-writer lock, `.patina-mcp.lock`, held by every writable host on
/// the project for as long as it may write.
pub(crate) fn take_writer_lock(root: &Path) -> Result<LockGuard, engine_upgrade::fs::UpgradeError> {
    #[cfg(test)]
    LOCKS_TAKEN.with(|n| n.set(n.get() + 1));
    engine_scene::project::take_writer_lock(root).map_err(|message| engine_upgrade::fs::UpgradeError {
        code: "project.writer_lock_failed",
        path: Some(engine_scene::project::WRITER_LOCK.into()),
        comparison: Some(Box::new(engine_upgrade::Comparison {
            expected: "a writable regular file available for exclusive locking".into(),
            got: message.clone(),
        })),
        message,
        hint: "Save and close any other writable MCP session or stop sharing the project in Studio. \
               Check write access and filesystem locking support. If locking is unavailable, copy \
               the complete project and its journal to a local volume with locking."
            .into(),
    })
}
// Writer locks this thread asked for: a reopen that hands its lock over takes none.
#[cfg(test)]
thread_local! {
    pub(crate) static LOCKS_TAKEN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
/// For a refused `tile.paint`, `tile.fill` or `terrain.paint`: the field the agent sent that
/// the refusal is about, its value, and what was expected. `None` for any other edit or error.
fn tile_refusal(
    edit: &SceneEdit,
    source: &SceneSdkError,
) -> Option<(&'static str, Value, &'static str)> {
    let (layer, (value_field, value)) = match edit {
        SceneEdit::Paint { layer, tile, .. } | SceneEdit::Fill { layer, tile, .. } => {
            (layer, ("tile", json!(tile)))
        }
        SceneEdit::Terrain { layer, terrain, .. } => (layer, ("terrain", json!(terrain))),
        _ => return None,
    };
    let on_layer = |expected| Some(("layer", json!(layer), expected));
    match source {
        SceneSdkError::UnknownLayer(_) => on_layer("the name of a tile layer of the map"),
        SceneSdkError::TileChunkLength(_) => {
            on_layer("a layer whose tile chunks are whole (recover the map first)")
        }
        SceneSdkError::ValidationFailed { reason, .. }
            if reason.starts_with(engine_scene::terrain::UNKNOWN_TERRAIN) =>
        {
            Some((
                value_field,
                value,
                "0 to erase, or a terrain ID of the layer's terrain set",
            ))
        }
        SceneSdkError::ValidationFailed { component, .. } if component == "scene.properties" => {
            on_layer("a tile layer, or a terrain source rather than its derived display")
        }
        _ => None,
    }
}

/// Points `error` at a typed field refusal ([`SceneSdkError::FieldInvalid`]): `path` (with
/// `[k]` for an axis where the caller's path form takes it), the component, field and `axis`,
/// the `detail` (its stable code and parameters), the field's schema as `expected`, the raw
/// JSON the agent sent at that path as `got`, and the detail's repair hint. For an edit of a
/// creation-only field, `expected` is marked [`schema::creation_only`]; for a component or field
/// the document's space does not use, it is the `space` that does.
pub(crate) fn field_invalid(
    error: &mut Value,
    refusal: &engine_scene::registry::FieldRefusal,
    path: String,
    got: Value,
) {
    error["path"] = json!(path);
    error["component"] = json!(refusal.component);
    // A refusal of a whole component names no field.
    if !refusal.field.is_empty() {
        error["field"] = json!(refusal.field);
    }
    if let Some(axis) = refusal.index {
        error["axis"] = json!(axis);
    }
    error["detail"] = json!(refusal.detail);
    error["expected"] = refused_schema(refusal);
    if refusal.detail.refuses_any_value() {
        // No value is accepted, so the schema's enum or bounds are not alternatives.
        error["alternatives"] = json!([]);
    }
    error["got"] = got;
    error["hint"] = json!(refusal.detail.hint());
}

/// The schema of the field `refusal` is about, marked when its edit policy refused the edit, or
/// the `space` it is used in when the document is in another.
fn refused_schema(refusal: &engine_scene::registry::FieldRefusal) -> Value {
    if let FieldDetail::SpaceUnsupported { supported, .. } = refusal.detail {
        return json!({"space": supported});
    }
    let schema = schema::field(refusal.kind);
    if refusal.detail.is_creation_only() {
        schema::creation_only(schema)
    } else {
        schema
    }
}

/// The entity's own stored field an op-level refusal is caused by (`cause` of an
/// `entities.move` refusal): its component, field, `axis`, the stored JSON as `got`, and the
/// field's schema as `expected`.
fn stored_field(cause: &engine_scene::registry::FieldRefusal) -> Value {
    let mut stored = json!({"component": cause.component, "field": cause.field,
        "got": cause.got, "expected": refused_schema(cause)});
    if let Some(axis) = cause.index {
        stored["axis"] = json!(axis);
    }
    stored
}

/// `value` at `index`, the axis a refusal names, or all of `value` when it names none.
fn at_axis(value: &Value, index: Option<u32>) -> Value {
    match index.and_then(|k| usize::try_from(k).ok()) {
        Some(k) => value.get(k).cloned().unwrap_or(Value::Null),
        None => value.clone(),
    }
}

/// For a refused `entity.spawn` whose component data a field check refused: the path of that
/// field in the edit the agent sent (`components.<component>.<field>`, or `position` for the
/// transform position it sets, whose third axis is the transform's `z` in a 3D scene), with
/// `[k]` for an axis, and the raw JSON there.
fn spawn_refusal(
    edit: &SceneEdit,
    source: &SceneSdkError,
    sent: &Value,
) -> Option<(String, Value)> {
    let SceneEdit::SpawnEntity { position, .. } = edit else {
        return None;
    };
    let at = source.field_location()?;
    // Sent beside the position, in the components.
    let twice = source
        .field_refusal()
        .is_some_and(|r| matches!(r.detail, FieldDetail::DuplicatePosition));
    let mut index = at.index;
    let from_position = at.component == engine_scene::commands::SPAWN_OP
        || (at.component == "engine.transform"
            && !twice
            && match at.field {
                "xy" => true,
                "z" if position.space() == Space::ThreeD => {
                    index = Some(2);
                    true
                }
                _ => false,
            });
    let (mut path, value) = if from_position {
        ("position".to_owned(), &sent["position"])
    } else if at.field.is_empty() {
        // A refusal of the whole component.
        (
            format!("components.{}", at.component),
            &sent["components"][at.component],
        )
    } else {
        (
            format!("components.{}.{}", at.component, at.field),
            &sent["components"][at.component][at.field],
        )
    };
    if let Some(k) = index {
        path.push_str(&format!("[{k}]"));
    }
    Some((path, at_axis(value, index)))
}

/// The refusal of edit `index`, whose op edits what the map's space does not have
/// ([`SceneEdit::check_space`]).
fn op_refused(index: u32, source: &SceneSdkError) -> Value {
    let path = format!("edits[{index}].op");
    let mut error = failure("invalid_edit", source, &path, "");
    error["index"] = json!(index);
    if let Some(refusal) = source.field_refusal() {
        field_invalid(&mut error, refusal, path, refusal.got.clone());
    }
    error
}

/// For a refused `entities.move` or `entities.delete`: the field the agent sent that the refusal is about
/// (`entities`, `entities[k]` or `delta`), its value, and what was expected.
fn group_refusal(
    edit: &SceneEdit,
    source: &SceneSdkError,
) -> Option<(String, Value, &'static str)> {
    let (entities, delta, op) = match edit {
        SceneEdit::MoveEntities { entities, delta } => {
            (entities, Some(delta), engine_scene::group::MOVE_OP)
        }
        SceneEdit::DeleteEntities { entities } => (entities, None, engine_scene::group::DELETE_OP),
        _ => return None,
    };
    let id_at = |k: usize| json!(entities.get(k).map(|id| id.0.to_string()));
    match source {
        SceneSdkError::UnknownEntity(id) => {
            let k = entities.iter().position(|e| e.0 == *id)?;
            Some((
                format!("entities[{k}]"),
                id_at(k),
                "an entity of the open map",
            ))
        }
        // As many numbers as the map's space has axes.
        SceneSdkError::FieldInvalid(refusal)
            if refusal.component == op && refusal.field == "delta" =>
        {
            Some((
                refusal.field.clone(),
                json!(delta),
                "one number for each axis of the map's space",
            ))
        }
        // A moved position past the f32 range, or the entity's own stored data refused by a
        // field's typed check: the entity's place in the list (the axis is the refusal's index).
        SceneSdkError::FieldInvalid(refusal) if refusal.component == op => {
            let k = refusal
                .field
                .strip_prefix("entities[")?
                .strip_suffix(']')?
                .parse()
                .ok()?;
            Some((
                refusal.field.clone(),
                id_at(k),
                if refusal.detail.is_creation_only() {
                    "an entity whose position may be edited"
                } else {
                    "an entity whose transform stays valid once moved by delta"
                },
            ))
        }
        SceneSdkError::ValidationFailed {
            component, field, ..
        } if component == op => {
            if field == "delta" {
                let expected = match delta.map(engine_scene::Coords::space) {
                    Some(Space::ThreeD) => "three finite numbers",
                    _ => "two finite numbers",
                };
                return Some((field.clone(), json!(delta), expected));
            }
            if field == "entities" {
                let listed = entities
                    .iter()
                    .map(|id| id.0.to_string())
                    .collect::<Vec<_>>();
                return Some((
                    field.clone(),
                    json!(listed),
                    "one or more entities, each listed once",
                ));
            }
            let k = field
                .strip_prefix("entities[")?
                .strip_suffix(']')?
                .parse()
                .ok()?;
            Some((
                field.clone(),
                id_at(k),
                "an entity whose transform stays valid once moved by delta",
            ))
        }
        _ => None,
    }
}

/// Whether `layer` is an IntGrid layer of `doc`, which takes no tileset.
fn doc_layer_is_intgrid(doc: &SceneDocument, layer: &str) -> bool {
    doc.layer(layer)
        .is_some_and(|l| l.kind == engine_scene::SceneLayerKind::IntGrid)
}

/// The most history entries `history_list` lists, newest kept, and the most touched paths it
/// lists for one entry; it says how many more there are.
const ENTRY_LIMIT: usize = AUDIT_LIMIT;
const TOUCHED_LIMIT: usize = 64;
/// The map's change log, newest last: each revision with who made it and the entry it
/// made, undid or redid. A drag's merged frames are one change from `first_revision` to
/// `revision`.
fn changes(history: &UndoStack) -> Value {
    let listed: Vec<Value> = history
        .log()
        .map(|c| {
            json!({"first_revision": c.first_revision.to_string(),
            "revision": c.revision.to_string(), "actor": c.actor.as_deref(),
            "entry": c.entry.to_string(), "change": c.kind.as_str()})
        })
        .collect();
    json!({"listed": listed, "dropped": history.log_dropped().to_string()})
}

/// The refusal for `tool` while Studio hosts the session (ADR-0014 Phase 2).
pub(crate) fn hosted_by_studio(tool: &str, hint: &str) -> Value {
    failure(
        "session_hosted_by_studio",
        format!("`{tool}` is not available to an agent while Patina Studio hosts this session"),
        "session",
        hint,
    )
}

/// Why an undo or redo by entry changed nothing, for the agent.
fn history_refusal(e: engine_scene::HistoryRefusal, name: &str) -> Value {
    use engine_scene::HistoryRefusal as R;
    match e {
        R::NotFound { id } => {
            let mut v = failure(
                "unknown_entry",
                format!("No entry {id} can be {name}ne now"),
                "entry",
                "Read history_list: undo takes an entry from entries, redo one from redo_entries.",
            );
            v["entry"] = json!(id.to_string());
            v
        }
        R::Dependents { id, dependents } => {
            let (n, plural) = (dependents.len(), dependents.len() != 1);
            let entries = if plural { "entries" } else { "entry" };
            let listed: Value = dependents
                .into_iter()
                .map(|d| json!({"entry": d.id.to_string(), "actor": d.actor, "label": d.label}))
                .collect();
            // An undo is held back by later entries built on it; a redo by undone entries it
            // builds on, which must come back first.
            let mut v = if name == "undo" {
                failure(
                    "undo_conflict",
                    format!(
                        "Entry {id} cannot be undone alone: {n} later {entries} build{} on it",
                        if plural { "" } else { "s" }
                    ),
                    "entry",
                    "Undo the dependents first, or send cascade: true to undo them with it as one change.",
                )
            } else {
                failure(
                    "redo_conflict",
                    format!("Entry {id} cannot be redone alone: it builds on {n} undone {entries}"),
                    "entry",
                    "Redo the needed entries first, or send cascade: true to redo them before it as one change.",
                )
            };
            v["entry"] = json!(id.to_string());
            v[if name == "undo" {
                "dependents"
            } else {
                "needs"
            }] = listed;
            v
        }
        R::Failed(e) => scene_error(e),
    }
}

/// History entries as `history_list` gives them, oldest first: each one's ID (decimal), actor,
/// label and touched paths.
fn entries<'a>(
    all: impl DoubleEndedIterator<Item = engine_scene::HistoryEntry<'a>> + ExactSizeIterator,
) -> Value {
    let omitted = all.len().saturating_sub(ENTRY_LIMIT);
    // Newest first, so an omitted entry's touched paths are never worked out.
    let mut newest: Vec<_> = all.rev().take(ENTRY_LIMIT).collect();
    newest.reverse();
    let listed = newest
        .into_iter()
        .map(|e| {
            let more = e.touched.len().saturating_sub(TOUCHED_LIMIT);
            let mut v = json!({"entry":e.id.to_string(),"actor":e.actor,"label":e.label,
                "touched":e.touched.into_iter().take(TOUCHED_LIMIT).collect::<Vec<_>>()});
            if more > 0 {
                v["touched_omitted"] = json!(u64::try_from(more).expect("supported host width"));
            }
            v
        })
        .collect::<Vec<_>>();
    json!({"listed":listed,"omitted":u64::try_from(omitted).expect("supported host width")})
}
pub(crate) fn arguments<T: DeserializeOwned>(v: Value) -> Result<T, Value> {
    serde_json::from_value(v).map_err(|e| {
        failure(
            "invalid_arguments",
            e,
            "arguments",
            "Use the tool's published inputSchema.",
        )
    })
}
pub(crate) fn decimal(value: &str, path: &str) -> Result<u64, Value> {
    value
        .parse::<u64>()
        .ok()
        .filter(|n| n.to_string() == value)
        .ok_or_else(|| {
            failure(
                "invalid_id",
                "Expected a canonical unsigned decimal string",
                path,
                "Use the value returned by scene_summary or session_info.",
            )
        })
}
/// A document whose `space` cannot be read, or is not one this Patina edits: the refusal's own
/// code, JSON pointer, expected and got.
pub(crate) fn space_refused(refused: &engine_scene::document::SpaceRefusal) -> Value {
    let mut error = failure(refused.code, refused, &refused.path, refused.hint);
    error["expected"] = json!(refused.expected);
    error["got"] = refused.got.clone();
    error
}
/// The tools that place, read or run only what a 2D map holds: tiles, sprites, paths, 2D
/// animation, brains and menus. On a 3D map each is refused as export is.
const FOR_2D_MAPS: &[&str] = &[
    "ai_simulate",
    "animator_sample",
    "destruction",
    "nav_path",
    "net_preset",
    "playtest_bot_run",
    "sprite_bind",
    "sprite_place",
    "sprite_place_tilemap",
    "tile_get",
    "timeline_sample",
    "ui_accessibility",
];

/// `refused` as every door replies with it, with the detail of the field it is about.
pub(crate) fn play_3d_reply(refused: &engine_scene::Play3dRefusal) -> Value {
    let mut error = refused.wire();
    if let Some(cause) = &refused.cause {
        field_invalid(&mut error, cause, refused.path.clone(), cause.got.clone());
    }
    error
}

pub(crate) fn scene_error(e: SceneSdkError) -> Value {
    if let SceneSdkError::Space(refused) = &e {
        return space_refused(refused);
    }
    if let SceneSdkError::Play3d(refused) = &e {
        return play_3d_reply(refused);
    }
    if let SceneSdkError::FieldInvalid(refused) = &e {
        let mut error = failure("scene_field_invalid", refused, "", refused.detail.hint());
        let mut path = format!("{}.{}", refused.component, refused.field);
        if let Some(k) = refused.index {
            path.push_str(&format!("[{k}]"));
        }
        field_invalid(&mut error, refused, path, refused.got.clone());
        return error;
    }
    if let SceneSdkError::MapSaveTooLarge { bytes, limit } = &e {
        return json!({
            "code":"scene_too_large", "path":"scene", "message":e.to_string(),
            "expected":format!("at most {limit} bytes"), "got":bytes.to_string(),
            "hint":"Reduce scene size before saving."
        });
    }
    if let SceneSdkError::UpgradeRequired {
        path,
        found,
        required,
    } = &e
    {
        return json!({
            "code": SceneSdkError::UPGRADE_REQUIRED, "message": e.to_string(), "path": path,
            "expected": format!("schema_version >= {required}"), "got": found,
            "hint": if path == "/properties/game_projection" {
                "Undo the projection edit and save other changes. Review and apply project_upgrade, reopen the scene, then set its game projection."
            } else {
                "Undo the selection or explicitly choose entity, then save other changes. Review and apply project_upgrade before painting or inheriting the target."
            }
        });
    }
    failure(
        "scene_error",
        e,
        "scene",
        "Inspect the current scene and component schema.",
    )
}
/// The refusal for an edit, undo or redo of `path` (a material or sprite source) while the
/// person holds unapplied changes to it in Studio's `editor`: applying would drop them.
pub(crate) fn unapplied_in_studio(path: &str, editor: &str) -> Value {
    failure(
        "unapplied_edits",
        format!(
            "The person has changes to {path} in Studio's {editor} that are not applied yet; applying this would drop them."
        ),
        path,
        "Ask the person to apply or reset their changes in Studio, then read the file again and retry. A dry run is still answered.",
    )
}

pub(crate) fn conflict(expected: u64, actual: u64) -> Value {
    let mut v = failure(
        "revision_conflict",
        "Document revision changed",
        "expected_revision",
        "Read session_info and preview again against the current revision.",
    );
    v["expected"] = json!(expected.to_string());
    v["actual"] = json!(actual.to_string());
    v
}
pub(crate) fn read_scene(path: &Path) -> std::io::Result<String> {
    let mut text = String::new();
    File::open(path)?
        .take(MAX_SCENE_BYTES + 1)
        .read_to_string(&mut text)?;
    if u64::try_from(text.len()).unwrap_or(u64::MAX) > MAX_SCENE_BYTES {
        return Err(std::io::Error::other(
            "scene exceeds the 32 MiB session limit",
        ));
    }
    Ok(text)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Summary {
    after_entity: Option<String>,
    limit: Option<u16>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Describe {
    component: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entity {
    entity: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tile {
    layer: String,
    cell: [i32; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Revision {
    expected_revision: String,
}
/// `undo` and `redo`: this actor's newest entry, or the entry named, with its dependents if
/// `cascade` is set.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HistoryStep {
    expected_revision: String,
    entry: Option<String>,
    #[serde(default)]
    cascade: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recover {
    expected_revision: String,
    dry_run: bool,
}
/// What MCP says of a launched scene changed on disk since the session opened or saved it: its
/// contents, or a link in its path now leading elsewhere.
const CHANGED_ON_DISK: &str = "The launched scene on disk changed since opening or saving";
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Transaction {
    expected_revision: String,
    label: String,
    edits: Vec<SceneEdit>,
    #[serde(default)]
    review: review::Request,
    dry_run: bool,
    idempotency_key: Option<String>,
}
struct Retry {
    key: String,
    args: Value,
    result: Value,
}
mod cost;
mod document;
mod events;
mod game_frame;
mod lease;
mod pins;
pub(crate) use lease::Heartbeats;
mod project_files;
mod review;
mod viewport;

pub struct Session {
    pub archive: Option<crate::progress::ArchiveSession>,
    /// Applied upgrade records when this document and its dependencies were loaded.
    generation: String,
    doc: SceneDocument,
    history: UndoStack,
    registry: ComponentRegistry,
    prefabs: PrefabRegistry,
    actor: String,
    root: PathBuf,
    relative: PathBuf,
    path: PathBuf,
    /// The map's path as opened, `root` joined with `relative`, not resolved: where Studio keeps
    /// the open map's recovery copy, beside a link to the map when the map is one. Its folder is
    /// checked to be in the project when the session opens. The recovery offer, `scene_recover`
    /// and `scene_save`'s clearing all use it.
    opened: PathBuf,
    disk: Disk,
    writer: Option<LockGuard>,
    audit: VecDeque<Value>,
    events: Option<events::Feed>,
    execute: bool,
    /// The calling client's grant, within the session's own (see `Host::set_grant`).
    grant: crate::Permissions,
    playtest: crate::playtest::Captures,
    play_cost: Option<Value>,
    ai: crate::ai::Captures,
    debugger: crate::debugger::DebuggerState,
    /// This session's pin history; while Studio lends the map it holds Studio's own
    /// ([`crate::embed::LentMap::pins`]), so both doors record into one.
    pin_history: engine_debug::debug_pins::history::PinHistory,
    play_pair: engine_scene::net::pair::PlayPair,
    materials: crate::material::Materials,
    /// Script drafts `script_read` opened and `script_edit` changes.
    scripts: crate::script::Scripts,
    /// Prefab drafts `prefab_read` opened and `prefab_edit` changes.
    prefab_drafts: engine_scene::drafts::PrefabDrafts,
    loop_drafts: engine_sprite::project::sound_loop::LoopDrafts,
    sprites: crate::sprite::Sprites,
    loops: crate::sound_loop::Loops,
    retries: VecDeque<Retry>,
    import_checks: engine_sprite::project_checks::ImportChecks,
    files: engine_scene::project_files::ProjectExplorerState,
    gesture: u64,
    file_warnings: Vec<Value>,
    /// The agents connected to the shared session this session serves, in the order they
    /// connected; `None` when it serves one client of its own (`--stdio`).
    present: Option<Vec<Present>>,
    lease: lease::LeaseState,
    /// Last move awaiting publication by the shared host.
    moved: Option<String>,
    binding: Option<crate::shared::Binding>,
    retained: Option<Box<document::Retained>>,
    /// Snapshot for session_info only. Cleared when handing the map back.
    pub(crate) lent_map_drafts: bool,
    /// Whether the lending program itself wrote the shared map's live `.autosave.json` copy.
    pub(crate) lent_autosave_owned: bool,
    /// Accepted crash-recovery receipt lent from Studio for one draft check; cleared on swap.
    pub(crate) lent_accepted_recovery: Option<AcceptedRecovery>,
    /// Crash-recovery copies explicitly accepted through `scene_recover`, keyed by map origin.
    accepted_recoveries: std::collections::BTreeMap<u64, AcceptedRecovery>,
    /// Only the current session_info request, never the active tab's display.
    pub(crate) lent_activity: Option<crate::embed::HostActivity>,
    /// Open-tab check for one loop reload. A map-only lender cannot confirm this.
    pub(crate) lent_loop_tab: Option<bool>,
    /// The lending program's pin store for one `debug_pins` or `debug_session` request
    /// ([`crate::embed::Lender::pin_data_root`]); `None` otherwise.
    pub(crate) lent_pin_root: Option<PathBuf>,
    pub(crate) opened_target: Option<(String, u64)>,
    /// The GPU the program lending this session's map draws with; `None` outside Studio.
    host_gpu: Option<crate::embed::HostGpu>,
    /// The lent map's locked tile layers while it is lent ([`crate::embed::LentMap`]); empty
    /// otherwise, and always in a standalone session, which has no Studio view to lock in.
    locked_layers: engine_scene::viewport::LayerSet,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AcceptedRecovery {
    pub origin: u64,
    pub save_count: u64,
    pub entry_id: u64,
    pub sha256: String,
}

/// An agent connected to a shared session: its actor and what it was launched to do.
pub(crate) struct Present {
    pub(crate) notices: std::sync::Weak<engine_scene::commands::GestureNotices>,
    pub(crate) actor: String,
    pub(crate) grant: crate::Permissions,
}

/// Who holds the map and its on-disk baseline. Only a standalone session
/// owns the view. A lender must supply its own before it can be controlled.
enum Disk {
    Baseline {
        bytes: String,
        viewport: Box<engine_scene::viewport::Viewport>,
    },
    /// Another program holds the map and lends it for each batch of requests
    /// ([`crate::embed`]): its document, history, registries and disk tracker are swapped in
    /// while `lent` is true. A save goes through its tracker, as its own saves do.
    Lent {
        known: engine_scene::document::KnownMapFiles,
        lent: bool,
        /// A snapshot for one `unsaved_drafts` request, dropped when this lend ends.
        animators: Vec<UnsavedDraft>,
        /// A save landed during the current lend.
        saved: bool,
        /// An authored playtest or isolated debugger session ran and stopped during the current lend.
        played: bool,
    },
}

/// The map's paths as a session uses them, checked to be in the project.
struct MapPaths {
    root: PathBuf,
    /// The project-relative spelling `project_files` lists.
    relative: PathBuf,
    /// The map file, resolved.
    path: PathBuf,
    /// `root` joined with `relative`, not resolved.
    opened: PathBuf,
}

impl MapPaths {
    fn check(root: &Path, relative: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        if relative.to_str().is_none()
            || relative.is_absolute()
            || relative
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
            || !relative
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(engine_scene::project_path::has_scene_json_suffix)
        {
            return Err("scene must be a relative *.scene.json inside the project".into());
        }
        // The map's one key, the spelling `project_files` lists: an empty or `.` segment names
        // no folder. Every use of the map's path in the session (its key, the path it is opened
        // and saved through, its recovery copy) starts from this spelling.
        let plain = engine_scene::project_path::plain_rel(relative)
            .ok_or("scene must be a relative *.scene.json inside the project")?;
        let root = root.canonicalize()?;
        // Read as written, so a spelling the file system refuses (a separator after the file
        // name) is refused as before. Resolving alone would not refuse it on macOS, whose
        // realpath(3) passes over an empty or `.` segment after a file.
        std::fs::metadata(root.join(relative))?;
        let path = root.join(relative).canonicalize()?;
        // The map's recovery copy sits beside the map as opened, so that folder must be in the
        // project too, not only the map a link leads to.
        let folder = root
            .join(relative)
            .parent()
            .map(Path::canonicalize)
            .transpose()?;
        let relative = PathBuf::from(&plain);
        if !path.starts_with(&root) || !folder.is_some_and(|f| f.starts_with(&root)) {
            return Err("scene resolves outside the project".into());
        }
        Ok(Self {
            opened: root.join(&relative),
            root,
            relative,
            path,
        })
    }
}

impl Session {
    pub fn open(
        root: &Path,
        relative: &Path,
        permissions: crate::Permissions,
        registry: ComponentRegistry,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_locking(root, relative, permissions, registry, true)
    }
    /// Opens `relative` as [`Self::open`] does, but without taking the writer lock: for a reopen
    /// whose caller already holds the project's lock and hands it over with
    /// [`Self::adopt_writer`], so it is never free between the two sessions.
    pub(crate) fn open_for_handover(
        root: &Path,
        relative: &Path,
        permissions: crate::Permissions,
        registry: ComponentRegistry,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open_locking(root, relative, permissions, registry, false)
    }
    /// Gives this session the writer lock `writer` (from the session it replaces).
    pub(crate) fn adopt_writer(&mut self, writer: Option<LockGuard>) {
        self.writer = writer;
    }
    fn open_locking(
        root: &Path,
        relative: &Path,
        permissions: crate::Permissions,
        mut registry: ComponentRegistry,
        lock: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let generation = engine_upgrade::fs::project_read(root)?;
        let MapPaths {
            root,
            relative,
            path,
            opened,
        } = MapPaths::check(root, relative)?;
        let writer = if permissions.write && lock {
            Some(take_writer_lock(&root)?)
        } else {
            None
        };
        let baseline = read_scene(&path)?;
        let doc = SceneDocument::from_json(&baseline)?;
        // The shared judgement Studio opens maps with; its words, as a plain message.
        engine_scene::document::check_map_opens(&doc).map_err(|e| e.to_string())?;
        // Studio's starter components, prefabs and script behaviors, built as Studio builds them
        // (`engine_script::register_authoring`), so maps resolve here exactly as in Studio.
        let mut prefabs = PrefabRegistry::new();
        engine_script::register_authoring(&mut registry, &mut prefabs);
        for warning in prefabs.load_project_prefabs(&root) {
            eprintln!("{warning}");
        }
        let mut session = Self::assemble(
            MapPaths {
                root,
                relative,
                path,
                opened,
            },
            doc,
            registry,
            prefabs,
            Disk::Baseline {
                bytes: baseline,
                viewport: Box::default(),
            },
            &generation,
            permissions,
        );
        session.adopt_writer(writer);
        Ok(session)
    }

    /// A session for a map another program holds and lends for each batch of requests
    /// ([`crate::embed`]). The map's paths are checked as [`Self::open`] checks them, but the
    /// map is not read: until something is lent, the session holds a placeholder and refuses
    /// every call. It holds no writer lock until [`Self::adopt_writer`] gives it the lender's.
    pub(crate) fn lent(
        root: &Path,
        relative: &Path,
        permissions: crate::Permissions,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let generation = engine_upgrade::fs::project_read(root)?;
        let paths = MapPaths::check(root, relative)?;
        Ok(Self::assemble(
            paths,
            SceneDocument::new_template("Lent map", 32),
            ComponentRegistry::new(),
            PrefabRegistry::new(),
            Disk::Lent {
                known: engine_scene::document::KnownMapFiles::default(),
                lent: false,
                animators: Vec::new(),
                saved: false,
                played: false,
            },
            &generation,
            permissions,
        ))
    }

    fn assemble(
        paths: MapPaths,
        doc: SceneDocument,
        registry: ComponentRegistry,
        prefabs: PrefabRegistry,
        disk: Disk,
        generation: &engine_upgrade::fs::ProjectRead,
        permissions: crate::Permissions,
    ) -> Self {
        let MapPaths {
            root,
            relative,
            path,
            opened,
        } = paths;
        let files = project_files::scan(&root, &relative.to_string_lossy().replace('\\', "/"));
        let scripts = crate::script::Scripts::open(&root);
        Self {
            archive: None,
            doc,
            history: {
                let mut history = UndoStack::new();
                history.set_actor(engine_scene::actor::BATCH);
                history
            },
            registry,
            prefabs,
            // Until the host names its client ([`Self::set_actor`]): a batch run never does.
            actor: engine_scene::actor::BATCH.into(),
            opened,
            root,
            relative,
            path,
            disk,
            generation: generation.generation().to_owned(),
            writer: None,
            audit: VecDeque::new(),
            events: None,
            execute: permissions.execute,
            grant: crate::Permissions {
                write: true,
                execute: true,
            },
            playtest: Default::default(),
            play_cost: None,
            ai: Default::default(),
            debugger: Default::default(),
            pin_history: Default::default(),
            play_pair: Default::default(),
            materials: Default::default(),
            scripts,
            prefab_drafts: Default::default(),
            loop_drafts: Default::default(),
            loops: Default::default(),
            sprites: Default::default(),
            retries: VecDeque::new(),
            import_checks: Default::default(),
            files,
            gesture: 0,
            file_warnings: Vec::new(),
            present: None,
            lease: Default::default(),
            moved: None,
            retained: None,
            binding: None,
            opened_target: None,
            lent_map_drafts: false,
            lent_autosave_owned: false,
            lent_accepted_recovery: None,
            accepted_recoveries: Default::default(),
            lent_activity: None,
            lent_loop_tab: None,
            lent_pin_root: None,
            host_gpu: None,
            locked_layers: Default::default(),
        }
    }

    /// Swaps the lender's map in (or, called again, back out): its document, history,
    /// registries and disk tracker trade places with this session's. Only a lent session lends.
    pub(crate) fn swap_lent(&mut self, map: &mut crate::embed::LentMap<'_>) {
        let Disk::Lent {
            known,
            lent,
            animators,
            ..
        } = &mut self.disk
        else {
            return;
        };
        // Also runs when a malformed or interrupted request never consumed its snapshot.
        self.lent_map_drafts = false;
        self.lent_autosave_owned = false;
        self.lent_accepted_recovery = None;
        self.lent_activity = None;
        self.lent_loop_tab = None;
        self.lent_pin_root = None;
        animators.clear();
        std::mem::swap(&mut self.doc, map.doc);
        std::mem::swap(&mut self.history, map.history);
        std::mem::swap(&mut self.registry, map.registry);
        std::mem::swap(&mut self.prefabs, map.prefabs);
        std::mem::swap(known, map.known);
        std::mem::swap(self.materials.drafts_mut(), map.materials);
        std::mem::swap(self.sprites.drafts_mut(), map.sprites);
        std::mem::swap(self.scripts.drafts_mut(), map.scripts);
        std::mem::swap(&mut self.prefab_drafts, map.prefab_drafts);
        std::mem::swap(&mut self.loop_drafts, map.loop_drafts);
        std::mem::swap(&mut self.pin_history, map.pins);
        std::mem::swap(&mut self.play_pair, map.play_pair);
        std::mem::swap(&mut self.locked_layers, &mut map.locked_layers);
        *lent = !*lent;
    }

    /// Only the hosted project's animator definitions may cross the session
    /// boundary. Check each map once, including links in the path and at its end.
    pub(crate) fn lend_animators(&mut self, mut drafts: Vec<UnsavedDraft>) {
        let Disk::Lent {
            animators,
            lent: true,
            ..
        } = &mut self.disk
        else {
            return;
        };
        let mut checked = std::collections::BTreeMap::new();
        drafts.retain(|draft| {
            let UnsavedDraft::Animator { path, .. } = draft else {
                return false;
            };
            *checked.entry(path.clone()).or_insert_with(|| {
                engine_scene::project_path::confined_join(&self.root, path).is_ok()
            })
        });
        *animators = drafts;
    }

    /// The map's path as opened: the project root joined with its project-relative spelling.
    pub(crate) fn opened(&self) -> &Path {
        &self.opened
    }

    /// Follow a successful move in either host. Lease acquisition and save
    /// recheck the identity of the file through its new spelling.
    pub(crate) fn hosted_map_moved(&mut self, relative: &str) {
        self.relative = PathBuf::from(relative);
        self.opened = self.root.join(relative);
        self.path = self
            .opened
            .canonicalize()
            .ok()
            .filter(|p| p.starts_with(&self.root))
            .unwrap_or_else(|| self.opened.clone());
        self.moved = Some(relative.to_owned());
    }

    pub(crate) fn take_moved(&mut self) -> Option<String> {
        self.moved.take()
    }

    /// Whether another program holds this session's map ([`Self::lent`]).
    pub(crate) fn is_lent(&self) -> bool {
        matches!(self.disk, Disk::Lent { .. })
    }

    /// Whether a save landed since the last ask, in a lent session.
    pub(crate) fn take_saved(&mut self) -> bool {
        match &mut self.disk {
            Disk::Lent { saved, .. } => std::mem::take(saved),
            Disk::Baseline { .. } => false,
        }
    }

    /// Whether an authored playtest or isolated debugger session stopped since the last ask.
    pub(crate) fn take_played(&mut self) -> bool {
        match &mut self.disk {
            Disk::Lent { played, .. } => std::mem::take(played),
            Disk::Baseline { .. } => false,
        }
    }

    fn note_played(&mut self) {
        if let Disk::Lent { played, .. } = &mut self.disk {
            *played = true;
        }
    }

    /// Hands the writer lock back (a lent session, as its lender stops sharing).
    pub(crate) fn take_writer(&mut self) -> Option<LockGuard> {
        self.writer.take()
    }
    pub fn executable(&self) -> bool {
        self.execute && self.grant.execute
    }
    pub fn writable(&self) -> bool {
        self.writer.is_some() && self.grant.write
    }
    pub(crate) fn set_grant(&mut self, grant: crate::Permissions) {
        self.grant = grant;
    }
    pub(crate) fn map_revision(&self) -> u64 {
        self.history.revision()
    }

    /// Only this caller's connection. Nothing is persisted in the scene or history.
    fn gesture_notices(&self) -> Vec<Value> {
        let Some(inbox) = self
            .present
            .iter()
            .flatten()
            .find(|a| a.actor == self.actor)
            .and_then(|a| a.notices.upgrade())
        else {
            return Vec::new();
        };
        inbox.recent().into_iter().map(|(id, path)| {
            let what = if path.is_empty() {
                "the map".to_owned()
            } else {
                format!("`{path}`")
            };
            let message = format!("You changed {what}. The person's gesture stopped there and your change was kept.");
            json!({"id": id.to_string(), "path": path, "what": what, "message": message})
        }).collect()
    }

    /// The GPU the lending program draws with ([`crate::embed::EmbeddedHost::set_host_gpu`]).
    pub(crate) fn set_host_gpu(&mut self, gpu: crate::embed::HostGpu) {
        self.host_gpu = Some(gpu);
    }

    /// The agents connected to the shared session, as its hub sees them now.
    pub(crate) fn set_present(&mut self, present: Vec<Present>) {
        self.present = Some(present);
    }
    /// `session_info.session`: who shares the map now, the host first (the person, when
    /// Studio hosts), each agent with what it may do here. Null outside a shared session.
    fn presence(&self) -> Value {
        let Some(agents) = &self.present else {
            return Value::Null;
        };
        let mut actors = Vec::new();
        if self.is_lent() {
            actors.push(
                json!({"actor": engine_scene::actor::STUDIO, "kind": "person",
                "write": true, "execute": true}),
            );
        }
        actors.extend(agents.iter().map(|a| {
            json!({"actor": a.actor, "kind": "agent",
                "write": self.writer.is_some() && a.grant.write,
                "execute": self.execute && a.grant.execute})
        }));
        json!({"host": if self.is_lent() { "studio" } else { "patina-mcp" }, "actors": actors})
    }
    /// The open map, project-relative and `/`-separated.
    pub(crate) fn scene_path(&self) -> String {
        self.relative.to_string_lossy().replace('\\', "/")
    }
    /// The open map's crash-recovery copy as `scene_recover` would judge it: `null` when there is
    /// none, else its project path, whether it is offered and, when it is not, the refusal
    /// recovering it gives. That is Studio's judgement ([`engine_scene::document::load_map_recovery`]:
    /// the read, the parse and the tile-chunk check every host opens maps with), so the offer
    /// and the recovery agree. The copy is the one beside the
    /// map as opened, as Studio's is: a link's own copy, never its target's. Read only: nothing
    /// is recovered, written or removed.
    fn recovery(&self) -> Value {
        let copy = engine_scene::document::autosave_path_for(&self.relative)
            .to_string_lossy()
            .replace('\\', "/");
        if !self.opened_unchanged() {
            return json!({"copy": copy, "offered": false, "reason": CHANGED_ON_DISK});
        }
        let judged = self
            .doc
            .space()
            .and_then(|space| engine_scene::document::load_map_recovery(&self.opened, space))
            .map_err(|err| err.to_string());
        match judged {
            Ok(None) => Value::Null,
            Ok(Some(_)) => json!({"copy": copy, "offered": true}),
            Err(reason) => json!({"copy": copy, "offered": false, "reason": reason}),
        }
    }
    /// Names who this session's audit and history entries say made each change: an actor as
    /// [`engine_scene::actor`] spells it, which the host gives whole.
    pub fn set_actor(&mut self, actor: &str) {
        self.actor = actor.to_owned();
        self.history.set_actor(actor);
    }
    /// The project folder, canonical.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// A session can outlive another host's upgrade, even after the publication lock
    /// is gone. Keep the old session intact for inspection of the upgrade and recovery.
    pub(crate) fn current_project_read(&self) -> Result<engine_upgrade::fs::ProjectRead, Value> {
        let read = engine_upgrade::fs::project_read(&self.root)
            .map_err(crate::upgrade::upgrade_failure)?;
        if read.generation() != self.generation {
            let mut error = failure(
                "upgrade.generation_changed",
                "The project's applied upgrades changed after this session opened.",
                "project",
                if self.writer.is_none() && !self.is_lent() {
                    "Run project_upgrade status to reload this read-only session, then retry."
                } else {
                    "Preserve any edits and reopen this project before using scene tools."
                },
            );
            error["expected"] = json!(self.generation);
            error["got"] = json!(read.generation());
            return Err(error);
        }
        Ok(read)
    }

    /// A status read can refresh a clean reader after a different host
    /// published an upgrade. Load first. A failed reload must leave the
    /// selected map, archive, authority and connection intact.
    pub(crate) fn refresh_reader(
        &mut self,
        read: &engine_upgrade::fs::ProjectRead,
        permissions: crate::Permissions,
        registry: &ComponentRegistry,
    ) -> Result<bool, Value> {
        if self.generation == read.generation()
            || permissions.write
            || self.writer.is_some()
            || self.is_lent()
        {
            return Ok(false);
        }
        self.check_retained_upgrade()?;
        if let Some(what) = self.unsaved_summary() {
            return Err(failure(
                "unsaved_changes",
                format!("Reloading would discard {what}."),
                "project",
                "Preserve your edits before reopening this project.",
            ));
        }
        engine_scene::project::refuse_newer_project(&self.root).map_err(|e| {
            crate::project::refresh_failed(Path::new("patina.project.json"), &e.to_string())
        })?;
        let mut fresh = Self::open(&self.root, &self.relative, permissions, registry.clone())
            .map_err(|e| crate::project::refresh_failed(&self.relative, &e.to_string()))?;
        fresh.set_actor(&self.actor);
        fresh.set_grant(self.grant);
        fresh.archive = self.archive.take();
        fresh.audit = std::mem::take(&mut self.audit);
        fresh.events = self.events.take();
        fresh.present = self.present.take();
        fresh.binding = self.binding.take();
        fresh.lease = std::mem::take(&mut self.lease);
        *self = fresh;
        Ok(true)
    }
    /// What this session holds unsaved, which a project upgrade would leave out of date: the
    /// map's edits and any unsaved material or sprite drafts. `None` when everything is saved.
    pub fn unsaved_summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        if self.history.is_dirty() {
            parts.push("the map's unsaved edits".to_owned());
        }
        let drafts = self.materials.unsaved().len()
            + self.sprites.unsaved().len()
            + self.scripts.unsaved().len()
            + self.prefab_drafts.unsaved().len()
            + self.loop_drafts.values().filter(|d| d.dirty()).count();
        if drafts > 0 {
            parts.push(format!("{drafts} unsaved draft(s)"));
        }
        if self.archive.as_ref().is_some_and(|a| a.is_dirty()) {
            parts.push("the save archive's unsaved edits".to_owned());
        }
        (!parts.is_empty()).then(|| parts.join(" and "))
    }
    /// Gives up the session's writer lock and returns what a fresh session on the same map
    /// needs: the map's project path, the selected archive, and whether it held the lock.
    pub fn release_for_reopen(&mut self) -> (PathBuf, Option<crate::progress::ArchiveSession>) {
        (self.relative.clone(), self.archive.take())
    }
    /// Hands this session's writer lock to the session reopened in its place, so the lock is
    /// never free between them.
    pub(crate) fn hand_over_writer(&mut self) -> Option<LockGuard> {
        self.writer.take()
    }
    /// Takes back what [`Self::release_for_reopen`] gave up when no fresh session opened. The
    /// writer lock was never let go, so the session can write as before.
    pub fn restore_after_failed_reopen(
        &mut self,
        archive: Option<crate::progress::ArchiveSession>,
    ) {
        self.archive = archive;
    }
    /// The open map's folder, project-relative and `/`-separated (`""` for the project folder).
    fn scene_folder(&self) -> String {
        self.relative
            .parent()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default()
    }
    fn require_writer(&self) -> Result<(), Value> {
        if self.writable() {
            Ok(())
        } else {
            Err(failure(
                "permission_denied",
                "This session has read permission",
                "session",
                "The project owner can launch with --write to grant scene edits.",
            ))
        }
    }
    fn require_revision(&self, rev: &str) -> Result<u64, Value> {
        self.require_revision_in(&self.history, rev)
    }
    /// [`Self::require_revision`] against `history`: this session's, or the lending program's
    /// between lends.
    pub(crate) fn require_revision_in(&self, history: &UndoStack, rev: &str) -> Result<u64, Value> {
        let expected = decimal(rev, "expected_revision")?;
        let actual = history.revision();
        if actual == expected {
            Ok(actual)
        } else {
            Err(self.scene_conflict_in(history, expected, actual, Some(&[])))
        }
    }
    /// A revision conflict on the map, naming the map and the newest change since `expected`:
    /// who made it and the entry it made, undid or redid (ADR-0014 (d)); and `conflict_path`,
    /// where `paths` (what the refused edits would change) first meet a change since `expected`,
    /// or null, with `conflict_path_complete: false` when that null is not a proof (part of what
    /// changed can no longer be read, or `paths` is `None`: too many edits to compare). Additive
    /// to [`conflict`]'s fields.
    fn scene_conflict(&self, expected: u64, actual: u64, paths: Option<&[String]>) -> Value {
        self.scene_conflict_in(&self.history, expected, actual, paths)
    }
    fn scene_conflict_in(
        &self,
        history: &UndoStack,
        expected: u64,
        actual: u64,
        paths: Option<&[String]>,
    ) -> Value {
        let mut v = conflict(expected, actual);
        v["document"] = json!(self.scene_path());
        if let Some(c) = history.log().next_back().filter(|c| c.revision > expected) {
            v["by"] = json!({"actor": c.actor.as_deref(), "entry": c.entry.to_string(),
                "change": c.kind.as_str()});
        }
        let at = paths.map_or(ConflictPath::Unknown, |p| {
            history.conflict_path(expected, p)
        });
        v["conflict_path"] = match at {
            ConflictPath::At(path) => json!(path),
            ConflictPath::Nowhere => Value::Null,
            ConflictPath::Unknown => {
                v["conflict_path_complete"] = json!(false);
                Value::Null
            }
        };
        v
    }
    /// Whether the map as opened is still this session's map in this project: `opened` still
    /// leads to the map the session opened (`path`), and its folder, where the recovery copy
    /// sits, is still in the project. Links in the scene's path are followed again on every
    /// use, so a link changed since opening is caught here, before anything is read beside the
    /// map, recovered or removed. A change between this check and the read or removal it guards
    /// is not caught.
    fn opened_unchanged(&self) -> bool {
        self.opened.canonicalize().is_ok_and(|p| p == self.path)
            && self
                .opened
                .parent()
                .and_then(|f| f.canonicalize().ok())
                .is_some_and(|f| f.starts_with(&self.root))
    }
    fn record(&mut self, tool: &str, label: &str, tier: Tier) {
        self.record_at(self.history.revision(), tool, label, tier);
    }
    /// [`Self::record`], at the map revision `revision` (the lending program's, between lends).
    pub(crate) fn record_at(&mut self, revision: u64, tool: &str, label: &str, tier: Tier) {
        if self.audit.len() == AUDIT_LIMIT {
            self.audit.pop_front();
        }
        self.audit
            .push_back(json!({"actor":self.actor,"tool":tool,"label":label,
            "tier":tier.as_str(),"revision":revision.to_string()}));
    }
    /// Audits a project upgrade's apply or restore (destructive command `command`) in this
    /// session, the one that ran it or the one reopened after it.
    pub(crate) fn record_upgrade(&mut self, command: &str, label: &str) {
        self.record(
            "project_upgrade",
            label,
            engine_scene::tier::of_change(command),
        );
    }
    /// Hands this session's audit to the session reopened in its place, so a reopen after an
    /// upgrade does not lose it.
    pub(crate) fn take_audit(&mut self) -> VecDeque<Value> {
        std::mem::take(&mut self.audit)
    }
    pub(crate) fn continue_audit(&mut self, mut audit: VecDeque<Value>) {
        while audit.len() > AUDIT_LIMIT {
            audit.pop_front();
        }
        self.audit = audit;
    }
    /// A display request must address the same held map as the session. Studio
    /// can retain a linked filename while hosting the resolved map.
    fn holds_display_map(&self, host: &dyn crate::embed::LentFiles) -> bool {
        matches!(self.disk, Disk::Lent { lent: false, .. })
            && host.shared_map().is_some_and(|key| {
                key == self.scene_path()
                    || MapPaths::check(&self.root, Path::new(&key))
                        .is_ok_and(|held| held.path == self.path)
            })
    }

    /// What cannot be done with the open map because it is 3D: the tools, and the reason Studio's
    /// Export gives. Null for a 2D map.
    fn unavailable(&self) -> Value {
        self.doc.require_2d().err().map_or(Value::Null, |error| {
            let mut out = scene_error(error);
            out["tools"] = json!(
                FOR_2D_MAPS
                    .iter()
                    .copied()
                    .chain(["scene_export", "scene_export_web"])
                    .collect::<Vec<_>>()
            );
            // Parts of tools that otherwise work on the map.
            out["calls"] = json!([
                "debug_pins op create",
                "debug_session hz other than 60, op hit, movement, speed, capture position, step and step_until entity, condition.kind enter_region and event",
                "scene_validate routes, journey, budget",
                "transaction_apply ops tile.paint, tile.fill, terrain.paint, sprite.place, tilemap.place, layer.tileset.set",
                "viewport ops viewport.set_projection",
                "viewport ops viewport.studio controls.context tiles, controls.drawer tile_palette, controls.tool brush, eraser, fill, controls.view_3d false",
                "viewport pick",
                "viewport play movement, interact",
            ]);
            out
        })
    }

    /// Answers tool `name`, with the map's host for requests answered between lends.
    pub(crate) fn call_with(
        &mut self,
        name: &str,
        access: Access,
        args: Value,
        lender: Option<&mut dyn crate::embed::Lender>,
    ) -> ToolResult {
        // A lent map is Studio's to check: `self.doc` is a placeholder until it is lent.
        if FOR_2D_MAPS.contains(&name) || (name == "viewport" && args.get("pick").is_some()) {
            self.doc.require_2d().map_err(scene_error)?;
        }
        if name == "game_frame" {
            return self.game_frame(args, lender);
        }
        if name == "debug_pins"
            && let Some(host) = lender
        {
            return self.live_pin(args, host);
        }
        let files = lender.map(|host| host as &mut dyn crate::embed::LentFiles);
        if name == "project_file_edit" && args.get("op").and_then(Value::as_str) == Some("open") {
            return self.open_document(args, files);
        }
        if name == "viewport" {
            return self.viewport(args, files);
        }
        if let Some(files) = files {
            if name != "project_file_edit" || !matches!(self.disk, Disk::Lent { lent: false, .. }) {
                return Err(failure(
                    "internal_error",
                    "Only a file action is answered against the lending program's project",
                    "session",
                    "Call again.",
                ));
            }
            return self.project_file_edit_lent(args, files);
        }
        if let Disk::Lent { lent, .. } = self.disk {
            if !lent {
                return Err(failure(
                    "session_map_not_lent",
                    "The program hosting this session is not lending its map right now",
                    "session",
                    "Call again; requests are answered while the host lends its map.",
                ));
            }
            if name == "project_file_edit" {
                return Err(hosted_by_studio(
                    "project_file_edit",
                    "This program does not lend its project's files; ask the person to make this file change.",
                ));
            }
            // Every file change comes from the program lending the map, so the list is read
            // again for each listing rather than kept.
            if name == "project_files" {
                self.files = project_files::scan(
                    &self.root,
                    &self.relative.to_string_lossy().replace('\\', "/"),
                );
            }
        }
        if matches!(access, Access::Execute) && !self.executable() {
            return Err(failure(
                "permission_denied",
                "Test execution is disabled",
                "session",
                "Launch with --execute to grant isolated registered playtests.",
            ));
        }
        if matches!(access, Access::Write) {
            self.require_writer()?;
        }
        // The tier the audit records for a change this call makes here; transaction_apply,
        // project_file_edit and sound_loop judge their own.
        let tier = if matches!(access, Access::Execute) {
            Tier::Execute
        } else {
            Tier::Write
        };
        let data_root = self
            .lent_pin_root
            .clone()
            .unwrap_or_else(engine_debug::debug_pins::store::resolve_data_root);
        if name == "debug_session" {
            let ctx = crate::debugger::DebugContext {
                project_root: &self.root,
                scene_relative: &self.relative,
                doc: &self.doc,
                registry: &self.registry,
                prefabs: &self.prefabs,
                scene_revision: self.history.revision(),
                writable: self.writable(),
                hosted: self.is_lent(),
                data_root: &data_root,
            };
            let result = crate::debugger::call_session(&mut self.debugger, &ctx, args)?;
            if result["stopped"] == true {
                self.note_played();
            }
            self.record("debug_session", "Isolated debugger control", tier);
            return Ok(result);
        }
        if name == "debug_pins" {
            let pin = crate::debugger::PinArgs::parse(args)?;
            // A pin holds a tile and a 2D position, and Studio makes one only while playing.
            if pin.op == "create" {
                self.doc.require_2d().map_err(scene_error)?;
            }
            let ctx = crate::debugger::DebugContext {
                project_root: &self.root,
                scene_relative: &self.relative,
                doc: &self.doc,
                registry: &self.registry,
                prefabs: &self.prefabs,
                scene_revision: self.history.revision(),
                writable: self.writable(),
                hosted: self.is_lent(),
                data_root: &data_root,
            };
            let (op, writes, dry_run) = (pin.op.clone(), pin.writes(), pin.dry_run());
            let result = crate::debugger::call_pins(
                &mut self.debugger,
                &ctx,
                &mut self.pin_history,
                &self.actor,
                pin,
            )?;
            // A preview changes nothing, so it leaves no audit row; a read is audited as one. A
            // change is audited at the tier its result reports (a trash is destructive) and names
            // its command, pin and pins revision.
            if !dry_run {
                if writes {
                    let tier = if result["tier"] == "destructive" {
                        Tier::Destructive
                    } else {
                        Tier::Write
                    };
                    let label = result["label"].as_str().map_or_else(
                        || format!("Changed a local debugger pin ({op})"),
                        str::to_owned,
                    );
                    self.record("debug_pins", &label, tier);
                    if let Some(entry) = self.audit.back_mut() {
                        entry["command"] = result["command"].clone();
                        entry["id"] = result["id"].clone();
                        entry["pins_revision"] = result["pins_revision"].clone();
                    }
                } else {
                    self.record(
                        "debug_pins",
                        &format!("Read local debugger pins ({op})"),
                        Tier::Read,
                    );
                }
            }
            return Ok(result);
        }
        if name == "crash_inspect" {
            #[derive(Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Crash {
                id: Option<String>,
            }
            let a: Crash = arguments(args)?;
            let result = match a.id {
                Some(id) => engine_debug::crash::inspect_project(&self.root, &id),
                None => {
                    engine_debug::crash::list_project(&self.root).map(|ids| json!({"sessions":ids}))
                }
            };
            return result.map_err(|e| {
                failure(
                    "crash_unavailable",
                    e,
                    "id",
                    "Choose a completed capture in the project crashes folder.",
                )
            });
        }
        if name == "scene_export_targets" {
            let _: Empty = arguments(args)?;
            return Ok(json!({
                "host_os": std::env::consts::OS,
                "targets": engine_sprite::project::export::available_targets(),
            }));
        }
        if matches!(name, "scene_export" | "scene_export_web") {
            let (expected_revision, target, dry_run) = if name == "scene_export" {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct ExportArgs {
                    expected_revision: String,
                    target: engine_sprite::project::export::ExportTarget,
                    #[serde(default)]
                    dry_run: bool,
                }
                let a: ExportArgs = arguments(args)?;
                (a.expected_revision, a.target, a.dry_run)
            } else {
                let rev: Revision = arguments(args)?;
                (
                    rev.expected_revision,
                    engine_sprite::project::export::ExportTarget::Web,
                    false,
                )
            };
            if !dry_run {
                self.require_writer()?;
            }
            let expected = decimal(&expected_revision, "expected_revision")?;
            if self.history.revision() != expected {
                return Err(self.scene_conflict(expected, self.history.revision(), Some(&[])));
            }
            if let Some(reason) = target.unavailable_reason() {
                return Err(json!(ExportIssue::unsupported_target(reason)));
            }
            // Before a player is looked for, so both refuse a 3D map with or without one.
            engine_sprite::project::export::check_space(&self.doc).map_err(|issue| json!(issue))?;
            if dry_run {
                let player = engine_sprite::project::export::template_for_scene(
                    target,
                    &self.doc,
                    &self.registry,
                    &self.prefabs,
                );
                let plan = engine_sprite::project::export::preflight_export(
                    &self.root,
                    Some(&self.scene_folder()),
                    &self.doc,
                    &self.registry,
                    &self.prefabs,
                    target,
                    player.as_deref().map_err(String::as_str),
                )
                .map_err(|issue| json!(issue))?;
                let mut plan = serde_json::to_value(plan)
                    .map_err(|e| failure("internal", e, "plan", "Report this export plan bug."))?;
                plan["dry_run"] = json!(true);
                return Ok(plan);
            }
            let player = engine_sprite::project::export::template_for_scene(
                target,
                &self.doc,
                &self.registry,
                &self.prefabs,
            )
            .map_err(|e| json!(ExportIssue::player_unavailable(e)))?;
            let receipt = engine_sprite::project::export::export_scene(
                &self.root,
                Some(&self.scene_folder()),
                &self.doc,
                &self.registry,
                &self.prefabs,
                target,
                &player,
            )
            .map_err(|issue| json!(issue))?;
            self.record(name, "Export playable 2D game", tier);
            return Ok(receipt);
        }
        if matches!(name, "sprite_place" | "sprite_place_tilemap") {
            let tx = crate::sprite::placement_args(name, args)?;
            let id = self.doc.next_placement_id().map_err(scene_error)?;
            let mut result = self.transaction(tx)?;
            result["entity"] = json!(id.0.to_string());
            return Ok(result);
        }
        if name == "sprite_bind" {
            let args = crate::sprite::binding_args(&self.root, args)?;
            return self.transaction(args);
        }
        if name.starts_with("sprite_") {
            let writable = self.writable();
            let result = self.sprites.call(&self.root, name, args, writable)?;
            if name == "sprite_import_history"
                || (name == "sprite_import_edit" && result["dry_run"] == false)
            {
                self.record(
                    name,
                    &format!(
                        "{} · sprite revision {}",
                        result["source"].as_str().unwrap_or_default(),
                        result["revision"].as_str().unwrap_or_default()
                    ),
                    tier,
                );
            }
            return Ok(result);
        }
        if name == "unsaved_drafts" {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Empty {}
            let _: Empty = arguments(args)?;
            let mut drafts = self.materials.unsaved();
            drafts.extend(self.sprites.unsaved());
            if let Disk::Lent { animators, .. } = &mut self.disk {
                drafts.append(animators);
            }
            drafts.extend(self.scripts.unsaved());
            drafts.extend(self.prefab_drafts.read_unsaved());
            drafts.extend(engine_sprite::project::sound_loop::unsaved(
                &self.loop_drafts,
            ));
            return Ok(json!({ "drafts": drafts }));
        }
        if name == "script_edit" {
            return self.script_edit(args, tier);
        }
        if name == "prefab_edit" {
            return self.prefab_edit(args, tier);
        }
        if name == "sound_loop" {
            let writable = self.writable();
            let hosted = self.is_lent().then_some(&mut self.loop_drafts);
            let command = match args["op"].as_str() {
                Some("discard") => Some("sound_loop.discard"),
                Some("reload") => Some("sound_loop.reload"),
                _ => None,
            };
            let (mut result, label) =
                self.loops
                    .call(&self.root, args, writable, hosted, self.lent_loop_tab)?;
            let tier = if let Some(command) = command {
                let tier = engine_scene::tier::of_change(command);
                // A discard that leaves the draft open changes nothing, so it claims no tier.
                if command != "sound_loop.discard" || result["changed"] == true {
                    result["tier"] = json!(tier);
                }
                tier
            } else {
                tier
            };
            if let Some(label) = label {
                self.record(name, &label, tier);
            }
            return Ok(result);
        }
        if name.starts_with("material_") {
            let writable = self.writable();
            let result = self.materials.call(&self.root, name, args, writable)?;
            if matches!(name, "material_undo" | "material_redo" | "material_persist")
                || (name == "material_edit" && result["dry_run"] == false)
            {
                self.record(
                    name,
                    &format!(
                        "{} · material revision {}",
                        result["path"].as_str().unwrap_or(""),
                        result["revision"].as_str().unwrap_or("")
                    ),
                    tier,
                );
            }
            return Ok(result);
        }
        if name.starts_with("save_archive_") {
            let writable = self.writable();
            let archive = self.archive.as_mut().ok_or_else(|| {
                failure(
                    "archive_unavailable",
                    "No save archive open",
                    "session",
                    "Select --save-archive when starting the host.",
                )
            })?;
            return archive.call(
                name,
                args,
                writable,
                &self.actor,
                &self.registry,
                &self.prefabs,
            );
        }
        match name {
            "session_lease" => self.lease_command(args),
            "session_info" => {
                let events = self.poll_events(args)?;
                Ok(json!({
                    "scene":self.scene_path(),
                    "space":self.doc.space().unwrap_or_default(),
                    "unavailable":self.unavailable(),
                    "permission":if self.writable(){"write"}else{"read"},
                    "revision":self.history.revision().to_string(),
                    "dirty":self.history.is_dirty() || self.lent_map_drafts,
                    "execute":self.executable(), "actor":self.actor, "recovery":self.recovery(),
                    "hosted_by":self.is_lent().then_some("studio"),
                    "session":self.presence(), "lease":self.lease_info(),
                    "gesture_notices":self.gesture_notices(), "host_gpu":self.host_gpu,
                    "host_activity":self.lent_activity.as_ref().map(crate::embed::HostActivity::wire),
                    "events":events,
                }))
            }
            "scene_properties" => {
                let _: Empty = arguments(args)?;
                let properties = engine_scene::metadata::PROPERTIES;
                let fields: Vec<_> = properties
                    .fields
                    .iter()
                    .map(|f| {
                        let mut out =
                            json!({"key":f.name,"description":f.tooltip,"schema":schema::spec(f)});
                        schema::mark_field_spaces(&mut out, &properties, f.name);
                        out
                    })
                    .collect();
                Ok(
                    json!({"properties":self.doc.properties,"fields":fields,"revision":self.history.revision().to_string()}),
                )
            }
            "project_files" => self.project_files(args),
            "project_file_edit" => self.project_file_edit(args),
            "script_read" => self.script_read(args),
            "prefab_read" => crate::prefab::read(
                &mut self.prefab_drafts,
                &self.files,
                &self.root,
                &self.prefabs,
                &self.registry,
                args,
            ),
            "glb_inspect" => crate::glb_inspect::inspect(&self.root, args),
            "scene_validate" => {
                let folder = self.scene_folder();
                let problems = crate::validate::scene_problems(
                    &self.root,
                    &folder,
                    &self.doc,
                    &self.registry,
                    &self.prefabs,
                    self.scripts.drafts(),
                    &mut self.import_checks,
                );
                let cost = if args.get("budget").is_some() {
                    self.current_play_cost()
                } else {
                    None
                };
                crate::validate::inspect(
                    &self.doc,
                    &self.registry,
                    &self.prefabs,
                    &problems,
                    self.history.revision(),
                    args,
                    cost,
                )
            }
            "scene_summary" => {
                use std::ops::Bound::{Excluded, Unbounded};
                let a: Summary = arguments(args)?;
                let limit = a.limit.unwrap_or(64);
                if !(1..=256).contains(&limit) {
                    return Err(failure(
                        "invalid_limit",
                        "Page size must be 1..256",
                        "limit",
                        "Choose a smaller page.",
                    ));
                }
                let after = a
                    .after_entity
                    .as_deref()
                    .map(|s| decimal(s, "after_entity"))
                    .transpose()?
                    .map(|n| Excluded(SceneEntityId(n)))
                    .unwrap_or(Unbounded);
                let mut ids = self
                    .doc
                    .entities
                    .range((after, Unbounded))
                    .map(|(id, _)| id.0.to_string());
                let page: Vec<_> = ids.by_ref().take(usize::from(limit)).collect();
                let next = ids.next().and_then(|_| page.last());
                Ok(
                    json!({"name":self.doc.name,"space":self.doc.space().unwrap_or_default(),"revision":self.history.revision().to_string(),"layers":self.doc.tile_layers.iter().map(|l|&l.name).collect::<Vec<_>>(),"entity_count":u64::try_from(self.doc.entities.len()).expect("supported host width"),"entities":page,"next_after_entity":next}),
                )
            }
            "schema_describe" => {
                let a: Describe = arguments(args)?;
                match a.component {
                    Some(id) => self.registry.get(&id).map(schema::describe).ok_or_else(|| {
                        failure(
                            "unknown_component",
                            id,
                            "component",
                            "List components with schema_describe({}).",
                        )
                    }),
                    None => {
                        let space = self.doc.space().unwrap_or_default();
                        let ids = |unavailable: bool| {
                            self.registry
                                .iter()
                                .filter(|d| !unavailable || !d.spaces.allows(space))
                                .map(|d| d.stable_id)
                                .collect::<Vec<_>>()
                        };
                        Ok(json!({"components":ids(false),"space":space,"unavailable":ids(true)}))
                    }
                }
            }
            "docs_search" => crate::discovery::docs(&self.registry, self.archive.is_some(), args),
            "animator_sample" => {
                crate::animator::read(&self.root, &self.doc, &self.registry, &self.prefabs, args)
            }
            "entity_get" => {
                let a: Entity = arguments(args)?;
                let id = SceneEntityId(decimal(&a.entity, "entity")?);
                let e = self.doc.entity(id).ok_or_else(|| {
                    failure(
                        "unknown_entity",
                        &a.entity,
                        "entity",
                        "Read the IDs in scene_summary.",
                    )
                })?;
                let mut out = json!({"entity":a.entity,"prefab":e.prefab,"components":e.components,"revision":self.history.revision().to_string()});
                let space = self.doc.space().unwrap_or_default();
                if let Some(angles) = schema::rotations(&self.registry, space, &e.components) {
                    out["euler_yxz_deg"] = angles;
                }
                Ok(out)
            }
            "ai_simulate" => {
                let report = self.ai.run(
                    &self.doc,
                    &self.registry,
                    &self.prefabs,
                    self.history.revision(),
                    args,
                )?;
                self.record(
                    name,
                    &format!(
                        "Town Day run {}",
                        report["run_id"].as_str().unwrap_or_default()
                    ),
                    tier,
                );
                Ok(report)
            }
            "ui_accessibility" => crate::accessibility::read(&self.doc, args),
            "net_preset" => {
                match crate::net::prepare(&self.doc, args, self.writable(), self.executable())? {
                    crate::net::Action::Respond(v) => Ok(v),
                    crate::net::Action::PairStatus => {
                        let mut status = json!(self.play_pair.status());
                        status["schema"] = engine_scene::net::pair::op_schema();
                        Ok(status)
                    }
                    crate::net::Action::Pair {
                        commands,
                        expected_revision,
                        dry_run,
                    } => {
                        let status = self
                            .play_pair
                            .execute(
                                &commands,
                                expected_revision,
                                dry_run,
                                &self.actor,
                                &self.registry,
                                &self.prefabs,
                            )
                            .map_err(|mut error| {
                                if let Some(field) = error.path.strip_prefix("ops") {
                                    error.path = format!("commands{field}");
                                }
                                let mut refusal = json!(error);
                                refusal["message"] = json!(error.to_string());
                                refusal
                            })?;
                        if !dry_run {
                            let label = format!("Two-player preview revision {}", status.revision);
                            self.record(name, &label, Tier::Execute);
                        }
                        let mut receipt = json!(status);
                        receipt["dry_run"] = json!(dry_run);
                        receipt["tier"] = json!(Tier::Execute);
                        Ok(receipt)
                    }
                    crate::net::Action::ApplyPreset {
                        preset,
                        expected_revision,
                        dry_run,
                        config,
                    } => {
                        let warnings = config.warnings();
                        let tx = json!({
                            "label": format!("Set networking preset `{preset}`"),
                            "expected_revision": expected_revision,
                            "dry_run": dry_run,
                            "edits": [{
                                "op": "scene.property.set",
                                "field": engine_scene::net::FIELD,
                                "value": config,
                            }],
                        });
                        let mut receipt = self.transaction(tx)?;
                        receipt["preset"] = json!(preset);
                        receipt["settings"] = json!(config);
                        receipt["warnings"] = json!(warnings);
                        Ok(receipt)
                    }
                }
            }
            "ai_explain" => self.ai.explain(args),
            "timeline_sample" => {
                crate::timeline::sample(&self.doc, &self.registry, &self.prefabs, args)
            }
            "nav_path" => crate::navigation::path(&self.doc, args),
            "destruction" => {
                crate::destruction::call(&self.root, &self.doc, &self.registry, &self.prefabs, args)
            }
            "tile_get" => {
                let a: Tile = arguments(args)?;
                let layer = self.doc.layer(&a.layer).ok_or_else(|| {
                    failure(
                        "unknown_layer",
                        a.layer,
                        "layer",
                        "Read the layers in scene_summary.",
                    )
                })?;
                Ok(
                    json!({"tile":layer.get_tile(a.cell.into()),"revision":self.history.revision().to_string()}),
                )
            }
            "transaction_apply" => self.transaction(args),
            "playtest_bot_run" => {
                let authored = args.get("scenario").is_none();
                let unsaved = authored && self.non_scene_play_inputs_pending();
                let autosave_owned = self.lent_autosave_owned;
                let baseline_sha256 = authored.then(|| self.play_baseline_sha256());
                let profile = args["profile"] == true;
                let result = self
                    .playtest
                    .run(
                        args,
                        crate::playtest::Context {
                            root: &self.root,
                            scene: &self.relative,
                            doc: &self.doc,
                            registry: &self.registry,
                            prefabs: &self.prefabs,
                            history: &self.history,
                            unsaved,
                            autosave_owned,
                            baseline_sha256,
                        },
                    )
                    .and_then(|report| self.record_play_cost(report, profile));
                if result
                    .as_ref()
                    .is_ok_and(|report| report["scenario"] == "journey")
                {
                    self.note_played();
                }
                let label = match &result {
                    Ok(report) => format!(
                        "{} run {}",
                        report["scenario"].as_str().unwrap_or_default(),
                        report["run_id"].as_str().unwrap_or_default()
                    ),
                    Err(error) => format!(
                        "Playtest failed: {}",
                        error["code"].as_str().unwrap_or("unknown")
                    ),
                };
                self.record(name, &label, tier);
                result
            }
            "profile_get" => self.playtest.get(args),
            "history_list" => {
                let _: Empty = arguments(args)?;
                Ok(
                    json!({"revision":self.history.revision().to_string(),"undo_count":u64::try_from(self.history.undo_len()).expect("supported host width"),"redo_count":u64::try_from(self.history.redo_len()).expect("supported host width"),"actions":self.audit,
                        "entries":entries(self.history.entries()),"redo_entries":entries(self.history.redo_entries()),
                        "changes":changes(&self.history),"you":self.actor}),
                )
            }
            "undo" | "redo" => {
                let a: HistoryStep = arguments(args)?;
                self.check_lease(false)?;
                self.require_revision(&a.expected_revision)?;
                let undo = name == "undo";
                // Without an entry: this actor's newest (ADR-0014 (g)), not another's.
                let id = match &a.entry {
                    Some(e) => decimal(e, "entry")?,
                    None => if undo {
                        self.history.newest_undo_by(&self.actor)
                    } else {
                        self.history.newest_redo_by(&self.actor)
                    }
                    .ok_or_else(|| {
                        failure(
                            "empty_history",
                            format!("{} has no entry to {name}", self.actor),
                            name,
                            "Read history_list, and name another actor's entry with entry.",
                        )
                    })?,
                };
                let result = if undo {
                    self.history.undo_entry(
                        id,
                        a.cascade,
                        &mut self.doc,
                        &self.registry,
                        &self.prefabs,
                    )
                } else {
                    self.history.redo_entry(
                        id,
                        a.cascade,
                        &mut self.doc,
                        &self.registry,
                        &self.prefabs,
                    )
                };
                let labels = result.map_err(|e| history_refusal(e, name))?;
                let label = labels.first().cloned().unwrap_or_default();
                // The audit names every entry the cascade took with it, not only the one asked.
                let audited = if labels.len() > 1 {
                    format!("{label} (cascade: {})", labels[1..].join("; "))
                } else {
                    label.clone()
                };
                self.record(name, &audited, tier);
                let mut v = json!({"label":label,"entry":id.to_string(),"revision":self.history.revision().to_string()});
                if labels.len() > 1 {
                    v["cascaded"] = json!(labels[1..]);
                }
                Ok(v)
            }
            "scene_save" => {
                let a: Revision = arguments(args)?;
                self.check_lease(false)?;
                self.require_revision(&a.expected_revision)?;
                self.save()
            }
            "scene_recover" => self.recover(args),
            _ => Err(failure("unknown_tool", name, "name", "Use tools/list.")),
        }
    }
    // A newly opened Studio cannot see unsaved imports, scripts, prefabs, loops or unapplied
    // animators. In-memory scene edits on the open map are staged outside the project so
    // `playtest_bot_run` tests unsaved map edits without writing to project files, while
    // unreviewed cold crash-recovery copies and external baseline edits are still refused.
    pub(super) fn non_scene_play_inputs_pending(&self) -> bool {
        self.lent_map_drafts
            || !self.materials.unsaved().is_empty()
            || !self.sprites.unsaved().is_empty()
            || !self.scripts.unsaved().is_empty()
            || !self.prefab_drafts.read_unsaved().is_empty()
            || engine_sprite::project::sound_loop::unsaved(&self.loop_drafts)
                .next()
                .is_some()
            || matches!(&self.disk, Disk::Lent { animators, .. } if !animators.is_empty())
            || self.unreviewed_map_recovery()
    }

    fn unreviewed_map_recovery(&self) -> bool {
        let recovery = self.recovery();
        if recovery.is_null() {
            return false;
        }
        if recovery["offered"] != true {
            return true;
        }
        if self.lent_autosave_owned {
            return false;
        }
        let current_sha = engine_scene::document::map_recovery_digest(&self.opened);
        let matches = |acc: &AcceptedRecovery| {
            acc.origin == self.history.origin()
                && acc.save_count == self.history.save_count()
                && self.history.is_dirty()
                && self.history.entries().any(|e| e.id == acc.entry_id)
                && current_sha.as_deref() == Some(acc.sha256.as_str())
        };
        let recovered_in_history = self
            .accepted_recoveries
            .get(&self.history.origin())
            .is_some_and(matches)
            || self.lent_accepted_recovery.as_ref().is_some_and(matches);
        !recovered_in_history
    }

    pub(super) fn play_baseline_sha256(&self) -> Result<String, Value> {
        let stale = |why: &str| {
            engine_playtest::journey::issue(
                "journey_content",
                "scene",
                "the current saved project",
                why,
                "Save any drafts and reopen the matching scene before playing.",
            )
        };
        let rel = engine_scene::project_path::plain_rel(&self.relative)
            .ok_or_else(|| stale("invalid project path"))?;
        let path = engine_scene::project::default_scene_in(&self.root, &rel)
            .ok_or_else(|| stale("missing or outside project"))?;
        if !self.opened_unchanged() || path.canonicalize().ok().as_ref() != Some(&self.path) {
            return Err(stale("scene differs on disk"));
        }
        let text = read_scene(&path).map_err(|e| stale(&e.to_string()))?;
        match &self.disk {
            Disk::Baseline { bytes, .. }
                if !engine_scene::document::KnownMapFiles::same_map_bytes(
                    text.as_bytes(),
                    bytes.as_bytes(),
                ) =>
            {
                return Err(stale("scene differs on disk"));
            }
            Disk::Lent { known, .. } if !known.matches_bytes(&path, text.as_bytes()) => {
                return Err(stale("scene differs on disk"));
            }
            _ => {}
        }
        Ok(engine_core::digest::sha256_hex(text.as_bytes()))
    }

    fn transaction(&mut self, args: Value) -> ToolResult {
        let a: Transaction = arguments(args.clone())?;
        if !a.dry_run {
            self.require_writer()?;
            self.check_lease(false)?;
        }
        if let Some(key) = &a.idempotency_key {
            if key.is_empty() || key.len() > 128 {
                return Err(failure(
                    "invalid_key",
                    "Key must have 1..128 bytes",
                    "idempotency_key",
                    "Use a short unique key.",
                ));
            }
            if !a.dry_run
                && let Some(prior) = self.retries.iter().find(|entry| &entry.key == key)
            {
                return if prior.args == args {
                    Ok(prior.result.clone())
                } else {
                    Err(failure(
                        "key_reused",
                        "Key already used for different arguments",
                        "idempotency_key",
                        "Retry identical arguments or provide a new key.",
                    ))
                };
            }
        }
        // Before an edit's files or layers are looked at.
        let space = self.doc.space().map_err(|e| {
            failure(
                "invalid_scene",
                e,
                "scene",
                "Restore the scene's space from a known good copy.",
            )
        })?;
        if let Err((index, source)) = SceneEdit::check_spaces(&a.edits, space) {
            return Err(op_refused(index, &source));
        }
        for (i, edit) in a.edits.iter().enumerate() {
            let valid = match edit {
                SceneEdit::PlaceSprite { sprite, .. } => {
                    engine_sprite::project::validate_binding(&self.root, sprite)
                }
                SceneEdit::PlaceTilemap { position, tilemap } => {
                    engine_sprite::project::place_tilemap(&self.root, *position, tilemap.clone())
                        .map(|_| ())
                }
                // Relative to the scene's folder, it may climb to the project folder, not past
                // it: the check Studio's Set tileset makes.
                SceneEdit::SetTileset {
                    path: Some(path), ..
                } => {
                    engine_scene::project_path::resolve_rel(&self.scene_folder(), path).map(|_| ())
                }
                _ => Ok(()),
            };
            valid.map_err(|e| {
                if let SceneEdit::SetTileset { path, .. } = edit {
                    let mut error = failure(
                        "invalid_edit",
                        e,
                        &format!("edits[{i}].path"),
                        "Give the PNG's path relative to the scene's folder, inside the project.",
                    );
                    error["got"] = json!(path);
                    error
                } else {
                    failure(
                        "invalid_edit",
                        e,
                        &format!("edits[{i}]"),
                        "Check the saved source, sheet, clip or tilemap frame.",
                    )
                }
            })?;
        }
        // A layer the person locked in Studio refuses an agent's tile edits as it refuses the
        // person's own, previews included. Undo and redo never come here.
        if let Err(locked) =
            engine_scene::viewport::layers::refuse_locked(&self.doc, self.locked_layers, &a.edits)
        {
            return Err(layer_locked(&locked));
        }
        let transaction = SceneTransaction {
            expected_revision: decimal(&a.expected_revision, "expected_revision")?,
            label: &a.label,
            edits: &a.edits,
        };
        let folder = self.scene_folder();
        let checked = transaction.run_reviewed(
            &mut self.doc,
            &mut self.history,
            &self.registry,
            &self.prefabs,
            a.dry_run,
            |before, staged| {
                a.review.inspect(
                    before,
                    staged,
                    |candidate| {
                        crate::validate::scene_problems(
                            &self.root,
                            &folder,
                            candidate,
                            &self.registry,
                            &self.prefabs,
                            self.scripts.drafts(),
                            &mut self.import_checks,
                        )
                    },
                    // An existing timing receipt does not describe the staged scene.
                    |problems, args| {
                        crate::validate::inspect(
                            staged,
                            &self.registry,
                            &self.prefabs,
                            problems,
                            transaction.expected_revision,
                            args,
                            None,
                        )
                    },
                )
            },
        );
        use engine_scene::command_bus::{ReviewError, ReviewedBatch};
        let ReviewedBatch { changes, report } = match checked {
            Ok(reviewed) => Ok(reviewed),
            Err(ReviewError::Transaction(error)) => Err(error),
            Err(ReviewError::Rejected(mut issue)) => {
                issue["revision"] = json!(self.history.revision().to_string());
                issue["label"] = json!(a.label);
                return Err(issue);
            }
        }.map_err(|e| match e {
            TransactionError::Conflict {expected, actual} => {
                // A batch over the cap is refused for that too; its paths are not compared.
                let paths: Option<Vec<String>> = (a.edits.len()
                    <= usize::from(engine_scene::command_bus::MAX_BATCH_EDITS))
                .then(|| a.edits.iter().flat_map(SceneEdit::paths).collect());
                self.scene_conflict(expected, actual, paths.as_deref())
            }
            TransactionError::InvalidEdit {index, source: source @ SceneSdkError::NothingToChange(_)} => {
                let mut error = failure("nothing_to_change", &source, &format!("edits[{index}]"),
                    "Run scene_validate to see what remains, and drop this edit.");
                error["index"] = json!(index);
                error
            }
            TransactionError::InvalidEdit {index, source} => {
                let mut error = failure("invalid_edit", &source, &format!("edits[{index}]"),
                    "Inspect the layer, entity and its reflected field schema, then preview again.");
                error["index"] = json!(index);
                let i = usize::try_from(index).expect("bounded batch");
                if let SceneSdkError::Space(refused) = &source {
                    // A placed prefab made for the other space: the prefab file's own refusal.
                    error["path"] = json!(format!("edits[{i}].prefab"));
                    error["detail"] = json!({"code": refused.code, "path": refused.path});
                    error["expected"] = json!(refused.expected);
                    error["got"] = refused.got.clone();
                    error["hint"] = json!(refused.hint);
                } else if let Some((field, got, expected)) = a.edits.get(i).and_then(|e| tile_refusal(e, &source)) {
                    error["path"] = json!(format!("edits[{i}].{field}"));
                    error["got"] = got;
                    error["expected"] = json!(expected);
                    error["hint"] = json!("Read the map's layers with scene_summary and its autotiles terrain sets with scene_get, then preview again.");
                } else if let Some((field, got, expected)) = a.edits.get(i).and_then(|e| group_refusal(e, &source)) {
                    error["path"] = json!(format!("edits[{i}].{field}"));
                    error["got"] = got;
                    error["expected"] = json!(expected);
                    error["hint"] = json!("List the map's entities with scene_summary and read one with entity_get; list each entity once, then preview again.");
                    if let Some(refusal) = source.field_refusal() {
                        let got = error["got"].take();
                        field_invalid(&mut error, refusal, format!("edits[{i}].{field}"), got);
                        // Op-level: got is the entity ID the agent listed, so expected stays what
                        // that entity must be, not the field's schema. A delta is a value like
                        // any other, and keeps its schema and hint.
                        if refusal.field != "delta" {
                            error["expected"] = json!(expected);
                        }
                        if let Some(cause) = refusal.cause.as_deref() {
                            error["cause"] = stored_field(cause);
                        }
                    }
                } else if let Some((field, got)) = a.edits.get(i).and_then(|e| spawn_refusal(e, &source, &args["edits"][i])) {
                    let path = format!("edits[{i}].{field}");
                    if let Some(refusal) = source.field_refusal() {
                        // A rule between fields can refuse one the agent left out: its default,
                        // or its prefab's value.
                        let got = if got.is_null() { refusal.got.clone() } else { got };
                        field_invalid(&mut error, refusal, path, got);
                    } else if let Some(at) = source.field_location() {
                        error["path"] = json!(path);
                        error["got"] = got;
                        if let Some(spec) = self.registry.get(at.component).and_then(|c| c.effective_field(space, at.field)) {
                            error["expected"] = schema::field(spec.1);
                        }
                    }
                } else if let Some(SceneEdit::SetTileset {layer, path}) = a.edits.get(i)
                    && matches!(source, SceneSdkError::ValidationFailed {..} | SceneSdkError::UnknownLayer(_))
                {
                    // Pointed at the field the agent sent: the layer when there is none by that
                    // name or it takes no tileset, otherwise the path.
                    let on_layer = matches!(source, SceneSdkError::UnknownLayer(_)) || doc_layer_is_intgrid(&self.doc, layer);
                    error["path"] = json!(format!("edits[{i}].{}", if on_layer {"layer"} else {"path"}));
                    error["got"] = if on_layer { json!(layer) } else { json!(path) };
                    error["expected"] = json!(if on_layer {"the name of a visual tile layer of the map"} else {"a .png path, /-separated and relative to the scene's folder, or null to clear"});
                    error["hint"] = json!("Read the map's layers with scene_summary, then preview again.");
                } else if let Some(SceneEdit::SetRotation { component, field, .. }) = a.edits.get(i)
                    && match &source {
                        SceneSdkError::UnknownField { .. } => true,
                        SceneSdkError::ValidationFailed { .. } => self
                            .registry
                            .get(component)
                            .and_then(|c| c.effective_field(space, field))
                            .is_some_and(|(_, kind)| kind != engine_scene::FieldKind::Quat),
                        _ => false,
                    }
                {
                    error["path"] = json!(format!("edits[{i}].field"));
                    error["got"] = json!(field);
                    error["expected"] = json!("a rotation: a field whose schema has x-patina-quat");
                    error["hint"] = json!("Find the component's rotation field with schema_describe. A field of another kind is set with component.set.");
                } else if let Some(refusal) = source.field_refusal() {
                    // component.set and component.remove: the legacy path, with `[k]` for an
                    // axis, and the component alone when all of it is refused.
                    let mut path = format!("edits[{index}].{}", refusal.component);
                    if !refusal.field.is_empty() {
                        path.push_str(&format!(".{}", refusal.field));
                    }
                    if let Some(k) = refusal.index {
                        path.push_str(&format!("[{k}]"));
                    }
                    // A rule between fields can refuse another field than the one set.
                    let got = match a.edits.get(i) {
                        Some(SceneEdit::Set { field, .. })
                            if !refusal.field.is_empty() && *field != refusal.field =>
                        {
                            refusal.got.clone()
                        }
                        _ => at_axis(&args["edits"][i]["value"], refusal.index),
                    };
                    field_invalid(&mut error, refusal, path, got);
                } else if let SceneSdkError::ValidationFailed {component, field, ..} = source {
                    error["path"] = json!(format!("edits[{index}].{component}.{field}"));
                    let kind = self
                        .registry
                        .get(&component)
                        .and_then(|c| c.effective_field(space, &field))
                        .map(|(_, kind)| kind)
                        .or_else(|| {
                            let of_map = component == "scene.properties";
                            let mut fields = engine_scene::metadata::FIELDS.iter();
                            let spec = fields.find(|f| of_map && f.name == field)?;
                            Some(spec.kind)
                        });
                    if let Some(kind) = kind {
                        error["expected"] = schema::field(kind);
                    }
                    error["got"] = args["edits"][i]["value"].clone();
                }
                error
            }
            other => failure("invalid_transaction", other, "edits", "Use 1..256 edits and a short label."),
        })?;
        let revision = self.history.revision().to_string();
        // A batch with a destructive edit is destructive as a whole.
        let tier = if a.edits.iter().any(|e| e.tier() == Tier::Destructive) {
            Tier::Destructive
        } else {
            Tier::Write
        };
        if a.dry_run {
            let mut result =
                json!({"dry_run":true,"revision":revision,"tier":tier.as_str(),"changes":changes});
            if let Some(report) = report {
                result["review"] = report;
            }
            return Ok(result);
        }
        let created: Vec<&str> = changes.iter().filter_map(|c| c.entity.as_deref()).collect();
        // A batch whose every edit changed nothing records no entry.
        let entry = (!changes.is_empty())
            .then(|| self.history.next_undo_id())
            .flatten()
            .map(|id| id.to_string());
        let mut result = json!({"dry_run":false,"revision":revision,"tier":tier.as_str(),"entry":entry,
            "applied":u32::try_from(changes.len()).expect("bounded batch")});
        if let Some(report) = report {
            result["review"] = report;
        }
        if !created.is_empty() {
            result["created_entities"] = json!(created);
        }
        self.record("transaction_apply", &a.label, tier);
        if let Some(key) = a.idempotency_key {
            if self.retries.len() == RETRY_LIMIT {
                self.retries.pop_front();
            }
            self.retries.push_back(Retry {
                key,
                args,
                result: result.clone(),
            });
        }
        Ok(result)
    }
    /// Studio's Recover Crash Autosave: the open map's recovery copy, read again now with the
    /// read Studio's recovery uses (`engine_scene::document::recover_map`), installed as one
    /// undoable entry (`RecoverMapCommand`). The copy is the one beside the map as opened, as in
    /// `session_info`. A refusal is recovering's own words and changes nothing; the copy and the
    /// map file are never written.
    fn recover(&mut self, args: Value) -> ToolResult {
        let a: Recover = arguments(args)?;
        if !a.dry_run {
            self.require_writer()?;
            self.check_lease(false)?;
        }
        self.require_revision(&a.expected_revision)?;
        let copy = engine_scene::document::autosave_path_for(&self.relative)
            .to_string_lossy()
            .replace('\\', "/");
        let refused = |reason: String| {
            let mut v = failure(
                "recovery_refused",
                reason,
                "scene",
                "Read session_info's recovery; replace or remove the copy on disk, then try again.",
            );
            v["copy"] = json!(copy);
            v
        };
        if !self.opened_unchanged() {
            return Err(refused(CHANGED_ON_DISK.to_owned()));
        }
        let (recovered, sha256) = self
            .doc
            .space()
            .and_then(|space| engine_scene::document::recover_map_with_digest(&self.opened, space))
            .map_err(|e| match &e {
                SceneSdkError::Space(space) => {
                    let mut v = space_refused(space);
                    v["copy"] = json!(copy);
                    v
                }
                _ => refused(e.to_string()),
            })?;
        if a.dry_run {
            return Ok(
                json!({"dry_run":true,"revision":self.history.revision().to_string(),"copy":copy}),
            );
        }
        self.history
            .execute(
                &mut self.doc,
                &self.registry,
                &self.prefabs,
                engine_scene::RecoverMapCommand::new(recovered),
            )
            .map_err(scene_error)?;
        if let Some(entry_id) = self.history.next_undo_id() {
            let origin = self.history.origin();
            self.accepted_recoveries.insert(
                origin,
                AcceptedRecovery {
                    origin,
                    save_count: self.history.save_count(),
                    entry_id,
                    sha256,
                },
            );
        }
        self.record(
            "scene_recover",
            engine_scene::RecoverMapCommand::LABEL,
            Tier::Write,
        );
        Ok(
            json!({"dry_run":false,"revision":self.history.revision().to_string(),"dirty":self.history.is_dirty(),"copy":copy}),
        )
    }
    fn save(&mut self) -> ToolResult {
        let disk_error = |e: std::io::Error| {
            failure(
                "save_failed",
                e,
                "scene",
                "Check the launched scene path and filesystem permissions.",
            )
        };
        let changed = match &self.disk {
            Disk::Baseline { bytes, .. } => read_scene(&self.path).map_err(disk_error)? != *bytes,
            // The lender's tracker judges it when saving (below).
            Disk::Lent { .. } => false,
        };
        if self
            .root
            .join(&self.relative)
            .canonicalize()
            .map_err(disk_error)?
            != self.path
            || !self.opened_unchanged()
            || changed
        {
            return Err(failure(
                "external_change",
                CHANGED_ON_DISK,
                "scene",
                "Reopen the externally edited scene before reapplying your edits.",
            ));
        }
        // Both hosts limit the exact bytes for the destination version.
        match &mut self.disk {
            Disk::Baseline { bytes, .. } => {
                let text = self.doc.to_json_for_save(bytes).map_err(scene_error)?;
                engine_scene::document::check_map_save_size(&text, MAX_SCENE_BYTES)
                    .map_err(scene_error)?;
                engine_scene::document::write_replacement(&self.path, |f| {
                    f.write_all(text.as_bytes())
                })
                .map_err(disk_error)?;
                // Studio's save clears the map's recovery copy once the map is written; so does
                // this, beside the map as opened, as Studio's does (a link's own copy, never its
                // target's).
                engine_scene::document::clear_map_recovery(&self.opened);
                *bytes = text;
            }
            // Saved as the lender saves it, through its tracker, so the lender's next save
            // knows this one: written over the map as opened and its recovery copy cleared. A
            // map someone else saved since is refused, and when writable the edits go to its
            // recovery copy.
            Disk::Lent { known, saved, .. } => {
                known
                    .save_with_limit_reporting_recovery(&self.doc, &self.opened, MAX_SCENE_BYTES)
                    .map_err(|(e, recovery)| {
                        if matches!(
                            e,
                            SceneSdkError::UpgradeRequired { .. }
                                | SceneSdkError::MapSaveTooLarge { .. }
                                | SceneSdkError::Space(_)
                                | SceneSdkError::FieldInvalid(_)
                        ) {
                            return scene_error(e);
                        }
                        let words = e.to_string();
                        if words.contains(engine_scene::document::MAP_CHANGED_ON_DISK) {
                            let hint = if recovery.is_some() {
                                "Someone else saved the map since; the edits are kept in Studio and in its recovery copy. Ask the person in Studio to save them under another name."
                            } else {
                                "Someone else saved the map since; the edits are kept in Studio, but its recovery copy could not be written. Check the map's folder is writable and has space, and ask the person in Studio to save them under another name."
                            };
                            failure("external_change", words, "scene", hint)
                        } else {
                            let hint = if recovery.is_some() {
                                "Check the map and its folder can be read and written and have space; the edits are kept in Studio and in its recovery copy."
                            } else {
                                "Check the map's folder is writable and has space; the edits are kept in Studio."
                            };
                            failure("save_failed", words, "scene", hint)
                        }
                    })?;
                *saved = true;
            }
        }
        self.history.mark_saved();
        self.accepted_recoveries.remove(&self.history.origin());
        self.record("scene_save", "Save scene", Tier::Write);
        Ok(json!({"revision":self.history.revision().to_string(),"dirty":false}))
    }
}

#[cfg(test)]
mod space_error_tests {
    use super::*;

    /// No edit can change a held map's space, so a client cannot reach these save refusals. If
    /// one is ever raised it stays structured.
    #[test]
    fn a_save_that_would_change_or_misread_the_space_is_a_structured_error() {
        let flat = SceneDocument::new_template("Flat", 32)
            .to_json_pretty()
            .unwrap();
        let changed = scene_error(
            SceneDocument::new_3d("Sky")
                .to_json_for_save(&flat)
                .unwrap_err(),
        );
        assert_eq!(changed["code"], "scene_field_invalid", "{changed}");
        assert_eq!(changed["path"], "scene.properties.space");
        assert_eq!(changed["detail"]["code"], "scene_space_immutable");
        assert_eq!(changed["got"], "3d");

        let mut bad: Value = serde_json::from_str(&flat).unwrap();
        bad["properties"] = json!({"space": "4d"});
        let invalid = scene_error(SceneDocument::from_json(&bad.to_string()).unwrap_err());
        assert_eq!(invalid["code"], "scene_space_invalid", "{invalid}");
        assert_eq!(invalid["path"], "/properties/space");
        assert_eq!(invalid["got"], "4d");
    }
}
