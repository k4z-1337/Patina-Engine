use engine_scene::{
    ComponentDescriptor, FieldKind, FieldSpec,
    command_bus::MAX_BATCH_EDITS,
    document::Space,
    registry::{EditPolicy, Spaces},
};
use serde_json::{Value, json};

/// An object schema. An empty `required` is left out, as JSON Schema reads it the same.
fn object(properties: Value, required: &[&str]) -> Value {
    let mut schema = object_fields(properties, required);
    schema["type"] = json!("object");
    schema
}

/// For an object with several `oneOf` cases, put the common `type` on the
/// containing schema once. Each case still requires its own fields and rejects extras.
fn object_fields(properties: Value, required: &[&str]) -> Value {
    let mut schema = json!({"properties":properties,"additionalProperties":false});
    if !required.is_empty() {
        schema["required"] = json!(required);
    }
    schema
}
fn integer() -> Value {
    json!({"type":"integer","minimum":i32::MIN,"maximum":i32::MAX})
}
pub(crate) fn decimal() -> Value {
    json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"})
}
pub(crate) fn nav_request() -> Value {
    object(
        json!({"from":pair(),"to":pair(),"max_expansions":{"type":"integer","minimum":1,"maximum":crate::navigation::MAX_EXPANSIONS}}),
        &["from", "to"],
    )
}
fn pair() -> Value {
    array(integer(), 2)
}
fn array(items: Value, len: u32) -> Value {
    json!({"type":"array","items":items,"minItems":len,"maxItems":len})
}
fn string() -> Value {
    json!({"type":"string"})
}
fn bounded<T: serde::Serialize>(kind: &str, lo: Option<T>, hi: Option<T>) -> Value {
    let mut schema = json!({"type":kind});
    if let Some(v) = lo {
        schema["minimum"] = json!(v)
    }
    if let Some(v) = hi {
        schema["maximum"] = json!(v)
    }
    schema
}
pub fn field(kind: FieldKind) -> Value {
    match kind {
        FieldKind::Float { min, max } => bounded("number", min, max),
        FieldKind::Int { min, max } => bounded("integer", min, max),
        FieldKind::IntOneOf(values) => json!({"type":"integer","enum":values}),
        FieldKind::Bool => json!({"type":"boolean"}),
        FieldKind::Vec2 => array(json!({"type":"number"}), 2),
        // The bounds apply to every axis, so they sit on `items`.
        FieldKind::BoundedVec2 { min, max } => array(bounded("number", min, max), 2),
        FieldKind::Vec3 { min, max } => array(bounded("number", min, max), 3),
        FieldKind::Quat => {
            let mut schema = array(json!({"type":"number"}), 4);
            schema["x-patina-quat"] = json!({"order":"xyzw",
                "squared_norm_tolerance":engine_scene::rotation::QUAT_UNIT_TOLERANCE});
            schema
        }
        FieldKind::UnitVec3 => {
            let mut schema = array(json!({"type":"number"}), 3);
            schema["x-patina-unit-vector"] =
                json!({"squared_norm_tolerance":engine_scene::registry::UNIT_VEC3_TOLERANCE});
            schema
        }
        FieldKind::IVec2 => array(json!({"type":"integer"}), 2),
        FieldKind::Color => array(json!({"type":"number","minimum":0,"maximum":1}), 4),
        FieldKind::Enum(values) => json!({"type":"string","enum":values}),
        FieldKind::String | FieldKind::Text => string(),
        FieldKind::Asset { kind } => json!({"type":"string","x-patina-asset":kind}),
        FieldKind::Json => json!({}),
        FieldKind::ValidatedJson(spec) => (spec.schema)(),
    }
}
/// The angles Studio shows for each stored rotation of `components`, of a document in `space`:
/// `[yaw, pitch, roll]` in degrees by component and field, or `None` when none holds one. They are computed for the
/// reader and not stored ([`engine_scene::rotation::euler_yxz_deg_from_quat`]).
pub(crate) fn rotations(
    registry: &engine_scene::ComponentRegistry,
    space: Space,
    components: &std::collections::BTreeMap<String, Value>,
) -> Option<Value> {
    let mut out = serde_json::Map::new();
    for (id, stored) in components {
        let Some(desc) = registry.get(id) else {
            continue;
        };
        let angles: serde_json::Map<String, Value> = desc
            .fields
            .iter()
            .filter(|f| {
                desc.effective_field(space, f.name)
                    .is_some_and(|(_, kind)| kind == FieldKind::Quat)
            })
            .filter_map(|f| {
                let q = serde_json::from_value(stored.get(f.name)?.clone()).ok()?;
                let angles = engine_scene::rotation::euler_yxz_deg_from_quat(q, None).ok()?;
                Some((f.name.to_owned(), json!(angles)))
            })
            .collect();
        if !angles.is_empty() {
            out.insert(id.clone(), Value::Object(angles));
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

/// `schema` marked creation-only: `readOnly` and `x-patina-creation-only`, so an agent knows
/// no edit may set or remove the value ([`EditPolicy::CreationOnly`]).
#[must_use]
pub fn creation_only(mut schema: Value) -> Value {
    schema["readOnly"] = json!(true);
    schema["x-patina-creation-only"] = json!(true);
    schema
}

/// The published schema of a scene property or component field: its kind's schema ([`field`]), marked
/// [`creation_only`] when its edit policy is, which the shared command bus enforces. An
/// editable field's schema is exactly its kind's.
#[must_use]
pub fn spec(f: &FieldSpec) -> Value {
    match f.edit {
        EditPolicy::Editable => field(f.kind),
        EditPolicy::CreationOnly(_) => creation_only(field(f.kind)),
    }
}

/// Adds `space` (`2d` or `3d`) to `out`, a published component or field used in only one
/// space. One used in both has no such key.
pub fn mark_space(out: &mut Value, spaces: Spaces) {
    if spaces != Spaces::Any {
        out["space"] = json!(spaces);
    }
}

/// Adds where `component`'s field `name` is used to `out`, its published form: `space`
/// ([`mark_space`]), and `schema_3d` when its schema in a 3D document is another one.
pub fn mark_field_spaces(out: &mut Value, component: &ComponentDescriptor, name: &str) {
    mark_space(out, component.spaces_of(name));
    if component.kinds_3d.iter().any(|(listed, _)| *listed == name)
        && let Some((f, kind)) = component.effective_field(Space::ThreeD, name)
    {
        out["schema_3d"] = field_spec(component, &FieldSpec { kind, ..*f });
    }
}

/// [`spec`], marked [`creation_only`] when all of `component` is.
fn field_spec(component: &ComponentDescriptor, f: &FieldSpec) -> Value {
    match component.edit {
        EditPolicy::Editable => spec(f),
        EditPolicy::CreationOnly(_) => creation_only(field(f.kind)),
    }
}

/// A component's published schema. A creation-only field is marked as [`spec`] marks it; a
/// creation-only component is marked itself, with all its fields. A component or field used in
/// only one space has `space`, and a field whose kind differs in a 3D document has `schema_3d`.
pub fn describe(descriptor: &ComponentDescriptor) -> Value {
    let fields: Vec<_> = descriptor
        .fields
        .iter()
        .map(|f| {
            let mut out = json!({
                "key": f.name, "label": f.label, "description": f.tooltip,
                "category": f.category, "default": (f.default_value)(),
                "schema": field_spec(descriptor, f),
            });
            mark_field_spaces(&mut out, descriptor, f.name);
            out
        })
        .collect();
    let mut out = json!({"component":descriptor.stable_id,"label":descriptor.display_name,"category":descriptor.category,"fields":fields});
    mark_space(&mut out, descriptor.spaces);
    match descriptor.edit {
        EditPolicy::Editable => out,
        EditPolicy::CreationOnly(_) => creation_only(out),
    }
}

/// This list drives both discovery and permission checks; the request handler checks write scope
/// again for mixed read/write tools such as a previewed transaction.
#[derive(Clone, Copy)]
pub enum Access {
    Read,
    Write,
    PreviewOrWrite,
    /// Always discoverable. A call can read, edit a document or run a preview.
    ReadWriteExecute,
    Execute,
}
pub struct Tool {
    pub name: &'static str,
    pub description: &'static str,
    pub access: Access,
    pub input: Value,
}
/// The destructive commands ([`engine_scene::tier::DESTRUCTIVE_COMMANDS`]) tool `name` can run.
/// A tool with any is advertised with `destructiveHint`, and each call reports its own tier.
#[must_use]
pub fn destructive_commands(name: &str) -> &'static [&'static str] {
    match name {
        "debug_pins" => &["debug_pin.trash"],
        "transaction_apply" => &["entity.delete"],
        "project_file_edit" => &["file.trash"],
        "project_upgrade" => &["project.upgrade.apply", "project.upgrade.restore"],
        "session_lease" => &["session.lease.break"],
        "sound_loop" => &["sound_loop.discard"],
        _ => &[],
    }
}

/// Output fields a tool's input schema cannot show, for `docs_search`: what they mean, without
/// growing `tools/list`. `(tool, field, description)`.
pub const OUTPUT_DOCS: &[(&str, &str, &str)] = &[
    (
        "project_file_edit",
        "path",
        "New Scene, sample and LDtk import report the destination path, command ID and companion scripts. The active scene and its revision stay unchanged.",
    ),
    (
        "project_file_edit",
        "scripts",
        "Preview and apply list every companion in scripts. Undo owns created_scripts and keeps reused_scripts. Undo and rollback try to remove only empty folders created by this action. If project.references.map_unreadable or project.references.map_unparseable blocks Undo, repair or restore the scene in map and retry Undo.",
    ),
    (
        "project_file_edit",
        "prefab_id",
        "What create returns for a prefab, a path ending in .prefab.json: path, prefab_id (the file's name without the ending) and space. The new prefab has a name and a transform. Open it with prefab_read and add components with prefab_edit; place it with entity.spawn's prefab in a map of its space.",
    ),
    (
        "project_files",
        "behavior_templates",
        "The behaviors that come with Patina, as Studio's Built-in behaviors page lists them: id, label and summary. Pass an id as project_file_edit create's template to start a script from it. Entries under libraries/ (kind script) are the project's libraries; the libraries/built_in entry (installed_library) is this list and has no file.",
    ),
    (
        "project_files",
        "map_creation",
        "Input schemas and template names for new_scene, sample and import_ldtk. Add dry_run and expected_revision to the selected command.",
    ),
    (
        "project_file_edit",
        "scene",
        "document.open returns the target scene, changed, dry_run, dirty and decimal revision. Preview keeps the current revision. For a different map, would_reset (preview) or reset (switch) lists debugger, playtest and AI state cleared on switch. A committed open reports the history origin as a decimal string. After a switch read session_info for recovery, lease and the new revision. Reopening the same map changes nothing.",
    ),
    (
        "net_preset",
        "pair_status",
        "The two-player preview is shared with Studio when it hosts the map. Read revision (decimal string), running, tick, axes, views (positions in 1/64 pixels by observer, avatar and x/y), digest, can_undo, can_redo and a recent actor audit. The schema describes one command. The preview has its own history and leaves the map unchanged.",
    ),
    (
        "script_read",
        "draft",
        "The draft the session holds (Studio's own while it hosts the map), which script_edit changes: revision (decimal), saved (no unsaved edits), new_file (never saved), bytes, sha256, text (the draft's text when it differs from the file's, else null), undo and redo (step counts), diagnostics, cards (event groups, each card with its spans) and cards_stale (the text does not parse; cards are from before). script_edit returns the same fields with path, changed and dry_run.",
    ),
    (
        "script_read",
        "triggers",
        "Every registered trigger, by id, as Studio's Add event trigger menu lists them: alias, label, help, params (names, in order) and handled (the script has a handler for it already, so add_event refuses it).",
    ),
    (
        "script_read",
        "file_problem",
        "When the session holds a draft whose file cannot be opened now: the refusal opening it gives (code, message, hint). text, bytes and sha256 are then null.",
    ),
    (
        "script_edit",
        "saved_as",
        "For op save: written (the file now holds the draft), kept (a clean draft over a file that is no longer text; nothing written) or kept_newer (a clean draft over a newer file; nothing written, reload holds it).",
    ),
    (
        "session_info",
        "events",
        "Read session_info with no arguments for a snapshot and starting cursor. Poll with epoch=events.epoch and since=events.cursor (decimal) together. Up to 16 committed edit, undo, redo and document.open entries follow in cursor order. Polling never consumes them. If gap is truncated, epoch_changed or ahead, refresh map state and use the new snapshot cursor. Events live only in memory for this session.",
    ),
    (
        "viewport",
        "display.studio.first_steps",
        "The First steps checklist (first-steps, E1) Studio shows the person, as they see it: version 1, completed of total 7, tiles_painted of paint_goal 5, and steps in order, each with id (open, paint, place, edit, undo, save or play), label (Studio's text), done and mcp (how to take the step over MCP). Also reported at display.first_steps whenever Studio hosts the session, including before the first frame or while the shared map is parked in another tab (where display.studio is null). In a standalone patina-mcp session, display is null because there is no Studio window. One checklist counts both doors: it reads the shared map histories, so your transaction_apply paints, spawns, moves and component.set edits, undo, redo, scene_save, a Studio Play stop, a passing authored playtest_bot_run journey or replay, and a debug_session stop advance the same steps as the person's own. A cell counts when an edit leaves it holding a tile, not erased. Steps stay done. Set the first_steps control true to open the checklist card for the person, false to close it.",
    ),
    (
        "debug_pins",
        "pins_revision",
        "The revision (decimal string) of the pin history this session shares: Studio's own when Studio hosts it, else this session's. It moves once for every pin change by either door: create, edit, trash, restore, undo, redo. Send it as expected_pins_revision; a stale one refuses revision_conflict. It equals display.studio.play.pins_revision.",
    ),
    (
        "debug_pins",
        "trashed",
        "Whether the pin is in its session's Trash (comments-trash) rather than live. list's trashed (with include_trashed) lists pins in Trash; restore or undo brings one back with the same ID and bytes.",
    ),
    (
        "viewport",
        "display.studio.play.recording",
        "Studio Play's recording, as the Comments dock shows it: tick (decimal string, the paused tick a debug_pins studio_play pin keeps; send it as expected_tick), session_id (the debug session folder the pin joins), replay (a pin now would carry the journal) and replay_unavailable (why not, or null). Null outside Play or before Play's first Studio frame or agent play step. display.studio.play also reports comment_paused (F9 pause) and game_menu_open (scene game menu open), and display.studio.play.pins_revision (decimal string) is the revision of the one pin history Studio shares with the agents it hosts; it moves on every pin change by either door: create, edit, trash, restore, undo, redo.",
    ),
    (
        "viewport",
        "play",
        "Result of viewport {\"play\": {...}} live Studio Play stepping: mutated, dry_run, tier (\"execute\"), actor, playing, comment_paused, tick_before, tick_after and script_tick (decimal strings), ticks_requested, ticks_advanced, movement ([x, y]), interact, interacted (decimal entity ID or null), dialogue and active_interaction ({speaker, text} or null), player_xy, state_digest (canonical Play SHA-256 matching game_frame state:true) and recording (PlayRecorder journal status so debug_pins source:\"studio_play\" still replays). A 3D map steps at 60 Hz, 2D at 20 Hz. On a 3D map script_tick, interacted, dialogue, active_interaction, player_xy and recording are null, a movement other than [0, 0] or interact true is refused space_unsupported, and state_digest is the world3d/1 digest debug_session gives at the same tick. When a tick fails, play_step_failed gives ticks_advanced, tick_before and tick_after, and Play is paused at its last good tick.",
    ),
    (
        "viewport",
        "warnings",
        "On a 3D map, when viewport.studio playing is previewed or committed: what the map lacks but plays without, each with code, path, message and hint. no_active_light means the scene is drawn without direct light. An empty array means nothing is missing. What Play cannot do without is refused with its own code instead, the same from viewport, game_frame and debug_session: no_active_camera, a .glb code naming entity and asset, a limit, or a component that cannot start, with entity and a path under scene/entities/<id>. At components/<component>/<field> these are scene_field_invalid (with component, field, axis and detail as transaction_apply gives them; no field when detail space_unsupported refuses the whole component), motion_out_of_range (at delta_m), scene_component_invalid and unknown_field; at components/<component>, missing_transform (engine.linear_motion3d without engine.transform) and unknown_component; at prefab, unknown_prefab and prefab_space_mismatch.",
    ),
    (
        "viewport",
        "layers",
        "Each tile layer in scene order (Studio's Layers panel draws it reversed): index, name, hidden (its eye is closed in Studio's Edit view), locked (tile edits to it are refused layer_locked) and addressable (index below max_view_layers, 256, so hidden_layers and locked_layers can name it; past it the flags are null). A later layer sharing an earlier one's name has same_as, that layer's index, shows its flags and is not addressable (duplicate_view_layer). The Collision layer has eye \"collision\": its hidden is controls.collision false. A preview shows the proposed flags. A parked map shows its real flags while studio_controls is null. Standalone sessions show null flags.",
    ),
    (
        "session_info",
        "space",
        "The space of the open map, 2d or 3d, chosen when it was created and never changed by an edit. scene_summary returns it too. prefab_read and prefab_edit return the open prefab's. An entry in project_files has space 3d for a 3D prefab and null for anything else.",
    ),
    (
        "session_info",
        "unavailable",
        "What cannot be done with the open map because it is 3D, or null for a 2D map. code (scene_space_unsupported), message, path, expected, got and hint say why. tools lists the tools that need a 2D map. Each is refused with that code. calls lists the parts refused of tools that otherwise work on a 3D map: edits, view settings and Play or debugger input that only a 2D map has with space_unsupported (in detail.code for transaction_apply), debug_session hz with invalid_arguments, and the rest, such as viewport pick, with scene_space_unsupported.",
    ),
    (
        "session_info",
        "hosted_by",
        "\"studio\" when Studio hosts the map and lends it to agents between frames; null otherwise.",
    ),
    (
        "session_info",
        "gesture_notices",
        "The latest 16 times your change stopped the person's gesture in Studio, oldest first. Your change was kept. Each notice gives id (increasing decimal string for this connection), path (empty for the whole map), what changed and message. Reading keeps them. Only named agents see them and they disappear on disconnect. An empty array means none, including in a standalone session.",
    ),
    (
        "session_info",
        "host_activity",
        "Studio sharing status even before the first frame or with the shared map in another tab. agents lists connected names in connection order. calls_served counts completed tools/call replies including refusals before this call. uptime_ms measures time since sharing began. Both counters are decimal strings. Null outside Studio.",
    ),
    (
        "session_info",
        "host_gpu",
        "When Studio hosts: the GPU its window draws with, as backend (\"vulkan\", \"metal\", \"dx12\" or \"gl\", the fallback) and adapter (the driver's name). Null otherwise, including in a standalone session.",
    ),
    (
        "session_info",
        "session",
        "Who shares the map now: host (\"studio\" or \"patina-mcp\") and actors, each with actor, kind (\"person\" or \"agent\"), write and execute. When Studio hosts, the person (\"studio\") comes first; patina-mcp itself is never listed. Then each connected agent, in the order it connected. Null outside a shared session. See session_info.lease for the map lease.",
    ),
    (
        "session_info",
        "lease",
        "Null when the map is unleased or unshared. Otherwise path is the project-relative map path, holder is the actor, lease_id is a decimal string, mine identifies ownership by this connection and expires_in_ms is the remaining lifetime. Use session_lease to acquire, release or break it.",
    ),
    (
        "transaction_apply",
        "conflict_path",
        "On revision_conflict: where the refused edits first meet a change made since expected_revision, oldest change first, as the narrower path in history spelling (/entities/<id>/components/<component>/<field>, /tile_layers/<layer>/cells/<x>,<y>). Null when they overlap none; null with conflict_path_complete false when that is not certain (a change since can no longer be read, or the batch is over the edit cap). Computed for transaction_apply only: undo, redo, scene_save, scene_recover and scene_export send null. Diagnostic only: any change since expected_revision still refuses.",
    ),
    (
        "transaction_apply",
        "by",
        "On revision_conflict: the newest change since expected_revision: its actor, entry and change (edit, undo or redo).",
    ),
    (
        "entity_get",
        "euler_yxz_deg",
        "The angles Studio shows for each stored rotation (a field whose schema has x-patina-quat), by component and field: [yaw, pitch, roll] in degrees, yaw about +Y, then pitch about the turned +X, then roll about the turned +Z, right-handed and Y-up. pitch is in [-90, 90], yaw and roll in (-180, 180]. At pitch 90 or -90 roll is 0 and yaw carries the whole turn. Computed, not stored: the component keeps [x, y, z, w]. Absent when the entity stores no valid rotation. prefab_read and prefab_edit return the same for the prefab's definition. Write angles with component.set_euler_yxz_deg, or prefab_edit's field_euler_yxz_deg.",
    ),
    (
        "docs_search",
        "field_kind",
        "A schema match for a built-in field kind (float, float_bounded, int, int_one_of, bool, vec2, vec2_bounded, vec3, vec3_unit, quat, ivec2, color, string, text, enum, asset, json): description, schema (the JSON schema a field of that kind uses; the enum values and asset family shown are placeholders) and schema_version, the vocabulary version hashed into build.",
    ),
    (
        "docs_search",
        "edit_policy",
        "A schema match for a built-in edit policy (creation_only): description, schema (the keywords the policy adds to a field's schema, and to a creation-only component in schema_describe: readOnly and x-patina-creation-only) and schema_version, the vocabulary version hashed into build.",
    ),
    (
        "docs_search",
        "used_in",
        "A schema match for a coordinate space, 2d or 3d: description, schema (the space key schema_describe, scene_properties and docs_search add to a component or field used only in documents of that space) and schema_version, the vocabulary version hashed into build.",
    ),
    (
        "transaction_apply",
        "expected.space",
        "On invalid_edit with detail.code space_unsupported: the component, or the field, is used only in documents of that space (2d or 3d), and this document is in another. No value is accepted, so expected is {space} instead of the field's schema and alternatives is empty. For a whole component path is edits[i].<component>, or edits[i].components.<component> for entity.spawn, and field is absent. component.remove always clears a stored one, with its whole component.",
    ),
    (
        "transaction_apply",
        "position",
        "entity.spawn's position and entities.move's delta take [x, y] in pixels in a 2D map and [x, y, z] in metres, Y up, in a 3D one. session_info's space says which the open map is. A wrong count is refused with detail.code position_arity at edits[i].position or edits[i].delta, and expected gives the schema for this map. In a 3D map leave xy and z out of the engine.transform given to entity.spawn (duplicate_position). A 3D map also refuses the edits only a 2D one has (tile.paint, tile.fill, terrain.paint, sprite.place, tilemap.place, layer.tileset.set) at edits[i].op, with detail.code space_unsupported. A prefab goes only in a map of its own space: at edits[i].prefab, detail.code is prefab_space_unsupported for a 3D prefab in a 2D map and prefab_space_mismatch for a 2D prefab in a 3D one.",
    ),
    (
        "transaction_apply",
        "expected.readOnly",
        "On invalid_edit with detail.code scene_space_immutable: the edit sets or removes the scene property space, which is chosen when the scene is created and never changed by an edit (creation-only). Every set or remove is refused, including one that changes nothing. path is edits[i].scene.properties.space, got the value sent (null for a remove), and expected the field's schema with readOnly true and x-patina-creation-only true. Nothing changed. To work in another space, create a new scene. On field_creation_only, the edit sets a component field that is chosen when the entity is created, or removes a component that stores one: path is edits[i].<component>.<field>. On component_creation_only or overlay_role_immutable, the whole component is chosen then, so component.set and component.remove are refused; for a remove path is edits[i].<component> and field is absent. Choose these values in entity.spawn's components; entity.delete is allowed. Only a stored value that is itself invalid may be repaired with component.set. alternatives is empty.",
    ),
    (
        "transaction_apply",
        "detail",
        "On invalid_edit from a field's typed check: detail.code is out_of_range (min, max: inclusive, on every axis), f32_overflow (the number's nearest f32 is infinite: magnitude 2^128 - 2^103 or more), non_finite (a computed result, such as an entities.move position, is not a finite f32), quat_not_unit (squared_norm, tolerance, after_f32: the [x, y, z, w] squared norm x²+y²+z²+w², summed in f64 in that order, must be within tolerance of 1 as sent and once rounded to f32; after_f32 is true when only the rounded value failed; never normalized), vec3_not_unit (the same parameters, for a direction's x²+y²+z²), not_one_of (allowed: the integers the field takes), field_order_violation (other: the earlier field this one must stay above, such as near for a 3D camera's far; at_least: the smallest value it allows; after_f32), required_in_mode (mode_field and mode: the field, and its value, that need this one filled in), color_alpha_not_opaque (the colour's fourth number must be 1), asset_extension (expected: the ending the path must have), position_arity (space, the map's, and count, how many numbers a position or delta takes there), duplicate_position (entity.spawn in a 3D map gave engine.transform an xy or z beside position), space_unsupported (space, the document's, and supported, the one it is used in; see expected.space) or scene_space_immutable, field_creation_only, component_creation_only or overlay_role_immutable (no parameters; see expected.readOnly). component, field and axis (the array item) name the value. path is edits[i].<component>.<field>[k] for component.set, edits[i].components.<component>.<field>[k] for entity.spawn, and edits[i].entities[j] (axis k) for entities.move. A rule between two fields (field_order_violation, required_in_mode) is checked once the whole batch is applied, so one batch may change both; path and field name the field at fault, which may not be the one the edit set, and got is then its value, a default included. expected is the field's schema object and got the JSON sent at path. Nothing changed. For an entity entities.move lists, got is its ID and expected the string it must meet; when the entity's own stored data is refused (f32_overflow on a stored position, say), cause names that stored field: component, field, axis, got (the stored JSON) and expected (its schema).",
    ),
    (
        "scene_export",
        "refusal",
        "On an issue a field's typed check caused: an object with component, field, axis (the array item, when a vector), detail (code out_of_range, f32_overflow, non_finite, quat_not_unit, vec3_not_unit, not_one_of, field_order_violation, required_in_mode, color_alpha_not_opaque, asset_extension or space_unsupported, with its parameters, as transaction_apply's detail; field is empty when space_unsupported refuses the whole component), got (the JSON refused) and hint. Absent otherwise. code, path, entity, expected, got and message keep their meaning.",
    ),
    (
        "debug_session",
        "refusal",
        "On debug_session_error from start when Play refuses a scene value for a typed reason: the same object as scene_export's refusal, with entity, the decimal ID validation names for it (a prefab instance included). Fix the value with component.set or prefab_edit, or for space_unsupported remove the component, then start again. A 3D map is refused as viewport's warnings entry says, with the code at the top level.",
    ),
    (
        "debug_session",
        "replay_unavailable",
        "From step, step_until and hit on a 2D map: null while the session's ticks are kept in its replay journal, else why they no longer are (the session was scrubbed before it stepped, or the journal could not be written). A pin then holds a screenshot only.",
    ),
    (
        "debug_session",
        "warnings",
        "From start and inspect on a 3D map: what the map lacks but plays without, as viewport's warnings.",
    ),
    (
        "prefab_edit",
        "expected",
        "On prefab_field_invalid with detail (codes as transaction_apply's detail): an object, the field's schema, with component, field, axis and path value[k] for a field edit or /components/<component>/<field>/<k> for a save, unset_field or remove_component; got is the JSON at path, or null for unset_field, add_component and remove_component. For a creation-only field or component (detail.code field_creation_only, component_creation_only or overlay_role_immutable) expected has readOnly and x-patina-creation-only true; when add_component or remove_component is refused for the whole component, path is /components/<component> and field is absent. For detail.code space_unsupported expected is {space}, the space it is used in; when the whole component is refused, field is absent and path is value for a field edit or /components/<component> for add_component or a save, and remove_component clears it. Without detail: a string. actual stays the refused value as a string.",
    ),
    (
        "glb_inspect",
        "scene_bounds",
        "World-space metre AABB (min_m, max_m, center_m, size_m) across all mesh nodes reachable from scene_roots, or null when no active scene mesh instances exist (refused with gltf_invalid_bounds if world-transformed bounds or size extents overflow finite f32); each entry in meshes also reports its own bounds and bounding_sphere (center_m, radius_m), matching Studio's .glb Inspector. When the full MCP tool reply envelope (structuredContent plus content text) exceeds 1 MiB, glb_inspect sets truncated: true, packs as many entries as fit in section order, and returns sections.<name>.next_offset (fixed-width u32 or null); call glb_inspect with section (meshes, materials, images, nodes, or diagnostics) and offset to page through the remaining entries (returned, total, next_offset) with totals and scene_bounds on every page.",
    ),
    (
        "viewport",
        "pose_3d",
        "camera_3d at the top level of viewport reports the shared undoable 3D editor camera state (focus_m, yaw_rad, pitch_rad, distance_m), edited via viewport.set_camera_3d (with optional frame_selection: true) and undone with viewport.undo; in display.studio.viewport, view_3d reports the explicit 3D viewport control flag, view_3d_active reports whether Studio's 3D gizmo viewport is active, and pose_3d reports position_m, rotation_xyzw, focus_m, yaw_rad, pitch_rad and distance_m; display.studio.selection.gizmo_space reports local or world.",
    ),
    (
        "viewport",
        "renderer_3d",
        "renderer_3d at the top level of viewport reports the shared undoable 3D renderer controls (resolution pixel_art|native, scale_factor 0.25..=2.0, msaa_samples 1|4, quality high|medium|low|off, gl_quality_cap, tonemap pbr_neutral|aces_fitted|none, shading authored|pbr|stylized_banded, wireframe_overlay, exposure, time_of_day_hours, local_lights, local_light_intensity, shadows, shadow_cascades 1|2, shadow_resolution 256..=2048, shadow_max_distance_m, shadow_pcf_3x3, sky_dome, sky_sun_disc_intensity, sky_star_intensity, cloud_cover, height_fog, fog_density, fog_max_extinction, fog_height_falloff_per_m, fog_start_distance_m, fog_max_opacity, bloom, bloom_threshold, bloom_intensity, grade, grade_strength, vignette, vignette_opacity), with its full JSON schema in renderer_3d_schema. Mutate or dry-run via viewport.set_renderer_3d with renderer {...} (or reset_defaults: true), refused with invalid_renderer_3d when out of range, and undone/redone with viewport.undo / viewport.redo. Send viewport {\"capture_3d\": {\"size\"?: [w, h], \"crop\"?: [x, y, w, h], \"glb\"?: \"models/a.glb\", \"camera_3d\"?: {...}}} alone (read-only, no --write or lease needed, works in both Studio-hosted and standalone sessions) to capture the shaded 3D GPU picture of the 3D Viewport Stage or .glb Inspector as an image/png block (1 MiB PNG cap, 64 KiB metadata cap) paired with sha256, width, height, backend, adapter, pose_3d, renderer_3d and live renderer_3d_status; capture_3d renders only the shaded 3D picture — no wireframe outlines, ground grid, object/light/camera names or 3D gizmo handles, even when wireframe_overlay is true. In a 2D map the reference ground, and Studio's grid, lie at y 0, or lower so that they cut no object over them; an object more than 20 m below them does not move them. Refusals: invalid_arguments, invalid_camera_3d, capture_3d_unavailable, capture_3d_size_exceeds_device, native_target_too_large, capture_3d_too_large and capture_3d_failed, plus .glb admission codes (path_outside_project, not_a_glb_file, glb_not_found, glb_not_regular_file, glb_file_too_large, glb_unreadable, glb_invalid_header, glb_length_mismatch, glb_bin_padding, glb_chunk_layout, gltf_*, unsupported_gltf_feature and unsupported_gltf_texcoord). In Studio-hosted sessions display.studio.viewport.renderer_3d_status reports live GPU readback including active, surface, backend, msaa4_support, requested_msaa_samples, effective_msaa_samples, msaa_fallback, output_size_px, logical_size_px, native_size_px, native_target_error, shadow_passes, shadow_atlas_bytes (decimal u64 string), sky_drawn, active_fog_density, bloom_active, grade_active and vignette_active (clearing active to false and surface/sizes/errors when leaving 3D view, starting Play or closing the .glb tab).",
    ),
];

/// What a tool does in full, for `docs_search`: tools/list carries a short description to stay
/// within its 32 KiB budget, and an agent searching for a tool's operation, option or limit
/// finds the rest here, returned as the hit's `details`.
pub const TOOL_DOCS: &[(&str, &str)] = &[
    (
        "game_frame",
        "Read Studio's game frame with {}. Capture the shared map through its game camera in Edit or Play, even when another tab has focus. The 320x180 view is enlarged 2x to a 640x360 PNG (1 MiB limit before base64). The image/png content accompanies revision (decimal string), width, height, backend and adapter. A standalone session returns game_frame_unavailable. Share the map from Studio, or use debug_session capture with execute permission for a CPU schematic of a 2D map or a GPU picture of a 3D one. A 3D map is drawn through its active engine.camera3d, in Edit as Play starts it, and refused with the code Play gives (no_active_camera, or one naming a .glb). Set state to true for live frame metadata and camera at the captured tick. Supply an entity ID to request its state. A crop is [x,y,width,height] within 640x360 pixels. The frames entry is limited to 64 KiB. Read error_history for the scope of retained errors. In Edit it covers current validation. Play tracks the last 64 unplayed and 64 damage reports since start or reload and flags older_may_be_lost.",
    ),
    (
        "viewport",
        "Read with {} for the map path, revision, view_revision, projection, logical_center, projected center_world, history flags, recent actor audit and ops_schema. Studio lends the shared map even when parked. display reports center_world with shake applied, shake in pixels, zoom, effective scale and playing. Read display.stats for the latest completed Studio stats frame (fps and pacing, CPU, GPU, memory, render, world, network, log_text). Read display.studio for the interface and window. Read display.first_steps for Studio's session-wide First steps checklist even before the first frame or while the shared map is parked. A repeated frame_id means no new present. Live controls can change before the next frame. Null means unmeasured or unavailable for this map. u64 values are decimal strings. Read diagnostics_mode even when measurements are unavailable. Use viewport.set_diagnostics with mode off, summary or panel. On the active Studio tab, viewport.studio accepts controls from studio_controls_schema. While the shared map is parked in another tab (or whenever the active Studio tab is not this map's tab), send viewport.studio controls {\"active_tab\":true} alone to focus its tab in Studio (refused document_busy during Play or a live gesture, or studio_tab_switch_failed if the target tab cannot be loaded); on the active map, viewport.undo returns Studio to the previous tab and reports tab_restored true (or tab_restored false with tab_return_reason previous_tab_closed or no_previous_tab when that tab is gone, without blocking older view undo entries on the active map; studio_tab_switch_failed if the still-open target tab cannot be loaded — fix it or close that tab to undo without switching; studio_unavailable if this map is already parked), and viewport.redo re-focuses the map tab. Read studio_controls for current settings (studio_controls.active_tab is false whenever the active Studio tab is not this map's tab, true when this map's tab is focused, and studio_controls is null when the map is parked). In Edit set files_focus to search or tree to request keyboard focus, or none for map tools. This is the last target, not a keyboard monitor. To reveal Files on a map set project true, hierarchy, focus, command_palette and compact_properties false together. On narrow layouts also set diagnostics off in the batch. Set lighting_gizmos, physics_gizmos, rig_gizmos or spline_gizmos to true or false in controls. Set tool to select, move, rotate, scale, brush, eraser or fill, gizmo_space to local or world, and view_3d to true or false for Studio's 3D viewport gizmos (selecting rotate or scale automatically enables view_3d true, and setting view_3d false while tool is rotate or scale automatically resets tool to select, both restored together by viewport.undo; conflicting explicit tool and view_3d values in one batch return invalid_view_batch, or space_unsupported on a 3D map). Use viewport.set_camera_3d with camera {focus_m, yaw_rad, pitch_rad, distance_m, frame_selection: true} to orbit, pan, dolly or frame the 3D selection (refused with invalid_camera_3d when out of range), read camera_3d and display.studio.viewport.pose_3d plus display.studio.selection.gizmo_space, and undo 3D camera moves with viewport.undo. Use viewport.set_renderer_3d with renderer {...} matching renderer_3d_schema (resolution pixel_art|native, scale_factor, msaa_samples 1|4, quality, gl_quality_cap, tonemap, shading, wireframe_overlay, exposure, time_of_day_hours, local_lights, directional shadows, sky_dome, height_fog, bloom, grade, vignette, or reset_defaults: true; refused with invalid_renderer_3d when out of range) to preview or commit Studio's 3D renderer controls, read renderer_3d and display.studio.viewport.renderer_3d_status (including active, surface, backend, msaa4_support, effective_msaa_samples, msaa_fallback, vignette_active and native_target_error), undo/redo with viewport.undo / viewport.redo, and send {\"capture_3d\": {...}} alone (optional size [64..=2048, 64..=2048] default [640, 360], crop [x, y, width, height], glb project-relative .glb path, and ephemeral camera_3d override; read-only in both Studio-hosted and standalone sessions, returning image/png content of the shaded 3D GPU picture only — without wireframe outlines, ground grid, object names or 3D gizmos even when wireframe_overlay is true — plus sha256, backend, adapter, pose_3d and renderer_3d_status; refused with invalid_arguments, invalid_camera_3d, capture_3d_unavailable, capture_3d_size_exceeds_device, native_target_too_large, capture_3d_too_large, capture_3d_failed, or .glb admission codes path_outside_project, not_a_glb_file, glb_not_found, glb_not_regular_file, glb_file_too_large, glb_unreadable, glb_invalid_header, glb_length_mismatch, glb_bin_padding, glb_chunk_layout, gltf_*, unsupported_gltf_feature and unsupported_gltf_texcoord). Lighting gizmos draw only outside Play. These overlays never change game_frame. Preview as a reader, commit with write access. Send playing or comment_paused alone with execute access, including undo and redo. During live Studio Play (running or F9 comment_paused, even if a Script or AssetPreview tab is highlighted while the playing map owns the canvas), send {\"play\": {...}} alone with optional ticks (1..=600, default 1), movement ([x, y] in -1.0..=1.0, default [0, 0]), interact (boolean, edge-triggered once on the final tick), expected_tick (decimal u64 string) and dry_run (preview as a reader; commit requires --write and --execute, audited at Tier::Execute, journaling into PlayRecorder so debug_pins source:\"studio_play\" still verifies replay, and rolled back as a whole when Play stops via playing:false or viewport.undo). A 3D map plays too, at 60 Hz and without movement or interact (space_unsupported). Refused with studio_play_unavailable in standalone or when the shared map is parked, studio_not_playing in Edit mode, play_game_menu_open under an open game menu, play_tick_conflict on expected_tick mismatch, or play_tick_overflow near u64::MAX. During Play, comment_paused true is F9 pause and reveals Comments. False resumes without closing the drawer. The game menu may still pause gameplay. Undo Stop starts a fresh session in the prior pause mode. Opening the MCP menu does not grant sharing. For a stats export, save display.stats.log_text verbatim. Stats, panel geometry and frame_id describe the last completed frame. In display.studio read window.title for the desktop caption and workspace.panels for the command_palette on the map or Start screen. A commit returns the updated controls immediately. A preview leaves the live interface unchanged. Each setting keeps the last explicit target in a batch. A preview reports the proposed settings without changing the display. In a standalone session the center is the origin and there is no display. A host without a lent view returns viewport_unavailable. Send the two decimal strings as expected_revision and expected_view_revision with dry_run and ops. Preview as a reader. Commit as a writer with the lease if held. Use explicit viewport.set_projection targets, orthogonal or isometric_2_to_1. A 3D map has no tiles: viewport.set_projection is refused with space_unsupported, in Studio and in a standalone session (turn the view with viewport.set_camera_3d), and so are viewport.studio's context tiles, drawer tile_palette, tools brush, eraser and fill, and view_3d false. The last target in a batch wins. Send viewport.undo or viewport.redo alone. Each held map keeps its own transient view history. A change leaves the scene revision, undo history and saved file untouched. Read again after switching maps. An untouched view follows game_projection. Pass pick alone as [u,v] in projected world pixels. The result has logical map pixels, cell, layers with offsets applied, and a decimal entity ID or null. Add the physical pixel offset from the viewport centre divided by display.scale to display.center_world to pick a screen point. The columns of logical_axes_in_view project logical XY. Place on the logical result via entity.spawn or tile.paint in transaction_apply. Layer eyes and locks: read layers (index, name, hidden, locked, addressable; max_view_layers is 256). On the active Studio tab set hidden_layers and locked_layers in viewport.studio controls, each the complete list of tile-layer indices from layers (ascending, unique, below 256); undo with viewport.undo. The Collision layer's eye is controls.collision, never a hidden_layers index (collision_layer_eye); an index past the map's layers is unknown_view_layer; layers sharing a name share the first's eye and lock, and a later one's index is duplicate_view_layer. Eyes change only Studio's Edit view, never game_frame or Play. A lock refuses tile.paint, tile.fill, terrain.paint and layer.tileset.set on its layer, and a paint or fill of a terrain source whose display layer it is, from Studio and agents alike, previews included, but never undo or redo. A writer can lift the person's lock, audited, unless the person holds the lease. A parked map's eyes and locks are readable and its locks enforced, but set only while it is the active tab (studio_unavailable). They are transient view state, never saved. A standalone session has no Studio view: hidden and locked are null.",
    ),
    (
        "session_info",
        "Read map, grants, revision, lease and recovery. space is the map's, 2d or 3d, and unavailable what a 3D map cannot do yet. Inspect session scope, permission, lease, revision and recovery copy. Studio host_activity reports connected agents, calls_served and uptime_ms even while the shared map is parked.",
    ),
    (
        "history_list",
        "Read audit, undo and redo by entry and actor. Recent audited actions; undo and redo entries with ID, actor and touched paths.",
    ),
    (
        "scene_recover",
        "Preview or recover the map autosave. Studio's Recover Crash Autosave, as one undoable entry. Supports dry_run. A copy of the other space is refused: scene_space_unsupported for a 3D copy of a 2D map and scene_space_mismatch for a 2D copy of a 3D one. A copy that uses a name reserved for 3D is refused with legacy_space_conflict. copy names the file, path the key.",
    ),
    (
        "scene_save",
        "Save atomically if revision and file still match. Persist this revision to the launched scene with an atomic replacement and external-change check.",
    ),
    (
        "session_lease",
        "Lease a shared map. Release or break needs lease_id. Optionally reserve the saved map shared by Studio or patina-mcp --host. Read session_info.lease first. Use acquire without lease_id. Repeating acquire on the same connection keeps its ID. Release by the holder and explicit break by any writer require the observed decimal lease_id. Acquire and release are writes. Break is destructive (session.lease.break) and leaves the map unleased. Set dry_run to true to preview, even read-only. The result gives the current lease, tier and dry_run. Other connections can still read and preview. On lease_held check path, holder, lease_id and expires_in_ms. Wait for release or review the holder before breaking. On lease_changed read session_info again. A standalone session returns lease_unavailable. The bridge sends a heartbeat every 10 seconds. Synchronous requests keep the Studio holder alive while its pump is busy. Disconnect or 30 seconds without renewal ends the lease. Transitions appear in history_list actions and leave the map, revision and undo history unchanged. Edits still require the current revision.",
    ),
    (
        "debug_pins",
        "Local DBG-* world-comment pins shared with Studio. List, read, create, edit, export ZIP bundles of, or verify replays of local DBG-* world-comment pins shared with Studio. Pin IDs look like DBG-20261219-7K3M9Q; entity and expected_tick are canonical decimal strings. Pin paused Studio Play: create with source studio_play pins the tick the person paused at (F9, or viewport studio {comment_paused:true} with execute) through Studio's own pin, with the same journal, camera and 640x360 game frame as the person's pin, so verify_replay replays it alike. It needs a session attached to the map Studio is playing, in its active tab. Read display.studio.play.recording (tick, session_id, replay, replay_unavailable) and send its tick as expected_tick (decimal). entity (decimal) pins a scene object; without it the Preview player. position, id and ignore_scene_fingerprint are refused with studio_play. Studio's selection, note draft, pause and clipboard are untouched, and no lease is needed. source debug_session pins this session's isolated debugger and is the standalone default; Studio-hosted, a create without source is refused source_required. create and edit accept dry_run, which needs only read and writes, renders and copies nothing. Notes are trimmed to 1 to 4096 bytes. Refusals: studio_play_unavailable (got standalone, no shared display, shared map is parked or host without Play pins), studio_not_playing, play_not_paused, recording_not_started (Play has had no Studio frame yet), recording_ended, pin_tick_conflict (expected_tick), pin_target_absent and pin_target_outside_frame (entity), game_frame_unavailable and game_frame_failed. Results give tick as a JSON number; a studio_play result adds source, map, target, window_px, replay_unavailable, actor, tier and pins_revision (decimal). edit refuses pin_not_found or pin_trashed (id) for a pin that is not live. Trash, restore, undo and redo: trash moves a live pin to its session's Trash and restore moves it back (both need id); undo and redo take a step of the one pin history Studio shares with the agents it hosts (a standalone session keeps its own), so the person's Comments dock and an agent's undo work on the same entries. As Ctrl+Z on the map, the dock's Undo pin change takes the person's own newest step; its Pin history lists every step with its own Undo or Redo, as entry does for an agent. A new change drops only the redo steps it makes unreachable: the changer's own, those on the same pin and those built on them; another actor's undone step on another pin stays redoable. All four require expected_pins_revision (decimal, list's pins_revision; edit takes it optionally); another refuses revision_conflict. undo without entry takes your own newest step, redo your own newest undone step; entry (decimal, from list's undo or redo) names any actor's. A step whose pin has a later step refuses undo_conflict (dependents) and one that needs undone steps first refuses redo_conflict (needs); unknown_entry and empty_history name a missing step. A pin changed outside the history (another process or a hand edit) refuses pin_changed_elsewhere with its location and sha256, and the step stays: read the pin and edit, trash or restore it directly. Undo of a create moves the pin to Trash and redo restores it; IDs and bytes never change, and there is no permanent delete. list adds pins_revision, undo and redo (newest first, at most 16, each entry, actor, command, id and label), and trashed with include_trashed. read finds a pin in Trash too (trashed true); edit, export_zip, verify_replay and trash refuse pin_trashed for it, restore refuses pin_exists for a live one. Each change result, a create's included, gives the pin with mutated, dry_run, op, command, tier, entry, actor, pins_revision, trashed and label (entry is null on a dry run, and a create's dry run has no label yet); edit adds before, undo and redo add undone or redone. Tiers: trash (debug_pin.trash) is destructive, in its dry run, its result and the audit, under the same --write grant; create, edit, restore, undo and redo are write. Every change accepts dry_run, which needs only read and writes nothing. No lease is consulted. list, read, export_zip and verify_replay are audited as read; each change is audited with its command, id and pins_revision. The history lives in memory only: it is lost when Studio restarts, patina-mcp exits or another project opens. verify_replay of a Studio Play pin runs patina-studio --verify-replay against the saved project and the map the pin was recorded on; sent to a Studio-hosted session it blocks Studio until the replay ends (a known limit). A pin an agent's debug_session recorded replays its isolated debugger against the session's map. The person's Comments dock Verify replay picks the same check for each kind of pin and runs it on its own thread, where it can be cancelled.",
    ),
    (
        "material_edit",
        "Create or replace a 2D material; its WGSL is checked. path: Project-relative .material.json filename. Create or replace a 2D material after validating its WGSL hooks for WebGPU and WebGL2. Dry-run returns the before/after.",
    ),
    (
        "crash_inspect",
        "List crash captures, or inspect one by debugger ID. List completed crash captures, or supply a debugger ID for fixed ticks, journal digest, build and hashed panic frames.",
    ),
    (
        "material_read",
        "Read a 2D material, its shader and its revision. path: Project-relative .material.json filename. Read a 2D material, its shader source, definition schema, revision and undo counts. An unused filename opens empty.",
    ),
    (
        "sprite_import_edit",
        "Preview or commit sprite import settings. Preview or commit sprite settings, PNG clips and per-frame or clip rectangle hitboxes. Null removes a hitbox rule. Supply manifest to check the proposed art and inspect its contact sheet before committing.",
    ),
    (
        "project_files",
        "List project files as Studio's Files panel does. List project files as Studio's Files panel does, with scan notes and the next Undo File Action. Paged by path.",
    ),
    (
        "nav_path",
        "Find a bounded path over authored collision. Find a bounded path over authored collision, costs, blockers and traversal links. Cell coordinates are signed.",
    ),
    (
        "sprite_place",
        "Place a saved sprite clip on the canvas. Place a saved sprite clip on the canvas at world pixel coordinates. Returns the stable scene entity ID. For 2D maps; a 3D one is refused with scene_space_unsupported.",
    ),
    (
        "timeline_sample",
        "Scrub the selected cutscene to a fixed tick. Scrub the selected cutscene to a fixed tick: camera, actors, animation, weather, localized subtitle.",
    ),
    (
        "ui_accessibility",
        "Read UI accessibility after optional UI actions. Menu roles, labels, focus, values, captions, contrast and reduced motion after optional UI actions.",
    ),
    (
        "sprite_reimport",
        "Re-cook a sprite's source images. Re-cook source images: stable frame and clip IDs, durations, atlas pixel digests and source digest. An optional manifest checks the reimported art and returns its contact sheet.",
    ),
    (
        "profile_get",
        "Read CPU timing of the latest captured bot run. Read paginated CPU timing and invocation counts for the latest captured bot run in this session.",
    ),
    (
        "prefab_read",
        "Open a prefab as Studio's prefab tab does and read its draft. Opens a prefab project_files lists (kind prefab) as Studio's prefab tab does, and returns the draft the session holds: revision (decimal), saved, new_file (made from a built-in prefab, no file yet), undo and redo (step counts), space (2d or 3d, the maps it can be placed in; chosen when the prefab is created), definition (prefab_id, display_name, category, thumbnail, components, and any keys this Patina does not know, kept) and recovered (unsaved edits came back from the prefab's crash-recovery copy, as an undoable edit). Disk is untouched. While Studio hosts the map, these are Studio's own prefab drafts. Refusals: not_a_prefab, path_outside_project, prefab_unreadable, prefab_not_found and legacy_space_conflict (an older file uses a name now reserved for 3D; path is the key to rename). None changes the file. On prefab_id_duplicate the error names both paths. Of files sharing a prefab_id, the last in path order supplies the map's defaults; give the other a unique prefab_id and reopen it.",
    ),
    (
        "prefab_edit",
        "Edit, undo, save or reload a prefab opened with prefab_read, as Studio's tab does. Use prefab_read first and pass its revision as expected_revision. Preview with dry_run. Studio and MCP share one draft, revision and undo history while Studio hosts. Use display_name or category with text. For thumbnail supply a project-relative image path in text or clear it with empty or absent text. Use field with component, field and value (see schema_describe). Use field_euler_yxz_deg with component, field and value ([yaw, pitch, roll] in degrees) to turn a rotation field (x-patina-quat in its schema); it stores the quaternion. Use unset_field with component and field to remove a stored key, including an unknown field blocking a save. An absent key makes no change. Use add_component for defaults or remove_component to remove a component. A creation-only field (readOnly in schema_describe) refuses field and unset_field, and remove_component while it is stored, unless its stored value is invalid; add_component leaves it out, so it reads as its default; a creation-only component refuses add_component and remove_component too. Unavailable plugin components stay intact. Use undo or redo for draft edits. Save checks the exact bytes last read or written, updates map defaults and returns saved_as written or unchanged. After prefab_changed_on_disk use reload to adopt the file and clear the draft's recovery copy. Undo restores prior edits against the new disk baseline. Reload never writes the prefab. A changed prefab_id is refused. Other refusals include prefab_not_open, revision_conflict (expected, actual), prefab_field_invalid, prefab_field_unknown, prefab_component_missing, prefab_component_unavailable, prefab_component_invalid, prefab_component_present, prefab_component_unknown, prefab_thumbnail_invalid (at save), prefab_too_large (16 MiB edit limit), nothing_to_undo, nothing_to_redo, prefab_unreadable, prefab_not_found, prefab_space_immutable (the file is now a prefab of the other space), legacy_space_conflict, prefab_id_changed and prefab_save_failed. A rule between two fields, such as a 3D camera's near and far, is checked at save, once every field is as you want it.",
    ),
    (
        "script_edit",
        "Edit, undo, save or reload a script read with script_read, as Studio's Script view does. One op on a script draft script_read opened, at the draft's revision (expected_revision), through the edit path Studio's Script view uses; undoable there and here, and checked with dry_run. Ops: text (the whole text, or bytes start..end replaced by text), card_say (a Say card's line: start..end of its literal_span, new text), card_bool (a true/false card: start..end of its value_span, value), card_append (a Say line, text, added to the event group at start..end), quick_fix (the fix of the diagnostic at start..end), add_event (text: a trigger ID or alias from script_read's triggers; an empty handler is added before the object's end, as Studio's Add event trigger menu does), snippet (text: say, if_else or after_ticks, Studio's starter snippets, inserted before the last handler's end), undo, redo, save (writes the file unless it changed since the draft read it; saved_as is written, kept or kept_newer), reload (holds the file's current text as saved; undo brings the draft's back). Spans are byte offsets from the draft's diagnostics and cards. Refusals: script_not_held, revision_conflict, script_span_invalid, script_card_not_found, script_cards_stale, script_no_quick_fix, script_trigger_unknown, script_event_exists, script_object_unterminated, script_snippet_unknown, script_nothing_to_undo, script_nothing_to_redo, script_too_large (256 KiB), script_changed_on_disk, script_unchecked_baseline, script_save_failed. While Studio hosts the map, these are Studio's own drafts: the person and the agent share one revision, one undo and one record of the file.",
    ),
    (
        "script_read",
        "A script's file text and the draft script_edit changes, as Studio's Script view opens them. A script's text as Studio opens it, plus any unsaved crash-recovery source it would load. Refusals use Studio's words. The first read opens the script's draft (a recovered source becomes an unsaved, undoable edit); disk is untouched.",
    ),
    (
        "unsaved_drafts",
        "This session's unsaved drafts, as Studio's unsaved-changes prompt reads them. This session's unsaved material, sprite-source, script, prefab and hosted sound_loop drafts (path, revision, text, import settings, prefab definition or loop frame pair). Studio also shares unapplied animator drafts from every open map in the project. Each animator has the owning map's path, entity (decimal string) and definition. Match both path and entity.",
    ),
    (
        "ai_explain",
        "Inspect an exact tick of a retained AI run. Inspect an exact tick of a retained run: actions, utility scores, blackboard, sight/hearing/damage memory, weather and position.",
    ),
    (
        "ai_simulate",
        "Run a fixed-tick AI preview: actions, perception, movement. Run the fixed-tick Town Day preview with its guard or resident, or an entity's engine.brain.definition: actions, perception, movement, replay ID.",
    ),
    (
        "animator_sample",
        "Replay a sprite animator with tick-scheduled parameters. definition: Optional validated draft animator definition. Replay a sprite animator from its project source with tick-scheduled parameters: state, transition, frame events, pixel digest. region Optional [x,y,width,height] crop. At most 65536 pixels.",
    ),
    (
        "debug_session",
        "Drive an isolated fixed-tick debugger; never edits the scene. Drive an isolated fixed-tick debugger without editing the scene; omitted entity and speed match Studio Play's sample.player_spawn actor selection and move_speed * tile_size. hit strikes a destructible. capture is a CPU schematic (cpu_schematic_2d), not GPU pixels. On a 3D map the session is the game Studio Play runs, from the map as it stood at start: later edits and changed .glb files do not reach it. It runs at 60 Hz (omit hz), and state_digest is the string viewport play and game_frame give at the same tick. step, step_until (tick or field_change), freeze, resume, scrub, inspect and stop work. Entities give position [x, y, z] in metres and rotation_xyzw, and inspect with entity adds euler_yxz_deg. capture is a 640x360 GPU picture (gpu_3d) through the game's camera, turned to entity when one is given, with backend and adapter, sent as image/png content; without a GPU it is refused capture_3d_unavailable, never drawn as a schematic. hit, movement, speed, a step's entity, a capture position, enter_region and event are refused space_unsupported before a tick runs. A 3D session keeps no journal and cannot be pinned.",
    ),
    (
        "destruction",
        "Validate, report or preview destructibles; never edits. Destructibles, one entity or all. validate: findings. report: supports, weak points, mass, centre, budgets. preview: hits on a sandbox copy; never edits. hits kind (melee|bullet|explosive|impact|debris|{custom:n}), amount J, position/direction [x,y,z] m, piece, source",
    ),
    (
        "net_preset",
        "Network presets, checks and two-player preview. Read pair_status for command schemas. List network presets or use set_preset on scene.properties.network_session with --write unless dry_run. Read pair_status for the interactive two-player preview and its command schema. With --execute, call pair with its expected_revision and an atomic commands array. Use op start, input (client 1 or 2 and axis [x,y]), step (ticks) or stop. Send undo or redo alone. dry_run previews the result. Separate checks cover conformance, replication, rollback/shard, QUIC TLS 1.3, WebTransport, WebSocket fallback, origin guards, fuzz/soak, preflight, replay bisection, Play x2, listen server, schema manifest and dedicated metrics. Socket checks require --execute.",
    ),
    (
        "playtest_bot_run",
        "Run a registered fixed-tick 2D playtest scene. town-gate-closed reproduces the first failed crossing of a jammed gate. With execute permission, pass expected_revision and a journey of named checks and ordered inputs; unsaved in-memory scene edits on the open map are staged outside the project without writing to project files, while unsaved non-scene drafts or unreviewed crash recovery return journey_unsaved. A journey may request up to four captures, a crop and an entity. Use through_step to stop early, replay with the run ID, or bisect earlier runs. Request profile for timing evidence.",
    ),
    (
        "project_file_edit",
        "Studio's Files-panel operations. Supports dry_run. Use op open (document.open) with a saved project-relative *.scene.json path, expected_revision and dry_run. Readers can preview. Even for a preview of another map you must be the only attached agent. Wait for the open reply before further calls. To switch, release any lease, save outgoing edits and finish Play and gestures. Only a sole attached writer may switch the shared target. Open the previous map again to return. A headless host keeps one return history and refuses a third map. Studio keeps its tabs and focus; send viewport.studio controls {\"active_tab\":true} alone to focus the opened map's tab in Studio. Studio's Files-panel operations: create a script, rename, move, Trash (recoverable), Undo File Action. create makes a script from path (a bare name goes in behaviors/; libraries/<library>/<name> puts it in a project library, which is any folder in libraries/ holding a script) and optional template, an id from project_files.behavior_templates (default talking_character). With a path ending in .prefab.json, create makes a prefab: a bare name goes in prefabs/, the file's name is its prefab_id, and optional space, 2d (default) or 3d, says which maps can place it and never changes. It refuses template (invalid_arguments), a path in use (scene_target_exists) and an ID in use (prefab_id_duplicate, naming the other file). Undo removes a prefab as created: file_changed once it is edited, file_in_use while a map uses it. A move re-points every map, prefab and recovery copy, 2D and 3D. open takes 2D and 3D maps and refuses one using a name reserved for 3D with legacy_space_conflict. Undo of Trash restores script and prefab edits and their undo history during this session. Trash refuses shared maps (file_is_shared_map), other open maps (file_open_in_studio) and unsaved tabless loops (file_has_unsaved_edits, path, kind). Save or discard with the revision from sound_loop read. Use new_scene (file.new_scene) with new_name and either optional tile_size (16 to 256 px, default 32) or space 3d for a 3D map, which starts with a camera, a light and a 1 m box and refuses tile_size. A map's space never changes. Use sample (file.sample) with template from project_files.map_creation, or import_ldtk (file.import_ldtk) with project-relative .ldtk path and optional level identifier. Oversized LDtk coordinates and grids return ldtk_out_of_range. A level field that sets a creation-only scene property (space) to a value it does not allow returns ldtk_property_invalid with field, expected and actual. Each creates a saved map without switching. Preview the path first. Existing destinations are refused (scene_target_exists). Matching scripts are reused. Undo removes only unchanged files created together. Use open separately. Inspect path, expected, actual and hint on refusal. companion_script_conflict identifies a different script or draft. document_busy identifies a held document. recovery_present names its recovery copy. invalid_arguments covers an incorrect .ldtk suffix or a parent that is not a real folder. file_changed or file_in_use blocks unsafe undo. After rollback_incomplete inspect all listed paths before retrying.",
    ),
    (
        "project_upgrade",
        "Upgrade an older Patina project, backed up and undoable. Check status, then review dry_run for input and output SHA-256 hashes, create/replace/retire actions, backup and staging bytes. Use apply with the exact plan_id. Any input change needs a new dry_run. Read history or report and restore an interrupted upgrade before opening the project. A file that uses a name now reserved for 3D reports legacy_space_conflict with the key; rename that key by hand, then check again. For upgrade.project_missing, reconnect the folder. For upgrade.generation_changed, status refreshes a read-only session using the selected scene. Recovery honors --scene. Preserve unsaved edits and reopen a writable session. For upgrade.lock_failed, use a volume with working filesystem locks. For upgrade.recovery_required or upgrade.record_unconfirmed, check status and history before retrying.",
    ),
    (
        "scene_export",
        "Export the scene as a standalone web or desktop build. Export the scene and validated assets as a standalone web, linux, windows or macos build. dry_run plans without writing, even read-only. Studio and MCP return the same ExportIssue on refusal. Use code, path, entity (decimal string), component and asset to locate it. Unavailable context is null. Check expected, got, message and hint. For example, export_asset_missing means restore the file or update its reference. Player availability warnings stay in the plan.",
    ),
    (
        "sound_loop",
        "Read or edit loops. Studio drafts require save. Studio's loop tab uses sample frames with an exclusive end. Use read with path. While Studio hosts, draft is true. The first read opens the shared draft, including valid recovery as one undoable edit. Use path and expected_revision from read for set (loop pair), undo, redo, save, discard or reload. Only save writes metadata. Read reuses the held draft. To pick up external edits use sound_loop.reload (op reload) on a saved draft without a Studio tab or owned recovery copy. Readers can preview with dry_run. A changed commit requires --write, returns a fresh revision and leaves files alone. Undo restores the previous range if it fits the new track. A different frame count resets older history. Unchanged reload preserves revision and history. On sound_loop_dirty review before saving or discarding. On sound_loop_recovery_owned review the copy before discard. On file_open_in_studio close the tab and read again. A map-only host returns sound_loop_tabs_unavailable. Discard closes the draft if it has unsaved edits or owns a recovery copy. It checks the copy before removal. Otherwise preview and commit return changed: false and discarded: false, leaving the draft open with its revision and history intact. On sound_loop_recovery_conflict compare the expected and actual SHA-256 digests at the recovery path. Preserve the replacement by moving it aside before retrying. On sound_loop_recovery_unavailable check that path and its permissions. Either refusal keeps the draft open. After discarded: true, read again to reopen from disk. Undo on the same baseline restores the discarded range during this session. Use dry_run to preview. A stale revision returns revision_conflict. On sound_loop_refused check the track length and metadata. Outside Studio, set with path, loop and expected_revision writes immediately and undo takes back the latest save. Separate save, redo, discard and reload need lent drafts.",
    ),
    (
        "sprite_import_stage",
        "Stage source images as a new sprite bundle. Stage one native source or ordered project PNGs as a new sprites/name bundle; save publishes its files and metadata together. Declare the style, provenance, provider and license in a manifest. The importer checks the source SHA-256, image dimensions, visible #RRGGBB palette and pivot. Creators verify rights and style. Review the bounded contact sheet and frame rectangles before saving.",
    ),
    (
        "transaction_apply",
        "Preview or commit a labeled, atomic batch of Studio edits. An idempotency key retries the original commit. Request review.diff to compare the staged scene with the original, or review.require_valid to reject a failing batch before publication. Use review.no_new_problems to reject newly introduced warnings or errors. Supply review.routes to require successful route checks on the staged scene. asset_paths.use_slash fixes \\ in asset paths. component.set_euler_yxz_deg turns a rotation field (x-patina-quat in its schema) to value, [yaw, pitch, roll] in degrees (axes and order in entity_get's euler_yxz_deg), and stores the quaternion nearest the stored one, as Studio's degree fields do; a field that is not a rotation is refused at edits[i].field. component.set and component.remove refuse creation-only fields and components (readOnly in schema_describe); choose them in entity.spawn's components. An edit that writes a tile layer locked in the map's Studio view (tile.paint, tile.fill, layer.tileset.set, or terrain.paint on its layer or display layer) is refused layer_locked, in a preview too: path edits[i].layer, got the locked layer's name, layer_index, and via \"terrain display\" when the lock is on the display layer. Read viewport layers, then edit another layer or unlock it with viewport.studio locked_layers.",
    ),
    (
        "scene_export_targets",
        "List the export targets (web, windows, macos, linux) and which this host OS can build.",
    ),
    (
        "scene_export_web",
        "Alias for scene_export with target=\"web\".",
    ),
    (
        "scene_properties",
        "Read scene metadata and its registered property schemas, including save identity. Set game_projection with scene.property.set in transaction_apply. Choose orthogonal (top down) or isometric_2_to_1 (diamond). An absent value means top down. Upgrade old maps with project_upgrade before saving this choice. The setting controls Play, game_frame and both exported players.",
    ),
    (
        "scene_validate",
        "The open scene's problems, unsaved edits included, as Studio's Problems panel lists them. The diagnostics list follows problems in order and supplies repair tools, alternatives and mutation status. Its size limit is 32 KiB. Check omitted_diagnostics for remaining findings. The warning scene.script_param_shadowed names a script parameter whose name selects another parameter by stable ID. Use the shadowed parameter's own stable ID in patina.behavior.params. This warning leaves Play and export available. Optional routes check signed from/to cells against the navigation grid. An exhausted search is inconclusive. Supply journey to check the same inputs as playtest_bot_run, one authored player, any interaction and script targets, and save support. Validation returns the input digest without advancing Play. Use the actual run to prove an ending. For budget, supply a profiled journey run_id and a positive frame_max_us or per-system limits in systems. Reports identify the peak step and measured microseconds. Empty or stale samples fail the check.",
    ),
    (
        "scene_summary",
        "Read the scene name, layer names, entity count and first page of IDs. space is 2d or 3d, the map's.",
    ),
    (
        "schema_describe",
        "List registered components or return the authoritative Inspector field schemas of one component. The list gives the open document's space and, in unavailable, the listed components that space does not use: an edit that adds one is refused with space_unsupported. readOnly and x-patina-creation-only on a field's schema, or on the component itself, mean entity.spawn chooses it and no later edit changes it. space on a field, or on the component, is the only document space (2d or 3d) that uses it. schema_3d is the field's schema in a 3d document when it differs from schema.",
    ),
    (
        "docs_search",
        "Search live component, property and field-kind docs by substring. Limit to kind schema, script, tool or skill. Use expected_build to verify this catalogue. To request more results, pass nextCursor as cursor with the same query and kind.",
    ),
    (
        "tool_search",
        "Find callable specialist tools by exact name or by a term in their help, operations or options. Pass nextCursor as cursor with the same search. Call a returned name directly using tools/call and its inputSchema. Search never grants permissions.",
    ),
    (
        "entity_get",
        "Read stored component overrides and prefab ID on one scene entity.",
    ),
    ("tile_get", "Read a signed tile value at a grid cell."),
    (
        "undo",
        "Undo your newest entry, or entry (any actor's); cascade adds dependents.",
    ),
    (
        "redo",
        "Redo your newest undone entry, or entry; cascade adds what it needs.",
    ),
    (
        "material_list",
        "List material assets at the project root and under Materials/ and Assets/.",
    ),
    (
        "material_undo",
        "Undo a material asset edit. path: Project-relative .material.json filename.",
    ),
    (
        "material_redo",
        "Redo a material asset edit. path: Project-relative .material.json filename.",
    ),
    (
        "material_persist",
        "Atomically save the current material definition with an external-change check. path: Project-relative .material.json filename.",
    ),
    (
        "sprite_tilemap",
        "Inspect a native tilemap's layers, tileset pixels and a bounded page of cells.",
    ),
    (
        "sprite_place_tilemap",
        "Place a validated native tilemap frame with its authored layer grids on the canvas. For 2D maps; a 3D one is refused with scene_space_unsupported.",
    ),
    (
        "sprite_bind",
        "Validate a saved sprite sheet/clip and preview or commit one scene entity binding. For 2D maps; a 3D one is refused with scene_space_unsupported.",
    ),
    (
        "sprite_import_schema",
        "Get the complete native Aseprite settings or PNG recipe schema. Request format manifest for the installed art review schema.",
    ),
    (
        "sprite_import_read",
        "Read authoritative sprite settings and the current revision.",
    ),
    (
        "sprite_import_history",
        "Undo, redo or atomically persist the current import document.",
    ),
    (
        "save_archive_read",
        "Inspect the opened progress archive, integrity-checked metadata, snapshot digest and undo history.",
    ),
    (
        "save_archive_edit",
        "Preview or atomically import a save snapshot and edit its label. save.import file: A .sav file relative to the selected project.",
    ),
    ("save_archive_undo", "Undo a save archive transaction."),
    ("save_archive_redo", "Redo a save archive transaction."),
    (
        "save_archive_persist",
        "Atomically export the current progress to the owner-selected archive and keep the previous copy.",
    ),
    (
        "glb_inspect",
        "Inspect a project .glb 3D model as Studio's .glb Inspector tab does. Validates and summarizes a project-relative binary glTF 2.0 (.glb) file under engine_mesh's bounded static GLB admission caps (160 MiB file, 32 MiB PNG input, 128 MiB decoded RGBA8 images, 128 MiB buffer payload) without mutating disk or scene history. Each MCP tool reply envelope (structuredContent plus content text after f32-to-JSON conversion) is capped at 1 MiB (1048576 bytes): models fitting within 1 MiB return the full report in one call; larger admitted models never fail — they return path, file_bytes (decimal u64), sha256, admitted, totals (scene_roots, nodes, meshes, primitives, scene_instances, vertices, triangles, scene_instanced_vertices, scene_instanced_triangles, authored materials, images, decoded_rgba_bytes decimal u64, webgl2_2048_safe <= 2048 px), scene_bounds ({min_m, max_m, center_m, size_m} or null), truncated: true, as many entries as fit, and sections.<name>.next_offset (u32 or null). Pass optional section (meshes, materials, images, nodes, or diagnostics) and zero-based u32 offset to page through any section (returning totals, scene_bounds, section, offset, returned, total, truncated, next_offset, and that section's slice) until next_offset is null, reconstructing the exact report Studio's .glb Inspector displays. Passing offset without section or past total returns invalid_arguments. Refusals match Studio's .glb Inspector: path_outside_project, not_a_glb_file, glb_not_found, glb_not_regular_file, glb_unreadable, glb_report_too_large, glb_serialize_failed, glb_file_too_large, glb_invalid_header, glb_length_mismatch, glb_bin_padding, glb_chunk_layout, gltf_json_invalid, gltf_version, gltf_image_format, gltf_image_source, gltf_external_uri, gltf_invalid_reference, gltf_primitive_mode, gltf_accessor_format, gltf_data_uri_invalid, gltf_png_invalid, gltf_node_cycle, gltf_node_multiple_parents, gltf_limit_exceeded, gltf_nonfinite_attribute, gltf_invalid_direction, gltf_invalid_geometry, gltf_invalid_bounds, gltf_invalid_transform, gltf_missing_geometry, gltf_material_factor, gltf_material_index, gltf_alpha_mode, gltf_texture_index, gltf_texture_source, gltf_sampler_index, gltf_diagnostics_limit, gltf_name_too_long, gltf_extension_limit, gltf_required_extension, unsupported_gltf_feature, unsupported_gltf_texcoord.",
    ),
];

/// The [`TOOL_DOCS`] text of `tool`, if it has one.
#[must_use]
pub fn tool_details(tool: &str) -> Option<&'static str> {
    TOOL_DOCS.iter().find(|(t, _)| *t == tool).map(|(_, d)| *d)
}

/// A `docs_search` hit for `tool` when `needle` (lower case) is in its name, description,
/// details ([`TOOL_DOCS`]) or the values its input names ([`named_values`]).
#[must_use]
pub fn tool_hit(tool: &Tool, needle: &str) -> Option<Value> {
    let details = tool_details(tool.name);
    let found = [Some(tool.name), Some(tool.description), details]
        .into_iter()
        .flatten()
        .any(|v| v.to_lowercase().contains(needle))
        || (tool.name == "project_file_edit"
            && engine_scene::starter::maps::Sample::ALL
                .iter()
                .any(|sample| sample.slug().contains(needle)))
        || named_values(&tool.input)
            .iter()
            .any(|v| v.to_lowercase().contains(needle));
    found.then(|| match details {
        Some(details) => json!({"tool":tool.name,"description":tool.description,"details":details}),
        None => json!({"tool":tool.name,"description":tool.description}),
    })
}

/// The [`OUTPUT_DOCS`] entries matching `needle` (lower case) among `tools`.
#[must_use]
pub fn output_docs(needle: &str, tools: &[&str]) -> Vec<Value> {
    OUTPUT_DOCS
        .iter()
        .filter(|(tool, field, description)| {
            tools.contains(tool)
                && [tool, field, description]
                    .iter()
                    .any(|v| v.to_lowercase().contains(needle))
        })
        .map(|(tool, field, description)| {
            json!({"tool": tool, "output": field, "description": description})
        })
        .collect()
}

/// `docs_search` hits for the permission tiers: each destructive command whose ID, description
/// or tool matches `needle` (lowercase), or all of them for "destructive" or "tier".
#[must_use]
pub fn tier_docs(needle: &str, tools: &[&str]) -> Vec<Value> {
    let all = ["destructive", "tier", "permission"]
        .iter()
        .any(|w| w.contains(needle) || needle.contains(w));
    engine_scene::tier::DESTRUCTIVE_COMMANDS
        .iter()
        .filter_map(|c| {
            let tool = tools
                .iter()
                .find(|t| destructive_commands(t).contains(&c.id))?;
            (all || [c.id, c.description, tool]
                .iter()
                .any(|v| v.to_lowercase().contains(needle)))
            .then(|| json!({"tier":"destructive","command":c.id,"tool":tool,"description":c.description}))
        })
        .collect()
}

/// The values a tool's input schema names: every `const` and `enum` string, such as a
/// transaction's op names. `docs_search` reads these, never the schema's own keywords.
#[must_use]
pub fn named_values(schema: &Value) -> Vec<&str> {
    let mut out = Vec::new();
    let mut stack = vec![schema];
    while let Some(v) = stack.pop() {
        match v {
            Value::Object(map) => {
                for (key, value) in map {
                    match (key.as_str(), value) {
                        ("const", Value::String(s)) => out.push(s.as_str()),
                        ("enum", Value::Array(items)) => {
                            out.extend(items.iter().filter_map(Value::as_str));
                        }
                        _ => stack.push(value),
                    }
                }
            }
            Value::Array(items) => stack.extend(items),
            _ => {}
        }
    }
    out
}

/// Start from the single-page compatibility schemas. Extend only the current
/// catalogue so existing clients can still request their original signatures.
pub fn tools() -> Vec<Tool> {
    let mut tools = catalogue(transaction_input(false));
    for t in &mut tools {
        match t.name {
            "game_frame" => {
                let span = |lo: u32, hi: u32| json!({"type":"integer","minimum":lo,"maximum":hi});
                t.input = object(
                    json!({
                        "state":{"type":"boolean"},
                        "entity":decimal(),
                        "crop":{"type":"array","minItems":4,"maxItems":4,
                            "prefixItems":[span(0,639),span(0,359),span(1,640),span(1,360)]},
                    }),
                    &[],
                );
                t.input["not"] =
                    json!({"required":["entity","state"],"properties":{"state":{"const":false}}});
            }
            "sprite_import_stage" | "sprite_reimport" | "sprite_import_edit" => {
                t.input["properties"]["manifest"] = crate::sprite::manifest_schema();
            }
            "sprite_import_schema" => {
                t.input["properties"]["format"]["enum"] = json!(["native", "png", "manifest"]);
            }
            "scene_validate" => t.input = crate::validate::input_schema(),
            "debug_pins" => crate::debugger::extend_pins_schema(&mut t.input),
            "playtest_bot_run" => {
                let scenario = t.input.take();
                t.input = json!({"type":"object","oneOf":[scenario,engine_playtest::journey::request_schema()]});
            }
            "transaction_apply" => {
                t.input["properties"]["review"] = object(
                    json!({"diff":{"type":"boolean"},"require_valid":{"type":"boolean"},"no_new_problems":{"type":"boolean"},"routes":crate::validate::routes_schema()}),
                    &[],
                );
            }
            "docs_search" => {
                t.input = object(
                    json!({
                        "query":{"type":"string","maxLength":256},
                        "kind":{"enum":["schema","script","tool","skill"]},
                        "expected_build":{"type":"string","maxLength":128},
                        "limit":{"type":"integer","minimum":1,"maximum":16},
                        "cursor":{"type":"string","maxLength":80}
                    }),
                    &["query"],
                );
            }
            "viewport" => {
                t.input["properties"]["ops"] =
                    engine_scene::ComponentRegistry::current_viewport_ops_schema();
                t.input["properties"]["play"] = object(
                    json!({
                        "ticks": {"type": "integer", "minimum": 1, "maximum": crate::embed::MAX_PLAY_STEP_TICKS},
                        "movement": array(
                            json!({"type": "number", "minimum": -1.0, "maximum": 1.0}),
                            2,
                        ),
                        "interact": {"type": "boolean"},
                        "expected_tick": decimal(),
                        "dry_run": {"type": "boolean"},
                    }),
                    &[],
                );
                t.input["properties"]["capture_3d"] = object(
                    json!({
                        "size": array(
                            json!({
                                "type": "integer",
                                "minimum": crate::renderer3d::MIN_CAPTURE_3D_DIM,
                                "maximum": crate::renderer3d::MAX_CAPTURE_3D_DIM,
                            }),
                            2,
                        ),
                        "crop": array(
                            json!({
                                "type": "integer",
                                "minimum": 0,
                                "maximum": crate::renderer3d::MAX_CAPTURE_3D_DIM,
                            }),
                            4,
                        ),
                        "glb": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": engine_scene::project_path::MAX_PROJECT_PATH_BYTES,
                        },
                        "camera_3d": engine_scene::ComponentRegistry::camera_3d_schema(),
                    }),
                    &[],
                );
                t.input["oneOf"] = json!([
                    {"maxProperties": 0},
                    {"maxProperties": 1, "required": ["pick"]},
                    {"maxProperties": 1, "required": ["play"]},
                    {"maxProperties": 1, "required": ["capture_3d"]},
                    {"minProperties": 4, "not": {"anyOf": [{"required": ["pick"]}, {"required": ["play"]}, {"required": ["capture_3d"]}]}}
                ]);
            }
            _ => {}
        }
    }
    tools.push(crate::discovery::search_tool());
    tools.push(crate::glb_inspect::tool());
    tools
}

/// Keep the legacy single-page list within its wire budget without removing
/// constraints or commands. References are local to this tool's input schema.
/// Full discovery and search keep their original inline field descriptions.
fn transaction_input(compact: bool) -> Value {
    let mut definitions = json!({});
    // Every byte of a name is paid at each use; the field that uses one says what it holds.
    let mut define = |name: &str, schema: Value| {
        if compact {
            definitions[name] = schema;
            json!({"$ref":format!("#/$defs/{name}")})
        } else {
            schema
        }
    };
    let id = define("id", decimal());
    let ids = define(
        "e",
        json!({"type":"array","minItems":1,"uniqueItems":true,"items":id}),
    );
    let cell = define("c", pair());
    // [x, y] in a 2D map and [x, y, z] in a 3D one. The map's space, which the schema cannot
    // see, decides; `position_arity` refuses the other.
    let position = define(
        "p",
        json!({"type":"array","items":{"type":"number"},"minItems":2,"maxItems":3}),
    );
    // What only a 2D map holds is placed by two.
    let mut flat = position.clone();
    flat["maxItems"] = json!(2);
    // Every edit needs its `op`, which is required once, on the list's items.
    // A paint and a fill take the same fields: one branch, either op.
    let tile = object_fields(
        json!({"op":{"enum":["tile.paint","tile.fill"]},"layer":string(),"cell":cell,"tile":integer()}),
        &["layer", "cell", "tile"],
    );
    // So do a set and a set in degrees, whose value is [yaw, pitch, roll].
    let set = object_fields(
        json!({"op":{"enum":["component.set","component.set_euler_yxz_deg"]},"entity":id,"component":string(),"field":string(),"value":{}}),
        &["entity", "component", "field", "value"],
    );
    let property = object_fields(
        json!({"op":{"const":"scene.property.set"},"field":string(),"value":{}}),
        &["field", "value"],
    );
    let remove_property = object_fields(
        json!({"op":{"const":"scene.property.remove"},"field":string()}),
        &["field"],
    );
    let terrain = object_fields(
        json!({"op":{"const":"terrain.paint"},"layer":string(),"cell":cell,"terrain":{"type":"integer","minimum":0,"maximum":65535}}),
        &["layer", "cell", "terrain"],
    );
    let spawn = object_fields(
        json!({"op":{"const":"entity.spawn"},"position":position,"name":string(),"prefab":string(),"components":{"type":"object"}}),
        &["position"],
    );
    let delete = object_fields(
        json!({"op":{"const":"entity.delete"},"entity":id}),
        &["entity"],
    );
    let remove_component = object_fields(
        json!({"op":{"const":"component.remove"},"entity":id,"component":string()}),
        &["entity", "component"],
    );
    let sprite = object_fields(
        json!({"op":{"const":"sprite.place"},"position":flat,"sprite":object(json!({"source":string(),"sheet":string(),"clip":string()}),&["source","sheet","clip"])}),
        &["position", "sprite"],
    );
    let tilemap = object_fields(
        json!({"op":{"const":"tilemap.place"},"position":flat,"tilemap":object(json!({"source":string(),"frame":{"type":"integer","minimum":0},"include_hidden":{"type":"boolean"}}),&["source","frame","include_hidden"])}),
        &["position", "tilemap"],
    );
    let use_slash = object_fields(json!({"op":{"const":"asset_paths.use_slash"}}), &[]);
    let group_move = object_fields(
        json!({"op":{"const":"entities.move"},"entities":ids,"delta":position}),
        &["entities", "delta"],
    );
    let group_delete = object_fields(
        json!({"op":{"const":"entities.delete"},"entities":ids}),
        &["entities"],
    );
    let tileset = object_fields(
        json!({"op":{"const":"layer.tileset.set"},"layer":string(),"path":{"type":["string","null"]}}),
        &["layer", "path"],
    );
    let edits = json!({"type":"array","minItems":1,"maxItems":MAX_BATCH_EDITS,"items":{"type":"object","required":["op"],"oneOf":[tile,terrain,spawn,delete,set,remove_component,property,remove_property,sprite,tilemap,use_slash,tileset,group_move,group_delete]}});
    let mut input = object(
        json!({"expected_revision":id,"label":{"type":"string","minLength":1,"maxLength":160},"edits":edits,"dry_run":{"type":"boolean"},"idempotency_key":{"type":"string","minLength":1,"maxLength":128}}),
        &["expected_revision", "label", "edits", "dry_run"],
    );
    if compact {
        input["$defs"] = definitions;
    }
    input
}

pub(crate) fn legacy_tools() -> Vec<Tool> {
    catalogue(transaction_input(true))
}

fn catalogue(transaction: Value) -> Vec<Tool> {
    // With no declared keys, additionalProperties:false already permits only {}.
    let none = json!({"type":"object","additionalProperties":false});
    let revision = object(
        json!({"expected_revision":decimal()}),
        &["expected_revision"],
    );
    let step = object(
        json!({"expected_revision":decimal(),"entry":decimal(),"cascade":{"type":"boolean"}}),
        &["expected_revision"],
    );
    let mut tools = vec![
        Tool {
            name: "crash_inspect",
            description: "Inspect captures.",
            access: Access::Read,
            input: object(
                json!({"id":{"type":"string","pattern":"^DBG-[0-9]{8}-[0-9A-HJKMNP-TV-Z]{6}$"}}),
                &[],
            ),
        },
        Tool {
            name: "animator_sample",
            description: "Sample animator.",
            access: Access::Read,
            input: object(
                json!({"entity":decimal(),"definition":{"type":"object"},"image":{"type":"boolean"},"region":{"type":"array","minItems":4,"maxItems":4,"items":{"type":"integer","minimum":0}},"ticks":{"type":"integer","minimum":1,"maximum":3600},"hz":{"type":"integer","minimum":1,"maximum":240},"inputs":{"type":"array","maxItems":512,"items":{"type":"object","properties":{"tick":{"type":"integer","minimum":1},"parameter":{"type":"string"},"value":{"oneOf":[{"type":"boolean"},{"type":"integer"},{"enum":["fire","clear"]}]}},"required":["tick","parameter","value"],"additionalProperties":false}}}),
                &["entity", "ticks"],
            ),
        },
        Tool {
            name: "game_frame",
            description: "Studio game frame PNG.",
            access: Access::Read,
            input: none.clone(),
        },
        Tool {
            name: "scene_export_targets",
            description: "Check host targets.",
            access: Access::Read,
            input: none.clone(),
        },
        Tool {
            name: "scene_export",
            description: "Build game.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({
                    "expected_revision": decimal(),
                    "target": {"enum": ["web", "linux", "windows", "macos"]},
                    "dry_run": {"type": "boolean"}
                }),
                &["expected_revision", "target"],
            ),
        },
        Tool {
            name: "scene_export_web",
            description: "Build web game.",
            access: Access::Write,
            input: revision.clone(),
        },
        Tool {
            name: "session_info",
            description: "Read or poll map session.",
            access: Access::Read,
            input: {
                let mut schema = object(json!({"since":string(),"epoch":string()}), &[]);
                schema["dependentRequired"] = json!({"since":["epoch"],"epoch":["since"]});
                schema
            },
        },
        Tool {
            name: "session_lease",
            description: "Manage map lease.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"op":{"enum":["acquire","release","break"]},"lease_id":decimal(),"dry_run":{"type":"boolean"}}),
                &["op", "dry_run"],
            ),
        },
        Tool {
            name: "scene_properties",
            description: "Read metadata schemas.",
            access: Access::Read,
            input: none.clone(),
        },
        Tool {
            name: "project_files",
            description: "List project files.",
            access: Access::Read,
            input: object(
                json!({"after":string(),"limit":{"type":"integer","minimum":1,"maximum":512}}),
                &[],
            ),
        },
        Tool {
            name: "project_file_edit",
            description: "Preview or edit files.",
            access: Access::PreviewOrWrite,
            input: object(
                {
                    let mut fields = engine_scene::ComponentRegistry::map_creation_fields();
                    let ops: Vec<_> = ["create", "rename", "move", "trash", "undo", "open"]
                        .into_iter()
                        .chain(engine_scene::map_creation::MapCreation::OPS)
                        .collect();
                    fields["expected_revision"] = decimal();
                    fields["dry_run"] = json!({"type":"boolean"});
                    fields["op"] = json!({"enum":ops});
                    for name in ["path", "new_name", "folder"] {
                        fields[name] = string();
                    }
                    fields
                },
                &["expected_revision", "dry_run", "op"],
            ),
        },
        Tool {
            name: "script_read",
            description: "Read file and draft.",
            access: Access::Read,
            input: object(json!({"path":string()}), &["path"]),
        },
        Tool {
            name: "scene_validate",
            description: "List scene problems.",
            access: Access::Read,
            input: none.clone(),
        },
        Tool {
            name: "scene_summary",
            description: "Read layers and IDs.",
            access: Access::Read,
            input: object(
                json!({"after_entity":decimal(),"limit":{"type":"integer","minimum":1,"maximum":256}}),
                &[],
            ),
        },
        Tool {
            name: "schema_describe",
            description: "Inspect components.",
            access: Access::Read,
            input: object(json!({"component":string()}), &[]),
        },
        Tool {
            name: "docs_search",
            description: "Search live docs.",
            access: Access::Read,
            input: object(json!({"query":string()}), &["query"]),
        },
        Tool {
            name: "entity_get",
            description: "Read overrides.",
            access: Access::Read,
            input: object(json!({"entity":decimal()}), &["entity"]),
        },
        Tool {
            name: "timeline_sample",
            description: "Scrub cutscene.",
            access: Access::Read,
            input: object(
                json!({"entity":decimal(),"tick":{"type":"integer","minimum":0,"maximum":36000}}),
                &["entity", "tick"],
            ),
        },
        Tool {
            name: "nav_path",
            description: "Find collision path.",
            access: Access::Read,
            input: nav_request(),
        },
        Tool {
            name: "tile_get",
            description: "Read tile.",
            access: Access::Read,
            input: object(json!({"layer":string(),"cell":pair()}), &["layer", "cell"]),
        },
        Tool {
            name: "transaction_apply",
            description: "Preview or edit map.",
            access: Access::PreviewOrWrite,
            input: transaction,
        },
        Tool {
            name: "playtest_bot_run",
            description: "Run test bot.",
            access: Access::Execute,
            input: object(
                json!({"scenario":{"enum":engine_playtest::SCENARIOS},"profile":{"type":"boolean"}}),
                &["scenario"],
            ),
        },
        Tool {
            name: "profile_get",
            description: "Read bot CPU timing.",
            access: Access::Read,
            input: object(
                json!({"run_id":decimal(),"first_frame":{"type":"integer","minimum":1,"maximum":600},"limit":{"type":"integer","minimum":1,"maximum":16}}),
                &["run_id"],
            ),
        },
        Tool {
            name: "history_list",
            description: "Read actor history.",
            access: Access::Read,
            input: none,
        },
        Tool {
            name: "undo",
            description: "Undo scene edits.",
            access: Access::Write,
            input: step.clone(),
        },
        Tool {
            name: "redo",
            description: "Redo scene edits.",
            access: Access::Write,
            input: step,
        },
        Tool {
            name: "scene_recover",
            description: "Recover autosave.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"expected_revision":decimal(),"dry_run":{"type":"boolean"}}),
                &["expected_revision", "dry_run"],
            ),
        },
        Tool {
            name: "scene_save",
            description: "Save map atomically.",
            access: Access::Write,
            input: revision,
        },
    ];
    tools.push(crate::accessibility::tool());
    tools.push(crate::net::tool());
    tools.extend(crate::ai::tools());
    tools.extend(crate::debugger::tools());
    tools.extend(crate::destruction::tools());
    tools.extend(crate::material::tools());
    tools.extend(crate::prefab::tools());
    tools.extend(crate::script::tools());
    tools.extend(crate::sprite::tools());
    tools.extend(crate::sound_loop::tools());
    tools.push(crate::upgrade::tool());
    let mut input = object(
        json!({
            "expected_revision": decimal(), "expected_view_revision": decimal(),
            "dry_run":{"type":"boolean"}, "ops":engine_scene::ComponentRegistry::viewport_ops_schema(),
            "pick":array(json!({"type":"number"}), 2)
        }),
        &[],
    );
    // Either an empty read, pick alone, or all four edit fields without pick.
    input["oneOf"] = json!([{"maxProperties":0},
        {"maxProperties":1,"required":["pick"]},
        {"minProperties":4,"not":{"required":["pick"]}}]);
    tools.push(Tool {
        name: "viewport",
        description: "Read or set map view.",
        access: Access::PreviewOrWrite,
        input,
    });
    tools
}

#[cfg(test)]
mod tier_tests {
    #[test]
    fn single_page_transaction_schema_expands_to_every_inline_constraint() {
        use serde_json::Value;

        // Resolve from the advertised inputSchema, never from a sibling tool
        // or the surrounding JSON-RPC response. Check nested refs as well.
        fn expand(root: &Value, value: &mut Value, depth: u8) {
            assert!(depth < 16, "recursive schema reference");
            if let Some(reference) = value.get("$ref").and_then(Value::as_str) {
                let path = reference.strip_prefix('#').unwrap();
                assert!(path.starts_with("/$defs/"));
                let mut target = root.pointer(path).expect("unresolved local type").clone();
                // Beside a reference, only a smaller limit on the same list: both apply.
                for (key, limit) in value.as_object().unwrap() {
                    if key != "$ref" {
                        assert_eq!(key, "maxItems");
                        assert!(limit.as_u64() < target[key].as_u64());
                        target[key] = limit.clone();
                    }
                }
                *value = target;
                expand(root, value, depth + 1);
            } else if let Some(fields) = value.as_object_mut() {
                for field in fields.values_mut() {
                    expand(root, field, depth + 1);
                }
            } else if let Some(items) = value.as_array_mut() {
                for item in items {
                    expand(root, item, depth + 1);
                }
            }
        }

        let compact = super::legacy_tools()
            .into_iter()
            .find(|tool| tool.name == "transaction_apply")
            .unwrap()
            .input;
        let mut inline = super::tools()
            .into_iter()
            .find(|tool| tool.name == "transaction_apply")
            .unwrap()
            .input;
        // Only the current catalogue offers the optional review argument.
        inline["properties"]
            .as_object_mut()
            .unwrap()
            .remove("review")
            .unwrap();
        assert_eq!(compact["$defs"].as_object().unwrap().len(), 4);
        let mut expanded = compact.clone();
        expanded.as_object_mut().unwrap().remove("$defs");
        expand(&compact, &mut expanded, 0);
        assert_eq!(expanded, inline);
        assert_eq!(super::named_values(&compact), super::named_values(&inline));
        assert!(compact.to_string().len() < inline.to_string().len());
    }

    #[test]
    fn each_tool_has_one_searchable_description() {
        let mut tools = super::tools();
        tools.extend(crate::progress::tools());
        let mut names = std::collections::BTreeSet::new();
        for &(name, details) in super::TOOL_DOCS {
            assert!(names.insert(name), "duplicate help for {name}");
            assert!(!details.trim().is_empty(), "empty help for {name}");
        }
        for tool in tools {
            assert!(names.remove(tool.name), "missing help for {}", tool.name);
        }
        assert!(names.is_empty(), "help without a tool: {names:?}");
    }

    /// The single-page `tools/list` keeps `debug_pins`' original signature, byte for byte, so it
    /// stays within its budget; the current catalogue adds trash, restore, undo and redo and
    /// their fields to it and changes nothing else.
    #[test]
    fn legacy_debug_pins_schema_is_unchanged_and_the_current_one_extends_it() {
        let pins = |tools: Vec<super::Tool>| {
            tools
                .into_iter()
                .find(|t| t.name == "debug_pins")
                .unwrap()
                .input
        };
        let legacy = pins(super::legacy_tools());
        assert_eq!(
            legacy.to_string(),
            r#"{"additionalProperties":false,"properties":{"category":{"enum":["visual","camera","collision","animation","ui","gameplay","perf"]},"dry_run":{"type":"boolean"},"entity":{"type":"string"},"expected_tick":{"type":"string"},"id":{"type":"string"},"ignore_scene_fingerprint":{"type":"boolean"},"note":{"maxLength":4096,"type":"string"},"op":{"enum":["list","read","create","edit","export_zip","verify_replay"]},"position":{"items":{"type":"number"},"maxItems":2,"minItems":2,"type":"array"},"source":{"enum":["studio_play","debug_session"]}},"required":["op"],"type":"object"}"#
        );
        let mut current = pins(super::tools());
        assert_eq!(
            current["properties"]["op"]["enum"],
            serde_json::json!([
                "list",
                "read",
                "create",
                "edit",
                "export_zip",
                "verify_replay",
                "trash",
                "restore",
                "undo",
                "redo"
            ])
        );
        let added = current["properties"].as_object_mut().unwrap();
        assert_eq!(
            added.remove("expected_pins_revision"),
            Some(super::decimal())
        );
        assert_eq!(added.remove("entry"), Some(super::decimal()));
        assert_eq!(
            added.remove("include_trashed"),
            Some(serde_json::json!({"type":"boolean"}))
        );
        current["properties"]["op"] = legacy["properties"]["op"].clone();
        assert_eq!(current, legacy);
    }

    /// `glb_inspect` and `capture_3d` open a model with the same loader, so the help of each lists
    /// every code the loader gives, with those of opening the file.
    #[test]
    fn the_help_lists_every_code_a_glb_is_refused_with() {
        use std::collections::BTreeSet;

        fn is_loader_code(word: &str) -> bool {
            ["glb_", "gltf_", "unsupported_gltf_"]
                .iter()
                .any(|prefix| word.starts_with(prefix))
                && word.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
                && word != "glb_inspect"
        }
        const OPENING: [&str; 5] = [
            "path_outside_project",
            "not_a_glb_file",
            "glb_not_found",
            "glb_not_regular_file",
            "glb_unreadable",
        ];
        let listed = |help: &'static str| -> BTreeSet<&'static str> {
            help.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '*'))
                .filter(|word| is_loader_code(word) || OPENING.contains(word) || *word == "gltf_*")
                .collect()
        };

        // Every code is a string literal in one of these files.
        let mut codes: BTreeSet<&str> = [
            include_str!("../../engine_mesh/src/gltf_loader.rs"),
            include_str!("../../engine_mesh/src/gltf_loader/authored.rs"),
            include_str!("../../engine_mesh/src/gltf_loader/inspect.rs"),
        ]
        .into_iter()
        .flat_map(|source| source.split('"'))
        .filter(|word| is_loader_code(word))
        .collect();
        let gltf: Vec<&str> = codes
            .iter()
            .copied()
            .filter(|code| code.starts_with("gltf_"))
            .collect();
        codes.extend(OPENING);

        let (_, _, reply) = super::OUTPUT_DOCS
            .iter()
            .find(|(tool, field, _)| (*tool, *field) == ("viewport", "renderer_3d"))
            .unwrap();
        for help in [super::tool_details("viewport").unwrap(), reply] {
            let mut found = listed(help);
            assert!(found.remove("gltf_*"));
            found.extend(&gltf);
            assert_eq!(found, codes);
        }

        // Only a report can be too large, or fail to be written.
        codes.extend(["glb_report_too_large", "glb_serialize_failed"]);
        assert_eq!(listed(super::tool_details("glb_inspect").unwrap()), codes);
    }

    #[test]
    fn legacy_viewport_schema_is_unchanged_and_the_current_one_extends_it() {
        let viewport = |tools: Vec<super::Tool>| {
            tools
                .into_iter()
                .find(|t| t.name == "viewport")
                .unwrap()
                .input
        };
        let legacy = viewport(super::legacy_tools());
        assert!(legacy["properties"].get("play").is_none());
        assert!(legacy["properties"].get("capture_3d").is_none());
        assert_eq!(
            legacy["properties"]["ops"],
            engine_scene::ComponentRegistry::viewport_ops_schema()
        );
        assert_eq!(legacy["oneOf"].as_array().unwrap().len(), 3);

        let mut current = viewport(super::tools());
        assert_eq!(
            current["properties"]["ops"],
            engine_scene::ComponentRegistry::current_viewport_ops_schema()
        );
        current["properties"]["ops"] = legacy["properties"]["ops"].clone();
        let play = current["properties"]
            .as_object_mut()
            .unwrap()
            .remove("play")
            .unwrap();
        assert_eq!(
            play["properties"]["ticks"]["maximum"],
            serde_json::json!(crate::embed::MAX_PLAY_STEP_TICKS)
        );
        let capture_3d = current["properties"]
            .as_object_mut()
            .unwrap()
            .remove("capture_3d")
            .unwrap();
        assert_eq!(
            capture_3d["properties"]["size"]["items"]["maximum"],
            serde_json::json!(crate::renderer3d::MAX_CAPTURE_3D_DIM)
        );
        assert_eq!(current["oneOf"].as_array().unwrap().len(), 5);
        current["oneOf"] = legacy["oneOf"].clone();
        assert_eq!(current, legacy);
    }

    /// Every destructive command is reachable through exactly one MCP tool, and every tool's
    /// destructive commands are on the shared list: neither can drift from the other.
    #[test]
    fn each_destructive_command_has_exactly_one_tool() {
        let tools = super::tools();
        for command in engine_scene::tier::DESTRUCTIVE_COMMANDS {
            let owners: Vec<_> = tools
                .iter()
                .filter(|t| super::destructive_commands(t.name).contains(&command.id))
                .map(|t| t.name)
                .collect();
            assert_eq!(owners.len(), 1, "{}: {owners:?}", command.id);
        }
        for tool in &tools {
            for id in super::destructive_commands(tool.name) {
                assert_eq!(
                    engine_scene::tier::of_change(id),
                    engine_scene::tier::Tier::Destructive,
                    "{id}"
                );
            }
        }
    }
}
