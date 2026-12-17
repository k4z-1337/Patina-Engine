//! An agent edits a prefab over MCP as a person does in Studio's prefab tab: `prefab_read`
//! opens the prefab's draft, `prefab_edit` changes it through the edit path the tab uses
//! (`engine_scene::drafts::PrefabDrafts::apply`), with dry run, a revision check, undo and
//! redo, and saves it only over the file it read. Each op gives the same prefab as Studio's
//! own on a twin project, and both saves write the same bytes; refusals carry stable codes;
//! the draft is counted as unsaved and carried by Files actions as Studio's is.
use super::Client;
use super::meadowbrook::{meadowbrook_copy, open};
use engine_editor::StudioState;
use engine_scene::drafts::PrefabOp;
use serde_json::{Value, json};
use std::path::Path;

const MAIN: &str = "scenes/meadowbrook.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";
pub(super) const CRATE: &str = "prefabs/crate.prefab.json";

/// Writes the crate prefab into the project at `root`: a collider, a behavior running the
/// guide script, a plugin's component and a key this Patina does not know.
pub(super) fn write_crate(root: &Path) -> Value {
    let v = json!({
        "schema_version": engine_scene::PREFAB_SCHEMA_VERSION,
        "prefab_id": "prop.crate",
        "display_name": "Crate",
        "category": "Props",
        "thumbnail": null,
        "components": {
            "engine.collider2d": {"offset": [0.0, 0.0], "size": [1.0, 1.0], "sensor": false},
            "patina.behavior": {"asset": GUIDE},
            "x.plugin": {"kept": [1, 2]}
        },
        "x_tool": {"made_by": "prefab-kit"}
    });
    std::fs::create_dir_all(root.join("prefabs")).unwrap();
    std::fs::write(root.join(CRATE), serde_json::to_string_pretty(&v).unwrap()).unwrap();
    v
}

fn read(c: &mut Client, path: &str) -> Value {
    c.call("prefab_read", json!({ "path": path }), true)
}

fn rev(draft: &Value) -> String {
    draft["revision"].as_str().unwrap().to_owned()
}

/// `prefab_edit` on CRATE at `revision` with `op` and its other arguments.
fn edit(c: &mut Client, revision: &str, op: &str, more: Value, ok: bool) -> Value {
    let mut args =
        json!({"path": CRATE, "expected_revision": revision, "dry_run": false, "op": op});
    for (k, v) in more.as_object().unwrap() {
        args[k] = v.clone();
    }
    c.call("prefab_edit", args, ok)
}

fn studio(root: &Path) -> StudioState {
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(root).unwrap();
    s.open_project_file(MAIN);
    s.open_project_file(CRATE);
    assert!(s.prefab_drafts.contains(CRATE), "{:?}", s.last_error_banner);
    s
}

fn studio_value(s: &StudioState) -> Value {
    serde_json::to_value(s.prefab_drafts.get(CRATE).unwrap().value()).unwrap()
}

fn file(root: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(root.join(CRATE)).unwrap()).unwrap()
}

/// Every op an agent sends gives the prefab Studio's tab gives for the same change on a twin
/// project, and both saves write the same bytes, keeping what this Patina does not know.
#[test]
fn an_agent_edits_a_prefab_as_studio_s_prefab_tab_does() {
    let (agent_project, person_project) = (meadowbrook_copy(), meadowbrook_copy());
    let (a, b) = (agent_project.path(), person_project.path());
    let original = write_crate(a);
    write_crate(b);
    let mut c = open(a, true);
    let mut s = studio(b);

    let tools = c.rpc("tools/list", json!({}));
    let names: Vec<_> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    assert!(names.contains(&"prefab_read") && names.contains(&"prefab_edit"));
    let tool = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "prefab_edit")
        .unwrap();
    let ops = tool["inputSchema"]["properties"]["op"]["enum"]
        .as_array()
        .unwrap();
    assert!(ops.contains(&json!("unset_field")));
    assert!(ops.contains(&json!("reload")));
    let doc = c.call("docs_search", json!({"query": "unset_field"}), true);
    assert!(doc.to_string().contains("prefab_edit"), "{doc}");
    let size = tools.to_string().len();
    assert!(size < 32768, "tools/list stays within its budget: {size}");
    let found = c.call("docs_search", json!({"query": "remove_component"}), true);
    assert!(
        found.to_string().contains("prefab_component_unavailable"),
        "{found}"
    );

    let mut draft = read(&mut c, CRATE);
    assert_eq!(draft["definition"], original);
    assert_eq!(
        (&draft["saved"], &draft["new_file"], &draft["recovered"]),
        (&json!(true), &json!(false), &json!(false))
    );
    let field = |value: Value| PrefabOp::Field {
        component: "engine.collider2d".into(),
        field: "sensor".into(),
        value,
    };
    let steps: Vec<(&str, Value, PrefabOp)> = vec![
        (
            "field",
            json!({"component": "engine.collider2d", "field": "sensor", "value": true}),
            field(json!(true)),
        ),
        (
            "display_name",
            json!({"text": "Big crate"}),
            PrefabOp::DisplayName("Big crate".into()),
        ),
        (
            "category",
            json!({"text": "Boxes"}),
            PrefabOp::Category("Boxes".into()),
        ),
        (
            "thumbnail",
            json!({"text": "art/crate.png"}),
            PrefabOp::Thumbnail(Some("art/crate.png".into())),
        ),
        (
            "add_component",
            json!({"component": "engine.name"}),
            PrefabOp::AddComponent("engine.name".into()),
        ),
        (
            "remove_component",
            json!({"component": "engine.name"}),
            PrefabOp::RemoveComponent("engine.name".into()),
        ),
        ("thumbnail", json!({"text": ""}), PrefabOp::Thumbnail(None)),
        ("undo", json!({}), PrefabOp::Undo),
        ("redo", json!({}), PrefabOp::Redo),
        ("undo", json!({}), PrefabOp::Undo),
    ];
    for (op, more, studio_op) in steps {
        // A dry run answers as the edit would, and changes nothing.
        let mut dry_args = json!({"path": CRATE, "expected_revision": rev(&draft),
            "dry_run": true, "op": op});
        for (k, v) in more.as_object().unwrap() {
            dry_args[k] = v.clone();
        }
        let dry = c.call("prefab_edit", dry_args, true);
        assert_eq!(
            read(&mut c, CRATE)["revision"],
            draft["revision"],
            "{op}: dry run"
        );
        let out = edit(&mut c, &rev(&draft), op, more, true);
        s.prefab_drafts
            .apply(CRATE, None, studio_op, &s.registry, None, false)
            .unwrap();
        assert_eq!(out["changed"], true, "{op}");
        assert_eq!(
            out["definition"], dry["definition"],
            "{op}: the dry run's answer"
        );
        assert_eq!(out["definition"], studio_value(&s), "{op}: as Studio's tab");
        assert_ne!(out["revision"], draft["revision"], "{op}");
        draft = out;
    }
    assert_eq!(draft["definition"]["thumbnail"], "art/crate.png");
    assert_eq!((&draft["undo"], &draft["redo"]), (&json!("6"), &json!("1")));

    // Refusals change nothing and say what to fix.
    let stale = edit(&mut c, "1", "undo", json!({}), false);
    assert_eq!(stale["code"], "revision_conflict", "{stale}");
    assert_eq!(stale["actual"], draft["revision"]);
    for (op, more, code) in [
        (
            "field",
            json!({"component": "engine.collider2d", "field": "sensor", "value": "yes"}),
            "prefab_field_invalid",
        ),
        (
            "field",
            json!({"component": "engine.collider2d", "field": "radius", "value": 1}),
            "prefab_field_unknown",
        ),
        (
            "remove_component",
            json!({"component": "x.plugin"}),
            "prefab_component_unavailable",
        ),
        (
            "add_component",
            json!({"component": "x.nope"}),
            "prefab_component_unknown",
        ),
        (
            "field",
            json!({"component": "engine.collider2d"}),
            "invalid_arguments",
        ),
    ] {
        let refused = edit(&mut c, &rev(&draft), op, more, false);
        assert_eq!(refused["code"], code, "{refused}");
    }
    assert_eq!(read(&mut c, CRATE)["revision"], draft["revision"]);
    let not_a_prefab = c.call("prefab_read", json!({"path": GUIDE}), false);
    assert_eq!(not_a_prefab["code"], "not_a_prefab");

    // Unsaved until saved; the save writes what Studio's save writes, byte for byte.
    let unsaved = c.call("unsaved_drafts", json!({}), true)["drafts"].clone();
    assert_eq!(unsaved[0]["kind"], "prefab", "{unsaved}");
    assert_eq!(unsaved[0]["path"], CRATE);
    assert_eq!(unsaved[0]["revision"], draft["revision"]);
    assert_eq!(file(a), original, "disk is untouched until a save");
    let saved = edit(&mut c, &rev(&draft), "save", json!({}), true);
    assert_eq!(
        (&saved["saved_as"], &saved["saved"]),
        (&json!("written"), &json!(true))
    );
    s.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert_eq!(s.last_error_banner, None);
    assert_eq!(
        std::fs::read(a.join(CRATE)).unwrap(),
        std::fs::read(b.join(CRATE)).unwrap()
    );
    let written = file(a);
    assert_eq!(written["components"]["engine.collider2d"]["sensor"], true);
    assert_eq!(
        written["x_tool"], original["x_tool"],
        "an unknown key is kept"
    );
    assert_eq!(
        written["components"]["x.plugin"],
        original["components"]["x.plugin"]
    );
    let again = edit(&mut c, &rev(&saved), "save", json!({}), true);
    assert_eq!(again["saved_as"], "unchanged");
    assert_eq!(
        c.call("unsaved_drafts", json!({}), true)["drafts"],
        json!([])
    );
}

/// A read-only session previews and is refused applying; a save is refused over a file
/// another program changed since the draft read it, and the file is left as that program
/// wrote it.
#[test]
fn a_prefab_save_never_writes_over_a_file_changed_since_it_was_read() {
    let project = meadowbrook_copy();
    let root = project.path();
    write_crate(root);
    let mut reader = open(root, false);
    let draft = read(&mut reader, CRATE);
    let refused = edit(
        &mut reader,
        &rev(&draft),
        "category",
        json!({"text": "Mine"}),
        false,
    );
    assert_eq!(refused["code"], "permission_denied");
    let dry = reader.call(
        "prefab_edit",
        json!({"path": CRATE, "expected_revision": rev(&draft), "dry_run": true,
            "op": "category", "text": "Mine"}),
        true,
    );
    assert_eq!(dry["definition"]["category"], "Mine");
    let refused = edit(&mut reader, &rev(&draft), "reload", json!({}), false);
    assert_eq!(refused["code"], "permission_denied");
    let peek = edit(
        &mut reader,
        &rev(&draft),
        "reload",
        json!({"dry_run": true}),
        true,
    );
    assert_eq!(peek["changed"], false);
    drop(reader);

    let mut c = open(root, true);
    let draft = read(&mut c, CRATE);
    // A thumbnail outside the project is kept as typed, and refused when saved.
    let outside = edit(
        &mut c,
        &rev(&draft),
        "thumbnail",
        json!({"text": "../x.png"}),
        true,
    );
    let refused = edit(&mut c, &rev(&outside), "save", json!({}), false);
    assert_eq!(refused["code"], "prefab_thumbnail_invalid", "{refused}");
    assert_eq!(refused["actual"], "../x.png");
    let draft = edit(&mut c, &rev(&outside), "undo", json!({}), true);
    let out = edit(
        &mut c,
        &rev(&draft),
        "category",
        json!({"text": "Mine"}),
        true,
    );
    let mut theirs = file(root);
    theirs["category"] = json!("Theirs");
    let text = serde_json::to_string_pretty(&theirs).unwrap();
    std::fs::write(root.join(CRATE), &text).unwrap();
    let refused = edit(&mut c, &rev(&out), "save", json!({}), false);
    assert_eq!(refused["code"], "prefab_changed_on_disk", "{refused}");
    assert_eq!(std::fs::read_to_string(root.join(CRATE)).unwrap(), text);
    assert_eq!(read(&mut c, CRATE)["saved"], false, "the draft is kept");
}

/// A Files rename of the script a held prefab runs re-points the draft as an unsaved,
/// undoable edit and leaves the prefab's file alone, as Studio's prefab tab does; renaming the
/// prefab carries its draft.
#[test]
fn files_actions_carry_a_held_prefab_draft() {
    let project = meadowbrook_copy();
    let root = project.path();
    let original = write_crate(root);
    let mut c = open(root, true);
    let draft = read(&mut c, CRATE);
    let file_edit = |c: &mut Client, op: Value| {
        let mut args = op;
        args["expected_revision"] = c.call("session_info", json!({}), true)["revision"].clone();
        args["dry_run"] = json!(false);
        c.call("project_file_edit", args, true)
    };
    let renamed = file_edit(
        &mut c,
        json!({"op": "rename", "path": GUIDE, "new_name": "host"}),
    );
    assert!(
        renamed["prefabs"]
            .as_array()
            .unwrap()
            .contains(&json!({"prefab": CRATE, "on_disk": false})),
        "{renamed}"
    );
    assert_eq!(file(root), original, "the prefab's file is untouched");
    let pointed = read(&mut c, CRATE);
    assert_eq!(
        pointed["definition"]["components"]["patina.behavior"]["asset"],
        "behaviors/host.pscript"
    );
    assert_eq!(pointed["saved"], false);
    let undone = edit(&mut c, &rev(&pointed), "undo", json!({}), true);
    assert_eq!(
        undone["definition"], original,
        "Undo in the prefab takes it back"
    );
    assert_ne!(rev(&undone), rev(&draft));

    file_edit(
        &mut c,
        json!({"op": "rename", "path": CRATE, "new_name": "box"}),
    );
    let moved = read(&mut c, "prefabs/box.prefab.json");
    assert_eq!(
        moved["revision"], undone["revision"],
        "the draft moved with its file"
    );
}

#[test]
fn unset_field_repairs_a_refused_save_without_losing_other_data() {
    let project = meadowbrook_copy();
    let root = project.path();
    let original = write_crate(root);
    let mut invalid = original.clone();
    invalid["components"]["engine.collider2d"]["x_extra"] = json!({"weight": 7});
    std::fs::write(root.join(CRATE), serde_json::to_vec(&invalid).unwrap()).unwrap();
    let mut c = open(root, true);
    let opened = read(&mut c, CRATE);
    let draft = edit(
        &mut c,
        &rev(&opened),
        "category",
        json!({"text":"Kept"}),
        true,
    );
    let refused = edit(&mut c, &rev(&draft), "save", json!({}), false);
    assert_eq!(refused["code"], "prefab_field_invalid");
    assert!(refused.to_string().contains("x_extra"));
    assert_eq!(file(root), invalid);
    let args = json!({"component":"engine.collider2d","field":"x_extra"});
    let mut preview = args.clone();
    preview["dry_run"] = json!(true);
    let dry = edit(&mut c, &rev(&draft), "unset_field", preview, true);
    assert_eq!(rev(&dry), rev(&draft));
    assert_eq!(read(&mut c, CRATE)["definition"], draft["definition"]);
    let fixed = edit(&mut c, &rev(&draft), "unset_field", args.clone(), true);
    assert_ne!(rev(&draft), rev(&fixed));
    assert_eq!(fixed["definition"], dry["definition"]);
    let stale = edit(&mut c, &rev(&draft), "unset_field", args.clone(), false);
    assert_eq!(stale["code"], "revision_conflict");
    let again = edit(&mut c, &rev(&fixed), "unset_field", args, true);
    assert_eq!(again["changed"], false);
    assert_eq!(rev(&again), rev(&fixed));
    let plugin = edit(
        &mut c,
        &rev(&fixed),
        "unset_field",
        json!({"component":"x.plugin","field":"kept"}),
        false,
    );
    assert_eq!(plugin["code"], "prefab_component_unavailable");
    let undone = edit(&mut c, &rev(&fixed), "undo", json!({}), true);
    assert_eq!(undone["definition"], draft["definition"]);
    let redone = edit(&mut c, &rev(&undone), "redo", json!({}), true);
    let saved = edit(&mut c, &rev(&redone), "save", json!({}), true);
    assert_eq!(saved["saved_as"], "written");
    let mut expected = original;
    expected["category"] = json!("Kept");
    assert_eq!(file(root), expected);
    let history = c.call("history_list", json!({}), true);
    let logged: Vec<_> = history["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| {
            a["label"]
                .as_str()
                .is_some_and(|s| s.contains("prefab unset_field"))
        })
        .collect();
    assert_eq!(logged.len(), 1);
    assert_eq!(logged[0]["tool"], "prefab_edit");
    assert_eq!(logged[0]["tier"], "write");
    assert!(logged[0]["actor"].is_string());
}

#[test]
fn formatting_only_conflict_requires_reload_then_undo_can_restore_edits() {
    let project = meadowbrook_copy();
    let root = project.path();
    let path = root.join(CRATE);
    let original = write_crate(root);
    let mut c = open(root, true);
    let opened = read(&mut c, CRATE);
    let draft = edit(
        &mut c,
        &rev(&opened),
        "category",
        json!({"text":"Mine"}),
        true,
    );
    // An equal-length whitespace edit cannot be spotted by size or JSON equality.
    let bytes = std::fs::read_to_string(&path).unwrap();
    let formatted = bytes.replacen(": ", ":\t", 1);
    assert_ne!(bytes, formatted);
    assert_eq!(bytes.len(), formatted.len());
    std::fs::write(&path, &formatted).unwrap();
    for dry in [false, true] {
        let error = edit(&mut c, &rev(&draft), "save", json!({"dry_run":dry}), false);
        assert_eq!(error["code"], "prefab_changed_on_disk");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), formatted);
    }
    let stale = edit(&mut c, &rev(&opened), "reload", json!({}), false);
    assert_eq!(stale["code"], "revision_conflict");
    let preview = edit(
        &mut c,
        &rev(&draft),
        "reload",
        json!({"dry_run":true}),
        true,
    );
    assert_eq!(preview["definition"], original);
    assert_eq!(preview["saved"], true);
    assert_eq!(rev(&preview), rev(&draft));
    assert_eq!(read(&mut c, CRATE)["definition"], draft["definition"]);
    let conflict = edit(
        &mut c,
        &rev(&draft),
        "save",
        json!({"dry_run": true}),
        false,
    );
    assert_eq!(conflict["code"], "prefab_changed_on_disk");
    let reloaded = edit(&mut c, &rev(&draft), "reload", json!({}), true);
    assert_eq!(reloaded["definition"], original);
    assert_eq!(reloaded["saved"], true);
    assert_ne!(rev(&reloaded), rev(&draft));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), formatted);
    let again = edit(&mut c, &rev(&reloaded), "reload", json!({}), true);
    assert_eq!(again["changed"], false);
    assert_eq!(rev(&reloaded), rev(&again));
    let undo = edit(&mut c, &rev(&reloaded), "undo", json!({}), true);
    assert_eq!(undo["definition"], draft["definition"]);
    assert_eq!(undo["saved"], false);
    let saved = edit(&mut c, &rev(&undo), "save", json!({}), true);
    assert_eq!(saved["saved_as"], "written");
    assert_eq!(file(root), draft["definition"]);
    let history = c.call("history_list", json!({}), true);
    assert_eq!(
        history["actions"]
            .to_string()
            .matches("prefab reload")
            .count(),
        1
    );
}

#[test]
fn undo_trash_restores_the_unsaved_prefab_and_its_own_history() {
    let project = meadowbrook_copy();
    let root = project.path();
    let file = root.join(CRATE);
    let original = write_crate(root);
    let bytes = std::fs::read(&file).unwrap();
    let mut c = open(root, true);
    let before = read(&mut c, CRATE);
    let mine = edit(
        &mut c,
        &rev(&before),
        "category",
        json!({"text":"Not on disk"}),
        true,
    );
    let action = |c: &mut Client, op: &str, dry: bool, ok: bool| {
        let revision = c.call("session_info", json!({}), true)["revision"].clone();
        let mut args = json!({"op":op, "expected_revision":revision, "dry_run":dry});
        if op == "trash" {
            args["path"] = json!(CRATE);
        }
        c.call("project_file_edit", args, ok)
    };
    action(&mut c, "trash", true, true);
    assert_eq!(rev(&read(&mut c, CRATE)), rev(&mine));
    action(&mut c, "trash", false, true);
    assert!(!file.exists());
    assert_eq!(
        c.call("unsaved_drafts", json!({}), true)["drafts"],
        json!([])
    );
    action(&mut c, "undo", true, true);
    assert!(!file.exists());
    action(&mut c, "undo", false, true);
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
    let restored = read(&mut c, CRATE);
    assert_eq!(restored["definition"], mine["definition"]);
    assert_eq!(restored["saved"], false);
    assert_eq!(restored["undo"], mine["undo"]);
    let back = edit(&mut c, &rev(&restored), "undo", json!({}), true);
    assert_eq!(back["definition"], original);
    assert_eq!(back["saved"], true);
    action(&mut c, "trash", false, true);
    action(&mut c, "undo", false, true);
    assert_eq!(read(&mut c, CRATE)["saved"], true);
}

/// The file an agent's session resolves `prop.crate` to, among `files` that all define it:
/// it opens that one and refuses each other, naming it (`prefab_id_duplicate`, `expected`).
fn session_source(c: &mut Client, files: &[&str]) -> String {
    let mut opened = Vec::new();
    let mut named = Vec::new();
    for path in files {
        let r = c.rpc(
            "tools/call",
            json!({"name": "prefab_read", "arguments": {"path": path}}),
        );
        let data = &r["result"]["structuredContent"];
        if r["result"]["isError"] == json!(true) {
            assert_eq!(data["code"], "prefab_id_duplicate", "{r}");
            assert_eq!(data["actual"], json!(path), "{r}");
            named.push(data["expected"].as_str().unwrap().to_owned());
        } else {
            opened.push((*path).to_owned());
        }
    }
    // A session that has not listed the winning file yet still names it.
    assert!(opened.len() <= 1, "{opened:?} opened");
    let source = opened.pop().unwrap_or_else(|| named[0].clone());
    assert!(named.iter().all(|n| *n == source), "{named:?} vs {source}");
    source
}

/// Of the project files sharing a prefab ID, the last in path order supplies the map's
/// defaults: in a fresh registry (what export and a new session build), in Studio and in an
/// agent's session, whatever each loaded before (Peter, hub #3097). An earlier copy is shadowed
/// and refused when opened, in both hosts in the same words, and nothing is written. A later
/// copy takes over at each host's next scan (a file action rescans), and a rename that
/// changes the order moves the defaults with it, in Studio and over MCP.
#[test]
fn duplicate_prefab_ids_resolve_to_the_last_file_in_path_order_on_every_host() {
    use engine_scene::file_ops::ProjectFileHost;
    const EARLY: &str = "prefabs/a_copy.prefab.json";
    const LATE: &str = "prefabs/zz_copy.prefab.json";
    let project = meadowbrook_copy();
    let root = project.path();
    let first = write_crate(root);
    let copy = |name: &str| {
        let mut v = first.clone();
        v["display_name"] = json!(name);
        serde_json::to_vec_pretty(&v).unwrap()
    };
    let fresh = || {
        let mut registry = engine_scene::PrefabRegistry::new();
        let warnings = registry.load_project_prefabs(root);
        let name = registry.get("prop.crate").unwrap().display_name.clone();
        (name, warnings)
    };
    let studio_name = |s: &StudioState| s.prefabs.get("prop.crate").unwrap().display_name.clone();

    // A copy that sorts earlier is shadowed everywhere.
    std::fs::write(root.join(EARLY), copy("Early crate")).unwrap();
    let mut s = studio(root);
    let mut c = open(root, true);
    let bytes = || [CRATE, EARLY].map(|p| std::fs::read(root.join(p)).unwrap());
    let before = bytes();
    let (name, warnings) = fresh();
    assert_eq!(name, "Crate");
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    for part in ["prop.crate", CRATE, EARLY] {
        assert!(warnings[0].contains(part), "{warnings:?}");
    }
    assert_eq!(studio_name(&s), "Crate");
    assert_eq!(session_source(&mut c, &[CRATE, EARLY]), CRATE);
    let refused = c.call("prefab_read", json!({"path": EARLY}), false);
    assert_eq!(refused["code"], "prefab_id_duplicate");
    assert_eq!(refused["expected"], CRATE);
    assert_eq!(refused["message"], json!(warnings[0]));
    s.open_project_file(EARLY);
    assert!(!s.prefab_drafts.contains(EARLY));
    let banner = s
        .last_error_banner
        .clone()
        .expect("Studio refuses the shadowed file");
    assert!(banner.contains(&warnings[0]), "{banner}");
    assert_eq!(bytes(), before, "a refusal writes nothing");

    // The mirror: a copy that sorts later takes over at the next scan, for the hosts that
    // loaded the crate first and for new ones.
    std::fs::write(root.join(LATE), copy("Late crate")).unwrap();
    let (name, warnings) = fresh();
    assert_eq!(name, "Late crate");
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    for (warning, shadowed) in warnings.iter().zip([EARLY, CRATE]) {
        assert!(
            warning.contains(LATE) && warning.contains(shadowed),
            "{warning}"
        );
    }
    s.reload_prefabs();
    assert_eq!(studio_name(&s), "Late crate");
    // The crate tab Studio still holds saves its own file, not the map's defaults.
    s.prefabs
        .register_project_draft(CRATE, serde_json::from_value(first.clone()).unwrap());
    assert_eq!(studio_name(&s), "Late crate");
    assert_eq!(
        session_source(&mut open(root, false), &[EARLY, CRATE, LATE]),
        LATE
    );
    let rename = |c: &mut Client, path: &str, name: &str| {
        let revision = c.call("session_info", json!({}), true)["revision"].clone();
        c.call(
            "project_file_edit",
            json!({"op": "rename", "path": path, "new_name": name,
                "expected_revision": revision, "dry_run": false}),
            true,
        );
    };
    // The long-running session's own file action rescans it. (The crate draft it already
    // holds stays open, as a Studio tab does; saving it cannot change the defaults.)
    rename(&mut c, EARLY, "b_copy");
    let b = "prefabs/b_copy.prefab.json";
    assert_eq!(session_source(&mut c, &[b]), LATE);

    // Renaming the late copy so it sorts first hands the defaults back to the crate. One
    // session at a time holds the project for writing.
    drop(c);
    let mut other = open(root, true);
    rename(&mut other, LATE, "0_copy");
    let front = "prefabs/0_copy.prefab.json";
    assert_eq!(session_source(&mut other, &[front, b, CRATE]), CRATE);
    assert_eq!(fresh().0, "Crate");
    rename(&mut other, b, "c_copy");
    drop(other);
    let c_copy = "prefabs/c_copy.prefab.json";
    assert_eq!(
        session_source(&mut open(root, false), &[c_copy, CRATE]),
        CRATE
    );
    s.reload_prefabs();
    assert_eq!(studio_name(&s), "Crate");
    // Studio's own rename rescans too: the crate moves to the front, and the last copy wins.
    s.rename_project_file(CRATE, "00_crate").unwrap();
    assert_eq!(studio_name(&s), "Early crate");
    assert_eq!(fresh().0, "Early crate");
    let renamed = "prefabs/00_crate.prefab.json";
    assert_eq!(
        session_source(&mut open(root, false), &[renamed, front, c_copy]),
        c_copy
    );
}
