//! `scene_validate` and Studio's Problems list report an entity whose script is present but
//! does not compile, alike, with a stable code, the entity, the script's path and the compiler's
//! diagnostic. Studio judges a script it holds by its copy, as its Play does; MCP judges the
//! project's file, as export does. Validation reports; it refuses and writes nothing. Studio's
//! Play refuses a script file it could not load (one that is not UTF-8 text) in validation's
//! and export's words, never as missing, and its Files panel lists such a file as present, as
//! MCP's `project_files` does. Opening such a file, from the Files panel or the Inspector,
//! adding a starter template over it, or switching to a Script tab for it that Studio holds no
//! copy of, refuses in validation's words and makes up no draft. Once fixed outside Studio, it
//! opens from Files, shows on its Script tab, and a starter template at its path attaches it,
//! with the file's own text. Files' "Make an editable copy in Scripts" does the same for its
//! copy's path, and opens a copy Studio holds as held. A refused "Open beside Map" leaves the
//! layout as it was. The Inspector opens a backslash-separated path as the script its `/` path
//! names, and a script fixed outside Studio with the file's own text; its behavior card judges
//! a backslash-separated asset as that script. Play refuses every asset validation refuses
//! (backslashes, absolute, outside the project, ...) in validation's words, never as missing.
//! "Open beside Map" on a script with no file leaves the split as it was. Saving never writes a
//! clean held copy over its own file once that file has stopped being text, however Save Scene
//! As spells the project's root. Opening a project lists a script named through a spelling
//! validation refuses (`..`, absolute, a `.` or empty segment) as Missing, whatever is outside
//! the project; a real file the project's scan lists keeps its mark. Opening a project picks
//! its manifest's default scene only by plain names, inside the project and as a file, as MCP
//! confines one.
use super::Client;
use super::meadowbrook::open;
use super::rename_prefab_references::{GUIDE, KIT, MAIN, with_prefabs};
#[cfg(unix)]
use engine_editor::ProjectItemKind;
use engine_editor::{BehaviorTemplateKind, StudioState};
use engine_scene::SceneEntityId;
use engine_scene::preview::{SCRIPT_UNCOMPILABLE, ValidationProblem};
use serde_json::{Value, json};
use std::path::Path;

const BROKEN: &str = "object Broken\n  on oops(\nend\n";
const OTHER: &str = "behaviors/other.pscript";

pub(super) fn studio(root: &Path) -> StudioState {
    let mut s = StudioState::new_with_sample();
    s.open_project_directory(root).unwrap();
    s.open_project_file(MAIN);
    s
}

/// Studio's problems as `scene_validate` reports them.
pub(super) fn studio_problems(s: &StudioState) -> Vec<Value> {
    s.problems.iter().map(as_json).collect()
}

fn as_json(p: &ValidationProblem) -> Value {
    let mut out = json!({
        "severity": p.severity.as_str(),
        "message": p.message,
        "entity": p.entity.map(|id| id.0.to_string()),
        "asset_ref": p.asset_ref,
    });
    if let Some(code) = p.code {
        out["code"] = json!(code);
    }
    // Studio offers the same fix on this problem, as its Problems-list button.
    if p.code == Some(engine_scene::preview::ASSET_PATH_BACKSLASH) {
        out["fix"] = json!({"tool": "transaction_apply", "label": engine_scene::asset_paths::LABEL,
            "edits": [{"op": "asset_paths.use_slash"}]});
    }
    if let Some(d) = &p.diagnostic {
        out["diagnostic"] =
            json!({"code": d.code, "title": d.title, "line": d.line, "column": d.column});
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

pub(super) fn mcp_problems(c: &mut Client) -> Vec<Value> {
    c.call("scene_validate", json!({}), true)["problems"]
        .as_array()
        .unwrap()
        .clone()
}

/// The uncompilable-script problems among `problems`, as (entity, script, diagnostic).
fn uncompilable(problems: &[Value]) -> Vec<(String, String, Value)> {
    problems
        .iter()
        .filter(|p| p["code"] == SCRIPT_UNCOMPILABLE)
        .map(|p| {
            assert_eq!(p["severity"], "error", "{p}");
            (
                p["entity"].as_str().unwrap().to_owned(),
                p["asset_ref"].as_str().unwrap().to_owned(),
                p["diagnostic"].clone(),
            )
        })
        .collect()
}

/// `BROKEN`'s first error: its handler's `(` left open, told where the `)` was expected (item
/// 177; before, the `)` was skipped silently, and its first error was the object left open).
fn ps0001() -> Value {
    json!({"code": "PS0001", "title": "Expected `)`", "line": 2, "column": 11})
}

pub(super) fn export_error(c: &mut Client) -> Option<String> {
    let out = c.rpc(
        "tools/call",
        json!({"name":"scene_export","arguments":{"expected_revision":"0","target":"web","dry_run":true}}),
    );
    out["result"]["structuredContent"]["message"]
        .as_str()
        .map(str::to_owned)
}

/// Studio's copy of `GUIDE` set to `text`, unsaved.
fn hold(s: &mut StudioState, text: &str) {
    let registry = s.scripts.drafts.behavior_registry.clone();
    s.scripts
        .drafts
        .documents
        .get_mut(GUIDE)
        .unwrap()
        .set_source(text.to_owned(), &registry);
    s.scripts.recompile_all_package();
    s.refresh_validation();
}

/// One broken script used by Rowan (#2) and by the kit's instance (#12) is reported on both,
/// alike, with the compiler's code and location; Play and export refuse the same script.
#[test]
fn an_uncompilable_script_is_reported_alike_on_every_entity_using_it() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(
        uncompilable(&mcp),
        [
            ("2".to_owned(), GUIDE.to_owned(), ps0001()),
            ("12".to_owned(), GUIDE.to_owned(), ps0001()),
        ]
    );
    assert_eq!(mcp.len(), 2, "{mcp:?}");
    let mut s = studio(&root);
    assert_eq!(studio_problems(&s), mcp, "the same problems, word for word");
    let play = s.start_play().unwrap_err().to_string();
    assert!(play.contains("line 2") && play.contains("PS0001"), "{play}");
    let export = export_error(&mut c).unwrap();
    assert!(
        export.contains(GUIDE) && export.contains("line 2: PS0001"),
        "{export}"
    );
}

#[test]
fn a_prefab_instance_whose_script_does_not_compile_is_reported_on_the_instance() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(OTHER), BROKEN).unwrap();
    let text = std::fs::read_to_string(root.join(KIT))
        .unwrap()
        .replace(GUIDE, OTHER);
    std::fs::write(root.join(KIT), text).unwrap();
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(
        uncompilable(&mcp),
        [("12".to_owned(), OTHER.to_owned(), ps0001())]
    );
    assert_eq!(studio_problems(&studio(&root)), mcp);
}

/// Two broken scripts are both reported: one does not hide the other.
#[test]
fn every_broken_script_is_reported_not_only_the_first() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    std::fs::write(root.join(OTHER), "object Other\n  on interact(\nend\n").unwrap();
    let text = std::fs::read_to_string(root.join(KIT))
        .unwrap()
        .replace(GUIDE, OTHER);
    std::fs::write(root.join(KIT), text).unwrap();
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    let found: Vec<(String, String)> = uncompilable(&mcp)
        .into_iter()
        .map(|(e, s, _)| (e, s))
        .collect();
    assert_eq!(
        found,
        [
            ("2".to_owned(), GUIDE.to_owned()),
            ("12".to_owned(), OTHER.to_owned())
        ]
    );
    assert_eq!(studio_problems(&studio(&root)), mcp);
}

/// A script that is not UTF-8 text cannot be compiled: export refuses it, and validation says
/// why, with no compiler location.
#[test]
fn a_script_that_is_not_text_is_reported_as_not_compiling() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(GUIDE), [0xffu8, 0xfe, b'o', b'b']).unwrap();
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    let not_text = json!({"code": null, "title": format!("{GUIDE} is not UTF-8 text"),
        "line": null, "column": null});
    assert_eq!(
        uncompilable(&mcp),
        [
            ("2".to_owned(), GUIDE.to_owned(), not_text.clone()),
            ("12".to_owned(), GUIDE.to_owned(), not_text),
        ]
    );
    assert_eq!(studio_problems(&studio(&root)), mcp);
    assert_eq!(
        export_error(&mut c).unwrap(),
        format!("{GUIDE} is not UTF-8 text")
    );
}

/// Every file under `root`, with its bytes, but the MCP session's own lock.
pub(super) fn files(root: &Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if !path.ends_with(".patina-mcp.lock") {
                out.insert(path.clone(), std::fs::read(&path).unwrap());
            }
        }
    }
    out
}

pub(super) const NOT_TEXT: [u8; 4] = [0xff, 0xfe, b'o', b'b'];

/// The kit's instance (#12) alone uses `GUIDE`: Rowan (#2) uses a good copy of it elsewhere.
fn instance_only(root: &Path) {
    std::fs::copy(root.join(GUIDE), root.join(OTHER)).unwrap();
    let mut v: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
    v["entities"]["2"]["components"]["patina.behavior"]["asset"] = json!(OTHER);
    std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
}

/// Studio's Play refuses a script that is there but is not UTF-8 text in the words validation
/// and export use for it, never as missing, whether a map entity and a prefab instance share it
/// or only the instance uses it. Validation reports it once per entity, alike in both hosts.
/// Validating and starting Play write nothing, and fixing the file and reopening clears it
/// everywhere.
#[test]
fn play_refuses_a_script_that_is_not_text_in_validation_and_exports_words() {
    for (case, entities) in [("shared", &["2", "12"][..]), ("instance only", &["12"])] {
        let (_p, root) = with_prefabs();
        if entities.len() == 1 {
            instance_only(&root);
        }
        let good = std::fs::read(root.join(GUIDE)).unwrap();
        std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
        let reason = format!("{GUIDE} is not UTF-8 text");
        let before = files(&root);

        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        let found: Vec<_> = uncompilable(&mcp)
            .into_iter()
            .map(|(e, _, d)| (e, d))
            .collect();
        let not_text = json!({"code": null, "title": reason, "line": null, "column": null});
        let expected: Vec<_> = entities
            .iter()
            .map(|e| ((*e).to_owned(), not_text.clone()))
            .collect();
        assert_eq!(found, expected, "{case}");
        assert_eq!(mcp.len(), entities.len(), "{case}: one problem each");
        assert_eq!(
            export_error(&mut c).as_deref(),
            Some(reason.as_str()),
            "{case}"
        );

        let mut s = studio(&root);
        assert_eq!(studio_problems(&s), mcp, "{case}");
        let play = s.start_play().unwrap_err();
        assert!(
            matches!(&play, engine_scene::SceneSdkError::ValidationFailed { field, reason: why, .. }
                if field == "asset" && *why == reason),
            "{case}: {play}"
        );
        let banner = format!("Play didn't start: {reason}");
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(banner.as_str()),
            "{case}"
        );
        assert_eq!(
            s.scripts.blocked_play_banner.as_deref(),
            Some(banner.as_str())
        );
        assert!(s.pie.is_none(), "{case}: Play did not start");
        assert!(
            s.console
                .iter()
                .any(|e| format!("{:?}", e.level) == "Error" && e.text == banner),
            "{case}: logged"
        );
        assert!(!play.to_string().contains("missing"), "{case}: {play}");
        assert_eq!(files(&root), before, "{case}: nothing written");

        drop(c);
        std::fs::write(root.join(GUIDE), &good).unwrap();
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{case}: fixed");
        assert_eq!(export_error(&mut c), None, "{case}: fixed");
        let mut s = studio(&root);
        assert_eq!(studio_problems(&s), Vec::<Value>::new(), "{case}: fixed");
        s.start_play().unwrap();
    }
}

/// Play refuses a behavior asset separated by backslashes in validation's own words (the invalid
/// `patina.behavior.asset` Problems, MCP's `scene_validate` and export report), never as
/// missing, whatever its `/` spelling names: a valid script, one that does not compile, one with
/// no file, one Studio could not load, held with unsaved edits, an outside path with
/// backslashes, and a drive letter. It used to call each "missing", even with the file there.
/// No session starts; the banner is said and logged; the tabs, selection and held copies are
/// kept; nothing is written. The `/` spelling of a valid script, an uncompilable one, one with
/// no file and one Studio cannot load keeps its own result. MCP has no Play for a project's
/// map; `playtest_bot_run` runs only built-in fixtures.
#[test]
fn play_refuses_a_backslash_asset_in_validations_words() {
    const BACKSLASH: &str = "behaviors\\guide.pscript";
    for (case, asset) in [
        ("a valid script", BACKSLASH),
        ("an uncompilable script", BACKSLASH),
        ("a script with no file", BACKSLASH),
        ("a script Studio cannot load", BACKSLASH),
        ("a held script with unsaved edits", BACKSLASH),
        ("an outside path", "..\\guide.pscript"),
        ("a drive letter", "C:\\project\\behaviors\\guide.pscript"),
    ] {
        let (_q, root) = with_prefabs();
        let scene = std::fs::read_to_string(root.join(MAIN)).unwrap();
        let named = serde_json::to_string(asset).unwrap();
        std::fs::write(
            root.join(MAIN),
            scene.replace(&format!("\"{GUIDE}\""), &named),
        )
        .unwrap();
        match case {
            "an uncompilable script" => std::fs::write(root.join(GUIDE), BROKEN).unwrap(),
            "a script with no file" => std::fs::remove_file(root.join(GUIDE)).unwrap(),
            "a script Studio cannot load" => std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap(),
            _ => {}
        }
        let mut s = studio(&root);
        if case == "a held script with unsaved edits" {
            hold(&mut s, "object Guide\nend\n");
        }
        let behavior = &s.doc.entities[&SceneEntityId(2)].components["patina.behavior"];
        assert_eq!(
            behavior["asset"],
            json!(asset),
            "{case}: the scene's spelling"
        );
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(studio_problems(&s), mcp, "{case}");
        let invalid: Vec<&Value> = mcp.iter().filter(|p| p["entity"] == "2").collect();
        assert_eq!(invalid.len(), 1, "{case}: {mcp:?}");
        let reason = invalid[0]["message"].as_str().unwrap().to_owned();
        assert!(
            reason.starts_with("Invalid value for `patina.behavior.asset`: "),
            "{reason}"
        );
        let export = export_error(&mut c).unwrap();
        assert!(
            export.contains("invalid sprite asset path"),
            "{case}: {export}"
        );

        s.open_project_file(OTHER);
        let held: Vec<(String, String, bool)> = s
            .scripts
            .drafts
            .documents
            .iter()
            .map(|(k, d)| (k.clone(), d.source.clone(), d.is_dirty()))
            .collect();
        let layout = (
            s.files.open_tabs.clone(),
            s.files.active_tab,
            s.scripts.active_script.clone(),
            s.selected_entity,
        );
        let before = files(&root);
        let play = s.start_play().unwrap_err().to_string();
        assert_eq!(play, reason, "{case}: validation's words");
        assert!(!play.contains("missing"), "{case}: {play}");
        let banner = format!("Play didn't start: {reason}");
        assert_eq!(s.last_error_banner.as_deref(), Some(banner.as_str()));
        assert_eq!(
            s.scripts.blocked_play_banner.as_deref(),
            Some(banner.as_str())
        );
        assert!(
            s.console
                .iter()
                .any(|e| format!("{:?}", e.level) == "Error" && e.text == banner),
            "{case}: logged"
        );
        assert!(s.pie.is_none(), "{case}: no session");
        let held_after: Vec<(String, String, bool)> = s
            .scripts
            .drafts
            .documents
            .iter()
            .map(|(k, d)| (k.clone(), d.source.clone(), d.is_dirty()))
            .collect();
        assert_eq!(held_after, held, "{case}: held copies kept");
        assert_eq!(
            (
                s.files.open_tabs.clone(),
                s.files.active_tab,
                s.scripts.active_script.clone(),
                s.selected_entity,
            ),
            layout,
            "{case}: tabs and selection kept"
        );
        assert_eq!(files(&root), before, "{case}: nothing written");
        assert_eq!(studio_problems(&s), mcp, "{case}: validation unchanged");
        assert_eq!(
            export_error(&mut c).unwrap(),
            export,
            "{case}: export unchanged"
        );
    }

    // The `/` spelling keeps its results: a valid script starts; the others keep their words.
    for case in ["valid", "uncompilable", "no file", "cannot load"] {
        let (_q, root) = with_prefabs();
        match case {
            "uncompilable" => std::fs::write(root.join(GUIDE), BROKEN).unwrap(),
            "no file" => std::fs::remove_file(root.join(GUIDE)).unwrap(),
            "cannot load" => std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap(),
            _ => {}
        }
        let mut s = studio(&root);
        let play = s.start_play().map(|_| ()).map_err(|e| e.to_string());
        match case {
            "valid" => assert_eq!(play, Ok(())),
            "uncompilable" => assert!(play.unwrap_err().contains("line 2 has an error (PS0001)")),
            "no file" => assert!(
                play.unwrap_err()
                    .ends_with(&format!("`{GUIDE}` (attached to #2) is missing."))
            ),
            _ => assert!(play.unwrap_err().ends_with("is not UTF-8 text")),
        }
    }
}

/// Play refuses every behavior asset the component's own validation refuses, in validation's
/// words (the invalid `patina.behavior.asset` Problems and MCP's `scene_validate` report, and
/// export refuses), never as missing: an absolute path and a `..` path each naming a valid
/// script that exists outside the project, `.` and empty segments naming the project's own
/// script, a drive letter and a colon written with `/`, a control character, and an over-long
/// path. It used to call each "missing". No session starts, so the outside script is never run
/// (Studio holds no copy of it); the banner is said and logged; the tabs, selection and held
/// copies are kept; nothing is written, inside the project or out. The neighbours keep their
/// results: an empty asset (which that validation accepts) is missing, as validation's "no
/// script" says; an asset that is not a string is refused in validation's words, as before; a
/// behavior with no asset plays the guide it falls back to, as before.
#[test]
fn play_refuses_every_asset_validation_refuses_in_its_words() {
    const OUTSIDE: &str =
        "object Outside\n  on interact(player)\n    say \"outside\" to player\n  end\nend\n";
    let set_asset = |root: &Path, asset: Option<Value>| {
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        let behavior = &mut v["entities"]["2"]["components"]["patina.behavior"];
        match asset {
            Some(asset) => behavior["asset"] = asset,
            None => drop(behavior.as_object_mut().unwrap().remove("asset")),
        }
        std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
    };
    for case in [
        "absolute, naming a script outside the project",
        "`..`, naming a script outside the project",
        "a `.` segment",
        "an empty segment",
        "a drive letter",
        "a colon",
        "a control character",
        "over-long",
    ] {
        let (_q, root) = with_prefabs();
        let outside = tempfile::tempdir_in(root.parent().unwrap()).unwrap();
        std::fs::write(outside.path().join("outside.pscript"), OUTSIDE).unwrap();
        let sibling = outside.path().file_name().unwrap().to_str().unwrap();
        let asset = match case {
            "absolute, naming a script outside the project" => {
                format!("{}/outside.pscript", outside.path().display())
            }
            "`..`, naming a script outside the project" => format!("../{sibling}/outside.pscript"),
            "a `.` segment" => format!("./{GUIDE}"),
            "an empty segment" => GUIDE.replace('/', "//"),
            "a drive letter" => format!("C:/project/{GUIDE}"),
            "a colon" => GUIDE.replace("guide", "gu:ide"),
            "a control character" => GUIDE.replace("guide", "guide\u{7}"),
            _ => format!("behaviors/{}.pscript", "x".repeat(1100)),
        };
        set_asset(&root, Some(json!(asset)));
        let mut s = studio(&root);
        let behavior = &s.doc.entities[&SceneEntityId(2)].components["patina.behavior"];
        assert_eq!(
            behavior["asset"],
            json!(asset),
            "{case}: the scene's spelling"
        );
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(studio_problems(&s), mcp, "{case}");
        let invalid: Vec<&Value> = mcp.iter().filter(|p| p["entity"] == "2").collect();
        assert_eq!(invalid.len(), 1, "{case}: {mcp:?}");
        let reason = invalid[0]["message"].as_str().unwrap().to_owned();
        assert!(
            reason.starts_with("Invalid value for `patina.behavior.asset`: "),
            "{reason}"
        );
        let export = export_error(&mut c).unwrap();
        assert!(
            export.contains("invalid sprite asset path"),
            "{case}: {export}"
        );

        s.open_project_file(OTHER);
        let held = |s: &StudioState| -> Vec<(String, String, bool)> {
            s.scripts
                .drafts
                .documents
                .iter()
                .map(|(k, d)| (k.clone(), d.source.clone(), d.is_dirty()))
                .collect()
        };
        let layout = |s: &StudioState| {
            let tabs = (s.files.open_tabs.clone(), s.files.active_tab);
            (tabs, s.scripts.active_script.clone(), s.selected_entity)
        };
        let (held_before, layout_before) = (held(&s), layout(&s));
        let before = (files(&root), files(outside.path()));
        let play = s.start_play().unwrap_err().to_string();
        assert_eq!(play, reason, "{case}: validation's words");
        assert!(!play.contains("missing"), "{case}: {play}");
        let banner = format!("Play didn't start: {reason}");
        assert_eq!(s.last_error_banner.as_deref(), Some(banner.as_str()));
        assert_eq!(
            s.scripts.blocked_play_banner.as_deref(),
            Some(banner.as_str())
        );
        assert!(
            s.console
                .iter()
                .any(|e| format!("{:?}", e.level) == "Error" && e.text == banner),
            "{case}: logged"
        );
        assert!(s.pie.is_none(), "{case}: no session, nothing run");
        assert!(
            s.scripts
                .drafts
                .documents
                .values()
                .all(|d| !d.source.contains("Outside")),
            "{case}: no copy of the outside script"
        );
        assert_eq!(held(&s), held_before, "{case}: held copies kept");
        assert_eq!(layout(&s), layout_before, "{case}: tabs and selection kept");
        let after = (files(&root), files(outside.path()));
        assert!(after == before, "{case}: nothing written, inside or out");
        assert_eq!(studio_problems(&s), mcp, "{case}: validation unchanged");
        assert_eq!(
            export_error(&mut c).unwrap(),
            export,
            "{case}: export unchanged"
        );
    }

    // An empty asset is missing, as validation says it has no script.
    let (_q, root) = with_prefabs();
    set_asset(&root, Some(json!("")));
    let mut s = studio(&root);
    let mcp = mcp_problems(&mut open(&root, true));
    assert_eq!(mcp[0]["code"], json!("scene.script_missing"), "{mcp:?}");
    assert_eq!(studio_problems(&s), mcp);
    let play = s.start_play().unwrap_err().to_string();
    assert!(play.ends_with("`` (attached to #2) is missing."), "{play}");
    // An asset that is not a string is refused in validation's words, as before.
    let (_q, root) = with_prefabs();
    set_asset(&root, Some(json!(5)));
    let mut s = studio(&root);
    let mcp = mcp_problems(&mut open(&root, true));
    assert_eq!(studio_problems(&s), mcp);
    let play = s.start_play().unwrap_err().to_string();
    assert_eq!(json!(play), mcp[0]["message"], "{mcp:?}");
    // A behavior with no asset plays the guide it falls back to, as before.
    let (_q, root) = with_prefabs();
    set_asset(&root, None);
    let mut s = studio(&root);
    assert_eq!(mcp_problems(&mut open(&root, true)), Vec::<Value>::new());
    s.start_play().unwrap();
}

/// Play's neighbours keep their words: a missing or empty script is missing to Play (an
/// outside-project path is refused in validation's words since item 125), a script that does
/// not compile names its line, a valid one starts, and a good copy
/// Studio holds over a file that is not text starts Play (judged by the copy, as before), while
/// MCP and export judge the file.
#[test]
fn play_keeps_its_words_for_missing_uncompilable_valid_and_held_scripts() {
    for asset in ["behaviors/missing.pscript", ""] {
        let (_p, root) = with_prefabs();
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        v["entities"]["2"]["components"]["patina.behavior"]["asset"] = json!(asset);
        std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let mut s = studio(&root);
        s.start_play().unwrap_err();
        let missing = format!("Play didn't start because `{asset}` (attached to #2) is missing.");
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(missing.as_str()),
            "{asset}"
        );
    }

    let (_p, root) = with_prefabs();
    studio(&root).start_play().unwrap();
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    let mut s = studio(&root);
    s.start_play().unwrap_err();
    assert_eq!(
        s.last_error_banner.as_deref(),
        Some(
            "Play didn't start because guide.pscript line 2 has an error (PS0001). Your draft is safe."
        )
    );

    let (_q, root) = with_prefabs();
    let mut s = studio(&root);
    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
    s.refresh_validation();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    s.start_play().unwrap();
    let mut c = open(&root, true);
    assert_eq!(uncompilable(&mcp_problems(&mut c)).len(), 2);
    let not_text = format!("{GUIDE} is not UTF-8 text");
    assert_eq!(export_error(&mut c).as_deref(), Some(not_text.as_str()));
    assert_eq!(
        std::fs::read(root.join(GUIDE)).unwrap(),
        NOT_TEXT,
        "untouched"
    );
}

/// MCP's `project_files` entry for `path`: `Some(missing)` when it is listed.
fn mcp_listed(c: &mut Client, path: &str) -> Option<bool> {
    let page = c.call("project_files", json!({}), true);
    let entries = page["entries"].as_array().unwrap();
    let mut found = entries.iter().filter(|e| e["path"] == path);
    let entry = found.next().map(|e| e["missing"].as_bool().unwrap());
    assert!(found.next().is_none(), "{path} listed once");
    entry
}

/// Studio's Files panel entry for `path`: `Some(missing)` when it is listed.
fn studio_listed(s: &StudioState, path: &str) -> Option<bool> {
    s.files.entries.get(path).map(|e| e.is_missing)
}

/// A script file that is there but Studio could not load (not UTF-8 text, over the size cap
/// and not text, or unreadable) is listed as present in Studio's Files panel, as MCP's
/// `project_files` lists it, while validation still reports why it cannot be used, once per
/// entity and alike in both hosts. Listing and validating write nothing; fixing the file and
/// reopening keeps it present and clears the problem.
#[test]
fn a_script_studio_could_not_load_is_listed_as_present_in_both_hosts() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        let good = std::fs::read(root.join(GUIDE)).unwrap();
        std::fs::write(root.join(GUIDE), &bytes).unwrap();
        if unreadable && !make_unreadable(&root.join(GUIDE)) {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        }
        let before = files_metadata(&root);
        let bytes_before = (!unreadable).then(|| files(&root));

        let mut s = studio(&root);
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: not loaded"
        );
        assert_eq!(studio_listed(&s, GUIDE), Some(false), "{case}: Studio");
        let mut c = open(&root, true);
        assert_eq!(mcp_listed(&mut c, GUIDE), Some(false), "{case}: MCP");
        let mcp = mcp_problems(&mut c);
        assert_eq!(uncompilable(&mcp).len(), 2, "{case}: {mcp:?}");
        assert_eq!(mcp.len(), 2, "{case}: one problem each");
        assert_eq!(studio_problems(&s), mcp, "{case}");
        let reason = mcp[0]["diagnostic"]["title"].as_str().unwrap().to_owned();
        let play = s.start_play().unwrap_err().to_string();
        assert!(
            play.ends_with(&reason) && !play.contains("missing"),
            "{case}: {play}"
        );

        // Opening it from the Files panel refuses in validation's words and makes up no draft
        // (so Save has none to write over the file): Play still refuses, validation still
        // agrees, and nothing is written.
        let tabs = s.files.open_tabs.clone();
        s.open_project_file(GUIDE);
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(reason.as_str()),
            "{case}"
        );
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: no draft"
        );
        assert_eq!(s.files.open_tabs, tabs, "{case}: no tab");
        let play = s.start_play().unwrap_err().to_string();
        assert!(play.ends_with(&reason), "{case}: {play}");
        assert_eq!(studio_problems(&s), mcp, "{case}");
        assert_eq!(files_metadata(&root), before, "{case}: nothing written");
        if let Some(bytes) = &bytes_before {
            assert_eq!(&files(&root), bytes, "{case}: nothing written");
        }

        drop((s, c));
        if unreadable {
            restore_permissions(&root.join(GUIDE));
        }
        std::fs::write(root.join(GUIDE), &good).unwrap();
        let s = studio(&root);
        assert_eq!(studio_listed(&s, GUIDE), Some(false), "{case}: fixed");
        assert_eq!(studio_problems(&s), Vec::<Value>::new(), "{case}: fixed");
        let mut c = open(&root, true);
        assert_eq!(mcp_listed(&mut c, GUIDE), Some(false), "{case}: fixed");
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{case}: fixed");
    }
}

/// A script file no map attaches, which Studio could not load, opens from the Files panel no
/// more than an attached one: refused in validation's words with no draft (it used to open a
/// made-up template).
#[test]
fn an_unattached_script_studio_could_not_load_is_refused_when_opened() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(OTHER), NOT_TEXT).unwrap();
    let before = files(&root);
    let mut s = studio(&root);
    assert_eq!(studio_listed(&s, OTHER), Some(false));
    let mut c = open(&root, true);
    assert_eq!(mcp_listed(&mut c, OTHER), Some(false));
    let tabs = s.files.open_tabs.clone();
    s.open_project_file(OTHER);
    let reason = format!("{OTHER} is not UTF-8 text");
    assert_eq!(s.last_error_banner.as_deref(), Some(reason.as_str()));
    assert!(!s.scripts.drafts.documents.contains_key(OTHER), "no draft");
    assert_eq!(s.files.open_tabs, tabs, "no tab");
    s.start_play().unwrap();
    assert_eq!(files(&root), before, "nothing written");
}

/// Whether Studio has a Script tab open for `path`.
fn script_tab_open(s: &StudioState, path: &str) -> bool {
    s.files.open_tabs.iter().any(|tab| {
        matches!(tab, engine_scene::project_files::OpenTabKind::Script { rel_path } if rel_path == path)
    })
}

/// The Inspector's Edit script (`open_script_for_entity`) refuses a script file that is there
/// but Studio could not load, as a Files open does: validation's reason as the banner, no
/// draft and no tab, so Play still refuses with that reason and no Save can write a made-up
/// template over the file (it used to do both). Validation is unchanged, nothing is written,
/// and fixing the file and reopening opens the real script. MCP has no script-open verb; it
/// reports the file as present with the same problem.
#[test]
fn the_inspector_refuses_a_script_studio_could_not_load() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        let good = std::fs::read_to_string(root.join(GUIDE)).unwrap();
        std::fs::write(root.join(GUIDE), &bytes).unwrap();
        if unreadable && !make_unreadable(&root.join(GUIDE)) {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        }
        let before = files_metadata(&root);
        let bytes_before = (!unreadable).then(|| files(&root));

        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp_listed(&mut c, GUIDE), Some(false), "{case}");
        let reason = mcp[0]["diagnostic"]["title"].as_str().unwrap().to_owned();
        let mut s = studio(&root);
        let tabs = s.files.open_tabs.clone();
        s.selected_entity = None;
        s.open_script_for_entity(SceneEntityId(2), GUIDE);
        assert_eq!(s.selected_entity, None, "{case}: selection unchanged");
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(reason.as_str()),
            "{case}"
        );
        assert!(
            s.console
                .iter()
                .any(|e| format!("{:?}", e.level) == "Error" && e.text == reason),
            "{case}: logged"
        );
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: no draft"
        );
        assert_eq!(s.files.open_tabs, tabs, "{case}: no tab");
        assert_eq!(studio_listed(&s, GUIDE), Some(false), "{case}");
        let play = s.start_play().unwrap_err().to_string();
        assert!(play.ends_with(&reason), "{case}: {play}");
        assert_eq!(studio_problems(&s), mcp, "{case}");
        assert_eq!(files_metadata(&root), before, "{case}: nothing written");
        if let Some(bytes) = &bytes_before {
            assert_eq!(&files(&root), bytes, "{case}: nothing written");
        }
        // Save All afterwards has no draft to write over the file (it used to write the template).
        let guide = |root: &Path| {
            files_metadata(root)
                .into_iter()
                .find(|f| f.0.ends_with(GUIDE))
        };
        let guide_before = guide(&root);
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(guide(&root), guide_before, "{case}: Save All");
        if let Some(bytes) = &bytes_before {
            assert_eq!(
                files(&root)[&root.join(GUIDE)],
                bytes[&root.join(GUIDE)],
                "{case}"
            );
        }

        drop((s, c));
        if unreadable {
            restore_permissions(&root.join(GUIDE));
        }
        std::fs::write(root.join(GUIDE), &good).unwrap();
        let mut s = studio(&root);
        s.last_error_banner = None;
        s.open_script_for_entity(SceneEntityId(2), GUIDE);
        assert_eq!(s.last_error_banner, None, "{case}: fixed");
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (good.as_str(), false)
        );
        assert!(script_tab_open(&s, GUIDE), "{case}: fixed");
    }
}

/// The Inspector's neighbours keep their results: a valid or uncompilable script opens its file
/// unchanged; a script with no file opens a new draft, which Save creates; an empty or outside
/// path opens nothing; and a copy Studio holds over a file that is no longer text, or is gone,
/// opens the held copy.
#[test]
fn the_inspector_keeps_its_results_for_other_scripts() {
    for text in [None, Some(BROKEN)] {
        let (_p, root) = with_prefabs();
        if let Some(text) = text {
            std::fs::write(root.join(GUIDE), text).unwrap();
        }
        let file = std::fs::read_to_string(root.join(GUIDE)).unwrap();
        let mut s = studio(&root);
        s.open_script_for_entity(SceneEntityId(2), GUIDE);
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (file.as_str(), false)
        );
        assert!(script_tab_open(&s, GUIDE));
    }

    let missing = "behaviors/missing.pscript";
    for asset in [missing, "", "../outside.pscript"] {
        let (_q, root) = with_prefabs();
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        v["entities"]["2"]["components"]["patina.behavior"]["asset"] = json!(asset);
        std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let mut s = studio(&root);
        let tabs = s.files.open_tabs.len();
        s.open_script_for_entity(SceneEntityId(2), asset);
        if asset == missing {
            assert!(
                s.scripts.drafts.documents[missing].is_dirty(),
                "a new draft"
            );
            assert_eq!(s.files.open_tabs.len(), tabs + 1);
            s.execute_command_action(engine_editor::CommandAction::SaveScene);
            assert!(root.join(missing).is_file(), "Save creates it");
        } else {
            assert!(!s.scripts.drafts.documents.contains_key(asset), "{asset:?}");
            assert_eq!(s.files.open_tabs.len(), tabs, "{asset:?}");
        }
    }

    let (_q, root) = with_prefabs();
    let mut s = studio(&root);
    let held = s.scripts.drafts.documents[GUIDE].source.clone();
    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
    s.last_error_banner = None;
    s.open_script_for_entity(SceneEntityId(2), GUIDE);
    assert_eq!(s.last_error_banner, None, "held copy opens");
    assert_eq!(s.scripts.drafts.documents[GUIDE].source, held);
    assert!(script_tab_open(&s, GUIDE));
    std::fs::remove_file(root.join(GUIDE)).unwrap();
    s.open_script_for_entity(SceneEntityId(2), GUIDE);
    assert_eq!(s.last_error_banner, None, "held copy opens");
    assert_eq!(s.scripts.drafts.documents[GUIDE].source, held);
}

/// A script Studio could not load when the project opened (not UTF-8 text, unreadable, over the
/// cap and not text), since fixed outside Studio, opens from Files with the file's own text,
/// clean, loaded as opening the project loads scripts. It used to open a made-up template draft,
/// which Play ran and Save wrote over the fixed file. Nothing is written on opening, saving
/// keeps the file's text, and Studio's problems equal MCP's. MCP has no script-open verb; it
/// lists the file as present and reports no problem for it.
#[test]
fn a_script_fixed_outside_studio_opens_its_file_from_files() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        let fixed = std::fs::read_to_string(root.join(GUIDE))
            .unwrap()
            .replace("Greets", "Welcomes");
        std::fs::write(root.join(GUIDE), &bytes).unwrap();
        if unreadable && !make_unreadable(&root.join(GUIDE)) {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        }
        let mut s = studio(&root);
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: not loaded"
        );
        if unreadable {
            restore_permissions(&root.join(GUIDE));
        }
        std::fs::write(root.join(GUIDE), &fixed).unwrap();
        let before = files(&root);

        s.last_error_banner = None;
        s.open_project_file(GUIDE);
        assert_eq!(s.last_error_banner, None, "{case}");
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (fixed.as_str(), false),
            "{case}: the file's own text, clean"
        );
        assert!(script_tab_open(&s, GUIDE), "{case}");
        assert_eq!(studio_listed(&s, GUIDE), Some(false), "{case}");
        assert_eq!(files(&root), before, "{case}: nothing written");

        let mut c = open(&root, true);
        assert_eq!(studio_problems(&s), mcp_problems(&mut c), "{case}");
        assert_eq!(mcp_listed(&mut c, GUIDE), Some(false), "{case}");
        drop(c);
        s.start_play().unwrap();
        s.stop_play();
        s.execute_command_action(engine_editor::CommandAction::SaveScene);
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            fixed,
            "{case}: saving keeps the file's text"
        );
    }
}

/// A Files open keeps its results for other scripts: a valid or uncompilable script Studio holds
/// opens that copy, clean; a script with no file opens its Missing entry and makes no draft; one
/// Studio could not load is refused (item 112); and a copy Studio holds over a file since
/// changed outside Studio, or deleted, opens the held copy, not the file.
#[test]
fn a_files_open_keeps_its_results_for_other_scripts() {
    for text in [None, Some(BROKEN)] {
        let (_p, root) = with_prefabs();
        if let Some(text) = text {
            std::fs::write(root.join(GUIDE), text).unwrap();
        }
        let file = std::fs::read_to_string(root.join(GUIDE)).unwrap();
        let mut s = studio(&root);
        s.open_project_file(GUIDE);
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (file.as_str(), false)
        );
        assert!(script_tab_open(&s, GUIDE));
    }

    let (_p, root) = with_prefabs();
    std::fs::remove_file(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.open_project_file(GUIDE);
    assert!(!s.scripts.drafts.documents.contains_key(GUIDE), "no draft");
    assert!(
        !script_tab_open(&s, GUIDE),
        "its Missing entry opens instead"
    );

    let (_p, root) = with_prefabs();
    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
    let mut s = studio(&root);
    s.open_project_file(GUIDE);
    assert!(s.last_error_banner.is_some(), "refused");
    assert!(!s.scripts.drafts.documents.contains_key(GUIDE), "no draft");

    for gone in [false, true] {
        let (_q, root) = with_prefabs();
        let mut s = studio(&root);
        let held = s.scripts.drafts.documents[GUIDE].source.clone();
        if gone {
            std::fs::remove_file(root.join(GUIDE)).unwrap();
        } else {
            std::fs::write(
                root.join(GUIDE),
                "# Changed outside Studio\nobject Guide\nend\n",
            )
            .unwrap();
        }
        s.last_error_banner = None;
        s.open_project_file(GUIDE);
        assert_eq!(s.last_error_banner, None, "held copy opens");
        assert_eq!(
            s.scripts.drafts.documents[GUIDE].source, held,
            "the held copy"
        );
        assert!(script_tab_open(&s, GUIDE));
    }
}

/// The index of Studio's Script tab for `path`, if one is open.
fn script_tab(s: &StudioState, path: &str) -> Option<usize> {
    s.files.open_tabs.iter().position(|tab| {
        matches!(tab, engine_scene::project_files::OpenTabKind::Script { rel_path } if rel_path == path)
    })
}

/// Studio over the fixture at `root` with a Script tab for `guide.pscript` that it holds no copy
/// of: the script had no file, so opening it from the Inspector made a new draft; `file` is then
/// put there (`None` leaves it missing) and a whole-project discard (reopening the map and
/// choosing Discard) drops the never-saved draft but keeps its tab. Also writes `other.pscript`,
/// a valid script listed in Files. With `unreadable` the file is made unreadable before the
/// discard; `None` when this user can read it anyway. Returns Studio and the tab's index.
fn tab_without_a_copy(
    root: &Path,
    file: Option<&[u8]>,
    unreadable: bool,
) -> Option<(StudioState, usize)> {
    let good = std::fs::read(root.join(GUIDE)).unwrap();
    std::fs::write(root.join(OTHER), &good).unwrap();
    std::fs::remove_file(root.join(GUIDE)).unwrap();
    let mut s = studio(root);
    s.open_script_for_entity(SceneEntityId(2), GUIDE);
    assert!(s.scripts.drafts.documents[GUIDE].is_dirty(), "a new draft");
    if let Some(file) = file {
        std::fs::write(root.join(GUIDE), file).unwrap();
    }
    if unreadable && !make_unreadable(&root.join(GUIDE)) {
        return None;
    }
    s.request_open_scene(root.join(MAIN).display().to_string())
        .unwrap();
    s.confirm_discard_and_continue().unwrap();
    assert!(
        !s.scripts.drafts.documents.contains_key(GUIDE),
        "the draft is dropped"
    );
    let tab = script_tab(&s, GUIDE).expect("its tab stays");
    Some((s, tab))
}

/// Switching to a Script tab whose script Studio holds no copy of, and whose file it could not
/// load, is refused as opening the file is: validation's reason as the banner, no draft, the
/// tab left open and Studio where it was (tab, surface, script and selection). It used to make up
/// a template draft there, which Play ran and Save wrote over the file. Closing the active tab
/// after it (which makes it next) shows the first map tab instead, or, with none open, the map
/// surface with no script. Validation and Play are unchanged, nothing is written, and fixing the
/// file and reopening the project opens the real script. MCP has no tab verb; it reports the
/// file as present with the same problem.
#[test]
fn a_script_tab_studio_could_not_load_is_refused_when_switched_to() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        let good = std::fs::read_to_string(root.join(GUIDE)).unwrap();
        let Some((mut s, tab)) = tab_without_a_copy(&root, Some(&bytes), unreadable) else {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        };
        let before = files_metadata(&root);
        let bytes_before = (!unreadable).then(|| files(&root));

        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp_listed(&mut c, GUIDE), Some(false), "{case}");
        let reason = mcp[0]["diagnostic"]["title"].as_str().unwrap().to_owned();
        // From another script's tab: Studio stays there.
        s.open_project_file(OTHER);
        let other = script_tab(&s, OTHER).unwrap();
        assert_eq!((s.files.active_tab, other), (tab + 1, tab + 1), "{case}");
        s.selected_entity = Some(SceneEntityId(2));
        s.last_error_banner = None;
        let shown = |s: &StudioState| {
            (
                s.files.active_tab,
                s.scripts.surface,
                s.scripts.active_script.clone(),
                s.selected_entity,
            )
        };
        let before_switch = shown(&s);
        s.activate_open_tab(tab);
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(reason.as_str()),
            "{case}"
        );
        assert!(
            s.console
                .iter()
                .any(|e| format!("{:?}", e.level) == "Error" && e.text == reason),
            "{case}: logged"
        );
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: no draft"
        );
        assert_eq!(script_tab(&s, GUIDE), Some(tab), "{case}: the tab stays");
        assert_eq!(
            shown(&s),
            before_switch,
            "{case}: Studio stays where it was"
        );
        let play = s.start_play().unwrap_err().to_string();
        assert!(play.ends_with(&reason), "{case}: {play}");
        assert_eq!(studio_problems(&s), mcp, "{case}");

        // Closing the active tab after it makes it next: the first map tab is shown instead.
        s.last_error_banner = None;
        s.request_close_tab(other);
        assert_eq!(script_tab(&s, OTHER), None, "{case}: closed");
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(reason.as_str()),
            "{case}"
        );
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: no draft"
        );
        assert!(
            matches!(
                s.files.open_tabs[s.files.active_tab],
                engine_scene::project_files::OpenTabKind::MapScene { .. }
            ),
            "{case}: the map tab is shown"
        );
        assert_eq!(
            s.scripts.surface,
            engine_editor::WorkspaceSurface::Map,
            "{case}"
        );
        assert_eq!(
            s.selected_entity,
            Some(SceneEntityId(2)),
            "{case}: selection kept"
        );

        // With no map tab open, the map surface is shown with no script, never the closed one.
        s.open_project_file(OTHER);
        s.request_close_tab(0);
        assert_eq!(s.files.open_tabs.len(), 2, "{case}: the map tab is closed");
        let other = script_tab(&s, OTHER).unwrap();
        s.request_close_tab(other);
        assert_eq!(script_tab(&s, GUIDE), Some(0), "{case}");
        assert_eq!(s.files.open_tabs.len(), 1, "{case}");
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: no draft"
        );
        assert_eq!(
            (s.scripts.surface, s.scripts.active_script.as_deref()),
            (engine_editor::WorkspaceSurface::Map, None),
            "{case}"
        );

        assert_eq!(files_metadata(&root), before, "{case}: nothing written");
        if let Some(bytes) = &bytes_before {
            assert_eq!(&files(&root), bytes, "{case}: nothing written");
        }
        // Saving afterwards (the refused tab, now the active one, then everything) has no draft
        // to write over the file.
        let guide = |root: &Path| {
            files_metadata(root)
                .into_iter()
                .find(|f| f.0.ends_with(GUIDE))
        };
        let guide_before = guide(&root);
        s.execute_command_action(engine_editor::CommandAction::SaveScene);
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(guide(&root), guide_before, "{case}: Save");
        if let Some(bytes) = &bytes_before {
            assert_eq!(
                files(&root)[&root.join(GUIDE)],
                bytes[&root.join(GUIDE)],
                "{case}"
            );
        }

        drop((s, c));
        if unreadable {
            restore_permissions(&root.join(GUIDE));
        }
        std::fs::write(root.join(GUIDE), &good).unwrap();
        let mut s = studio(&root);
        s.last_error_banner = None;
        s.open_script_for_entity(SceneEntityId(2), GUIDE);
        assert_eq!(s.last_error_banner, None, "{case}: fixed");
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (good.as_str(), false)
        );
        assert!(script_tab_open(&s, GUIDE), "{case}: fixed");
    }
}

/// When the first map tab cannot be opened (its file is gone and Studio no longer holds it),
/// closing the tab next to a refused Script tab shows the current map's tab instead, never
/// leaving the closed tab's script on screen.
#[test]
fn a_refused_script_tab_falls_back_to_a_map_that_opens() {
    const SECOND: &str = "scenes/second.scene.json";
    let (_p, root) = with_prefabs();
    std::fs::copy(root.join(MAIN), root.join(SECOND)).unwrap();
    std::fs::write(root.join(OTHER), std::fs::read(root.join(GUIDE)).unwrap()).unwrap();
    std::fs::remove_file(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    // An unsaved edit on the first map, so the discard below stops holding it.
    s.detach_behavior_from_entity(SceneEntityId(1)).ok();
    s.attach_existing_behavior(SceneEntityId(1), OTHER).unwrap();
    s.open_project_file(SECOND);
    s.open_script_for_entity(SceneEntityId(2), GUIDE);
    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
    s.request_open_scene(root.join(SECOND).display().to_string())
        .unwrap();
    s.confirm_discard_and_continue().unwrap();
    std::fs::remove_file(root.join(MAIN)).unwrap();
    let tab = script_tab(&s, GUIDE).unwrap();
    assert!(!s.scripts.drafts.documents.contains_key(GUIDE));

    s.open_project_file(OTHER);
    let other = script_tab(&s, OTHER).unwrap();
    assert_eq!((s.files.active_tab, other), (tab + 1, tab + 1));
    s.request_close_tab(other);
    let second = s.files.open_tabs.iter().position(|tab| {
        matches!(tab, engine_scene::project_files::OpenTabKind::MapScene { rel_path } if rel_path == SECOND)
    });
    assert_eq!(
        Some(s.files.active_tab),
        second,
        "the current map's tab is shown"
    );
    assert_eq!(s.scripts.surface, engine_editor::WorkspaceSurface::Map);
    assert!(!s.scripts.drafts.documents.contains_key(GUIDE), "no draft");
}

/// Switching to a Script tab whose never-saved draft a discard dropped, while its file could not
/// be loaded (not UTF-8 text, unreadable, over the cap and not text), after the file is fixed
/// outside Studio, shows the file's own text, clean, loaded as a Files open loads it. It used to
/// make up a dirty template there, which Play ran and Save All wrote over the fixed file.
/// Nothing is written by switching, saving keeps the file's text, and Studio's problems equal
/// MCP's. A copy Studio holds over a file since changed outside Studio is shown as held. MCP has
/// no tab verb.
#[test]
fn a_script_tab_over_a_script_fixed_outside_studio_shows_its_file() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        let fixed = std::fs::read_to_string(root.join(GUIDE))
            .unwrap()
            .replace("Greets", "Welcomes");
        let Some((mut s, tab)) = tab_without_a_copy(&root, Some(&bytes), unreadable) else {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        };
        if unreadable {
            restore_permissions(&root.join(GUIDE));
        }
        std::fs::write(root.join(GUIDE), &fixed).unwrap();
        s.open_project_file(OTHER);
        let before = files(&root);

        s.last_error_banner = None;
        s.activate_open_tab(tab);
        assert_eq!(s.last_error_banner, None, "{case}");
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (fixed.as_str(), false),
            "{case}: the file's own text, clean"
        );
        assert_eq!(s.files.active_tab, tab, "{case}");
        assert_eq!(s.scripts.active_script.as_deref(), Some(GUIDE), "{case}");
        assert_eq!(files(&root), before, "{case}: nothing written");

        let mut c = open(&root, true);
        assert_eq!(studio_problems(&s), mcp_problems(&mut c), "{case}");
        drop(c);
        s.start_play().unwrap();
        s.stop_play();
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            fixed,
            "{case}: saving keeps the file's text"
        );
    }

    let (_q, root) = with_prefabs();
    let mut s = studio(&root);
    s.open_project_file(GUIDE);
    let tab = script_tab(&s, GUIDE).unwrap();
    let held = s.scripts.drafts.documents[GUIDE].source.clone();
    std::fs::write(root.join(OTHER), &held).unwrap();
    s.open_project_file(OTHER);
    std::fs::write(
        root.join(GUIDE),
        "# Changed outside Studio\nobject Guide\nend\n",
    )
    .unwrap();
    s.activate_open_tab(tab);
    assert_eq!(
        s.scripts.drafts.documents[GUIDE].source, held,
        "the held copy"
    );
    assert_eq!(s.files.active_tab, tab);
}

/// Files' "Make an editable copy in Scripts" never covers a script already at the copy's path.
/// A file Studio could not load when the project opened (not UTF-8 text, unreadable, over the cap
/// and not text), since fixed outside Studio, opens with its own text, clean, loaded as a Files
/// open loads it. A copy Studio holds opens as held: a clean copy of the file, an uncompilable
/// one, one with unsaved edits, and a never-saved copy edited since the first press. It used to
/// put a dirty template over each, which Play ran and Save All wrote over the file. Nothing is
/// written by pressing it, and saving keeps the file's text or the held edits. MCP has no
/// library-copy verb; it lists the file as present and reports the same problems.
#[test]
fn the_editable_copy_never_covers_a_script_already_there() {
    use engine_editor::EDITABLE_LIBRARY_COPY as COPY;
    let template = BehaviorTemplateKind::TalkingCharacter.template_source();
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        let fixed = std::fs::read_to_string(root.join(GUIDE))
            .unwrap()
            .replace("Greets", "Welcomes");
        std::fs::write(root.join(COPY), &bytes).unwrap();
        if unreadable && !make_unreadable(&root.join(COPY)) {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        }
        let mut s = studio(&root);
        assert!(
            !s.scripts.drafts.documents.contains_key(COPY),
            "{case}: not loaded"
        );
        if unreadable {
            restore_permissions(&root.join(COPY));
        }
        std::fs::write(root.join(COPY), &fixed).unwrap();
        let before = files(&root);

        s.last_error_banner = None;
        s.make_editable_library_copy();
        assert_eq!(s.last_error_banner, None, "{case}");
        let doc = &s.scripts.drafts.documents[COPY];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (fixed.as_str(), false),
            "{case}: the file's own text, clean"
        );
        assert_eq!(s.scripts.active_script.as_deref(), Some(COPY), "{case}");
        assert!(script_tab_open(&s, COPY), "{case}");
        assert_eq!(files(&root), before, "{case}: nothing written");
        let mut c = open(&root, true);
        assert_eq!(mcp_listed(&mut c, COPY), Some(false), "{case}");
        assert_eq!(studio_problems(&s), mcp_problems(&mut c), "{case}");
        drop(c);
        s.start_play().unwrap();
        s.stop_play();
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(
            std::fs::read_to_string(root.join(COPY)).unwrap(),
            fixed,
            "{case}: saving keeps the file's text"
        );
    }

    // Copies Studio holds: (case, file at open, unsaved edit).
    let held: [(&str, Option<&str>, bool); 4] = [
        ("a clean copy", Some("object Kit\nend\n"), false),
        ("an uncompilable copy", Some(BROKEN), false),
        ("a copy with unsaved edits", Some("object Kit\nend\n"), true),
        ("a never-saved copy with edits", None, true),
    ];
    for (case, file, edit) in held {
        let (_q, root) = with_prefabs();
        if let Some(text) = file {
            std::fs::write(root.join(COPY), text).unwrap();
        }
        let mut s = studio(&root);
        if file.is_none() {
            s.make_editable_library_copy();
        }
        if edit {
            let registry = s.scripts.drafts.behavior_registry.clone();
            let doc = s.scripts.drafts.documents.get_mut(COPY).unwrap();
            let edited = format!("{}# my edit\n", doc.source);
            doc.set_source(edited, &registry);
        }
        let copy = s.scripts.drafts.documents[COPY].source.clone();
        let dirty = s.scripts.drafts.documents[COPY].is_dirty();
        assert_eq!(dirty, edit || file.is_none(), "{case}");
        let problems = studio_problems(&s);
        let before = files(&root);

        s.last_error_banner = None;
        s.make_editable_library_copy();
        assert_eq!(s.last_error_banner, None, "{case}");
        let doc = &s.scripts.drafts.documents[COPY];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (copy.as_str(), dirty),
            "{case}: the held copy"
        );
        assert_ne!(doc.source, template, "{case}");
        assert_eq!(s.scripts.active_script.as_deref(), Some(COPY), "{case}");
        assert!(script_tab_open(&s, COPY), "{case}");
        assert_eq!(studio_problems(&s), problems, "{case}: Problems unchanged");
        assert_eq!(files(&root), before, "{case}: nothing written");
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(
            std::fs::read_to_string(root.join(COPY)).unwrap(),
            copy,
            "{case}: saving keeps the held copy"
        );
    }
}

/// Files' "Make an editable copy in Scripts" over a file Studio could not load (not UTF-8 text,
/// over the cap and not text, unreadable) is refused in validation's words, as opening it from
/// Files is: the banner is validation's reason for the file (which MCP lists as present), no draft, no Script tab, Studio where it was, and
/// nothing written. Where there is no script, it still makes the editable copy from the starter
/// template, as before: a never-saved draft listed in Files, opened in a Script tab, which Save
/// All writes.
#[test]
fn the_editable_copy_refuses_a_script_studio_could_not_load() {
    use engine_editor::EDITABLE_LIBRARY_COPY as COPY;
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        std::fs::write(root.join(COPY), &bytes).unwrap();
        if unreadable && !make_unreadable(&root.join(COPY)) {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        }
        let mut s = studio(&root);
        // Validation's shared judgement of a project script, which Files' refusal uses.
        let reason = engine_sprite::project_checks::project_script(Some(&root), COPY)
            .expect_err("validation refuses the file");
        let mut c = open(&root, true);
        assert_eq!(
            mcp_listed(&mut c, COPY),
            Some(false),
            "{case}: MCP lists it present"
        );
        drop(c);
        let before = files_metadata(&root);
        let bytes_before = (!unreadable).then(|| files(&root));
        let shown = (
            s.files.active_tab,
            s.files.open_tabs.len(),
            s.scripts.active_script.clone(),
        );

        s.last_error_banner = None;
        s.make_editable_library_copy();
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(reason.as_str()),
            "{case}"
        );
        assert!(
            !s.scripts.drafts.documents.contains_key(COPY),
            "{case}: no draft"
        );
        assert!(!script_tab_open(&s, COPY), "{case}: no Script tab");
        assert_eq!(
            (
                s.files.active_tab,
                s.files.open_tabs.len(),
                s.scripts.active_script.clone()
            ),
            shown,
            "{case}: Studio stays where it was"
        );
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(files_metadata(&root), before, "{case}: nothing written");
        if unreadable {
            restore_permissions(&root.join(COPY));
        }
        if let Some(bytes_before) = bytes_before {
            assert_eq!(files(&root), bytes_before, "{case}: nothing written");
        }
    }

    let (_q, root) = with_prefabs();
    let mut s = studio(&root);
    let before = files(&root);
    s.last_error_banner = None;
    s.make_editable_library_copy();
    assert_eq!(s.last_error_banner, None);
    assert_eq!(s.scripts.active_script.as_deref(), Some(COPY));
    assert_eq!(files(&root), before, "nothing written before Save");
    let doc = &s.scripts.drafts.documents[COPY];
    let template = BehaviorTemplateKind::TalkingCharacter.template_source();
    assert_eq!((doc.source.as_str(), doc.is_dirty()), (template, true));
    assert!(script_tab_open(&s, COPY));
    assert_eq!(s.files.entries.get(COPY).map(|e| e.is_missing), Some(false));
    s.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert_eq!(std::fs::read_to_string(root.join(COPY)).unwrap(), template);
}

/// Files' "Open beside Map" for a script Studio could not load (not UTF-8 text, over the cap and
/// not text, unreadable) is refused in validation's words, as opening it is, and leaves the
/// layout as it was: from the map, from another script's tab, or with a split already on, the
/// split, tabs, active tab, active script, surface, selection and every held script (text and
/// dirty state) are unchanged, and no draft is made. It used to turn the split on with no script in it (or the previous script beside the
/// map). Nothing is written, including after Save All; Play still refuses with that reason and
/// Studio's problems equal MCP's. MCP has no split or open verb; it reports the same problem.
#[test]
fn a_refused_open_beside_map_leaves_the_layout_as_it_was() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        for start in ["the map", "another script's tab", "a split already on"] {
            let (_p, root) = with_prefabs();
            let good = std::fs::read(root.join(GUIDE)).unwrap();
            std::fs::write(root.join(OTHER), &good).unwrap();
            std::fs::write(root.join(GUIDE), &bytes).unwrap();
            if unreadable && !make_unreadable(&root.join(GUIDE)) {
                eprintln!("skipped {case}: this user can read a file with no permissions");
                break;
            }
            let mut s = studio(&root);
            match start {
                "another script's tab" => s.open_project_file(OTHER),
                "a split already on" => s.open_project_file_beside_map(OTHER),
                _ => {}
            }
            assert_eq!(
                s.files.split_script_beside_map,
                start == "a split already on",
                "{case} from {start}"
            );
            let reason = engine_sprite::project_checks::project_script(Some(&root), GUIDE)
                .expect_err("validation refuses the file");
            let mut c = open(&root, true);
            let mcp = mcp_problems(&mut c);
            drop(c);
            let layout = |s: &StudioState| {
                (
                    s.files.split_script_beside_map,
                    s.files.open_tabs.clone(),
                    s.files.active_tab,
                    s.scripts.active_script.clone(),
                    s.scripts.surface,
                    s.selected_entity,
                    s.scripts
                        .drafts
                        .documents
                        .iter()
                        .map(|(path, doc)| (path.clone(), doc.source.clone(), doc.is_dirty()))
                        .collect::<std::collections::BTreeSet<_>>(),
                )
            };
            let before = layout(&s);
            let metadata = files_metadata(&root);
            let bytes_before = (!unreadable).then(|| files(&root));

            s.last_error_banner = None;
            s.open_project_file_beside_map(GUIDE);
            assert_eq!(
                s.last_error_banner.as_deref(),
                Some(reason.as_str()),
                "{case} from {start}"
            );
            assert_eq!(
                layout(&s),
                before,
                "{case} from {start}: the layout as it was"
            );
            assert!(
                !s.scripts.drafts.documents.contains_key(GUIDE),
                "{case}: no draft"
            );
            let play = s.start_play().unwrap_err().to_string();
            assert!(play.ends_with(&reason), "{case} from {start}: {play}");
            assert_eq!(studio_problems(&s), mcp, "{case} from {start}");
            s.execute_command_action(engine_editor::CommandAction::SaveAll);
            assert_eq!(files_metadata(&root), metadata, "{case}: nothing written");
            if let Some(bytes_before) = bytes_before {
                assert_eq!(files(&root), bytes_before, "{case}: nothing written");
            }
            if unreadable {
                restore_permissions(&root.join(GUIDE));
            }
        }
    }
}

/// Saving never writes a clean copy Studio holds over its own file once that file has stopped
/// being UTF-8 text (not text throughout, over the size cap and not text, a character cut off at
/// its end, a bad byte past the first piece read): Save on the script's tab, Save All, Save Scene
/// and Save Scene As to a map under the project's root (which write the scripts the map uses)
/// keep the file's bytes, and change no other file's length or read-only flag but the map they
/// save. Save on the tab, Save Scene and Save Scene As used to write the held text over it; Save
/// All already kept it. The held copy stays clean with its text, the tabs, active script, surface
/// and selection stay as they were (Save Scene As moves the map tab to the new map, as before;
/// its active script and selection stay), and no banner is shown, as before. MCP, which has no
/// held-draft or Save verb, judges the file and reports it uncompilable; Studio, judging again,
/// judges its clean copy and reports nothing uncompilable, as before (a held-copy difference).
/// The neighbours: a file that is gone is written again by Save on the tab and Save All, as
/// before. A file another program changed since Studio read it (HANDOFF item 191) is never
/// written over: a copy with unsaved edits is refused, kept unsaved, in the words of
/// `script_save_conflict.rs`; a clean copy is skipped by Save on the tab over other text, UTF-8
/// text over the size cap, text with a character across two pieces read or an unreadable file
/// (which used to write the held text, or fail), and Save All keeps other text, as before. Save
/// Scene As into another folder writes the held text over a non-text file already there, as
/// before, since that file is not the copy's own.
#[test]
fn a_clean_copy_is_never_saved_over_its_file_once_it_stopped_being_text() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let mut late = vec![b'#'; 10_000];
    late.push(0xff);
    let cases: [(&str, Vec<u8>); 4] = [
        ("not UTF-8 text", NOT_TEXT.to_vec()),
        ("over the cap and not text", over_cap),
        (
            "a character cut off at its end",
            b"object Guide\n\xe2\x82".to_vec(),
        ),
        ("a bad byte past the first piece", late),
    ];
    for (case, bytes) in cases {
        for save in ["Save on its tab", "Save All", "Save Scene", "Save Scene As"] {
            let (_p, root) = with_prefabs();
            let mut s = studio(&root);
            let held = s.scripts.drafts.documents[GUIDE].source.clone();
            assert!(!s.scripts.drafts.documents[GUIDE].is_dirty());
            std::fs::write(root.join(GUIDE), &bytes).unwrap();
            let label = format!("{case}, {save}");
            s.open_project_file(GUIDE);
            assert_eq!(Some(s.files.active_tab), script_tab(&s, GUIDE), "{label}");
            let mut c = open(&root, true);
            let mcp = mcp_problems(&mut c);
            drop(c);
            assert_eq!(
                uncompilable(&mcp).len(),
                2,
                "{label}: MCP judges the file: {mcp:?}"
            );
            s.refresh_validation();
            let problems = studio_problems(&s);
            let held_judged = uncompilable(&problems);
            assert!(
                held_judged.is_empty(),
                "{label}: Studio judges its copy: {problems:?}"
            );
            let layout = |s: &StudioState| {
                let tabs = (s.files.open_tabs.clone(), s.files.active_tab);
                (
                    tabs,
                    s.scripts.active_script.clone(),
                    s.scripts.surface,
                    s.selected_entity,
                )
            };
            let before_layout = layout(&s);
            let copy = root.join("scenes/copy.scene.json");
            let others = |root: &Path| {
                let mut m = files_metadata(root);
                let saved = |path: &Path| match save {
                    "Save Scene" => path.ends_with(MAIN),
                    "Save Scene As" => path == copy,
                    _ => false,
                };
                m.retain(|(path, ..)| !saved(path));
                m
            };
            let before = others(&root);

            s.last_error_banner = None;
            match save {
                "Save on its tab" => {
                    s.execute_command_action(engine_editor::CommandAction::SaveScene);
                }
                "Save All" => s.execute_command_action(engine_editor::CommandAction::SaveAll),
                "Save Scene" => drop(s.save_scene().unwrap()),
                _ => s.save_scene_to(&copy).unwrap(),
            }
            assert_eq!(others(&root), before, "{label}: nothing else written");
            let now = std::fs::read(root.join(GUIDE)).unwrap();
            assert!(now == bytes, "{label}: the file's bytes kept");
            assert_eq!(s.last_error_banner, None, "{label}");
            let doc = &s.scripts.drafts.documents[GUIDE];
            let kept = (doc.source.as_str(), doc.is_dirty());
            assert_eq!(
                kept,
                (held.as_str(), false),
                "{label}: the held copy kept, clean"
            );
            if save == "Save Scene As" {
                let (after, before) = (layout(&s), before_layout.clone());
                assert_eq!((after.1, after.3), (before.1, before.3), "{label}");
            } else {
                assert_eq!(layout(&s), before_layout, "{label}");
            }
            s.refresh_validation();
            assert_eq!(
                studio_problems(&s),
                problems,
                "{label}: Studio judges its copy"
            );
        }
    }

    // The neighbours keep their results.
    let mut big_text = b"# ".to_vec();
    big_text.resize(300 * 1024, b'a');
    big_text.push(b'\n');
    let mut straddle = vec![b'#'; 8191];
    straddle.extend_from_slice("é\n".as_bytes());
    let other = b"object Guide\nend\n".to_vec();
    for (case, save, expect) in [
        ("unsaved edits", "tab", "refused"),
        ("unsaved edits", "all", "refused"),
        ("unsaved edits", "scene", "refused"),
        ("gone", "tab", "held"),
        ("gone", "all", "held"),
        ("other text", "tab", "the file"),
        ("other text", "all", "the file"),
        ("text over the cap", "tab", "the file"),
        ("a character across two pieces", "tab", "the file"),
        ("unreadable", "tab", "the file"),
        ("unreadable", "scene", "the file"),
        ("not text in another folder", "save as there", "held"),
    ] {
        let label = format!("{case}, {save}");
        let (_q, root) = with_prefabs();
        let mut s = studio(&root);
        let held = s.scripts.drafts.documents[GUIDE].source.clone();
        let edited = format!("{held}# my edit\n");
        let there = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(there.path().join("scenes")).unwrap();
        std::fs::create_dir_all(there.path().join("behaviors")).unwrap();
        let mut file = None;
        match case {
            "unsaved edits" => {
                let registry = s.scripts.drafts.behavior_registry.clone();
                let doc = s.scripts.drafts.documents.get_mut(GUIDE).unwrap();
                doc.set_source(edited.clone(), &registry);
                file = Some(NOT_TEXT.to_vec());
            }
            "gone" => std::fs::remove_file(root.join(GUIDE)).unwrap(),
            "other text" | "unreadable" => file = Some(other.clone()),
            "text over the cap" => file = Some(big_text.clone()),
            "a character across two pieces" => file = Some(straddle.clone()),
            _ => std::fs::write(there.path().join(GUIDE), NOT_TEXT).unwrap(),
        }
        if let Some(bytes) = &file {
            std::fs::write(root.join(GUIDE), bytes).unwrap();
        }
        if case == "unreadable" && !make_unreadable(&root.join(GUIDE)) {
            eprintln!("skipped {label}: this user can read a file with no permissions");
            continue;
        }
        s.open_project_file(GUIDE);
        s.last_error_banner = None;
        let result = match save {
            "tab" => {
                s.execute_command_action(engine_editor::CommandAction::SaveScene);
                Ok(())
            }
            "all" => {
                s.execute_command_action(engine_editor::CommandAction::SaveAll);
                Ok(())
            }
            "scene" => s.save_scene().map(drop),
            _ => s.save_scene_to(&there.path().join("scenes/copy.scene.json")),
        };
        let written = if save == "save as there" {
            there.path().join(GUIDE)
        } else {
            root.join(GUIDE)
        };
        if case == "unreadable" {
            restore_permissions(&written);
        }
        if expect == "refused" {
            let banner = s.last_error_banner.clone().unwrap_or_default();
            assert!(
                banner.contains("so it was not written")
                    && banner.contains(engine_scene::document::MAP_CHANGED_ON_DISK),
                "{label}: {banner}"
            );
            if save == "scene" {
                assert!(result.is_err(), "{label}");
            }
        } else {
            result.unwrap();
            assert_eq!(s.last_error_banner, None, "{label}");
        }
        let want = match expect {
            "held" => held.as_bytes(),
            _ => file.as_deref().unwrap(),
        };
        assert!(std::fs::read(&written).unwrap() == want, "{label}");
        assert_eq!(
            s.scripts.drafts.documents[GUIDE].is_dirty(),
            expect == "refused",
            "{label}"
        );
    }
}

/// The project's root spelled other ways that a typed Save Scene As path can reach: relative to
/// the open project folder (directly or climbing through `..`), through an absolute `..`
/// component, or through a symlinked folder. Unix only: `symlink` below is Unix-specific.
#[cfg(unix)]
fn root_spellings(root: &Path, holder: &Path) -> Vec<(&'static str, std::path::PathBuf)> {
    let name = root.file_name().unwrap();
    let mut out = vec![
        ("project-relative", std::path::PathBuf::new()),
        (
            "project-relative through `..`",
            std::path::Path::new("..").join(name),
        ),
    ];
    let sibling = holder.join("sibling");
    std::fs::create_dir_all(&sibling).unwrap();
    // `holder` is in the root's parent folder, so `holder/sibling/../..` is that folder.
    let through_dots = sibling.join("..").join("..").join(name);
    out.push(("through `..`", through_dots));
    let link = holder.join("linked");
    std::os::unix::fs::symlink(root, &link).unwrap();
    out.push(("through a symlinked folder", link));
    assert!(out.iter().all(|(_, spelled)| !spelled.starts_with(root)));
    out
}

/// Save Scene As to a map under the project's root keeps a clean held script's own file once it
/// has stopped being UTF-8 text, however the root is spelled in the typed path: relative to the
/// open project folder, through a `..` component, or through a symlinked folder. Each used to
/// write the held text over it, since the roots were compared as written. The file keeps its
/// bytes, no other file's length or read-only flag changes but the new map, the held copy stays
/// clean with its text, no banner is shown, the active script and selection stay, and the map is
/// saved under the project's cleaned absolute path when typed relative (or under the path as
/// typed when absolute). MCP, with no held-draft or Save verb, reports the
/// script uncompilable; Studio, judging again, reports nothing uncompilable, as before.
/// The neighbours under each spelling: a gone file is written, as before. A file another program
/// changed since Studio read it (HANDOFF item 191) is never written over: a copy with unsaved
/// edits is refused and kept unsaved; a clean copy over other text, UTF-8 text over the cap or an
/// unreadable file is skipped (it used to be written, or fail). A non-text file in another
/// folder, reached through a symlink (run once), is written over, as before, since it is not the
/// copy's own. Unix only (see [`root_spellings`]).
#[cfg(unix)]
#[test]
fn save_as_keeps_a_non_text_script_however_the_projects_root_is_spelled() {
    for spelling in 0..4 {
        let (_p, root) = with_prefabs();
        let holder = tempfile::tempdir_in(root.parent().unwrap()).unwrap();
        let spellings = root_spellings(&root, holder.path());
        let Some((how, spelled)) = spellings.get(spelling).cloned() else {
            continue;
        };
        let mut s = studio(&root);
        let held = s.scripts.drafts.documents[GUIDE].source.clone();
        std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
        s.open_project_file(GUIDE);
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        drop(c);
        assert_eq!(
            uncompilable(&mcp).len(),
            2,
            "{how}: MCP judges the file: {mcp:?}"
        );
        s.refresh_validation();
        let problems = studio_problems(&s);
        assert!(
            uncompilable(&problems).is_empty(),
            "{how}: Studio judges its copy"
        );
        let keep = (s.scripts.active_script.clone(), s.selected_entity);
        let copy = root.join("scenes/copy.scene.json");
        let others = |root: &Path| {
            let mut m = files_metadata(root);
            m.retain(|(path, ..)| *path != copy);
            m
        };
        let before = others(&root);
        let typed = spelled.join("scenes/copy.scene.json");

        s.last_error_banner = None;
        s.save_scene_to(&typed).unwrap();
        let now = std::fs::read(root.join(GUIDE)).unwrap();
        assert!(
            now == NOT_TEXT,
            "{how}: the file's bytes kept (held text: {})",
            now == held.as_bytes()
        );
        assert_eq!(others(&root), before, "{how}: nothing else written");
        assert!(copy.is_file(), "{how}: the map saved");
        let expected_path = if typed.is_relative() { &copy } else { &typed };
        assert_eq!(
            &s.scene_path, expected_path,
            "{how}: saved under the resolved project path or explicit absolute spelling"
        );
        assert_eq!(s.last_error_banner, None, "{how}");
        let doc = &s.scripts.drafts.documents[GUIDE];
        let kept = (doc.source.as_str(), doc.is_dirty());
        assert_eq!(
            kept,
            (held.as_str(), false),
            "{how}: the held copy kept, clean"
        );
        assert_eq!(
            (s.scripts.active_script.clone(), s.selected_entity),
            keep,
            "{how}"
        );
        s.refresh_validation();
        assert_eq!(studio_problems(&s), problems, "{how}");
    }

    // The neighbours keep their results under each spelling.
    let mut big_text = b"# ".to_vec();
    big_text.resize(300 * 1024, b'a');
    big_text.push(b'\n');
    let other = b"object Guide\nend\n".to_vec();
    for spelling in 0..4 {
        for case in [
            "unsaved edits",
            "gone",
            "other text",
            "text over the cap",
            "unreadable",
            "another folder",
        ] {
            let (_q, root) = with_prefabs();
            let holder = tempfile::tempdir_in(root.parent().unwrap()).unwrap();
            let spellings = root_spellings(&root, holder.path());
            let Some((how, mut spelled)) = spellings.get(spelling).cloned() else {
                continue;
            };
            if case == "another folder" && how != "through a symlinked folder" {
                continue;
            }
            let label = format!("{case}, {how}");
            let mut s = studio(&root);
            let held = s.scripts.drafts.documents[GUIDE].source.clone();
            let edited = format!("{held}# my edit\n");
            let mut written = root.join(GUIDE);
            let file = match case {
                "unsaved edits" => {
                    let registry = s.scripts.drafts.behavior_registry.clone();
                    let doc = s.scripts.drafts.documents.get_mut(GUIDE).unwrap();
                    doc.set_source(edited.clone(), &registry);
                    Some(NOT_TEXT.to_vec())
                }
                "gone" => None,
                "other text" | "unreadable" => Some(other.clone()),
                "text over the cap" => Some(big_text.clone()),
                _ => {
                    let there = holder.path().join("there");
                    std::fs::create_dir_all(there.join("scenes")).unwrap();
                    std::fs::create_dir_all(there.join("behaviors")).unwrap();
                    std::fs::write(there.join(GUIDE), NOT_TEXT).unwrap();
                    std::os::unix::fs::symlink(&there, holder.path().join("there-link")).unwrap();
                    spelled = holder.path().join("there-link");
                    written = there.join(GUIDE);
                    None
                }
            };
            match &file {
                Some(bytes) => std::fs::write(root.join(GUIDE), bytes).unwrap(),
                None if case == "gone" => std::fs::remove_file(root.join(GUIDE)).unwrap(),
                None => {}
            }
            if case == "unreadable" && !make_unreadable(&root.join(GUIDE)) {
                eprintln!("skipped {label}: this user can read a file with no permissions");
                continue;
            }
            s.open_project_file(GUIDE);
            s.last_error_banner = None;
            let result = s.save_scene_to(&spelled.join("scenes/copy.scene.json"));
            if case == "unreadable" {
                restore_permissions(&written);
            }
            let refused = case == "unsaved edits";
            if refused {
                let banner = s.last_error_banner.clone().unwrap_or_default();
                assert!(result.is_err(), "{label}");
                assert!(
                    banner.contains("so it was not written")
                        && banner.contains(engine_scene::document::MAP_CHANGED_ON_DISK),
                    "{label}: {banner}"
                );
                assert_eq!(s.scripts.drafts.documents[GUIDE].source, edited, "{label}");
            } else {
                result.unwrap();
                assert_eq!(s.last_error_banner, None, "{label}");
            }
            let want = match case {
                "gone" | "another folder" => held.as_bytes(),
                _ => file.as_deref().unwrap(),
            };
            assert!(std::fs::read(&written).unwrap() == want, "{label}");
            assert_eq!(
                s.scripts.drafts.documents[GUIDE].is_dirty(),
                refused,
                "{label}"
            );
        }
    }
}

/// Opening a project judges a script whose path validation refuses (through `..`, absolute,
/// with a `.` or empty segment, spelled with backslashes) as validation and item 112's Files
/// marker do: it is never present, so Files lists it Missing, as for such a path with no file.
/// The project open used to look the path up unconfined, so a file outside the project, or the
/// project's own script under a refused spelling, left it unlisted. Now Studio ends the same
/// with or without a file outside the project: the same Files entries, problems, tabs, active
/// script, selection, banner and log. Its problems equal MCP's `scene_validate` (validation's
/// words); MCP's `project_files` does not list it (item 112's difference, unchanged); Play
/// refuses in validation's words; nothing outside the project is loaded, and nothing is
/// written inside or out.
/// The neighbours keep their marks: a script with no file, a symlink inside the project to a
/// script outside it, and a folder at a script's path are Missing; a backslash spelling of the
/// project's own script is present; a real script whose own name validation refuses (a colon)
/// is present in both hosts, as the project's scan lists it, while such a path the project lacks
/// stays Missing even when a project opened before listed a file there; an empty asset is
/// listed by neither host. Unix only: the folder names compared, a colon in a file name, and the
/// symlink.
#[cfg(unix)]
#[test]
fn the_project_open_judges_a_refused_script_path_as_validation_does() {
    const OUTSIDE: &str =
        "object Outside\n  on interact(player)\n    say \"outside\" to player\n  end\nend\n";
    let set_asset = |root: &Path, asset: &str| {
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        v["entities"]["2"]["components"]["patina.behavior"]["asset"] = json!(asset);
        std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
    };
    let state = |s: &StudioState| {
        let entries: Vec<(String, bool)> = s
            .files
            .entries
            .values()
            .map(|e| (e.rel_path.clone(), e.is_missing))
            .collect();
        let console: Vec<String> = s.console.iter().map(|e| e.text.clone()).collect();
        let tabs = (s.files.open_tabs.clone(), s.files.active_tab);
        let held: Vec<String> = s.scripts.drafts.documents.keys().cloned().collect();
        (
            entries,
            studio_problems(s),
            tabs,
            (s.scripts.active_script.clone(), s.selected_entity),
            (s.last_error_banner.clone(), console, held),
        )
    };
    for case in [
        "`..`, naming a script outside the project",
        "absolute, naming a script outside the project",
        "`..` spelled with backslashes",
        "a `.` segment, naming the project's own script",
        "an empty segment, naming the project's own script",
    ] {
        let mut ends = Vec::new();
        for outside_file in [true, false] {
            let (_q, root) = with_prefabs();
            let outside = tempfile::tempdir_in(root.parent().unwrap()).unwrap();
            let sibling = outside.path().file_name().unwrap().to_str().unwrap();
            let asset = match case {
                "`..`, naming a script outside the project" => {
                    format!("../{sibling}/outside.pscript")
                }
                "absolute, naming a script outside the project" => {
                    format!("{}/outside.pscript", outside.path().display())
                }
                "`..` spelled with backslashes" => format!("..\\{sibling}\\outside.pscript"),
                "a `.` segment, naming the project's own script" => format!("./{GUIDE}"),
                _ => GUIDE.replace('/', "//"),
            };
            let own = !asset.contains("outside");
            if own && !outside_file {
                continue;
            }
            if outside_file {
                std::fs::write(outside.path().join("outside.pscript"), OUTSIDE).unwrap();
            }
            set_asset(&root, &asset);
            let key = asset.replace('\\', "/");
            let label = if own {
                case.to_owned()
            } else {
                format!("{case} (file outside: {outside_file})")
            };
            let before = (files(&root), files(outside.path()));
            let mut s = studio(&root);
            assert_eq!(
                studio_listed(&s, &key),
                Some(true),
                "{label}: Missing in Files"
            );
            let mut c = open(&root, true);
            let mcp = mcp_problems(&mut c);
            assert_eq!(studio_problems(&s), mcp, "{label}");
            let refused: Vec<&Value> = mcp.iter().filter(|p| p["entity"] == "2").collect();
            assert_eq!(refused.len(), 1, "{label}: {mcp:?}");
            let reason = refused[0]["message"].as_str().unwrap().to_owned();
            assert!(
                reason.starts_with("Invalid value for `patina.behavior.asset`: "),
                "{reason}"
            );
            assert_eq!(
                mcp_listed(&mut c, &key),
                None,
                "{label}: MCP does not list it"
            );
            drop(c);
            assert!(
                s.scripts
                    .drafts
                    .documents
                    .values()
                    .all(|d| !d.source.contains("Outside")),
                "{label}: nothing loaded from outside"
            );
            // Each run has its own folders; compare with them named alike.
            let end = format!("{:?}", state(&s))
                .replace(&root.display().to_string(), "<root>")
                .replace(&outside.path().display().to_string(), "<outside>")
                .replace(sibling, "<outside>");
            ends.push(end);
            assert_eq!(s.last_error_banner, None, "{label}");
            let play = s.start_play().unwrap_err().to_string();
            assert_eq!(play, reason, "{label}: Play in validation's words");
            assert!(s.pie.is_none(), "{label}");
            let after = (files(&root), files(outside.path()));
            assert!(after == before, "{label}: nothing written, inside or out");
        }
        if let [with, without] = ends.as_slice() {
            assert_eq!(
                with, without,
                "{case}: Studio ends the same with or without the outside file"
            );
        }
    }

    // The neighbours keep their marks.
    for case in [
        "no file",
        "a symlink to a script outside",
        "a folder",
        "backslashes",
        "a colon in the file's name",
        "empty",
    ] {
        let (_q, root) = with_prefabs();
        let outside = tempfile::tempdir_in(root.parent().unwrap()).unwrap();
        std::fs::write(outside.path().join("outside.pscript"), OUTSIDE).unwrap();
        let (asset, key, mark) = match case {
            "no file" => (
                "behaviors/missing.pscript".to_owned(),
                "behaviors/missing.pscript",
                Some(true),
            ),
            "a symlink to a script outside" => {
                std::os::unix::fs::symlink(
                    outside.path().join("outside.pscript"),
                    root.join("behaviors/linked.pscript"),
                )
                .unwrap();
                (
                    "behaviors/linked.pscript".to_owned(),
                    "behaviors/linked.pscript",
                    Some(true),
                )
            }
            "a folder" => {
                std::fs::create_dir_all(root.join("behaviors/folder.pscript")).unwrap();
                (
                    "behaviors/folder.pscript".to_owned(),
                    "behaviors/folder.pscript",
                    Some(true),
                )
            }
            "backslashes" => (GUIDE.replace('/', "\\"), GUIDE, Some(false)),
            "a colon in the file's name" => {
                std::fs::write(root.join("behaviors/gu:ide.pscript"), "object Guide\nend\n")
                    .unwrap();
                (
                    "behaviors/gu:ide.pscript".to_owned(),
                    "behaviors/gu:ide.pscript",
                    Some(false),
                )
            }
            _ => (String::new(), "", None),
        };
        set_asset(&root, &asset);
        let s = studio(&root);
        assert_eq!(studio_listed(&s, key), mark, "{case}: as before");
        assert!(
            s.scripts
                .drafts
                .documents
                .values()
                .all(|d| !d.source.contains("Outside")),
            "{case}: nothing loaded from outside"
        );
        let mut c = open(&root, true);
        assert_eq!(studio_problems(&s), mcp_problems(&mut c), "{case}");
        if case == "a colon in the file's name" {
            assert_eq!(
                mcp_listed(&mut c, key),
                Some(false),
                "{case}: as MCP lists it"
            );
        }
    }

    // A project opened before listed a colon-named file this project lacks: still Missing.
    let colon = "sprites/x:y.png";
    let (_a, before) = with_prefabs();
    std::fs::create_dir_all(before.join("sprites")).unwrap();
    std::fs::write(before.join(colon), b"not looked at").unwrap();
    let mut s = studio(&before);
    assert_eq!(
        studio_listed(&s, colon),
        Some(false),
        "the first project lists its file"
    );
    let (_b, root) = with_prefabs();
    set_asset(&root, colon);
    s.open_project_directory(&root).unwrap();
    assert_eq!(
        studio_listed(&s, colon),
        Some(true),
        "a project opened before: as before"
    );
}

#[cfg(unix)]
/// How MCP, opened on the project with no `--scene`, takes its manifest's default scene: `Ok`
/// when it opens, or what it says when it does not.
fn mcp_opens_default_scene(root: &Path) -> Result<(), String> {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_patina-mcp"))
        .args(["--stdio", "--project"])
        .arg(root)
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())
    }
}

/// Opening a project picks a manifest default scene only as MCP confines one: named by plain
/// names (no root, no `..`, and no leading `.`), and a file inside the project once links are
/// followed. (MCP's suffix, backslash and colon rules are not applied, as before.) So it never picks one through `..` or an absolute path to a scene outside, a
/// symlink inside the project to a scene outside, a scene reached through a folder link that
/// leads outside, a leading `.`, a `..` between names or an absolute path naming one of the
/// project's own scenes, a folder at the path, or an empty default scene (the project folder).
/// Each now ends exactly as the same project whose default scene it lacks: Studio opens its
/// usual fallback map, with the same scene, tabs, Files entries, problems, selection, banner and
/// log. Studio used to open the scene outside (as its map), open the project's own scene through
/// a folder outside or under a refused spelling (or, for the absolute path, as the plain path
/// opens it), or fail to open on a folder or the empty name. Nothing is written inside
/// or out; Studio and MCP end the same with no file outside. MCP, opened with no `--scene`,
/// refuses each in its own words, as before; opened on the fallback map, its project files and
/// problems are those for the default scene the project lacks.
/// The neighbours keep their results: a default scene in the project opens, and so does one
/// with an empty segment or a `.` between names (skipped, as MCP reads them, which opens it
/// too), and so do links inside the project to its own scene or folder, and a default scene
/// under a project folder spelled through a link or with a trailing slash; one the project
/// lacks, no default scene, and a backslash spelling (a file name with a backslash on Unix) open
/// the fallback map. The fallback's own lookup is not confined: a
/// default naming the fallback map's path, a link there to a scene outside, is refused by the
/// pick and then opened by the fallback, exactly as with no default scene (MCP refuses it).
/// Unix only: folder names compared as text, the symlinks.
#[cfg(unix)]
#[test]
fn the_project_open_never_picks_a_default_scene_outside_the_project() {
    const OTHER_MAP: &str = "scenes/other.scene.json";
    let set_default = |root: &Path, scene: Option<&str>| {
        let manifest = match scene {
            Some(scene) => json!({"name": "Meadowbrook", "default_scene": scene}),
            None => json!({"name": "Meadowbrook"}),
        };
        std::fs::write(root.join("patina.project.json"), manifest.to_string()).unwrap();
    };
    // Studio's state after opening, with each run's folders named alike.
    let opened = |root: &Path, outside: &Path| -> Result<String, String> {
        let mut s = StudioState::new_with_sample();
        s.open_project_directory(root).map_err(|e| e.to_string())?;
        let entries: Vec<(String, bool)> = s
            .files
            .entries
            .values()
            .map(|e| (e.rel_path.clone(), e.is_missing))
            .collect();
        let console: Vec<String> = s.console.iter().map(|e| e.text.clone()).collect();
        let state = format!(
            "{:?}",
            (
                (s.scene_path.clone(), s.doc.entities.len()),
                (s.files.open_tabs.clone(), s.files.active_tab, entries),
                (studio_problems(&s), s.selected_entity),
                (s.last_error_banner.clone(), console),
            )
        );
        Ok(state
            .replace(&root.display().to_string(), "<root>")
            .replace(&outside.display().to_string(), "<outside>")
            .replace(outside.file_name().unwrap().to_str().unwrap(), "<outside>"))
    };
    // What MCP reports on the map Studio falls back to: its project files and problems.
    let mcp_on_map = |root: &Path| {
        let mut c = open(root, false);
        let page = c.call("project_files", json!({}), true);
        format!("{:?}", (page, mcp_problems(&mut c))).replace(&root.display().to_string(), "<root>")
    };
    let setup = |scene: Option<&str>| {
        let (q, root) = with_prefabs();
        let outside = tempfile::tempdir_in(root.parent().unwrap()).unwrap();
        std::fs::copy(root.join(MAIN), root.join(OTHER_MAP)).unwrap();
        // The scene outside has an entity of its own, so loading it shows.
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        v["entities"]["90"] = json!({"id": 90, "components": {}});
        v["next_entity_id"] = json!(91);
        let outside_text = serde_json::to_string_pretty(&v).unwrap();
        std::fs::write(outside.path().join("outside.scene.json"), &outside_text).unwrap();
        set_default(&root, scene);
        (q, root, outside)
    };

    // The result for a default scene the project lacks.
    let (_q, root, outside) = setup(Some("scenes/nothing.scene.json"));
    let missing = opened(&root, outside.path()).unwrap();
    assert!(
        missing.contains("<root>/scenes/meadowbrook.scene.json"),
        "{missing}"
    );
    let missing_mcp = mcp_opens_default_scene(&root);
    assert!(
        missing_mcp.is_err(),
        "MCP does not fall back: {missing_mcp:?}"
    );

    const INVALID: &str = "Invalid project default_scene path.";
    const OUTSIDE_WORDS: &str = "scene resolves outside the project";
    for (case, mcp_words) in [
        ("`..`, naming a scene outside the project", INVALID),
        ("absolute, naming a scene outside the project", INVALID),
        (
            "a symlink inside the project to a scene outside",
            OUTSIDE_WORDS,
        ),
        ("through a folder link that leads outside", OUTSIDE_WORDS),
        ("a leading `.`, naming the project's own scene", INVALID),
        (
            "a `..` between names, naming the project's own scene",
            INVALID,
        ),
        ("absolute, naming the project's own scene", INVALID),
        ("a folder at the path", "Is a directory"),
        ("an empty default scene", INVALID),
    ] {
        let (_q, root, outside) = setup(None);
        let sibling = outside
            .path()
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let scene = match case {
            "`..`, naming a scene outside the project" => {
                format!("../{sibling}/outside.scene.json")
            }
            "absolute, naming a scene outside the project" => {
                format!("{}/outside.scene.json", outside.path().display())
            }
            "a symlink inside the project to a scene outside" => {
                std::os::unix::fs::symlink(
                    outside.path().join("outside.scene.json"),
                    root.join("scenes/linked.scene.json"),
                )
                .unwrap();
                "scenes/linked.scene.json".to_owned()
            }
            "through a folder link that leads outside" => {
                std::os::unix::fs::symlink(outside.path(), root.join("scenes/away")).unwrap();
                std::os::unix::fs::symlink(
                    root.join(OTHER_MAP),
                    outside.path().join("back.scene.json"),
                )
                .unwrap();
                "scenes/away/back.scene.json".to_owned()
            }
            "a leading `.`, naming the project's own scene" => format!("./{OTHER_MAP}"),
            "a `..` between names, naming the project's own scene" => {
                "scenes/../scenes/other.scene.json".to_owned()
            }
            "absolute, naming the project's own scene" => {
                root.join(OTHER_MAP).display().to_string()
            }
            "an empty default scene" => String::new(),
            _ => {
                std::fs::create_dir_all(root.join("scenes/folder.scene.json")).unwrap();
                "scenes/folder.scene.json".to_owned()
            }
        };
        set_default(&root, Some(&scene));
        let before = (files(&root), files(outside.path()));
        let end = opened(&root, outside.path());
        let after = (files(&root), files(outside.path()));
        assert!(after == before, "{case}: nothing written, inside or out");
        let mcp = mcp_opens_default_scene(&root).unwrap_err();
        assert!(
            mcp.contains(mcp_words),
            "{case}: MCP refuses it, as before: {mcp}"
        );
        let on_map = mcp_on_map(&root);
        // The same, with nothing outside the project.
        std::fs::remove_dir_all(outside.path()).unwrap();
        std::fs::create_dir(outside.path()).unwrap();
        assert_eq!(
            opened(&root, outside.path()),
            end,
            "{case}: with no file outside"
        );
        assert_eq!(
            mcp_on_map(&root),
            on_map,
            "{case}: MCP with no file outside"
        );
        // The same project, its default scene one it lacks.
        set_default(&root, Some("scenes/nothing.scene.json"));
        let lacks = opened(&root, outside.path()).unwrap();
        assert!(
            lacks.contains("<root>/scenes/meadowbrook.scene.json"),
            "{lacks}"
        );
        assert_eq!(
            end.as_ref(),
            Ok(&lacks),
            "{case}: as a default scene the project lacks"
        );
        assert_eq!(
            mcp_on_map(&root),
            on_map,
            "{case}: MCP's files and problems"
        );
    }

    // The neighbours keep their results. An empty segment or a `.` between names opens the
    // map as Files spells it (item 163).
    for (case, scene, opens) in [
        ("a default scene in the project", Some(OTHER_MAP), OTHER_MAP),
        (
            "an empty segment",
            Some("scenes//other.scene.json"),
            OTHER_MAP,
        ),
        (
            "a `.` between names",
            Some("scenes/./other.scene.json"),
            OTHER_MAP,
        ),
        ("no default scene", None, MAIN),
        (
            "a backslash spelling",
            Some("scenes\\other.scene.json"),
            MAIN,
        ),
    ] {
        let (_q, root, outside) = setup(scene);
        let end = opened(&root, outside.path()).unwrap();
        assert!(end.contains(&format!("<root>/{opens}")), "{case}: {end}");
        if opens != MAIN {
            assert_eq!(
                mcp_opens_default_scene(&root),
                Ok(()),
                "{case}: MCP opens it"
            );
        } else {
            assert_eq!(end, missing, "{case}: the fallback map");
        }
    }

    // Links inside the project, and the project's folder spelled another way, still open it.
    for case in [
        "a file link inside to the project's scene",
        "a folder link inside to the project's folder",
        "the project's folder through a link",
        "the project's folder with a trailing slash",
    ] {
        let (_q, root, outside) = setup(None);
        let mut project = root.clone();
        let scene = match case {
            "a file link inside to the project's scene" => {
                std::os::unix::fs::symlink(
                    root.join(OTHER_MAP),
                    root.join("scenes/alias.scene.json"),
                )
                .unwrap();
                "scenes/alias.scene.json"
            }
            "a folder link inside to the project's folder" => {
                std::os::unix::fs::symlink(root.join("scenes"), root.join("scenes/inner")).unwrap();
                "scenes/inner/other.scene.json"
            }
            "the project's folder through a link" => {
                project = outside.path().join("project-link");
                std::os::unix::fs::symlink(&root, &project).unwrap();
                OTHER_MAP
            }
            _ => {
                project = std::path::PathBuf::from(format!("{}/", root.display()));
                OTHER_MAP
            }
        };
        set_default(&root, Some(scene));
        let mut s = StudioState::new_with_sample();
        s.open_project_directory(&project).unwrap();
        assert_eq!(s.scene_path, project.join(scene), "{case}");
        assert_eq!(
            s.files.open_tabs,
            vec![engine_editor::OpenTabKind::MapScene {
                rel_path: scene.to_owned()
            }],
            "{case}"
        );
        assert_eq!(
            mcp_opens_default_scene(&project),
            Ok(()),
            "{case}: MCP opens it"
        );
    }

    // The fallback's own lookup is not confined: the fallback map's path as the default, a link
    // to a scene outside, is refused by the pick and opened by the fallback, as with no default.
    let ends = [Some(MAIN), None].map(|scene| {
        let (_q, root, outside) = setup(scene);
        std::fs::remove_file(root.join(MAIN)).unwrap();
        std::os::unix::fs::symlink(outside.path().join("outside.scene.json"), root.join(MAIN))
            .unwrap();
        let end = opened(&root, outside.path()).unwrap();
        assert!(
            end.contains("<root>/scenes/meadowbrook.scene.json\", 13)"),
            "{end}"
        );
        if scene.is_some() {
            let mcp = mcp_opens_default_scene(&root).unwrap_err();
            assert!(mcp.contains(OUTSIDE_WORDS), "MCP refuses it: {mcp}");
        }
        end
    });
    assert_eq!(
        ends[0], ends[1],
        "the fallback's link: as with no default scene"
    );
}

/// Studio's state after `open` on a project, and the log lines that open added.
fn after_open(s: &mut StudioState, root: &Path) -> Result<String, String> {
    let logged = s.console.len();
    s.open_project_directory(root).map_err(|e| e.to_string())?;
    let f = &s.files;
    let console: Vec<&str> = s.console[logged..]
        .iter()
        .map(|e| e.text.as_str())
        .collect();
    Ok(format!(
        "{:#?}",
        (
            (&f.entries, &f.folders, &f.expanded_folders, &f.scan_notes),
            (&f.open_tabs, f.active_tab, &f.selected_row_key, f.rail_mode),
            (
                &f.project_name,
                &f.project_root,
                &s.scene_path,
                s.doc.entities.len()
            ),
            (
                studio_problems(s),
                s.selected_entity,
                &s.last_error_banner,
                console
            ),
        )
    ))
}

/// MCP has no script text box, so there is no box undo history on its side: a script reaches it
/// as a project file and in validation's problems, and an MCP session opens one project. For a
/// project Studio opened after another whose script was typed into and saved, Studio's
/// problems equal a fresh Studio's, MCP's problems for that project equal them too, and the
/// project's script file is its own.
#[test]
fn a_project_opened_after_typing_in_another_reports_as_a_fresh_one_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let qa = meadowbrook_copy();
    let a = qa.path().canonicalize().unwrap();
    let qb = meadowbrook_copy();
    let b = qb.path().canonicalize().unwrap();
    let own_b = format!(
        "# project b\n{}",
        std::fs::read_to_string(b.join(GUIDE)).unwrap()
    );
    std::fs::write(b.join(GUIDE), &own_b).unwrap();
    let mut fresh = StudioState::new_with_sample();
    fresh.open_project_directory(&b).unwrap();

    let mut s = StudioState::new_with_sample();
    s.open_project_directory(&a).unwrap();
    s.open_project_file(GUIDE);
    let typed = format!("{}XYZ", s.scripts.active_doc().unwrap().source);
    s.update_active_script_source(typed.clone());
    s.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert!(!s.has_any_unsaved_changes(), "saved");
    assert_eq!(std::fs::read_to_string(a.join(GUIDE)).unwrap(), typed);
    s.open_project_directory(&b).unwrap();
    assert_eq!(
        studio_problems(&s),
        studio_problems(&fresh),
        "Studio as fresh"
    );

    let mut c = open(&b, false);
    assert_eq!(
        mcp_problems(&mut c),
        studio_problems(&fresh),
        "MCP as fresh"
    );
    assert_eq!(std::fs::read_to_string(b.join(GUIDE)).unwrap(), own_b);
}

/// MCP has no Cards view, so no Say or Dialogue line box and no box undo history on its side
/// either, and no tool that returns a script's text: a script's Say lines reach it only in the
/// project file and in validation's problems. For a project Studio opened after another whose
/// script's first Say line was edited (the edit the Cards view's boxes make) and saved, the
/// script Studio shows is the project's own, clean; Studio's problems equal a fresh Studio's
/// and MCP's problems for that project equal them too (the edit itself adds no problem, so
/// these pin what both report); and the project's script file is its own.
#[test]
fn a_project_opened_after_a_say_line_edit_in_another_reports_as_a_fresh_one_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let qa = meadowbrook_copy();
    let a = qa.path().canonicalize().unwrap();
    let qb = meadowbrook_copy();
    let b = qb.path().canonicalize().unwrap();
    let first = "Welcome to Meadowbrook! The old bridge is east of here.";
    let guide_b = std::fs::read_to_string(b.join(GUIDE)).unwrap();
    assert!(guide_b.contains(first));
    let own_b = guide_b.replace(first, "Project b says hello at its own gate.");
    std::fs::write(b.join(GUIDE), &own_b).unwrap();
    let mut fresh = StudioState::new_with_sample();
    fresh.open_project_directory(&b).unwrap();

    let mut s = StudioState::new_with_sample();
    s.open_project_directory(&a).unwrap();
    s.open_project_file(GUIDE);
    let span = s
        .scripts
        .active_doc()
        .unwrap()
        .cards
        .iter()
        .flat_map(|g| &g.cards)
        .find_map(|c| match &c.kind {
            engine_script::ScriptCardKind::If { then_cards, .. } => {
                then_cards.iter().find_map(|tc| match &tc.kind {
                    engine_script::ScriptCardKind::Say { literal_span, .. } => *literal_span,
                    _ => None,
                })
            }
            _ => None,
        })
        .expect("the first Say line");
    s.edit_active_script_card_say(span, "Welcome XYZ");
    let typed = s.scripts.active_doc().unwrap().source.clone();
    assert!(typed.contains("say \"Welcome XYZ\""), "edited: {typed}");
    s.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert!(!s.has_any_unsaved_changes(), "saved");
    assert_eq!(std::fs::read_to_string(a.join(GUIDE)).unwrap(), typed);
    s.open_project_directory(&b).unwrap();
    s.open_project_file(GUIDE);
    let doc = s.scripts.active_doc().unwrap();
    assert_eq!(
        (doc.source.as_str(), doc.is_dirty()),
        (own_b.as_str(), false),
        "the script shown is the project's own"
    );
    assert_eq!(
        studio_problems(&s),
        studio_problems(&fresh),
        "Studio as fresh"
    );

    let mut c = open(&b, false);
    assert_eq!(
        mcp_problems(&mut c),
        studio_problems(&fresh),
        "MCP as fresh"
    );
    assert_eq!(std::fs::read_to_string(b.join(GUIDE)).unwrap(), own_b);
}

/// MCP has no script text box or Cards view, so no box undo history on its side, and no tool
/// that returns a script's text: a script reaches it only as a project file and in validation's
/// problems. For a project whose script Studio edited into one that does not compile (its text
/// replaced) and then discarded at its tab's close, the script Studio shows again is the file's own, clean;
/// Studio's problems equal a fresh Studio's (the edit's problem gone), MCP's problems for that
/// project equal them too, and the file is unchanged. Studio's Discard already restored all of
/// this before the box fix, so these pin what Studio and MCP report rather than detect the box
/// history.
#[test]
fn a_script_edit_discarded_in_studio_reports_as_a_fresh_project_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let qa = meadowbrook_copy();
    let a = qa.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(a.join(GUIDE)).unwrap();
    let mut fresh = StudioState::new_with_sample();
    fresh.open_project_directory(&a).unwrap();

    let mut s = StudioState::new_with_sample();
    s.open_project_directory(&a).unwrap();
    s.open_project_file(GUIDE);
    s.update_active_script_source(BROKEN.to_owned());
    s.refresh_validation();
    assert_ne!(
        studio_problems(&s),
        studio_problems(&fresh),
        "the edit does not compile"
    );
    let tab = s
        .files
        .open_tabs
        .iter()
        .position(|t| matches!(t, engine_scene::project_files::OpenTabKind::Script { rel_path } if rel_path == GUIDE))
        .expect("guide's tab");
    s.request_close_tab(tab);
    assert_eq!(s.files.pending_close_dirty_tab, Some(tab), "prompted");
    s.force_discard_and_close_tab(tab);
    assert!(!s.has_any_unsaved_changes(), "discarded");
    s.open_project_file(GUIDE);
    s.refresh_validation();
    let doc = s.scripts.active_doc().unwrap();
    assert_eq!(
        (doc.source.as_str(), doc.is_dirty()),
        (own.as_str(), false),
        "the script shown is the file's own"
    );
    assert_eq!(
        studio_problems(&s),
        studio_problems(&fresh),
        "Studio as fresh"
    );

    let mut c = open(&a, false);
    assert_eq!(
        mcp_problems(&mut c),
        studio_problems(&fresh),
        "MCP as fresh"
    );
    assert_eq!(std::fs::read_to_string(a.join(GUIDE)).unwrap(), own);
}

/// MCP has no current project to reopen and no verb that opens another: each session opens the
/// one project its `--project` names, resolved once. Through another spelling of the same folder
/// (a `..` segment, a symlink, a path relative to its working folder), it reports what it reports
/// through the folder as written: the same problems (here the broken script's) and the same
/// project files.
#[cfg(unix)]
#[test]
fn mcp_reports_a_project_alike_through_any_spelling_of_its_folder() {
    use super::meadowbrook::meadowbrook_copy;
    let q = meadowbrook_copy();
    let root = q.path().canonicalize().unwrap();
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    let links = tempfile::tempdir().unwrap();
    let link = links.path().join("linked");
    std::os::unix::fs::symlink(&root, &link).unwrap();
    let name = root.file_name().unwrap().to_str().unwrap();
    let cwd = std::env::current_dir().unwrap();
    let ups = "../".repeat(cwd.components().count() - 1);
    let text = root.display().to_string();
    let report = |project: &Path| {
        let mut c = open(project, false);
        (
            mcp_problems(&mut c),
            c.call("project_files", json!({}), true)["entries"].clone(),
        )
    };
    let own = report(&root);
    assert!(!uncompilable(&own.0).is_empty(), "{own:?}");
    for spelling in [
        format!("{text}/../{name}"),
        link.display().to_string(),
        format!("{ups}{}", text.trim_start_matches('/')),
    ] {
        assert_eq!(report(Path::new(&spelling)), own, "{spelling}");
    }
}

/// Opening a sample-assets project after another project leaves Files exactly as a fresh
/// session opening it does. After a sample-assets project, Studio used to keep the previous
/// project's prefab, sprite and sound entries (only maps and scripts were dropped), listed as
/// present files: a stale prefab row named the other project's prefab, and opening a stale
/// sprite path opened its preview where a fresh session opens nothing. And after any project, a
/// folder row for the previous project's script subfolder stayed, empty, also when a project of
/// its own was opened second. Now the entries, folders, expanded folders, tabs, selection,
/// scene, problems, banner and the open's log lines equal a fresh open's, and opening that stale
/// path then ends with a fresh session's tabs, active tab and banner; MCP's `project_files` for the new project lists none of them, as before, and
/// its problems equal Studio's. The result does not depend on reading the previous project (it
/// is unreadable for that open, where this user cannot read it anyway), and none of its bytes
/// change.
/// The other orders (a project of its own, or one with its own `Prefabs` or `assets` folder and
/// no Meadowbrook map, opened after a sample-assets project, and a sample-assets project opened
/// after one of its own) list no stale entry, as before, and now equal a fresh open (they kept
/// the folder row); script entries are never carried; an entry or
/// script subfolder the new project has (a sprite and a prefab at the previous project's paths,
/// the prefab with another id) is the new project's; the previous project's prefabs are not
/// registered (see the next test). Unix only: the unreadable previous project.
#[cfg(unix)]
#[test]
fn a_sample_assets_project_opened_second_lists_only_its_own_files() {
    use super::meadowbrook::meadowbrook_copy;
    use std::os::unix::fs::PermissionsExt;
    let write = |root: &Path, files: &[(&str, Vec<u8>)]| {
        for (rel, bytes) in files {
            std::fs::create_dir_all(root.join(rel).parent().unwrap()).unwrap();
            std::fs::write(root.join(rel), bytes).unwrap();
        }
    };
    let kit = super::rename_prefab_references::kit;
    // The first project: Meadowbrook with prefabs, a sprite, a sound and a script of its own,
    // and a sprite and a prefab at paths the second project also has.
    let first = || {
        let (q, a) = with_prefabs();
        write(
            &a,
            &[
                ("sprites/a_only.png", b"png".to_vec()),
                ("sprites/shared.png", b"png-a".to_vec()),
                ("sounds/a_only.ogg", b"ogg".to_vec()),
                ("prefabs/a_only.prefab.json", kit("npc.a_only").into_bytes()),
                ("behaviors/a_only.pscript", b"# a".to_vec()),
                ("behaviors/a_sub/a_sub.pscript", b"# a".to_vec()),
            ],
        );
        (q, a)
    };
    let stale = [
        "sprites/a_only.png",
        "sounds/a_only.ogg",
        "prefabs/a_only.prefab.json",
        "prefabs/held_kit.prefab.json",
        "behaviors/a_only.pscript",
    ];
    let second = |own: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        write(
            &b,
            &[
                ("sprites/shared.png", b"png-b".to_vec()),
                ("sprites/b_only.png", b"png".to_vec()),
                (
                    "prefabs/guide_kit.prefab.json",
                    kit("npc.b_kit").into_bytes(),
                ),
                ("behaviors/b_sub/b_sub.pscript", b"# b".to_vec()),
            ],
        );
        match own {
            "its own" => std::fs::write(
                b.join("patina.project.json"),
                json!({"name": "B", "include_sample_assets": false}).to_string(),
            )
            .unwrap(),
            "its own assets folder" => {
                std::fs::rename(b.join(MAIN), b.join("scenes/b.scene.json")).unwrap();
                write(&b, &[("assets/b.txt", b"b".to_vec())]);
            }
            "its own Prefabs folder" => {
                std::fs::rename(b.join(MAIN), b.join("scenes/b.scene.json")).unwrap();
                write(
                    &b,
                    &[("Prefabs/b.prefab.json", kit("npc.b_own").into_bytes())],
                );
            }
            _ => {}
        }
        (q, b)
    };
    let fresh = |b: &Path| after_open(&mut StudioState::new_with_sample(), b).unwrap();

    // A sample-assets project after a sample-assets project.
    let (_qa, a) = first();
    let (_qb, b) = second("sample assets");
    let expected = fresh(&b);
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    let a_files = files(&a);
    // The first project, unreadable for the second open; its mode is restored however it ends.
    struct Readable<'a>(&'a Path);
    impl Drop for Readable<'_> {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
        }
    }
    let guard = Readable(&a);
    std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
    let unreadable = std::fs::read_dir(&a).is_err();
    let end = after_open(&mut s, &b);
    drop(guard);
    eprintln!("the first project unreadable for the second open: {unreadable}");
    assert_eq!(files(&a), a_files, "nothing of the first project changed");
    assert!(
        !s.files.folders.iter().any(|f| f == "Scripts/a_sub"),
        "no stale folder row"
    );
    assert!(
        s.files.folders.iter().any(|f| f == "Scripts/b_sub"),
        "the second project's own"
    );
    assert_eq!(
        end.unwrap(),
        expected,
        "as a fresh open of the second project"
    );
    let mut c = open(&b, false);
    for path in stale {
        assert_eq!(
            studio_listed(&s, path),
            None,
            "{path}: not in Studio's Files"
        );
        assert_eq!(
            mcp_listed(&mut c, path),
            None,
            "{path}: not in MCP's project_files"
        );
    }
    // The second project's own files, and the built-in entries a fresh session lists.
    for path in [
        "sprites/shared.png",
        "sprites/b_only.png",
        "prefabs/guide_kit.prefab.json",
    ] {
        assert_eq!(
            studio_listed(&s, path),
            Some(false),
            "{path}: the second project's"
        );
    }
    let built_in = engine_editor::ProjectExplorerState::new_with_sample().entries;
    let built_in: Vec<_> = built_in
        .values()
        .filter(|e| !matches!(e.kind, ProjectItemKind::MapScene | ProjectItemKind::Script))
        .collect();
    assert!(!built_in.is_empty());
    for e in built_in {
        assert_eq!(
            s.files.entries.get(&e.rel_path),
            Some(e),
            "built in: {}",
            e.rel_path
        );
    }
    assert_eq!(
        s.files.entries["prefabs/guide_kit.prefab.json"]
            .placeable_prefab
            .as_deref(),
        Some("npc.b_kit"),
        "the second project's prefab at the shared path"
    );
    assert_eq!(
        studio_problems(&s),
        mcp_problems(&mut c),
        "Problems equal MCP's"
    );
    drop(c);
    // Opening the stale path ends as it does in a fresh session.
    let mut f = StudioState::new_with_sample();
    f.open_project_directory(&b).unwrap();
    for t in [&mut s, &mut f] {
        t.open_project_file("sprites/a_only.png");
    }
    assert_eq!(
        format!(
            "{:?}",
            (&s.files.open_tabs, s.files.active_tab, &s.last_error_banner)
        ),
        format!(
            "{:?}",
            (&f.files.open_tabs, f.files.active_tab, &f.last_error_banner)
        ),
        "opening the first project's sprite path"
    );
    // The first project's prefabs are not registered, as in a fresh session.
    assert!(s.prefabs.get("npc.a_only").is_none() && f.prefabs.get("npc.a_only").is_none());

    // The neighbours keep their results.
    for (case, first_own, second_own) in [
        (
            "a project of its own after a sample-assets one",
            false,
            "its own",
        ),
        (
            "its own Prefabs folder after a sample-assets one",
            false,
            "its own Prefabs folder",
        ),
        (
            "its own assets folder after a sample-assets one",
            false,
            "its own assets folder",
        ),
        (
            "a sample-assets project after one of its own",
            true,
            "sample assets",
        ),
    ] {
        let (_qa, a) = first();
        if first_own {
            std::fs::write(
                a.join("patina.project.json"),
                json!({"name": "A", "include_sample_assets": false}).to_string(),
            )
            .unwrap();
        }
        let (_qb, b) = second(second_own);
        let expected = fresh(&b);
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        assert_eq!(after_open(&mut s, &b).unwrap(), expected, "{case}");
        for path in stale {
            assert_eq!(studio_listed(&s, path), None, "{case}: {path}");
        }
        assert!(
            !s.files.folders.iter().any(|f| f == "Scripts/a_sub"),
            "{case}: folder"
        );
    }
}

#[cfg(unix)]
/// A prefab file `id` whose behavior is the script `asset`, named `name`.
fn prefab_using(id: &str, name: &str, asset: &str) -> Vec<u8> {
    json!({
        "schema_version": 1, "prefab_id": id, "display_name": name,
        "category": "Characters", "thumbnail": null,
        "components": {
            "engine.name": {"value": name},
            "patina.behavior": {"asset": asset}
        }
    })
    .to_string()
    .into_bytes()
}

#[cfg(unix)]
/// Studio's prefab registry, every prefab as its file would be written.
fn registered(s: &StudioState) -> Vec<String> {
    s.prefabs
        .iter()
        .map(|p| p.to_json_pretty().unwrap())
        .collect()
}

/// Opening a different project leaves Studio's prefab registry exactly as a fresh session
/// opening it does: the built-in pack and the project's own prefabs, for a sample-assets project,
/// and the project's own alone for one of its own. A sample-assets project opened after another
/// project used to keep that project's prefabs registered (Place lists the registry), and one
/// after a sample-assets one that redefined a built-in prefab kept that version (opening a scene
/// of another project kept them too). So the second project's map resolved a
/// prefab only the first defined: Studio reported that prefab's script missing (and listed it in
/// Files with its subfolder row) instead of the missing prefab MCP and a fresh open report, and
/// its built-in `npc.ranger` used the first project's version. Now the registry, Files, scene,
/// problems, banner and the open's log lines equal a fresh open's; placing the first project's
/// prefab then ends as it does in a fresh session (the existing unknown-prefab refusal); for a
/// sample-assets project MCP's problems equal Studio's (MCP always registers the built-in pack,
/// so for a project of its own they differ, as for a fresh open). The result does not depend on reading the first project (unreadable
/// for that open, where this user cannot read it anyway), and none of its bytes change.
/// The neighbours keep their results: the second project's own prefab at the first project's
/// path and id is the second project's; a project of its own opened after either kind has only
/// its own prefabs; going back to a project opened before ends as a fresh open of it. Unix only:
/// the unreadable first project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_registers_only_its_own_prefabs() {
    use super::meadowbrook::meadowbrook_copy;
    use std::os::unix::fs::PermissionsExt;
    const A_SCRIPT: &str = "behaviors/a_sub/x.pscript";
    let own = |root: &Path| {
        std::fs::write(
            root.join("patina.project.json"),
            json!({"name": "Own", "include_sample_assets": false}).to_string(),
        )
        .unwrap();
    };
    // The first project: Meadowbrook with prefabs of its own, one redefining `npc.ranger`.
    let first = |kind: &str| {
        let (q, a) = with_prefabs();
        std::fs::write(
            a.join("prefabs/a_only.prefab.json"),
            prefab_using("npc.a_only", "A Only", A_SCRIPT),
        )
        .unwrap();
        std::fs::write(
            a.join("prefabs/ranger.prefab.json"),
            prefab_using("npc.ranger", "A's Ranger", GUIDE),
        )
        .unwrap();
        if kind == "its own" {
            own(&a);
        }
        (q, a)
    };
    // The second project: its map names `npc.a_only` and the built-in `npc.ranger`, and it has
    // its own `npc.guide_kit` at the first project's path.
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        let mut map: Value =
            serde_json::from_str(&std::fs::read_to_string(b.join(MAIN)).unwrap()).unwrap();
        map["entities"]["40"] = json!({"id": 40, "prefab": "npc.a_only",
            "components": {"engine.transform": {"xy": [0.0, 0.0]}}});
        map["next_entity_id"] = json!(41);
        std::fs::write(b.join(MAIN), serde_json::to_string_pretty(&map).unwrap()).unwrap();
        std::fs::create_dir_all(b.join("prefabs")).unwrap();
        std::fs::write(
            b.join("prefabs/guide_kit.prefab.json"),
            prefab_using("npc.guide_kit", "B's Kit", GUIDE),
        )
        .unwrap();
        if kind == "its own" {
            own(&b);
        }
        (q, b)
    };
    let fresh = |b: &Path| {
        let mut f = StudioState::new_with_sample();
        let end = after_open(&mut f, b).unwrap();
        (f, end)
    };
    let display = |s: &StudioState, id: &str| s.prefabs.get(id).map(|p| p.display_name.clone());

    for (case, first_kind, second_kind) in [
        (
            "sample assets after sample assets",
            "sample assets",
            "sample assets",
        ),
        ("sample assets after its own", "its own", "sample assets"),
        ("its own after sample assets", "sample assets", "its own"),
        ("its own after its own", "its own", "its own"),
    ] {
        let (_qa, a) = first(first_kind);
        let (_qb, b) = second(second_kind);
        let (mut f, expected) = fresh(&b);
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        let a_files = files(&a);
        // The first project, unreadable for the second open; its mode is restored however it ends.
        struct Readable<'a>(&'a Path);
        impl Drop for Readable<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let guard = Readable(&a);
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
        let unreadable = std::fs::read_dir(&a).is_err();
        let end = after_open(&mut s, &b);
        drop(guard);
        eprintln!("{case}: the first project unreadable for the second open: {unreadable}");
        assert_eq!(
            files(&a),
            a_files,
            "{case}: nothing of the first project changed"
        );
        assert_eq!(
            registered(&s),
            registered(&f),
            "{case}: the prefab registry"
        );
        assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
        // What a fresh open has, named.
        let sample = second_kind == "sample assets";
        assert_eq!(display(&s, "npc.a_only"), None, "{case}");
        // The built-in pack resolves in every project; Place offers it as the project declares.
        assert!(
            display(&s, "player.spawn").is_some(),
            "{case}: the built-in pack"
        );
        assert_eq!(s.place_offers_starter, sample, "{case}: offered");
        let ranger = display(&s, "npc.ranger");
        assert!(ranger.is_some(), "{case}: the built-in ranger");
        assert_ne!(ranger.as_deref(), Some("A's Ranger"), "{case}");
        assert_eq!(
            display(&s, "npc.guide_kit").as_deref(),
            Some("B's Kit"),
            "{case}"
        );
        assert_eq!(studio_listed(&s, A_SCRIPT), None, "{case}: no Files entry");
        assert!(
            !s.files.folders.iter().any(|f| f == "Scripts/a_sub"),
            "{case}: no row"
        );
        // Both hosts register the built-in pack (ADR-0014 Phase 2): the problems are equal for
        // either kind of project.
        let mut c = open(&b, false);
        assert_eq!(
            studio_problems(&s),
            mcp_problems(&mut c),
            "{case}: Problems equal MCP's"
        );
        // Placing the first project's prefab ends as it does in a fresh session.
        let place = |t: &mut StudioState| {
            let r = t
                .place_prefab_at("npc.a_only", glam::Vec2::ZERO)
                .map_err(|e| e.to_string());
            (r, t.doc.entities.len(), t.last_error_banner.clone())
        };
        let placed = place(&mut s);
        assert!(placed.0.is_err(), "{case}: {placed:?}");
        assert_eq!(
            placed,
            place(&mut f),
            "{case}: placing the first project's prefab"
        );
    }

    // Opening a scene of another project (Open Scene, desktop `--scene`) registers that
    // project's prefabs as a fresh session opening the same scene does.
    for first_kind in ["sample assets", "its own"] {
        let (_qa, a) = first(first_kind);
        let (_qb, b) = second("sample assets");
        let mut f = StudioState::new_with_sample();
        f.open_scene_from(&b.join(MAIN)).unwrap();
        let mut s = StudioState::new_with_sample();
        s.open_project_directory(&a).unwrap();
        s.open_scene_from(&b.join(MAIN)).unwrap();
        let case = format!("a scene of another project, after {first_kind}");
        assert_eq!(
            registered(&s),
            registered(&f),
            "{case}: the prefab registry"
        );
        assert_eq!(display(&s, "npc.a_only"), None, "{case}");
        assert!(
            display(&s, "player.spawn").is_some(),
            "{case}: the built-in pack"
        );
        assert_eq!(
            display(&s, "npc.guide_kit").as_deref(),
            Some("B's Kit"),
            "{case}"
        );
        assert_eq!(studio_problems(&s), studio_problems(&f), "{case}: problems");
        assert_eq!(studio_listed(&s, A_SCRIPT), None, "{case}: no Files entry");
    }

    // Back to a project opened before, through another one, as a fresh open of it.
    let (_qa, a) = first("sample assets");
    let (_qb, b) = second("sample assets");
    let (f, expected) = fresh(&b);
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &b).unwrap();
    after_open(&mut s, &a).unwrap();
    assert_eq!(
        after_open(&mut s, &b).unwrap(),
        expected,
        "back to the second project"
    );
    assert_eq!(
        registered(&s),
        registered(&f),
        "back to the second project: the registry"
    );
}

#[cfg(unix)]
/// The Files filter as Studio holds it: the text, the visible rows, the expanded folders and
/// the selected row.
fn filter_state(s: &StudioState) -> String {
    format!(
        "{:#?}",
        (
            &s.files.filter_query,
            s.build_project_tree_rows(),
            &s.files.expanded_folders,
            &s.files.selected_row_key,
        )
    )
}

/// Opening a different project leaves the Files filter exactly as a fresh session opening it
/// does: no filter text, and nothing saved for clearing it. Studio used to keep a filter typed in
/// the previous project, so the new project's Files opened filtered by it, and clearing it then
/// restored the previous project's expanded folders and selected row (a row the new project may
/// not have), also after typing a new filter in the new project; a project of its own opened
/// second did the same. Now the filter, rows, expanded folders and selected row equal a fresh
/// open's before and after clearing, and after typing and clearing a filter of the new
/// project's own; the rest of Studio's state after the open does too, and MCP's problems equal
/// Studio's for a sample-assets project. The result does not depend on reading the previous
/// project (unreadable for that open, where this user cannot read it anyway), and none of its
/// bytes change.
/// The neighbours keep their results: a filter typed and cleared within one project restores
/// that project's own expanded folders and selected row; a collapsed folder with no filter
/// starts as built in in the next project (item 131); opening a scene of another project with a
/// filter active starts Files afresh; reopening the current project keeps its filter. Unix only:
/// the unreadable previous project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_starts_with_no_files_filter() {
    use super::meadowbrook::meadowbrook_copy;
    use std::os::unix::fs::PermissionsExt;
    const HELD: &str = "prefabs/held_kit.prefab.json";
    let own = |root: &Path| {
        std::fs::write(
            root.join("patina.project.json"),
            json!({"name": "Own", "include_sample_assets": false}).to_string(),
        )
        .unwrap();
    };
    // In the first project: Prefabs collapsed, its held kit selected, then a filter typed.
    let filter_in_first = |s: &mut StudioState| {
        s.files.expanded_folders.remove("Prefabs");
        s.files.expanded_folders.insert("Sounds".to_owned());
        s.files.selected_row_key = Some(format!("file:{HELD}"));
        s.files.set_filter("kit".to_owned());
    };
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        if kind == "its own" {
            own(&b);
        }
        (q, b)
    };

    for second_kind in ["sample assets", "its own"] {
        let case = format!("a project of {second_kind} after a filter in another");
        let (_qa, a) = with_prefabs();
        let (_qb, b) = second(second_kind);
        let mut f = StudioState::new_with_sample();
        let expected = after_open(&mut f, &b).unwrap();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        filter_in_first(&mut s);
        assert!(
            s.build_project_tree_rows()
                .iter()
                .any(|r| r.key == format!("file:{HELD}"))
        );
        let a_files = files(&a);
        struct Readable<'a>(&'a Path);
        impl Drop for Readable<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let guard = Readable(&a);
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
        let unreadable = std::fs::read_dir(&a).is_err();
        let end = after_open(&mut s, &b);
        drop(guard);
        eprintln!("{case}: the first project unreadable for the second open: {unreadable}");
        assert_eq!(
            files(&a),
            a_files,
            "{case}: nothing of the first project changed"
        );
        assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
        assert_eq!(
            filter_state(&s),
            filter_state(&f),
            "{case}: the filter after the open"
        );
        assert_eq!(s.files.filter_query, "", "{case}: no filter text");
        // Clearing the filter (as the × does) stays at the fresh result.
        for t in [&mut s, &mut f] {
            t.files.set_filter(String::new());
        }
        assert_eq!(filter_state(&s), filter_state(&f), "{case}: after clearing");
        assert_ne!(
            s.files.selected_row_key,
            Some(format!("file:{HELD}")),
            "{case}"
        );
        assert!(
            s.files.expanded_folders.contains("Prefabs"),
            "{case}: Prefabs as built in"
        );
        // A filter of the new project's own, typed and cleared, restores the new project's state.
        for t in [&mut s, &mut f] {
            t.files.expanded_folders.remove("Maps");
            t.files.set_filter("guide".to_owned());
        }
        assert_eq!(filter_state(&s), filter_state(&f), "{case}: a new filter");
        for t in [&mut s, &mut f] {
            t.files.set_filter(String::new());
        }
        assert_eq!(
            filter_state(&s),
            filter_state(&f),
            "{case}: the new filter cleared"
        );
        assert!(
            !s.files.expanded_folders.contains("Maps"),
            "{case}: the new project's own"
        );
        if second_kind == "sample assets" {
            let mut c = open(&b, false);
            assert_eq!(
                mcp_listed(&mut c, HELD),
                None,
                "{case}: MCP lists no held kit"
            );
            assert_eq!(
                studio_problems(&s),
                mcp_problems(&mut c),
                "{case}: Problems equal MCP's"
            );
        }
    }

    // The neighbours keep their results.
    // A filter typed and cleared within one project restores that project's own state.
    let (_qa, a) = with_prefabs();
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    filter_in_first(&mut s);
    s.files.set_filter(String::new());
    assert_eq!(
        s.files.selected_row_key,
        Some(format!("file:{HELD}")),
        "within one project"
    );
    assert!(
        !s.files.expanded_folders.contains("Prefabs"),
        "within one project"
    );
    assert!(
        s.files.expanded_folders.contains("Sounds"),
        "within one project"
    );
    // A collapsed folder with no filter starts as built in in the next project.
    let (_qb, b) = second("sample assets");
    let mut f = StudioState::new_with_sample();
    let expected = after_open(&mut f, &b).unwrap();
    assert_eq!(
        after_open(&mut s, &b).unwrap(),
        expected,
        "no filter, a folder collapsed"
    );
    assert_eq!(
        filter_state(&s),
        filter_state(&f),
        "no filter, a folder collapsed"
    );
    // Reopening the current project keeps its filter.
    s.files.set_filter("guide".to_owned());
    let before = filter_state(&s);
    s.open_project_directory(&b).unwrap();
    assert_eq!(filter_state(&s), before, "reopening the current project");
    // Opening a scene of another project with a filter active starts Files afresh.
    let (_qa2, a2) = with_prefabs();
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a2).unwrap();
    filter_in_first(&mut s);
    s.open_scene_from(&b.join(MAIN)).unwrap();
    let mut f = StudioState::new_with_sample();
    f.open_scene_from(&b.join(MAIN)).unwrap();
    assert_eq!(
        filter_state(&s),
        filter_state(&f),
        "a scene of another project"
    );
    for t in [&mut s, &mut f] {
        t.files.set_filter(String::new());
    }
    assert_eq!(
        filter_state(&s),
        filter_state(&f),
        "a scene of another project, cleared"
    );
}

#[cfg(unix)]
/// Confirms the pending Files dialog as its Rename, Move or Move to Trash button does: the
/// operation on the dialog's path, closing the dialog when it succeeds. `None` when no dialog is
/// pending (nothing to confirm).
fn confirm_pending(s: &mut StudioState) -> Option<Result<String, String>> {
    use engine_scene::project_files::PendingFileDialog;
    let done = match s.files.pending_file_dialog.clone()? {
        PendingFileDialog::Rename { old_rel, new_name } => {
            s.rename_project_file(&old_rel, &new_name)
        }
        PendingFileDialog::Move {
            old_rel,
            target_dir,
        } => s.move_project_file(&old_rel, &target_dir),
        PendingFileDialog::ConfirmTrash { rel_path, .. } => {
            s.trash_project_file(&rel_path).map(|()| rel_path)
        }
        PendingFileDialog::NewBehavior { name, place, .. } => {
            engine_scene::file_ops::new_behavior_path(&s.files, &name, &place)
                .and_then(|path| s.create_project_script(&path))
        }
        PendingFileDialog::NewPrefab { name, space } => s
            .new_prefab_path(&name)
            .and_then(|path| s.create_project_prefab(&path, space)),
    }
    .map_err(|e| e.to_string());
    if done.is_ok() {
        s.files.pending_file_dialog = None;
    }
    Some(done)
}

#[cfg(unix)]
/// What a confirmed (or refused) Files dialog can change: the dialog, entries, folders, tabs,
/// scene, problems, banner, the last log line and the file undo stack.
fn file_dialog_state(s: &StudioState) -> String {
    let f = &s.files;
    format!(
        "{:#?}",
        (
            (&f.pending_file_dialog, &f.file_undo_stack),
            (&f.entries, &f.folders, &f.open_tabs, f.active_tab),
            (&s.scene_path, s.doc.entities.len(), studio_problems(s)),
            (&s.last_error_banner, s.console.last().map(|e| &e.text)),
        )
    )
}

/// Opening a different project leaves no Files dialog pending, exactly as a fresh session
/// opening it does. Studio used to keep a Rename, Move or Move to Trash dialog opened in the
/// previous project, so it still showed after the open, and confirming it renamed, moved or
/// trashed the new project's file at the previous project's path (a rename or move re-pointing
/// the new map's references; each recording an undo step) where a fresh session has nothing to
/// confirm; for a path the new project lacks, confirming refused with a banner. Now, for each
/// dialog and both kinds of second project, the open ends as a fresh open's, no dialog is
/// pending, nothing can be confirmed, and none of the new project's files change; MCP's
/// `project_files` lists the new project's guide present, and its problems equal Studio's, for
/// the sample-assets project. The result does not depend on reading the previous project
/// (unreadable for that open), and none of its bytes change.
/// The neighbours keep their results: a dialog confirmed within one project acts on that
/// project; an open refused for unsaved edits, or one that fails to load a map, keeps the
/// dialog with the project it was opened in; reopening the current project keeps its dialog;
/// opening a scene of another project ends as a fresh session opening it, with no dialog. Unix
/// only: the unreadable previous project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_keeps_no_pending_files_dialog() {
    use super::meadowbrook::meadowbrook_copy;
    use super::rename_prefab_references::HELD;
    use engine_scene::project_files::PendingFileDialog;
    use std::os::unix::fs::PermissionsExt;
    let dialog = |s: &StudioState, kind: &str, path: &str| match kind {
        "rename" => PendingFileDialog::Rename {
            old_rel: path.to_owned(),
            new_name: "renamed".to_owned(),
        },
        "move" => PendingFileDialog::Move {
            old_rel: path.to_owned(),
            target_dir: "behaviors/north".to_owned(),
        },
        _ => PendingFileDialog::ConfirmTrash {
            rel_path: path.to_owned(),
            dependents: s.dependents_of_project_file(path),
        },
    };
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        if kind == "its own" {
            std::fs::write(
                b.join("patina.project.json"),
                json!({"name": "Own", "include_sample_assets": false}).to_string(),
            )
            .unwrap();
        }
        (q, b)
    };

    // GUIDE is at the same path in both projects; HELD only in the first.
    for (kind, path) in [
        ("rename", GUIDE),
        ("move", GUIDE),
        ("trash", GUIDE),
        ("rename", HELD),
        ("trash", HELD),
    ] {
        for second_kind in ["sample assets", "its own"] {
            let case = format!("a {kind} dialog on {path}, then a project of {second_kind}");
            let (_qa, a) = with_prefabs();
            let (_qb, b) = second(second_kind);
            let mut f = StudioState::new_with_sample();
            let expected = after_open(&mut f, &b).unwrap();
            let mut s = StudioState::new_with_sample();
            after_open(&mut s, &a).unwrap();
            let d = dialog(&s, kind, path);
            s.files.pending_file_dialog = Some(d);
            let a_files = files(&a);
            struct Readable<'a>(&'a Path);
            impl Drop for Readable<'_> {
                fn drop(&mut self) {
                    let _ =
                        std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
                }
            }
            let guard = Readable(&a);
            std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
            let unreadable = std::fs::read_dir(&a).is_err();
            let end = after_open(&mut s, &b);
            drop(guard);
            eprintln!("{case}: the first project unreadable for the second open: {unreadable}");
            assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
            assert_eq!(
                s.files.pending_file_dialog, None,
                "{case}: no dialog pending"
            );
            assert_eq!(
                file_dialog_state(&s),
                file_dialog_state(&f),
                "{case}: after the open"
            );
            // Confirming, as the dialog's button does, has nothing to act on, as in a fresh session.
            let b_files = files(&b);
            let confirmed = confirm_pending(&mut s);
            eprintln!("{case}: confirmed: {confirmed:?}");
            assert_eq!(
                confirmed,
                confirm_pending(&mut f),
                "{case}: nothing to confirm"
            );
            assert_eq!(
                files(&b),
                b_files,
                "{case}: no file of the new project changed"
            );
            assert_eq!(
                file_dialog_state(&s),
                file_dialog_state(&f),
                "{case}: after confirming"
            );
            assert_eq!(
                files(&a),
                a_files,
                "{case}: nothing of the first project changed"
            );
            if second_kind == "sample assets" {
                let mut c = open(&b, false);
                assert_eq!(
                    mcp_listed(&mut c, GUIDE),
                    Some(false),
                    "{case}: the guide is there"
                );
                assert_eq!(
                    studio_listed(&s, GUIDE),
                    Some(false),
                    "{case}: in Studio too"
                );
                assert_eq!(
                    mcp_listed(&mut c, HELD),
                    None,
                    "{case}: MCP lists no held kit"
                );
                assert_eq!(
                    studio_problems(&s),
                    mcp_problems(&mut c),
                    "{case}: as MCP's"
                );
            }
        }
    }

    // The neighbours keep their results.
    // A dialog confirmed within one project acts on that project's file.
    for (kind, to) in [
        ("rename", "behaviors/renamed.pscript"),
        ("move", "behaviors/north/guide.pscript"),
        ("trash", GUIDE),
    ] {
        let (_qa, a) = with_prefabs();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        let d = dialog(&s, kind, GUIDE);
        s.files.pending_file_dialog = Some(d);
        assert_eq!(
            confirm_pending(&mut s),
            Some(Ok(to.to_owned())),
            "{kind} within one project"
        );
        assert_eq!(
            s.files.pending_file_dialog, None,
            "{kind} within one project"
        );
        assert!(!a.join(GUIDE).exists(), "{kind} within one project");
        assert_eq!(
            s.files.file_undo_stack.len(),
            1,
            "{kind} within one project"
        );
    }
    // An open refused for unsaved edits keeps the dialog, with the project it was opened in.
    let (_qa, a) = with_prefabs();
    let (_qb, b) = second("sample assets");
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    let d = dialog(&s, "rename", GUIDE);
    s.files.pending_file_dialog = Some(d.clone());
    s.set_entity_property(
        SceneEntityId(2),
        "engine.name",
        "value",
        json!("Edited"),
        None,
    )
    .unwrap();
    let b_files = files(&b);
    assert!(
        s.open_project_directory(&b).is_err(),
        "refused for unsaved edits"
    );
    assert_eq!(
        s.files.pending_file_dialog,
        Some(d.clone()),
        "refused for unsaved edits"
    );
    assert_eq!(
        s.files.project_root.as_deref(),
        Some(a.as_path()),
        "still the first"
    );
    assert_eq!(files(&b), b_files, "refused for unsaved edits");
    s.undo().unwrap();
    assert!(!s.has_any_unsaved_changes(), "the edit undone");
    // An open that fails to load a map keeps it too.
    let empty = tempfile::tempdir().unwrap();
    let failed = s
        .open_project_directory(empty.path())
        .unwrap_err()
        .to_string();
    assert!(
        !failed.contains("Save or discard"),
        "a load failure, not the refusal: {failed}"
    );
    assert_eq!(
        s.files.pending_file_dialog,
        Some(d.clone()),
        "no map to open"
    );
    // Reopening the current project keeps its dialog.
    let d = dialog(&s, "rename", GUIDE);
    s.files.pending_file_dialog = Some(d.clone());
    s.open_project_directory(&a).unwrap();
    assert_eq!(
        s.files.pending_file_dialog,
        Some(d),
        "reopening the current project"
    );
    // Opening a scene of another project ends as a fresh session opening it, with no dialog.
    s.open_scene_from(&b.join(MAIN)).unwrap();
    let mut f = StudioState::new_with_sample();
    f.open_scene_from(&b.join(MAIN)).unwrap();
    assert_eq!(
        s.files.pending_file_dialog, None,
        "a scene of another project"
    );
    assert_eq!(
        file_dialog_state(&s),
        file_dialog_state(&f),
        "a scene of another project"
    );
    assert_eq!(confirm_pending(&mut s), None, "a scene of another project");
}

/// Answers the pending close prompt for an unsaved tab as its window's buttons do: the window
/// drops a prompt whose tab is gone, and otherwise Save & Close, Discard Changes or Cancel act on
/// the tab at the prompt's index. `None` when no prompt is pending (the window does not show).
fn answer_close_prompt(s: &mut StudioState, choice: &str) -> Option<String> {
    let idx = s.files.pending_close_dirty_tab?;
    let Some(tab) = s.files.open_tabs.get(idx).cloned() else {
        s.files.pending_close_dirty_tab = None;
        return Some("dropped: no tab at that index".to_owned());
    };
    let done = match choice {
        "save" => format!(
            "{:?}",
            s.confirm_save_and_close_tab(idx).map_err(|e| e.to_string())
        ),
        "discard" => {
            s.force_discard_and_close_tab(idx);
            "discarded".to_owned()
        }
        _ => {
            s.files.pending_close_dirty_tab = None;
            "cancelled".to_owned()
        }
    };
    Some(format!("{} {done}", tab.canonical_path()))
}

#[cfg(unix)]
/// The close prompt, every tab with its unsaved mark, the active tab, the held guide's text, the
/// banner and the last log line.
fn close_prompt_state(s: &StudioState) -> String {
    let tabs: Vec<(String, bool)> = s
        .files
        .open_tabs
        .iter()
        .map(|t| {
            let path = t.canonical_path().to_owned();
            let dirty = s.is_project_path_dirty(&path);
            (path, dirty)
        })
        .collect();
    format!(
        "{:#?}",
        (
            s.files.pending_close_dirty_tab,
            tabs,
            s.files.active_tab,
            s.scripts.drafts.documents.get(GUIDE).map(|d| &d.source),
            &s.last_error_banner,
            s.console.last().map(|e| &e.text),
        )
    )
}

/// Opening a different project leaves no close prompt for an unsaved tab pending, exactly as a
/// fresh session opening it does, and this held at `52aadf4` already: the project open's scan
/// (`ProjectExplorerState::scan_project_directory`) clears the prompt with the tabs. The real
/// path to a second open with the prompt showing: an unsaved tab's close raises the prompt, its
/// window is not modal, Save All saves everything while it shows, and nothing unsaved is left to
/// refuse the open. After the open, the prompt state, tabs, banner and log equal a fresh
/// open's, and with the new project's tabs at the prompt's index unsaved, answering as the
/// window would has nothing to act on: nothing is saved, closed or discarded, and none of the
/// new project's files change; MCP's problems equal Studio's for the sample-assets project. The
/// result does not depend on reading the previous project (unreadable for that open), and none
/// of its bytes change.
/// The neighbours keep their results: the prompt answered within one project saves and closes,
/// discards and closes, or keeps the draft; an open refused for unsaved edits, or one that fails
/// to load a map, keeps the prompt with the project it was raised in; reopening the current
/// project keeps it; opening a scene of another project ends as a fresh session opening it,
/// with no prompt. Unix only: the unreadable previous project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_keeps_no_close_prompt_for_an_unsaved_tab() {
    use super::meadowbrook::meadowbrook_copy;
    use engine_editor::CommandAction;
    use std::os::unix::fs::PermissionsExt;
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        if kind == "its own" {
            std::fs::write(
                b.join("patina.project.json"),
                json!({"name": "Own", "include_sample_assets": false}).to_string(),
            )
            .unwrap();
        }
        (q, b)
    };
    // The guide's tab opened and edited, and the map edited when `map` (Rowan renamed).
    let edit = |s: &mut StudioState, text: &str, map: bool| {
        s.open_project_file(GUIDE);
        let source = s.scripts.drafts.documents[GUIDE].source.clone();
        s.update_active_script_source(format!("{source}\n# {text}\n"));
        if map {
            s.set_entity_property(SceneEntityId(2), "engine.name", "value", json!(text), None)
                .unwrap();
        }
    };
    let guide_tab = |s: &StudioState| {
        s.files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == GUIDE)
            .unwrap()
    };
    // The prompt raised for the guide's tab, or for the map's (index 0).
    let raise = |s: &mut StudioState, on: &str| {
        edit(s, "first", on == "map");
        let idx = if on == "map" { 0 } else { guide_tab(s) };
        s.request_close_tab(idx);
        assert_eq!(
            s.files.pending_close_dirty_tab,
            Some(idx),
            "the prompt for {on}"
        );
        idx
    };

    for on in ["script", "map"] {
        for second_kind in ["sample assets", "its own"] {
            for choice in ["save", "discard"] {
                let case =
                    format!("a prompt on the {on} tab, a project of {second_kind}, {choice}");
                let (_qa, a) = with_prefabs();
                let (_qb, b) = second(second_kind);
                let mut f = StudioState::new_with_sample();
                let expected = after_open(&mut f, &b).unwrap();
                let mut s = StudioState::new_with_sample();
                after_open(&mut s, &a).unwrap();
                let idx = raise(&mut s, on);
                // Save All while the prompt shows; nothing unsaved is left to refuse the open.
                s.execute_command_action(CommandAction::SaveAll);
                assert!(!s.has_any_unsaved_changes(), "{case}: all saved");
                assert_eq!(
                    s.files.pending_close_dirty_tab,
                    Some(idx),
                    "{case}: still showing"
                );
                let a_files = files(&a);
                struct Readable<'a>(&'a Path);
                impl Drop for Readable<'_> {
                    fn drop(&mut self) {
                        let _ = std::fs::set_permissions(
                            self.0,
                            std::fs::Permissions::from_mode(0o755),
                        );
                    }
                }
                let guard = Readable(&a);
                std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
                let unreadable = std::fs::read_dir(&a).is_err();
                let end = after_open(&mut s, &b);
                drop(guard);
                eprintln!("{case}: the first project unreadable for the open: {unreadable}");
                assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
                assert_eq!(s.files.pending_close_dirty_tab, None, "{case}: no prompt");
                assert_eq!(
                    close_prompt_state(&s),
                    close_prompt_state(&f),
                    "{case}: the open"
                );
                if second_kind == "sample assets" {
                    let mut c = open(&b, false);
                    assert_eq!(
                        studio_problems(&s),
                        mcp_problems(&mut c),
                        "{case}: as MCP's"
                    );
                }
                // The new project's tabs at the prompt's index, unsaved: nothing to answer.
                for t in [&mut s, &mut f] {
                    edit(t, "second", true);
                }
                let b_files = files(&b);
                let answered = answer_close_prompt(&mut s, choice);
                eprintln!("{case}: answered: {answered:?}");
                assert_eq!(
                    answered,
                    answer_close_prompt(&mut f, choice),
                    "{case}: nothing"
                );
                assert_eq!(
                    close_prompt_state(&s),
                    close_prompt_state(&f),
                    "{case}: answered"
                );
                assert!(
                    s.is_project_path_dirty(GUIDE) && s.is_project_path_dirty(MAIN),
                    "{case}"
                );
                assert_eq!(
                    files(&b),
                    b_files,
                    "{case}: no file of the new project changed"
                );
                assert_eq!(
                    files(&a),
                    a_files,
                    "{case}: nothing of the first project changed"
                );
            }
        }
    }

    // The neighbours keep their results.
    // Answered within one project: Save & Close saves the guide and closes its tab; Discard
    // Changes drops the edit and closes it; Cancel keeps the draft and the tab.
    for (choice, saved, closed) in [
        ("save", true, true),
        ("discard", false, true),
        ("cancel", false, false),
    ] {
        let (_qa, a) = with_prefabs();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        let before = std::fs::read_to_string(a.join(GUIDE)).unwrap();
        raise(&mut s, "script");
        assert!(
            answer_close_prompt(&mut s, choice).is_some(),
            "{choice} within one project"
        );
        assert_eq!(
            s.files.pending_close_dirty_tab, None,
            "{choice} within one project"
        );
        let changed = std::fs::read_to_string(a.join(GUIDE)).unwrap() != before;
        assert_eq!(changed, saved, "{choice}: the guide saved");
        let open = s
            .files
            .open_tabs
            .iter()
            .any(|t| t.canonical_path() == GUIDE);
        assert_eq!(open, !closed, "{choice}: the tab closed");
        assert_eq!(
            s.is_project_path_dirty(GUIDE),
            !closed,
            "{choice}: the draft"
        );
    }
    // An open refused for unsaved edits keeps the prompt, with the project it was raised in.
    let (_qa, a) = with_prefabs();
    let (_qb, b) = second("sample assets");
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    let idx = raise(&mut s, "script");
    let b_files = files(&b);
    assert!(
        s.open_project_directory(&b).is_err(),
        "refused for unsaved edits"
    );
    assert_eq!(
        s.files.pending_close_dirty_tab,
        Some(idx),
        "refused for unsaved edits"
    );
    assert_eq!(
        s.files.project_root.as_deref(),
        Some(a.as_path()),
        "still the first"
    );
    assert_eq!(files(&b), b_files, "refused for unsaved edits");
    // An open that fails to load a map keeps it too (after Save All, so not the refusal).
    s.execute_command_action(CommandAction::SaveAll);
    assert!(!s.has_any_unsaved_changes(), "all saved");
    let empty = tempfile::tempdir().unwrap();
    let failed = s
        .open_project_directory(empty.path())
        .unwrap_err()
        .to_string();
    assert!(
        !failed.contains("Save or discard"),
        "a load failure, not the refusal: {failed}"
    );
    assert_eq!(s.files.pending_close_dirty_tab, Some(idx), "no map to open");
    // Reopening the current project keeps it.
    s.open_project_directory(&a).unwrap();
    assert_eq!(
        s.files.pending_close_dirty_tab,
        Some(idx),
        "reopening the current project"
    );
    // Opening a scene of another project ends as a fresh session opening it, with no prompt.
    s.open_scene_from(&b.join(MAIN)).unwrap();
    let mut f = StudioState::new_with_sample();
    f.open_scene_from(&b.join(MAIN)).unwrap();
    assert_eq!(
        s.files.pending_close_dirty_tab, None,
        "a scene of another project"
    );
    assert_eq!(
        close_prompt_state(&s),
        close_prompt_state(&f),
        "a scene of another project"
    );
}

/// Opening a different project leaves no request to focus the Files filter box pending, exactly
/// as a fresh session opening it does. Find Project File (Ctrl+Shift+F, its menu item or the
/// palette) asks the filter box for keyboard focus the next time the Files panel draws; when the panel
/// does not draw in between (Project Files collapsed in the Advanced layout), Studio used to
/// keep the request through a project open, so the new project's filter box took focus when
/// next shown, where a fresh session's does not (the panel's own focus is checked in
/// `engine_editor`'s `files_ui` tests). Now, after either kind of second project, the request
/// and item 133's filter state equal a fresh open's, as does the rest of the open; MCP's
/// `project_files` and problems for the sample-assets project are as before. The result does
/// not depend on reading the previous project (unreadable for that open), and none of its
/// bytes change.
/// The neighbours keep their results: the request stays pending within one project until the
/// panel draws; an open refused for unsaved edits, or one that fails to load a map, keeps it
/// with the project it was made in; reopening the current project keeps it; opening a scene of
/// another project ends as a fresh session opening it, with none. Unix only: the unreadable
/// previous project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_keeps_no_filter_focus_request() {
    use super::meadowbrook::meadowbrook_copy;
    use super::rename_prefab_references::HELD;
    use engine_editor::CommandAction;
    use std::os::unix::fs::PermissionsExt;
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        if kind == "its own" {
            std::fs::write(
                b.join("patina.project.json"),
                json!({"name": "Own", "include_sample_assets": false}).to_string(),
            )
            .unwrap();
        }
        (q, b)
    };
    let focus = |s: &StudioState| (s.files.request_filter_focus, filter_state(s));

    for second_kind in ["sample assets", "its own"] {
        let case = format!("Find Project File, then a project of {second_kind}");
        let (_qa, a) = with_prefabs();
        let (_qb, b) = second(second_kind);
        let mut f = StudioState::new_with_sample();
        let expected = after_open(&mut f, &b).unwrap();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        s.execute_command_action(CommandAction::FindProjectFile);
        assert!(s.files.request_filter_focus, "{case}: requested");
        let a_files = files(&a);
        struct Readable<'a>(&'a Path);
        impl Drop for Readable<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let guard = Readable(&a);
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
        let unreadable = std::fs::read_dir(&a).is_err();
        let end = after_open(&mut s, &b);
        drop(guard);
        eprintln!("{case}: the first project unreadable for the open: {unreadable}");
        assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
        assert!(!s.files.request_filter_focus, "{case}: no focus request");
        assert_eq!(
            focus(&s),
            focus(&f),
            "{case}: the request and filter as a fresh open's"
        );
        assert_eq!(
            files(&a),
            a_files,
            "{case}: nothing of the first project changed"
        );
        if second_kind == "sample assets" {
            let mut c = open(&b, false);
            assert_eq!(
                mcp_listed(&mut c, GUIDE),
                Some(false),
                "{case}: the guide is there"
            );
            assert_eq!(
                mcp_listed(&mut c, HELD),
                None,
                "{case}: MCP lists no held kit"
            );
            assert_eq!(
                studio_problems(&s),
                mcp_problems(&mut c),
                "{case}: as MCP's"
            );
        }
    }

    // The neighbours keep their results.
    // Within one project the request stays pending until the panel draws.
    let (_qa, a) = with_prefabs();
    let (_qb, b) = second("sample assets");
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    s.execute_command_action(CommandAction::FindProjectFile);
    s.open_project_file(GUIDE);
    assert!(s.files.request_filter_focus, "within one project");
    // An open refused for unsaved edits keeps it, with the project it was made in.
    s.set_entity_property(
        SceneEntityId(2),
        "engine.name",
        "value",
        json!("Edited"),
        None,
    )
    .unwrap();
    assert!(
        s.open_project_directory(&b).is_err(),
        "refused for unsaved edits"
    );
    assert!(s.files.request_filter_focus, "refused for unsaved edits");
    assert_eq!(
        s.files.project_root.as_deref(),
        Some(a.as_path()),
        "still the first"
    );
    s.undo().unwrap();
    assert!(!s.has_any_unsaved_changes(), "the edit undone");
    // An open that fails to load a map keeps it too.
    let empty = tempfile::tempdir().unwrap();
    let failed = s
        .open_project_directory(empty.path())
        .unwrap_err()
        .to_string();
    assert!(
        !failed.contains("Save or discard"),
        "a load failure, not the refusal: {failed}"
    );
    assert!(s.files.request_filter_focus, "no map to open");
    // Reopening the current project keeps it.
    s.open_project_directory(&a).unwrap();
    assert!(
        s.files.request_filter_focus,
        "reopening the current project"
    );
    // Opening a scene of another project ends as a fresh session opening it, with none.
    s.open_scene_from(&b.join(MAIN)).unwrap();
    let mut f = StudioState::new_with_sample();
    f.open_scene_from(&b.join(MAIN)).unwrap();
    assert_eq!(focus(&s), focus(&f), "a scene of another project");
}

/// Opening a different project leaves no request to focus the Files tree pending, exactly as a
/// fresh session opening it does. Toggle Project Files (Ctrl+Shift+E, its menu item or the
/// palette) asks the tree for keyboard focus the next time the Files panel draws; when the panel
/// does not draw in between (Project Files collapsed in the Advanced layout), Studio used to
/// keep the request through a project open, so the new project's tree took focus when next
/// shown, where a fresh session's does not (the panel's own focus is checked in
/// `engine_editor`'s `files_ui` tests). Now, after either kind of second project, both focus
/// requests and item 133's filter state equal a fresh open's, as does the rest of the open;
/// MCP's `project_files` and problems for the sample-assets project are as before. The result
/// does not depend on reading the previous project (unreadable for that open), and none of its
/// bytes change.
/// The neighbours keep their results: the request stays pending within one project until the
/// panel draws; an open refused for unsaved edits, or one that fails to load a map, keeps it
/// with the project it was made in; reopening the current project keeps it; opening a scene of
/// another project ends with a fresh session's requests and filter state, with none. Unix only:
/// the unreadable previous project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_keeps_no_tree_focus_request() {
    use super::meadowbrook::meadowbrook_copy;
    use super::rename_prefab_references::HELD;
    use engine_editor::CommandAction;
    use std::os::unix::fs::PermissionsExt;
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        if kind == "its own" {
            std::fs::write(
                b.join("patina.project.json"),
                json!({"name": "Own", "include_sample_assets": false}).to_string(),
            )
            .unwrap();
        }
        (q, b)
    };
    let focus = |s: &StudioState| {
        (
            s.files.request_tree_focus,
            s.files.request_filter_focus,
            filter_state(s),
        )
    };

    for second_kind in ["sample assets", "its own"] {
        let case = format!("Toggle Project Files, then a project of {second_kind}");
        let (_qa, a) = with_prefabs();
        let (_qb, b) = second(second_kind);
        let mut f = StudioState::new_with_sample();
        let expected = after_open(&mut f, &b).unwrap();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        s.execute_command_action(CommandAction::ToggleProjectFiles);
        assert!(s.files.request_tree_focus, "{case}: requested");
        let a_files = files(&a);
        struct Readable<'a>(&'a Path);
        impl Drop for Readable<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let guard = Readable(&a);
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
        let unreadable = std::fs::read_dir(&a).is_err();
        let end = after_open(&mut s, &b);
        drop(guard);
        eprintln!("{case}: the first project unreadable for the open: {unreadable}");
        assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
        assert!(!s.files.request_tree_focus, "{case}: no focus request");
        assert_eq!(
            focus(&s),
            focus(&f),
            "{case}: the requests and filter as a fresh open's"
        );
        assert_eq!(
            files(&a),
            a_files,
            "{case}: nothing of the first project changed"
        );
        if second_kind == "sample assets" {
            let mut c = open(&b, false);
            assert_eq!(
                mcp_listed(&mut c, GUIDE),
                Some(false),
                "{case}: the guide is there"
            );
            assert_eq!(
                mcp_listed(&mut c, HELD),
                None,
                "{case}: MCP lists no held kit"
            );
            assert_eq!(
                studio_problems(&s),
                mcp_problems(&mut c),
                "{case}: as MCP's"
            );
        }
    }

    // The neighbours keep their results.
    // Within one project the request stays pending until the panel draws.
    let (_qa, a) = with_prefabs();
    let (_qb, b) = second("sample assets");
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    s.execute_command_action(CommandAction::ToggleProjectFiles);
    s.open_project_file(GUIDE);
    assert!(s.files.request_tree_focus, "within one project");
    // An open refused for unsaved edits keeps it, with the project it was made in.
    s.set_entity_property(
        SceneEntityId(2),
        "engine.name",
        "value",
        json!("Edited"),
        None,
    )
    .unwrap();
    assert!(
        s.open_project_directory(&b).is_err(),
        "refused for unsaved edits"
    );
    assert!(s.files.request_tree_focus, "refused for unsaved edits");
    assert_eq!(
        s.files.project_root.as_deref(),
        Some(a.as_path()),
        "still the first"
    );
    s.undo().unwrap();
    assert!(!s.has_any_unsaved_changes(), "the edit undone");
    // An open that fails to load a map keeps it too.
    let empty = tempfile::tempdir().unwrap();
    let failed = s
        .open_project_directory(empty.path())
        .unwrap_err()
        .to_string();
    assert!(
        !failed.contains("Save or discard"),
        "a load failure, not the refusal: {failed}"
    );
    assert!(s.files.request_tree_focus, "no map to open");
    // Reopening the current project keeps it.
    s.open_project_directory(&a).unwrap();
    assert!(s.files.request_tree_focus, "reopening the current project");
    // Opening a scene of another project ends with a fresh session's requests and filter state.
    s.open_scene_from(&b.join(MAIN)).unwrap();
    let mut f = StudioState::new_with_sample();
    f.open_scene_from(&b.join(MAIN)).unwrap();
    assert_eq!(focus(&s), focus(&f), "a scene of another project");
}

/// The close prompt for an unsaved tab acts only on the tab it was raised for. Its window is not
/// modal, so while it shows other tabs can close and a map tab can be retargeted, and the prompt
/// holds a tab index that Studio used to leave where it was. A clean tab before the prompt's
/// closed or trashed, or the prompt's own file trashed, moved a later tab under it: the window
/// named that tab, and Discard Changes threw away its unsaved edits (Save & Close wrote it).
/// With no tab after, the prompt was dropped. Save Scene As onto a map already open removed the
/// old map's tab, moving the prompt onto another tab or off the end. When the prompt's own map
/// tab was retargeted (Save Scene As, or Open Scene, a template or sample, New Scene or an LDtk
/// import through the Unsaved Changes window, or Save Scene As onto a map already open), the
/// window named the new map or the next tab, and Save & Close wrote it (a sample, a new scene or
/// an import never saved) and closed its tab. Now a tab
/// removed before the prompt's moves it down one, as the active tab
/// moves, and the prompt's own tab removed or retargeted clears it, as the window drops a prompt
/// whose tab is gone; answering acts on the tab it was raised for, or on nothing, and no other
/// tab's edits are saved, discarded or closed. Following its tab onto the only tab left (where
/// it used to be dropped), Save & Close writes it and leaves the only tab open, as it did when
/// the prompt's tab came first. MCP has no tab or close-prompt verb; for the same
/// project its `project_files` lists the files and its problems equal Studio's.
/// The neighbours keep their results: answered with no tab closed it acts on its tab; a tab
/// closed after the prompt's leaves it; Save All saving its tab leaves it on that tab; renaming
/// its file follows it; trashing its file with no tab after leaves no prompt acting on a tab
/// (the window used to drop it; it is cleared now); Save Scene As to a new name with the prompt
/// on a script leaves it on the script.
#[test]
fn the_close_prompt_acts_only_on_the_tab_it_was_raised_for() {
    use engine_editor::CommandAction;
    const SECOND: &str = "behaviors/second.pscript";
    const THIRD: &str = "behaviors/third.pscript";
    const NORTH: &str = "scenes/north.scene.json";
    let setup = || {
        let (q, a) = with_prefabs();
        for p in [SECOND, THIRD] {
            std::fs::copy(a.join(GUIDE), a.join(p)).unwrap();
        }
        std::fs::copy(a.join(MAIN), a.join(NORTH)).unwrap();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        (q, a, s)
    };
    let edit = |s: &mut StudioState, p: &str| {
        s.open_project_file(p);
        let src = s.scripts.drafts.documents[p].source.clone();
        s.update_active_script_source(format!("{src}\n# edited {p}\n"));
    };
    let edit_map = |s: &mut StudioState| {
        s.set_entity_property(
            SceneEntityId(2),
            "engine.name",
            "value",
            json!("Edited"),
            None,
        )
        .unwrap();
    };
    let tab = |s: &StudioState, p: &str| {
        s.files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == p)
    };
    let prompt_for = |s: &StudioState| {
        s.files.pending_close_dirty_tab.map(|i| {
            s.files
                .open_tabs
                .get(i)
                .map(|t| t.canonical_path().to_owned())
        })
    };
    let held = |s: &StudioState, p: &str| {
        s.scripts
            .drafts
            .documents
            .get(p)
            .map(|d| (d.source.clone(), s.is_project_path_dirty(p)))
    };
    let raise = |s: &mut StudioState, p: &str| {
        s.request_close_tab(tab(s, p).unwrap());
        assert_eq!(prompt_for(s), Some(Some(p.to_owned())), "raised for {p}");
    };
    let read = |a: &Path, p: &str| std::fs::read(a.join(p)).ok();

    // A clean tab before the prompt's closed or trashed, or the prompt's own file trashed, with
    // an unsaved tab after it.
    for how in [
        "the guide closed",
        "the guide trashed",
        "its own file trashed",
    ] {
        for choice in ["save", "discard", "cancel"] {
            let case = format!("{how}, then {choice}");
            let (_q, a, mut s) = setup();
            s.open_project_file(GUIDE);
            edit(&mut s, SECOND);
            edit(&mut s, THIRD);
            raise(&mut s, SECOND);
            let (second, third) = (held(&s, SECOND).unwrap(), held(&s, THIRD));
            let (second_disk, third_disk) = (read(&a, SECOND), read(&a, THIRD));
            match how {
                "the guide closed" => s.request_close_tab(tab(&s, GUIDE).unwrap()),
                "the guide trashed" => s.trash_project_file(GUIDE).unwrap(),
                _ => s.trash_project_file(SECOND).unwrap(),
            }
            assert_eq!(
                tab(&s, GUIDE).is_some(),
                how == "its own file trashed",
                "{case}"
            );
            let answered = answer_close_prompt(&mut s, choice);
            assert_eq!(held(&s, THIRD), third, "{case}: the third's edits kept");
            assert_eq!(read(&a, THIRD), third_disk, "{case}: the third not written");
            assert!(tab(&s, THIRD).is_some(), "{case}: the third still open");
            if how == "its own file trashed" {
                assert_eq!(answered, None, "{case}: no prompt left");
                continue;
            }
            let answered = answered.unwrap();
            assert!(answered.starts_with(SECOND), "{case}: {answered}");
            assert_eq!(s.files.pending_close_dirty_tab, None, "{case}: answered");
            assert_eq!(tab(&s, SECOND).is_some(), choice == "cancel", "{case}");
            let saved = read(&a, SECOND);
            match choice {
                "save" => assert_eq!(saved, Some(second.0.into_bytes()), "{case}: written"),
                "discard" => {
                    assert_eq!(saved, second_disk, "{case}");
                    assert!(!held(&s, SECOND).unwrap().1, "{case}: discarded");
                }
                _ => assert_eq!(held(&s, SECOND), Some(second), "{case}: kept"),
            }
        }
    }
    // With no tab after the prompt's.
    let (_q, a, mut s) = setup();
    s.open_project_file(GUIDE);
    edit(&mut s, SECOND);
    raise(&mut s, SECOND);
    let second = held(&s, SECOND).unwrap().0;
    s.request_close_tab(tab(&s, GUIDE).unwrap());
    assert_eq!(
        prompt_for(&s),
        Some(Some(SECOND.to_owned())),
        "no tab after"
    );
    let answered = answer_close_prompt(&mut s, "save").unwrap();
    assert!(answered.starts_with(SECOND), "no tab after: {answered}");
    assert_eq!(read(&a, SECOND), Some(second.into_bytes()), "no tab after");
    // MCP has no tab verb; it lists the same files and its problems equal Studio's.
    let mut c = open(&a, false);
    for p in [GUIDE, SECOND, THIRD] {
        assert_eq!(mcp_listed(&mut c, p), Some(false), "MCP lists {p}");
    }
    assert_eq!(studio_problems(&s), mcp_problems(&mut c), "as MCP's");
    // Following its tab onto the only tab left: Save & Close writes it and cannot close the only
    // tab, as when the prompt's tab came first.
    let (_q, a, mut s) = setup();
    edit(&mut s, SECOND);
    raise(&mut s, SECOND);
    let second = held(&s, SECOND).unwrap().0;
    s.request_close_tab(tab(&s, MAIN).unwrap());
    assert_eq!(
        prompt_for(&s),
        Some(Some(SECOND.to_owned())),
        "the only tab"
    );
    let answered = answer_close_prompt(&mut s, "save").unwrap();
    assert!(answered.starts_with(SECOND), "the only tab: {answered}");
    assert_eq!(read(&a, SECOND), Some(second.into_bytes()), "the only tab");
    assert_eq!(tab(&s, SECOND), Some(0), "the only tab stays open");

    // Save Scene As onto a map already open removes the old map's tab.
    for second_first in [false, true] {
        let case = format!("Save Scene As onto an open map, the script first: {second_first}");
        let (_q, a, mut s) = setup();
        if second_first {
            edit(&mut s, SECOND);
            s.open_project_file(NORTH);
        } else {
            s.open_project_file(NORTH);
            edit(&mut s, SECOND);
        }
        s.open_project_file(MAIN);
        raise(&mut s, SECOND);
        s.save_scene_to(&a.join(NORTH)).unwrap();
        assert_eq!(tab(&s, MAIN), None, "{case}: the old map's tab gone");
        assert_eq!(prompt_for(&s), Some(Some(SECOND.to_owned())), "{case}");
        let answered = answer_close_prompt(&mut s, "discard").unwrap();
        assert!(answered.starts_with(SECOND), "{case}: {answered}");
        assert!(tab(&s, NORTH).is_some(), "{case}: the map still open");
        assert_eq!(tab(&s, SECOND), None, "{case}: its own tab closed");
    }

    // The prompt's own map tab retargeted.
    let ldtk = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../engine/examples/overworld.ldtk"
    );
    let replacements = [
        "Save Scene As onto an open map",
        "Save Scene As",
        "Open Scene, Save",
        "Open Sample, Discard",
        "New Scene, Discard",
        "LDtk import, Discard",
    ];
    for kind in replacements {
        let case = format!("{kind} with the prompt on the map");
        let (_q, a, mut s) = setup();
        if kind == "Save Scene As onto an open map" {
            s.open_project_file(NORTH);
        }
        s.open_project_file(GUIDE);
        s.open_project_file(MAIN);
        edit_map(&mut s);
        raise(&mut s, MAIN);
        match kind {
            "Save Scene As onto an open map" => s.save_scene_to(&a.join(NORTH)).unwrap(),
            "Save Scene As" => s.save_scene_to(&a.join("scenes/other.scene.json")).unwrap(),
            "Open Scene, Save" => {
                s.request_open_scene(a.join(NORTH).display().to_string())
                    .unwrap();
                s.confirm_save_and_continue().unwrap();
            }
            _ => {
                match kind {
                    "Open Sample, Discard" => s.request_open_sample(),
                    "New Scene, Discard" => s.request_new_scene("Fresh Field", 32),
                    _ => s.request_import_ldtk(ldtk, None).unwrap(),
                }
                s.confirm_discard_and_continue().unwrap();
            }
        }
        assert_eq!(tab(&s, MAIN), None, "{case}: retargeted");
        let map = s.files.open_tabs[0].canonical_path().to_owned();
        let (dirty, disk) = (s.is_project_path_dirty(&map), files(&a));
        assert_eq!(s.files.pending_close_dirty_tab, None, "{case}: cleared");
        assert_eq!(answer_close_prompt(&mut s, "save"), None, "{case}");
        assert_eq!(tab(&s, &map), Some(0), "{case}: the new map still open");
        assert_eq!(
            s.is_project_path_dirty(&map),
            dirty,
            "{case}: nothing saved"
        );
        assert!(tab(&s, GUIDE).is_some(), "{case}: the guide still open");
        assert_eq!(files(&a), disk, "{case}: nothing written");
    }

    // The neighbours keep their results.
    // Answered with no tab closed, it acts on its own tab.
    let (_q, a, mut s) = setup();
    s.open_project_file(GUIDE);
    edit(&mut s, SECOND);
    edit(&mut s, THIRD);
    raise(&mut s, SECOND);
    let third = held(&s, THIRD);
    let answered = answer_close_prompt(&mut s, "discard").unwrap();
    assert!(answered.starts_with(SECOND), "no tab closed: {answered}");
    assert_eq!(held(&s, THIRD), third, "no tab closed");
    // A tab closed after the prompt's leaves it.
    let (_q1, _a1, mut s) = setup();
    edit(&mut s, SECOND);
    s.open_project_file(GUIDE);
    let guide_tab = tab(&s, GUIDE).unwrap();
    raise(&mut s, SECOND);
    assert!(tab(&s, SECOND).unwrap() < guide_tab, "the guide after");
    s.request_close_tab(guide_tab);
    assert_eq!(
        prompt_for(&s),
        Some(Some(SECOND.to_owned())),
        "a tab closed after"
    );
    // Save All saving its tab leaves it on that tab.
    s.execute_command_action(CommandAction::SaveAll);
    assert_eq!(prompt_for(&s), Some(Some(SECOND.to_owned())), "Save All");
    assert!(!s.is_project_path_dirty(SECOND), "Save All saved it");
    // Renaming its file follows it.
    let (_q2, _a2, mut s) = setup();
    edit(&mut s, SECOND);
    edit(&mut s, THIRD);
    raise(&mut s, SECOND);
    let renamed = s.rename_project_file(SECOND, "renamed.pscript").unwrap();
    assert_eq!(prompt_for(&s), Some(Some(renamed.clone())), "renamed");
    assert!(s.is_project_path_dirty(&renamed), "renamed, still unsaved");
    // Trashing its file with no tab after drops it.
    let (_q3, _a3, mut s) = setup();
    edit(&mut s, SECOND);
    raise(&mut s, SECOND);
    s.trash_project_file(SECOND).unwrap();
    let answered = answer_close_prompt(&mut s, "discard");
    assert!(
        answered.as_deref().is_none_or(|a| a.starts_with("dropped")),
        "trashed, no tab after: {answered:?}"
    );
    assert_eq!(
        s.files.pending_close_dirty_tab, None,
        "trashed, no tab after"
    );
    // Save Scene As to a new name with the prompt on a script leaves it on the script.
    let (_q4, a4, mut s) = setup();
    s.open_project_file(GUIDE);
    edit(&mut s, SECOND);
    s.open_project_file(MAIN);
    raise(&mut s, SECOND);
    s.save_scene_to(&a4.join("scenes/other.scene.json"))
        .unwrap();
    assert_eq!(
        prompt_for(&s),
        Some(Some(SECOND.to_owned())),
        "Save Scene As, a new name"
    );
    let _ = a;
}

/// Opening a different project leaves Place's selected prefab as a fresh session opening it has
/// it (`npc.villager`, the selection Studio starts with). Studio used to keep the prefab chosen
/// in the Place browser of the previous project, so Enter on an empty cell at the map's cell
/// cursor with Select or Move (or a Shift+click) in the new project placed that prefab: a built-in prefab, or the new project's
/// own prefab with the same id, that nobody selected there, where a fresh session places the
/// villager (or refuses it, unregistered in a project of its own); and a prefab the new project
/// does not register got the existing unknown-prefab refusal naming it, where a fresh session's
/// names the villager. Opening a scene of another project kept it too. Now the selection equals
/// a fresh open's, and placing from it ends as in a fresh session. The rest of the open is as
/// before (item 131's compared state), as are MCP's problems for a sample-assets project; MCP has
/// no Place selection. The result does not depend on reading the previous project (unreadable
/// for that open), and none of its bytes change.
/// The neighbours keep their results: a selection within one project places that prefab and
/// stays after opening a file or another scene of the project; an open refused for unsaved
/// edits, one that fails to load a map, and reopening the current project keep it. Unix only:
/// the unreadable previous project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_keeps_no_place_selection_from_the_previous_one() {
    use super::meadowbrook::meadowbrook_copy;
    use engine_editor::StudioTool;
    use std::os::unix::fs::PermissionsExt;
    const NORTH: &str = "scenes/north.scene.json";
    let own = |root: &Path| {
        std::fs::write(
            root.join("patina.project.json"),
            json!({"name": "Own", "include_sample_assets": false}).to_string(),
        )
        .unwrap();
    };
    // The first project registers `npc.guide_kit` and `npc.held_kit` of its own.
    let first = |kind: &str| {
        let (q, a) = with_prefabs();
        std::fs::copy(a.join(MAIN), a.join(NORTH)).unwrap();
        if kind == "its own" {
            own(&a);
        }
        (q, a)
    };
    // The second project has its own `npc.guide_kit` and no `npc.held_kit`.
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        std::fs::create_dir_all(b.join("prefabs")).unwrap();
        std::fs::write(
            b.join("prefabs/b_kit.prefab.json"),
            prefab_using("npc.guide_kit", "B's Kit", GUIDE),
        )
        .unwrap();
        if kind == "its own" {
            own(&b);
        }
        (q, b)
    };
    // Enter with Select on an empty cell at the cell cursor: what it placed (the prefab and its
    // name) or refused.
    let place = |t: &mut StudioState| {
        t.active_tool = StudioTool::Select;
        t.cursor_tile = glam::IVec2::new(0, -40);
        let r = t.apply_keyboard_map_action().map_err(|e| e.to_string());
        let placed = t
            .selected_entity
            .filter(|_| r.is_ok())
            .and_then(|id| t.doc.entities.get(&id))
            .map(|e| {
                let name = e
                    .resolve_components(&t.registry, &t.prefabs)
                    .ok()
                    .and_then(|c| {
                        c.get("engine.name")?
                            .get("value")?
                            .as_str()
                            .map(str::to_owned)
                    });
                (e.prefab.clone(), name)
            });
        (r, placed, t.doc.entities.len(), t.last_error_banner.clone())
    };

    for (selected, first_kind, second_kind) in [
        ("npc.ranger", "sample assets", "sample assets"),
        ("npc.ranger", "sample assets", "its own"),
        ("npc.guide_kit", "sample assets", "sample assets"),
        ("npc.guide_kit", "its own", "its own"),
        ("npc.held_kit", "sample assets", "sample assets"),
        ("npc.held_kit", "its own", "its own"),
    ] {
        let case =
            format!("{selected} chosen in a project of {first_kind}, then one of {second_kind}");
        let (_qa, a) = first(first_kind);
        let (_qb, b) = second(second_kind);
        let mut f = StudioState::new_with_sample();
        let expected = after_open(&mut f, &b).unwrap();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        assert!(s.prefabs.get(selected).is_some(), "{case}: listed in Place");
        s.selected_prefab_id = selected.to_owned();
        let a_files = files(&a);
        struct Readable<'a>(&'a Path);
        impl Drop for Readable<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let guard = Readable(&a);
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
        let unreadable = std::fs::read_dir(&a).is_err();
        let end = after_open(&mut s, &b);
        drop(guard);
        eprintln!("{case}: the first project unreadable for the open: {unreadable}");
        assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
        assert_eq!(
            s.selected_prefab_id, f.selected_prefab_id,
            "{case}: the selection"
        );
        assert_eq!(
            f.selected_prefab_id, "npc.villager",
            "{case}: a fresh session's"
        );
        if second_kind == "sample assets" {
            let mut c = open(&b, false);
            assert_eq!(
                studio_problems(&s),
                mcp_problems(&mut c),
                "{case}: as MCP's"
            );
        }
        let placed = place(&mut s);
        eprintln!("{case}: placed {placed:?}");
        assert_eq!(placed, place(&mut f), "{case}: placing as a fresh session");
        assert_eq!(
            files(&a),
            a_files,
            "{case}: nothing of the first project changed"
        );
    }

    // Opening a scene of another project ends with a fresh session's selection and placing.
    for selected in ["npc.ranger", "npc.guide_kit"] {
        let case = format!("{selected}, then a scene of another project");
        let (_qa, a) = first("sample assets");
        let (_qb, b) = second("sample assets");
        let mut f = StudioState::new_with_sample();
        f.open_scene_from(&b.join(MAIN)).unwrap();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        s.selected_prefab_id = selected.to_owned();
        s.open_scene_from(&b.join(MAIN)).unwrap();
        assert_eq!(s.selected_prefab_id, f.selected_prefab_id, "{case}");
        assert_eq!(place(&mut s), place(&mut f), "{case}: placing");
    }

    // The neighbours keep their results.
    // Within one project the selection places that prefab, and stays after opening a file or
    // another scene of the project.
    let (_qa, a) = first("sample assets");
    let (_qb, b) = second("sample assets");
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    s.selected_prefab_id = "npc.guide_kit".to_owned();
    let placed = place(&mut s);
    assert_eq!(
        placed.1.clone().and_then(|p| p.0).as_deref(),
        Some("npc.guide_kit"),
        "within one project: {placed:?}"
    );
    s.undo().unwrap();
    s.open_project_file(GUIDE);
    s.open_scene_from(&a.join(NORTH)).unwrap();
    assert_eq!(
        s.selected_prefab_id, "npc.guide_kit",
        "another scene of the project"
    );
    // An open refused for unsaved edits keeps it, with the project it was made in.
    s.set_entity_property(
        SceneEntityId(2),
        "engine.name",
        "value",
        json!("Edited"),
        None,
    )
    .unwrap();
    assert!(
        s.open_project_directory(&b).is_err(),
        "refused for unsaved edits"
    );
    assert_eq!(
        s.selected_prefab_id, "npc.guide_kit",
        "refused for unsaved edits"
    );
    assert_eq!(
        s.files.project_root.as_deref(),
        Some(a.as_path()),
        "still the first"
    );
    s.undo().unwrap();
    assert!(!s.has_any_unsaved_changes(), "the edit undone");
    // An open that fails to load a map keeps it too.
    let empty = tempfile::tempdir().unwrap();
    let failed = s
        .open_project_directory(empty.path())
        .unwrap_err()
        .to_string();
    assert!(
        !failed.contains("Save or discard"),
        "a load failure, not the refusal: {failed}"
    );
    assert_eq!(s.selected_prefab_id, "npc.guide_kit", "no map to open");
    // Reopening the current project keeps it.
    s.open_project_directory(&a).unwrap();
    assert_eq!(
        s.selected_prefab_id, "npc.guide_kit",
        "reopening the current project"
    );
}

/// Opening a different project leaves the Place browser's category as a fresh session opening
/// it has it (`All`). The category used to live only in the window's interaction state, which
/// no project open touched, so after choosing one in the previous project (Props, say) the new
/// project's Place list showed only that category: a sample-assets project listed two of its
/// eight prefabs where a fresh session lists them all (seen drawing the Place browser headless
/// on the old code; these tests cannot build there, as the category now lives in Studio's shared
/// state), and by the same filter a project of its own would hide its own Characters prefab. Opening a scene of another
/// project kept it too. Now the category and the listed prefabs equal a fresh open's, as do
/// Place's selection (item 139) and the rest of the open; MCP has no Place list or category,
/// and its problems equal Studio's for a sample-assets project. The result does not depend on
/// reading the previous project (set unreadable for that open), and none of its bytes change.
/// The neighbours keep their results: within one project a category lists only its prefabs and
/// stays after opening a file or another scene of the project; an open refused for unsaved
/// edits, one that fails to load a map, and reopening the current project keep it. Unix only:
/// the unreadable previous project.
#[cfg(unix)]
#[test]
fn a_project_opened_second_lists_place_from_a_fresh_category() {
    use super::meadowbrook::meadowbrook_copy;
    use std::os::unix::fs::PermissionsExt;
    const NORTH: &str = "scenes/north.scene.json";
    let own = |root: &Path| {
        std::fs::write(
            root.join("patina.project.json"),
            json!({"name": "Own", "include_sample_assets": false}).to_string(),
        )
        .unwrap();
    };
    let first = |kind: &str| {
        let (q, a) = with_prefabs();
        std::fs::copy(a.join(MAIN), a.join(NORTH)).unwrap();
        if kind == "its own" {
            own(&a);
        }
        (q, a)
    };
    // The second project has a Characters prefab of its own.
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        std::fs::create_dir_all(b.join("prefabs")).unwrap();
        std::fs::write(
            b.join("prefabs/b_kit.prefab.json"),
            prefab_using("npc.b_kit", "B's Kit", GUIDE),
        )
        .unwrap();
        if kind == "its own" {
            own(&b);
        }
        (q, b)
    };
    let place = |s: &StudioState| {
        (
            s.place_category_filter.clone(),
            s.place_listed_prefabs(),
            s.selected_prefab_id.clone(),
        )
    };

    for (first_kind, second_kind) in [
        ("sample assets", "sample assets"),
        ("sample assets", "its own"),
        ("its own", "sample assets"),
        ("its own", "its own"),
    ] {
        let case = format!("Props chosen in a project of {first_kind}, then one of {second_kind}");
        let (_qa, a) = first(first_kind);
        let (_qb, b) = second(second_kind);
        let mut f = StudioState::new_with_sample();
        let expected = after_open(&mut f, &b).unwrap();
        let mut s = StudioState::new_with_sample();
        after_open(&mut s, &a).unwrap();
        s.place_category_filter = "Props".to_owned();
        let a_files = files(&a);
        struct Readable<'a>(&'a Path);
        impl Drop for Readable<'_> {
            fn drop(&mut self) {
                let _ = std::fs::set_permissions(self.0, std::fs::Permissions::from_mode(0o755));
            }
        }
        let guard = Readable(&a);
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o000)).unwrap();
        let unreadable = std::fs::read_dir(&a).is_err();
        let end = after_open(&mut s, &b);
        drop(guard);
        eprintln!("{case}: the first project unreadable for the open: {unreadable}");
        assert_eq!(end.unwrap(), expected, "{case}: as a fresh open");
        assert_eq!(place(&s), place(&f), "{case}: Place as a fresh open's");
        assert_eq!(f.place_category_filter, "All", "{case}: a fresh session's");
        let names: Vec<_> = s.place_listed_prefabs().into_iter().map(|p| p.1).collect();
        assert!(names.iter().any(|n| n == "B's Kit"), "{case}: {names:?}");
        assert_eq!(
            names.len() > 2,
            second_kind == "sample assets",
            "{case}: {names:?}"
        );
        if second_kind == "sample assets" {
            let mut c = open(&b, false);
            assert_eq!(
                studio_problems(&s),
                mcp_problems(&mut c),
                "{case}: as MCP's"
            );
        }
        assert_eq!(
            files(&a),
            a_files,
            "{case}: nothing of the first project changed"
        );
    }

    // Opening a scene of another project ends with a fresh session's category and list.
    let (_qa, a) = first("sample assets");
    let (_qb, b) = second("sample assets");
    let mut f = StudioState::new_with_sample();
    f.open_scene_from(&b.join(MAIN)).unwrap();
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    s.place_category_filter = "Props".to_owned();
    s.open_scene_from(&b.join(MAIN)).unwrap();
    assert_eq!(place(&s), place(&f), "a scene of another project");

    // The neighbours keep their results.
    // Within one project a category lists only its prefabs, and stays after opening a file or
    // another scene of the project.
    let (_qa, a) = first("sample assets");
    let (_qb, b) = second("sample assets");
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    s.place_category_filter = "Props".to_owned();
    let listed = s.place_listed_prefabs();
    assert!(!listed.is_empty(), "within one project");
    assert!(
        listed.iter().all(|p| p.2 == "Props"),
        "within one project: {listed:?}"
    );
    s.open_project_file(GUIDE);
    s.open_scene_from(&a.join(NORTH)).unwrap();
    assert_eq!(
        s.place_category_filter, "Props",
        "another scene of the project"
    );
    // An open refused for unsaved edits keeps it, with the project it was made in.
    s.set_entity_property(
        SceneEntityId(2),
        "engine.name",
        "value",
        json!("Edited"),
        None,
    )
    .unwrap();
    assert!(
        s.open_project_directory(&b).is_err(),
        "refused for unsaved edits"
    );
    assert_eq!(
        s.place_category_filter, "Props",
        "refused for unsaved edits"
    );
    assert_eq!(
        s.files.project_root.as_deref(),
        Some(a.as_path()),
        "still the first"
    );
    s.undo().unwrap();
    assert!(!s.has_any_unsaved_changes(), "the edit undone");
    // An open that fails to load a map keeps it too.
    let empty = tempfile::tempdir().unwrap();
    let failed = s
        .open_project_directory(empty.path())
        .unwrap_err()
        .to_string();
    assert!(
        !failed.contains("Save or discard"),
        "a load failure, not the refusal: {failed}"
    );
    assert_eq!(s.place_category_filter, "Props", "no map to open");
    // Reopening the current project keeps it.
    s.open_project_directory(&a).unwrap();
    assert_eq!(
        s.place_category_filter, "Props",
        "reopening the current project"
    );
}

/// Opening a different project leaves the split beside the map as a fresh session opening it
/// has it: off. The split used to stay on, so the new project showed a script pane beside its
/// map with no Script tab open: its map's first script (a fresh session shows none), or, when
/// its map names no script, a pane titled with the built-in `guide.pscript` and no script in
/// it. Nothing of the previous project was shown: its scripts are dropped on opening. Opening a
/// scene of another project already turned the split off (Files starts afresh there), and still
/// does. Now the split, the script it would show, the surface and the tabs equal a fresh
/// open's, as does the rest of the open; MCP has no split, and its problems equal Studio's for
/// a sample-assets project. None of the previous project's bytes change. The neighbours keep
/// their results: within one project the split stays on across switching scripts and opening
/// another scene of the project; an open refused for unsaved edits, one that fails to load a
/// map, and reopening the current project keep it.
#[test]
fn a_project_opened_second_starts_with_the_split_off() {
    use super::meadowbrook::meadowbrook_copy;
    const NORTH: &str = "scenes/north.scene.json";
    const A_ONLY: &str = "behaviors/a_only.pscript";
    let own = |root: &Path| {
        std::fs::write(
            root.join("patina.project.json"),
            json!({"name": "Own", "include_sample_assets": false}).to_string(),
        )
        .unwrap();
    };
    // The first project has a script of its own, shown beside its map.
    let first = |kind: &str| {
        let q = meadowbrook_copy();
        let a = q.path().canonicalize().unwrap();
        std::fs::copy(a.join(MAIN), a.join(NORTH)).unwrap();
        std::fs::copy(a.join(GUIDE), a.join(A_ONLY)).unwrap();
        if kind == "its own" {
            own(&a);
        }
        (q, a)
    };
    let second = |kind: &str| {
        let q = meadowbrook_copy();
        let b = q.path().canonicalize().unwrap();
        if kind != "sample assets" {
            own(&b);
        }
        if kind == "its own, its map naming no script" {
            let mut map: Value =
                serde_json::from_str(&std::fs::read_to_string(b.join(MAIN)).unwrap()).unwrap();
            for entity in map["entities"].as_object_mut().unwrap().values_mut() {
                entity["components"]
                    .as_object_mut()
                    .unwrap()
                    .remove("patina.behavior");
            }
            std::fs::write(b.join(MAIN), map.to_string()).unwrap();
        }
        (q, b)
    };
    let split = |s: &StudioState| {
        (
            s.files.split_script_beside_map,
            s.scripts.active_script.clone(),
            s.scripts.active_doc().map(|d| d.source.clone()),
            s.scripts.surface,
            s.files.open_tabs.clone(),
            s.files.active_tab,
        )
    };

    for first_kind in ["sample assets", "its own"] {
        for second_kind in [
            "sample assets",
            "its own",
            "its own, its map naming no script",
        ] {
            let case =
                format!("a script beside the map in a project of {first_kind}, then {second_kind}");
            let (_qa, a) = first(first_kind);
            let (_qb, b) = second(second_kind);
            let mut f = StudioState::new_with_sample();
            let expected = after_open(&mut f, &b).unwrap();
            let mut s = StudioState::new_with_sample();
            after_open(&mut s, &a).unwrap();
            s.open_project_file_beside_map(A_ONLY);
            assert!(s.files.split_script_beside_map, "{case}: on before");
            assert_eq!(
                s.scripts.active_script.as_deref(),
                Some(A_ONLY),
                "{case}: before"
            );
            let a_files = files(&a);
            assert_eq!(
                after_open(&mut s, &b).unwrap(),
                expected,
                "{case}: as a fresh open"
            );
            assert_eq!(split(&s), split(&f), "{case}: the split as a fresh open's");
            assert!(
                !f.files.split_script_beside_map,
                "{case}: a fresh session's"
            );
            assert!(
                !s.scripts.drafts.documents.contains_key(A_ONLY),
                "{case}: nothing of the first project held"
            );
            if second_kind == "sample assets" {
                let mut c = open(&b, false);
                assert_eq!(
                    studio_problems(&s),
                    mcp_problems(&mut c),
                    "{case}: as MCP's"
                );
            }
            assert_eq!(
                files(&a),
                a_files,
                "{case}: nothing of the first project changed"
            );
        }
    }

    // Opening a scene of another project ends with a fresh session's split, as it did.
    let (_qa, a) = first("sample assets");
    let (_qb, b) = second("sample assets");
    let mut f = StudioState::new_with_sample();
    f.open_scene_from(&b.join(MAIN)).unwrap();
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    s.open_project_file_beside_map(A_ONLY);
    s.open_scene_from(&b.join(MAIN)).unwrap();
    assert_eq!(split(&s), split(&f), "a scene of another project");
    assert!(
        !s.files.split_script_beside_map,
        "a scene of another project"
    );

    // The neighbours keep their results.
    // Within one project the split stays on across switching scripts and opening another scene
    // of the project.
    let (_qa, a) = first("sample assets");
    let (_qb, b) = second("sample assets");
    let mut s = StudioState::new_with_sample();
    after_open(&mut s, &a).unwrap();
    s.open_project_file_beside_map(A_ONLY);
    s.open_project_file(GUIDE);
    assert!(
        s.files.split_script_beside_map,
        "another script of the project"
    );
    s.open_scene_from(&a.join(NORTH)).unwrap();
    assert!(
        s.files.split_script_beside_map,
        "another scene of the project"
    );
    // An open refused for unsaved edits keeps it, with the project it was made in.
    s.set_entity_property(
        SceneEntityId(2),
        "engine.name",
        "value",
        json!("Edited"),
        None,
    )
    .unwrap();
    let refused = s.open_project_directory(&b).unwrap_err().to_string();
    assert!(
        refused.contains("Save or discard the current project's edits"),
        "refused for unsaved edits: {refused}"
    );
    assert!(s.files.split_script_beside_map, "refused for unsaved edits");
    assert_eq!(
        s.files.project_root.as_deref(),
        Some(a.as_path()),
        "still the first"
    );
    s.undo().unwrap();
    assert!(!s.has_any_unsaved_changes(), "the edit undone");
    // An open that fails to load a map keeps it too.
    let empty = tempfile::tempdir().unwrap();
    let failed = s
        .open_project_directory(empty.path())
        .unwrap_err()
        .to_string();
    assert!(
        !failed.contains("Save or discard"),
        "a load failure, not the refusal: {failed}"
    );
    assert!(s.files.split_script_beside_map, "no map to open");
    // Reopening the current project keeps it.
    s.open_project_directory(&a).unwrap();
    assert!(
        s.files.split_script_beside_map,
        "reopening the current project"
    );
}

/// Files' "Open beside Map" on a script with no file (a Missing row) ends exactly as opening it
/// does: its Missing preview, active, on the map surface, with no draft, no banner, the active
/// script, selection and every held script (text and dirty state) unchanged, and the split left
/// as it was: off from the map or another script's tab, and still on, showing the script it
/// showed, when it already was. It used to turn the split on beside the Missing preview, with
/// no script of its own in the pane. Nothing is written, including after Save All; Play still
/// calls the script missing and Studio's problems equal MCP's. MCP has no split or open verb;
/// it reports the same missing script.
#[test]
fn open_beside_map_on_a_missing_script_leaves_the_split_as_it_was() {
    let layout = |s: &StudioState| {
        let held: std::collections::BTreeSet<(String, String, bool)> = s
            .scripts
            .drafts
            .documents
            .iter()
            .map(|(path, doc)| (path.clone(), doc.source.clone(), doc.is_dirty()))
            .collect();
        (
            (
                s.files.split_script_beside_map,
                s.files.open_tabs.clone(),
                s.files.active_tab,
            ),
            (
                s.scripts.active_script.clone(),
                s.scripts.surface,
                s.selected_entity,
            ),
            (s.last_error_banner.clone(), held),
        )
    };
    for start in ["the map", "another script's tab", "a split already on"] {
        let run = |beside: bool| {
            let (_p, root) = with_prefabs();
            std::fs::write(root.join(OTHER), "object Other\nend\n").unwrap();
            std::fs::remove_file(root.join(GUIDE)).unwrap();
            let mut s = studio(&root);
            assert_eq!(s.files.entries.get(GUIDE).map(|e| e.is_missing), Some(true));
            match start {
                "another script's tab" => s.open_project_file(OTHER),
                "a split already on" => s.open_project_file_beside_map(OTHER),
                _ => {}
            }
            let split = start == "a split already on";
            assert_eq!(s.files.split_script_beside_map, split, "from {start}");
            let other = s.scripts.active_script.clone();
            let mut c = open(&root, true);
            let mcp = mcp_problems(&mut c);
            drop(c);
            assert!(
                mcp.iter().any(|p| p["code"] == "scene.script_missing"),
                "{mcp:?}"
            );
            let before = files(&root);
            s.last_error_banner = None;
            if beside {
                s.open_project_file_beside_map(GUIDE);
            } else {
                s.open_project_file(GUIDE);
            }
            let after = layout(&s);
            assert_eq!(
                s.files.split_script_beside_map, split,
                "from {start}: as it was"
            );
            assert!(
                matches!(
                    &s.files.open_tabs[s.files.active_tab],
                    engine_editor::OpenTabKind::AssetPreview { rel_path, is_missing: true, .. }
                        if rel_path == GUIDE
                ),
                "from {start}: its Missing preview"
            );
            assert_eq!(s.scripts.surface, engine_editor::WorkspaceSurface::Map);
            assert_eq!(
                s.scripts.active_script, other,
                "from {start}: the pane's script"
            );
            assert!(
                !s.scripts.drafts.documents.contains_key(GUIDE),
                "from {start}: no draft"
            );
            let play = s.start_play().unwrap_err().to_string();
            assert!(play.ends_with(&format!("`{GUIDE}` (attached to #2) is missing.")));
            assert_eq!(studio_problems(&s), mcp, "from {start}");
            s.execute_command_action(engine_editor::CommandAction::SaveAll);
            assert_eq!(files(&root), before, "from {start}: nothing written");
            after
        };
        assert_eq!(run(true), run(false), "from {start}: as opening it does");
    }
}

/// "Open beside Map" keeps its results for other scripts: a held script (clean, with unsaved
/// edits, or uncompilable) and one fixed outside Studio since the project opened open in a
/// Script tab beside the map with the split on (the file's own text for the fixed one); a
/// script with no file opens its Missing preview with the split left off (item 126); and a
/// plain open leaves the split off.
#[test]
fn open_beside_map_keeps_its_results_for_other_scripts() {
    let beside = |s: &StudioState, case: &str| {
        assert!(s.files.split_script_beside_map, "{case}: the split is on");
        assert_eq!(s.scripts.active_script.as_deref(), Some(GUIDE), "{case}");
        assert_eq!(
            s.scripts.surface,
            engine_editor::WorkspaceSurface::Map,
            "{case}"
        );
        assert_eq!(
            s.files.active_tab,
            script_tab(s, GUIDE).unwrap(),
            "{case}: its Script tab"
        );
        assert_eq!(s.last_error_banner, None, "{case}");
    };
    for (case, file, edit) in [
        ("a held script", None, false),
        ("a held script with unsaved edits", None, true),
        ("an uncompilable script", Some(BROKEN), false),
    ] {
        let (_p, root) = with_prefabs();
        if let Some(text) = file {
            std::fs::write(root.join(GUIDE), text).unwrap();
        }
        let mut s = studio(&root);
        if edit {
            let registry = s.scripts.drafts.behavior_registry.clone();
            let doc = s.scripts.drafts.documents.get_mut(GUIDE).unwrap();
            let edited = format!("{}# my edit\n", doc.source);
            doc.set_source(edited, &registry);
        }
        let held = s.scripts.drafts.documents[GUIDE].source.clone();
        s.last_error_banner = None;
        s.open_project_file_beside_map(GUIDE);
        beside(&s, case);
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (held.as_str(), edit),
            "{case}"
        );
    }

    let (_q, root) = with_prefabs();
    let fixed = std::fs::read_to_string(root.join(GUIDE))
        .unwrap()
        .replace("Greets", "Welcomes");
    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
    let mut s = studio(&root);
    std::fs::write(root.join(GUIDE), &fixed).unwrap();
    s.last_error_banner = None;
    s.open_project_file_beside_map(GUIDE);
    beside(&s, "fixed outside Studio");
    let doc = &s.scripts.drafts.documents[GUIDE];
    assert_eq!(
        (doc.source.as_str(), doc.is_dirty()),
        (fixed.as_str(), false)
    );

    let (_r, root) = with_prefabs();
    std::fs::remove_file(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    assert_eq!(s.files.entries.get(GUIDE).map(|e| e.is_missing), Some(true));
    s.open_project_file_beside_map(GUIDE);
    assert!(
        !s.files.split_script_beside_map,
        "missing: the split left off (item 126)"
    );
    assert!(
        matches!(
            &s.files.open_tabs[s.files.active_tab],
            engine_editor::OpenTabKind::AssetPreview { rel_path, is_missing: true, .. }
                if rel_path == GUIDE
        ),
        "missing: its Missing preview"
    );
    assert!(
        !s.scripts.drafts.documents.contains_key(GUIDE),
        "missing: no draft"
    );

    let (_t, root) = with_prefabs();
    let mut s = studio(&root);
    s.open_project_file(GUIDE);
    assert!(
        !s.files.split_script_beside_map,
        "a plain open leaves the split off"
    );
}

/// The Inspector's Edit script for a script Studio could not load when the project opened (not
/// UTF-8 text, over the cap and not text, unreadable), since fixed outside Studio, opens the
/// file's own text, clean, loaded as a Files open loads it, whether the scene names it with `/`
/// or with backslashes. It used to make up a dirty template there, which Play ran and Save All
/// wrote over the fixed file. From the map: no banner; the script active on the Script surface
/// in one Script tab; listed present; selected and owned by the entity; nothing written; Studio's
/// problems equal MCP's; Save All keeps the text. Play starts for the `/` spelling and refuses
/// the backslash one in validation's words (item 124). A copy Studio holds over a file since changed
/// outside Studio opens as held. MCP has no script-open verb.
#[test]
fn the_inspector_opens_a_script_fixed_outside_studio_with_its_own_text() {
    let entity = SceneEntityId(2);
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        for backslash in [false, true] {
            let (_p, root) = with_prefabs();
            if backslash {
                let scene = std::fs::read_to_string(root.join(MAIN)).unwrap();
                let scene = scene.replace(GUIDE, "behaviors\\\\guide.pscript");
                std::fs::write(root.join(MAIN), scene).unwrap();
            }
            let fixed = std::fs::read_to_string(root.join(GUIDE))
                .unwrap()
                .replace("Greets", "Welcomes");
            std::fs::write(root.join(GUIDE), &bytes).unwrap();
            if unreadable && !make_unreadable(&root.join(GUIDE)) {
                eprintln!("skipped {case}: this user can read a file with no permissions");
                break;
            }
            let mut s = studio(&root);
            assert!(
                !s.scripts.drafts.documents.contains_key(GUIDE),
                "{case}: not loaded"
            );
            if unreadable {
                restore_permissions(&root.join(GUIDE));
            }
            std::fs::write(root.join(GUIDE), &fixed).unwrap();
            let asset = s.doc.entities[&entity].components["patina.behavior"]["asset"]
                .as_str()
                .unwrap()
                .to_owned();
            assert_eq!(asset.contains('\\'), backslash);
            s.activate_open_tab(0);
            let before = files(&root);
            let tabs = s.files.open_tabs.len();
            let label = format!("{case} ({asset})");

            s.last_error_banner = None;
            s.open_script_for_entity(entity, &asset);
            assert_eq!(s.last_error_banner, None, "{label}");
            let doc = &s.scripts.drafts.documents[GUIDE];
            assert_eq!(
                (doc.source.as_str(), doc.is_dirty()),
                (fixed.as_str(), false),
                "{label}: the file's own text, clean"
            );
            assert_eq!(s.scripts.active_script.as_deref(), Some(GUIDE), "{label}");
            assert_eq!(s.scripts.surface, engine_editor::WorkspaceSurface::Script);
            assert_eq!(Some(s.files.active_tab), script_tab(&s, GUIDE), "{label}");
            assert_eq!(s.files.open_tabs.len(), tabs + 1, "{label}: one Script tab");
            assert_eq!(
                s.files.entries.get(GUIDE).map(|e| e.is_missing),
                Some(false)
            );
            assert_eq!(
                (s.selected_entity, s.scripts.owner_entity),
                (Some(entity), Some(entity)),
                "{label}"
            );
            assert_eq!(files(&root), before, "{label}: nothing written");
            let mut c = open(&root, true);
            let mcp = mcp_problems(&mut c);
            assert_eq!(studio_problems(&s), mcp, "{label}");
            drop(c);
            if backslash {
                // Refused in validation's words, never as missing (item 124).
                let play = s.start_play().unwrap_err().to_string();
                assert!(mcp.iter().any(|p| p["message"] == play), "{label}: {play}");
            } else {
                s.start_play().unwrap();
                s.stop_play();
            }
            s.execute_command_action(engine_editor::CommandAction::SaveAll);
            assert_eq!(
                std::fs::read_to_string(root.join(GUIDE)).unwrap(),
                fixed,
                "{label}: saving keeps the file's text"
            );
        }
    }

    let (_q, root) = with_prefabs();
    let mut s = studio(&root);
    let held = s.scripts.drafts.documents[GUIDE].source.clone();
    std::fs::write(
        root.join(GUIDE),
        "# Changed outside Studio\nobject Guide\nend\n",
    )
    .unwrap();
    s.open_script_for_entity(entity, GUIDE);
    let doc = &s.scripts.drafts.documents[GUIDE];
    assert_eq!(
        (doc.source.as_str(), doc.is_dirty()),
        (held.as_str(), false),
        "the held copy"
    );
}

/// What opening a script from the Inspector leaves: the banner, the active script and surface,
/// the active tab, how many Script tabs name the guide, whether any Files entry or held script
/// keeps a backslash, the guide's held text and dirty state, the selection and the script's owner.
type InspectorOpen = (
    Option<String>,
    Option<String>,
    engine_editor::WorkspaceSurface,
    usize,
    usize,
    bool,
    Option<(String, bool)>,
    Option<SceneEntityId>,
    Option<SceneEntityId>,
);

fn inspector_open(s: &mut StudioState, entity: SceneEntityId, path: &str) -> InspectorOpen {
    s.last_error_banner = None;
    s.open_script_for_entity(entity, path);
    (
        s.last_error_banner.clone(),
        s.scripts.active_script.clone(),
        s.scripts.surface,
        s.files.active_tab,
        s.files
            .open_tabs
            .iter()
            .filter(|t| matches!(t, engine_editor::OpenTabKind::Script { rel_path } if rel_path == GUIDE))
            .count(),
        s.files.entries.keys().any(|k| k.contains('\\'))
            || s.scripts.drafts.documents.keys().any(|k| k.contains('\\')),
        s.scripts
            .drafts
            .documents
            .get(GUIDE)
            .map(|d| (d.source.clone(), d.is_dirty())),
        s.selected_entity,
        s.scripts.owner_entity,
    )
}

/// The Inspector's Edit script with a backslash-separated path (`behaviors\guide.pscript`, as a
/// scene can hold and validation reports) opens the same script the `/` path does: its held copy
/// active on the Script surface in its one Script tab, with no second entry, tab or copy. It used
/// to focus the tab but leave the Script surface closed and the previous script active (and make
/// no draft for a script with no file), because only the last step kept the backslash. For each
/// neighbour (a held script, clean or with unsaved edits, an uncompilable one, a script with no
/// file, one Studio cannot load, and one fixed outside Studio since the project opened) the
/// backslash path ends exactly as the `/` path does, and nothing is written by opening.
/// Validation is unchanged: Studio's problems equal MCP's, which still report the backslash asset.
#[test]
fn the_inspector_opens_a_backslash_path_as_its_script() {
    const BACKSLASH: &str = "behaviors\\guide.pscript";
    let entity = SceneEntityId(2);
    // A scene that names its script with backslashes, opened from the entity's own asset.
    let (_p, root) = with_prefabs();
    let scene = std::fs::read_to_string(root.join(MAIN)).unwrap();
    assert_eq!(scene.matches(GUIDE).count(), 1);
    std::fs::write(
        root.join(MAIN),
        scene.replace(GUIDE, "behaviors\\\\guide.pscript"),
    )
    .unwrap();
    let mut s = studio(&root);
    let asset = s.doc.entities[&entity].components["patina.behavior"]["asset"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_eq!(asset, BACKSLASH);
    let held = s.scripts.drafts.documents[GUIDE].source.clone();
    // Another script was open; the Inspector is used from the map.
    s.open_project_file(OTHER);
    s.activate_open_tab(0);
    assert_eq!(s.scripts.surface, engine_editor::WorkspaceSurface::Map);
    let before = files(&root);
    let opened = inspector_open(&mut s, entity, &asset);
    assert_eq!(opened.0, None, "no banner");
    assert_eq!(
        opened.1.as_deref(),
        Some(GUIDE),
        "the guide is the active script"
    );
    assert_eq!(opened.2, engine_editor::WorkspaceSurface::Script);
    assert_eq!(
        Some(opened.3),
        script_tab(&s, GUIDE),
        "its Script tab is active"
    );
    assert_eq!(opened.4, 1, "one Script tab");
    assert!(!opened.5, "no entry or copy keeps the backslash");
    assert_eq!(opened.6, Some((held, false)), "the held copy, clean");
    assert_eq!(
        (opened.7, opened.8),
        (Some(entity), Some(entity)),
        "selected and owner"
    );
    assert_eq!(files(&root), before, "nothing written");
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    drop(c);
    assert!(
        mcp.iter()
            .any(|p| p.to_string().contains("patina.behavior.asset")),
        "validation still reports the backslash asset: {mcp:?}"
    );
    assert_eq!(studio_problems(&s), mcp);

    // Each neighbour ends the same way with either spelling.
    for (case, edit) in [
        ("a held script", false),
        ("a held script with unsaved edits", true),
        ("an uncompilable script", false),
        ("a script with no file", false),
        ("a script Studio cannot load", false),
        ("a script fixed outside Studio", false),
    ] {
        let run = |path: &str| {
            let (_q, root) = with_prefabs();
            let fixed = std::fs::read_to_string(root.join(GUIDE))
                .unwrap()
                .replace("Greets", "Welcomes");
            match case {
                "an uncompilable script" => std::fs::write(root.join(GUIDE), BROKEN).unwrap(),
                "a script with no file" => std::fs::remove_file(root.join(GUIDE)).unwrap(),
                "a script Studio cannot load" | "a script fixed outside Studio" => {
                    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
                }
                _ => {}
            }
            let mut s = studio(&root);
            if case == "a script fixed outside Studio" {
                std::fs::write(root.join(GUIDE), &fixed).unwrap();
            }
            if edit {
                let registry = s.scripts.drafts.behavior_registry.clone();
                let doc = s.scripts.drafts.documents.get_mut(GUIDE).unwrap();
                let edited = format!("{}# my edit\n", doc.source);
                doc.set_source(edited, &registry);
            }
            s.open_project_file(OTHER);
            s.activate_open_tab(0);
            let before = files(&root);
            let opened = inspector_open(&mut s, entity, path);
            assert_eq!(files(&root), before, "{case} ({path}): nothing written");
            opened
        };
        let slash = run(GUIDE);
        assert_eq!(run(BACKSLASH), slash, "{case}: as the `/` path ends");
        assert!(!slash.5, "{case}");
        assert!(slash.4 <= 1, "{case}: at most one Script tab");
    }
}

/// The Inspector's behavior card judges the script the Inspector opens: an asset separated by
/// backslashes shows the error badge and exposed `param`s of Studio's copy under its `/` path,
/// as the `/` spelling does. It used to look the asset up as written and show "Ready" and no
/// parameters. Each neighbour ends as the `/` spelling does: a valid script with parameters and
/// one without, a script with errors (with and without parameters), a held copy with unsaved
/// edits, a script with no file, one Studio could not load, and empty and outside paths. The
/// card shows the asset as written; the lookup loads, selects and writes nothing, and Problems
/// stay equal to MCP's. MCP has no behavior-card verb.
#[test]
fn the_behavior_card_judges_a_backslash_asset_as_the_script_it_opens() {
    use engine_script::ScriptValue;
    const PARAMS: &str = "object Guide\n  param greeting: Text = \"Welcome!\"\n  param visits: Int = 0\n\n  on interact(player)\n    say greeting to player\n  end\nend\n";
    const PARAMS_ERR: &str = "object Guide\n  param greeting: Text = \"Welcome!\"\n\n  on interact(player)\n    say nobody to player\n  end\nend\n";
    let entity = SceneEntityId(2);
    let card = |case: &str, asset: &str| {
        let (_q, root) = with_prefabs();
        let scene = std::fs::read_to_string(root.join(MAIN)).unwrap();
        let named = serde_json::to_string(asset).unwrap();
        std::fs::write(
            root.join(MAIN),
            scene.replace(&format!("\"{GUIDE}\""), &named),
        )
        .unwrap();
        match case {
            "parameters" | "unsaved edits" => std::fs::write(root.join(GUIDE), PARAMS).unwrap(),
            "errors" => std::fs::write(root.join(GUIDE), BROKEN).unwrap(),
            "errors and parameters" => std::fs::write(root.join(GUIDE), PARAMS_ERR).unwrap(),
            "no file" => std::fs::remove_file(root.join(GUIDE)).unwrap(),
            "cannot load" => std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap(),
            _ => {}
        }
        let mut s = studio(&root);
        if case == "unsaved edits" {
            hold(
                &mut s,
                &PARAMS.replace("visits: Int = 0", "visits: Int = 3"),
            );
        }
        let behavior = s.doc.entities[&entity].components["patina.behavior"].clone();
        assert_eq!(
            behavior["asset"],
            json!(asset),
            "{case}: the scene's spelling"
        );
        let (selected, problems, before) = (s.selected_entity, studio_problems(&s), files(&root));
        let docs: Vec<String> = s.scripts.drafts.documents.keys().cloned().collect();
        let card = s.behavior_card(&behavior);
        assert_eq!(card.asset, asset, "{case}: shown as written");
        assert_eq!(files(&root), before, "{case} ({asset}): nothing written");
        assert_eq!(
            s.scripts
                .drafts
                .documents
                .keys()
                .cloned()
                .collect::<Vec<_>>(),
            docs
        );
        assert_eq!(
            (s.selected_entity, studio_problems(&s)),
            (selected, problems.clone())
        );
        let mut c = open(&root, true);
        assert_eq!(problems, mcp_problems(&mut c), "{case} ({asset})");
        let held = s
            .scripts
            .drafts
            .documents
            .get(GUIDE)
            .map(|d| d.error_count());
        (card.errors, card.params, held)
    };
    let text = |v: &str| ScriptValue::Text(v.to_owned());
    for (case, asset) in [
        ("parameters", "behaviors\\guide.pscript"),
        ("errors", "behaviors\\guide.pscript"),
        ("errors and parameters", "behaviors\\guide.pscript"),
        ("unsaved edits", "behaviors\\guide.pscript"),
        ("no parameters", "behaviors\\guide.pscript"),
        ("no file", "behaviors\\guide.pscript"),
        ("cannot load", "behaviors\\guide.pscript"),
        ("empty", ""),
        ("outside", "..\\guide.pscript"),
    ] {
        let slash = card(case, &asset.replace('\\', "/"));
        let backslash = card(case, asset);
        assert_eq!(backslash, slash, "{case}: as the `/` spelling");
        let (errors, params, held) = slash;
        let names: Vec<&str> = params.iter().map(|p| p.1.as_str()).collect();
        match case {
            "parameters" => {
                assert_eq!((errors, held), (0, Some(0)));
                let defaults: Vec<&ScriptValue> = params.iter().map(|p| &p.2).collect();
                assert_eq!(names, ["greeting", "visits"]);
                assert_eq!(defaults, [&text("Welcome!"), &ScriptValue::Int(0)]);
            }
            "unsaved edits" => {
                assert_eq!(names, ["greeting", "visits"]);
                assert_eq!(params[1].2, ScriptValue::Int(3), "the held copy's default");
            }
            "errors" | "errors and parameters" => {
                assert!(errors > 0, "{case}: the badge counts errors");
                assert_eq!(Some(errors), held, "{case}: Studio's copy");
            }
            "no parameters" => assert_eq!((errors, names.len(), held), (0, 0, Some(0))),
            "no file" | "cannot load" | "empty" | "outside" => {
                assert_eq!(
                    (errors, names.len()),
                    (0, 0),
                    "{case}: Ready, no parameters"
                );
            }
            _ => unreachable!(),
        }
    }
}

/// Switching to a Script tab keeps its results for other scripts: with no file it makes a new
/// draft, as before; a valid or uncompilable script Studio holds shows that copy, clean; and a
/// copy Studio holds over a file that is no longer text, or is gone, shows the held copy.
#[test]
fn a_script_tab_keeps_its_results_for_other_scripts() {
    let (_p, root) = with_prefabs();
    let (mut s, tab) = tab_without_a_copy(&root, None, false).unwrap();
    s.last_error_banner = None;
    s.activate_open_tab(tab);
    assert_eq!(s.last_error_banner, None);
    assert!(s.scripts.drafts.documents[GUIDE].is_dirty(), "a new draft");
    assert_eq!(s.files.active_tab, tab);

    for text in [None, Some(BROKEN)] {
        let (_q, root) = with_prefabs();
        if let Some(text) = text {
            std::fs::write(root.join(GUIDE), text).unwrap();
        }
        let file = std::fs::read_to_string(root.join(GUIDE)).unwrap();
        let mut s = studio(&root);
        s.open_script_for_entity(SceneEntityId(2), GUIDE);
        let tab = script_tab(&s, GUIDE).unwrap();
        s.activate_open_tab(0);
        s.activate_open_tab(tab);
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (file.as_str(), false)
        );
        assert_eq!(s.files.active_tab, tab);
    }

    for gone in [false, true] {
        let (_q, root) = with_prefabs();
        let mut s = studio(&root);
        s.open_script_for_entity(SceneEntityId(2), GUIDE);
        let tab = script_tab(&s, GUIDE).unwrap();
        let held = s.scripts.drafts.documents[GUIDE].source.clone();
        if gone {
            std::fs::remove_file(root.join(GUIDE)).unwrap();
        } else {
            std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
        }
        s.activate_open_tab(0);
        s.last_error_banner = None;
        s.activate_open_tab(tab);
        assert_eq!(s.last_error_banner, None, "held copy shown");
        assert_eq!(s.scripts.drafts.documents[GUIDE].source, held);
        assert_eq!(s.files.active_tab, tab);
    }
}

/// The first entity in the map at `root` with a transform and no script.
fn unscripted_entity(root: &Path) -> SceneEntityId {
    let map: Value =
        serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
    let (id, _) = map["entities"]
        .as_object()
        .unwrap()
        .iter()
        .find(|(_, e)| {
            e["components"].get("patina.behavior").is_none()
                && e["components"].get("engine.transform").is_some()
        })
        .unwrap();
    SceneEntityId(id.parse().unwrap())
}

/// The Inspector's "+ Add behavior" starter template (`attach_behavior_template`) refuses when
/// a script file is already at the template's path but Studio could not load it, as a Files or
/// Edit-script open does: validation's reason as the banner and the error, no draft, no tab,
/// and the map unchanged. It used to hold the template there and attach it, so Play ran the
/// template (for every entity using that path) and Save All wrote it over the file. Validation
/// and Play are unchanged, nothing is written, and fixing the file and reopening the project
/// attaches the real script. The Inspector's menu opens the script only when attaching succeeds
/// (`script_ui`), so it opens no tab either; the test drives that sequence. MCP has no starter-template verb; it reports the file as present with the same
/// problem.
#[test]
fn a_starter_template_over_a_script_studio_could_not_load_is_refused() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        let (_p, root) = with_prefabs();
        let good = std::fs::read_to_string(root.join(GUIDE)).unwrap();
        let entity = unscripted_entity(&root);
        std::fs::write(root.join(GUIDE), &bytes).unwrap();
        if unreadable && !make_unreadable(&root.join(GUIDE)) {
            eprintln!("skipped {case}: this user can read a file with no permissions");
            continue;
        }
        let before = files_metadata(&root);
        let bytes_before = (!unreadable).then(|| files(&root));

        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp_listed(&mut c, GUIDE), Some(false), "{case}");
        let reason = mcp[0]["diagnostic"]["title"].as_str().unwrap().to_owned();
        let mut s = studio(&root);
        let (doc, tabs, undo) = (s.doc.clone(), s.files.open_tabs.clone(), s.undo.undo_len());
        let err = match s.attach_behavior_template(
            entity,
            BehaviorTemplateKind::TalkingCharacter,
            true,
        ) {
            Ok(path) => {
                s.open_script_for_entity(entity, &path);
                panic!("{case}: attached {path}")
            }
            Err(err) => err,
        };
        assert!(
            matches!(&err, engine_scene::SceneSdkError::ValidationFailed { component, field, reason: r }
                if component == "patina.behavior" && field == "asset" && *r == reason),
            "{case}: {err:?}"
        );
        assert_eq!(
            s.last_error_banner.as_deref(),
            Some(reason.as_str()),
            "{case}"
        );
        assert!(
            s.console
                .iter()
                .any(|e| format!("{:?}", e.level) == "Error" && e.text == reason),
            "{case}: logged"
        );
        assert!(
            !s.scripts.drafts.documents.contains_key(GUIDE),
            "{case}: no draft"
        );
        assert_eq!(s.files.open_tabs, tabs, "{case}: no tab");
        assert!(!script_tab_open(&s, GUIDE), "{case}: no tab");
        assert!(s.doc == doc, "{case}: the map is unchanged");
        assert_eq!(s.undo.undo_len(), undo, "{case}: nothing to undo");
        assert_eq!(studio_listed(&s, GUIDE), Some(false), "{case}");
        let play = s.start_play().unwrap_err().to_string();
        assert!(play.ends_with(&reason), "{case}: {play}");
        assert_eq!(studio_problems(&s), mcp, "{case}");
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(files_metadata(&root), before, "{case}: nothing written");
        if let Some(bytes) = &bytes_before {
            assert_eq!(&files(&root), bytes, "{case}: nothing written");
        }

        drop((s, c));
        if unreadable {
            restore_permissions(&root.join(GUIDE));
        }
        std::fs::write(root.join(GUIDE), &good).unwrap();
        let mut s = studio(&root);
        s.last_error_banner = None;
        let path = s
            .attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, true)
            .unwrap();
        assert_eq!(
            (path.as_str(), s.last_error_banner.as_deref()),
            (GUIDE, None)
        );
        s.open_script_for_entity(entity, &path);
        assert!(script_tab_open(&s, GUIDE), "{case}: fixed");
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (good.as_str(), false)
        );
        assert_eq!(
            behavior_asset(&s, entity).as_deref(),
            Some(GUIDE),
            "{case}: fixed"
        );
    }
}

/// A starter template at the path of a script Studio could not load when the project opened (not
/// UTF-8 text, unreadable, over the cap and not text), since fixed outside Studio, attaches the
/// file's own text, clean, loaded as a Files open loads it, whether it is the first try or a
/// retry after Add behavior refused the unfixed file (item 114). It used to attach a made-up
/// template, which Play ran and Save All wrote over the fixed file. Nothing is written by adding
/// it, saving keeps the file's text, and Studio's problems equal MCP's. A copy Studio holds over
/// a file since changed outside Studio is attached as held. MCP has no starter-template verb.
#[test]
fn a_starter_template_over_a_script_fixed_outside_studio_attaches_its_file() {
    let mut over_cap = vec![0xffu8];
    over_cap.resize(300 * 1024, b' ');
    let cases: [(&str, Vec<u8>, bool); 3] = [
        ("not UTF-8 text", NOT_TEXT.to_vec(), false),
        ("over the cap and not text", over_cap, false),
        ("unreadable", b"object Guide\nend\n".to_vec(), true),
    ];
    for (case, bytes, unreadable) in cases {
        for retry in [false, true] {
            let (_p, root) = with_prefabs();
            let fixed = std::fs::read_to_string(root.join(GUIDE))
                .unwrap()
                .replace("Greets", "Welcomes");
            let entity = unscripted_entity(&root);
            std::fs::write(root.join(GUIDE), &bytes).unwrap();
            if unreadable && !make_unreadable(&root.join(GUIDE)) {
                eprintln!("skipped {case}: this user can read a file with no permissions");
                break;
            }
            let mut s = studio(&root);
            assert!(
                !s.scripts.drafts.documents.contains_key(GUIDE),
                "{case}: not loaded"
            );
            if retry {
                s.attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, true)
                    .unwrap_err();
            }
            if unreadable {
                restore_permissions(&root.join(GUIDE));
            }
            std::fs::write(root.join(GUIDE), &fixed).unwrap();
            let before = files(&root);
            let undo = s.undo.undo_len();

            s.last_error_banner = None;
            let path = s
                .attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, true)
                .unwrap();
            s.open_script_for_entity(entity, &path);
            assert_eq!(
                (path.as_str(), s.last_error_banner.as_deref()),
                (GUIDE, None)
            );
            let doc = &s.scripts.drafts.documents[GUIDE];
            assert_eq!(
                (doc.source.as_str(), doc.is_dirty()),
                (fixed.as_str(), false),
                "{case} (retry {retry}): the file's own text, clean"
            );
            assert_eq!(behavior_asset(&s, entity).as_deref(), Some(GUIDE), "{case}");
            assert_eq!(s.undo.undo_len(), undo + 1, "{case}: one undo step");
            assert!(script_tab_open(&s, GUIDE), "{case}");
            assert_eq!(files(&root), before, "{case}: nothing written");

            let mut c = open(&root, true);
            assert_eq!(studio_problems(&s), mcp_problems(&mut c), "{case}");
            drop(c);
            s.start_play().unwrap();
            s.stop_play();
            s.execute_command_action(engine_editor::CommandAction::SaveAll);
            assert_eq!(
                std::fs::read_to_string(root.join(GUIDE)).unwrap(),
                fixed,
                "{case} (retry {retry}): saving keeps the file's text"
            );
        }
    }

    let (_q, root) = with_prefabs();
    let entity = unscripted_entity(&root);
    let mut s = studio(&root);
    let held = s.scripts.drafts.documents[GUIDE].source.clone();
    std::fs::write(
        root.join(GUIDE),
        "# Changed outside Studio\nobject Guide\nend\n",
    )
    .unwrap();
    s.attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, true)
        .unwrap();
    assert_eq!(
        s.scripts.drafts.documents[GUIDE].source, held,
        "the held copy"
    );
}

/// Add behavior's neighbours keep their results: with no file at the template's path it
/// attaches a new template draft, which Save creates; over a valid or uncompilable script it
/// attaches that script and keeps its file; over a copy Studio holds of a file that is no
/// longer text, or is gone, it attaches the held copy.
#[test]
fn a_starter_template_keeps_its_results_for_other_scripts() {
    for text in [None, Some(BROKEN)] {
        let (_p, root) = with_prefabs();
        if let Some(text) = text {
            std::fs::write(root.join(GUIDE), text).unwrap();
        }
        let file = std::fs::read_to_string(root.join(GUIDE)).unwrap();
        let entity = unscripted_entity(&root);
        let mut s = studio(&root);
        s.attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, true)
            .unwrap();
        let doc = &s.scripts.drafts.documents[GUIDE];
        assert_eq!(
            (doc.source.as_str(), doc.is_dirty()),
            (file.as_str(), false)
        );
        assert_eq!(behavior_asset(&s, entity).as_deref(), Some(GUIDE));
        s.execute_command_action(engine_editor::CommandAction::SaveAll);
        assert_eq!(std::fs::read_to_string(root.join(GUIDE)).unwrap(), file);
    }

    let (_p, root) = with_prefabs();
    std::fs::remove_file(root.join(GUIDE)).unwrap();
    let entity = unscripted_entity(&root);
    let mut s = studio(&root);
    s.attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, true)
        .unwrap();
    assert!(s.scripts.drafts.documents[GUIDE].is_dirty(), "a new draft");
    assert_eq!(behavior_asset(&s, entity).as_deref(), Some(GUIDE));
    s.execute_command_action(engine_editor::CommandAction::SaveAll);
    assert!(root.join(GUIDE).is_file(), "Save creates it");

    for gone in [false, true] {
        let (_q, root) = with_prefabs();
        let entity = unscripted_entity(&root);
        let mut s = studio(&root);
        let held = s.scripts.drafts.documents[GUIDE].source.clone();
        if gone {
            std::fs::remove_file(root.join(GUIDE)).unwrap();
        } else {
            std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
        }
        s.last_error_banner = None;
        s.attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, true)
            .unwrap();
        assert_eq!(s.last_error_banner, None, "held copy attaches");
        assert_eq!(s.scripts.drafts.documents[GUIDE].source, held);
        assert_eq!(behavior_asset(&s, entity).as_deref(), Some(GUIDE));
    }
}

/// The script entity `id` has in Studio's map.
fn behavior_asset(s: &StudioState, id: SceneEntityId) -> Option<String> {
    let component = s.doc.entities.get(&id)?.components.get("patina.behavior")?;
    component["asset"].as_str().map(str::to_owned)
}

/// Every file under `root` with its length and permissions, but the MCP session's own lock,
/// for comparing a project holding a file that cannot be read; the others compare bytes too.
fn files_metadata(root: &Path) -> Vec<(std::path::PathBuf, u64, bool)> {
    let mut out = Vec::new();
    let mut dirs = vec![root.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if !path.ends_with(".patina-mcp.lock") {
                let meta = std::fs::metadata(&path).unwrap();
                out.push((path, meta.len(), meta.permissions().readonly()));
            }
        }
    }
    out.sort();
    out
}

/// Makes `path` unreadable: false where this user can read it anyway (root), or off Unix.
pub(super) fn make_unreadable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
        std::fs::read(path).is_err()
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

pub(super) fn restore_permissions(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// The Files panel's neighbours keep their marks: a valid or uncompilable script is present in
/// both hosts; a missing script is Studio's Missing entry and is not listed by MCP's scan; an
/// empty path is listed by neither; an outside path is Studio's Missing entry and not MCP's;
/// and a good copy Studio holds over a file that is no longer text, or is gone, stays present
/// on reopening.
#[test]
fn the_files_panel_keeps_its_marks_for_other_scripts() {
    let (_p, root) = with_prefabs();
    assert_eq!(studio_listed(&studio(&root), GUIDE), Some(false));
    let mut c = open(&root, true);
    assert_eq!(mcp_listed(&mut c, GUIDE), Some(false));
    drop(c);
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    assert_eq!(studio_listed(&studio(&root), GUIDE), Some(false));
    let mut c = open(&root, true);
    assert_eq!(mcp_listed(&mut c, GUIDE), Some(false));
    drop(c);

    for (asset, studio_mark) in [
        ("behaviors/missing.pscript", Some(true)),
        ("", None),
        ("../outside.pscript", Some(true)),
    ] {
        let (_q, root) = with_prefabs();
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        v["entities"]["2"]["components"]["patina.behavior"]["asset"] = json!(asset);
        std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
        assert_eq!(
            studio_listed(&studio(&root), asset),
            studio_mark,
            "{asset:?}"
        );
        let mut c = open(&root, true);
        assert_eq!(mcp_listed(&mut c, asset), None, "{asset:?}");
    }

    // Reopening the map alone, without the project's own scan of missing files: a script with
    // no file is Missing, and one Studio could not load is present.
    for (bytes, missing) in [(None, true), (Some(&NOT_TEXT[..]), false)] {
        let (_q, root) = with_prefabs();
        let mut s = studio(&root);
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        v["entities"]["2"]["components"]["patina.behavior"]["asset"] = json!(OTHER);
        std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
        if let Some(bytes) = bytes {
            std::fs::write(root.join(OTHER), bytes).unwrap();
        }
        s.open_scene_from(&root.join(MAIN)).unwrap();
        assert_eq!(studio_listed(&s, OTHER), Some(missing), "{bytes:?}");
    }

    let (_q, root) = with_prefabs();
    let mut s = studio(&root);
    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
    s.open_scene_from(&root.join(MAIN)).unwrap();
    assert!(s.scripts.drafts.documents.contains_key(GUIDE), "held");
    assert_eq!(studio_listed(&s, GUIDE), Some(false));
    // Opening a held copy from Files opens it, whatever the file now holds.
    let tabs = s.files.open_tabs.len();
    s.last_error_banner = None;
    s.open_project_file(GUIDE);
    assert_eq!(s.last_error_banner, None, "held copy opens");
    assert_eq!(
        s.files.open_tabs.len(),
        tabs + 1,
        "held copy opens in a tab"
    );
    assert_eq!(s.scripts.active_script.as_deref(), Some(GUIDE));
    // A copy Studio holds over a file since deleted stays present, as before.
    std::fs::remove_file(root.join(GUIDE)).unwrap();
    s.open_scene_from(&root.join(MAIN)).unwrap();
    assert!(s.scripts.drafts.documents.contains_key(GUIDE), "held");
    assert_eq!(studio_listed(&s, GUIDE), Some(false));
}

/// Valid scripts and scenes stay clean, and a missing, empty or outside-project script keeps
/// exactly its one existing problem.
#[test]
fn valid_scripts_stay_clean_and_missing_ones_are_not_reported_twice() {
    let (_p, root) = with_prefabs();
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(studio_problems(&studio(&root)), Vec::<Value>::new());
    drop(c);
    for asset in ["behaviors/missing.pscript", "", "../outside.pscript"] {
        let (_q, root) = with_prefabs();
        let mut v: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(MAIN)).unwrap()).unwrap();
        v["entities"]["2"]["components"]["patina.behavior"]["asset"] = json!(asset);
        std::fs::write(root.join(MAIN), serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp.len(), 1, "{asset}: {mcp:?}");
        assert_ne!(mcp[0]["code"], SCRIPT_UNCOMPILABLE, "{asset}");
        assert_eq!(studio_problems(&studio(&root)), mcp, "{asset}");
    }
}

/// Fixing the file clears the problem over MCP; fixing the copy Studio holds clears it in
/// Studio without writing the file.
#[test]
fn fixing_the_script_clears_the_problem() {
    let (_p, root) = with_prefabs();
    let good = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    let mut s = studio(&root);
    assert_eq!(uncompilable(&studio_problems(&s)).len(), 2);
    hold(&mut s, &good);
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(
        std::fs::read_to_string(root.join(GUIDE)).unwrap(),
        BROKEN,
        "validation writes no held script"
    );
    let mut c = open(&root, true);
    assert_eq!(uncompilable(&mcp_problems(&mut c)).len(), 2);
    std::fs::write(root.join(GUIDE), &good).unwrap();
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
}

/// Studio judges the copy it holds exactly as its Play does; MCP and export judge the file.
#[test]
fn a_held_copy_is_judged_as_play_judges_it() {
    // A broken copy over a good file: Studio reports it and Play refuses; MCP and export pass.
    let (_a, root) = with_prefabs();
    let good = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    hold(&mut s, BROKEN);
    assert_eq!(
        uncompilable(&studio_problems(&s)),
        [
            ("2".to_owned(), GUIDE.to_owned(), ps0001()),
            ("12".to_owned(), GUIDE.to_owned(), ps0001()),
        ]
    );
    assert!(s.start_play().is_err());
    assert_eq!(std::fs::read_to_string(root.join(GUIDE)).unwrap(), good);
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);

    // A good copy over a broken file: Studio is clean and Play starts; MCP and export refuse.
    let (_b, root) = with_prefabs();
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    let mut s = studio(&root);
    hold(&mut s, &good);
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    s.start_play().unwrap();
    s.stop_play();
    let mut c = open(&root, true);
    assert_eq!(uncompilable(&mcp_problems(&mut c)).len(), 2);
    assert!(export_error(&mut c).is_some());
}

/// With a broken script, both hosts still save the map and rename files, and validating
/// changes nothing.
#[test]
fn an_uncompilable_script_refuses_nothing() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(GUIDE), BROKEN).unwrap();
    let before = std::fs::read(root.join(MAIN)).unwrap();
    let mut c = open(&root, true);
    let first = c.call("scene_validate", json!({}), true);
    assert_eq!(c.call("scene_validate", json!({}), true), first);
    assert_eq!(first["revision"], "0");
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), before);
    c.call("scene_save", json!({"expected_revision":"0"}), true);
    drop(c);
    let mut s = studio(&root);
    s.set_entity_property(
        SceneEntityId(2),
        "sample.npc",
        "display_name",
        json!("Rowan the Guide"),
        None,
    )
    .unwrap();
    s.save_scene().unwrap();
    s.rename_project_file(GUIDE, "mentor").unwrap();
    let left: Vec<(String, String)> = uncompilable(&studio_problems(&s))
        .into_iter()
        .map(|(e, s, _)| (e, s))
        .collect();
    assert_eq!(
        left,
        [
            ("2".to_owned(), "behaviors/mentor.pscript".to_owned()),
            ("12".to_owned(), "behaviors/mentor.pscript".to_owned()),
        ]
    );
}

fn assert_ignored_handler_id(studio: &StudioState, client: &mut Client) {
    let doc = studio.scripts.active_doc().unwrap();
    assert!(doc.compile.is_ok());
    let diagnostics = &doc.compile.diagnostics;
    assert_eq!(diagnostics.len(), 1, "{diagnostics:?}");
    let warning = &diagnostics[0];
    assert_eq!(warning.severity, engine_script::DiagnosticSeverity::Warning);
    assert_eq!(warning.code, "PS0108");
    assert_eq!(warning.title, "`@id` has no effect on handler `interact`");
    assert_eq!(warning.span.text(&doc.source), Some("interact"));
    assert_eq!((warning.span.line, warning.span.col), (6, 6));
    let read = client.call("script_read", json!({"path":GUIDE}), true);
    assert_eq!(read["draft"]["diagnostics"], json!(diagnostics));
}

/// Guide with an `@id` annotation whose string has no `(` before it is refused alike by Studio's
/// validation, MCP's `scene_validate` and Studio's script editor, with PS0001 "Expected `(`" at
/// its string; it used to compile as if written `@id("…")` (item 178). The closed annotation
/// compiles with a warning only on the handler. The guide keeps its bytes.
#[test]
fn an_annotation_with_no_open_parenthesis_is_refused_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let (state, handler) = ("  state greeted: Bool = false\n", "  on interact(player)\n");
    assert!(own.contains(state) && own.contains(handler));
    let before = |line: &str, id: &str| own.replacen(line, &format!("  {id}\n{line}"), 1);

    let valid_handler = before(handler, "@id(\"interact\") # kept");
    for (text, refused) in [
        (
            before(state, "@id \"greeted\""),
            Some((3, 7, "\"greeted\"")),
        ),
        (
            before(state, "@id \"greeted\") # kept").replace('\n', "\r\n"),
            Some((3, 7, "\"greeted\"")),
        ),
        (
            before(handler, "@id \"interact\""),
            Some((5, 7, "\"interact\"")),
        ),
        (before(state, "@id(\"greeted\")"), None),
        (valid_handler.clone(), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    d.span.start,
                    d.span.end,
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        let Some((line, column, at)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            if text == valid_handler {
                assert_ignored_handler_id(&s, &mut c);
            } else {
                assert!(editor.is_empty(), "{text:?}: {editor:?}");
            }
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": "Expected `(`", "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor.len(), 1, "{text:?}: {editor:?}");
        let (title, l, c, start, end) = editor[0].clone();
        assert_eq!(
            (title.as_str(), l, c),
            ("PS0001 Expected `(`", line, column),
            "{text:?}"
        );
        let bytes = &text[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()];
        assert_eq!(bytes, at, "{text:?}");
    }
}

/// Guide with an asset type written against its `=` (`param bridge: Asset<Item>= asset(…)`, or
/// `Asset<Item >= …`) reports as with `Asset<Item> = …`, alike in Studio's validation, MCP's
/// `scene_validate` and Studio's script editor: it was refused with "Expected `=`" at the `>=`
/// (item 184). A malformed glued form (`==`, or `=` in a signal's list) is told where its own
/// text is, pinned here alike in all three; that it is told as its spaced twin is, is proven in
/// `engine_script`'s `glued_asset_type.rs`. The guide keeps its bytes.
#[test]
fn a_glued_asset_type_compiles_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let state = "  state greeted: Bool = false\n";
    assert!(own.contains(state));
    let after_state = |member: &str| own.replacen(state, &format!("{state}  {member}\n"), 1);
    let param = |ty: &str| after_state(&format!("param bridge: {ty} asset(\"items/bridge.item\")"));
    // What Studio, MCP and the editor report for `text`, the guide's bytes kept.
    let report = |text: &str| {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, String)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    text[usize::try_from(d.span.start).unwrap()
                        ..usize::try_from(d.span.end).unwrap()]
                        .to_owned(),
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        (in_studio, editor)
    };
    let (spaced, spaced_editor) = report(&param("Asset<Item> ="));
    assert!(spaced_editor.is_empty(), "{spaced_editor:?}");
    for glued in [
        param("Asset<Item>="),
        param("Asset<Item >="),
        param("Asset<Item>=").replace('\n', "\r\n"),
    ] {
        let (in_studio, editor) = report(&glued);
        assert!(editor.is_empty(), "{glued:?}: {editor:?}");
        assert_eq!(in_studio, spaced, "{glued:?}");
    }
    // The line and column of byte `at`, counted from the text itself.
    let place = |text: &str, at: usize| -> (u32, u32) {
        let before = &text[..at];
        let start = before.rfind('\n').map_or(0, |i| i + 1);
        (
            u32::try_from(before.matches('\n').count() + 1).unwrap(),
            u32::try_from(before[start..].chars().count() + 1).unwrap(),
        )
    };
    // Each error is reported once, exactly on the offending token.
    for (text, title, at) in [
        (param("Asset<Item>=="), "Expected `=`", "=="),
        (
            after_state("signal crossed(bridge: Asset<Item>=)"),
            "Expected `)`",
            "=",
        ),
        (
            after_state("signal crossed(bridge: Asset<Item> =)"),
            "Expected `)`",
            "=",
        ),
    ] {
        let (in_studio, editor) = report(&text);
        assert_eq!(editor.len(), 1, "{text:?}: {editor:?}");
        let start = text.find("Asset<Item>").unwrap();
        let byte = start + text[start..].find(at).unwrap();
        let (line, column) = place(&text, byte);
        assert_eq!(
            editor[0],
            (format!("PS0001 {title}"), line, column, at.to_owned()),
            "{text:?}: {editor:?}"
        );
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": title, "line": line, "column": column}),
                "{text:?}"
            );
        }
    }
}

/// Guide with a bare `@`, an annotation with no name, above its `end` or a member: Studio's
/// validation, MCP's `scene_validate` and Studio's script editor all tell it once, PS0001
/// "Expected annotation name" where the name was expected. It was told twice there, the second as
/// an unexpected declaration naming `end` as expected (item 183). Where the file ends after it, the
/// object is still told unclosed. With a comment in its place the guide reports as before, and the
/// guide keeps its bytes.
#[test]
fn a_bare_at_is_told_once_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    const NO_NAME: &str = "PS0001 Expected annotation name";
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let (close, state) = ("  end\nend\n", "  state greeted: Bool = false\n");
    assert!(own.ends_with(close) && own.contains(state));
    let before_end = own.replacen(close, "  end\n  @\nend\n", 1);
    let above_member = own.replacen(state, &format!("  @\n{state}"), 1);
    let at_file_end = own.replacen(close, "  end\n  @\n", 1);
    let commented = own.replacen(state, &format!("  # @\n{state}"), 1);
    // The line and column of byte `at`, counted from the text itself.
    let place = |text: &str, at: usize| -> (u32, u32) {
        let before = &text[..at];
        let start = before.rfind('\n').map_or(0, |i| i + 1);
        (
            u32::try_from(before.matches('\n').count() + 1).unwrap(),
            u32::try_from(before[start..].chars().count() + 1).unwrap(),
        )
    };
    // Where the name was expected: the line break after the `@`.
    let after_at = |text: &str| text.find("  @\n").unwrap() + 3;
    let (b_line, b_col) = place(&before_end, after_at(&before_end));
    let (m_line, m_col) = place(&above_member, after_at(&above_member));
    let (f_line, f_col) = place(&at_file_end, after_at(&at_file_end));
    let (e_line, e_col) = place(&at_file_end, at_file_end.len());
    assert_eq!((b_col, m_col, f_col, e_col), (4, 4, 4, 1));
    for (text, editor_told) in [
        (
            before_end.clone(),
            vec![(NO_NAME.to_owned(), b_line, b_col, "\n")],
        ),
        (
            above_member.clone(),
            vec![(NO_NAME.to_owned(), m_line, m_col, "\n")],
        ),
        (
            at_file_end.clone(),
            vec![
                (NO_NAME.to_owned(), f_line, f_col, "\n"),
                (
                    "PS0001 Unclosed `object Guide`".to_owned(),
                    e_line,
                    e_col,
                    "",
                ),
            ],
        ),
        (commented.clone(), vec![]),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, &str)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    &text[usize::try_from(d.span.start).unwrap()
                        ..usize::try_from(d.span.end).unwrap()],
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        assert_eq!(editor, editor_told, "{text:?}");
        if editor_told.is_empty() {
            assert_eq!(in_studio, as_own, "{text:?}");
            continue;
        }
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        let (_, line, column, _) = &editor_told[0];
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": "Expected annotation name", "line": line, "column": column}),
                "{text:?}"
            );
        }
    }
}

/// Guide with an annotation and no member after it, on the line above the object's `end`: Studio's
/// validation, MCP's `scene_validate` and Studio's script editor all tell it once, PS0001
/// "Expected declaration after annotation" at that `end`, with no "Unclosed `object Guide`". It
/// was told as an unexpected declaration, and the object as unclosed at the file's end (item 182).
/// Where the file ends after it, the object is still told unclosed. The annotation on its member
/// compiles, as before, and the guide keeps its bytes.
#[test]
fn a_dangling_annotation_is_told_once_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    const DANGLING: &str = "PS0001 Expected declaration after annotation";
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let (close, state) = ("  end\nend\n", "  state greeted: Bool = false\n");
    assert!(own.ends_with(close) && own.contains(state));
    let before_end = own.replacen(close, "  end\n  @id(\"greeted_before\")\nend\n", 1);
    let at_file_end = own.replacen(close, "  end\n  @id(\"greeted_before\")\n", 1);
    let on_its_member = own.replacen(state, &format!("  @id(\"greeted_before\")\n{state}"), 1);
    // The line and column of byte `at`, counted from the text itself.
    let place = |text: &str, at: usize| -> (u32, u32) {
        let before = &text[..at];
        let start = before.rfind('\n').map_or(0, |i| i + 1);
        (
            u32::try_from(before.matches('\n').count() + 1).unwrap(),
            u32::try_from(before[start..].chars().count() + 1).unwrap(),
        )
    };
    let end_at = before_end.rfind("end\n").unwrap();
    let (end_line, end_col) = place(&before_end, end_at);
    let (eof_line, eof_col) = place(&at_file_end, at_file_end.len());
    assert_eq!((end_col, eof_col), (1, 1));
    for (text, editor_told) in [
        (
            before_end.clone(),
            vec![(DANGLING.to_owned(), end_line, end_col, "end")],
        ),
        (
            at_file_end.clone(),
            vec![
                (DANGLING.to_owned(), eof_line, eof_col, ""),
                (
                    "PS0001 Unclosed `object Guide`".to_owned(),
                    eof_line,
                    eof_col,
                    "",
                ),
            ],
        ),
        (on_its_member.clone(), vec![]),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, &str)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    &text[usize::try_from(d.span.start).unwrap()
                        ..usize::try_from(d.span.end).unwrap()],
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        assert_eq!(editor, editor_told, "{text:?}");
        if editor_told.is_empty() {
            assert_eq!(in_studio, as_own, "{text:?}");
            continue;
        }
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        let (_, line, column, _) = &editor_told[0];
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": "Expected declaration after annotation", "line": line, "column": column}),
                "{text:?}"
            );
        }
    }
}

/// Guide whose welcome text goes on below a line break taken by a backslash, with an unknown name
/// on the continued line or below it: Studio's validation, MCP's `scene_validate` and Studio's
/// script editor all tell it on the line and column its bytes are on. They used to tell it a line
/// too low, and on the continued line at a column counted from the line above (item 181). The
/// continued text alone compiles, as before, and the guide keeps its bytes.
#[test]
fn a_diagnostic_after_an_escaped_line_break_is_told_where_its_bytes_are_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let (welcome, care) = ("Meadowbrook! The old bridge", "to player\n    end\n  end");
    assert!(own.contains(welcome) && own.contains(care));
    let continued = own.replacen(welcome, "Meadowbrook!\\\nThe old bridge", 1);
    // (place in the text, the name told)
    let unknown = |text: &str, at: &str, name: &str| -> (String, usize) {
        let text = text.replacen(at, &at.replacen("player", name, 1), 1);
        let byte = text.find(name).unwrap();
        (text, byte)
    };
    let (on_it, on_it_at) = unknown(&continued, "here.\" to player", "playr");
    let (below, below_at) = unknown(&continued, care, "playz");
    for (text, refused) in [
        (on_it.clone(), Some((8, 37, on_it_at, "playr"))),
        (below.clone(), Some((11, 65, below_at, "playz"))),
        (continued.clone(), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    d.span.start,
                    d.span.end,
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        let Some((line, column, byte, name)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0102", "title": format!("Unknown name `{name}`"), "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor.len(), 1, "{text:?}: {editor:?}");
        let (title, l, c, start, end) = editor[0].clone();
        assert_eq!(
            (title.as_str(), l, c),
            (
                format!("PS0102 Unknown name `{name}`").as_str(),
                line,
                column
            ),
            "{text:?}"
        );
        let bytes = &text[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()];
        assert_eq!(
            (bytes, usize::try_from(start).unwrap()),
            (name, byte),
            "{text:?}"
        );
        // The line and column, counted from the text itself.
        let before = &text[..byte];
        let line_start = before.rfind('\n').map_or(0, |i| i + 1);
        let counted = (
            before.matches('\n').count() + 1,
            before[line_start..].chars().count() + 1,
        );
        assert_eq!(
            (
                usize::try_from(line).unwrap(),
                usize::try_from(column).unwrap()
            ),
            counted,
            "{text:?}"
        );
    }
}

/// Guide with an asset type left without its `>` (`Asset<Item`), on a param or a signal's
/// parameter, is refused alike by Studio's validation, MCP's `scene_validate` and Studio's script
/// editor, with PS0001 "Expected `>`" where the `>` was expected; it used to compile as if closed
/// (item 180). The closed type reports as the guide does, with no diagnostic in the editor, and
/// the guide keeps its bytes.
#[test]
fn an_asset_type_left_open_is_refused_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let state = "  state greeted: Bool = false\n";
    assert!(own.contains(state));
    let after_state = |member: &str| own.replacen(state, &format!("{state}  {member}\n"), 1);
    let param = |ty: &str| {
        after_state(&format!(
            "param bridge: {ty} = asset(\"items/bridge.item\")"
        ))
    };
    let signal = |ty: &str| after_state(&format!("signal crossed(bridge: {ty}) # c"));

    for (text, refused) in [
        (param("Asset<Item"), Some((4, 28, "="))),
        (
            param("Asset<Item").replace('\n', "\r\n"),
            Some((4, 28, "=")),
        ),
        (signal("Asset<Item"), Some((4, 36, ")"))),
        (param("Asset<Item>"), None),
        (signal("Asset < Item >"), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    d.span.start,
                    d.span.end,
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        let Some((line, column, at)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": "Expected `>`", "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor.len(), 1, "{text:?}: {editor:?}");
        let (title, l, c, start, end) = editor[0].clone();
        assert_eq!(
            (title.as_str(), l, c),
            ("PS0001 Expected `>`", line, column),
            "{text:?}"
        );
        let bytes = &text[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()];
        assert_eq!(bytes, at, "{text:?}");
    }
}

/// Guide with an empty stable ID, `@id("")`, is refused alike by Studio's validation, MCP's
/// `scene_validate` and Studio's script editor, with PS0001 "Empty string in `@id(...)`" at its
/// `""`. It used to compile with state saved under the key `""` (item 179). A nonempty ID
/// compiles with a warning only on the handler. The guide keeps its bytes.
#[test]
fn an_empty_stable_id_is_refused_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let (state, handler) = ("  state greeted: Bool = false\n", "  on interact(player)\n");
    assert!(own.contains(state) && own.contains(handler));
    let before = |line: &str, id: &str| own.replacen(line, &format!("  {id}\n{line}"), 1);

    let valid_handler = before(handler, "@id(\"interact\") # kept");
    for (text, refused) in [
        (before(state, "@id(\"\")"), Some((3, 7, "\"\""))),
        (
            before(state, "@id(\"\") # kept").replace('\n', "\r\n"),
            Some((3, 7, "\"\"")),
        ),
        (before(handler, "@id(\"\")"), Some((5, 7, "\"\""))),
        (before(state, "@id(\"greeted\")"), None),
        (valid_handler.clone(), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    d.span.start,
                    d.span.end,
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        let Some((line, column, at)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            if text == valid_handler {
                assert_ignored_handler_id(&s, &mut c);
            } else {
                assert!(editor.is_empty(), "{text:?}: {editor:?}");
            }
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": "Empty string in `@id(...)`", "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor.len(), 1, "{text:?}: {editor:?}");
        let (title, l, c, start, end) = editor[0].clone();
        assert_eq!(
            (title.as_str(), l, c),
            ("PS0001 Empty string in `@id(...)`", line, column),
            "{text:?}"
        );
        let bytes = &text[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()];
        assert_eq!(bytes, at, "{text:?}");
    }
}

/// Guide with an `@id("…")` annotation, its handler's names or an asset constant left without
/// its `)` is refused alike by Studio's validation, MCP's `scene_validate` and Studio's script
/// editor, with PS0001 "Expected `)`" where the `)` was expected; each used to compile as if
/// closed (item 177). The closed forms report as the guide does, with no diagnostic in the
/// editor, and the guide keeps its bytes.
#[test]
fn an_annotation_handler_or_asset_left_open_is_refused_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let (state, handler) = ("  state greeted: Bool = false\n", "  on interact(player)\n");
    assert!(own.contains(state) && own.contains(handler));
    let annotated = |id: &str| own.replacen(state, &format!("  {id}\n{state}"), 1);
    let with_asset = |asset: &str| {
        own.replacen(
            state,
            &format!("{state}  param bridge: Asset<Item> = {asset}\n"),
            1,
        )
    };
    let handler_open = own.replacen(handler, "  on interact(player\n", 1);

    for (text, refused) in [
        (annotated("@id(\"greeted\""), Some((3, 16, "\n"))),
        (handler_open.clone(), Some((5, 21, "\n"))),
        (handler_open.replace('\n', "\r\n"), Some((5, 21, "\n"))),
        (
            with_asset("asset(\"items/bridge.item\" # c"),
            Some((4, 60, "\n")),
        ),
        (annotated("@id(\"greeted\")"), None),
        (
            own.replacen(handler, "  on interact( player ) # c\n", 1),
            None,
        ),
        (with_asset("asset(\"items/bridge.item\")"), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    d.span.start,
                    d.span.end,
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the guide keeps its bytes"
        );
        let Some((line, column, at)) = refused else {
            assert!(
                uncompilable(&in_studio).is_empty(),
                "{text:?}: {in_studio:?}"
            );
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            assert_eq!(in_studio, as_own, "{text:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": "Expected `)`", "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor.len(), 1, "{text:?}: {editor:?}");
        let (title, l, c, start, end) = editor[0].clone();
        assert_eq!(
            (title.as_str(), l, c),
            ("PS0001 Expected `)`", line, column),
            "{text:?}"
        );
        let bytes = &text[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()];
        assert_eq!(bytes, at, "{text:?}");
    }
}

/// Guide with a group, `( expression )`, left without its `)` is refused alike by Studio's
/// validation, MCP's `scene_validate` and Studio's script editor, with PS0001 "Expected `)`" where
/// the `)` was expected; it used to compile as if closed (item 176). Closed and nested groups
/// report as the guide does, with no diagnostic in the editor, and the guide keeps its bytes.
#[test]
fn an_unclosed_group_is_refused_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let welcome = "say \"Welcome to Meadowbrook! The old bridge is east of here.\"";
    assert!(own.contains(welcome) && own.contains("if not greeted\n"));
    let say_open = own.replacen("say \"Welcome", "say (\"Welcome", 1);
    let if_open = own.replacen("if not greeted\n", "if not (greeted\n", 1);
    let at_end = "object Guide\n  state greeted: Bool = (false".to_owned();

    for (text, refused) in [
        (say_open.clone(), Some((7, 70, "to", 1))),
        (if_open.clone(), Some((6, 20, "\n", 1))),
        (if_open.replace('\n', "\r\n"), Some((6, 20, "\n", 1))),
        // The object is left open there too.
        (at_end.clone(), Some((2, 31, "", 2))),
        (
            own.replacen(welcome, &format!("say ({})", &welcome[4..]), 1),
            None,
        ),
        (
            own.replacen("if not greeted\n", "if (not ((greeted)))\n", 1),
            None,
        ),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| {
                (
                    format!("{} {}", d.code, d.title),
                    d.span.line,
                    d.span.col,
                    d.span.start,
                    d.span.end,
                )
            })
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the file keeps its bytes"
        );
        let Some((line, column, at, told)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": "Expected `)`", "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor.len(), told, "{text:?}: {editor:?}");
        if told == 2 {
            assert_eq!(editor[1].0, "PS0001 Unclosed `object Guide`", "{editor:?}");
        }
        let (title, l, c, start, end) = editor.first().cloned().unwrap();
        assert_eq!(
            (title.as_str(), l, c),
            ("PS0001 Expected `)`", line, column),
            "{text:?}"
        );
        let bytes = &text[usize::try_from(start).unwrap()..usize::try_from(end).unwrap()];
        assert_eq!(bytes, at, "{text:?}");
    }
}

/// A diagnostic at the end of a line that ends in a comment is told alike by Studio's validation,
/// MCP's `scene_validate` and Studio's script editor at that line's break, where its bytes are,
/// not at the comment's `#` (Peter's decision, item 175); the same line at the end of the file is
/// told at the same place. Guide with a comment after every line compiles as before, and every
/// file keeps its bytes.
#[test]
fn a_diagnostic_at_the_end_of_a_commented_line_is_told_at_its_break_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");
    let commented: String = own
        .lines()
        .map(|l| {
            if l.trim().is_empty() {
                format!("{l}\n")
            } else {
                format!("{l}  # note \u{e9}\t\n")
            }
        })
        .collect();

    for (text, refused) in [
        (
            "object # note\nend\n".to_owned(),
            Some(("Expected object name", 1, 14)),
        ),
        (
            "object Guide\r\n  state greeted: #\t\u{e9}\r\nend\r\n".to_owned(),
            Some(("Expected type name", 2, 21)),
        ),
        (
            "object Guide\n  state greeted: # c".to_owned(),
            Some(("Expected type name", 2, 21)),
        ),
        (commented.clone(), None),
        (commented.replace('\n', "\r\n"), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| (format!("{} {}", d.code, d.title), d.span.line, d.span.col))
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the file keeps its bytes"
        );
        let Some((title, line, column)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": title, "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(
            editor.first(),
            Some(&(format!("PS0001 {title}"), line, column)),
            "{text:?}: {editor:?}"
        );
    }
}

/// Guide ending inside a comment, with no line break after it, is told alike by Studio's
/// validation, MCP's `scene_validate` and Studio's script editor where the file ends, after the
/// comment (item 174); it used to be told at the comment's `#`. A whole script ending in a
/// comment compiles as before, and the file keeps its bytes.
#[test]
fn a_script_ending_in_a_comment_is_told_where_it_ends_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");

    for (text, refused) in [
        (
            "# only a comment".to_owned(),
            Some(("Expected `object` declaration", 1, 17)),
        ),
        (
            "\n  # only a comment\t\u{e9}".to_owned(),
            Some(("Expected `object` declaration", 2, 21)),
        ),
        (
            "object Guide\n  state greeted: Bool = false\n# tail".to_owned(),
            Some(("Unclosed `object Guide`", 3, 7)),
        ),
        (format!("{own}# done"), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<(String, u32, u32)> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| (format!("{} {}", d.code, d.title), d.span.line, d.span.col))
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the file keeps its bytes"
        );
        let Some((title, line, column)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": title, "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(
            editor,
            [(format!("PS0001 {title}"), line, column)],
            "{text:?}"
        );
    }
}

/// Guide saved with a UTF-8 byte order mark at its start, as some editors write one, compiles in
/// Studio's validation, MCP's `scene_validate` and Studio's script editor as guide without it,
/// and the file keeps its bytes (item 173). It used to be refused as an unexpected character in
/// every host. A second mark, or text after the object, is still reported alike, at the line and
/// column it has without the first mark.
#[test]
fn a_leading_byte_order_mark_compiles_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");

    let last_line = u64::try_from(own.lines().count()).unwrap();
    let mark = "\u{feff}";
    for (text, refused) in [
        (format!("{mark}{own}"), None),
        (format!("{mark}{}", own.replace('\n', "\r\n")), None),
        (format!("{mark}# the guide\n{own}"), None),
        (
            format!("{mark}{mark}{own}"),
            Some(("Unexpected character `\u{feff}`", 1, 1)),
        ),
        (
            format!("{mark}{own}XYZ (\n"),
            Some(("Unexpected text after `object Guide`", last_line + 1, 1)),
        ),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<String> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| format!("{} {}", d.code, d.title))
            .collect();
        assert_eq!(
            std::fs::read_to_string(root.join(GUIDE)).unwrap(),
            text,
            "{text:?}: the file keeps its bytes"
        );
        let Some((title, line, column)) = refused else {
            assert_eq!(in_studio, as_own, "{text:?}");
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": title, "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor, [format!("PS0001 {title}")], "{text:?}");
    }
}

/// Text after guide's `end` (`XYZ (`, a second object, `end XYZ` on its line) is reported alike
/// by Studio's validation and MCP's `scene_validate`, as a script that does not compile, with the
/// compiler's diagnostic at the text, and in Studio's script editor (item 168). It used to
/// compile with no word in either host. Comments and blank lines after `end` are as before: the
/// project reports as it does with guide's own text.
#[test]
fn text_after_a_scripts_object_is_reported_alike_in_studio_and_mcp() {
    use super::meadowbrook::meadowbrook_copy;
    let fresh = meadowbrook_copy();
    let root = fresh.path().canonicalize().unwrap();
    let own = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    let mut s = studio(&root);
    s.refresh_validation();
    let as_own = studio_problems(&s);
    assert!(uncompilable(&as_own).is_empty(), "{as_own:?}");

    let last_line = u64::try_from(own.lines().count()).unwrap();
    let before_end = own.trim_end().strip_suffix("end").unwrap();
    for (text, at) in [
        (format!("{own}XYZ ("), Some((last_line + 1, 1))),
        (
            format!("{own}object Second\nend\n"),
            Some((last_line + 1, 1)),
        ),
        (format!("{before_end}end XYZ\n"), Some((last_line, 5))),
        (format!("{own}# done\n"), None),
        (format!("{own}\n\n  \n"), None),
    ] {
        let q = meadowbrook_copy();
        let root = q.path().canonicalize().unwrap();
        std::fs::write(root.join(GUIDE), &text).unwrap();
        let mut s = studio(&root);
        s.refresh_validation();
        let in_studio = studio_problems(&s);
        let mut c = open(&root, false);
        assert_eq!(mcp_problems(&mut c), in_studio, "{text:?}");
        s.open_project_file(GUIDE);
        let editor: Vec<String> = s
            .scripts
            .active_doc()
            .unwrap()
            .compile
            .diagnostics
            .iter()
            .map(|d| format!("{} {}", d.code, d.title))
            .collect();
        let Some((line, column)) = at else {
            assert_eq!(in_studio, as_own, "{text:?}");
            assert!(editor.is_empty(), "{text:?}: {editor:?}");
            continue;
        };
        let reported = uncompilable(&in_studio);
        assert!(!reported.is_empty(), "{text:?}");
        let title = "Unexpected text after `object Guide`";
        for (_, script, diagnostic) in reported {
            assert_eq!(script, GUIDE);
            assert_eq!(
                diagnostic,
                json!({"code": "PS0001", "title": title, "line": line, "column": column}),
                "{text:?}"
            );
        }
        assert_eq!(editor, [format!("PS0001 {title}")], "{text:?}");
        assert_eq!(std::fs::read_to_string(root.join(GUIDE)).unwrap(), text);
    }
}
