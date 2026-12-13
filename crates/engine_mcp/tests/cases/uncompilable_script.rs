//! `scene_validate` and Studio's Problems list report an entity whose script is present but
//! does not compile, alike, with a stable code, the entity, the script's path and the compiler's
//! diagnostic. Studio judges a script it holds by its copy, as its Play does; MCP judges the
//! project's file, as export does. Validation reports; it refuses and writes nothing. Studio's
//! Play refuses a script file it could not load (one that is not UTF-8 text) in validation's
//! and export's words, never as missing.
use super::Client;
use super::meadowbrook::open;
use super::rename_prefab_references::{GUIDE, KIT, MAIN, with_prefabs};
use engine_editor::StudioState;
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

fn ps0001() -> Value {
    json!({"code": "PS0001", "title": "Unclosed `object Broken`", "line": 4, "column": 1})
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
    let registry = s.scripts.behavior_registry.clone();
    s.scripts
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
    assert!(play.contains("line 4") && play.contains("PS0001"), "{play}");
    let export = export_error(&mut c).unwrap();
    assert!(
        export.contains(GUIDE) && export.contains("line 4: PS0001"),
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
fn files(root: &Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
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

const NOT_TEXT: [u8; 4] = [0xff, 0xfe, b'o', b'b'];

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

/// Play's neighbours keep their words: a missing, empty or outside-project script is missing to
/// Play, a script that does not compile names its line, a valid one starts, and a good copy
/// Studio holds over a file that is not text starts Play (judged by the copy, as before), while
/// MCP and export judge the file.
#[test]
fn play_keeps_its_words_for_missing_uncompilable_valid_and_held_scripts() {
    for asset in ["behaviors/missing.pscript", "", "../outside.pscript"] {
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
            "Play didn't start because guide.pscript line 4 has an error (PS0001). Your draft is safe."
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
