//! MCP's `script_read` shows a project script as Studio's Script view opens one it holds no
//! copy of, through the same judgement (`engine_sprite::project_checks::open_script`, built on
//! the `project_script` check Studio's open refusal, validation and export share):
//!
//! - the file's text, byte for byte, with its length and SHA-256;
//! - the unsaved source of its crash-recovery copy, which Studio loads as an unsaved draft;
//! - a `\`-separated path read as its `/` path, as Studio's Files open reads it;
//! - a path outside the project, a file that is not text, over the size cap or unreadable
//!   refused in the words Studio's banner shows, with nothing loaded in either host;
//! - a script under a linked folder refused alike, as export reads no path through a link;
//! - a behavior file without the `.pscript` extension read while the open map attaches it;
//! - a script name export cannot read (`%`, `#`, `?`) refused when created or renamed;
//! - a missing script and a path that is not a script refused with a stable code.
//!
//! Reading writes nothing.
use super::meadowbrook::open;
use super::rename_prefab_references::{GUIDE, MAIN, with_prefabs};
use super::uncompilable_script::{
    NOT_TEXT, files, make_unreadable, mcp_problems, restore_permissions, studio, studio_problems,
};
use engine_scene::document::{ScriptRecovery, autosave_path_for};
use serde_json::{Value, json};
use std::path::Path;

const OTHER: &str = "behaviors/other.pscript";
const OTHER_TEXT: &str = "object Other\n  on interact(player)\n    say \"Hello\"\n  end\nend\n";

fn read(c: &mut super::Client, path: &str, ok: bool) -> Value {
    c.call("script_read", json!({ "path": path }), ok)
}

/// What Studio's Script view holds for `path` once opened: `(source, unsaved)`.
fn studio_open(s: &mut engine_editor::StudioState, path: &str) -> Option<(String, bool)> {
    s.open_project_file(path);
    s.scripts
        .drafts
        .documents
        .get(&path.replace('\\', "/"))
        .map(|d| (d.source.clone(), d.source != d.saved_source))
}

#[test]
fn a_script_reads_as_studio_opens_it() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(OTHER), OTHER_TEXT).unwrap();
    let before = files(&root);
    let mut c = open(&root, false);
    for path in [GUIDE, OTHER] {
        let on_disk = std::fs::read_to_string(root.join(path)).unwrap();
        let got = read(&mut c, path, true);
        assert_eq!(got["path"], path);
        assert_eq!(got["text"], on_disk.as_str(), "{path}");
        assert_eq!(got["bytes"], on_disk.len().to_string(), "{path}");
        assert_eq!(
            got["sha256"],
            engine_core::digest::sha256_hex(on_disk.as_bytes()),
            "{path}"
        );
        assert_eq!(got["recovered"], Value::Null, "{path}");
        // Studio opens the same text, clean.
        let mut s = studio(&root);
        assert_eq!(
            studio_open(&mut s, path),
            Some((on_disk.clone(), false)),
            "{path}"
        );
        // A `\`-separated spelling is the same script in both hosts.
        let back = path.replace('/', "\\");
        assert_eq!(read(&mut c, &back, true), got, "{back}");
        let mut s = studio(&root);
        assert_eq!(studio_open(&mut s, &back), Some((on_disk, false)), "{back}");
    }
    assert_eq!(files(&root), before, "reading writes nothing");
}

/// A crash-recovery copy Studio would load as an unsaved draft is returned beside the file's
/// text; a stale or foreign copy is not, in either host.
#[test]
fn a_recovery_copy_reads_as_the_unsaved_draft_studio_loads() {
    let (_p, root) = with_prefabs();
    std::fs::write(root.join(OTHER), OTHER_TEXT).unwrap();
    let draft = OTHER_TEXT.replace("Hello", "Hello again");
    let copy = autosave_path_for(&root.join(OTHER));
    let recovery = |asset: &str| {
        serde_json::to_string(&ScriptRecovery {
            asset: asset.to_owned(),
            source: draft.clone(),
        })
        .unwrap()
    };
    std::fs::write(&copy, recovery(OTHER)).unwrap();
    let before = files(&root);
    let mut c = open(&root, false);
    let got = read(&mut c, OTHER, true);
    assert_eq!(got["text"], OTHER_TEXT);
    assert_eq!(got["recovered"]["text"], draft.as_str());
    assert_eq!(got["recovered"]["bytes"], draft.len().to_string());
    let mut s = studio(&root);
    assert_eq!(studio_open(&mut s, OTHER), Some((draft.clone(), true)));
    drop(s);
    assert_eq!(files(&root), before, "reading writes nothing");

    // A copy written for another script is not this one's, in either host.
    std::fs::write(&copy, recovery(GUIDE)).unwrap();
    assert_eq!(read(&mut c, OTHER, true)["recovered"], Value::Null);
    let mut s = studio(&root);
    assert_eq!(
        studio_open(&mut s, OTHER),
        Some((OTHER_TEXT.to_owned(), false))
    );
}

/// What each host does with a script it cannot show: MCP's refusal code and message, and
/// Studio's banner, with no copy of the script loaded.
fn refused_alike(root: &Path, path: &str, code: &str) -> String {
    let mut c = open(root, false);
    let got = read(&mut c, path, false);
    assert_eq!(got["code"], code, "{path}: {got}");
    assert_eq!(got["path"], "path", "{path}");
    assert!(
        !got["hint"].as_str().unwrap().is_empty(),
        "{path}: a fix hint"
    );
    let mut s = studio(root);
    s.last_error_banner = None;
    let shown = studio_open(&mut s, path);
    assert_eq!(shown, None, "{path}: Studio loads no copy");
    let message = got["message"].as_str().unwrap().to_owned();
    assert_eq!(
        s.last_error_banner.as_deref(),
        Some(message.as_str()),
        "{path}: Studio's banner says what MCP says"
    );
    message
}

#[test]
fn a_script_studio_refuses_to_open_is_refused_in_its_words() {
    let (_p, root) = with_prefabs();
    let good = std::fs::read(root.join(GUIDE)).unwrap();

    // Not UTF-8 text.
    std::fs::write(root.join(GUIDE), NOT_TEXT).unwrap();
    let before = files(&root);
    let message = refused_alike(&root, GUIDE, "script_unloadable");
    assert_eq!(message, format!("{GUIDE} is not UTF-8 text"));
    assert_eq!(files(&root), before, "nothing written");

    // Over the script size cap, though it is text, attached to the map or not. Studio's project
    // open no longer holds an attached one whole: its Problems, like MCP's, say why it cannot be
    // used, and Play refuses it in the same words.
    let cap = usize::try_from(engine_script::scene_play::MAX_SCRIPT_BYTES).unwrap();
    for path in [GUIDE, OTHER] {
        std::fs::write(root.join(path), " ".repeat(cap + 1)).unwrap();
        let message = refused_alike(&root, path, "script_unloadable");
        assert!(message.contains(path), "{message}");
    }
    let mut c = open(&root, false);
    let mcp = mcp_problems(&mut c);
    let mut s = studio(&root);
    assert!(!mcp.is_empty());
    assert_eq!(studio_problems(&s), mcp);
    let play = s.start_play().unwrap_err().to_string();
    let reason = mcp[0]["diagnostic"]["title"].as_str().unwrap();
    assert!(play.ends_with(reason), "{play}");
    std::fs::remove_file(root.join(OTHER)).unwrap();
    std::fs::write(root.join(GUIDE), &good).unwrap();

    // Unreadable (Unix, and not as a user who reads anything).
    std::fs::write(root.join(GUIDE), &good).unwrap();
    if make_unreadable(&root.join(GUIDE)) {
        let message = refused_alike(&root, GUIDE, "script_unloadable");
        assert!(message.contains("Permission denied"), "{message}");
        restore_permissions(&root.join(GUIDE));
    }

    // Outside the project, through `..` or an absolute path.
    for path in ["../outside.pscript", "/etc/outside.pscript"] {
        let message = refused_alike(&root, path, "path_outside_project");
        assert!(
            message.starts_with("Project files stay inside the project: "),
            "{message}"
        );
    }
}

/// A script file that is a link is refused in both hosts: one out of the project as outside it,
/// in Studio's banner words, and one to a script inside it in export's words, since export reads
/// no links. Studio makes up no draft for either (it used to open a template for a link out).
#[cfg(unix)]
#[test]
fn a_linked_script_is_refused_alike() {
    let (_p, root) = with_prefabs();
    let elsewhere = tempfile::tempdir().unwrap();
    let outside = elsewhere.path().join("outside.pscript");
    std::fs::write(&outside, OTHER_TEXT).unwrap();
    std::os::unix::fs::symlink(&outside, root.join("behaviors/out.pscript")).unwrap();
    std::os::unix::fs::symlink(root.join(GUIDE), root.join("behaviors/in.pscript")).unwrap();
    let out = refused_alike(&root, "behaviors/out.pscript", "path_outside_project");
    assert!(
        out.contains("is a link to a file outside the project"),
        "{out}"
    );
    let inside = refused_alike(&root, "behaviors/in.pscript", "script_unloadable");
    assert!(inside.contains("may not contain symlinks"), "{inside}");
    // A script under a folder that is a link inside the project: the project scan skips the
    // link, and export reads no path through one, so neither host holds or shows it.
    std::os::unix::fs::symlink(root.join("behaviors"), root.join("linked")).unwrap();
    let under = refused_alike(&root, "linked/guide.pscript", "script_unloadable");
    assert!(under.contains("may not contain symlinks"), "{under}");
}

/// A path that names no file, or a file that is not a script, is refused with a stable code.
/// (Studio's Files open makes an unsaved template draft for a `.pscript` path with no file,
/// which is "create a script"; MCP holds no drafts, and creating is `project_file_edit`.)
#[test]
fn a_missing_file_or_a_non_script_is_refused() {
    let (_p, root) = with_prefabs();
    let before = files(&root);
    let mut c = open(&root, false);
    let missing = read(&mut c, "behaviors/nowhere.pscript", false);
    assert_eq!(missing["code"], "script_missing", "{missing}");
    assert!(
        missing["hint"]
            .as_str()
            .unwrap()
            .contains("project_file_edit")
    );
    let map = read(&mut c, MAIN, false);
    assert_eq!(map["code"], "not_a_script", "{map}");
    let bad = c.call("script_read", json!({}), false);
    assert_eq!(bad["code"], "invalid_arguments", "{bad}");
    assert_eq!(files(&root), before, "nothing written");
}

/// `script_read` is a read tool: a read-only session lists it and `docs_search` finds it.
#[test]
fn script_read_is_discoverable_read_only() {
    let (_p, root) = with_prefabs();
    let mut c = open(&root, false);
    let tools = c.rpc("tools/list", json!({}));
    let tool = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "script_read")
        .cloned()
        .expect("listed");
    assert_eq!(tool["annotations"]["readOnlyHint"], true, "{tool}");
    assert_eq!(tool["inputSchema"]["required"], json!(["path"]));
    let docs = c.call("docs_search", json!({"query": "script"}), true);
    assert!(
        docs["matches"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["tool"] == "script_read"),
        "{docs}"
    );
}

/// A behavior may name a file that is not a `.pscript`; validation, Play and export read it, and
/// Studio holds and opens it from the Inspector. MCP reads it while the open map attaches it, and
/// refuses the same file as not a script once nothing does.
#[test]
fn a_behavior_file_without_the_script_extension_reads_while_attached() {
    let (_p, root) = with_prefabs();
    const PLAIN: &str = "behaviors/guide.ps";
    let text = std::fs::read_to_string(root.join(GUIDE)).unwrap();
    std::fs::write(root.join(PLAIN), &text).unwrap();
    let map = std::fs::read_to_string(root.join(MAIN)).unwrap();
    std::fs::write(root.join(MAIN), map.replace(GUIDE, PLAIN)).unwrap();
    let mut c = open(&root, false);
    assert_eq!(read(&mut c, PLAIN, true)["text"], text.as_str());
    let mut s = studio(&root);
    assert_eq!(studio_open(&mut s, PLAIN), Some((text.clone(), false)));
    std::fs::write(root.join(MAIN), map).unwrap();
    let mut c = open(&root, false);
    assert_eq!(read(&mut c, PLAIN, false)["code"], "not_a_script");
}

/// Studio and MCP refuse to create or rename a script to a name export cannot read (`%`, `#`,
/// `?`), which their open would then refuse; nothing is written.
#[test]
fn a_script_name_export_cannot_read_is_refused_when_created_or_renamed() {
    let (_p, root) = with_prefabs();
    let before = files(&root);
    let mut c = open(&root, true);
    let mut s = studio(&root);
    for name in ["50% done", "take#2", "why?"] {
        let args = json!({"op":"create","path":name,"expected_revision":"0","dry_run":false});
        let got = c.call("project_file_edit", args, false);
        assert_eq!(got["code"], "file_operation_refused", "{name}: {got}");
        let studio_err = s.create_project_script(name).unwrap_err().to_string();
        assert!(
            studio_err.contains("export cannot read"),
            "{name}: {studio_err}"
        );
        let args = json!({"op":"rename","path":GUIDE,"new_name":name,"expected_revision":"0","dry_run":false});
        let got = c.call("project_file_edit", args, false);
        assert_eq!(got["code"], "file_operation_refused", "{name}: {got}");
        assert!(s.rename_project_file(GUIDE, name).is_err(), "{name}");
    }
    drop((s, c));
    assert_eq!(files(&root), before, "nothing written");
}
