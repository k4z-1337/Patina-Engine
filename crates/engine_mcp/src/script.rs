//! Script drafts over MCP: `script_read`'s `draft` and `script_edit`, on the same draft store
//! and edit path as Studio's Script view ([`engine_script::drafts`]).
use crate::{
    schema::{Access, Tool},
    session::{arguments, decimal, failure},
};
use engine_script::drafts::{ScriptDocument, ScriptDraftError, ScriptDrafts, ScriptOp, Snippet};
use engine_script::{BehaviorRegistry, Span};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// This session's script drafts: the store Studio's Script view holds, opened by
/// `script_read` and changed only by `script_edit` and Files actions. Headless MCP writes no
/// crash-recovery copies (a save refused because the file changed is the one exception, as in
/// Studio); its drafts live as long as the session.
pub struct Scripts(ScriptDrafts);

impl Scripts {
    /// No drafts, compiling against the project's behavior registry: its `patina.project.json`
    /// manifest's, as Studio loads it, or the built-in one.
    pub fn open(root: &Path) -> Self {
        let registry = engine_scene::project_files::read_project_manifest(root)
            .and_then(|text| BehaviorRegistry::from_project_manifest_json(&text).ok())
            .map_or_else(engine_script::scene_play::script_registry, |(reg, _)| reg);
        Self(ScriptDrafts::new(registry))
    }

    pub(crate) fn drafts(&self) -> &ScriptDrafts {
        &self.0
    }

    pub(crate) fn drafts_mut(&mut self) -> &mut ScriptDrafts {
        &mut self.0
    }

    /// Every script with unsaved edits, as Studio's unsaved-changes prompt counts it.
    pub fn unsaved(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        self.0.read_unsaved()
    }
}

/// A shared-store refusal as MCP's structured error.
pub(crate) fn refusal(e: ScriptDraftError) -> Value {
    let mut v = failure(e.code, e.message, e.field, e.hint);
    if let Some(expected) = e.expected {
        v["expected"] = json!(expected);
    }
    if let Some(actual) = e.actual {
        v["actual"] = json!(actual);
    }
    v
}

/// A count as a decimal string, as every MCP count that may grow is sent.
fn count(n: usize) -> Result<String, Value> {
    u64::try_from(n).map(|n| n.to_string()).map_err(|_| {
        failure(
            "script_unloadable",
            "A count does not fit 64 bits.",
            "path",
            "Choose a smaller script.",
        )
    })
}

/// The held draft as `script_read` and `script_edit` return it. `file` is the text of the
/// script's file now, when it can be read: `text` is the draft's only when it differs.
pub(crate) fn draft_json(doc: &ScriptDocument, file: Option<&str>) -> Result<Value, Value> {
    Ok(json!({
        "revision": doc.draft_rev.to_string(),
        "saved": !doc.is_dirty(),
        "new_file": doc.saved_rev.is_none(),
        "bytes": count(doc.source.len())?,
        "sha256": engine_core::digest::sha256_hex(doc.source.as_bytes()),
        "text": (file != Some(doc.source.as_str())).then_some(&doc.source),
        "undo": count(doc.undo_len())?,
        "redo": count(doc.redo_len())?,
        "diagnostics": doc.compile.diagnostics,
        "cards": doc.cards,
        "cards_stale": doc.cards_stale,
    }))
}

/// The triggers held script `doc` can handle, as Studio's "Add event trigger" menu lists them,
/// by ID: whether the script handles each already, its alias, label, help and parameters.
pub(crate) fn triggers_json(scripts: &ScriptDrafts, doc: &ScriptDocument) -> Value {
    let registry = &scripts.behavior_registry;
    let mut triggers: Vec<_> = registry.triggers().collect();
    triggers.sort_by(|a, b| a.id.cmp(&b.id));
    triggers
        .into_iter()
        .map(|t| {
            let handled = doc.cards.iter().any(|g| {
                registry
                    .resolve_trigger(&g.trigger)
                    .is_some_and(|r| r.id == t.id)
            });
            json!({
                "id": t.id,
                "alias": t.alias,
                "label": t.label,
                "help": t.help,
                "params": t.params.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(),
                "handled": handled,
            })
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Op {
    Text,
    CardSay,
    CardBool,
    CardAppend,
    QuickFix,
    AddEvent,
    Snippet,
    Undo,
    Redo,
    Reload,
    Save,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    path: String,
    expected_revision: String,
    dry_run: bool,
    op: Op,
    text: Option<String>,
    start: Option<u32>,
    end: Option<u32>,
    value: Option<bool>,
}

fn missing(field: &'static str, op: &str) -> Value {
    failure(
        "invalid_arguments",
        format!("`{op}` needs `{field}`."),
        field,
        "Read the tool's input schema in docs_search(\"script_edit\").",
    )
}

/// The span `start..end` as an op names it: bytes only ([`ScriptOp`]).
fn span(a: &Edit, op: &str) -> Result<Span, Value> {
    let start = a.start.ok_or_else(|| missing("start", op))?;
    let end = a.end.ok_or_else(|| missing("end", op))?;
    Ok(Span {
        start,
        end,
        ..Span::default()
    })
}

/// What `script_edit` returns, and its audit-log line when it changed something.
pub(crate) struct Edited {
    pub(crate) result: Value,
    pub(crate) label: Option<String>,
}

/// `script_edit`: one op on held script `path`, through the shared edit path. `reload` reads
/// the file with `open`, as `script_read` does.
pub(crate) fn edit(
    scripts: &mut Scripts,
    root: &Path,
    args: Value,
    writable: bool,
    open: &dyn Fn(&str) -> Result<String, Value>,
) -> Result<Edited, Value> {
    let a: Edit = arguments(args)?;
    if !a.dry_run && !writable {
        return Err(failure(
            "permission_denied",
            "Read-only session",
            "script",
            "Launch with --write to commit script edits.",
        ));
    }
    let rel = a.path.replace('\\', "/");
    let expected = Some(decimal(&a.expected_revision, "expected_revision")?);
    let file = || open(&rel).ok();
    let (mut result, changed) = match a.op {
        Op::Save => {
            let saved = scripts
                .0
                .save(root, &rel, expected, a.dry_run)
                .map_err(refusal)?;
            let doc = &scripts.0.documents[&rel];
            let mut v = draft_json(doc, file().as_deref())?;
            v["saved_as"] = json!(saved.as_str());
            (v, saved == engine_script::drafts::SaveOutcome::Written)
        }
        Op::Reload => {
            // A draft not held, or a stale revision, is refused before the file is read.
            scripts.0.checked(&rel, expected).map_err(refusal)?;
            let text = open(&rel)?;
            let applied = scripts
                .0
                .reload(&rel, expected, text.clone(), a.dry_run)
                .map_err(refusal)?;
            (draft_json(&applied.document, Some(&text))?, applied.changed)
        }
        _ => {
            let name = match a.op {
                Op::Text => "text",
                Op::CardSay => "card_say",
                Op::CardBool => "card_bool",
                Op::CardAppend => "card_append",
                Op::QuickFix => "quick_fix",
                Op::AddEvent => "add_event",
                Op::Snippet => "snippet",
                Op::Undo => "undo",
                _ => "redo",
            };
            let op = match a.op {
                Op::Text => ScriptOp::Text {
                    span: match (a.start, a.end) {
                        (None, None) => None,
                        _ => Some((
                            a.start.ok_or_else(|| missing("start", name))?,
                            a.end.ok_or_else(|| missing("end", name))?,
                        )),
                    },
                    text: a.text.clone().ok_or_else(|| missing("text", name))?,
                },
                Op::CardSay => ScriptOp::CardSay {
                    span: span(&a, name)?,
                    text: a.text.clone().ok_or_else(|| missing("text", name))?,
                },
                Op::CardBool => ScriptOp::CardBool {
                    span: span(&a, name)?,
                    value: a.value.ok_or_else(|| missing("value", name))?,
                },
                Op::CardAppend => ScriptOp::CardAppend {
                    handler: span(&a, name)?,
                    text: a.text.clone().ok_or_else(|| missing("text", name))?,
                },
                Op::QuickFix => ScriptOp::QuickFix {
                    span: span(&a, name)?,
                },
                Op::AddEvent => ScriptOp::AddEvent {
                    trigger: a.text.clone().ok_or_else(|| missing("text", name))?,
                },
                Op::Snippet => {
                    let named = a.text.clone().ok_or_else(|| missing("text", name))?;
                    ScriptOp::Snippet(Snippet::named(&named).ok_or_else(|| {
                        let mut v = failure(
                            "script_snippet_unknown",
                            format!("No snippet `{named}`."),
                            "text",
                            "Name a snippet: say, if_else or after_ticks.",
                        );
                        v["expected"] = json!(Snippet::ALL.map(Snippet::name).join(", "));
                        v["actual"] = json!(named);
                        v
                    })?)
                }
                Op::Undo => ScriptOp::Undo,
                _ => ScriptOp::Redo,
            };
            let applied = scripts
                .0
                .apply(&rel, expected, op, a.dry_run)
                .map_err(refusal)?;
            (
                draft_json(&applied.document, file().as_deref())?,
                applied.changed,
            )
        }
    };
    result["path"] = json!(rel);
    result["dry_run"] = json!(a.dry_run);
    result["changed"] = json!(changed);
    let label = (changed && !a.dry_run).then(|| {
        format!(
            "{rel} · script revision {}",
            result["revision"].as_str().unwrap_or("")
        )
    });
    Ok(Edited { result, label })
}

pub fn tools() -> Vec<Tool> {
    let n = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    vec![Tool {
        name: "script_edit",
        description: "Edit, undo, save or reload a script read with script_read, as Studio's Script view does.",
        access: Access::PreviewOrWrite,
        input: json!({"type":"object","properties":{
            "path":{"type":"string"},
            "expected_revision":{"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"},
            "dry_run":{"type":"boolean"},
            "op":{"enum":["text","card_say","card_bool","card_append","quick_fix","add_event","snippet","undo","redo","reload","save"]},
            "text":{"type":"string"},
            "start":n,
            "end":n,
            "value":{"type":"boolean"}},
            "required":["path","expected_revision","dry_run","op"],"additionalProperties":false}),
    }]
}

#[test]
fn menu_answer_pair_in_the_manual_and_script_drafts() {
    use engine_scene::{ComponentRegistry, SceneDocument};
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let map = Path::new("menu.scene.json");
    let path = "reader.pscript";
    std::fs::write(
        root.join(map),
        SceneDocument::new_template("Menu", 16)
            .to_json_pretty()
            .unwrap(),
    )
    .unwrap();
    std::fs::write(root.join(path), "object Reader\nend\n").unwrap();
    let mut host = crate::project::Host::open(
        root,
        Some(map),
        None,
        crate::Permissions {
            write: true,
            execute: false,
        },
        ComponentRegistry::with_engine_defaults(),
    )
    .unwrap();
    let mut call = |name: &str, args: Value| {
        let access = host.tools().iter().find(|t| t.name == name).unwrap().access;
        host.call(name, access, args).unwrap()
    };
    let docs = call("docs_search", json!({"query":"menu_answer"}));
    for (name, ty) in [("has_menu_answer", "Bool"), ("menu_answer", "Text")] {
        let signature = format!("patina.{name}(page: Text, key: Text) -> {ty}");
        assert!(
            docs["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["signature"] == signature)
        );
    }
    let read = json!({"path":path});
    let original = call("script_read", read.clone());
    let source = include_str!("../../../testdata/accessibility/menu_answers.pscript");
    let edit = |text: &str, dry_run: bool| {
        json!({"op":"text","dry_run":dry_run,"path":path,
        "expected_revision":original["draft"]["revision"],"text":text})
    };
    let bad = call(
        "script_edit",
        edit(&source.replace("key: \"name\"", "key: 1"), true),
    );
    assert_eq!(bad["diagnostics"][0]["code"], "PS0104", "{bad}");
    let preview = call("script_edit", edit(source, true));
    assert_eq!(preview["diagnostics"], json!([]));
    assert_eq!(
        call("script_read", read.clone())["draft"],
        original["draft"]
    );
    let wrote = call("script_edit", edit(source, false));
    assert_eq!(wrote["text"], source);
    assert_eq!(wrote["diagnostics"], json!([]));
    assert_eq!(call("script_read", read.clone())["draft"]["text"], source);
    let undone = call(
        "script_edit",
        json!({"path":path,"op":"undo","dry_run":false,"expected_revision":wrote["revision"]}),
    );
    assert_eq!(undone["sha256"], original["draft"]["sha256"]);
    assert_eq!(
        call("script_read", read)["draft"]["sha256"],
        original["draft"]["sha256"]
    );
}

/// A script of junk reports its first problems and one `PS0003` count of the rest over MCP, in
/// `script_read` and `script_edit` alike. A 256 KiB file of junk used to return one diagnostic
/// per character, about 32 MiB of text in one reply.
#[test]
fn a_junk_script_reports_a_capped_list_of_problems() {
    use engine_scene::{ComponentRegistry, SceneDocument};
    let project = tempfile::tempdir().unwrap();
    let root = project.path();
    let map = Path::new("menu.scene.json");
    let path = "junk.pscript";
    std::fs::write(
        root.join(map),
        SceneDocument::new_template("Menu", 16)
            .to_json_pretty()
            .unwrap(),
    )
    .unwrap();
    let junk = "$".repeat(64 * 1024);
    std::fs::write(root.join(path), &junk).unwrap();
    let mut host = crate::project::Host::open(
        root,
        Some(map),
        None,
        crate::Permissions {
            write: true,
            execute: false,
        },
        ComponentRegistry::with_engine_defaults(),
    )
    .unwrap();
    let mut call = |name: &str, args: Value| {
        let access = host.tools().iter().find(|t| t.name == name).unwrap().access;
        host.call(name, access, args).unwrap()
    };
    let limit = usize::try_from(engine_script::MAX_REPORTED_DIAGNOSTICS).unwrap();
    let capped = |diags: &Value| {
        let diags = diags.as_array().unwrap();
        assert_eq!(diags.len(), limit + 1);
        let last = &diags[limit];
        assert_eq!(last["code"], "PS0003", "{last}");
        last["title"].as_str().unwrap().to_owned()
    };
    let read = call("script_read", json!({"path":path}));
    assert_eq!(
        capped(&read["draft"]["diagnostics"]),
        format!("{} more problems not listed", 64 * 1024 + 1 - limit)
    );
    let edit = call(
        "script_edit",
        json!({"op":"text","dry_run":true,"path":path,
        "expected_revision":read["draft"]["revision"],"text":format!("{junk}$")}),
    );
    assert_eq!(
        capped(&edit["diagnostics"]),
        format!("{} more problems not listed", 64 * 1024 + 2 - limit)
    );
}
