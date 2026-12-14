use crate::{
    schema::{Access, Tool},
    session::{ToolResult, arguments, conflict, decimal, failure},
};
use engine_save::{MAX_SAVE_BYTES, SaveArchive};
use engine_scene::{
    ComponentRegistry, PrefabRegistry, UndoStack,
    save_edit::{ArchiveEdit, ArchiveTransaction},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    fs::File,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::Arc,
};

fn checked_path(root: &Path, relative: &Path) -> Result<PathBuf, String> {
    if relative.is_absolute()
        || relative
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        || relative.extension() != Some("sav".as_ref())
    {
        return Err("expected a project-relative .sav filename".into());
    }
    let resolved = root
        .join(relative)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !resolved.starts_with(root) {
        return Err("archive is outside the project".into());
    }
    Ok(resolved)
}
fn read(path: &Path) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take(MAX_SAVE_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_SAVE_BYTES {
        return Err("archive exceeds size limit".into());
    }
    Ok(bytes)
}
fn error(message: impl ToString) -> Value {
    failure(
        "archive_error",
        message,
        "save_archive",
        "Inspect the open archive and the candidate's game and schema version.",
    )
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Expected {
    expected_revision: String,
}
#[derive(Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
enum Edit {
    #[serde(rename = "save.label.set")]
    Label { value: String },
    #[serde(rename = "save.import")]
    Import { file: PathBuf },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    expected_revision: String,
    label: String,
    dry_run: bool,
    edits: Vec<Edit>,
}

pub struct ArchiveSession {
    root: PathBuf,
    relative: PathBuf,
    path: PathBuf,
    baseline: Vec<u8>,
    doc: Arc<SaveArchive>,
    history: UndoStack<Arc<SaveArchive>>,
    actions: VecDeque<Value>,
}
impl ArchiveSession {
    /// Whether the archive has edits not yet saved.
    pub fn is_dirty(&self) -> bool {
        self.history.is_dirty()
    }
    pub fn open(root: &Path, relative: &Path) -> Result<Self, String> {
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        let path = checked_path(&root, relative)?;
        let baseline = read(&path)?;
        let doc = Arc::new(SaveArchive::decode(&baseline).map_err(|e| e.to_string())?);
        Ok(Self {
            root,
            relative: relative.into(),
            path,
            baseline,
            doc,
            history: UndoStack::new(),
            actions: Default::default(),
        })
    }
    fn require(&self, r: &str) -> Result<(), Value> {
        let expected = decimal(r, "expected_revision")?;
        if expected != self.history.revision() {
            return Err(conflict(expected, self.history.revision()));
        }
        Ok(())
    }
    pub fn call(
        &mut self,
        name: &str,
        args: Value,
        writable: bool,
        actor: &str,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> ToolResult {
        let label = match name {
            "save_archive_read" => {
                let _: Empty = arguments(args)?;
                return Ok(
                    json!({"revision":self.history.revision().to_string(),"dirty":self.history.is_dirty(),"archive":self.doc.summary().map_err(error)?,"actions":self.actions}),
                );
            }
            "save_archive_edit" => {
                let a: Batch = arguments(args)?;
                self.require(&a.expected_revision)?;
                if !a.dry_run && !writable {
                    return Err(failure(
                        "permission_denied",
                        "Read-only session",
                        "session",
                        "Launch with --write to commit edits.",
                    ));
                }
                if a.edits.is_empty() || a.edits.len() > 32 {
                    return Err(error("use 1..32 edits"));
                }
                let mut allocated = 0_u64;
                let mut edits = Vec::new();
                for edit in a.edits {
                    edits.push(match edit {
                        Edit::Label { value } => ArchiveEdit::SetLabel { value },
                        Edit::Import { file } => {
                            let bytes = read(&checked_path(&self.root, &file).map_err(error)?)
                                .map_err(error)?;
                            allocated += u64::try_from(bytes.len()).expect("bounded file");
                            if allocated > MAX_SAVE_BYTES {
                                return Err(error("import batch exceeds size limit"));
                            }
                            ArchiveEdit::Import { bytes }
                        }
                    });
                }
                let cmd = ArchiveTransaction::prepare(&self.doc, a.label.clone(), edits)
                    .map_err(error)?;
                if a.dry_run {
                    return Ok(
                        json!({"revision":self.history.revision().to_string(),"archive":cmd.planned().summary().map_err(error)?}),
                    );
                }
                self.history
                    .execute(&mut self.doc, registry, prefabs, cmd)
                    .map_err(error)?;
                a.label
            }
            "save_archive_undo" | "save_archive_redo" => {
                let a: Expected = arguments(args)?;
                self.require(&a.expected_revision)?;
                let result = if name == "save_archive_undo" {
                    self.history.undo(&mut self.doc, registry, prefabs)
                } else {
                    self.history.redo(&mut self.doc, registry, prefabs)
                };
                result
                    .map_err(error)?
                    .ok_or_else(|| error("history is empty"))?
            }
            "save_archive_persist" => {
                let a: Expected = arguments(args)?;
                self.require(&a.expected_revision)?;
                if checked_path(&self.root, &self.relative).map_err(error)? != self.path
                    || read(&self.path).map_err(error)? != self.baseline
                {
                    return Err(failure(
                        "external_change",
                        "Archive changed on disk",
                        "save_archive",
                        "Reopen before saving.",
                    ));
                }
                let bytes = self.doc.encode().map_err(error)?;
                if bytes != self.baseline {
                    engine_scene::document::write_replacement(
                        &self.path.with_extension("sav.bak"),
                        |f| f.write_all(&self.baseline),
                    )
                    .map_err(error)?;
                    engine_scene::document::write_replacement(&self.path, |f| f.write_all(&bytes))
                        .map_err(error)?;
                    self.baseline = bytes;
                }
                self.history.mark_saved();
                "Save archive".into()
            }
            _ => return Err(error("unknown archive tool")),
        };
        if self.actions.len() == 128 {
            self.actions.pop_front();
        }
        self.actions.push_back(json!({"actor":actor,"tool":name,"label":label,"revision":self.history.revision().to_string()}));
        Ok(
            json!({"revision":self.history.revision().to_string(),"archive":self.doc.summary().map_err(error)?}),
        )
    }
}
pub fn tools() -> Vec<Tool> {
    let empty = json!({"type":"object","properties":{},"additionalProperties":false});
    let rev = json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"});
    let expected = json!({"type":"object","properties":{"expected_revision":rev},"required":["expected_revision"],"additionalProperties":false});
    let label = json!({"type":"object","properties":{"op":{"const":"save.label.set"},"value":{"type":"string","maxLength":256}},"required":["op","value"],"additionalProperties":false});
    let import = json!({"type":"object","properties":{"op":{"const":"save.import"},"file":{"type":"string","description":"A .sav file relative to the selected project."}},"required":["op","file"],"additionalProperties":false});
    vec![
        Tool {
            name: "save_archive_read",
            description: "Inspect the opened progress archive, integrity-checked metadata, snapshot digest and undo history.",
            access: Access::Read,
            input: empty,
        },
        Tool {
            name: "save_archive_edit",
            description: "Preview or atomically import a save snapshot and edit its label.",
            access: Access::PreviewOrWrite,
            input: json!({"type":"object","properties":{"expected_revision":rev,"dry_run":{"type":"boolean"},"label":{"type":"string"},"edits":{"type":"array","minItems":1,"maxItems":32,"items":{"oneOf":[label,import]}}},"additionalProperties":false,"required":["expected_revision","dry_run","label","edits"]}),
        },
        Tool {
            name: "save_archive_undo",
            description: "Undo a save archive transaction.",
            access: Access::Write,
            input: expected.clone(),
        },
        Tool {
            name: "save_archive_redo",
            description: "Redo a save archive transaction.",
            access: Access::Write,
            input: expected.clone(),
        },
        Tool {
            name: "save_archive_persist",
            description: "Atomically export the current progress to the owner-selected archive and keep the previous copy.",
            access: Access::Write,
            input: expected,
        },
    ]
}
