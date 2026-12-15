use crate::{
    schema::{Access, Tool},
    session::{ToolResult, arguments, conflict, decimal, failure},
};
use engine_scene::{
    drafts::{MaterialDraft, MaterialDrafts},
    material::{definition_schema, project::MaterialEdit},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PathArgs {
    path: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Version {
    path: String,
    expected_revision: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    path: String,
    expected_revision: String,
    dry_run: bool,
    edit: MaterialEdit,
}

/// This session's material drafts: the same draft store Studio's Material Editor uses.
#[derive(Default)]
pub struct Materials(MaterialDrafts);
fn issue(path: &str, message: impl ToString) -> Value {
    failure(
        "material_error",
        message,
        path,
        "Check the material schema, project-relative asset paths, WGSL hook and current file contents.",
    )
}
impl Materials {
    /// The drafts themselves, for a lending program to swap its own in ([`crate::embed`]).
    pub(crate) fn drafts_mut(&mut self) -> &mut MaterialDrafts {
        &mut self.0
    }
    fn open(&mut self, root: &Path, path: &str) -> Result<&mut MaterialDraft, Value> {
        self.0.open(root, path).map_err(|e| issue(path, e))
    }
    /// Every material this session has edited and not saved, with its content.
    pub fn unsaved(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        self.0.read_unsaved()
    }
    pub fn call(&mut self, root: &Path, name: &str, args: Value, writable: bool) -> ToolResult {
        match name {
            "material_list" => {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Empty {}
                let _: Empty = arguments(args)?;
                Ok(
                    json!({"assets":engine_scene::material::project::discover(root).map_err(|e|issue("project",e))?}),
                )
            }
            "material_read" => {
                let a: PathArgs = arguments(args)?;
                let doc = self.open(root, &a.path)?.document();
                let mut v = doc.inspect();
                match doc.source() {
                    Ok(source) => v["shader_source"] = json!(source),
                    Err(reason) => v["shader_error"] = json!(reason),
                }
                v["schema"] = definition_schema();
                Ok(v)
            }
            "material_edit" => {
                let a: Edit = arguments(args)?;
                if !a.dry_run && !writable {
                    return Err(failure(
                        "permission_denied",
                        "Read-only session",
                        "material",
                        "Launch with --write to commit material edits.",
                    ));
                }
                let d = self.open(root, &a.path)?;
                let revision = decimal(&a.expected_revision, "expected_revision")?;
                if revision != d.document().revision() {
                    return Err(conflict(revision, d.document().revision()));
                }
                // Only Studio's Material Editor holds unapplied text: an applied edit drops it.
                if !a.dry_run && d.edited() {
                    return Err(crate::session::unapplied_in_studio(
                        &a.path,
                        "Material Editor",
                    ));
                }
                let changes = d
                    .edit_at(revision, a.edit, a.dry_run)
                    .map_err(|e| issue(&a.path, e))?;
                let mut v = d.document().inspect();
                v["changes"] = changes;
                v["dry_run"] = json!(a.dry_run);
                Ok(v)
            }
            "material_undo" | "material_redo" | "material_persist" => {
                let a: Version = arguments(args)?;
                let doc = self.open(root, &a.path)?;
                let revision = decimal(&a.expected_revision, "expected_revision")?;
                if revision != doc.document().revision() {
                    return Err(conflict(revision, doc.document().revision()));
                }
                if name != "material_persist" && doc.edited() {
                    return Err(crate::session::unapplied_in_studio(
                        &a.path,
                        "Material Editor",
                    ));
                }
                if name == "material_persist" {
                    doc.persist(revision)
                } else {
                    doc.history_at(revision, name == "material_redo")
                }
                .map_err(|e| issue(&a.path, e))?;
                Ok(doc.document().inspect())
            }
            _ => Err(issue("name", "unknown material operation")),
        }
    }
}
pub fn tools() -> Vec<Tool> {
    let path = json!({"type":"string","description":"Project-relative .material.json filename."});
    let rev = json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"});
    let expected = json!({"type":"object","properties":{"path":path,"expected_revision":rev},"required":["path","expected_revision"],"additionalProperties":false});
    vec![
        Tool {
            name: "material_list",
            description: "List material assets at the project root and under Materials/ and Assets/.",
            access: Access::Read,
            input: json!({"type":"object","properties":{},"additionalProperties":false}),
        },
        Tool {
            name: "material_read",
            description: "Read a 2D material, its shader source, definition schema, revision and undo counts. An unused filename opens empty.",
            access: Access::Read,
            input: json!({"type":"object","properties":{"path":path},"required":["path"],"additionalProperties":false}),
        },
        Tool {
            name: "material_edit",
            description: "Create or replace a 2D material after validating its WGSL hooks for WebGPU and WebGL2. Dry-run returns the before/after.",
            access: Access::PreviewOrWrite,
            input: json!({"type":"object","properties":{"path":path,"expected_revision":rev,"dry_run":{"type":"boolean"},"edit":{"type":"object","properties":{"op":{"const":"material.replace"},"definition":definition_schema()},"required":["op","definition"],"additionalProperties":false}},"required":["path","expected_revision","dry_run","edit"],"additionalProperties":false}),
        },
        Tool {
            name: "material_undo",
            description: "Undo a material asset edit.",
            access: Access::Write,
            input: expected.clone(),
        },
        Tool {
            name: "material_redo",
            description: "Redo a material asset edit.",
            access: Access::Write,
            input: expected.clone(),
        },
        Tool {
            name: "unsaved_drafts",
            description: "This session's unsaved material and sprite-source drafts (path, revision, text or import settings), as Studio's unsaved-changes prompt reads them.",
            access: Access::Read,
            input: json!({"type":"object","properties":{},"additionalProperties":false}),
        },
        Tool {
            name: "material_persist",
            description: "Atomically save the current material definition with an external-change check.",
            access: Access::Write,
            input: expected,
        },
    ]
}
