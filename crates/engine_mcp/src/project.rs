//! Cold-start project tools share the editor's project draft and become an ordinary scene session after publish.
use crate::{
    Permissions,
    progress::ArchiveSession,
    schema::{self, Access, Tool},
    session::{Session, ToolResult, arguments, failure},
};
use engine_scene::{
    ComponentRegistry,
    project::{self, EmptyProject, ProjectDraft, ProjectHistory},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub(crate) struct Host {
    state: Workspace,
    permissions: Permissions,
    actor: String,
    tools: Vec<Tool>,
}
enum Workspace {
    Cold {
        root: PathBuf,
        registry: ComponentRegistry,
        draft: ProjectDraft,
    },
    Scene(Box<Session>),
}
impl Host {
    pub fn open(
        root: &Path,
        scene: Option<&Path>,
        archive: Option<&Path>,
        permissions: Permissions,
        registry: ComponentRegistry,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // A newer Patina's project is refused plainly, with or without --scene.
        project::refuse_newer_project(root)?;
        let relative = match scene {
            Some(s) => Some(s.to_owned()),
            None => project::manifest_scene(root)?,
        };
        let state = if let Some(scene) = relative {
            let mut s = Session::open(root, &scene, permissions, registry)?;
            s.archive = archive.map(|p| ArchiveSession::open(root, p)).transpose()?;
            Workspace::Scene(Box::new(s))
        } else {
            if archive.is_some() {
                return Err("Open a saved project before selecting an archive.".into());
            }
            project::check_destination(root)?;
            Workspace::Cold {
                root: root.to_owned(),
                registry,
                draft: ProjectDraft::default(),
            }
        };
        let tools = match &state {
            Workspace::Cold { .. } => cold_tools(),
            Workspace::Scene(s) => scene_tools(s.archive.is_some()),
        };
        Ok(Self {
            state,
            permissions,
            actor: "batch".into(),
            tools,
        })
    }
    pub fn writable(&self) -> bool {
        self.permissions.write
    }
    pub fn executable(&self) -> bool {
        match &self.state {
            Workspace::Cold { .. } => false,
            Workspace::Scene(s) => s.executable(),
        }
    }
    pub fn set_actor(&mut self, name: &str) {
        self.actor = name.chars().take(100).collect();
        if let Workspace::Scene(s) = &mut self.state {
            s.set_actor(&self.actor);
        }
    }
    pub fn is_cold(&self) -> bool {
        matches!(self.state, Workspace::Cold { .. })
    }
    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }
    pub fn call(&mut self, name: &str, access: Access, args: Value) -> ToolResult {
        let (root, registry, draft) = match &mut self.state {
            Workspace::Cold {
                root,
                registry,
                draft,
            } => (root, registry, draft),
            Workspace::Scene(s) => return s.call(name, access, args),
        };
        let fail = |e: String| {
            failure(
                "project_error",
                e,
                "project",
                "Read project_info and choose an empty project directory.",
            )
        };
        let denied = || {
            failure(
                "permission_denied",
                "Project creation requires --write.",
                "project",
                "Preview with dry_run or start a writable session.",
            )
        };
        match name {
            "project_info" => {
                let _: Empty = arguments(args)?;
                Ok(draft.inspect())
            }
            "docs_search" => {
                let Search { query } = arguments(args)?;
                let query = query.to_lowercase();
                let hits = cold_tools()
                    .into_iter()
                    .filter(|t| {
                        t.name.contains(&query) || t.description.to_lowercase().contains(&query)
                    })
                    .map(|t| json!({"tool":t.name,"description":t.description}))
                    .collect::<Vec<_>>();
                Ok(json!({"hits":hits}))
            }
            "project_create" => {
                let Create {
                    expected_revision,
                    project,
                    dry_run,
                } = arguments(args)?;
                if !dry_run && !self.permissions.write {
                    return Err(denied());
                }
                project::check_destination(root).map_err(|e| fail(e.to_string()))?;
                draft
                    .create(revision(&expected_revision)?, project, dry_run, &self.actor)
                    .map_err(fail)
            }
            "project_history" => {
                if !self.permissions.write {
                    return Err(denied());
                }
                let History {
                    expected_revision,
                    operation,
                } = arguments(args)?;
                let rev = revision(&expected_revision)?;
                if let Operation::Persist = operation {
                    draft.persist(rev, root).map_err(fail)?;
                    let mut s = Session::open(
                        root,
                        Path::new(project::FIRST_SCENE),
                        self.permissions,
                        registry.clone(),
                    )
                    .map_err(|e| fail(format!("Project files were saved; reopen the project to acquire a scene session: {e}")))?;
                    s.set_actor(&self.actor);
                    let receipt = draft.inspect();
                    self.state = Workspace::Scene(Box::new(s));
                    self.tools = scene_tools(false);
                    Ok(json!({"scene":project::FIRST_SCENE,"revision":"0","creation":receipt}))
                } else {
                    draft
                        .history(
                            rev,
                            match operation {
                                Operation::Undo => ProjectHistory::Undo,
                                Operation::Redo => ProjectHistory::Redo,
                                Operation::Persist => unreachable!(),
                            },
                            &self.actor,
                        )
                        .map_err(fail)
                }
            }
            _ => Err(fail(
                "Create and persist the first project before editing its scene.".into(),
            )),
        }
    }
}
fn revision(s: &str) -> Result<u64, Value> {
    s.parse::<u64>()
        .ok()
        .filter(|n| n.to_string() == s)
        .ok_or_else(|| {
            failure(
                "invalid_revision",
                "Expected a canonical decimal revision.",
                "expected_revision",
                "Read project_info.",
            )
        })
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Search {
    query: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    expected_revision: String,
    project: EmptyProject,
    dry_run: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    expected_revision: String,
    operation: Operation,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Undo,
    Redo,
    Persist,
}
fn scene_tools(archive: bool) -> Vec<Tool> {
    let mut tools = schema::tools();
    if archive {
        tools.extend(crate::progress::tools());
    }
    tools
}
fn cold_tools() -> Vec<Tool> {
    let rev = json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"});
    let object = |props: Value, required: &[&str]| json!({"type":"object","properties":props,"required":required,"additionalProperties":false});
    vec![
        Tool {
            name: "project_info",
            description: "Read the staged blank project, creation revision and command history.",
            access: Access::Read,
            input: object(json!({}), &[]),
        },
        Tool {
            name: "project_create",
            description: "Preview or stage a new empty 2D project in the owner-selected directory.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({"expected_revision":rev,"project":EmptyProject::schema(),"dry_run":{"type":"boolean"}}),
                &["expected_revision", "project", "dry_run"],
            ),
        },
        Tool {
            name: "project_history",
            description: "Undo or redo the staged project creation, or persist it and open its initial scene.",
            access: Access::Write,
            input: object(
                json!({"expected_revision":rev,"operation":{"enum":["undo","redo","persist"]}}),
                &["expected_revision", "operation"],
            ),
        },
        Tool {
            name: "docs_search",
            description: "Search cold-start project tools by name or description.",
            access: Access::Read,
            input: object(json!({"query":{"type":"string"}}), &["query"]),
        },
    ]
}
