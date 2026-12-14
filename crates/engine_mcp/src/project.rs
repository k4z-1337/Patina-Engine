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
    /// The registry the host was started with, before a scene session adds the starter pack:
    /// what a session reopened after an upgrade starts from.
    registry: ComponentRegistry,
}
enum Workspace {
    Cold {
        root: PathBuf,
        registry: ComponentRegistry,
        draft: ProjectDraft,
    },
    /// An older project with no map to open yet (no manifest, or one naming no map): only its
    /// upgrade can run. Applying it opens the map the upgraded manifest names. A writable one
    /// holds the project's writer lock, as a writable scene session does.
    Upgrade {
        root: PathBuf,
        writer: Option<std::fs::File>,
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
            Some(s) => Ok(Some(s.to_owned())),
            None => project::manifest_scene(root),
        };
        let base = registry.clone();
        let state = if let Ok(Some(scene)) = &relative {
            let mut s = Session::open(root, scene, permissions, registry)?;
            s.archive = archive.map(|p| ArchiveSession::open(root, p)).transpose()?;
            Workspace::Scene(Box::new(s))
        } else if scene.is_none() && names_no_map(root) && crate::upgrade::offers_upgrade(root) {
            if archive.is_some() {
                return Err("Upgrade the project before selecting an archive.".into());
            }
            let writer = if permissions.write {
                Some(crate::session::take_writer_lock(root)?)
            } else {
                None
            };
            Workspace::Upgrade {
                root: root.to_owned(),
                writer,
            }
        } else {
            relative?;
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
            Workspace::Upgrade { .. } => upgrade_tools(),
            Workspace::Scene(s) => scene_tools(s.archive.is_some()),
        };
        Ok(Self {
            state,
            permissions,
            actor: "batch".into(),
            tools,
            registry: base,
        })
    }
    pub fn writable(&self) -> bool {
        self.permissions.write
    }
    pub fn executable(&self) -> bool {
        match &self.state {
            Workspace::Cold { .. } | Workspace::Upgrade { .. } => false,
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
        matches!(
            self.state,
            Workspace::Cold { .. } | Workspace::Upgrade { .. }
        )
    }
    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }
    pub fn call(&mut self, name: &str, access: Access, args: Value) -> ToolResult {
        if name == "project_upgrade" {
            return self.upgrade(args);
        }
        let (root, registry, draft) = match &mut self.state {
            Workspace::Cold {
                root,
                registry,
                draft,
            } => (root, registry, draft),
            Workspace::Upgrade { .. } => return upgrade_workspace_call(name, args),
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
impl Host {
    /// `project_upgrade` in any workspace. After an apply or restore, a scene session reopens
    /// its map from disk (its edits were saved first), and an upgrade-only workspace opens the
    /// map the upgraded manifest names.
    fn upgrade(&mut self, args: Value) -> ToolResult {
        let writable = self.permissions.write;
        let (root, unsaved) = match &self.state {
            Workspace::Scene(s) => (s.root().to_owned(), s.unsaved_summary()),
            Workspace::Upgrade { root, .. } => (root.clone(), None),
            Workspace::Cold { root, .. } => (root.clone(), None),
        };
        let actor = match &self.state {
            Workspace::Scene(s) => s.actor().to_owned(),
            _ => format!("stdio:{}", self.actor),
        };
        let (mut value, effect) = crate::upgrade::call(&root, args, writable, &actor, unsaved)?;
        if effect != crate::upgrade::Effect::FilesChanged {
            return Ok(value);
        }
        // The files changed on disk either way; a failure here carries what was done.
        let reopen_failed = |e: String, done: &Value, writable: bool| {
            let mut f = failure(
                "reopen_failed",
                format!(
                    "The project files changed, but the project could not be reopened: {e}{}",
                    if writable {
                        ""
                    } else {
                        " This session can no longer write."
                    }
                ),
                "project",
                "This session still shows the project as it was before. Read `result` for what changed, then restart the MCP server on the project.",
            );
            f["result"] = done.clone();
            f
        };
        let open = |scene: &Path| {
            Session::open(&root, scene, self.permissions, self.registry.clone()).map(|mut s| {
                s.set_actor(&self.actor);
                s
            })
        };
        let fresh = match &mut self.state {
            Workspace::Scene(s) => {
                let (relative, archive, held) = s.release_for_reopen();
                match open(&relative) {
                    Ok(mut fresh) => {
                        fresh.archive = archive;
                        value["scene"] = json!(relative.to_string_lossy().replace('\\', "/"));
                        fresh
                    }
                    Err(e) => {
                        let writable = s.restore_after_failed_reopen(archive, held);
                        return Err(reopen_failed(e.to_string(), &value, writable));
                    }
                }
            }
            Workspace::Upgrade { writer, .. } => match project::manifest_scene(&root) {
                Ok(Some(scene)) => {
                    let held = writer.take().is_some();
                    match open(&scene) {
                        Ok(fresh) => {
                            self.tools = scene_tools(false);
                            value["scene"] = json!(scene.to_string_lossy().replace('\\', "/"));
                            fresh
                        }
                        Err(e) => {
                            if held {
                                *writer = crate::session::take_writer_lock(&root).ok();
                            }
                            let writable = !held || writer.is_some();
                            return Err(reopen_failed(e.to_string(), &value, writable));
                        }
                    }
                }
                other => {
                    // Still no map to open: say why, rather than leave the agent guessing.
                    value["workspace"] = json!("upgrade");
                    value["scene_error"] = json!({
                        "message": match other {
                            Err(e) => e.to_string(),
                            Ok(_) => "The project has no patina.project.json naming a map.".to_owned(),
                        },
                        "hint": "Start the MCP server with --scene <map>.",
                    });
                    return Ok(value);
                }
            },
            Workspace::Cold { .. } => return Ok(value),
        };
        self.state = Workspace::Scene(Box::new(fresh));
        value["workspace"] = json!("scene");
        Ok(value)
    }
}

/// Whether the project at `root` names no map to open: no manifest, or one without a
/// `default_scene`. A manifest naming a map, even a bad one, is opened (or refused) as before.
fn names_no_map(root: &Path) -> bool {
    match project::read_manifest_value(root) {
        Ok(None) => true,
        Ok(Some(v)) => v.get("default_scene").is_none_or(Value::is_null),
        Err(_) => false,
    }
}

/// Every call but `project_upgrade` in an upgrade-only workspace.
fn upgrade_workspace_call(name: &str, args: Value) -> ToolResult {
    if name == "docs_search" {
        let Search { query } = arguments(args)?;
        let query = query.to_lowercase();
        let hits = upgrade_tools()
            .into_iter()
            .filter(|t| t.name.contains(&query) || t.description.to_lowercase().contains(&query))
            .map(|t| json!({"tool":t.name,"description":t.description}))
            .collect::<Vec<_>>();
        return Ok(json!({"hits":hits}));
    }
    Err(failure(
        "upgrade_required",
        "This project was made with an older Patina and has no map to open until it is upgraded.",
        "project",
        "Read project_upgrade with operation dry_run, then apply its plan_id; or start the server with --scene.",
    ))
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
fn upgrade_tools() -> Vec<Tool> {
    vec![
        crate::upgrade::tool(),
        Tool {
            name: "docs_search",
            description: "Search the tools of this upgrade-only session.",
            access: Access::Read,
            input: json!({"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":false}),
        },
    ]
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
