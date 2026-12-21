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
    /// The calling client's grant, within `permissions` (a shared host serves clients
    /// launched with different grants).
    grant: Permissions,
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
    /// An older project with no map to open yet, or one with an interrupted upgrade. Applying
    /// or restoring opens the map the resulting manifest names. A writable one
    /// holds the project's writer lock, as a writable scene session does.
    Upgrade {
        root: PathBuf,
        // Do not resolve --scene against a half-published tree. Validate
        // this selection on the same path as a normal open after recovery.
        requested: Option<PathBuf>,
        writer: Option<engine_scene::project::LockGuard>,
    },
    Scene(Box<Session>),
}
impl Workspace {
    fn upgrade_only(
        root: &Path,
        scene: Option<&Path>,
        archive: Option<&Path>,
        permissions: Permissions,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if archive.is_some() {
            return Err("Upgrade or restore the project before selecting an archive.".into());
        }
        let writer = permissions
            .write
            .then(|| crate::session::take_writer_lock(root))
            .transpose()?;
        Ok(Self::Upgrade {
            root: root.to_owned(),
            requested: scene.map(Path::to_owned),
            writer,
        })
    }

    fn load(
        root: &Path,
        scene: Option<&Path>,
        archive: Option<&Path>,
        permissions: Permissions,
        registry: ComponentRegistry,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // A newer Patina's project is refused plainly, with or without --scene.
        project::refuse_newer_project(root)?;
        let relative = selected_scene(root, scene);
        if let Ok(Some(scene)) = &relative {
            let mut s = Session::open(root, scene, permissions, registry)?;
            s.archive = archive.map(|p| ArchiveSession::open(root, p)).transpose()?;
            Ok(Self::Scene(Box::new(s)))
        } else if scene.is_none() && names_no_map(root) && crate::upgrade::offers_upgrade(root) {
            Self::upgrade_only(root, scene, archive, permissions)
        } else {
            relative?;
            if archive.is_some() {
                return Err("Open a saved project before selecting an archive.".into());
            }
            project::check_destination(root)?;
            Ok(Self::Cold {
                root: root.to_owned(),
                registry,
                draft: ProjectDraft::default(),
            })
        }
    }
}
impl Host {
    pub fn open(
        root: &Path,
        scene: Option<&Path>,
        archive: Option<&Path>,
        permissions: Permissions,
        registry: ComponentRegistry,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let base = registry.clone();
        // Hold one generation from manifest selection through the map, prefabs and archive.
        // A partially published manifest must not bypass recovery, even with --scene.
        let state = match engine_upgrade::fs::with_project_read(root, || {
            Workspace::load(root, scene, archive, permissions, registry)
        }) {
            Ok(state) => state?,
            Err(e) if e.code == "upgrade.interrupted" => {
                Workspace::upgrade_only(root, scene, archive, permissions)?
            }
            Err(e) => return Err(e.into()),
        };
        let tools = match &state {
            Workspace::Cold { .. } => cold_tools(),
            Workspace::Upgrade { .. } => upgrade_tools(),
            Workspace::Scene(s) => scene_tools(s.archive.is_some()),
        };
        Ok(Self {
            state,
            permissions,
            grant: permissions,
            // Until a stdio client names itself ([`Self::set_actor`]); a batch run never does.
            actor: engine_scene::actor::BATCH.into(),
            tools,
            registry: base,
        })
    }
    /// A host for `session`, a map another program lends ([`Session::lent`]).
    pub(crate) fn lent(session: Session, permissions: Permissions) -> Self {
        Self {
            tools: scene_tools(false),
            state: Workspace::Scene(Box::new(session)),
            permissions,
            grant: permissions,
            actor: engine_scene::actor::BATCH.into(),
            registry: ComponentRegistry::new(),
        }
    }
    /// The scene session, when a map is open.
    pub(crate) fn session_mut(&mut self) -> Option<&mut Session> {
        match &mut self.state {
            Workspace::Scene(s) => Some(s),
            Workspace::Cold { .. } | Workspace::Upgrade { .. } => None,
        }
    }
    pub fn writable(&self) -> bool {
        self.permissions.write && self.grant.write
    }
    pub fn executable(&self) -> bool {
        match &self.state {
            Workspace::Cold { .. } | Workspace::Upgrade { .. } => false,
            Workspace::Scene(s) => s.executable(),
        }
    }
    /// Narrows what the next calls may do to the calling client's grant (never past the
    /// host's own).
    pub fn set_grant(&mut self, grant: Permissions) {
        self.grant = grant;
        if let Workspace::Scene(s) = &mut self.state {
            s.set_grant(grant);
        }
    }
    /// The agents connected to the shared session, for `session_info.session`.
    pub(crate) fn set_present(&mut self, present: Vec<crate::session::Present>) {
        if let Workspace::Scene(s) = &mut self.state {
            s.set_present(present);
        }
    }
    /// The canonical project root and the open map, `/`-separated, when a map is open.
    pub fn open_map(&self) -> Option<(PathBuf, String)> {
        match &self.state {
            Workspace::Scene(s) => Some((s.root().to_owned(), s.scene_path())),
            Workspace::Cold { .. } | Workspace::Upgrade { .. } => None,
        }
    }
    /// Names the stdio client by the name it reported: `stdio:<name>` everywhere this host
    /// records who made a change.
    pub fn set_actor(&mut self, name: &str) {
        self.actor = engine_scene::actor::stdio(name);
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
    pub(crate) fn has_archive(&self) -> bool {
        matches!(&self.state, Workspace::Scene(s) if s.archive.is_some())
    }
    pub fn tools(&self) -> &[Tool] {
        &self.tools
    }
    pub fn call(&mut self, name: &str, access: Access, args: Value) -> ToolResult {
        self.call_with(name, access, args.clone(), None)
            .map_err(|e| crate::discovery::tool_error(self, name, access, &args, e))
    }
    /// [`Self::call`], with the map's host for requests answered between lends.
    pub(crate) fn call_with(
        &mut self,
        name: &str,
        access: Access,
        args: Value,
        lender: Option<&mut dyn crate::embed::Lender>,
    ) -> ToolResult {
        if name == "project_upgrade" {
            return self.upgrade(args);
        }
        if name == "tool_search" && !self.is_cold() {
            return crate::discovery::search(self, args);
        }
        let writable = self.writable();
        let (root, registry, draft) = match &mut self.state {
            Workspace::Cold {
                root,
                registry,
                draft,
            } => (root, registry, draft),
            Workspace::Upgrade { .. } => return upgrade_workspace_call(name, args),
            Workspace::Scene(s) => {
                // Tool documentation is embedded and remains available for recovery.
                let _generation = (name != "docs_search")
                    .then(|| s.current_project_read())
                    .transpose()?;
                return s.call_with(name, access, args, lender);
            }
        };
        let fail = |e: String| {
            failure(
                "project_error",
                e,
                "project",
                "Check project_info for the current draft, revision and available history before retrying.",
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
                let query = manual_query(args)?;
                let hits = cold_tools()
                    .iter()
                    .filter_map(|t| crate::schema::tool_hit(t, &query))
                    .collect::<Vec<_>>();
                Ok(json!({"hits":hits,"build":crate::discovery::build_id()}))
            }
            "project_create" => {
                let Create {
                    expected_revision,
                    project,
                    template,
                    sample,
                    dry_run,
                } = arguments(args)?;
                let mut supplied = Vec::new();
                if project.is_some() {
                    supplied.push("project");
                }
                if template.is_some() {
                    supplied.push("template");
                }
                if sample.is_some() {
                    supplied.push("sample");
                }
                let one = |label: &str, supplied: &[&str]| {
                    let path = if supplied.is_empty() {
                        "arguments".to_owned()
                    } else {
                        supplied.join("/")
                    };
                    json!({
                        "code": "invalid_arguments",
                        "message": format!(
                            "project_create takes one of project, template or sample; got {label}."
                        ),
                        "path": path,
                        "expected": "exactly one of project, template or sample",
                        "got": supplied,
                        "alternatives": ["project", "template", "sample"],
                        "hint": "Send project for a new map, template (meadowbrook or firefly_crossing) to copy a bundled example, or sample for a built-in starter or recipe project.",
                    })
                };
                enum StartChoice {
                    Project(EmptyProject),
                    Template(project::Template),
                    Sample(engine_scene::starter::maps::Sample),
                }
                let start = match (project, template, sample) {
                    (Some(p), None, None) => StartChoice::Project(p),
                    (None, Some(t), None) => StartChoice::Template(t),
                    (None, None, Some(s)) => StartChoice::Sample(s),
                    (None, None, None) => return Err(one("neither", &supplied)),
                    (Some(_), Some(_), Some(_)) => return Err(one("all three", &supplied)),
                    _ => return Err(one("both", &supplied)),
                };
                if !dry_run && !writable {
                    return Err(denied());
                }
                project::check_destination(root).map_err(|e| {
                    failure(
                        "project_error",
                        e,
                        ".",
                        "Choose an empty, writable project folder.",
                    )
                })?;
                let expected = revision(&expected_revision)?;
                match start {
                    StartChoice::Project(project) => {
                        draft.create(expected, project, dry_run, &self.actor)
                    }
                    StartChoice::Template(template) => {
                        draft.copy_template(expected, template, dry_run, &self.actor)
                    }
                    StartChoice::Sample(sample) => draft.create_sample(
                        expected,
                        sample,
                        engine_script::drafts::sample_companion_scripts(sample),
                        dry_run,
                        &self.actor,
                    ),
                }
                .map_err(fail)
            }
            "project_history" => {
                let History {
                    expected_revision,
                    operation,
                    dry_run,
                } = arguments(args)?;
                if !dry_run && !writable {
                    return Err(denied());
                }
                let rev = revision(&expected_revision)?;
                match operation {
                    Operation::Persist if dry_run => {
                        let files = draft.preview_persist(rev, root).map_err(publish_failure)?;
                        Ok(json!({
                            "scene": draft.scene(),
                            "revision": draft.revision().to_string(),
                            "files": files,
                            "creation": draft.inspect(),
                            "dry_run": true,
                            "tier": engine_scene::tier::Tier::Write.as_str(),
                        }))
                    }
                    Operation::Persist => {
                        let files = draft.planned_files().unwrap_or_default();
                        draft.persist_checked(rev, root).map_err(publish_failure)?;
                        let scene = draft.scene();
                        let mut s = Session::open(
                            root,
                            Path::new(scene),
                            self.permissions,
                            registry.clone(),
                        )
                        .map_err(saved_project_open_failure)?;
                        s.set_actor(&self.actor);
                        s.set_grant(self.grant);
                        s.continue_audit(project_creation_audit(draft, &self.actor, scene, 0));
                        let receipt = draft.inspect();
                        self.state = Workspace::Scene(Box::new(s));
                        self.tools = scene_tools(false);
                        Ok(json!({
                            "scene": scene,
                            "revision": "0",
                            "files": files,
                            "creation": receipt,
                            "dry_run": false,
                            "tier": engine_scene::tier::Tier::Write.as_str(),
                        }))
                    }
                    Operation::Undo | Operation::Redo => {
                        let op = match operation {
                            Operation::Undo => ProjectHistory::Undo,
                            Operation::Redo => ProjectHistory::Redo,
                            Operation::Persist => unreachable!(),
                        };
                        draft
                            .history_with(rev, op, dry_run, &self.actor)
                            .map_err(fail)
                    }
                }
            }
            _ => Err(fail(
                "Create and persist the first project before editing its scene.".into(),
            )),
        }
    }
}
pub(crate) fn project_creation_audit(
    draft: &ProjectDraft,
    persist_actor: &str,
    scene: &str,
    map_revision: u64,
) -> std::collections::VecDeque<Value> {
    let tier = engine_scene::tier::Tier::Write.as_str();
    let mut out: std::collections::VecDeque<Value> = draft
        .audit()
        .iter()
        .map(|entry| {
            let command = entry["command"].as_str().unwrap_or("project_create");
            let (tool, label) = match command {
                "project_create" => ("project_create", "Stage project creation"),
                "project_undo" => ("project_history", "Undo project creation"),
                "project_redo" => ("project_history", "Redo project creation"),
                _ => ("project_history", command),
            };
            json!({
                "actor": entry["actor"],
                "tool": tool,
                "command": command,
                "label": label,
                "tier": tier,
                "revision": Value::Null,
                "draft_revision": entry["revision"],
            })
        })
        .collect();
    out.push_back(json!({
        "actor": persist_actor,
        "tool": "project_history",
        "command": "project_persist",
        "label": "Persist project",
        "tier": tier,
        "revision": map_revision.to_string(),
        "draft_revision": draft.revision().to_string(),
        "scene": scene,
    }));
    out
}

fn publish_failure(e: engine_upgrade::fs::CreateFailure) -> Value {
    let hint = if e.incomplete {
        "Back up this folder and inspect the scene and manifest. Retry in a new folder."
    } else {
        "Check the draft and revision with project_info and choose an empty, writable folder."
    };
    let mut error = failure("project_error", e.error, ".", hint);
    if e.incomplete {
        error["expected"] = json!("a saved scene and manifest, or a complete rollback");
        error["got"] = error["message"].clone();
        error["mutated"] = Value::Null;
        error["mutation"] = json!("possibly_partial");
    }
    error["repair"] = json!({"tool":"project_info","arguments":{}});
    error
}

fn saved_project_open_failure(e: Box<dyn std::error::Error>) -> Value {
    const SAVED: &str = "Project files were saved but the scene session could not open.";
    let mut error = match e.downcast::<engine_upgrade::fs::UpgradeError>() {
        Ok(typed) => {
            let mut cause = *typed;
            cause.message = format!("{SAVED} {}", cause.message);
            crate::upgrade::upgrade_failure(cause)
        }
        Err(e) => failure(
            "project_error",
            format!("{SAVED} {e}"),
            ".",
            "Resolve the reported error and reopen the saved project before editing.",
        ),
    };
    // This host still serves the draft. A second persist cannot repair an open failure.
    error["mutated"] = json!(true);
    error["repair"] = json!({"tool":"project_info","arguments":{}});
    error
}

impl Host {
    /// Called only for a read-only host. A narrowed grant on a writable
    /// session cannot cause another client's work to be reloaded.
    fn refresh_reader(
        &mut self,
        read: &engine_upgrade::fs::ProjectRead,
        value: &mut Value,
    ) -> Result<(), Value> {
        let scene = match &mut self.state {
            Workspace::Scene(session) => {
                if !session.refresh_reader(read, self.permissions, &self.registry)? {
                    return Ok(());
                }
                session.scene_path()
            }
            Workspace::Upgrade {
                root, requested, ..
            } => {
                let invalid =
                    |reason: String| refresh_failed(Path::new(project::MANIFEST), &reason);
                project::refuse_newer_project(root).map_err(|e| invalid(e.to_string()))?;
                let scene = match selected_scene(root, requested.as_deref()) {
                    Ok(Some(scene)) => scene,
                    // A status request still reports a valid upgrade-only workspace.
                    Ok(None) => return Ok(()),
                    Err(_) if requested.is_none() && names_no_map(root) => return Ok(()),
                    Err(e) => return Err(invalid(e.to_string())),
                };
                let mut fresh =
                    Session::open(root, &scene, self.permissions, self.registry.clone())
                        .map_err(|e| refresh_failed(&scene, &e.to_string()))?;
                fresh.set_actor(&self.actor);
                fresh.set_grant(self.grant);
                let path = fresh.scene_path();
                self.tools = scene_tools(false);
                self.state = Workspace::Scene(Box::new(fresh));
                path
            }
            Workspace::Cold { .. } => return Ok(()),
        };
        value["workspace"] = json!("scene");
        value["scene"] = json!(scene);
        Ok(())
    }

    /// After apply or restore, reopen the held or explicitly requested scene.
    /// Fall back to the manifest only if no scene was selected.
    fn upgrade(&mut self, args: Value) -> ToolResult {
        if self.writable()
            && matches!(
                args.get("operation").and_then(Value::as_str),
                Some("apply" | "restore")
            )
            && let Some(s) = self.session_mut()
        {
            s.check_lease(true)?;
            s.check_retained_upgrade()?;
        }
        // Applying or restoring an upgrade ends the session and reopens the map from disk,
        // which would take the map from under the program lending it. Reading the plan, the
        // report or the history changes nothing and stays open.
        if let Workspace::Scene(s) = &self.state
            && s.is_lent()
            && matches!(
                args.get("operation").and_then(Value::as_str),
                Some("apply" | "restore")
            )
        {
            return Err(crate::session::hosted_by_studio(
                "project_upgrade",
                "Ask the person in Studio to upgrade the project there, or to stop sharing first.",
            ));
        }
        let writable = self.writable();
        let (root, unsaved) = match &self.state {
            Workspace::Scene(s) => (s.root().to_owned(), s.unsaved_summary()),
            Workspace::Upgrade { root, .. } => (root.clone(), None),
            Workspace::Cold { root, .. } => (root.clone(), None),
        };
        let actor = self.actor.clone();
        // Keep inspection and any reader refresh in the same generation.
        // A recovery workspace must still be able to report interruptions.
        let reader = if !self.permissions.write
            && args["operation"] == "status"
            && !matches!(self.state, Workspace::Cold { .. })
        {
            match engine_upgrade::fs::project_read(&root) {
                Ok(read) => Some(read),
                Err(e) if e.code == "upgrade.interrupted" => None,
                Err(e) => return Err(crate::upgrade::upgrade_failure(e)),
            }
        } else {
            None
        };
        let (mut value, effect) = crate::upgrade::call(&root, args, writable, &actor, unsaved)?;
        let crate::upgrade::Effect::FilesChanged { command, label } = effect else {
            if let Some(read) = reader {
                self.refresh_reader(&read, &mut value)?;
            }
            return Ok(value);
        };
        // The exclusive operation is over. Guard the entire reopen independently.
        let _generation = engine_upgrade::fs::project_read(&root).map_err(|e| {
            if let Workspace::Scene(s) = &mut self.state {
                s.record_upgrade(command, &label);
            }
            reopen_failed(e.to_string(), &value)
        })?;
        // The fresh session opens without taking the writer lock; the one it replaces hands its
        // lock over once it has opened, so no other host can take the lock in between. When it
        // cannot open, the old session keeps the lock so recovery is still possible.
        let open = |scene: &Path| {
            project::refuse_newer_project(&root)?;
            Session::open_for_handover(&root, scene, self.permissions, self.registry.clone()).map(
                |mut s| {
                    s.set_actor(&self.actor);
                    s.set_grant(self.grant);
                    s
                },
            )
        };
        let fresh = match &mut self.state {
            Workspace::Scene(s) => {
                let (relative, archive) = s.release_for_reopen();
                match open(&relative) {
                    Ok(mut fresh) => {
                        fresh.archive = archive;
                        fresh.adopt_writer(s.hand_over_writer());
                        fresh.continue_audit(s.take_audit());
                        fresh
                    }
                    Err(e) => {
                        s.restore_after_failed_reopen(archive);
                        s.record_upgrade(command, &label);
                        return Err(reopen_failed(e.to_string(), &value));
                    }
                }
            }
            Workspace::Upgrade {
                writer, requested, ..
            } => match selected_scene(&root, requested.as_deref()) {
                Ok(Some(scene)) => match open(&scene) {
                    Ok(mut fresh) => {
                        fresh.adopt_writer(writer.take());
                        self.tools = scene_tools(false);
                        fresh
                    }
                    Err(e) => return Err(reopen_failed(e.to_string(), &value)),
                },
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
        let mut fresh = fresh;
        fresh.record_upgrade(command, &label);
        value["scene"] = json!(fresh.scene_path());
        self.state = Workspace::Scene(Box::new(fresh));
        value["workspace"] = json!("scene");
        Ok(value)
    }
}

fn selected_scene(root: &Path, requested: Option<&Path>) -> std::io::Result<Option<PathBuf>> {
    requested.map_or_else(|| project::manifest_scene(root), |p| Ok(Some(p.to_owned())))
}

pub(crate) fn refresh_failed(path: &Path, reason: &str) -> Value {
    let mut error = failure(
        "upgrade.refresh_failed",
        "This read-only session could not reopen the project after an upgrade or restore.",
        &path.to_string_lossy(),
        "Check the requested map and manifest, then retry project_upgrade status.",
    );
    error["expected"] = json!("a readable scene in the current project");
    error["got"] = json!(reason);
    error
}

// The files changed on disk either way. Keep the writer lock, and report what was done.
fn reopen_failed(e: String, done: &Value) -> Value {
    let mut f = failure(
        "reopen_failed",
        format!("The project files changed, but the project could not be reopened: {e}"),
        "project",
        "This session still shows the project as it was before. Read `result` for what changed, then restart the MCP server on the project.",
    );
    f["result"] = done.clone();
    f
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
        let query = manual_query(args)?;
        let tools = upgrade_tools();
        let names: Vec<&str> = tools.iter().map(|t| t.name).collect();
        let mut hits = tools
            .iter()
            .filter_map(|t| crate::schema::tool_hit(t, &query))
            .collect::<Vec<_>>();
        hits.extend(crate::schema::tier_docs(&query, &names));
        return Ok(json!({"hits":hits,"build":crate::discovery::build_id()}));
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
    expected_build: Option<String>,
}

fn manual_query(args: Value) -> Result<String, Value> {
    let a: Search = crate::discovery::search_args(args)?;
    crate::discovery::check_manual(&a.query, a.expected_build.as_deref())?;
    Ok(a.query.to_lowercase())
}

fn manual_schema() -> Value {
    json!({"type":"object","properties":{"query":{"type":"string","maxLength":256},"expected_build":{"type":"string","maxLength":128}},"required":["query"],"additionalProperties":false})
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    expected_revision: String,
    /// A new project's settings,
    #[serde(default)]
    project: Option<EmptyProject>,
    /// a bundled template to copy unchanged, or
    #[serde(default)]
    template: Option<project::Template>,
    /// a built-in starter or recipe sample project: exactly one of the three.
    #[serde(default)]
    sample: Option<engine_scene::starter::maps::Sample>,
    dry_run: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    expected_revision: String,
    operation: Operation,
    #[serde(default)]
    dry_run: bool,
}
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    Undo,
    Redo,
    Persist,
}
pub(crate) fn upgrade_tools() -> Vec<Tool> {
    vec![
        crate::upgrade::tool(),
        Tool {
            name: "docs_search",
            description: "Search the tools of this upgrade-only session.",
            access: Access::Read,
            input: manual_schema(),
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
pub(crate) fn cold_tools() -> Vec<Tool> {
    let rev = json!({"type":"string","pattern":"^(0|[1-9][0-9]{0,19})$"});
    let object = |props: Value, required: &[&str]| json!({"type":"object","properties":props,"required":required,"additionalProperties":false});
    vec![
        Tool {
            name: "project_info",
            description: "Read the staged new project, template copy or starter sample, creation revision and command history.",
            access: Access::Read,
            input: object(json!({}), &[]),
        },
        Tool {
            name: "project_create",
            description: "Preview or stage a new 2D project in the owner-selected directory. Send project for a new map: start playable gives a first game, the starter player spawn and Studio's starter tiles and characters; the default, empty, has neither. Send template (meadowbrook or firefly_crossing) instead to stage your own copy of a bundled example, leaving the bundled template untouched. Or send sample to stage a built-in starter or recipe project with its companion scripts, as Studio's Welcome does.",
            access: Access::PreviewOrWrite,
            input: json!({"type":"object","properties":{"expected_revision":rev,
                "project":EmptyProject::schema(),"template":project::Template::schema(),
                "sample":engine_scene::starter::maps::Sample::schema(),
                "dry_run":{"type":"boolean"}},
                "required":["expected_revision", "dry_run"],
                "oneOf":[{"required":["project"]},{"required":["template"]},{"required":["sample"]}],
                "additionalProperties":false}),
        },
        Tool {
            name: "project_history",
            description: "Preview (dry_run), undo or redo the staged project creation, or preview or persist it and open its initial scene.",
            access: Access::PreviewOrWrite,
            input: object(
                json!({
                    "expected_revision": rev,
                    "operation": {"enum": ["undo", "redo", "persist"]},
                    "dry_run": {"type": "boolean", "default": false}
                }),
                &["expected_revision", "operation"],
            ),
        },
        Tool {
            name: "docs_search",
            description: "Search cold-start project tools by name or description.",
            access: Access::Read,
            input: manual_schema(),
        },
    ]
}

#[cfg(test)]
mod reopen_tests {
    use super::*;
    use crate::session::LOCKS_TAKEN;

    #[test]
    fn incomplete_publication_warns_about_files_and_keeps_the_repair_read_only() {
        let refused = publish_failure(engine_upgrade::fs::CreateFailure {
            error: std::io::Error::other("Could not finish saving the manifest."),
            incomplete: true,
        });
        assert_eq!(refused["mutation"], "possibly_partial");
        assert_eq!(refused.get("mutated"), Some(&Value::Null));
        assert_eq!(
            refused["repair"],
            json!({"tool":"project_info","arguments":{}})
        );
        assert!(refused["hint"].as_str().unwrap().contains("Back up"));
    }

    fn copy_dir(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for entry in std::fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let dest = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_dir(&entry.path(), &dest);
            } else {
                std::fs::copy(entry.path(), dest).unwrap();
            }
        }
    }

    /// A fresh copy of Preview 1's Meadowbrook project (a map and a script, no manifest).
    fn preview() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/upgrade/preview1/meadowbrook");
        copy_dir(&fixture, dir.path());
        dir
    }

    fn apply(host: &mut Host) -> Value {
        let dry = host
            .call(
                "project_upgrade",
                Access::Write,
                json!({"operation": "dry_run"}),
            )
            .unwrap();
        let plan = dry["plan"]["plan_id"].clone();
        host.call(
            "project_upgrade",
            Access::Write,
            json!({"operation": "apply", "plan_id": plan}),
        )
        .unwrap()
    }

    #[test]
    fn reader_refresh_and_writer_handover_keep_the_callers_narrowed_grant() {
        for scene in [None, Some(Path::new("scenes/meadowbrook.scene.json"))] {
            let project = preview();
            let open = |write| {
                let mut host = Host::open(
                    project.path(),
                    scene,
                    None,
                    Permissions {
                        write,
                        execute: true,
                    },
                    ComponentRegistry::with_engine_defaults(),
                )
                .unwrap();
                host.set_grant(Permissions {
                    write,
                    execute: false,
                });
                host
            };
            let mut reader = open(false);
            let mut writer = open(true);
            let applied = apply(&mut writer);
            let status = reader
                .call(
                    "project_upgrade",
                    Access::Read,
                    json!({"operation":"status"}),
                )
                .unwrap();
            assert_eq!(status["scene"], applied["scene"]);
            for (host, writable) in [(&mut reader, false), (&mut writer, true)] {
                assert!(!host.executable());
                assert_eq!(host.writable(), writable);
                let info = host.call("session_info", Access::Read, json!({})).unwrap();
                assert_eq!(info["execute"], false);
                assert_eq!(info["permission"], if writable { "write" } else { "read" });
                // A later caller can use the host's original execute permission,
                // but no grant can make a read-only host writable.
                host.set_grant(Permissions {
                    write: true,
                    execute: true,
                });
                assert!(host.executable());
                assert_eq!(host.writable(), writable);
            }
        }
    }

    /// After an upgrade, a writable session reopens its map holding the writer lock it held
    /// before: no lock is taken again, so it is never free for another host in between, and the
    /// lock is still held. Both reopens: an upgrade-only workspace and a scene session.
    #[test]
    fn an_upgrade_reopen_hands_the_writer_lock_over() {
        let write = crate::Permissions {
            write: true,
            execute: false,
        };
        for scene in [None, Some(Path::new("scenes/meadowbrook.scene.json"))] {
            let project = preview();
            let root = project.path().canonicalize().unwrap();
            let mut host = Host::open(
                &root,
                scene,
                None,
                write,
                ComponentRegistry::with_engine_defaults(),
            )
            .unwrap();
            assert!(
                crate::session::take_writer_lock(&root).is_err(),
                "{scene:?}"
            );
            let before = LOCKS_TAKEN.with(std::cell::Cell::get);
            let applied = apply(&mut host);
            assert_eq!(applied["workspace"], "scene", "{scene:?}: {applied}");
            assert_eq!(
                LOCKS_TAKEN.with(std::cell::Cell::get),
                before,
                "{scene:?}: the reopen takes no lock"
            );
            assert!(host.writable(), "{scene:?}");
            let Workspace::Scene(s) = &host.state else {
                panic!("{scene:?}: a scene session");
            };
            assert!(s.writable(), "{scene:?}: the fresh session holds the lock");
            assert!(
                crate::session::take_writer_lock(&root).is_err(),
                "{scene:?}: still held"
            );
        }
    }
}
