//! `project_files` and `project_file_edit`: Studio's Files panel over MCP. Listing, create,
//! rename, move, Trash and Undo File Action run [`engine_scene::file_ops`], the code Studio's
//! Files panel runs; this session is the host, holding the open map and its undo stack.
use super::{Session, ToolResult, arguments, failure};
use crate::embed::LentFiles;
mod maps;
use engine_scene::SceneSdkError;
use engine_scene::document::Space;
use engine_scene::file_ops::{self, ProjectFileHost, prefabs};
use engine_scene::map_creation::MapCreation;
use engine_scene::project_files::FileUndoRecord;
use engine_scene::project_files::{
    MapReferences, ProjectExplorerState, ProjectItemKind, ScriptReferences,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

/// Entries one `project_files` page returns at most.
const MAX_PAGE: usize = 512;

/// The project's file list as Studio builds it when it opens the project at `root` on
/// `active_rel`.
pub(super) fn scan(root: &Path, active_rel: &str) -> ProjectExplorerState {
    let mut files = ProjectExplorerState::new_with_sample();
    if !engine_scene::project::include_sample_assets(root) {
        files.drop_sample_entries();
    }
    files.scan_project_directory(root, active_rel);
    files
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct List {
    after: Option<String>,
    limit: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Op {
    #[serde(skip)]
    Map(MapCreation),
    Create,
    Rename,
    Move,
    Trash,
    Undo,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    expected_revision: String,
    dry_run: bool,
    op: Op,
    path: Option<String>,
    new_name: Option<String>,
    folder: Option<String>,
    /// `create`'s starting template: a `behavior_templates` id from `project_files`.
    template: Option<String>,
    /// The space maps must have to place the prefab `create` makes; 2D when absent.
    space: Option<Space>,
}

impl Edit {
    fn parse(args: Value) -> Result<Self, Value> {
        if !args["op"]
            .as_str()
            .is_some_and(|op| MapCreation::OPS.contains(&op))
        {
            return arguments(args);
        }
        #[derive(Deserialize)]
        struct NewMap {
            expected_revision: String,
            dry_run: bool,
            #[serde(flatten)]
            source: MapCreation,
        }
        let map: NewMap = arguments(args)?;
        Ok(Self {
            expected_revision: map.expected_revision,
            dry_run: map.dry_run,
            op: Op::Map(map.source),
            path: None,
            new_name: None,
            folder: None,
            template: None,
            space: None,
        })
    }

    fn changes_map_files(&self, files: &ProjectExplorerState) -> bool {
        matches!(self.op, Op::Map(_))
            || matches!(self.op, Op::Undo)
                && matches!(
                    files.file_undo_stack.last(),
                    Some(FileUndoRecord::CreatedMap { .. })
                )
    }
}

/// The behaviors that come with Patina, as Studio's Built-in behaviors page and **+ New** card
/// offer them: `create` starts from the one whose `id` it is given as `template`.
fn behavior_templates() -> Vec<Value> {
    engine_script::cards::BehaviorTemplateKind::ALL
        .iter()
        .map(|t| json!({"id": t.slug(), "label": t.label(), "summary": t.summary()}))
        .collect()
}

/// Whether `a` creates a prefab, by the ending of its path.
fn creates_prefab(a: &Edit) -> bool {
    matches!(a.op, Op::Create)
        && a.path
            .as_deref()
            .is_some_and(|p| p.trim().to_ascii_lowercase().ends_with(prefabs::SUFFIX))
}

/// The template `create` starts from: `template` (Talking character when absent).
fn template_for(a: &Edit) -> Result<engine_script::cards::BehaviorTemplateKind, Value> {
    if a.space.is_some() && !creates_prefab(a) {
        return Err(failure(
            "invalid_arguments",
            "Only new_scene and creating a prefab choose a space.",
            "space",
            "Leave space out, or create a prefab with a path that ends in .prefab.json.",
        ));
    }
    if a.template.is_some() && creates_prefab(a) {
        return Err(failure(
            "invalid_arguments",
            "A new prefab starts with a name and a transform, not from a template.",
            "template",
            "Leave template out, then add components with prefab_edit.",
        ));
    }
    if a.template.is_some() && !matches!(a.op, Op::Create) {
        return Err(failure(
            "invalid_arguments",
            "Only create starts from a template.",
            "template",
            "Leave template out, or send it with op create.",
        ));
    }
    let Some(slug) = &a.template else {
        return Ok(engine_script::cards::BehaviorTemplateKind::TalkingCharacter);
    };
    engine_script::cards::BehaviorTemplateKind::from_slug(slug).ok_or_else(|| {
        let ids: Vec<_> = engine_script::cards::BehaviorTemplateKind::ALL
            .iter()
            .map(|t| t.slug())
            .collect();
        let mut error = failure(
            "invalid_arguments",
            format!("No behavior template is called `{slug}`."),
            "template",
            "Use an id from project_files.behavior_templates.",
        );
        error["expected"] = json!(ids);
        error["actual"] = json!(slug);
        error
    })
}

fn kind_name(kind: ProjectItemKind) -> &'static str {
    match kind {
        ProjectItemKind::Folder => "folder",
        ProjectItemKind::MapScene => "map",
        ProjectItemKind::Script => "script",
        ProjectItemKind::Sprite => "sprite",
        ProjectItemKind::Sound => "sound",
        ProjectItemKind::Prefab => "prefab",
        ProjectItemKind::Model3d => "glb",
        ProjectItemKind::InstalledLibrary => "installed_library",
    }
}

/// A refused or failed operation, with the argument it concerns.
fn refusal(error: &SceneSdkError, path: &str) -> Value {
    match error {
        SceneSdkError::MapFile(issue) => {
            let mut out = failure(issue.code, error, &issue.path, issue.hint);
            if matches!(
                issue.code,
                file_ops::MAP_UNREADABLE | file_ops::MAP_UNPARSEABLE
            ) {
                out["map"] = json!(issue.path);
            }
            out["expected"] = json!(issue.expected);
            out["actual"] = json!(issue.actual);
            out
        }
        SceneSdkError::MapTargetExists { path } => {
            let mut out = failure(
                SceneSdkError::MAP_TARGET_EXISTS,
                format!("`{path}` already exists. Nothing was written."),
                path,
                "Inspect the existing entry. Open it if it is a map, or move it before retrying.",
            );
            out["expected"] = json!("unused path");
            out["actual"] = json!("occupied");
            out
        }
        SceneSdkError::LdtkOutOfRange {
            level,
            field,
            value,
        } => {
            let mut out = failure(
                SceneSdkError::LDTK_OUT_OF_RANGE,
                error,
                path,
                "Reduce the grid size or coordinates in the LDtk source and retry.",
            );
            out["level"] = json!(level);
            out["field"] = json!(field);
            out["expected"] = json!("size or position representable as i32");
            out["actual"] = json!(value);
            out
        }
        SceneSdkError::LdtkPropertyInvalid(refused) => {
            let mut out = failure(
                SceneSdkError::LDTK_PROPERTY_INVALID,
                error,
                path,
                "Rename the level field in LDtk, or give it a value expected allows, and retry: no edit can change this property after import.",
            );
            out["level"] = json!(refused.level);
            out["field"] = json!(refused.field);
            out["expected"] = crate::schema::creation_only(crate::schema::field(refused.kind));
            out["actual"] = refused.got.clone();
            out
        }
        SceneSdkError::ValidationFailed {
            component, reason, ..
        } if component == "project" => failure(
            "path_outside_project",
            format!("Project files stay inside the project: {reason}."),
            path,
            "Use a project-relative path without `..`, an absolute root or a link out of the project.",
        ),
        SceneSdkError::MapReference { code, map, reason } => {
            let mut out = failure(
                code,
                reason,
                path,
                "Fix, move or open the map named in `map`, then retry; nothing was changed.",
            );
            out["map"] = json!(map);
            out
        }
        SceneSdkError::PrefabReference {
            code,
            prefab,
            reason,
        } => {
            let mut out = failure(
                code,
                reason,
                path,
                "Fix or move the prefab named in `prefab`, then retry; nothing was changed.",
            );
            out["prefab"] = json!(prefab);
            out
        }
        SceneSdkError::RecoveryReference {
            code,
            recovery,
            reason,
        } => {
            let mut out = failure(
                code,
                reason,
                path,
                "Recover or remove the recovery copy named in `recovery`, then retry; nothing was changed.",
            );
            out["recovery"] = json!(recovery);
            out
        }
        SceneSdkError::FileHasUnsavedEdits { path, kind } => {
            let hint = match kind {
                ProjectItemKind::Sound => {
                    "Use sound_loop read, review the loop points, then use sound_loop save or discard with the returned revision before retrying Trash."
                }
                ProjectItemKind::MapScene => {
                    "Ask the person to save or discard the map edits and close the map in Studio before retrying Trash."
                }
                _ => "Save or discard the edits in the host before retrying Trash.",
            };
            let mut out = failure("file_has_unsaved_edits", error, path, hint);
            out["kind"] = json!(kind_name(*kind));
            out["expected"] = json!("saved");
            out["actual"] = json!("unsaved");
            out
        }
        SceneSdkError::Space(refused) => {
            let mut out = super::space_refused(refused);
            out["file"] = json!(path);
            out
        }
        SceneSdkError::Io(message) => failure(
            "file_operation_refused",
            message,
            path,
            "Read project_files for the current paths and choose a free destination.",
        ),
        other => failure(
            "file_operation_failed",
            other,
            path,
            "Read project_files and scene_validate, then retry.",
        ),
    }
}

/// What a rename re-points, for the result: the open map's entities as `references` (as
/// before), every map with its entities and whether it is rewritten on disk, and every prefab
/// with whether it is rewritten on disk (or, held open by `prefab_read`, as an unsaved edit to
/// its draft), and every recovery copy rewritten (always on disk) with the map or prefab it recovers.
fn listed(
    open_map: &str,
    found: &ScriptReferences,
) -> (Vec<String>, Vec<Value>, Vec<Value>, Vec<Value>) {
    let maps = &found.maps;
    let ids = |m: &MapReferences| m.entities.iter().map(u64::to_string).collect::<Vec<_>>();
    let open = maps
        .iter()
        .find(|m| m.map == open_map && m.disk.is_none())
        .map(ids)
        .unwrap_or_default();
    let all = maps
        .iter()
        .map(|m| json!({"map": m.map, "entities": ids(m), "on_disk": m.disk.is_some()}))
        .collect();
    let prefabs = found
        .prefabs
        .iter()
        .map(|p| json!({"prefab": p.prefab, "on_disk": p.disk.is_some()}))
        .collect();
    let recovery = found
        .recovery
        .iter()
        .map(|r| json!({"recovery": r.recovery, "file": r.file}))
        .collect();
    (open, all, prefabs, recovery)
}

fn required<'a>(value: Option<&'a String>, name: &str) -> Result<&'a str, Value> {
    value.map(String::as_str).ok_or_else(|| {
        failure(
            "invalid_arguments",
            format!("`{name}` is required for this op"),
            name,
            "Use the tool's published inputSchema.",
        )
    })
}

impl ProjectFileHost for Session {
    fn files(&self) -> &ProjectExplorerState {
        &self.files
    }

    fn files_mut(&mut self) -> &mut ProjectExplorerState {
        &mut self.files
    }

    fn active_map(&self) -> String {
        self.relative.to_string_lossy().replace('\\', "/")
    }

    fn script_source(&self, rel: &str) -> Option<String> {
        self.scripts
            .drafts()
            .documents
            .get(rel)
            .map(|d| d.source.clone())
    }

    fn has_dependents(&self, rel: &str) -> bool {
        self.retained_uses_script(rel)
            || !file_ops::script_dependents(&self.doc, &self.registry, &self.prefabs, rel)
                .is_empty()
    }

    fn retained_map(&self) -> Option<String> {
        self.retained_path()
    }

    // Reference rewrites operate on the active document. A retained history
    // is protected separately by file_impact and the creation preflight.
    fn held_maps(&self, script: &str) -> Vec<MapReferences> {
        vec![MapReferences {
            map: self.active_map(),
            entities: file_ops::script_reference_targets(&self.doc, script),
            disk: None,
        }]
    }

    fn script_drafts(&mut self) -> Option<&mut dyn engine_scene::drafts::ScriptTrash> {
        Some(self.scripts.drafts_mut())
    }

    fn prefab_drafts(&mut self) -> Option<&mut engine_scene::drafts::PrefabDrafts> {
        Some(&mut self.prefab_drafts)
    }

    // The prefabs `prefab_read` opened; every other prefab is on disk.
    fn held_prefabs(&self, script: &str) -> Vec<(String, bool)> {
        self.prefab_drafts.uses_script(script)
    }

    // As Studio's prefab tabs: an unsaved, undoable edit to the draft.
    fn relocated_prefabs(
        &mut self,
        old: &str,
        new: &str,
        restrict: Option<&[engine_scene::project_files::PrefabReferences]>,
    ) -> Vec<String> {
        let only: Option<Vec<&str>> =
            restrict.map(|only| only.iter().map(|p| p.prefab.as_str()).collect());
        self.prefab_drafts.point_script(old, new, only.as_deref())
    }

    // The files' problems were reported when the session opened.
    fn prefab_registry(&mut self) -> Option<&mut engine_scene::PrefabRegistry> {
        Some(&mut self.prefabs)
    }

    fn held_prefab_users(&self, id: &str) -> Vec<String> {
        file_ops::prefabs::uses_prefab(&self.doc, id)
            .then(|| self.active_map())
            .into_iter()
            .chain(self.retained_prefab_user(id))
            .collect()
    }

    fn reload_prefabs(&mut self) {
        let _ = self.prefabs.load_project_prefabs(&self.root);
    }

    // Refusals are returned as structured errors instead of a banner.
    fn refused(&mut self, _banner: String) {}

    fn created_script(&mut self, rel: &str, source: &str, wrote_disk: bool) {
        self.scripts.drafts_mut().created(rel, source, wrote_disk);
    }

    fn relocated(
        &mut self,
        old: &str,
        new: &str,
        kind: ProjectItemKind,
        restrict: Option<&[MapReferences]>,
    ) -> Vec<MapReferences> {
        self.scripts.drafts_mut().relocated(old, new);
        self.prefab_drafts.relocated(old, new);
        #[cfg(not(target_family = "wasm"))]
        self.prefabs.relocate_project_prefab(old, new);
        if kind == ProjectItemKind::MapScene && self.active_map() == old {
            self.hosted_map_moved(new);
        }
        let map = self.active_map();
        let Some(restrict) = file_ops::restriction(restrict, &map) else {
            return Vec::new();
        };
        self.gesture = self.gesture.wrapping_add(1);
        let (updated, failed) = file_ops::point_script_references(
            &mut self.doc,
            &mut self.history,
            &self.registry,
            &self.prefabs,
            old,
            new,
            restrict,
            self.gesture,
        );
        for (entity, error) in failed {
            self.file_warnings.push(json!({
                "entity": entity.to_string(),
                "map": map,
                "message": format!("Entity {entity} still points at `{old}`: {error}. Set its script by hand."),
            }));
        }
        vec![MapReferences {
            map,
            entities: updated,
            disk: None,
        }]
    }

    fn removed(&mut self, rel: &str) {
        self.scripts.drafts_mut().removed(rel);
        // As Studio closes the prefab's tab.
        self.prefab_drafts.close(rel);
    }

    fn restored(&mut self, rel: &str, script_source: Option<String>) {
        if let Some(source) = script_source {
            self.scripts.drafts_mut().restored(rel, source);
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ScriptPath {
    path: String,
}

/// `text`'s length and SHA-256, as decimal and hex strings: a length is fixed-width (`u64`)
/// on the wire and a decimal string, as revisions are.
fn measured(text: &str) -> Result<Value, Value> {
    let bytes = u64::try_from(text.len()).map_err(|_| {
        failure(
            "script_unloadable",
            "The script's length does not fit 64 bits.",
            "path",
            "Choose a smaller script.",
        )
    })?;
    Ok(json!({"text": text, "bytes": bytes.to_string(),
        "sha256": engine_core::digest::sha256_hex(text.as_bytes())}))
}

impl Session {
    /// A script's text as Studio's Script view opens it ([`engine_sprite::project_checks::open_script`]):
    /// the file and, when Studio would load one, the unsaved source of its crash-recovery copy,
    /// plus the `draft` the session holds for it, which `script_edit` changes. The first read
    /// opens the draft, as Studio's load does: from the file, with a recovered source as an
    /// unsaved, undoable edit. Disk is untouched. While Studio hosts the map, these are its
    /// Script view's own drafts, lent with the map.
    pub(super) fn script_read(&mut self, args: Value) -> ToolResult {
        let a: ScriptPath = arguments(args)?;
        let path = a.path.replace('\\', "/");
        let held = self.scripts.drafts().documents.contains_key(&path);
        if !held
            && !path.to_ascii_lowercase().ends_with(".pscript")
            && !self.attached_scripts().contains(&path)
        {
            return Err(failure(
                "not_a_script",
                format!(
                    "`{path}` is not a script: scripts are `.pscript` files or files the open map's behaviors name."
                ),
                "path",
                "Choose a path project_files lists with kind `script`, or a behavior's asset.",
            ));
        }
        let opened = engine_sprite::project_checks::open_script(&self.root, &path)
            .map_err(|r| failure(r.code, r.message, "path", r.hint));
        let mut out = match &opened {
            Ok(opened) => {
                let mut out = measured(&opened.text)?;
                out["recovered"] = match &opened.recovered {
                    Some(source) => measured(source)?,
                    None => Value::Null,
                };
                out
            }
            // A draft the session holds is read whatever became of its file.
            Err(problem) if held => {
                json!({"text": null, "bytes": null, "sha256": null, "recovered": null,
                    "file_problem": problem})
            }
            Err(problem) => return Err(problem.clone()),
        };
        out["path"] = json!(path);
        if let (false, Ok(opened)) = (held, &opened) {
            self.scripts.drafts_mut().hold_read(
                &self.root,
                &path,
                &opened.text,
                opened.recovered.clone(),
            );
        }
        let file = opened.as_ref().ok().map(|o| o.text.as_str());
        let doc = &self.scripts.drafts().documents[&path];
        out["draft"] = crate::script::draft_json(doc, file)?;
        out["triggers"] = crate::script::triggers_json(self.scripts.drafts(), doc);
        Ok(out)
    }

    /// `prefab_edit`: one op on a prefab draft `prefab_read` opened, through the edit path
    /// Studio's prefab tab uses; while Studio hosts the map, on Studio's own drafts. A save or reload makes
    /// the file's prefab the map's defaults, as Studio's does.
    pub(super) fn prefab_edit(
        &mut self,
        args: Value,
        tier: engine_scene::tier::Tier,
    ) -> ToolResult {
        let writable = self.writable();
        let edited = crate::prefab::edit(
            &mut self.prefab_drafts,
            &self.registry,
            &self.root,
            args,
            writable,
        )?;
        if edited.refresh_defaults
            && let Some(path) = edited.result["path"].as_str()
            && let Some(draft) = self.prefab_drafts.get(path)
        {
            self.prefabs
                .register_project_draft(path, draft.saved().clone());
        }
        if let Some(label) = &edited.label {
            self.record("prefab_edit", label, tier);
        }
        Ok(edited.result)
    }

    /// `script_edit`: one op on a script draft `script_read` opened, through the edit path
    /// Studio's Script view uses; while Studio hosts the map, on Studio's own drafts.
    pub(super) fn script_edit(
        &mut self,
        args: Value,
        tier: engine_scene::tier::Tier,
    ) -> ToolResult {
        let writable = self.writable();
        let root = self.root.clone();
        let open = |rel: &str| {
            engine_sprite::project_checks::open_script(&root, rel)
                .map(|o| o.text)
                .map_err(|r| failure(r.code, r.message, "path", r.hint))
        };
        let edited = crate::script::edit(&mut self.scripts, &root, args, writable, &open)?;
        if let Some(label) = &edited.label {
            self.record("script_edit", label, tier);
        }
        Ok(edited.result)
    }

    /// The scripts the open map's behaviors name, as validation finds them
    /// ([`engine_scene::preview::script_problems`]): Studio's Inspector opens these whatever
    /// their extension.
    fn attached_scripts(&self) -> std::collections::BTreeSet<String> {
        let mut used = std::collections::BTreeSet::new();
        engine_scene::preview::script_problems(
            &self.doc,
            &self.registry,
            &self.prefabs,
            &mut |found| {
                used.clone_from(found);
                std::collections::BTreeMap::new()
            },
            &mut Vec::new(),
        );
        used
    }

    pub(super) fn project_files(&self, args: Value) -> ToolResult {
        let a: List = arguments(args)?;
        let limit = match a.limit {
            None => 256,
            Some(n) => usize::try_from(n)
                .ok()
                .filter(|n| (1..=MAX_PAGE).contains(n))
                .ok_or_else(|| {
                    failure(
                        "invalid_limit",
                        format!("Page size must be 1..{MAX_PAGE}"),
                        "limit",
                        "Choose a smaller page.",
                    )
                })?,
        };
        let mut page = self
            .files
            .entries
            .values()
            .filter(|e| a.after.as_ref().is_none_or(|after| &e.rel_path > after));
        let entries: Vec<Value> = page
            .by_ref()
            .take(limit)
            .map(|e| {
                json!({
                    "path": e.rel_path,
                    "kind": kind_name(e.kind),
                    "folder": e.parent_folder,
                    "missing": e.is_missing,
                    "prefab": e.placeable_prefab,
                    // The space of the maps a prefab is for, when it is not 2D.
                    "space": e.placeable_prefab.as_deref().and_then(|id| self.prefabs.get(id))
                        .and_then(|prefab| prefab.space().ok())
                        .filter(|space| *space == engine_scene::document::Space::ThreeD),
                    "library_version": e.library_version,
                })
            })
            .collect();
        let next_after = page
            .next()
            .and(entries.last())
            .map(|last| last["path"].clone());
        let notes: Vec<Value> = self
            .files
            .scan_notes
            .iter()
            .map(|n| json!({"code": n.code, "path": n.rel_path, "detail": n.detail}))
            .collect();
        Ok(json!({
            "map_creation": engine_scene::ComponentRegistry::map_creation_schema(),
            "behavior_templates": behavior_templates(),
            "entries": entries,
            "next_after": next_after,
            "scan_notes": notes,
            "undo": file_ops::describe_undo(&self.files),
            "revision": self.history.revision().to_string(),
        }))
    }

    pub(super) fn project_file_edit(&mut self, args: Value) -> ToolResult {
        let a = Edit::parse(args)?;
        if !a.dry_run {
            self.require_writer()?;
        }
        self.require_revision(&a.expected_revision)?;
        if !a.dry_run && a.changes_map_files(&self.files) {
            self.check_lease(false)?;
        }
        // A retained map has a real history, even though it is no longer lent
        // to the Files command. Never rewrite it behind that history's back.
        if let Some(map) = self.retained_path() {
            let impact = if matches!(a.op, Op::Trash) {
                crate::embed::lease_file_impact(
                    self,
                    &map,
                    Some(required(a.path.as_ref(), "path")?),
                    None,
                )
            } else {
                file_impact(self, &map, &a)?
            };
            if impact.is_some() {
                return Err(super::document::retained_busy(&map));
            }
        }
        let open_map = self.active_map();
        if matches!(a.op, Op::Trash) && (self.present.is_some() || self.is_lent()) {
            check_shared_trash(
                self,
                &open_map,
                required(a.path.as_ref(), "path")?,
                "Save changes and stop patina-mcp --host by closing its standard input before trashing the map, or trash another file.",
            )?;
        } else if !a.dry_run
            && !self.lease_info().is_null()
            && let Some(replacing) = file_impact(self, &open_map, &a)?
        {
            self.check_lease(replacing)?;
        }
        self.file_warnings.clear();
        let (label, mut out) = file_action(self, &a, &open_map)?;
        let warnings = std::mem::take(&mut self.file_warnings);
        let revision = self.history.revision();
        Ok(self.finish_file_action(&a, label, &mut out, warnings, revision))
    }

    /// `project_file_edit` while another program lends this session its map, between lends:
    /// the action runs against that program's project ([`LentFiles`]), as its own Files panel
    /// runs it, so the maps, scripts and prefabs it holds open follow. Changes to the maps it
    /// holds are recorded under this client's name.
    pub(crate) fn project_file_edit_lent(
        &mut self,
        args: Value,
        files: &mut dyn LentFiles,
    ) -> ToolResult {
        let a = Edit::parse(args)?;
        if !a.dry_run {
            self.require_writer()?;
        }
        self.require_revision_in(files.history(), &a.expected_revision)?;
        if !a.dry_run && a.changes_map_files(files.files().files()) {
            self.check_lease(false)?;
        }
        let open_map = self.active_map();
        // What the action would take out of the project: a trashed file or folder, or the
        // script an Undo File Action of its creation deletes.
        let removes = match a.op {
            Op::Trash => a.path.as_deref().map(|p| p.trim().replace('\\', "/")),
            Op::Undo => match files.files().files().file_undo_stack.last() {
                Some(
                    FileUndoRecord::Created { rel_path, .. }
                    | FileUndoRecord::CreatedMap { rel_path, .. },
                ) => Some(rel_path.clone()),
                _ => None,
            },
            _ => None,
        };
        if let Some(removed) = removes {
            let within = |p: &str| {
                p == removed
                    || p.strip_prefix(removed.as_str())
                        .is_some_and(|rest| rest.starts_with('/'))
            };
            check_shared_trash(
                files.files(),
                &open_map,
                &removed,
                "Ask the person to stop sharing it first, or trash another file.",
            )?;
            // Studio would close the tab, and with it anything unsaved there; the person's own
            // Trash asks first, an agent cannot.
            let open = files
                .files()
                .files()
                .open_tabs
                .iter()
                .map(|t| t.canonical_path().to_owned())
                .find(|t| within(t));
            if let Some(open) = open {
                return Err(failure(
                    "file_open_in_studio",
                    format!(
                        "`{open}` is open in a Studio tab; removing it would close the tab and anything unsaved in it"
                    ),
                    "path",
                    "Ask the person to save and close that tab first, or choose another file.",
                ));
            }
        }
        if !a.dry_run
            && !self.lease_info().is_null()
            && let Some(replacing) = file_impact(files.files(), &open_map, &a)?
        {
            self.check_lease(replacing)?;
        }
        let guard = ActorGuard(files);
        guard.0.set_actor(&self.actor);
        let host = guard.0.files();
        let selected = host.files().selected_row_key.clone();
        let mut agent = AgentFiles {
            inner: host,
            warnings: Vec::new(),
        };
        let done = file_action(&mut agent, &a, &open_map);
        let AgentFiles { inner, warnings } = agent;
        // The person's selection in the Files panel stays theirs.
        inner.files_mut().selected_row_key = selected;
        drop(guard);
        let (label, mut out) = done?;
        // A rename or move of the shared map, or an undo of one, moved the map in the program:
        // the session follows it there.
        let held = files
            .shared_map()
            .ok_or_else(|| super::document::changed(&open_map))?;
        if held != open_map {
            self.hosted_map_moved(&held);
        }
        let revision = files.history().revision();
        Ok(self.finish_file_action(&a, label, &mut out, warnings, revision))
    }

    /// The fields every `project_file_edit` answer has, and its audit record.
    fn finish_file_action(
        &mut self,
        a: &Edit,
        label: &str,
        out: &mut Value,
        warnings: Vec<Value>,
        revision: u64,
    ) -> Value {
        let tier = if let Op::Map(command) = &a.op {
            command.tier()
        } else if matches!(a.op, Op::Trash) {
            engine_scene::tier::of_change("file.trash")
        } else {
            engine_scene::tier::Tier::Write
        };
        out["dry_run"] = json!(a.dry_run);
        out["tier"] = json!(tier.as_str());
        out["warnings"] = json!(warnings);
        out["scene"] = json!(self.active_map());
        out["revision"] = json!(revision.to_string());
        if !a.dry_run {
            self.record_at(revision, "project_file_edit", label, tier);
            if let Op::Map(command) = &a.op
                && let Some(entry) = self.audit.back_mut()
            {
                entry["command"] = json!(command.id());
                entry["path"] = out["path"].clone();
            }
        }
        out.take()
    }
}

/// Removing the shared map or a containing folder stays forbidden after a lease ends.
fn check_shared_trash(
    host: &mut dyn ProjectFileHost,
    map: &str,
    path: &str,
    hint: &str,
) -> Result<(), Value> {
    if crate::embed::lease_file_impact(host, map, Some(path), None).is_some() {
        return Err(failure(
            "file_is_shared_map",
            format!("The shared map `{map}` cannot be trashed while sharing is active."),
            "path",
            hint,
        ));
    }
    Ok(())
}

fn file_impact(host: &mut dyn ProjectFileHost, map: &str, a: &Edit) -> Result<Option<bool>, Value> {
    use crate::embed::lease_file_impact;
    match a.op {
        // Trash of the shared map is always refused by check_shared_trash.
        Op::Create | Op::Trash | Op::Map(_) => Ok(None),
        Op::Undo => Ok(lease_file_impact(host, map, None, None)),
        Op::Rename | Op::Move => {
            let old = required(a.path.as_ref(), "path")?;
            let new = if matches!(a.op, Op::Rename) {
                file_ops::rename_target(old, required(a.new_name.as_ref(), "new_name")?)
                    .map_err(|e| refusal(&e, "new_name"))?
            } else {
                file_ops::move_target(old, required(a.folder.as_ref(), "folder")?)
                    .map_err(|e| refusal(&e, "folder"))?
            };
            Ok(lease_file_impact(host, map, Some(old), Some(&new)))
        }
    }
}

/// Runs file action `a` against `host`, `open_map` being the map the answer lists references
/// in first. Returns the audit label and the answer's own fields.
fn file_action<H: ProjectFileHost + ?Sized>(
    host: &mut H,
    a: &Edit,
    open_map: &str,
) -> Result<(&'static str, Value), Value> {
    let template = template_for(a)?;
    Ok(match a.op {
        Op::Map(ref command) => maps::create(host, command, a.dry_run)?,
        Op::Create if creates_prefab(a) => {
            let path = required(a.path.as_ref(), "path")?;
            let space = a.space.unwrap_or(Space::TwoD);
            let made =
                prefabs::create(host, path, space, a.dry_run).map_err(|e| refusal(&e, "path"))?;
            (
                "Create prefab",
                json!({"path": made.path, "prefab_id": made.prefab_id, "space": space}),
            )
        }
        Op::Create => {
            let path = required(a.path.as_ref(), "path")?;
            let norm = file_ops::new_script_path(path).map_err(|e| refusal(&e, "path"))?;
            if a.dry_run {
                file_ops::check_create_script(host, &norm).map_err(|e| refusal(&e, "path"))?;
            } else {
                let source = template.template_source();
                file_ops::create_script(host, path, source).map_err(|e| refusal(&e, "path"))?;
            }
            (
                "Create script",
                json!({"path": norm, "template": template.slug()}),
            )
        }
        Op::Rename | Op::Move => {
            let path = required(a.path.as_ref(), "path")?;
            let (target, arg) = if matches!(a.op, Op::Rename) {
                let name = required(a.new_name.as_ref(), "new_name")?;
                (file_ops::rename_target(path, name), "new_name")
            } else {
                let folder = required(a.folder.as_ref(), "folder")?;
                (file_ops::move_target(path, folder), "folder")
            };
            let new = target.map_err(|e| refusal(&e, arg))?;
            let old = path.trim().replace('\\', "/");
            let found = if old == new {
                ScriptReferences::default()
            } else if a.dry_run {
                file_ops::check_relocate(host, &old, &new).map_err(|e| refusal(&e, arg))?;
                file_ops::preview_references(host, &old, &new).map_err(|e| refusal(&e, arg))?
            } else {
                file_ops::rename_or_move(host, &old, &new).map_err(|e| refusal(&e, arg))?;
                match host.files().file_undo_stack.last() {
                    Some(engine_scene::project_files::FileUndoRecord::RenamedOrMoved {
                        references,
                        prefabs,
                        recovery,
                        ..
                    }) => ScriptReferences {
                        maps: references.clone(),
                        prefabs: prefabs.clone(),
                        recovery: recovery.clone(),
                    },
                    _ => ScriptReferences::default(),
                }
            };
            let (refs, maps, prefabs, recovery) = listed(open_map, &found);
            (
                "Move or rename file",
                json!({"path": old, "new_path": new, "references": refs, "maps": maps,
                    "prefabs": prefabs, "recovery": recovery}),
            )
        }
        Op::Trash => {
            let path = required(a.path.as_ref(), "path")?;
            let norm = path.trim().replace('\\', "/");
            if a.dry_run {
                file_ops::check_trash(host, &norm).map_err(|e| refusal(&e, "path"))?;
            } else {
                file_ops::trash(host, &norm).map_err(|e| refusal(&e, "path"))?;
            }
            let kept = host.has_dependents(&norm);
            (
                "Move file to Trash",
                json!({"path": norm, "kept_as_missing": kept}),
            )
        }
        Op::Undo => {
            let summary = if a.dry_run {
                file_ops::maps::check_undo(host).map_err(|e| refusal(&e, "op"))?;
                file_ops::describe_undo(host.files())
            } else {
                file_ops::undo(host).map_err(|e| refusal(&e, "op"))?
            };
            ("Undo file action", json!({"summary": summary}))
        }
    })
}

/// Sets the lending program's histories back to its own actor however the action ends.
struct ActorGuard<'a>(&'a mut dyn LentFiles);

impl Drop for ActorGuard<'_> {
    fn drop(&mut self) {
        self.0.set_actor(engine_scene::actor::STUDIO);
    }
}

/// The lending program's project, as an agent's file action uses it: a refusal is the agent's
/// structured error rather than the program's banner, a created script is not opened in the
/// program's window, and an entity whose reference could not be re-pointed is a warning in the
/// agent's answer.
struct AgentFiles<'a> {
    inner: &'a mut dyn ProjectFileHost,
    warnings: Vec<Value>,
}

impl ProjectFileHost for AgentFiles<'_> {
    fn files(&self) -> &ProjectExplorerState {
        self.inner.files()
    }
    fn files_mut(&mut self) -> &mut ProjectExplorerState {
        self.inner.files_mut()
    }
    fn active_map(&self) -> String {
        self.inner.active_map()
    }
    fn retained_map(&self) -> Option<String> {
        self.inner.retained_map()
    }
    fn trash_would_lose_edits(&self, rel: &str) -> bool {
        self.inner.trash_would_lose_edits(rel)
    }
    fn script_source(&self, rel: &str) -> Option<String> {
        self.inner.script_source(rel)
    }
    fn has_dependents(&self, rel: &str) -> bool {
        self.inner.has_dependents(rel)
    }
    fn held_maps(&self, script: &str) -> Vec<MapReferences> {
        self.inner.held_maps(script)
    }
    fn script_drafts(&mut self) -> Option<&mut dyn engine_scene::drafts::ScriptTrash> {
        self.inner.script_drafts()
    }

    fn prefab_drafts(&mut self) -> Option<&mut engine_scene::drafts::PrefabDrafts> {
        self.inner.prefab_drafts()
    }
    fn held_prefabs(&self, script: &str) -> Vec<(String, bool)> {
        self.inner.held_prefabs(script)
    }
    fn relocated_prefabs(
        &mut self,
        old: &str,
        new: &str,
        restrict: Option<&[engine_scene::project_files::PrefabReferences]>,
    ) -> Vec<String> {
        self.inner.relocated_prefabs(old, new, restrict)
    }
    fn prefab_registry(&mut self) -> Option<&mut engine_scene::PrefabRegistry> {
        self.inner.prefab_registry()
    }
    fn held_prefab_users(&self, id: &str) -> Vec<String> {
        self.inner.held_prefab_users(id)
    }
    fn reload_prefabs(&mut self) {
        self.inner.reload_prefabs();
    }
    // The agent gets the refusal as a structured error.
    fn refused(&mut self, _banner: String) {}
    fn created_script(&mut self, rel: &str, source: &str, wrote_disk: bool) {
        // On disk, the program loads it when the person opens it; otherwise it only exists in
        // the program, which keeps it as its own Files panel's would.
        if !wrote_disk {
            self.inner.created_script(rel, source, wrote_disk);
        }
    }
    fn relocated(
        &mut self,
        old: &str,
        new: &str,
        kind: ProjectItemKind,
        restrict: Option<&[MapReferences]>,
    ) -> Vec<MapReferences> {
        // The entities the program holds now that the action re-points: every held reference,
        // or (undoing a rename) those the rename re-pointed in a map still held.
        let wanted: Vec<MapReferences> = self
            .inner
            .held_maps(old)
            .into_iter()
            .filter_map(|m| match restrict {
                None => Some(m),
                Some(only) => only
                    .iter()
                    .find(|r| r.map == m.map && r.disk.is_none())
                    .map(|r| MapReferences {
                        entities: m
                            .entities
                            .iter()
                            .copied()
                            .filter(|e| r.entities.contains(e))
                            .collect(),
                        ..m
                    }),
            })
            .collect();
        let done = self.inner.relocated(old, new, kind, restrict);
        for want in &wanted {
            let pointed = done.iter().find(|m| m.map == want.map);
            for entity in &want.entities {
                if !pointed.is_some_and(|m| m.entities.contains(entity)) {
                    self.warnings.push(json!({
                        "entity": entity.to_string(),
                        "map": want.map,
                        "message": format!("Entity {entity} still points at `{old}`. Set its script by hand."),
                    }));
                }
            }
        }
        done
    }
    fn removed(&mut self, rel: &str) {
        self.inner.removed(rel);
    }
    fn restored(&mut self, rel: &str, script_source: Option<String>) {
        self.inner.restored(rel, script_source);
    }
}
