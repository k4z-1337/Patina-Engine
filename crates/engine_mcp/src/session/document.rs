//! One shared map at a time. The host, project drafts and writer stay put.
//! A switch is reversed by opening the previous map, never by file undo.
use super::{
    Disk, MapPaths, Session, Tier, ToolResult, arguments, failure, hosted_by_studio, read_scene,
};
use crate::{
    embed::{LentFiles, MapTarget, OpenedMap},
    shared::Binding,
};
use engine_scene::{SceneDocument, SceneSdkError, UndoStack};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    mem,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Open {
    #[serde(rename = "op")]
    _op: OpenOp,
    expected_revision: String,
    dry_run: bool,
    path: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum OpenOp {
    Open,
}

/// Exactly one return history in a standalone session. Studio owns its own tabs.
pub(super) struct Retained {
    relative: PathBuf,
    opened: PathBuf,
    path: PathBuf,
    doc: SceneDocument,
    history: UndoStack,
    viewport: Box<engine_scene::viewport::Viewport>,
    baseline: String,
}

fn problem(code: &str, path: &str, expected: &str, actual: &str, hint: &str) -> Value {
    let mut error = failure(code, actual, path, hint);
    error["expected"] = json!(expected);
    error["actual"] = json!(actual);
    error
}

pub(super) fn retained_busy(path: &str) -> Value {
    problem(
        "document_busy",
        path,
        "retained history preserved",
        "The previous map still has a live history",
        "Open that map again or finish this session before replacing the history.",
    )
}

fn invalid(path: &str) -> Value {
    problem(
        "document_invalid",
        path,
        "saved project map up to 32 MiB",
        "Missing, inaccessible or invalid scene",
        "Choose a regular *.scene.json file inside this project and validate its tile chunks.",
    )
}

pub(super) fn changed(path: &str) -> Value {
    problem(
        "document_changed",
        path,
        "same project file",
        "The map path changed",
        "Check project_files and restore the original file or reopen the project.",
    )
}

fn external(path: &str) -> Value {
    problem(
        "external_change",
        path,
        "unchanged saved bytes",
        "The map changed on disk",
        "Review the external change before reopening the project.",
    )
}

impl Session {
    pub(crate) fn set_binding(&mut self, binding: Option<Binding>) {
        self.binding = binding;
    }

    pub(crate) fn check_binding(&self) -> Result<(), Value> {
        self.binding.as_ref().map_or(Ok(()), Binding::check_current)
    }

    pub(super) fn retained_uses_script(&self, script: &str) -> bool {
        self.retained.as_ref().is_some_and(|m| {
            !engine_scene::file_ops::script_dependents(
                &m.doc,
                &self.registry,
                &self.prefabs,
                script,
            )
            .is_empty()
        })
    }

    pub(super) fn retained_path(&self) -> Option<String> {
        self.retained
            .as_ref()
            .map(|m| m.relative.to_string_lossy().replace('\\', "/"))
    }

    /// The retained map, when one of its entities is made from prefab `id`.
    pub(super) fn retained_prefab_user(&self, id: &str) -> Option<String> {
        self.retained
            .as_ref()
            .filter(|m| engine_scene::file_ops::prefabs::uses_prefab(&m.doc, id))
            .and_then(|_| self.retained_path())
    }

    pub(crate) fn check_retained_upgrade(&self) -> Result<(), Value> {
        if let Some(path) = self.retained_path() {
            return Err(retained_busy(&path));
        }
        Ok(())
    }

    pub(crate) fn studio_open(
        &mut self,
        binding: Binding,
        files: &mut dyn LentFiles,
        args: Value,
    ) -> ToolResult {
        // The most recent bridge's narrowed grant and actor do not belong to the person.
        let actor = mem::replace(&mut self.actor, engine_scene::actor::STUDIO.to_owned());
        let grant = mem::replace(
            &mut self.grant,
            crate::Permissions {
                write: true,
                execute: false,
            },
        );
        self.binding = Some(binding);
        let result = self.open_document(args, Some(files));
        self.opened_target = None;
        self.binding = None;
        self.actor = actor;
        self.grant = grant;
        result
    }

    pub(super) fn open_document(
        &mut self,
        args: Value,
        files: Option<&mut dyn LentFiles>,
    ) -> ToolResult {
        if self.is_lent() && files.is_none() {
            return Err(hosted_by_studio(
                "project_file_edit",
                "This host lends only one map.",
            ));
        }
        let Open {
            expected_revision,
            dry_run,
            path,
            ..
        } = arguments(args)?;
        if !dry_run {
            self.require_writer()?;
        }
        let from = self.scene_path();
        if !self.opened_unchanged()
            || files.as_ref().is_some_and(|f| {
                !f.shared_map().is_some_and(|key| {
                    MapPaths::check(&self.root, Path::new(&key))
                        .is_ok_and(|held| held.path == self.path)
                })
            })
        {
            return Err(changed(&from));
        }
        let history = files.as_ref().map_or(&self.history, |f| f.history());
        let current = self.require_revision_in(history, &expected_revision)?;
        let requested = Path::new(&path);
        // Never publish a key that names a different file when a bridge
        // interprets it as a slash-separated project path.
        let resolve = |root: &Path, spelling: &Path| {
            let key = engine_scene::project_path::plain_rel(spelling)?;
            engine_scene::project_path::validate_rel(&key).ok()?;
            MapPaths::check(root, spelling).ok()
        };
        let mut paths = resolve(&self.root, requested).ok_or_else(|| invalid("path"))?;
        if !paths.path.is_file() {
            return Err(invalid("path"));
        }
        if paths.path == self.path {
            return Ok(
                json!({"command":"document.open","scene":from,"changed":false,"dry_run":dry_run,
                "dirty":history.is_dirty() || files.as_ref().is_some_and(|f| f.has_map_drafts()),"revision":current.to_string(),"origin":history.origin().to_string(),"tier":Tier::Write}),
            );
        }
        // Flush the real outgoing history before a lender or exchange can replace it.
        if !dry_run
            && let Some(feed) = &mut self.events
            && feed.collect(history).is_none()
        {
            self.events = None;
        }
        let dirty = history.is_dirty();
        let gesture = history.has_live_gesture();
        self.check_lease(true)?;
        if dirty {
            return Err(problem(
                "document_dirty",
                &from,
                "saved outgoing map",
                "The current map has unsaved changes",
                "Save it explicitly and retry with the current revision.",
            ));
        }
        if gesture || self.play_pair.running() {
            return Err(problem(
                "document_busy",
                &from,
                "idle map",
                "Play or a gesture is in progress",
                "Stop Play and finish gestures before switching maps.",
            ));
        }

        // Keep the spelling a held map uses for recovery and saving. Never
        // replace an existing document from disk, even if the bytes match.
        let held = if let Some(old) = &self.retained {
            if old.path != paths.path {
                return Err(retained_busy(&old.relative.to_string_lossy()));
            }
            Some(old.opened.clone())
        } else {
            files.as_ref().and_then(|f| f.held_map(&paths.path))
        };
        if let Some(held) = held {
            let key = held.strip_prefix(&self.root).map_err(|_| changed("path"))?;
            let original = resolve(&self.root, key).ok_or_else(|| changed("path"))?;
            if original.path != paths.path {
                return Err(changed("path"));
            }
            paths = original;
        }
        let to = paths.relative.to_string_lossy().replace('\\', "/");
        let baseline = read_scene(&paths.path).map_err(|_| invalid(&to))?;
        if self
            .retained
            .as_ref()
            .is_some_and(|m| m.baseline != baseline)
        {
            return Err(external(&to));
        }
        let refused = |e: SceneSdkError| match &e {
            // The space refusal says what the map is, so it is not reported as unreadable.
            SceneSdkError::Space(space) => {
                let mut error = super::space_refused(space);
                error["map"] = json!(to);
                error
            }
            _ => invalid(&to),
        };
        let doc = SceneDocument::from_json(&baseline).map_err(refused)?;
        engine_scene::document::check_map_opens(&doc).map_err(refused)?;

        // Recheck both spellings and both files after the potentially slow parse.
        if !self.opened_unchanged() || !self.path.is_file() {
            return Err(changed(&from));
        }
        let outgoing = read_scene(&self.path).map_err(|_| external(&from))?;
        if matches!(&self.disk, Disk::Baseline { bytes, .. } if *bytes != outgoing) {
            return Err(external(&from));
        }
        for spelling in [requested, &paths.relative] {
            if !MapPaths::check(&self.root, spelling)
                .is_ok_and(|again| again.path == paths.path && again.path.is_file())
            {
                return Err(changed(&to));
            }
        }
        if read_scene(&paths.path).map_err(|_| external(&to))? != baseline {
            return Err(external(&to));
        }

        let binding = self.binding.clone();
        let commit = || {
            let next = if let Some(files) = files {
                let next = files.open_map(
                    MapTarget {
                        path: &paths.opened,
                        relative: &to,
                        doc,
                        bytes: baseline.as_bytes(),
                        outgoing: outgoing.as_bytes(),
                    },
                    dry_run,
                )?;
                if !dry_run {
                    self.opened_target = Some((to.clone(), next.origin));
                    self.relative = paths.relative;
                    self.opened = paths.opened;
                    self.path = paths.path;
                }
                next
            } else if dry_run {
                OpenedMap {
                    origin: 0,
                    revision: current,
                    dirty: false,
                }
            } else {
                self.exchange(paths, doc, baseline)?
            };
            Ok((to.clone(), next))
        };
        let next = match binding {
            Some(binding) => binding.switch(dry_run, commit)?,
            None => commit()?.1,
        };
        if !dry_run {
            if let Some(feed) = &mut self.events
                && feed.switched(&self.actor, &to, next.revision).is_none()
            {
                self.events = None;
            }
            self.retries.clear();
            self.playtest.clear();
            self.play_cost = None;
            self.ai.clear();
            self.debugger = Default::default();
            self.play_pair = Default::default();
            self.file_warnings.clear();
            self.record_at(next.revision, "project_file_edit", "Open map", Tier::Write);
            if let Some(entry) = self.audit.back_mut() {
                entry["command"] = json!("document.open");
                entry["from"] = json!(from);
                entry["to"] = json!(to);
            }
        }
        let mut result = json!({"command":"document.open","scene":to,"changed":true,"dry_run":dry_run,
            "dirty":next.dirty,"revision":if dry_run { current } else { next.revision }.to_string(),"tier":Tier::Write});
        if !dry_run {
            result["origin"] = json!(next.origin.to_string());
            result["recovery"] = self.recovery();
        }
        let field = if dry_run { "would_reset" } else { "reset" };
        result[field] = json!(["debugger", "playtest", "ai"]);
        Ok(result)
    }

    fn exchange(
        &mut self,
        paths: MapPaths,
        doc: SceneDocument,
        baseline: String,
    ) -> Result<OpenedMap, Value> {
        let Disk::Baseline { bytes, viewport } = &mut self.disk else {
            return Err(changed("session"));
        };
        let mut fresh = None;
        let other = if let Some(old) = self.retained.as_mut() {
            old
        } else {
            fresh.insert(Box::new(Retained {
                relative: paths.relative,
                opened: paths.opened,
                path: paths.path,
                doc,
                // Give the second map its own origin. As for a new Studio tab,
                // the checked rebind below still guards revision exhaustion.
                history: UndoStack::new().continuing(),
                viewport: Box::default(),
                baseline,
            }))
        };
        // All fallible work ends here. In particular a failed revision bump
        // cannot consume the retained map, or alter either undo stack.
        let revision = other.history.rebind_revision().map_err(|_| {
            problem(
                "document_busy",
                "revision",
                "available revision",
                "Revision exhausted",
                "Start a new session.",
            )
        })?;
        other.history.set_actor(&self.actor);
        mem::swap(&mut self.relative, &mut other.relative);
        mem::swap(&mut self.opened, &mut other.opened);
        mem::swap(&mut self.path, &mut other.path);
        mem::swap(&mut self.doc, &mut other.doc);
        mem::swap(&mut self.history, &mut other.history);
        mem::swap(viewport, &mut other.viewport);
        mem::swap(bytes, &mut other.baseline);
        if self.retained.is_none() {
            self.retained = fresh;
        }
        Ok(OpenedMap {
            origin: self.history.origin(),
            revision,
            dirty: self.history.is_dirty(),
        })
    }
}
