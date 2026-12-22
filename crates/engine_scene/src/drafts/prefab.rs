//! Prefab drafts: the prefab files an editor has open, with their unsaved edits and undo.
//!
//! Studio's prefab tab and an MCP session's `prefab_edit` change a held prefab only through
//! [`PrefabDrafts::apply`], which checks the edit against the component registry, refuses a
//! stale revision, can preview it as a dry run, and records one undo entry per edit (or per
//! gesture, for Studio's drags). [`PrefabDrafts::save`] writes a draft only over the file it
//! was read from. Drafts are in-memory state of the process that holds them.
use crate::registry::FieldRefusal;
use crate::{ComponentRegistry, PrefabDocument, SceneSdkError};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// How many undo entries one prefab draft keeps; the oldest goes first.
pub const PREFAB_UNDO_LIMIT: usize = 128;

/// The largest prefab file a draft is opened from, in bytes: the limit file actions and the
/// project's prefab loader read prefabs under ([`crate::file_ops::MAX_REFERENCE_MAP_BYTES`]).
pub const MAX_PREFAB_BYTES: u64 = crate::file_ops::MAX_REFERENCE_MAP_BYTES;

/// The largest prefab an edit may make, in bytes of the JSON its save writes: the limit a
/// crash-recovery copy is read back under, so every unsaved prefab can be recovered.
pub const MAX_PREFAB_EDIT_BYTES: u64 = crate::document::MAX_DRAFT_RECOVERY_BYTES;

/// Hands out prefab draft revisions for every held prefab in this process, so a revision from a
/// draft that was closed and opened again is never taken for the new one's. In memory only:
/// never saved, sent as anything but a decimal string, hashed or simulated.
static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);

/// The next draft revision. The clock never wraps: once it reaches `u64::MAX` it stays there,
/// and [`PrefabDrafts::apply`] refuses further edits (`prefab_revision_exhausted`).
fn next_revision() -> u64 {
    NEXT_REVISION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |r| r.checked_add(1))
        .unwrap_or(u64::MAX)
}

fn revisions_exhausted() -> bool {
    NEXT_REVISION.load(Ordering::Relaxed) == u64::MAX
}

/// One open prefab: the document with its edits, what was last read from or saved to its
/// file, and its undo history.
#[derive(Debug, Clone)]
pub struct PrefabDraft {
    value: PrefabDocument,
    saved: PrefabDocument,
    existed_on_disk: bool,
    /// SHA-256 of the exact file the host opened, reloaded or wrote.
    #[cfg(not(target_family = "wasm"))]
    baseline: Option<[u8; 32]>,
    #[cfg(not(target_family = "wasm"))]
    reload_revision: Option<u64>,
    undo: VecDeque<PrefabDocument>,
    redo: Vec<PrefabDocument>,
    last_group: Option<u64>,
    revision: u64,
    /// The prefab file whose crash-recovery copy this draft last wrote.
    #[cfg(not(target_family = "wasm"))]
    recovery: Option<std::path::PathBuf>,
}

impl PrefabDraft {
    fn new(value: PrefabDocument, existed_on_disk: bool) -> Self {
        Self {
            saved: value.clone(),
            value,
            existed_on_disk,
            #[cfg(not(target_family = "wasm"))]
            baseline: None,
            #[cfg(not(target_family = "wasm"))]
            reload_revision: None,
            undo: VecDeque::new(),
            redo: Vec::new(),
            last_group: None,
            revision: next_revision(),
            #[cfg(not(target_family = "wasm"))]
            recovery: None,
        }
    }

    /// Whether the current revision was adopted from disk by Reload.
    #[cfg(not(target_family = "wasm"))]
    pub fn reloaded(&self) -> bool {
        self.reload_revision == Some(self.revision)
    }

    /// Whether a crash-recovery copy of the draft's unsaved edits exists: read back when it
    /// opened, or written by autosave since.
    #[cfg(not(target_family = "wasm"))]
    pub const fn has_recovery_copy(&self) -> bool {
        self.recovery.is_some()
    }

    /// The prefab with its edits.
    pub const fn value(&self) -> &PrefabDocument {
        &self.value
    }

    /// The prefab as its file was last read or saved.
    pub const fn saved(&self) -> &PrefabDocument {
        &self.saved
    }

    /// The draft's revision: it changes with every change to [`Self::value`].
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether the draft differs from its file.
    pub fn dirty(&self) -> bool {
        self.saved != self.value
    }

    /// How many undo and redo entries the draft holds.
    pub fn history(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }

    /// Whether the draft was read from a file (rather than made from a built-in prefab).
    pub const fn existed_on_disk(&self) -> bool {
        self.existed_on_disk
    }

    /// Records `new` as an edit. One gesture (`group`) is one undo entry.
    fn edit(&mut self, new: PrefabDocument, group: Option<u64>) {
        if self.value == new {
            return;
        }
        if group.is_none() || self.last_group != group {
            if self.undo.len() == PREFAB_UNDO_LIMIT {
                self.undo.pop_front();
            }
            self.undo.push_back(self.value.clone());
        }
        self.value = new;
        self.last_group = group;
        self.redo.clear();
        self.revision = next_revision();
    }

    fn discard(&mut self) {
        self.forget_recovery();
        if self.value != self.saved {
            self.revision = next_revision();
        }
        self.value.clone_from(&self.saved);
        self.undo.clear();
        self.redo.clear();
        self.last_group = None;
    }

    /// Removes the crash-recovery copy this draft wrote, if any: it was saved, discarded or
    /// moved.
    fn forget_recovery(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(file) = self.recovery.take() {
            let _ = std::fs::remove_file(crate::document::autosave_path_for(&file));
        }
    }
}

/// One change to a held prefab, as Studio's prefab tab makes it.
#[derive(Debug, Clone, PartialEq)]
pub enum PrefabOp {
    /// Sets the name shown in the Asset Browser.
    DisplayName(String),
    /// Sets the Asset Browser category.
    Category(String),
    /// Sets the thumbnail, a project-relative image path, or clears it (`None`).
    Thumbnail(Option<String>),
    /// Sets one field of a component the prefab has, checked against the registry.
    Field {
        component: String,
        field: String,
        value: Value,
    },
    /// Turns a rotation field to `[yaw, pitch, roll]` degrees, as Studio's degree fields do
    /// ([`crate::rotation::write_euler_yxz_deg`]). It stores the quaternion.
    Rotation {
        component: String,
        field: String,
        euler_yxz_deg: [f64; 3],
    },
    /// Removes a stored key, even one the registered component no longer declares.
    UnsetField { component: String, field: String },
    /// Adds a registered component the prefab lacks, with its defaults.
    AddComponent(String),
    /// Removes a registered component from the prefab.
    RemoveComponent(String),
    /// Takes back the newest edit.
    Undo,
    /// Puts back the newest edit taken back.
    Redo,
}

/// A refusal, with what an agent or Studio needs to fix it. `PartialEq` only: a typed
/// [`Self::refusal`] carries `f64` parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefabDraftError {
    /// Stable code, such as `prefab_field_invalid`.
    pub code: &'static str,
    /// The reason, in Studio's words.
    pub message: String,
    /// The argument at fault: `path`, `expected_revision`, `component`, `field`, `value`,
    /// `thumbnail` or `op`. For a refusal of the file's own data, a JSON pointer into it.
    pub field: Cow<'static, str>,
    /// What to do about it.
    pub hint: &'static str,
    /// What was expected, when the refusal compares two values. A boxed `str`, so the error
    /// stays small with [`Self::refusal`] beside it.
    pub expected: Option<Box<str>>,
    /// What was found.
    pub actual: Option<Box<str>>,
    /// The typed field refusal behind a `prefab_field_invalid` (an edit's value, or a field a
    /// save checks), when the field's check gave one ([`SceneSdkError::FieldInvalid`]).
    pub refusal: Option<Box<FieldRefusal>>,
}

impl PrefabDraftError {
    fn new(
        code: &'static str,
        message: impl Into<String>,
        field: impl Into<Cow<'static, str>>,
        hint: &'static str,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            field: field.into(),
            hint,
            expected: None,
            actual: None,
            refusal: None,
        }
    }

    /// `self` with the typed refusal `e` carries, if any.
    fn with_refusal(mut self, e: SceneSdkError) -> Self {
        if let SceneSdkError::FieldInvalid(refusal) = e {
            self.refusal = Some(refusal);
        }
        self
    }
}

impl std::fmt::Display for PrefabDraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PrefabDraftError {}

/// What an applied (or previewed) edit did.
#[derive(Debug, Clone)]
pub struct Applied {
    /// Whether the prefab changed.
    pub changed: bool,
    /// The draft after the edit (for a dry run, as it would be).
    pub draft: PrefabDraft,
}

/// What a save did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaveOutcome {
    /// The draft was written (for a dry run, would be).
    Written,
    /// The draft had no unsaved edits; nothing was written.
    Unchanged,
}

impl SaveOutcome {
    /// The outcome as MCP names it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Written => "written",
            Self::Unchanged => "unchanged",
        }
    }
}

/// What opening a prefab found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Opened {
    /// Whether unsaved edits came back from the prefab's crash-recovery copy.
    pub recovered: bool,
}

/// Every prefab an editor holds open, by project-relative path.
#[derive(Debug, Clone, Default)]
pub struct PrefabDrafts {
    drafts: BTreeMap<String, PrefabDraft>,
}

fn not_open(rel: &str) -> PrefabDraftError {
    PrefabDraftError::new(
        "prefab_not_open",
        format!("Prefab `{rel}` is not open."),
        "path",
        "Open it first: prefab_read holds it, as Studio's prefab tab does.",
    )
}

/// The registered component `id` on `doc`, or why an edit may not touch it.
fn known_component<'r>(
    registry: &'r ComponentRegistry,
    doc: &PrefabDocument,
    id: &str,
) -> Result<&'r crate::ComponentDescriptor, PrefabDraftError> {
    if !doc.components.contains_key(id) {
        return Err(PrefabDraftError::new(
            "prefab_component_missing",
            format!("The prefab has no `{id}` component."),
            "component",
            "Add the component first, or name one the prefab has.",
        ));
    }
    registry.get(id).ok_or_else(|| {
        PrefabDraftError::new(
            "prefab_component_unavailable",
            format!(
                "`{id}` comes from a plugin this Patina does not have, so it is kept as it is."
            ),
            "component",
            "Edit it where its plugin is installed.",
        )
    })
}

/// The refusal of an edit no value could make acceptable: of a creation-only field or component
/// ([`crate::registry::EditPolicy`]), or of a component the prefab's space does not use
/// ([`crate::ComponentDescriptor::spaces`]). At the argument `at`, with the value sent, if any.
fn not_editable(e: SceneSdkError, at: &'static str, sent: Option<&Value>) -> PrefabDraftError {
    PrefabDraftError {
        actual: sent.map(|v| v.to_string().into()),
        ..PrefabDraftError::new(
            "prefab_field_invalid",
            e.to_string(),
            at,
            "Nothing changed in the prefab.",
        )
    }
    .with_refusal(e)
}

fn component_fields<'a>(
    doc: &'a mut PrefabDocument,
    component: &str,
) -> Result<&'a mut serde_json::Map<String, Value>, PrefabDraftError> {
    doc.components
        .get_mut(component)
        .and_then(Value::as_object_mut)
        .ok_or_else(|| {
            PrefabDraftError::new(
                "prefab_component_invalid",
                format!("The prefab's `{component}` is not a JSON object."),
                "component",
                "Remove the component and add it again.",
            )
        })
}

/// Refuses `file`, read for the open prefab `rel`, when it was made for another space than
/// `held`: the space a prefab was created in never changes.
#[cfg(not(target_family = "wasm"))]
fn same_space(
    rel: &str,
    held: &PrefabDocument,
    file: &PrefabDocument,
) -> Result<(), PrefabDraftError> {
    let (Ok(was), Ok(is)) = (held.space(), file.space()) else {
        // Neither is read or held unless its space can be told.
        return Ok(());
    };
    if was == is {
        return Ok(());
    }
    Err(PrefabDraftError {
        expected: Some(was.to_string().into()),
        actual: Some(is.to_string().into()),
        ..PrefabDraftError::new(
            "prefab_space_immutable",
            format!("The file at `{rel}` is now a {is} prefab, and the open one is {was}."),
            "/space",
            "Restore the original prefab or open the replacement separately.",
        )
    })
}

/// `doc` with `op` applied, or why it is refused. Undo and redo are not handled here.
fn changed(
    registry: &ComponentRegistry,
    doc: &PrefabDocument,
    op: PrefabOp,
) -> Result<PrefabDocument, PrefabDraftError> {
    let mut out = doc.clone();
    let space = doc.space().map_err(|e| {
        PrefabDraftError::new(
            "prefab_space_invalid",
            e.to_string(),
            "/space",
            "Restore the original space from a known good copy. A missing key means 2D.",
        )
    })?;
    match op {
        PrefabOp::DisplayName(name) => out.display_name = name,
        PrefabOp::Category(category) => out.category = category,
        // Checked when saved ([`thumbnail_problem`]), not here: a path typed a key at a time
        // passes through `sprites/` on its way to `sprites/hero.png`.
        PrefabOp::Thumbnail(path) => out.thumbnail = path,
        PrefabOp::Rotation {
            component,
            field,
            euler_yxz_deg,
        } => {
            let desc = known_component(registry, doc, &component)?;
            let spec = desc.effective_field(space, &field);
            if spec.is_some_and(|(_, kind)| kind != crate::FieldKind::Quat) {
                return Err(PrefabDraftError::new(
                    "prefab_field_invalid",
                    format!("`{component}.{field}` is not a rotation."),
                    "field",
                    "Set it with the field op, or name a field whose schema has x-patina-quat.",
                ));
            }
            // An unknown or unused field is left to the field edit, which names it.
            let stored = doc.components.get(&component).and_then(|c| c.get(&field));
            let stored = stored
                .cloned()
                .or_else(|| spec.map(|(spec, _)| (spec.default_value)()))
                .and_then(|value| serde_json::from_value(value).ok())
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let value =
                crate::rotation::write_euler_yxz_deg(stored, euler_yxz_deg).map_err(|e| {
                    PrefabDraftError::new(
                        "prefab_field_invalid",
                        e.to_string(),
                        "value",
                        "Send three finite angles in degrees: yaw, pitch and roll.",
                    )
                })?;
            let op = PrefabOp::Field {
                component,
                field,
                value: serde_json::json!(value),
            };
            return changed(registry, doc, op);
        }
        PrefabOp::Field {
            component,
            field,
            value,
        } => {
            let desc = known_component(registry, doc, &component)?;
            // A component this prefab does not use is refused as a whole below.
            if desc.field(&field).is_none() && desc.check_space(space).is_ok() {
                let fields: Vec<_> = desc.fields_in(space).map(|f| f.name).collect();
                return Err(PrefabDraftError {
                    expected: Some(fields.join(", ").into()),
                    actual: Some(field.as_str().into()),
                    ..PrefabDraftError::new(
                        "prefab_field_unknown",
                        format!("`{component}` has no field `{field}`."),
                        "field",
                        "Name one of the component's fields (schema_describe lists them).",
                    )
                });
            }
            desc.check_set(space, &field, doc.components.get(&component), &value)
                .map_err(|e| not_editable(e, "value", Some(&value)))?;
            let accepted = desc
                .validate_field_in(space, &field, &value)
                .and_then(|()| desc.check_alone(space, &field, &value));
            accepted.map_err(|e| {
                PrefabDraftError {
                    actual: Some(value.to_string().into()),
                    ..PrefabDraftError::new(
                        "prefab_field_invalid",
                        e.to_string(),
                        "value",
                        "Send a value the field accepts (schema_describe gives its type and range).",
                    )
                }
                .with_refusal(e)
            })?;
            component_fields(&mut out, &component)?.insert(field, value);
        }
        PrefabOp::UnsetField { component, field } => {
            // Validate the component, not the key. An unrecognised key is
            // exactly what can prevent saving this prefab.
            let desc = known_component(registry, doc, &component)?;
            desc.check_set(space, &field, doc.components.get(&component), &Value::Null)
                .map_err(|e| not_editable(e, "field", None))?;
            component_fields(&mut out, &component)?.remove(&field);
        }
        PrefabOp::AddComponent(id) => {
            let desc = registry.get(&id).ok_or_else(|| {
                PrefabDraftError::new(
                    "prefab_component_unknown",
                    format!("No component `{id}` is registered."),
                    "component",
                    "Name a registered component (schema_describe lists them).",
                )
            })?;
            if doc.components.contains_key(&id) {
                return Err(PrefabDraftError::new(
                    "prefab_component_present",
                    format!("The prefab already has `{id}`."),
                    "component",
                    "Edit its fields instead.",
                ));
            }
            desc.check_add(space)
                .map_err(|e| not_editable(e, "component", None))?;
            out.components.insert(id, desc.added_object(space));
        }
        PrefabOp::RemoveComponent(id) => {
            let desc = known_component(registry, doc, &id)?;
            desc.check_remove(space, &doc.components[&id])
                .map_err(|e| not_editable(e, "component", None))?;
            out.components.remove(&id);
        }
        PrefabOp::Undo | PrefabOp::Redo => unreachable!("handled by apply"),
    }
    let bytes = out
        .to_json_pretty()
        .map_err(|e| {
            PrefabDraftError::new(
                "prefab_unserializable",
                e.to_string(),
                "value",
                "Send a value that is plain JSON.",
            )
        })?
        .len();
    let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
    if bytes > MAX_PREFAB_EDIT_BYTES {
        return Err(PrefabDraftError {
            expected: Some(format!("at most {MAX_PREFAB_EDIT_BYTES} bytes").into()),
            actual: Some(bytes.to_string().into()),
            ..PrefabDraftError::new(
                "prefab_too_large",
                format!(
                    "The prefab would be {bytes} bytes; at most {MAX_PREFAB_EDIT_BYTES} are kept."
                ),
                "value",
                "Keep the prefab's data smaller.",
            )
        });
    }
    Ok(out)
}

/// Why `doc`'s thumbnail may not be saved: it must name a file inside the project.
#[cfg(not(target_family = "wasm"))]
fn thumbnail_problem(doc: &PrefabDocument) -> Option<PrefabDraftError> {
    let path = doc.thumbnail.as_deref()?;
    let reason = crate::project_path::validate_rel(path).err()?;
    Some(PrefabDraftError {
        actual: Some(path.into()),
        ..PrefabDraftError::new(
            "prefab_thumbnail_invalid",
            format!("The thumbnail `{path}` is not a path inside the project: {reason}."),
            "thumbnail",
            "Name an image by its project-relative path, or clear the thumbnail.",
        )
    })
}

fn check_revision_space() -> Result<(), PrefabDraftError> {
    if revisions_exhausted() {
        return Err(PrefabDraftError::new(
            "prefab_revision_exhausted",
            "This process has used every prefab revision.",
            "expected_revision",
            "Save, then restart the editor or MCP session.",
        ));
    }
    Ok(())
}

impl PrefabDrafts {
    /// No prefabs open.
    pub fn new() -> Self {
        Self::default()
    }

    /// The draft of prefab `rel`, when it is open.
    pub fn get(&self, rel: &str) -> Option<&PrefabDraft> {
        self.drafts.get(rel)
    }

    /// Whether prefab `rel` is open.
    pub fn contains(&self, rel: &str) -> bool {
        self.drafts.contains_key(rel)
    }

    /// Every open prefab, by path.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &PrefabDraft)> {
        self.drafts.iter()
    }

    /// The paths of the prefabs with unsaved edits.
    pub fn unsaved(&self) -> Vec<String> {
        self.drafts
            .iter()
            .filter(|(_, d)| d.dirty())
            .map(|(rel, _)| rel.clone())
            .collect()
    }

    /// Whether any open prefab has unsaved edits.
    pub fn any_dirty(&self) -> bool {
        self.drafts.values().any(PrefabDraft::dirty)
    }

    /// Every prefab with unsaved edits, as the unsaved-changes prompt counts it.
    pub fn read_unsaved(&self) -> Vec<super::UnsavedDraft> {
        self.drafts
            .iter()
            .filter(|(_, d)| d.dirty())
            .map(|(rel, d)| super::UnsavedDraft::Prefab {
                path: rel.clone(),
                definition: serde_json::to_value(&d.value).unwrap_or(Value::Null),
                revision: d.revision,
            })
            .collect()
    }

    /// Holds `doc` as prefab `rel`'s draft, as a host reads it; `existed_on_disk` says whether
    /// it came from the file. Nothing changes when `rel` is already open.
    /// A document supplied without its original bytes cannot authorize
    /// overwriting an existing file. Use `open` or `reload` to read those bytes.
    pub fn hold(&mut self, rel: &str, doc: PrefabDocument, existed_on_disk: bool) {
        self.drafts
            .entry(rel.to_owned())
            .or_insert_with(|| PrefabDraft::new(doc, existed_on_disk));
    }

    /// Checks that prefab `rel` is open at `expected` (any revision when `None`).
    pub fn checked(
        &self,
        rel: &str,
        expected: Option<u64>,
    ) -> Result<&PrefabDraft, PrefabDraftError> {
        let draft = self.drafts.get(rel).ok_or_else(|| not_open(rel))?;
        if let Some(expected) = expected
            && expected != draft.revision
        {
            return Err(PrefabDraftError {
                expected: Some(expected.to_string().into()),
                actual: Some(draft.revision.to_string().into()),
                ..PrefabDraftError::new(
                    "revision_conflict",
                    format!("Prefab `{rel}` changed since revision {expected}."),
                    "expected_revision",
                    "Read the prefab again and retry with its revision.",
                )
            });
        }
        Ok(draft)
    }

    /// Applies `op` to open prefab `rel`, the one edit path Studio's prefab tab and MCP's
    /// `prefab_edit` share. `expected` refuses an edit made against an older revision;
    /// `group` makes the edits of one Studio gesture one undo entry (agents send `None`);
    /// `dry_run` answers as the edit would, changing nothing.
    pub fn apply(
        &mut self,
        rel: &str,
        expected: Option<u64>,
        op: PrefabOp,
        registry: &ComponentRegistry,
        group: Option<u64>,
        dry_run: bool,
    ) -> Result<Applied, PrefabDraftError> {
        self.checked(rel, expected)?;
        check_revision_space()?;
        let held = self.drafts.get_mut(rel).ok_or_else(|| not_open(rel))?;
        let held_revision = held.revision;
        let mut scratch;
        let draft = if dry_run {
            scratch = held.clone();
            &mut scratch
        } else {
            held
        };
        let changed = match op {
            PrefabOp::Undo => {
                let prev = draft.undo.pop_back().ok_or_else(|| {
                    PrefabDraftError::new(
                        "nothing_to_undo",
                        format!("Prefab `{rel}` has no edit to undo."),
                        "op",
                        "Nothing to do.",
                    )
                })?;
                draft.redo.push(std::mem::replace(&mut draft.value, prev));
                draft.last_group = None;
                draft.revision = next_revision();
                true
            }
            PrefabOp::Redo => {
                let next = draft.redo.pop().ok_or_else(|| {
                    PrefabDraftError::new(
                        "nothing_to_redo",
                        format!("Prefab `{rel}` has no undone edit to redo."),
                        "op",
                        "Nothing to do.",
                    )
                })?;
                if draft.undo.len() == PREFAB_UNDO_LIMIT {
                    draft.undo.pop_front();
                }
                draft
                    .undo
                    .push_back(std::mem::replace(&mut draft.value, next));
                draft.last_group = None;
                draft.revision = next_revision();
                true
            }
            op => {
                let new = changed(registry, &draft.value, op)?;
                let changed = new != draft.value;
                draft.edit(new, group);
                changed
            }
        };
        let mut draft = draft.clone();
        if dry_run {
            // A preview's revision is the held draft's: it names no revision that exists.
            draft.revision = held_revision;
        }
        Ok(Applied { changed, draft })
    }

    /// Drops every prefab's unsaved edits and history, and their recovery copies.
    pub fn discard_all(&mut self) {
        for draft in self.drafts.values_mut() {
            draft.discard();
        }
    }

    /// Drops prefab `rel`'s unsaved edits, history and recovery copy: it is the file again.
    pub fn discard(&mut self, rel: &str) {
        if let Some(draft) = self.drafts.get_mut(rel) {
            draft.discard();
        }
    }

    /// Stops holding prefab `rel` (its tab closed, or its file trashed). Unsaved edits are
    /// dropped with it; the caller asks first. A clean draft's recovery copy goes too, so edits
    /// undone after an autosave are not offered back; a dirty one's is kept, as the only copy
    /// of edits its file was trashed with.
    pub fn close(&mut self, rel: &str) {
        if let Some(mut draft) = self.drafts.remove(rel)
            && !draft.dirty()
        {
            draft.forget_recovery();
        }
    }

    /// Move a dirty draft into the file action after Trash succeeds. A clean
    /// draft closes normally, including cleanup of its own stale recovery.
    pub(crate) fn take_for_trash(&mut self, rel: &str) -> Option<Box<PrefabDraft>> {
        if self.get(rel).is_some_and(PrefabDraft::dirty) {
            self.drafts.remove(rel).map(Box::new)
        } else {
            self.close(rel);
            None
        }
    }

    /// Undo restores the exact draft, including edits newer than its recovery
    /// copy. Start a new gesture and reject revisions from before the close.
    pub(crate) fn restore_trashed(&mut self, rel: &str, mut draft: PrefabDraft) {
        draft.last_group = None;
        draft.revision = next_revision();
        self.drafts.insert(rel.to_owned(), draft);
    }

    /// Stops holding every prefab (another project opened).
    pub fn clear(&mut self) {
        self.drafts.clear();
    }

    /// Each open prefab, and whether its own `patina.behavior` uses `script`: what a script
    /// rename re-points.
    pub fn uses_script(&self, script: &str) -> Vec<(String, bool)> {
        self.drafts
            .iter()
            .map(|(path, d)| {
                (
                    path.clone(),
                    crate::file_ops::prefab_uses_script(&d.value, script),
                )
            })
            .collect()
    }

    /// Points every open prefab's own `patina.behavior` from script `old` at `new`, as an
    /// undoable, unsaved edit: the prefabs `only` names, or all when `None`. Returns the
    /// prefabs changed.
    pub fn point_script(&mut self, old: &str, new: &str, only: Option<&[&str]>) -> Vec<String> {
        let mut updated = Vec::new();
        for (path, draft) in &mut self.drafts {
            if only.is_some_and(|only| !only.contains(&path.as_str())) {
                continue;
            }
            if let Some(pointed) = crate::file_ops::point_prefab_reference(&draft.value, old, new) {
                draft.edit(pointed, None);
                updated.push(path.clone());
            }
        }
        updated
    }

    /// Carries open prefab `old`'s draft to `new` (the file was renamed or moved). Its old
    /// recovery copy is removed; the next autosave writes one beside the new file.
    pub fn relocated(&mut self, old: &str, new: &str) {
        if let Some(mut draft) = self.drafts.remove(old) {
            draft.forget_recovery();
            self.drafts.insert(new.to_owned(), draft);
        }
    }
}

#[cfg(not(target_family = "wasm"))]
mod disk {
    use super::{Applied, Opened, PrefabDraft, PrefabDraftError, PrefabDrafts, SaveOutcome};
    use crate::{ComponentRegistry, PrefabDocument, PrefabRegistry, SceneSdkError};
    use engine_core::digest::sha256_bytes;
    use std::path::{Path, PathBuf};

    fn file(root: &Path, rel: &str) -> Result<PathBuf, PrefabDraftError> {
        crate::project_path::confined_join(root, rel).map_err(|reason| {
            PrefabDraftError::new(
                "path_outside_project",
                format!("Prefab `{rel}` is not a file inside the project: {reason}."),
                "path",
                "Name the prefab by its project-relative path (project_files lists them).",
            )
        })
    }

    fn unreadable(rel: &str, reason: impl std::fmt::Display) -> PrefabDraftError {
        PrefabDraftError::new(
            "prefab_unreadable",
            format!("Prefab `{rel}` cannot be read: {reason}"),
            "path",
            "Fix the file, or restore it from a backup.",
        )
    }

    /// A found value as text: a string as itself, anything else as JSON.
    fn shown(value: &serde_json::Value) -> String {
        value
            .as_str()
            .map_or_else(|| value.to_string(), str::to_owned)
    }

    /// A prefab whose stored `space` cannot be read, or is not one drafts edit.
    fn space_refused(rel: &str, refused: &crate::document::SpaceRefusal) -> PrefabDraftError {
        PrefabDraftError {
            expected: Some(refused.expected.into()),
            actual: Some(shown(&refused.got).into()),
            ..PrefabDraftError::new(
                refused.code,
                format!("Prefab `{rel}`: {refused}"),
                refused.path.to_string(),
                refused.hint,
            )
        }
    }

    /// The prefab file `rel` of the project at `root` now, or `None` when there is none.
    fn read(
        root: &Path,
        rel: &str,
    ) -> Result<Option<(PrefabDocument, [u8; 32])>, PrefabDraftError> {
        let path = file(root, rel)?;
        crate::document::read_regular_text(&path, super::MAX_PREFAB_BYTES)
            .map_err(|e| unreadable(rel, e))?
            .map(|text| {
                let doc = PrefabDocument::from_json(&text)
                    .and_then(|doc| crate::document::check_prefab_opens(&doc).map(|()| doc))
                    .map_err(|e| match &e {
                        SceneSdkError::Space(refused) => space_refused(rel, refused),
                        _ => unreadable(rel, e),
                    })?;
                Ok((doc, sha256_bytes(text.as_bytes())))
            })
            .transpose()
    }

    impl PrefabDrafts {
        /// Opens prefab `rel` of the project at `root` as a draft, as Studio's prefab tab does:
        /// from its file, with unsaved edits from its crash-recovery copy coming back as an
        /// undoable edit; or, with no file, from `fallback`'s prefab `id` (a built-in one).
        /// Nothing changes when `rel` is already open.
        pub fn open(
            &mut self,
            root: &Path,
            rel: &str,
            fallback: &PrefabRegistry,
            id: &str,
        ) -> Result<Opened, PrefabDraftError> {
            if self.drafts.contains_key(rel) {
                return Ok(Opened { recovered: false });
            }
            let path = file(root, rel)?;
            let Some((doc, baseline)) = read(root, rel)? else {
                let doc = fallback.get(id).cloned().ok_or_else(|| {
                    PrefabDraftError::new(
                        "prefab_not_found",
                        format!("Prefab `{rel}` has no file and no built-in prefab `{id}`."),
                        "path",
                        "Name a prefab project_files lists.",
                    )
                })?;
                self.drafts
                    .insert(rel.to_owned(), PrefabDraft::new(doc, false));
                return Ok(Opened { recovered: false });
            };
            // Use the ID in the file itself. The explorer's entry may predate
            // an external correction to a duplicate. The file discovery chose wins; a
            // held draft decides only for an ID no scanned file defines.
            let held = self
                .drafts
                .iter()
                .find(|(_, d)| d.saved.prefab_id == doc.prefab_id)
                .map(|(p, _)| p.as_str());
            let owner = fallback.project_source(&doc.prefab_id).or(held);
            if let Some(owner) = owner
                && owner != rel
            {
                return Err(PrefabDraftError {
                    expected: Some(owner.into()),
                    actual: Some(rel.into()),
                    ..PrefabDraftError::new(
                        "prefab_id_duplicate",
                        crate::project_prefabs::duplicate(&doc.prefab_id, owner, rel),
                        "prefab_id",
                        "Give this file a unique prefab_id and reopen it.",
                    )
                });
            }
            let mut draft = PrefabDraft::new(doc, true);
            draft.baseline = Some(baseline);
            let recovered = crate::document::read_draft_recovery(&path, &path)
                .and_then(|text| PrefabDocument::from_json(&text).ok())
                .filter(|r| {
                    r.prefab_id == draft.saved.prefab_id
                        && *r != draft.saved
                        && r.space().ok() == draft.saved.space().ok()
                });
            let opened = Opened {
                recovered: recovered.is_some(),
            };
            if let Some(recovered) = recovered {
                draft.edit(recovered, None);
                draft.recovery = Some(path);
            }
            self.drafts.insert(rel.to_owned(), draft);
            Ok(opened)
        }

        /// Adopt the latest file as the saved document. A changed definition
        /// is one undoable edit. Undo restores the draft, retaining the new
        /// disk baseline. A preview never removes a recovery copy.
        pub fn reload(
            &mut self,
            root: &Path,
            rel: &str,
            expected: Option<u64>,
            dry_run: bool,
        ) -> Result<Applied, PrefabDraftError> {
            let held = self.checked(rel, expected)?;
            let (doc, baseline) = read(root, rel)?.ok_or_else(|| {
                PrefabDraftError::new(
                    "prefab_not_found",
                    format!("Prefab `{rel}` has no file to reload."),
                    "path",
                    "Restore the file before reloading.",
                )
            })?;
            if doc.prefab_id != held.saved.prefab_id {
                return Err(PrefabDraftError {
                    expected: Some(held.saved.prefab_id.as_str().into()),
                    actual: Some(doc.prefab_id.into()),
                    ..PrefabDraftError::new(
                        "prefab_id_changed",
                        format!("The file at `{rel}` now defines a different prefab."),
                        "prefab_id",
                        "Restore the original prefab or open the replacement separately.",
                    )
                });
            }
            // As `prefab_id`: another prefab in this one's place, whose edits do not carry over.
            super::same_space(rel, &held.saved, &doc)?;
            let mut draft = held.clone();
            let changed = draft.baseline != Some(baseline) || draft.dirty();
            if changed {
                super::check_revision_space()?;
                if draft.value != doc {
                    draft.edit(doc.clone(), None);
                } else if !dry_run {
                    // Invalidate stale edit plans even on a formatting-only reload.
                    draft.revision = super::next_revision();
                }
                draft.saved = doc;
                draft.baseline = Some(baseline);
                draft.existed_on_disk = true;
                draft.last_group = None;
                if dry_run {
                    draft.revision = held.revision;
                } else {
                    draft.reload_revision = Some(draft.revision);
                    draft.forget_recovery();
                    self.drafts.insert(rel.to_owned(), draft.clone());
                }
            }
            Ok(Applied { changed, draft })
        }

        /// Writes open prefab `rel` to its file in the project at `root`, checking each
        /// component against `registry` first. Refused when the file changed since the draft
        /// read or last saved it (`prefab_changed_on_disk`), so neither Studio nor an agent
        /// writes over the other's save or a change made outside. A draft with no unsaved
        /// edits is not written. `dry_run` checks everything and writes nothing.
        pub fn save(
            &mut self,
            root: &Path,
            rel: &str,
            expected: Option<u64>,
            registry: &ComponentRegistry,
            dry_run: bool,
        ) -> Result<SaveOutcome, PrefabDraftError> {
            let draft = self.checked(rel, expected)?;
            if !draft.dirty() {
                return Ok(SaveOutcome::Unchanged);
            }
            let path = file(root, rel)?;
            let original = match crate::document::read_regular_text(&path, super::MAX_PREFAB_BYTES)
            {
                Ok(Some(text)) if draft.baseline == Some(sha256_bytes(text.as_bytes())) => {
                    Some(text)
                }
                Ok(None) if !draft.existed_on_disk => None,
                _ => {
                    return Err(PrefabDraftError::new(
                        "prefab_changed_on_disk",
                        format!(
                            "Prefab {rel} changed on disk or cannot be read. Use Reload to read the file."
                        ),
                        "path",
                        "Use reload to adopt the current file. Undo brings your draft back.",
                    ));
                }
            };
            if let Some(problem) = super::thumbnail_problem(&draft.value) {
                return Err(problem);
            }
            let space = draft.value.space().map_err(|e| match &e {
                SceneSdkError::Space(refused) => space_refused(rel, refused),
                _ => unreadable(rel, e),
            })?;
            for (id, fields) in &draft.value.components {
                if let Some(desc) = registry.get(id) {
                    desc.validate_object_in(space, fields).map_err(|e| {
                        // A refusal of the whole component names no field.
                        let whole = e.field_refusal().is_some_and(|r| r.field.is_empty());
                        PrefabDraftError::new(
                            "prefab_field_invalid",
                            e.to_string(),
                            "component",
                            if whole {
                                "Use Remove (remove_component) on the named component before saving."
                            } else {
                                "Fix the value or use Unset (unset_field) on the named field before saving."
                            },
                        )
                        .with_refusal(e)
                    })?;
                    // A rule between fields, checked once they are all as wanted. One the file
                    // already breaks does not stop the save that starts to repair it.
                    let was_broken =
                        draft.saved.components.get(id).is_some_and(|saved| {
                            crate::rules::broken(desc, space, saved).is_some()
                        });
                    if !was_broken
                        && let Some((e, true)) = crate::rules::broken(desc, space, fields)
                    {
                        // The rule's own advice is the refusal's; this is the save's.
                        return Err(PrefabDraftError::new(
                            "prefab_field_invalid",
                            e.to_string(),
                            "component",
                            "Change the named component's fields so that they fit together before saving.",
                        )
                        .with_refusal(e));
                    }
                }
            }
            let refused = |e: SceneSdkError| match &e {
                SceneSdkError::UpgradeRequired {
                    found, required, ..
                } => PrefabDraftError {
                    expected: Some(format!("schema {required} or newer").into()),
                    actual: Some(format!("schema {found}").into()),
                    ..PrefabDraftError::new(
                        SceneSdkError::UPGRADE_REQUIRED,
                        format!("Prefab `{rel}`: {e}"),
                        "/components/engine.tile_surface_filter/target",
                        "Undo the target change, save other edits, then review and apply project_upgrade.",
                    )
                },
                SceneSdkError::Space(refused) => space_refused(rel, refused),
                SceneSdkError::FieldInvalid(refused) => PrefabDraftError {
                    expected: Some("the file's own space".into()),
                    actual: Some(shown(&refused.got).into()),
                    ..PrefabDraftError::new(
                        refused.detail.code(),
                        format!("Prefab `{rel}`: {e}"),
                        "/space",
                        refused.detail.hint(),
                    )
                },
                _ => PrefabDraftError::new(
                    "prefab_save_failed",
                    format!("Prefab `{rel}` could not be written: {e}"),
                    "path",
                    "Check the folder is writable and has space, then save again.",
                ),
            };
            let text = match original {
                Some(original) => draft.value.to_json_for_save(&original),
                None => draft.value.to_json_pretty(),
            }
            .map_err(refused)?;
            if dry_run {
                return Ok(SaveOutcome::Written);
            }
            let draft = self
                .drafts
                .get_mut(rel)
                .ok_or_else(|| super::not_open(rel))?;
            crate::document::write_document_text(&path, &text).map_err(refused)?;
            draft.forget_recovery();
            let _ = std::fs::remove_file(crate::document::autosave_path_for(&path));
            draft.baseline = Some(sha256_bytes(text.as_bytes()));
            draft.saved = draft.value.clone();
            draft.existed_on_disk = true;
            draft.last_group = None;
            Ok(SaveOutcome::Written)
        }

        /// Writes each unsaved prefab's crash-recovery copy in the project at `root`, as
        /// Studio's one-minute autosave does, and removes the copy of each draft undone back to
        /// its file since. Returns a line for each that could not be written.
        pub fn write_recovery_under(&mut self, root: &Path) -> Vec<String> {
            for draft in self.drafts.values_mut().filter(|d| !d.dirty()) {
                draft.forget_recovery();
            }
            let mut failures = Vec::new();
            for (rel, draft) in self.drafts.iter_mut().filter(|(_, d)| d.dirty()) {
                let written = crate::project_path::confined_join(root, rel).and_then(|path| {
                    let text = draft.value.to_json_pretty().map_err(|e| e.to_string())?;
                    crate::document::write_replacement(
                        &crate::document::autosave_path_for(&path),
                        |f| std::io::Write::write_all(f, text.as_bytes()),
                    )
                    .map_err(|e| e.to_string())?;
                    draft.recovery = Some(path);
                    Ok(())
                });
                if let Err(e) = written {
                    failures.push(format!("Autosave of prefab `{rel}` skipped: {e}"));
                }
            }
            failures
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::PrefabRegistry;
    use crate::document::Space;
    use serde_json::json;

    const REL: &str = "prefabs/crate.prefab.json";

    fn registry() -> ComponentRegistry {
        ComponentRegistry::with_engine_defaults()
    }

    fn crate_prefab() -> PrefabDocument {
        PrefabDocument::new("prop.crate", "Crate", "Props")
            .with_component(
                "engine.collider2d",
                (registry().get("engine.collider2d").unwrap().default_json)(),
            )
            .with_component("x.plugin", json!({"kept": [1, 2]}))
    }

    fn held() -> PrefabDrafts {
        let mut drafts = PrefabDrafts::new();
        drafts.hold(REL, crate_prefab(), false);
        drafts
    }

    fn sensor(value: Value) -> PrefabOp {
        PrefabOp::Field {
            component: "engine.collider2d".into(),
            field: "sensor".into(),
            value,
        }
    }

    fn refused(drafts: &mut PrefabDrafts, op: PrefabOp) -> &'static str {
        let before = drafts.get(REL).unwrap().clone();
        let code = drafts
            .apply(REL, None, op, &registry(), None, false)
            .unwrap_err()
            .code;
        let after = drafts.get(REL).unwrap();
        assert_eq!(after.value(), before.value(), "{code}: nothing changed");
        assert_eq!(after.revision(), before.revision(), "{code}");
        assert_eq!(after.history(), before.history(), "{code}");
        code
    }

    /// A 3D prefab's edits use its own space's fields, kinds and defaults, and undo exactly.
    #[test]
    fn a_3d_prefab_is_edited_in_its_own_space() {
        const TRANSFORM: &str = "engine.transform";
        let registry = registry();
        let start = PrefabDocument::new_3d("prop.rock", "Rock", "Props");
        let mut d = PrefabDrafts::new();
        d.hold(REL, start.clone(), false);
        let field = |field: &str, value| PrefabOp::Field {
            component: TRANSFORM.into(),
            field: field.into(),
            value,
        };
        let mut edits = 0;
        let mut apply = |d: &mut PrefabDrafts, op| {
            d.apply(REL, None, op, &registry, None, false).unwrap();
            edits += 1;
        };
        apply(&mut d, PrefabOp::AddComponent(TRANSFORM.into()));
        assert_eq!(
            d.get(REL).unwrap().value().components[TRANSFORM],
            registry.get(TRANSFORM).unwrap().added_object(Space::ThreeD)
        );
        apply(&mut d, field("scale_z", json!(2.0)));
        apply(
            &mut d,
            PrefabOp::Rotation {
                component: TRANSFORM.into(),
                field: "rotation_xyzw".into(),
                euler_yxz_deg: [180.0, 0.0, 0.0],
            },
        );
        let made = d.get(REL).unwrap().value().clone();
        assert_eq!(made.components[TRANSFORM]["scale_z"], json!(2.0));
        assert_eq!(made.components[TRANSFORM]["rotation_xyzw"][1], json!(1.0));

        // What only a 2D prefab uses, and what is past the 3D bounds.
        for (op, code) in [
            (field("rotation_deg", json!(1.0)), "space_unsupported"),
            (field("xy", json!([10_001.0, 0.0])), "out_of_range"),
            (
                PrefabOp::AddComponent("engine.collider2d".into()),
                "space_unsupported",
            ),
        ] {
            let e = d.apply(REL, None, op, &registry, None, false).unwrap_err();
            assert_eq!(e.refusal.unwrap().detail.code(), code);
            assert_eq!(d.get(REL).unwrap().value(), &made);
        }
        for _ in 0..edits {
            d.apply(REL, None, PrefabOp::Undo, &registry, None, false)
                .unwrap();
        }
        assert_eq!(d.get(REL).unwrap().value(), &start);
    }

    /// A rule between fields is checked when the prefab is saved, once every field is as
    /// wanted; a file that already breaks it may be saved on the way to a repair.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_save_keeps_the_rules_between_fields() {
        use crate::registry::{FieldDetail, ResolvedRefusal};
        const RANGE: &str = "game.range";
        const NUMBER: crate::FieldKind = crate::FieldKind::Float {
            min: None,
            max: None,
        };
        static FIELDS: &[crate::FieldSpec] = &[
            crate::FieldSpec {
                name: "min",
                kind: NUMBER,
                ..crate::FieldSpec::BASE
            },
            crate::FieldSpec {
                name: "max",
                kind: NUMBER,
                ..crate::FieldSpec::BASE
            },
        ];
        let mut registry = registry();
        registry.register(crate::ComponentDescriptor {
            stable_id: RANGE,
            fields: FIELDS,
            default_json: || json!({"min": 0.0, "max": 10.0}),
            validate_resolved: Some(|v| {
                let min = v["min"].as_f64();
                if min <= v["max"].as_f64() {
                    return Ok(());
                }
                Err(ResolvedRefusal {
                    field: "max",
                    index: None,
                    detail: FieldDetail::OutOfRange { min, max: None },
                })
            }),
            ..crate::ComponentDescriptor::BASE
        });
        let set = |field: &str, value: f64| PrefabOp::Field {
            component: RANGE.into(),
            field: field.into(),
            value: json!(value),
        };
        let dir = tempfile::tempdir().unwrap();
        for space in [Space::TwoD, Space::ThreeD] {
            for (stored, accepted) in [(json!({}), false), (json!({"min": 50.0}), true)] {
                let doc = match space {
                    Space::TwoD => PrefabDocument::new("prop.crate", "Crate", "Props"),
                    Space::ThreeD => PrefabDocument::new_3d("prop.crate", "Crate", "Props"),
                };
                let mut d = PrefabDrafts::new();
                d.hold(REL, doc.with_component(RANGE, stored), false);
                // Broken by this edit alone, or before it.
                d.apply(REL, None, set("min", 20.0), &registry, None, false)
                    .unwrap();
                let saved = d.save(dir.path(), REL, None, &registry, true);
                match saved {
                    Ok(outcome) => {
                        assert!(accepted);
                        assert!(matches!(outcome, SaveOutcome::Written));
                    }
                    Err(e) => {
                        assert!(!accepted, "{e:?}");
                        assert_eq!(e.code, "prefab_field_invalid");
                        let refusal = e.refusal.unwrap();
                        assert_eq!((&*refusal.component, &*refusal.field), (RANGE, "max"));
                    }
                }
                // The other field brings it back within the rule.
                d.apply(REL, None, set("max", 30.0), &registry, None, false)
                    .unwrap();
                d.save(dir.path(), REL, None, &registry, true).unwrap();
            }
        }
    }

    /// Each edit is checked against the registry and refused with a stable code, changing
    /// nothing; a component from a missing plugin is kept as it is.
    #[test]
    fn an_edit_the_registry_does_not_allow_is_refused_and_changes_nothing() {
        let mut d = held();
        let field = |component: &str, field: &str, value| PrefabOp::Field {
            component: component.into(),
            field: field.into(),
            value,
        };
        for (op, code) in [
            (sensor(json!("yes")), "prefab_field_invalid"),
            (
                field("engine.collider2d", "radius", json!(1)),
                "prefab_field_unknown",
            ),
            (
                field("engine.name", "name", json!("x")),
                "prefab_component_missing",
            ),
            (
                field("x.plugin", "kept", json!(3)),
                "prefab_component_unavailable",
            ),
            (
                PrefabOp::RemoveComponent("x.plugin".into()),
                "prefab_component_unavailable",
            ),
            (
                PrefabOp::RemoveComponent("engine.name".into()),
                "prefab_component_missing",
            ),
            (
                PrefabOp::AddComponent("engine.collider2d".into()),
                "prefab_component_present",
            ),
            (
                PrefabOp::AddComponent("x.nope".into()),
                "prefab_component_unknown",
            ),
            (PrefabOp::Undo, "nothing_to_undo"),
            (PrefabOp::Redo, "nothing_to_redo"),
        ] {
            assert_eq!(refused(&mut d, op.clone()), code, "{op:?}");
        }
        let big = "x".repeat(usize::try_from(MAX_PREFAB_EDIT_BYTES).unwrap());
        assert_eq!(
            refused(&mut d, PrefabOp::DisplayName(big)),
            "prefab_too_large"
        );
        assert_eq!(
            d.apply(
                "prefabs/other.prefab.json",
                None,
                PrefabOp::Undo,
                &registry(),
                None,
                false
            )
            .unwrap_err()
            .code,
            "prefab_not_open"
        );
    }

    /// A field value its check refuses for a typed reason carries that refusal (code, axis,
    /// original JSON); a legacy refusal carries none. Nothing changes either way.
    #[test]
    fn a_typed_field_refusal_rides_on_the_prefab_refusal() {
        let mut d = PrefabDrafts::new();
        d.hold(
            REL,
            PrefabDocument::new("prop.far", "Far", "Props")
                .with_component("engine.transform", json!({"xy": [0.0, 0.0]})),
            false,
        );
        let xy = |value| PrefabOp::Field {
            component: "engine.transform".into(),
            field: "xy".into(),
            value,
        };
        let before = d.get(REL).unwrap().clone();
        let e = d
            .apply(REL, None, xy(json!([0.0, -1e39])), &registry(), None, false)
            .unwrap_err();
        assert_eq!(e.code, "prefab_field_invalid");
        assert_eq!(e.actual.as_deref(), Some("[0.0,-1e+39]"));
        let r = e.refusal.expect("typed");
        assert_eq!((r.index, &r.got), (Some(1), &json!(-1e39)));
        assert_eq!(r.detail.code(), "f32_overflow");
        assert_eq!(d.get(REL).unwrap().value(), before.value());
        assert_eq!(d.get(REL).unwrap().revision(), before.revision());
        let legacy = d
            .apply(REL, None, xy(json!("left")), &registry(), None, false)
            .unwrap_err();
        assert_eq!(legacy.code, "prefab_field_invalid");
        assert!(legacy.refusal.is_none());
    }

    /// Turning a prefab's rotation writes the quaternion nearest the stored or default one, as
    /// the Inspector's degree fields do, as one undoable edit. A field that is not a rotation,
    /// or that does not exist, is refused.
    #[test]
    fn a_rotation_is_set_in_degrees() {
        use crate::registry::{ComponentDescriptor, FieldKind, FieldSpec};
        static FIELDS: &[FieldSpec] = &[FieldSpec {
            name: "heading",
            label: "Heading",
            default_value: || json!([0.0, 0.0, 0.0, 1.0]),
            kind: FieldKind::Quat,
            ..FieldSpec::BASE
        }];
        let mut registry = registry();
        registry.register(ComponentDescriptor {
            stable_id: "fixture.glider",
            display_name: "Glider",
            category: "Test",
            fields: FIELDS,
            default_json: || json!({}),
            apply_to_entity: |_, _, _| Ok(()),
            ..ComponentDescriptor::BASE
        });
        let turn = |component: &str, field: &str| PrefabOp::Rotation {
            component: component.into(),
            field: field.into(),
            euler_yxz_deg: [30.0, 20.0, 10.0],
        };
        for (stored, near) in [
            (json!({}), [0.0, 0.0, 0.0, 1.0]),
            (
                json!({"heading": [0.0, 0.0, 0.0, -1.0]}),
                [0.0, 0.0, 0.0, -1.0],
            ),
        ] {
            let mut d = PrefabDrafts::new();
            let doc = crate_prefab().with_component("fixture.glider", stored);
            d.hold(REL, doc.clone(), false);
            let mut apply = |op| d.apply(REL, None, op, &registry, None, false);
            let turned = apply(turn("fixture.glider", "heading")).unwrap();
            let want = crate::rotation::write_euler_yxz_deg(near, [30.0, 20.0, 10.0]).unwrap();
            assert_eq!(
                turned.draft.value().components["fixture.glider"]["heading"],
                json!(want)
            );
            for (component, field, code) in [
                ("fixture.glider", "altitude", "prefab_field_unknown"),
                ("engine.collider2d", "sensor", "prefab_field_invalid"),
                ("engine.name", "value", "prefab_component_missing"),
            ] {
                let refused = apply(turn(component, field)).unwrap_err();
                assert_eq!(refused.code, code, "{component}.{field}");
            }
            assert_eq!(apply(PrefabOp::Undo).unwrap().draft.value(), &doc);
        }
    }

    /// A stale revision is refused naming both revisions; a dry run answers as the edit would
    /// and changes nothing; every change gets a new revision, and undo and redo walk back and
    /// forth.
    #[test]
    fn revisions_dry_runs_undo_and_redo() {
        let mut d = held();
        let r0 = d.get(REL).unwrap().revision();
        let dry = d
            .apply(REL, Some(r0), sensor(json!(true)), &registry(), None, true)
            .unwrap();
        assert!(dry.changed);
        assert_eq!(
            dry.draft.value().components["engine.collider2d"]["sensor"],
            true
        );
        assert_eq!(
            dry.draft.revision(),
            r0,
            "a preview names the held revision"
        );
        assert_eq!(
            d.get(REL).unwrap().revision(),
            r0,
            "a dry run changes nothing"
        );
        assert!(!d.get(REL).unwrap().dirty());

        let r1 = d
            .apply(REL, Some(r0), sensor(json!(true)), &registry(), None, false)
            .unwrap();
        let r1 = r1.draft.revision();
        assert_ne!(r1, r0);
        let stale = d
            .apply(REL, Some(r0), PrefabOp::Undo, &registry(), None, false)
            .unwrap_err();
        assert_eq!(stale.code, "revision_conflict");
        assert_eq!(stale.expected.as_deref(), Some(r0.to_string().as_str()));
        assert_eq!(stale.actual.as_deref(), Some(&*r1.to_string()));

        // Setting the same value again is no edit.
        let same = d
            .apply(REL, Some(r1), sensor(json!(true)), &registry(), None, false)
            .unwrap();
        assert!(!same.changed);
        assert_eq!(same.draft.revision(), r1);
        assert_eq!(d.get(REL).unwrap().history(), (1, 0));

        let undone = d
            .apply(REL, Some(r1), PrefabOp::Undo, &registry(), None, false)
            .unwrap();
        assert_eq!(undone.draft.value(), &crate_prefab());
        assert!(!undone.draft.dirty());
        assert_eq!(undone.draft.history(), (0, 1));
        let redone = d
            .apply(REL, None, PrefabOp::Redo, &registry(), None, false)
            .unwrap();
        assert_eq!(
            redone.draft.value().components["engine.collider2d"]["sensor"],
            true
        );
        let revs = [r0, r1, undone.draft.revision(), redone.draft.revision()];
        assert!(revs.windows(2).all(|w| w[0] != w[1]), "{revs:?}");

        // Add, name, category, thumbnail and remove are edits too.
        for op in [
            PrefabOp::AddComponent("engine.name".into()),
            PrefabOp::DisplayName("Big crate".into()),
            PrefabOp::Category("Boxes".into()),
            PrefabOp::Thumbnail(Some("art/crate.png".into())),
            PrefabOp::RemoveComponent("engine.name".into()),
            PrefabOp::Thumbnail(None),
        ] {
            assert!(
                d.apply(REL, None, op, &registry(), None, false)
                    .unwrap()
                    .changed
            );
        }
        let v = d.get(REL).unwrap().value().clone();
        assert_eq!(
            (v.display_name.as_str(), v.category.as_str()),
            ("Big crate", "Boxes")
        );
        assert!(!v.components.contains_key("engine.name"));
        assert_eq!(v.components["x.plugin"], json!({"kept": [1, 2]}), "kept");
        assert_eq!(d.get(REL).unwrap().history(), (7, 0));
    }

    /// One gesture is one undo entry; the history keeps at most its limit.
    #[test]
    fn a_gesture_is_one_undo_entry_and_the_history_is_bounded() {
        let mut d = held();
        for i in 0..5 {
            let op = PrefabOp::Field {
                component: "engine.collider2d".into(),
                field: "size".into(),
                value: json!([f64::from(i) + 1.0, 1.0]),
            };
            d.apply(REL, None, op, &registry(), Some(7), false).unwrap();
        }
        assert_eq!(d.get(REL).unwrap().history(), (1, 0));
        for i in 0..(PREFAB_UNDO_LIMIT + 10) {
            let name = format!("Crate {i}");
            d.apply(
                REL,
                None,
                PrefabOp::DisplayName(name),
                &registry(),
                None,
                false,
            )
            .unwrap();
        }
        assert_eq!(d.get(REL).unwrap().history(), (PREFAB_UNDO_LIMIT, 0));
    }

    /// Save writes only over the file the draft read; a file changed since, or one that appeared
    /// for a draft made from a built-in prefab, is refused and left as it is. A dry run writes
    /// nothing, and a clean draft is not written.
    #[test]
    fn a_save_never_writes_over_a_file_changed_since_it_was_read() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let file = root.join(REL);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        crate_prefab().save_to_path(&file).unwrap();
        let mut reg = PrefabRegistry::new();
        reg.register(crate_prefab());
        let mut d = PrefabDrafts::new();
        assert!(!d.open(root, REL, &reg, "prop.crate").unwrap().recovered);
        assert!(d.get(REL).unwrap().existed_on_disk());
        assert_eq!(
            d.save(root, REL, None, &registry(), false).unwrap(),
            SaveOutcome::Unchanged
        );
        d.apply(REL, None, sensor(json!(true)), &registry(), None, false)
            .unwrap();
        let before = std::fs::read(&file).unwrap();
        assert_eq!(
            d.save(root, REL, None, &registry(), true).unwrap(),
            SaveOutcome::Written
        );
        assert_eq!(
            std::fs::read(&file).unwrap(),
            before,
            "a dry run writes nothing"
        );

        // Another program saves the prefab: this draft's save is refused, the file kept.
        let mut theirs = crate_prefab();
        theirs.category = "Theirs".into();
        theirs.save_to_path(&file).unwrap();
        let other = std::fs::read(&file).unwrap();
        assert_eq!(
            d.save(root, REL, None, &registry(), false)
                .unwrap_err()
                .code,
            "prefab_changed_on_disk"
        );
        assert_eq!(std::fs::read(&file).unwrap(), other);
        assert!(d.get(REL).unwrap().dirty());

        // Back as it was read: the save writes, and the next save checks against that.
        crate_prefab().save_to_path(&file).unwrap();
        d.save(root, REL, None, &registry(), false).unwrap();
        let saved = PrefabDocument::from_json(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(saved.components["engine.collider2d"]["sensor"], true);
        assert_eq!(saved.components["x.plugin"], json!({"kept": [1, 2]}));
        assert!(!d.get(REL).unwrap().dirty());

        // A draft from a built-in prefab does not write over a file that appeared since.
        let built_in = "prefabs/built.prefab.json";
        let mut d = PrefabDrafts::new();
        d.open(root, built_in, &reg, "prop.crate").unwrap();
        assert!(!d.get(built_in).unwrap().existed_on_disk());
        d.apply(
            built_in,
            None,
            PrefabOp::Category("Mine".into()),
            &registry(),
            None,
            false,
        )
        .unwrap();
        std::fs::write(
            root.join(built_in),
            crate_prefab().to_json_pretty().unwrap(),
        )
        .unwrap();
        assert_eq!(
            d.save(root, built_in, None, &registry(), false)
                .unwrap_err()
                .code,
            "prefab_changed_on_disk"
        );
        assert_eq!(
            d.open(root, "../out.prefab.json", &reg, "prop.crate")
                .unwrap_err()
                .code,
            "path_outside_project"
        );
    }

    #[test]
    fn reload_checks_disk_bytes_without_making_a_phantom_undo_entry() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let path = root.join(REL);
        let doc = crate_prefab();
        doc.save_to_path(&path).unwrap();
        let mut drafts = PrefabDrafts::new();
        drafts
            .open(root, REL, &PrefabRegistry::new(), "prop.crate")
            .unwrap();
        let r = drafts.get(REL).unwrap().revision();
        let compact = serde_json::to_vec(&doc).unwrap();
        std::fs::write(&path, &compact).unwrap();
        let applied = drafts.reload(root, REL, Some(r), false).unwrap();
        assert!(applied.changed);
        assert_ne!(r, applied.draft.revision());
        assert_eq!(applied.draft.history(), (0, 0));
        assert!(!applied.draft.dirty());
        assert_eq!(std::fs::read(&path).unwrap(), compact);
        drafts
            .apply(REL, None, sensor(json!(true)), &registry(), None, false)
            .unwrap();
        drafts.save(root, REL, None, &registry(), false).unwrap();
        // The save itself becomes the new baseline.
        drafts
            .apply(REL, None, sensor(json!(false)), &registry(), None, false)
            .unwrap();
        drafts.save(root, REL, None, &registry(), false).unwrap();
        assert!(!drafts.reload(root, REL, None, false).unwrap().changed);
    }

    #[test]
    fn rejected_or_previewed_reload_keeps_history_and_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let path = root.join(REL);
        let recovery = crate::document::autosave_path_for(&path);
        let doc = crate_prefab();
        doc.save_to_path(&path).unwrap();
        let mut drafts = PrefabDrafts::new();
        drafts
            .open(root, REL, &PrefabRegistry::new(), "prop.crate")
            .unwrap();
        let before = drafts
            .apply(REL, None, sensor(json!(true)), &registry(), None, false)
            .unwrap()
            .draft;
        assert!(drafts.write_recovery_under(root).is_empty());
        let copy = std::fs::read(&recovery).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(
            drafts.reload(root, REL, None, false).unwrap_err().code,
            "prefab_not_found"
        );
        std::fs::write(&path, b"{").unwrap();
        assert_eq!(
            drafts.reload(root, REL, Some(0), false).unwrap_err().code,
            "revision_conflict"
        );
        assert_eq!(
            drafts.reload(root, REL, None, false).unwrap_err().code,
            "prefab_unreadable"
        );
        let mut other = doc.clone();
        other.prefab_id = "different".into();
        // Simulate another editor replacing the broken file, outside a normal save.
        std::fs::write(&path, other.to_json_pretty().unwrap()).unwrap();
        assert_eq!(
            drafts.reload(root, REL, None, false).unwrap_err().code,
            "prefab_id_changed"
        );
        doc.save_to_path(&path).unwrap();
        assert!(drafts.reload(root, REL, None, true).unwrap().changed);
        let held = drafts.get(REL).unwrap();
        assert_eq!(held.value(), before.value());
        assert_eq!(held.history(), before.history());
        assert_eq!(held.revision(), before.revision());
        assert_eq!(std::fs::read(&recovery).unwrap(), copy);
        drafts.reload(root, REL, None, false).unwrap();
        assert!(!recovery.exists());
        let undo = drafts
            .apply(REL, None, PrefabOp::Undo, &registry(), None, false)
            .unwrap();
        assert_eq!(undo.draft.value(), before.value());
        assert!(undo.draft.dirty());
    }

    /// A thumbnail is typed freely, a key at a time, and checked when saved: a path outside
    /// the project is refused then, and the file is left alone.
    #[test]
    fn a_thumbnail_is_checked_when_saved() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("prefabs")).unwrap();
        crate_prefab().save_to_path(&root.join(REL)).unwrap();
        let mut d = PrefabDrafts::new();
        d.open(root, REL, &PrefabRegistry::new(), "prop.crate")
            .unwrap();
        let mut typed = String::new();
        for c in "../x.png".chars() {
            typed.push(c);
            let op = PrefabOp::Thumbnail(Some(typed.clone()));
            d.apply(REL, None, op, &registry(), Some(1), false).unwrap();
        }
        let before = std::fs::read(root.join(REL)).unwrap();
        let refused = d.save(root, REL, None, &registry(), false).unwrap_err();
        assert_eq!(refused.code, "prefab_thumbnail_invalid");
        assert_eq!(refused.actual.as_deref(), Some("../x.png"));
        assert_eq!(std::fs::read(root.join(REL)).unwrap(), before);
        for c in "sprites/hero.png".chars() {
            typed = if typed.starts_with('.') {
                String::new()
            } else {
                typed
            };
            typed.push(c);
            let op = PrefabOp::Thumbnail(Some(typed.clone()));
            d.apply(REL, None, op, &registry(), Some(1), false).unwrap();
        }
        assert_eq!(d.get(REL).unwrap().history(), (1, 0), "one gesture");
        d.save(root, REL, None, &registry(), false).unwrap();
        let saved = PrefabDocument::from_json(&std::fs::read_to_string(root.join(REL)).unwrap());
        assert_eq!(
            saved.unwrap().thumbnail.as_deref(),
            Some("sprites/hero.png")
        );
    }

    /// Edits undone back to the file after an autosave are not offered back: closing the clean
    /// draft, or the next autosave, removes the recovery copy. Closing a dirty draft (its file
    /// trashed) keeps it.
    #[test]
    fn edits_undone_after_an_autosave_are_not_offered_back() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("prefabs")).unwrap();
        let file = root.join(REL);
        crate_prefab().save_to_path(&file).unwrap();
        let copy = crate::document::autosave_path_for(&file);
        let reg = PrefabRegistry::new();
        for how in ["close", "autosave", "dirty close"] {
            let mut d = PrefabDrafts::new();
            d.open(root, REL, &reg, "prop.crate").unwrap();
            let op = PrefabOp::Category("Mine".into());
            d.apply(REL, None, op, &registry(), None, false).unwrap();
            assert!(d.write_recovery_under(root).is_empty());
            assert!(copy.exists(), "{how}");
            if how != "dirty close" {
                d.apply(REL, None, PrefabOp::Undo, &registry(), None, false)
                    .unwrap();
            }
            match how {
                "autosave" => assert!(d.write_recovery_under(root).is_empty()),
                _ => d.close(REL),
            }
            assert_eq!(copy.exists(), how == "dirty close", "{how}");
            let mut again = PrefabDrafts::new();
            let opened = again.open(root, REL, &reg, "prop.crate").unwrap();
            assert_eq!(opened.recovered, how == "dirty close", "{how}");
            let _ = std::fs::remove_file(&copy);
        }
    }

    /// A prefab already broken by a rule between fields takes no value wrong on its own.
    #[cfg(feature = "mesh3d")]
    #[test]
    fn a_broken_prefab_takes_no_value_that_is_wrong_on_its_own() {
        const LIGHT: &str = "engine.light3d";
        let registry = registry();
        let start = PrefabDocument::new_3d("prop.lamp", "Lamp", "Props")
            .with_component(LIGHT, json!({"inner_deg": 60.0, "outer_deg": 30.0}));
        let mut d = PrefabDrafts::new();
        d.hold(REL, start.clone(), false);
        let color = |alpha: f64| PrefabOp::Field {
            component: LIGHT.into(),
            field: "color".into(),
            value: json!([1.0, 1.0, 1.0, alpha]),
        };
        for dry_run in [true, false] {
            let e = d
                .apply(REL, None, color(0.5), &registry, None, dry_run)
                .unwrap_err();
            assert_eq!((e.code, &*e.field), ("prefab_field_invalid", "value"));
            assert_eq!(e.refusal.unwrap().detail.code(), "color_alpha_not_opaque");
            assert_eq!(d.get(REL).unwrap().value(), &start);
        }
        // An opaque colour still saves over the fault the file has.
        d.apply(REL, None, color(1.0), &registry, None, false)
            .unwrap();
        let dir = tempfile::tempdir().unwrap();
        d.save(dir.path(), REL, None, &registry, true).unwrap();
    }

    /// A revision from a draft that was closed and opened again is not the new draft's.
    #[test]
    fn a_reopened_prefab_never_reuses_a_revision() {
        let mut d = held();
        let old = d.get(REL).unwrap().revision();
        d.close(REL);
        d.hold(REL, crate_prefab(), false);
        let refused = d
            .apply(
                REL,
                Some(old),
                PrefabOp::DisplayName("x".into()),
                &registry(),
                None,
                false,
            )
            .unwrap_err();
        assert_eq!(refused.code, "revision_conflict");
    }
}
