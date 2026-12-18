//! Modular upgrades for Patina's durable project formats.
//!
//! Each format that lives in a project (the manifest, scenes, prefabs, and any other module's
//! files) is owned by the crate that reads it. That crate implements [`Format`]: how to spot its
//! files, where it keeps its version, and its small adjacent steps (`v1 -> v2`, `v2 -> v3`).
//! A host (Studio, the MCP server, a test) puts the formats it knows into a [`Registry`], and
//! this crate only discovers, orders and runs them. Adding a format means writing its own
//! [`Format`] and registering it; nothing here changes.
//!
//! Planning is pure and works on memory: [`Registry::plan`] reads each owned file through a
//! callback, runs the steps on a copy, checks the result with the format's own reader, and
//! returns an [`UpgradePlan`] (a report of every file's version, the changes, warnings and
//! anything a person must decide). Nothing is written. The `fs` module applies a plan on a
//! desktop file system with a backup, all or nothing, and restores it.
//!
//! Steps work on `serde_json::Value`, so keys a step does not know are kept as they are.
//! A document newer than this build is never rewritten: it is reported as from a newer Patina.

use engine_core::digest::sha256_hex;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;

mod output;
pub use output::{
    ByteReport, Companion, EncodedContent, EncodedDocument, InputReport, MAX_TRANSACTION_BYTES,
    MAX_UPGRADE_FILE_BYTES, OutputReport, PendingWrite, StorageReport,
};
#[cfg(not(target_family = "wasm"))]
pub(crate) use output::{Edit, valid_output_path};

#[cfg(not(target_family = "wasm"))]
pub mod fs;

#[cfg(all(test, target_family = "wasm"))]
#[path = "fs/record.rs"]
mod portable_record;

/// One adjacent upgrade step, from version `from` to `from + 1`.
pub type StepFn = fn(&mut Value, &StepContext<'_>) -> Result<StepNotes, String>;

/// A registered adjacent step.
#[derive(Clone, Copy)]
pub struct Step {
    /// The version this step reads. It writes `from + 1`.
    pub from: u32,
    /// One line saying what the step does, shown in every report.
    pub summary: &'static str,
    /// The step itself. It returns what it changed, or why it cannot run.
    pub apply: StepFn,
}

/// What one step did to one document.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct StepNotes {
    /// Automatic changes, one plain sentence each.
    pub changes: Vec<String>,
    /// Things that still work but a person may want to look at.
    pub warnings: Vec<String>,
    /// Choices the step cannot make alone. Any decision blocks applying the upgrade.
    pub decisions: Vec<String>,
}

impl StepNotes {
    /// Notes with one change.
    pub fn change(text: impl Into<String>) -> Self {
        Self {
            changes: vec![text.into()],
            ..Self::default()
        }
    }
}

/// What a step may look at besides its own document.
pub struct StepContext<'a> {
    /// The document's project-relative path, `/`-separated.
    pub path: &'a str,
    /// Every regular file in the project, project-relative, `/`-separated and sorted.
    pub project_files: &'a [String],
}

/// A format's identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct FormatInfo {
    /// Stable ID, such as `patina.scene`. Never reused for another format.
    pub id: &'static str,
    /// Name shown to people.
    pub name: &'static str,
    /// The version this build writes.
    pub current: u32,
}

/// A durable format a module owns.
pub trait Format: Send + Sync {
    /// The format's identity and current version.
    fn info(&self) -> FormatInfo;
    /// Whether this format owns the project-relative, `/`-separated `path`.
    fn owns(&self, path: &str) -> bool;
    /// A file every current project has. When a project lacks it, the upgrade creates it from
    /// version 0, starting with an empty JSON object. `None` for formats with any number of files.
    fn required_path(&self) -> Option<&'static str> {
        None
    }
    /// Whether a file of this format shows the folder is a Patina project, so a missing
    /// required file (such as the manifest) is created. Assets that also live outside projects
    /// (sprites, sidecars) say no: a folder of them alone is not offered an upgrade.
    fn marks_project(&self) -> bool {
        true
    }
    /// Whether this parsed document is really this format's, for a suffix other tools share. A
    /// document it does not recognize is left out of the plan, untouched.
    fn recognizes(&self, _doc: &Value) -> bool {
        true
    }
    /// The document's version. What a missing version means is the format's choice.
    fn version_of(&self, doc: &Value) -> Result<u32, String>;
    /// Writes `version` into the document.
    fn set_version(&self, doc: &mut Value, version: u32);
    /// The adjacent steps. Together they must cover every version from the oldest one this
    /// build can upgrade to `current - 1`, once each.
    fn steps(&self) -> Vec<Step>;
    /// Advice about a document at the current version (as found, or once upgraded) that no
    /// step changes but the user should act on, such as data this build refuses that a shared
    /// command fixes. Reported as warnings; it never changes the file, its version or its status.
    fn advise(&self, _doc: &Value) -> Vec<String> {
        Vec::new()
    }
    /// Decode the complete document, preserving unknown keys. Adjacent steps
    /// mutate this value and pass it to `encode`, so a version-only projection
    /// would lose data. The default reads the entire JSON document.
    fn decode(&self, _path: &str, bytes: &[u8]) -> Result<Value, Issue> {
        serde_json::from_slice(bytes).map_err(|e| {
            Issue::new(
                "upgrade.not_json",
                format!("The file is not valid JSON: {e}."),
                "Fix the file (or restore it from a backup), then inspect again.",
            )
        })
    }
    /// Validate and encode the current result. Source-preserving codecs receive
    /// the exact original bytes, including comments and line endings. `None`
    /// means this plan synthesizes a missing required document.
    fn encode(
        &self,
        _ctx: &StepContext<'_>,
        _original: Option<&[u8]>,
        doc: Value,
    ) -> Result<EncodedDocument, String> {
        self.finish(doc).map(EncodedDocument::text)
    }
    /// Restrict each owner's companion namespace. Claiming a different primary,
    /// a recovery copy or another owner's output is always refused.
    fn owns_companion(&self, _owner: &str, _path: &str) -> bool {
        false
    }
    /// Checks a document at the current version with this build's own reader and returns the
    /// text to write.
    fn finish(&self, doc: Value) -> Result<String, String> {
        pretty_json(&doc)
    }
}

/// What a host appends to a file's path for its crash-recovery copy (`engine_scene`'s
/// `autosave_path_for` uses this). A file the upgrade would rewrite while such a copy is beside
/// it needs a decision first: once rewritten, the copy would no longer be recovered over it.
pub const RECOVERY_COPY_SUFFIX: &str = ".autosave.json";

/// Pretty JSON with a trailing newline.
pub fn pretty_json(doc: &Value) -> Result<String, String> {
    serde_json::to_string_pretty(doc)
        .map(|mut s| {
            s.push('\n');
            s
        })
        .map_err(|e| e.to_string())
}

/// Reads an unsigned version field. A missing field is `missing`. A whole number beyond `u32`
/// is from no build this one knows, so it reads as `u32::MAX` (newer), never wrapped.
pub fn version_field(doc: &Value, key: &str, missing: u32) -> Result<u32, String> {
    match doc.get(key) {
        None => Ok(missing),
        Some(v) => v
            .as_u64()
            .map(|n| u32::try_from(n).unwrap_or(u32::MAX))
            .ok_or_else(|| format!("`{key}` is not a whole number.")),
    }
}

/// A registration that cannot be accepted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RegistryError {
    /// Stable code, such as `upgrade.duplicate_format`.
    pub code: &'static str,
    /// The format's ID.
    pub format: String,
    /// What is wrong.
    pub message: String,
}

impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}): {}", self.code, self.format, self.message)
    }
}

impl std::error::Error for RegistryError {}

struct Registered {
    format: Box<dyn Format>,
    info: FormatInfo,
    steps: BTreeMap<u32, Step>,
    oldest: u32,
}

/// The formats a host knows.
#[derive(Default)]
pub struct Registry {
    formats: Vec<Registered>,
}

impl Registry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a format. Refuses a duplicate ID, a step at or past the current version, a
    /// repeated step, a gap in the chain, or a required file the format does not own.
    pub fn register(&mut self, format: Box<dyn Format>) -> Result<(), RegistryError> {
        let info = format.info();
        let err = |code, message: String| RegistryError {
            code,
            format: info.id.to_owned(),
            message,
        };
        if info.id.trim().is_empty() {
            return Err(err("upgrade.bad_format", "The format ID is empty.".into()));
        }
        if self.formats.iter().any(|r| r.info.id == info.id) {
            return Err(err(
                "upgrade.duplicate_format",
                "A format with this ID is already registered.".into(),
            ));
        }
        if let Some(path) = format.required_path()
            && !format.owns(path)
        {
            return Err(err(
                "upgrade.bad_format",
                format!("The required file `{path}` is not owned by the format."),
            ));
        }
        let mut steps = BTreeMap::new();
        for step in format.steps() {
            if step.from >= info.current {
                return Err(err(
                    "upgrade.bad_step",
                    format!(
                        "A step from version {} is at or past the current version {}.",
                        step.from, info.current
                    ),
                ));
            }
            if steps.insert(step.from, step).is_some() {
                return Err(err(
                    "upgrade.duplicate_step",
                    format!("Two steps read version {}.", step.from),
                ));
            }
        }
        let oldest = steps.keys().next().copied().unwrap_or(info.current);
        for v in oldest..info.current {
            if !steps.contains_key(&v) {
                return Err(err(
                    "upgrade.missing_step",
                    format!("No step upgrades version {v} to {}.", v + 1),
                ));
            }
        }
        self.formats.push(Registered {
            format,
            info,
            steps,
            oldest,
        });
        Ok(())
    }

    /// The files every current project has, one per format that declares one.
    pub fn required_paths(&self) -> Vec<&'static str> {
        self.formats
            .iter()
            .filter_map(|r| r.format.required_path())
            .collect()
    }

    /// The registered formats, each with the oldest version this build upgrades.
    pub fn formats(&self) -> Vec<FormatSummary> {
        self.formats
            .iter()
            .map(|r| FormatSummary {
                id: r.info.id,
                name: r.info.name,
                current: r.info.current,
                oldest_upgradable: r.oldest,
                steps: r
                    .steps
                    .values()
                    .map(|s| StepSummary {
                        from: s.from,
                        to: s.from + 1,
                        summary: s.summary,
                    })
                    .collect(),
            })
            .collect()
    }

    /// Plans an upgrade of a project in memory. `files` lists every regular file in the
    /// project (project-relative, `/`-separated); `read` returns an owned file's bytes.
    /// Nothing is written.
    pub fn plan(
        &self,
        files: &[String],
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> UpgradePlan {
        let mut sorted: Vec<String> = files.to_vec();
        sorted.sort();
        sorted.dedup();
        let mut reports = Vec::new();
        let mut review = output::Review::new(self, &sorted);
        for path in &sorted {
            let owners: Vec<&Registered> = self
                .formats
                .iter()
                .filter(|r| r.format.owns(path))
                .collect();
            match owners.as_slice() {
                [] => {}
                [one] => {
                    let (original, identity) = match read(path)
                        .map_err(|e| {
                            Issue::new(
                                "upgrade.unreadable",
                                e,
                                "Fix or move the file, then inspect the upgrade again.",
                            )
                        })
                        .and_then(|bytes| ByteReport::measure(path, &bytes).map(|id| (bytes, id)))
                    {
                        Ok(input) => input,
                        Err(issue) => {
                            reports.push(FileReport::blocked(
                                path,
                                one.info,
                                None,
                                FileStatus::Unreadable,
                                issue,
                            ));
                            continue;
                        }
                    };
                    let doc = match one.format.decode(path, &original) {
                        Ok(doc) if one.format.recognizes(&doc) => doc,
                        Ok(_) => continue,
                        Err(issue) => {
                            review.source(path, Some(identity));
                            reports.push(FileReport::blocked(
                                path,
                                one.info,
                                None,
                                FileStatus::Unreadable,
                                issue,
                            ));
                            continue;
                        }
                    };
                    reports.push(review_file(
                        &mut review,
                        one,
                        path,
                        doc,
                        Some((original, identity)),
                        read,
                    ));
                }
                many => {
                    let ids: Vec<&str> = many.iter().map(|r| r.info.id).collect();
                    reports.push(FileReport::blocked(
                        path,
                        many[0].info,
                        None,
                        FileStatus::Ambiguous,
                        Issue::new(
                            "upgrade.ambiguous_format",
                            format!("More than one format claims this file: {}.", ids.join(", ")),
                            "This is an engine bug; report it with the file name.",
                        ),
                    ));
                }
            }
        }
        let marks_project = reports.iter().any(|rep| {
            self.formats
                .iter()
                .any(|r| r.info.id == rep.format && r.format.marks_project())
        });
        if marks_project {
            for r in &self.formats {
                if let Some(path) = r.format.required_path()
                    && sorted.binary_search_by(|p| p.as_str().cmp(path)).is_err()
                {
                    reports.push(review_file(
                        &mut review,
                        r,
                        path,
                        Value::Object(serde_json::Map::new()),
                        None,
                        read,
                    ));
                }
            }
        }
        reports.sort_by(|a, b| a.path.cmp(&b.path));
        UpgradePlan::new(reports, review)
    }
}

/// A registered format, as reports list it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FormatSummary {
    pub id: &'static str,
    pub name: &'static str,
    pub current: u32,
    pub oldest_upgradable: u32,
    pub steps: Vec<StepSummary>,
}

/// One registered step, as reports list it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StepSummary {
    pub from: u32,
    pub to: u32,
    pub summary: &'static str,
}

fn review_file(
    review: &mut output::Review<'_>,
    r: &Registered,
    path: &str,
    doc: Value,
    original: Option<(Vec<u8>, ByteReport)>,
    read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
) -> FileReport {
    review.source(path, original.as_ref().map(|(_, id)| id.clone()));
    let (mut report, result) = upgrade_one(
        r,
        path,
        doc,
        original.as_ref().map(|(data, _)| data.as_slice()),
        review.names,
    );
    if let Some(encoded) = result
        && let Err(issue) = review.propose(r.format.as_ref(), &mut report, original, encoded, read)
    {
        report.status = FileStatus::Failed;
        report.issue = Some(issue);
    }
    report
}

fn upgrade_one(
    r: &Registered,
    path: &str,
    mut doc: Value,
    original: Option<&[u8]>,
    files: &[String],
) -> (FileReport, Option<EncodedDocument>) {
    let info = r.info;
    let found = if original.is_none() {
        0
    } else {
        match r.format.version_of(&doc) {
            Ok(v) => v,
            Err(e) => {
                return (
                    FileReport::blocked(
                        path,
                        info,
                        None,
                        FileStatus::Unreadable,
                        Issue::new(
                            "upgrade.bad_version",
                            e,
                            "Write a whole-number version, or restore the file from a backup.",
                        ),
                    ),
                    None,
                );
            }
        }
    };
    let mut report = FileReport {
        path: path.to_owned(),
        format: info.id,
        format_name: info.name,
        found: original.as_ref().map(|_| found),
        current: info.current,
        status: FileStatus::Current,
        creates: original.is_none(),
        steps: Vec::new(),
        warnings: Vec::new(),
        decisions: Vec::new(),
        issue: None,
    };
    if found > info.current {
        report.status = FileStatus::Future;
        report.issue = Some(Issue::new(
            "upgrade.future_version",
            format!(
                "Made by a newer Patina: version {found}, and this build reads up to version {}.",
                info.current
            ),
            "Open the project with the Patina that made it, or a newer one. This build will not change it.",
        ));
        return (report, None);
    }
    if found == info.current {
        report.warnings = r.format.advise(&doc);
        return (report, None);
    }
    if found < r.oldest {
        report.status = FileStatus::TooOld;
        report.issue = Some(Issue::new(
            "upgrade.too_old",
            format!(
                "Version {found} is older than this build can upgrade (oldest {}).",
                r.oldest
            ),
            "Upgrade it with an older Patina release first, then with this one.",
        ));
        return (report, None);
    }
    let ctx = StepContext {
        path,
        project_files: files,
    };
    for v in found..info.current {
        let step = r.steps[&v];
        let applied = (step.apply)(&mut doc, &ctx).and_then(|notes| {
            // The range ends before current, so advancing once cannot overflow u32.
            let next = v + 1;
            r.format.set_version(&mut doc, next);
            // Do not pass a malformed intermediate document to the next step.
            // The final version is separately checked on the actual encoded bytes.
            if next < info.current {
                let seen = r.format.version_of(&doc)?;
                if seen != next {
                    return Err(format!("Expected intermediate version {next}, got {seen}."));
                }
            }
            Ok(notes)
        });
        match applied {
            Ok(notes) => {
                report.warnings.extend(notes.warnings.iter().cloned());
                report.decisions.extend(notes.decisions.iter().cloned());
                report.steps.push(StepReport {
                    from: v,
                    to: v + 1,
                    summary: step.summary,
                    changes: notes.changes,
                });
            }
            Err(e) => {
                report.status = FileStatus::Failed;
                report.issue = Some(Issue::new(
                    "upgrade.step_failed",
                    format!("The step from version {v} to {} failed: {e}", v + 1),
                    "Fix what it names, or report it with the file, then inspect again.",
                ));
                return (report, None);
            }
        }
    }
    report.warnings.extend(r.format.advise(&doc));
    let result = r.format.encode(&ctx, original, doc).and_then(|encoded| {
        // Re-open the precise bytes, including owner-specific framing. An
        // encoder cannot silently produce another version or a foreign file.
        let bytes = encoded.primary.as_bytes();
        if !u64::try_from(bytes.len()).is_ok_and(|n| n <= MAX_UPGRADE_FILE_BYTES) {
            return Err(format!("Output exceeds {MAX_UPGRADE_FILE_BYTES} bytes."));
        }
        let loaded = r
            .format
            .decode(path, bytes)
            .map_err(|issue| issue.message)?;
        if !r.format.recognizes(&loaded) {
            return Err(format!("The result is not recognized as {}.", info.id));
        }
        let version = r.format.version_of(&loaded)?;
        if version != info.current {
            return Err(format!("Expected version {}, got {version}.", info.current));
        }
        Ok(encoded)
    });
    let encoded = match result {
        Ok(t) => t,
        Err(e) => {
            report.status = FileStatus::Failed;
            report.issue = Some(Issue::new(
                "upgrade.result_invalid",
                format!("The upgraded file does not load in this build: {e}"),
                "Fix what it names in the original, or report it with the file, then inspect again.",
            ));
            return (report, None);
        }
    };
    let copy = format!("{path}{RECOVERY_COPY_SUFFIX}");
    if files.binary_search(&copy).is_ok() {
        report.decisions.push(format!(
            "`{copy}`, a crash-recovery copy of this file's unsaved changes, is beside it. Open the project in Studio and recover or discard those changes (or remove the copy), then inspect again: once this file is upgraded, the copy would no longer be recovered over it."
        ));
    }
    report.status = if report.decisions.is_empty() {
        FileStatus::Upgrade
    } else {
        FileStatus::NeedsDecision
    };
    (report, Some(encoded))
}

/// A failing check in an upgrade report or filesystem transaction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Comparison {
    pub expected: String,
    pub got: String,
}

/// A structured problem with one file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Issue {
    /// Stable code, such as `upgrade.future_version`.
    pub code: &'static str,
    pub message: String,
    pub hint: String,
    /// A failing output may be a companion of the report's primary file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<Box<Comparison>>,
}

impl Issue {
    pub fn new(code: &'static str, message: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            hint: hint.into(),
            path: None,
            comparison: None,
        }
    }

    fn at(mut self, path: &str, expected: impl Into<String>, got: impl Into<String>) -> Self {
        self.path = Some(path.to_owned());
        self.comparison = Some(Box::new(Comparison {
            expected: expected.into(),
            got: got.into(),
        }));
        self
    }
}

/// Where one file stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FileStatus {
    /// Already at the current version; left alone.
    Current,
    /// Will be upgraded.
    Upgrade,
    /// Upgradable, but a step needs a person's decision first.
    NeedsDecision,
    /// Made by a newer Patina; never changed.
    Future,
    /// Older than the oldest version this build upgrades.
    TooOld,
    /// Could not be read, parsed, or versioned.
    Unreadable,
    /// A step failed, or the result did not load.
    Failed,
    /// More than one format claims the file.
    Ambiguous,
}

impl FileStatus {
    /// Whether this status stops the upgrade from being applied.
    pub fn blocks(self) -> bool {
        !matches!(self, Self::Current | Self::Upgrade)
    }
}

/// One file in a plan.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FileReport {
    pub path: String,
    pub format: &'static str,
    pub format_name: &'static str,
    /// The version found, or `None` when the file does not exist yet (or could not be read).
    pub found: Option<u32>,
    pub current: u32,
    pub status: FileStatus,
    /// Whether the upgrade creates this file.
    pub creates: bool,
    pub steps: Vec<StepReport>,
    pub warnings: Vec<String>,
    pub decisions: Vec<String>,
    pub issue: Option<Issue>,
}

impl FileReport {
    fn blocked(
        path: &str,
        info: FormatInfo,
        found: Option<u32>,
        status: FileStatus,
        issue: Issue,
    ) -> Self {
        Self {
            path: path.to_owned(),
            format: info.id,
            format_name: info.name,
            found,
            current: info.current,
            status,
            creates: false,
            steps: Vec::new(),
            warnings: Vec::new(),
            decisions: Vec::new(),
            issue: Some(issue),
        }
    }
}

/// One step run on one file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct StepReport {
    pub from: u32,
    pub to: u32,
    pub summary: &'static str,
    pub changes: Vec<String>,
}

/// Where the whole project stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    /// Every known file is current. Applying does nothing.
    Current,
    /// Some files will be upgraded and nothing blocks it.
    Ready,
    /// At least one file blocks the upgrade; nothing will be written.
    Blocked,
}

/// File counts in a plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PlanCounts {
    pub current: u64,
    pub upgrade: u64,
    pub blocked: u64,
}

/// The dry-run result: what an upgrade would do, file by file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UpgradePlan {
    /// Identifies the exact source set and proposed outputs in this review.
    /// Applying requires it, so what is applied is what was reviewed.
    pub plan_id: String,
    pub status: PlanStatus,
    /// A project-wide refusal, separate from file-specific diagnostics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub issue: Option<Issue>,
    pub counts: PlanCounts,
    pub files: Vec<FileReport>,
    /// All recognized primary inputs and companion preconditions, sorted by path.
    pub inputs: Vec<InputReport>,
    /// Publication order. Write dependencies first, then primaries, retire last.
    pub outputs: Vec<OutputReport>,
    pub storage: StorageReport,
    #[serde(skip)]
    payloads: output::Payloads,
}

impl UpgradePlan {
    fn new(files: Vec<FileReport>, mut review: output::Review<'_>) -> Self {
        review.order();
        let mut counts = PlanCounts::default();
        for f in &files {
            match f.status {
                FileStatus::Current => counts.current += 1,
                FileStatus::Upgrade => counts.upgrade += 1,
                _ => counts.blocked += 1,
            }
        }
        let (plan_id, issue) = match plan_digest(&files, &review) {
            Ok(id) => (id, None),
            Err(issue) => (String::new(), Some(issue)),
        };
        let status = if issue.is_some() || counts.blocked > 0 {
            PlanStatus::Blocked
        } else if counts.upgrade > 0 {
            PlanStatus::Ready
        } else {
            PlanStatus::Current
        };
        Self {
            plan_id,
            issue,
            status,
            counts,
            files,
            inputs: review.inputs,
            outputs: review.outputs,
            storage: review.storage,
            payloads: review.payloads,
        }
    }

    /// The report as JSON.
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// The report as plain text for people.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        let headline = match self.status {
            PlanStatus::Current => "Everything is current. Nothing to upgrade.".to_owned(),
            PlanStatus::Ready => format!(
                "{} file(s) can be upgraded; {} already current.",
                self.counts.upgrade, self.counts.current
            ),
            PlanStatus::Blocked if self.issue.is_some() => {
                "The project upgrade is blocked.".to_owned()
            }
            PlanStatus::Blocked => format!(
                "Blocked: {} file(s) need attention before anything is upgraded.",
                self.counts.blocked
            ),
        };
        out.push_str(&format!("Project upgrade report\n\n{headline}\n"));
        if !self.plan_id.is_empty() {
            out.push_str(&format!("Plan ID {}\n", self.plan_id));
        }
        if let Some(i) = &self.issue {
            out.push_str(&format!("  {} ({}). {}\n", i.message, i.code, i.hint));
        }
        for f in &self.files {
            if f.status == FileStatus::Current {
                if !f.warnings.is_empty() {
                    out.push_str(&format!(
                        "\n{} ({}): version {} [current]\n",
                        f.path, f.format_name, f.current
                    ));
                    for w in &f.warnings {
                        out.push_str(&format!("  Warning: {w}\n"));
                    }
                }
                continue;
            }
            let found = f
                .found
                .map_or_else(|| "missing".to_owned(), |v| format!("version {v}"));
            out.push_str(&format!(
                "\n{} ({}): {found} -> version {} [{}]\n",
                f.path,
                f.format_name,
                f.current,
                status_word(f.status)
            ));
            for s in &f.steps {
                out.push_str(&format!("  - {} -> {}: {}\n", s.from, s.to, s.summary));
                for c in &s.changes {
                    out.push_str(&format!("      {c}\n"));
                }
            }
            for w in &f.warnings {
                out.push_str(&format!("  Warning: {w}\n"));
            }
            for d in &f.decisions {
                out.push_str(&format!("  Needs a decision: {d}\n"));
            }
            if let Some(i) = &f.issue {
                out.push_str(&format!("  {} ({}). {}\n", i.message, i.code, i.hint));
            }
        }
        let current: Vec<&str> = self
            .files
            .iter()
            .filter(|f| f.status == FileStatus::Current && f.warnings.is_empty())
            .map(|f| f.path.as_str())
            .collect();
        if !current.is_empty() {
            out.push_str(&format!("\nAlready current: {}\n", current.join(", ")));
        }
        if !self.inputs.is_empty() {
            out.push_str("\nReviewed inputs\n");
            for i in &self.inputs {
                out.push_str(&format!("  {} — {}\n", i.path, output::describe(&i.before)));
            }
        }
        if !self.outputs.is_empty() {
            out.push_str(&format!(
                "\nPublication order ({} bytes to back up, {} bytes to stage, plus filesystem and journal overhead)\n",
                self.storage.backup_bytes, self.storage.staged_bytes));
            for o in &self.outputs {
                out.push_str(&format!(
                    "  {} {} ({}, owner {}) — {} -> {}\n",
                    o.action,
                    o.path,
                    o.encoding,
                    o.owner,
                    output::describe(&o.before),
                    output::describe(&o.after)
                ));
            }
        }
        out
    }
}

fn status_word(s: FileStatus) -> &'static str {
    match s {
        FileStatus::Current => "current",
        FileStatus::Upgrade => "will upgrade",
        FileStatus::NeedsDecision => "needs a decision",
        FileStatus::Future => "newer Patina",
        FileStatus::TooOld => "too old",
        FileStatus::Unreadable => "unreadable",
        FileStatus::Failed => "failed",
        FileStatus::Ambiguous => "ambiguous",
    }
}

/// Bind paths available to steps, versions, decisions, source and result
/// hashes, absence, and publication order. The plan ID is an ephemeral review
/// token. Earlier journal records retain their original IDs for recovery.
fn plan_digest(files: &[FileReport], review: &output::Review<'_>) -> Result<String, Issue> {
    let mut buf = b"patina.upgrade_plan.v2\0".to_vec();
    // All fields in these reports are strings, booleans or fixed-width values.
    // One JSON tuple gives unambiguous framing without any native-width lengths.
    let fields = (
        review.names,
        files,
        &review.inputs,
        &review.outputs,
        review.storage,
    );
    serde_json::to_writer(&mut buf, &fields).map_err(|error| {
        Issue::new(
            "upgrade.report_failed",
            format!("Cannot encode the project review: {error}."),
            "Report the unreadable upgrade review before applying any changes.",
        )
    })?;
    Ok(sha256_hex(&buf))
}
