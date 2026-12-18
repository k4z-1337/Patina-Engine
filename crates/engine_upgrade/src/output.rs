//! Output claims from a format and the byte-level part of a reviewed plan.

use super::{FileReport, FileStatus, Format, Issue, RECOVERY_COPY_SUFFIX, Registry, UpgradePlan};
use engine_core::digest::sha256_hex;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// A single source or output must fit this policy on every target.
pub const MAX_UPGRADE_FILE_BYTES: u64 = 64 * 1024 * 1024;
/// Bound the combined payloads retained for publication and rollback.
pub const MAX_TRANSACTION_BYTES: u64 = 512 * 1024 * 1024;

/// One owner's complete proposed result. All paths are relative to the project root.
#[derive(Debug, PartialEq, Eq)]
pub struct EncodedDocument {
    pub primary: EncodedContent,
    pub companions: Vec<Companion>,
}

impl EncodedDocument {
    pub fn text(text: String) -> Self {
        Self {
            primary: EncodedContent::Text(text),
            companions: Vec::new(),
        }
    }

    pub fn binary(bytes: Vec<u8>) -> Self {
        Self {
            primary: EncodedContent::Binary(bytes),
            companions: Vec::new(),
        }
    }
}

/// Owners choose the representation. Binary data never passes through a string.
#[derive(Debug, PartialEq, Eq)]
pub enum EncodedContent {
    Text(String),
    Binary(Vec<u8>),
}

impl EncodedContent {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Text(text) => text.as_bytes(),
            Self::Binary(bytes) => bytes,
        }
    }
}

/// A companion must be explicitly owned. Existing companions require an exact
/// lowercase SHA-256 from the source owner's reference, even for retirement.
#[derive(Debug, PartialEq, Eq)]
pub enum Companion {
    Create {
        path: String,
        bytes: Vec<u8>,
    },
    Replace {
        path: String,
        expected_sha256: String,
        bytes: Vec<u8>,
    },
    Retire {
        path: String,
        expected_sha256: String,
    },
}

/// A byte identity in a review or journal. Missing files are represented by `None`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ByteReport {
    pub bytes: u64,
    pub sha256: String,
}

impl ByteReport {
    pub(super) fn measure(path: &str, data: &[u8]) -> Result<Self, Issue> {
        let bytes = u64::try_from(data.len()).map_err(|_| too_large(path, "above u64 range"))?;
        if bytes > MAX_UPGRADE_FILE_BYTES {
            return Err(too_large(path, bytes.to_string()));
        }
        Ok(Self {
            bytes,
            sha256: sha256_hex(data),
        })
    }
}

fn too_large(path: &str, bytes: impl Into<String>) -> Issue {
    Issue::new(
        "upgrade.file_too_large",
        format!("`{path}` exceeds the {MAX_UPGRADE_FILE_BYTES}-byte upgrade file limit."),
        "Split the source into bounded files or upgrade it with a build that supports this size.",
    )
    .at(
        path,
        format!("at most {MAX_UPGRADE_FILE_BYTES} bytes"),
        bytes,
    )
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct InputReport {
    pub path: String,
    pub before: Option<ByteReport>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct OutputReport {
    pub path: String,
    /// The primary file responsible for this change.
    pub owner: String,
    pub action: &'static str,
    pub encoding: &'static str,
    pub before: Option<ByteReport>,
    pub after: Option<ByteReport>,
}

/// Exact file payload lengths. Journal, directory and filesystem overhead are additional.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize)]
pub struct StorageReport {
    pub backup_bytes: u64,
    pub staged_bytes: u64,
}

impl StorageReport {
    fn add(&mut self, output: &OutputReport) -> Result<(), Issue> {
        let too_big = || {
            let total = self
                .backup_bytes
                .checked_add(self.staged_bytes)
                .and_then(|n| n.checked_add(output.before.as_ref().map_or(0, |b| b.bytes)))
                .and_then(|n| n.checked_add(output.after.as_ref().map_or(0, |b| b.bytes)));
            Issue::new(
                "upgrade.transaction_too_large",
                format!(
                    "`{}` would exceed the {MAX_TRANSACTION_BYTES}-byte transaction limit.",
                    output.path
                ),
                "Reduce the project upgrade size or use a build that supports a larger transaction.",
            )
            .at(&output.path, format!("at most {MAX_TRANSACTION_BYTES} bytes"),
                total.map_or_else(|| "above u64 range".to_owned(), |n| n.to_string()))
        };
        let backup_bytes = self
            .backup_bytes
            .checked_add(output.before.as_ref().map_or(0, |b| b.bytes))
            .ok_or_else(too_big)?;
        let staged_bytes = self
            .staged_bytes
            .checked_add(output.after.as_ref().map_or(0, |b| b.bytes))
            .ok_or_else(too_big)?;
        if backup_bytes.checked_add(staged_bytes).ok_or_else(too_big)? > MAX_TRANSACTION_BYTES {
            return Err(too_big());
        }
        *self = Self {
            backup_bytes,
            staged_bytes,
        };
        Ok(())
    }
}

/// The legacy text view remains available for text-only callers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingWrite {
    pub original: Option<Vec<u8>>,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BinaryEdit {
    before: Option<Vec<u8>>,
    after: Option<Vec<u8>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Payloads {
    text: BTreeMap<String, PendingWrite>,
    binary: BTreeMap<String, BinaryEdit>,
}

#[cfg(not(target_family = "wasm"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Edit<'a> {
    pub path: &'a str,
    pub before: Option<&'a [u8]>,
    pub after: Option<&'a [u8]>,
}

impl UpgradePlan {
    /// Text primary outputs only. Use `outputs` and `output_bytes` for a complete plan.
    pub fn writes(&self) -> &BTreeMap<String, PendingWrite> {
        &self.payloads.text
    }

    /// Exact bytes to publish. Retired files and paths outside the plan have no output.
    pub fn output_bytes(&self, path: &str) -> Option<&[u8]> {
        if let Some(write) = self.payloads.text.get(path) {
            return Some(write.text.as_bytes());
        }
        self.payloads.binary.get(path)?.after.as_deref()
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn edits(&self) -> Vec<Edit<'_>> {
        self.outputs
            .iter()
            .map(|output| {
                let path = output.path.as_str();
                let before = match self.payloads.text.get(path) {
                    Some(w) => w.original.as_deref(),
                    None => self
                        .payloads
                        .binary
                        .get(path)
                        .and_then(|w| w.before.as_deref()),
                };
                Edit {
                    path,
                    before,
                    after: self.output_bytes(path),
                }
            })
            .collect()
    }
}

/// The scanner skips dot directories, but can own a file such as
/// `scenes/.draft.scene.json`. Only an existing primary can retain that leaf.
fn historical_leaf(leaf: &str) -> bool {
    leaf.strip_prefix('.')
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(stem, suffix)| {
            !stem.is_empty()
                && !suffix.is_empty()
                && !stem.starts_with("patina-")
                && !matches!(stem, "patina" | "git" | "hg" | "svn" | "env")
        })
}

/// The v1 scanner could record a Unix filename that Windows cannot open.
/// Keep the root-relative boundary when reading those names on any host.
pub(super) fn valid_recorded_path(path: &str, in_place: bool) -> bool {
    let lower = path.to_lowercase();
    let head = lower.split('/').next().unwrap_or_default();
    let mut parts = lower.split('/');
    let leaf = parts.next_back().unwrap_or_default();
    let ordinary = |part: &str| {
        !part.is_empty()
            && !part.ends_with(RECOVERY_COPY_SUFFIX)
            && !part.ends_with(".patina-upgrade-tmp")
    };
    !lower.contains(['\\', '\0'])
        && !matches!(head, "target" | "exports")
        && !matches!(head.as_bytes(), [b'a'..=b'z', b':'])
        && ordinary(leaf)
        && (!leaf.starts_with('.') || (in_place && historical_leaf(leaf)))
        && parts.all(|dir| ordinary(dir) && !dir.starts_with('.'))
}

/// Every new output must be portable, including when authored on Unix.
pub(crate) fn valid_output_path(path: &str) -> bool {
    valid_windows_path(path, false)
}

fn valid_windows_path(path: &str, in_place: bool) -> bool {
    valid_recorded_path(path, in_place)
        && !path.contains([':', '*', '?', '"', '<', '>', '|'])
        && !path.chars().any(char::is_control)
        && path.split('/').all(|part| {
            if part.ends_with(['.', ' ']) {
                return false;
            }
            let base = part
                .split('.')
                .next()
                .unwrap_or_default()
                .trim_end()
                .to_ascii_lowercase();
            !matches!(
                base.as_str(),
                "con" | "prn" | "aux" | "nul" | "conin$" | "conout$"
            ) && !base
                .strip_prefix("com")
                .or_else(|| base.strip_prefix("lpt"))
                .is_some_and(|num| {
                    matches!(
                        num,
                        "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                    )
                })
        })
}

fn conflict(path: &str) -> Issue {
    Issue::new(
        "upgrade.output_conflict",
        format!("`{path}` overlaps another project file or upgrade output."),
        "Resolve the conflicting paths and inspect again. Keep a single owner for each file.",
    )
    .at(path, "a distinct path with one owner", "overlapping paths")
}

fn stale(path: &str, expected: &str, got: &str) -> Issue {
    Issue::new(
        "upgrade.stale_output",
        format!("`{path}` does not match the expected presence or SHA-256 for this upgrade."),
        "Check the companion and its owner's reference together, then inspect again.",
    )
    .at(path, expected, got)
}

/// Remember the spelling of each directory within its parent. Index individual
/// components so a deeply nested input never stores every copy of its prefix.
/// These indices only address the in-memory spelling table.
#[derive(Default)]
struct Directories {
    children: BTreeMap<(Option<usize>, String), usize>,
    spellings: Vec<Option<String>>,
}

impl Directories {
    fn observe(&mut self, path: &str) -> bool {
        let Some((parents, _)) = path.rsplit_once('/') else {
            return true;
        };
        let mut parent = None;
        for part in parents.split('/') {
            let index = *self
                .children
                .entry((parent, part.to_lowercase()))
                .or_insert_with(|| {
                    let index = self.spellings.len();
                    self.spellings.push(Some(part.to_owned()));
                    index
                });
            if self.spellings[index].as_deref() != Some(part) {
                // Neither spelling can safely receive an output.
                self.spellings[index] = None;
                return false;
            }
            parent = Some(index);
        }
        true
    }
}

/// Index files once. A sorted prefix lookup also catches file/directory collisions.
#[derive(Default)]
pub(super) struct Paths {
    directories: Directories,
    files: BTreeSet<String>,
    aliases: BTreeSet<String>,
    claimed: BTreeSet<String>,
}

impl Paths {
    fn new(names: &[String]) -> Self {
        let mut paths = Self::default();
        for name in names {
            paths.directories.observe(name);
            let folded = name.to_lowercase();
            if !paths.files.insert(folded.clone()) {
                paths.aliases.insert(folded);
            }
        }
        paths
    }

    #[cfg(any(not(target_family = "wasm"), test))]
    pub(super) fn claim_windows_restore(&mut self, path: &str, in_place: bool) -> bool {
        valid_windows_path(path, in_place) && self.reserve(path, false).is_ok()
    }

    fn claim(&mut self, path: &str, present: bool) -> Result<(), Issue> {
        if !valid_output_path(path) {
            return Err(Issue::new(
                "upgrade.invalid_output_path",
                format!("`{path}` is not a portable project output path."),
                "Use an ordinary project-relative path outside reserved folders and recovery files.",
            ).at(path, "a portable project-relative path", path));
        }
        self.reserve(path, present)
    }

    fn reserve(&mut self, path: &str, present: bool) -> Result<(), Issue> {
        let folded = path.to_lowercase();
        let prefix = format!("{folded}/");
        if !self.directories.observe(path)
            || self.aliases.contains(&folded)
            || (!present && self.files.contains(&folded))
            || folded
                .match_indices('/')
                .any(|(end, _)| self.files.contains(&folded[..end]))
            || self
                .files
                .range(prefix.clone()..)
                .next()
                .is_some_and(|p| p.starts_with(&prefix))
            || !self.claimed.insert(folded.clone())
        {
            return Err(conflict(path));
        }
        self.files.insert(folded);
        Ok(())
    }
}

struct Prepared {
    report: OutputReport,
    original: Option<Vec<u8>>,
    proposed: Option<EncodedContent>,
}

impl Prepared {
    fn new(
        path: String,
        owner: &str,
        original: Option<Vec<u8>>,
        before: Option<ByteReport>,
        proposed: Option<EncodedContent>,
    ) -> Result<Self, Issue> {
        let encoding = if matches!(proposed, Some(EncodedContent::Text(_))) {
            "text"
        } else {
            "binary"
        };
        let after = proposed
            .as_ref()
            .map(|p| ByteReport::measure(&path, p.as_bytes()))
            .transpose()?;
        let action = if before.is_none() {
            "create"
        } else if after.is_none() {
            "retire"
        } else {
            "replace"
        };
        Ok(Self {
            report: OutputReport {
                path,
                owner: owner.to_owned(),
                action,
                encoding,
                before,
                after,
            },
            original,
            proposed,
        })
    }

    fn insert(self, payloads: &mut Payloads) -> OutputReport {
        let path = self.report.path.clone();
        match self.proposed {
            Some(EncodedContent::Text(text)) => {
                payloads.text.insert(
                    path,
                    PendingWrite {
                        original: self.original,
                        text,
                    },
                );
            }
            other => {
                let after = other.map(|encoded| match encoded {
                    EncodedContent::Binary(bytes) => bytes,
                    EncodedContent::Text(text) => text.into_bytes(),
                });
                payloads.binary.insert(
                    path,
                    BinaryEdit {
                        before: self.original,
                        after,
                    },
                );
            }
        }
        self.report
    }
}

pub(super) struct Review<'a> {
    registry: &'a Registry,
    pub names: &'a [String],
    paths: Option<Paths>,
    pub inputs: Vec<InputReport>,
    pub outputs: Vec<OutputReport>,
    pub storage: StorageReport,
    pub payloads: Payloads,
}

impl<'a> Review<'a> {
    pub fn new(registry: &'a Registry, names: &'a [String]) -> Self {
        Self {
            registry,
            names,
            paths: None,
            inputs: Vec::new(),
            outputs: Vec::new(),
            storage: StorageReport::default(),
            payloads: Payloads::default(),
        }
    }

    pub fn source(&mut self, path: &str, before: Option<ByteReport>) {
        self.inputs.push(InputReport {
            path: path.to_owned(),
            before,
        });
    }

    /// Collect an owner's complete change before exposing any of its payloads.
    pub fn propose(
        &mut self,
        format: &dyn Format,
        report: &mut FileReport,
        original: Option<(Vec<u8>, ByteReport)>,
        doc: EncodedDocument,
        read: &mut dyn FnMut(&str) -> Result<Vec<u8>, String>,
    ) -> Result<(), Issue> {
        let owner = report.path.as_str();
        let paths = self.paths.get_or_insert_with(|| Paths::new(self.names));
        // Only an in-place primary can retain a historical spelling. Its exact
        // name must be in the scan and its bytes must have loaded under that name.
        // New primaries and every companion still go through the portable check.
        if original.is_some() && valid_recorded_path(owner, true) {
            if self.names.binary_search(&report.path).is_err() {
                return Err(stale(owner, "an exact scanned primary", "absent"));
            }
            paths.reserve(owner, true)?;
        } else {
            paths.claim(owner, false)?;
        }
        let (original, before) = original.unzip();
        let primary = Prepared::new(owner.to_owned(), owner, original, before, Some(doc.primary))?;
        let mut storage = self.storage;
        storage.add(&primary.report)?;
        let mut group = vec![primary];
        for companion in doc.companions {
            let (path, expected, changed) = match companion {
                Companion::Create { path, bytes } => (path, None, Some(bytes)),
                Companion::Replace {
                    path,
                    expected_sha256,
                    bytes,
                } => (path, Some(expected_sha256), Some(bytes)),
                Companion::Retire {
                    path,
                    expected_sha256,
                } => (path, Some(expected_sha256), None),
            };
            let present = self.names.binary_search(&path).is_ok();
            paths.claim(&path, present)?;
            if self
                .registry
                .formats
                .iter()
                .any(|r| r.format.owns(&path) || r.format.required_path() == Some(&path))
            {
                return Err(conflict(&path));
            }
            if !format.owns_companion(owner, &path) {
                return Err(Issue::new(
                    "upgrade.unowned_output",
                    format!("`{owner}` has no ownership of `{path}`."),
                    "Check the source reference or fix the owner's companion rule.",
                )
                .at(&path, "a companion claimed by its primary", owner));
            }
            if expected.is_some() != present {
                return Err(stale(
                    &path,
                    expected.as_deref().unwrap_or("absent"),
                    if present { "present" } else { "absent" },
                ));
            }
            let original = if present {
                Some(read(&path).map_err(|e| {
                    Issue::new(
                        "upgrade.unreadable",
                        format!("Could not read `{path}` for `{owner}`: {e}"),
                        "Restore or repair the companion, then inspect again.",
                    )
                    .at(&path, "a readable companion", e)
                })?)
            } else {
                None
            };
            let before = original
                .as_deref()
                .map(|bytes| ByteReport::measure(&path, bytes))
                .transpose()?;
            if before.as_ref().map(|b| &b.sha256) != expected.as_ref() {
                return Err(stale(
                    &path,
                    expected.as_deref().unwrap_or("absent"),
                    before.as_ref().map_or("absent", |b| b.sha256.as_str()),
                ));
            }
            let copy = format!("{path}{RECOVERY_COPY_SUFFIX}");
            if self.names.binary_search(&copy).is_ok() {
                report.decisions.push(format!(
                    "Recover or discard `{copy}` before changing `{path}`."
                ));
                report.status = FileStatus::NeedsDecision;
            }
            let prepared = Prepared::new(
                path,
                owner,
                original,
                before,
                changed.map(EncodedContent::Binary),
            )?;
            storage.add(&prepared.report)?;
            group.push(prepared);
        }
        self.storage = storage;
        for output in group {
            let entry = output.insert(&mut self.payloads);
            if entry.path != owner {
                self.source(&entry.path, entry.before.clone());
            }
            self.outputs.push(entry);
        }
        Ok(())
    }

    pub fn order(&mut self) {
        self.inputs.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        let rank = |o: &OutputReport| {
            if o.action == "retire" {
                2
            } else if o.owner == o.path {
                1
            } else {
                0
            }
        };
        self.outputs
            .sort_unstable_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.path.cmp(&b.path)));
    }
}

pub(super) fn describe(identity: &Option<ByteReport>) -> String {
    identity.as_ref().map_or_else(
        || "absent".to_owned(),
        |b| format!("{} bytes (SHA-256 {})", b.bytes, b.sha256),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_budget_counts_both_generations_and_rejects_overflow_atomically() {
        let identity = |bytes| {
            Some(ByteReport {
                bytes,
                sha256: "synthetic".into(),
            })
        };
        let mut output = OutputReport {
            path: "old.chunk".into(),
            owner: "world".into(),
            action: "replace",
            encoding: "binary",
            before: identity(1),
            after: identity(MAX_TRANSACTION_BYTES - 1),
        };
        let mut total = StorageReport::default();
        total.add(&output).unwrap();
        assert_eq!(total.backup_bytes, 1);
        assert_eq!(total.staged_bytes, MAX_TRANSACTION_BYTES - 1);
        for len in [1, u64::from(u32::MAX), 1u64 << 32, u64::MAX] {
            output.after = identity(len);
            let mut storage = total;
            assert_eq!(
                storage.add(&output).unwrap_err().code,
                "upgrade.transaction_too_large"
            );
            assert_eq!(storage, total);
        }
    }
}
