//! Headless-testable Studio **Project Files** explorer & persistent Document Tabs (`T-35`,
//! `docs/design/studio-project-files.md`, and `docs/studio-design/explorer-*.png`).
//!
//! Features:
//! - Familiar top-level project folders (`Maps`, `Scripts`, `Sprites`, `Sounds`, `Prefabs`, `Libraries`)
//!   plus preservation of user-created subfolders on disk.
//! - Live search filter (`Ctrl+Shift+F`) that restores prior folder expansion & row selection when cleared.
//! - Keyboard tree traversal (`ArrowUp`, `ArrowDown`, `ArrowLeft`, `ArrowRight`, `Home`, `End`, `Enter` to open,
//!   `Ctrl+Enter` to place prefab/character at the map cell cursor).
//! - One working document tab per canonical asset identity (`Map`, `Script`, or `InspectorPreview`),
//!   disambiguating duplicate basenames via parent folders, preserving unsaved drafts & undo stacks,
//!   supporting side-by-side `Map + Script` split view, and guarding dirty tab closes (`Save / Discard / Cancel`).

use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};

/// Left navigation rail mode in `Simple` & `Compact` layouts (`Map` tools vs `Files` tree).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LeftRailMode {
    /// Contextual Map tools (`Tiles | Place | Inspector`).
    #[default]
    MapTools,
    /// Project `Files` tree (`Maps`, `Scripts`, `Sprites`, `Sounds`, `Prefabs`, `Libraries`).
    Files,
}

/// The Files entry of the behaviors that come with Patina. No file is at this path.
pub const BUILT_IN_LIBRARY: &str = "libraries/built_in";

/// Folder holding a project's libraries. Each folder in it with a script is one.
const LIBRARIES: &str = "libraries";

/// `rel_path` without its `libraries/` folder, when it is in one, whatever its case.
fn in_libraries(rel_path: &str) -> Option<&str> {
    rel_path
        .split_once('/')
        .filter(|(top, _)| top.eq_ignore_ascii_case(LIBRARIES))
        .map(|(_, rest)| rest)
}

/// Where a new behavior goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BehaviorPlace {
    /// The project's own scripts, `behaviors/`.
    Scripts,
    /// A library the project has, by its folder ([`ProjectExplorerState::libraries`]).
    Library(String),
    /// Another folder of scripts, project-relative (`"behaviors/ai"`, `"libraries/village/npc"`).
    Folder(String),
    /// A new library, by the name typed for it.
    NewLibrary(String),
}

/// Asset category of a file or folder inside the Studio `Files` tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectItemKind {
    /// Collapsible directory (`Maps`, `Scripts`, user subfolder, etc.).
    Folder,
    /// `*.scene.json` map document.
    MapScene,
    /// `*.pscript` Patina Script behavior.
    Script,
    /// `*.sprite` / `*.png` sprite or tileset asset.
    Sprite,
    /// `*.ogg` / `*.wav` audio asset.
    Sound,
    /// `*.prefab.json` reusable entity prefab.
    Prefab,
    /// `*.glb` self-contained static 3D model asset.
    Model3d,
    /// Read-only behaviors that come with Patina, to copy into a project.
    InstalledLibrary,
}

impl ProjectItemKind {
    /// Accessible plain-English type noun for screen readers & tooltips.
    pub const fn type_label(self) -> &'static str {
        match self {
            Self::Folder => "Folder",
            Self::MapScene => "Map scene",
            Self::Script => "Patina Script",
            Self::Sprite => "Sprite",
            Self::Sound => "Sound",
            Self::Prefab => "Prefab",
            Self::Model3d => "3D model",
            Self::InstalledLibrary => "Built-in library (read-only)",
        }
    }
}

/// One authored or discovered entry inside the project tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectFileEntry {
    /// Canonical project-relative path (`"Maps/meadowbrook_sample.scene.json"`, `"behaviors/guide.pscript"`).
    pub rel_path: String,
    /// Top-level or nested folder path (`"Maps"`, `"Scripts"`, `"Sprites"`, `"Sounds"`, `"Prefabs"`, `"Libraries"`, or `"Scripts/north"`).
    pub parent_folder: String,
    /// Display basename (`"meadowbrook_sample.scene.json"`, `"guide.pscript"`).
    pub display_name: String,
    /// Semantic item category.
    pub kind: ProjectItemKind,
    /// Optional prefab slug for `Ctrl+Enter` / drag placement (`Some("npc.ranger")`, `Some("npc.villager")`).
    pub placeable_prefab: Option<String>,
    /// Optional pinned version string for installed read-only libraries (`Some("1.2.0")`).
    pub library_version: Option<String>,
    /// True when a scene/script references this path on disk or in manifest, and the file is absent!
    pub is_missing: bool,
}

/// Flattened visible row in the `Files` tree used for both rendering and deterministic keyboard navigation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisibleTreeRow {
    /// Unique row key (`"folder:Maps"` or `"file:behaviors/guide.pscript"`).
    pub key: String,
    /// Nesting depth (`0` = top folder, `1+` = child folder or file).
    pub depth: usize,
    /// Whether this row is a folder (`Some(expanded)`) or a leaf asset (`None`).
    pub folder_expanded: Option<bool>,
    /// Folder path when `folder_expanded.is_some()`, or `rel_path` when leaf.
    pub target_path: String,
    /// Display label.
    pub label: String,
    /// Item category.
    pub kind: ProjectItemKind,
    /// True if this file (or any child in this folder) has unsaved edits.
    pub is_unsaved: bool,
    /// Error count on this file (or summed inside this folder).
    pub error_count: usize,
    /// Warning count on this file (or summed inside this folder).
    pub warning_count: usize,
    /// True if missing on disk.
    pub is_missing: bool,
    /// Optional placeable prefab ID (`Ctrl+Enter`).
    pub placeable_prefab: Option<String>,
    /// Optional read-only library version badge.
    pub library_version: Option<String>,
    /// Child item count for folders.
    pub child_count: usize,
}

/// Kind of persistent open tab in the Studio Document Tab Bar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenTabKind {
    /// Scene map editor tab (`Maps/meadowbrook_sample.scene.json`).
    MapScene {
        /// Canonical project-relative path.
        rel_path: String,
    },
    /// `.pscript` behavior editor tab (`behaviors/guide.pscript`).
    Script {
        /// Canonical project-relative path.
        rel_path: String,
    },
    /// Read-only or inspector preview tab for Sprite / Sound / Prefab / Library / Missing file.
    AssetPreview {
        /// Canonical project-relative path.
        rel_path: String,
        /// Asset category.
        kind: ProjectItemKind,
        /// True when the referenced asset is missing on disk.
        is_missing: bool,
    },
}

impl OpenTabKind {
    /// Canonical project-relative path key (ensuring at most ONE tab per asset identity!).
    pub fn canonical_path(&self) -> &str {
        match self {
            Self::MapScene { rel_path }
            | Self::Script { rel_path }
            | Self::AssetPreview { rel_path, .. } => rel_path,
        }
    }
}

/// Pending inline/modal file operation inside the `Files` explorer (`Rename`, `Move`, `Trash`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingFileDialog {
    /// Rename `old_rel` to `new_name` within its current parent directory.
    Rename {
        /// Canonical project-relative source path.
        old_rel: String,
        /// Editable basename.
        new_name: String,
    },
    /// Move `old_rel` into `target_dir` (`"behaviors/north"`, `"scenes/ caves"`, etc.).
    Move {
        /// Canonical project-relative source path.
        old_rel: String,
        /// Editable destination directory.
        target_dir: String,
    },
    /// Name a new behavior, and choose where it goes and what it starts from.
    NewBehavior {
        /// The name as typed.
        name: String,
        /// `BehaviorTemplateKind::slug` of the template it starts from.
        template: String,
        /// Where it goes.
        place: BehaviorPlace,
    },
    /// Name a new prefab, and choose the space of the maps it is for.
    NewPrefab {
        /// The name as typed.
        name: String,
        /// Chosen here for good: a prefab never changes space.
        space: crate::document::Space,
    },
    /// Confirm moving `rel_path` to recoverable project Trash (showing dependent entities).
    ConfirmTrash {
        /// Canonical project-relative path.
        rel_path: String,
        /// Human-readable dependent entity descriptions.
        dependents: Vec<String>,
    },
}

/// The `patina.behavior.asset` references a script rename re-pointed in one map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapReferences {
    /// Project-relative path of the map.
    pub map: String,
    /// Scene entities re-pointed, in id order.
    pub entities: Vec<u64>,
    /// Set when the map was not open and was rewritten on disk.
    pub disk: Option<DiskRewrite>,
}

/// A map file a rename rewrote on disk: its text before and after. Undo File Action writes
/// `before` back while the file still holds `after`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskRewrite {
    /// The file's text before the rename.
    pub before: String,
    /// The text the rename wrote.
    pub after: String,
}

/// The `patina.behavior.asset` reference a script rename re-pointed in one prefab: the
/// prefab's own reference (`components.patina.behavior.asset`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefabReferences {
    /// Project-relative path of the prefab file.
    pub prefab: String,
    /// Set when the prefab was not held as a draft and was rewritten on disk.
    pub disk: Option<DiskRewrite>,
}

/// A crash-recovery copy (`<file>.autosave.json`) of a map or prefab that a script rename
/// rewrote on disk. Recovery copies are files, never held in memory, so every host rewrites them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveryReferences {
    /// Project-relative path of the recovery copy.
    pub recovery: String,
    /// Project-relative path of the map or prefab it recovers.
    pub file: String,
    /// For a map's copy, the entities re-pointed, in id order; empty for a prefab's.
    pub entities: Vec<u64>,
    /// The copy's text before and after.
    pub disk: DiskRewrite,
}

/// Everything a script rename re-points, each in path order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScriptReferences {
    /// The maps, with their entities.
    pub maps: Vec<MapReferences>,
    /// The prefabs.
    pub prefabs: Vec<PrefabReferences>,
    /// The recovery copies of maps and prefabs.
    pub recovery: Vec<RecoveryReferences>,
}

/// Reversible file-explorer operation record (`Undo` restores disk file, tree entry, tab, and references).
#[derive(Debug, Clone)]
pub enum FileUndoRecord {
    /// Undo a new map and only the scripts created alongside it.
    #[cfg(not(target_family = "wasm"))]
    CreatedMap {
        /// Project-relative map path.
        rel_path: String,
        /// Exact text for each file owned by this action, map first.
        files: Vec<(String, String)>,
        /// Parent folders created by this action, in creation order.
        folders: Vec<crate::file_ops::maps::CreatedFolder>,
    },
    /// Undo creating a new `.pscript` file.
    Created {
        /// Canonical project-relative path created.
        rel_path: String,
        /// Whether a file was written under `project_root`.
        wrote_disk: bool,
        /// The text written. Undo deletes the file only while it still holds exactly this.
        source: String,
    },
    /// Undo renaming or moving `old_rel` -> `new_rel`.
    RenamedOrMoved {
        /// Previous canonical project-relative path.
        old_rel: String,
        /// New canonical project-relative path.
        new_rel: String,
        /// The maps whose `patina.behavior.asset` references were re-pointed from `old_rel` to
        /// `new_rel`, in path order.
        references: Vec<MapReferences>,
        /// The prefabs whose own `patina.behavior.asset` was re-pointed, in path order.
        prefabs: Vec<PrefabReferences>,
        /// The recovery copies of maps and prefabs re-pointed, in path order.
        recovery: Vec<RecoveryReferences>,
        /// Whether a file was moved on disk under `project_root`.
        moved_disk: bool,
    },
    /// Undo moving a file to Trash.
    Trashed {
        /// Previous `ProjectFileEntry`.
        entry: ProjectFileEntry,
        /// Text for hosts without a script draft store.
        script_source: Option<String>,
        /// Script edits, history and disk baseline for hosts with a draft store.
        script: Option<Box<crate::drafts::TrashedScript>>,
        /// Unsaved prefab edits, their undo history, disk baseline and recovery ownership.
        prefab: Option<Box<crate::drafts::PrefabDraft>>,
        /// Where each trashed file now lives: `(project-relative path, path in the project's
        /// `.patina-trash` folder)`, the file first, then its companions. Empty when nothing was
        /// on disk.
        trashed: Vec<(String, std::path::PathBuf)>,
        /// Whether `entry` remained as `is_missing = true` because entities still referenced it.
        kept_as_missing: bool,
    },
}

/// State of the Studio `Files` tree, filter, keyboard cursor, persistent document tabs, and side-by-side split.
#[derive(Debug, Clone)]
pub struct ProjectExplorerState {
    /// Project display title (`"Meadowbrook Starter"` or directory name).
    pub project_name: String,
    /// Optional project root directory on desktop (`None` until opened from/saved to disk).
    #[cfg(not(target_family = "wasm"))]
    pub project_root: Option<PathBuf>,
    /// Active left rail mode in `Simple` & `Compact` layouts.
    pub rail_mode: LeftRailMode,
    /// Known folders in display order (preserves standard folders + user-created subfolders).
    pub folders: Vec<String>,
    /// Expanded folder set while unfiltered.
    pub expanded_folders: BTreeSet<String>,
    /// Saved `(expanded_folders, selected_row_key)` captured right before typing a non-empty filter!
    saved_pre_filter_state: Option<(BTreeSet<String>, Option<String>)>,
    /// Live search filter (`Ctrl+Shift+F`).
    pub filter_query: String,
    /// One-shot focus request for the `Files` filter box (`Ctrl+Shift+F` / `Search` rail).
    pub request_filter_focus: bool,
    /// One-shot focus request for the `Files` tree keyboard navigation widget.
    pub request_tree_focus: bool,
    /// Currently highlighted row key in the `Files` tree (`"folder:Maps"` or `"file:..."`).
    pub selected_row_key: Option<String>,
    /// Registered/discovered project entries keyed by `rel_path`.
    pub entries: BTreeMap<String, ProjectFileEntry>,
    /// Ordered open document tabs (at most one per `canonical_path()`).
    pub open_tabs: Vec<OpenTabKind>,
    /// Index into `open_tabs` of the currently active tab.
    pub active_tab: usize,
    /// When `true` and a `.pscript` tab is open alongside the Map, renders Map + `.pscript` side by side!
    pub split_script_beside_map: bool,
    /// Pending dirty-tab close prompt (`Some(tab_index)` offers Save / Discard / Cancel).
    pub pending_close_dirty_tab: Option<usize>,
    /// Pending `Rename`, `Move`, or `Move to Trash` dialog in the `Files` panel.
    pub pending_file_dialog: Option<PendingFileDialog>,
    /// Recoverable undo stack for File Explorer operations (`create`, `rename`, `move`, `trash`).
    pub file_undo_stack: Vec<FileUndoRecord>,
    /// Status banner shown when opening a missing asset or read-only library.
    pub inspector_banner: Option<String>,
    /// What the last project scan skipped and why (symbolic links, special files, oversized
    /// prefabs), so nothing is dropped silently.
    pub scan_notes: Vec<ProjectScanNote>,
}

/// One entry the project scan skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectScanNote {
    /// Stable code: `project.scan.symlink_skipped`, `project.scan.not_a_file`,
    /// `project.scan.too_deep`, `project.scan.prefab_too_large` or
    /// `project.scan.prefab_unreadable`.
    pub code: &'static str,
    /// Project-relative path of the entry.
    pub rel_path: String,
    /// What was found and what to do about it.
    pub detail: String,
}

/// Folders deeper than this below a project's top-level folders are not scanned. A policy
/// limit, far beyond any hand-made project layout.
pub const MAX_PROJECT_SCAN_DEPTH: u32 = 32;

/// Largest `patina.project.json` Studio reads, in bytes. A policy limit.
pub const MAX_PROJECT_MANIFEST_BYTES: u64 = 1024 * 1024;

/// A project's `patina.project.json`, if it is a regular file of at most
/// [`MAX_PROJECT_MANIFEST_BYTES`]. Anything else (missing, a pipe that would block the open, a
/// link, too large) reads as no manifest.
#[cfg(not(target_family = "wasm"))]
pub fn read_project_manifest(root: &Path) -> Option<String> {
    use std::io::Read;
    let path = root.join("patina.project.json");
    let meta = std::fs::symlink_metadata(&path).ok()?;
    if !meta.is_file() || meta.len() > MAX_PROJECT_MANIFEST_BYTES {
        return None;
    }
    let mut text = String::new();
    std::fs::File::open(&path)
        .ok()?
        .take(MAX_PROJECT_MANIFEST_BYTES)
        .read_to_string(&mut text)
        .ok()?;
    Some(text)
}

/// Largest `.prefab.json` the scan reads to find a prefab's name, in bytes. A policy limit;
/// larger files are still listed, without a name.
pub const MAX_PREFAB_SCAN_BYTES: u64 = 1024 * 1024;

impl Default for ProjectExplorerState {
    fn default() -> Self {
        Self::new_with_sample()
    }
}

impl ProjectExplorerState {
    /// Creates the default starter project layout (`Maps`, `Scripts`, `Sprites`, `Sounds`, `Prefabs`, `Libraries`).
    pub fn new_with_sample() -> Self {
        let folders = vec![
            "Maps".to_owned(),
            "Scripts".to_owned(),
            "Sprites".to_owned(),
            "Sounds".to_owned(),
            "Prefabs".to_owned(),
            "Libraries".to_owned(),
        ];
        let expanded_folders: BTreeSet<String> = ["Maps", "Scripts", "Prefabs"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        let mut entries = BTreeMap::new();
        let starter_items = [
            ProjectFileEntry {
                rel_path: "scenes/meadowbrook_sample.scene.json".to_owned(),
                parent_folder: "Maps".to_owned(),
                display_name: "meadowbrook_sample.scene.json".to_owned(),
                kind: ProjectItemKind::MapScene,
                placeable_prefab: None,
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "behaviors/guide.pscript".to_owned(),
                parent_folder: "Scripts".to_owned(),
                display_name: "guide.pscript".to_owned(),
                kind: ProjectItemKind::Script,
                placeable_prefab: None,
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "sprites/nana_wren.png".to_owned(),
                parent_folder: "Sprites".to_owned(),
                display_name: "nana_wren.png".to_owned(),
                kind: ProjectItemKind::Sprite,
                placeable_prefab: Some("npc.ranger".to_owned()),
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "sprites/villager.png".to_owned(),
                parent_folder: "Sprites".to_owned(),
                display_name: "villager.png".to_owned(),
                kind: ProjectItemKind::Sprite,
                placeable_prefab: Some("npc.villager".to_owned()),
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "sprites/cottage.png".to_owned(),
                parent_folder: "Sprites".to_owned(),
                display_name: "cottage.png".to_owned(),
                kind: ProjectItemKind::Sprite,
                placeable_prefab: Some("prop.cottage".to_owned()),
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "sounds/meadow_breeze.ogg".to_owned(),
                parent_folder: "Sounds".to_owned(),
                display_name: "meadow_breeze.ogg".to_owned(),
                kind: ProjectItemKind::Sound,
                placeable_prefab: None,
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "prefabs/guide_ranger.prefab.json".to_owned(),
                parent_folder: "Prefabs".to_owned(),
                display_name: "guide_ranger.prefab.json".to_owned(),
                kind: ProjectItemKind::Prefab,
                placeable_prefab: Some("npc.ranger".to_owned()),
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "prefabs/town_villager.prefab.json".to_owned(),
                parent_folder: "Prefabs".to_owned(),
                display_name: "town_villager.prefab.json".to_owned(),
                kind: ProjectItemKind::Prefab,
                placeable_prefab: Some("npc.villager".to_owned()),
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "prefabs/oak_tree.prefab.json".to_owned(),
                parent_folder: "Prefabs".to_owned(),
                display_name: "oak_tree.prefab.json".to_owned(),
                kind: ProjectItemKind::Prefab,
                placeable_prefab: Some("prop.oak_tree".to_owned()),
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: "prefabs/milestone_waystone.prefab.json".to_owned(),
                parent_folder: "Prefabs".to_owned(),
                display_name: "milestone_waystone.prefab.json".to_owned(),
                kind: ProjectItemKind::Prefab,
                placeable_prefab: Some("prop.waystone".to_owned()),
                library_version: None,
                is_missing: false,
            },
            ProjectFileEntry {
                rel_path: BUILT_IN_LIBRARY.to_owned(),
                parent_folder: "Libraries".to_owned(),
                display_name: "Built-in behaviors".to_owned(),
                kind: ProjectItemKind::InstalledLibrary,
                placeable_prefab: None,
                library_version: None,
                is_missing: false,
            },
        ];
        for item in starter_items {
            entries.insert(item.rel_path.clone(), item);
        }

        let initial_map = "scenes/meadowbrook_sample.scene.json".to_owned();
        Self {
            project_name: "Meadowbrook".to_owned(),
            #[cfg(not(target_family = "wasm"))]
            project_root: None,
            rail_mode: LeftRailMode::MapTools,
            folders,
            expanded_folders,
            saved_pre_filter_state: None,
            filter_query: String::new(),
            request_filter_focus: false,
            request_tree_focus: false,
            selected_row_key: Some(format!("file:{initial_map}")),
            entries,
            open_tabs: vec![OpenTabKind::MapScene {
                rel_path: initial_map,
            }],
            active_tab: 0,
            split_script_beside_map: false,
            pending_close_dirty_tab: None,
            pending_file_dialog: None,
            file_undo_stack: Vec::new(),
            inspector_banner: None,
            scan_notes: Vec::new(),
        }
    }

    /// Updates the filter string (`Ctrl+Shift+F`). Saving pre-filter expansion & selection on transition
    /// from empty -> non-empty, and restoring both when the filter is cleared (`studio-project-files.md` §1)!
    pub fn set_filter(&mut self, new_query: String) {
        let was_empty = self.filter_query.trim().is_empty();
        let now_empty = new_query.trim().is_empty();

        if was_empty && !now_empty {
            self.saved_pre_filter_state =
                Some((self.expanded_folders.clone(), self.selected_row_key.clone()));
        } else if !was_empty
            && now_empty
            && let Some((saved_exp, saved_sel)) = self.saved_pre_filter_state.take()
        {
            self.expanded_folders = saved_exp;
            if saved_sel.is_some() {
                self.selected_row_key = saved_sel;
            }
        }
        self.filter_query = new_query;
    }

    /// Clears the filter text and what typing it saved, with nothing restored: Files for another
    /// project starts unfiltered, as a fresh session's does.
    pub fn reset_filter(&mut self) {
        self.filter_query.clear();
        self.saved_pre_filter_state = None;
    }

    /// Ensures a `.pscript` asset is registered in `self.entries` (creating any user subfolder too!).
    pub fn register_script_entry(&mut self, rel_path: &str, is_missing: bool) {
        let normalized = rel_path.replace('\\', "/");
        let basename = normalized
            .rsplit('/')
            .next()
            .unwrap_or(&normalized)
            .to_owned();
        let parent_dir = normalized
            .rsplit_once('/')
            .map(|(dir, _)| dir)
            .unwrap_or("Scripts");
        let folder = if let Some(rest) = in_libraries(&normalized) {
            let folder = rest.rsplit_once('/').map_or_else(
                || "Libraries".to_owned(),
                |(dir, _)| format!("Libraries/{dir}"),
            );
            self.add_library_folder(&folder);
            folder
        } else if matches!(
            parent_dir,
            "behaviors" | "Behaviors" | "Scripts" | "scripts"
        ) {
            "Scripts".to_owned()
        } else {
            let trimmed = parent_dir
                .strip_prefix("behaviors/")
                .or_else(|| parent_dir.strip_prefix("Behaviors/"))
                .or_else(|| parent_dir.strip_prefix("Scripts/"))
                .or_else(|| parent_dir.strip_prefix("scripts/"))
                .unwrap_or(parent_dir);
            let custom = format!("Scripts/{trimmed}");
            if !self.folders.contains(&custom) {
                self.folders.push(custom.clone());
                self.expanded_folders.insert(custom.clone());
            }
            custom
        };

        self.entries.insert(
            normalized.clone(),
            ProjectFileEntry {
                rel_path: normalized,
                parent_folder: folder,
                display_name: basename,
                kind: ProjectItemKind::Script,
                placeable_prefab: None,
                library_version: None,
                is_missing,
            },
        );
    }

    /// Ensures a `.glb` 3D model asset is registered in `self.entries` and lazily surfaces the
    /// `"Models"` folder (plus any user subfolder) in `self.folders` when `.glb` models exist.
    pub fn register_model3d_entry(&mut self, rel_path: &str) {
        let normalized = rel_path.replace('\\', "/");
        let basename = normalized
            .rsplit('/')
            .next()
            .unwrap_or(&normalized)
            .to_owned();
        let parent_dir = normalized
            .rsplit_once('/')
            .map(|(dir, _)| dir)
            .unwrap_or("Models");
        if !self.folders.iter().any(|f| f == "Models") {
            let insert_at = self
                .folders
                .iter()
                .position(|f| f == "Libraries")
                .unwrap_or(self.folders.len());
            self.folders.insert(insert_at, "Models".to_owned());
            self.expanded_folders.insert("Models".to_owned());
        }
        let folder = if matches!(parent_dir, "models" | "Models" | "meshes" | "Meshes") {
            "Models".to_owned()
        } else {
            let trimmed = parent_dir
                .strip_prefix("models/")
                .or_else(|| parent_dir.strip_prefix("Models/"))
                .or_else(|| parent_dir.strip_prefix("meshes/"))
                .or_else(|| parent_dir.strip_prefix("Meshes/"))
                .unwrap_or(parent_dir);
            let mut acc = "Models".to_owned();
            for seg in trimmed.split('/').filter(|s| !s.is_empty()) {
                acc = format!("{acc}/{seg}");
            }
            self.add_model_folder(&acc);
            acc
        };
        self.entries.insert(
            normalized.clone(),
            ProjectFileEntry {
                rel_path: normalized,
                parent_folder: folder,
                display_name: basename,
                kind: ProjectItemKind::Model3d,
                placeable_prefab: None,
                library_version: None,
                is_missing: false,
            },
        );
    }

    /// Lists the model subfolder `folder` (`"Models/props/crates"`) and every folder above it,
    /// keeping `Models/*` subfolders right after `"Models"` (before `"Libraries"`) in segment-sorted
    /// tree order.
    fn add_model_folder(&mut self, folder: &str) {
        if folder == "Models" || self.folders.iter().any(|f| f == folder) {
            return;
        }
        let mut models: Vec<String> = Vec::new();
        self.folders.retain(|f| {
            let is_sub = f.starts_with("Models/");
            if is_sub {
                models.push(f.clone());
            }
            !is_sub
        });
        let mut at = folder;
        loop {
            if !models.iter().any(|f| f == at) {
                models.push(at.to_owned());
                self.expanded_folders.insert(at.to_owned());
            }
            match at.rsplit_once('/') {
                Some((up, _)) if up != "Models" => at = up,
                _ => break,
            }
        }
        models.sort_by(|a, b| a.split('/').cmp(b.split('/')));
        let start = self
            .folders
            .iter()
            .position(|f| f == "Models")
            .map_or(self.folders.len(), |i| i + 1);
        self.folders.splice(start..start, models);
        self.expanded_folders.insert("Models".to_owned());
    }

    /// Lists the library folder `folder` (`"Libraries/village/npc"`) and every folder above it,
    /// keeping the libraries right after `Libraries` in tree order, so a folder in a library
    /// always comes under that library's own row.
    fn add_library_folder(&mut self, folder: &str) {
        if folder == "Libraries" || self.folders.iter().any(|f| f == folder) {
            return;
        }
        let mut libraries: Vec<String> = Vec::new();
        self.folders.retain(|f| {
            let library = f.starts_with("Libraries/");
            if library {
                libraries.push(f.clone());
            }
            !library
        });
        let mut at = folder;
        loop {
            if !libraries.iter().any(|f| f == at) {
                libraries.push(at.to_owned());
                self.expanded_folders.insert(at.to_owned());
            }
            match at.rsplit_once('/') {
                Some((up, _)) if up != "Libraries" => at = up,
                _ => break,
            }
        }
        // Segment by segment, so `village/npc` stays under `village` before `village-2`.
        libraries.sort_by(|a, b| a.split('/').cmp(b.split('/')));
        let start = self
            .folders
            .iter()
            .position(|f| f == "Libraries")
            .map_or(self.folders.len(), |i| i + 1);
        self.folders.splice(start..start, libraries);
        self.expanded_folders.insert("Libraries".to_owned());
    }

    /// The project folder that the Files folder `folder` (`"Scripts/ai"`,
    /// `"Libraries/village/npc"`) shows, found from a file listed in it or below it.
    pub fn folder_dir(&self, folder: &str) -> Option<String> {
        let below = format!("{folder}/");
        self.entries
            .values()
            .filter(|e| e.kind == ProjectItemKind::Script)
            .find_map(|e| {
                let suffix = if e.parent_folder == folder {
                    ""
                } else if e.parent_folder.starts_with(&below) {
                    e.parent_folder.get(folder.len()..)?
                } else {
                    return None;
                };
                let (dir, _) = e.rel_path.rsplit_once('/')?;
                dir.strip_suffix(suffix).map(str::to_owned)
            })
    }

    /// Drops the sample sprites, sounds and prefabs of a project without the samples. The
    /// built-in behaviors stay: every project can copy them.
    pub fn drop_sample_entries(&mut self) {
        self.entries
            .retain(|_, e| e.kind == ProjectItemKind::InstalledLibrary);
    }

    /// The project's libraries: each folder in `libraries/` that holds a script, as a
    /// project-relative folder (`"libraries/village"`), in order.
    pub fn libraries(&self) -> Vec<String> {
        let found: BTreeSet<String> = self
            .entries
            .values()
            .filter(|e| e.kind == ProjectItemKind::Script)
            .filter_map(|e| {
                let rest = in_libraries(&e.rel_path)?;
                let (name, _) = rest.split_once('/')?;
                let top = e.rel_path.len().checked_sub(rest.len())?;
                Some(format!("{}{name}", e.rel_path.get(..top)?))
            })
            .collect();
        found.into_iter().collect()
    }

    /// Ensures a `*.prefab.json` asset is registered under `Prefabs`.
    pub fn register_prefab_entry(&mut self, rel_path: &str, prefab_id: Option<String>) {
        let normalized = rel_path.replace('\\', "/");
        let basename = normalized
            .rsplit('/')
            .next()
            .unwrap_or(&normalized)
            .to_owned();
        self.entries.insert(
            normalized.clone(),
            ProjectFileEntry {
                rel_path: normalized,
                parent_folder: "Prefabs".to_owned(),
                display_name: basename,
                kind: ProjectItemKind::Prefab,
                placeable_prefab: prefab_id,
                library_version: None,
                is_missing: false,
            },
        );
    }

    /// Ensures a `*.scene.json` map asset is registered under `Maps` (replacing the starter placeholder if needed).
    pub fn register_map_entry(&mut self, rel_path: &str) {
        let normalized = rel_path.replace('\\', "/");
        let basename = normalized
            .rsplit('/')
            .next()
            .unwrap_or(&normalized)
            .to_owned();
        self.entries.insert(
            normalized.clone(),
            ProjectFileEntry {
                rel_path: normalized.clone(),
                parent_folder: "Maps".to_owned(),
                display_name: basename,
                kind: ProjectItemKind::MapScene,
                placeable_prefab: None,
                library_version: None,
                is_missing: false,
            },
        );
    }

    /// Point open tabs on `old` at `new` after a rename or move.
    pub fn rename_open_tabs(&mut self, old: &str, new: &str) {
        for tab in &mut self.open_tabs {
            match tab {
                OpenTabKind::MapScene { rel_path }
                | OpenTabKind::Script { rel_path }
                | OpenTabKind::AssetPreview { rel_path, .. }
                    if rel_path == old =>
                {
                    new.clone_into(rel_path);
                }
                _ => {}
            }
        }
    }

    /// Focuses an existing open tab for `rel_path` or appends a new tab, returning `(tab_index, OpenTabKind)`.
    pub fn open_or_focus_tab(&mut self, tab: OpenTabKind) -> (usize, OpenTabKind) {
        let target = tab.canonical_path().to_owned();
        if let Some(idx) = self
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == target)
        {
            self.active_tab = idx;
            return (idx, self.open_tabs[idx].clone());
        }
        self.open_tabs.push(tab.clone());
        let idx = self.open_tabs.len() - 1;
        self.active_tab = idx;
        (idx, tab)
    }

    /// Computes disambiguated tab titles (`guide.pscript`, or `north/gate.pscript` vs `south/gate.pscript`
    /// when two open tabs share the same basename!).
    pub fn disambiguated_tab_titles(&self) -> Vec<String> {
        let mut basename_counts: BTreeMap<String, usize> = BTreeMap::new();
        for tab in &self.open_tabs {
            let p = tab.canonical_path();
            let base = p.rsplit('/').next().unwrap_or(p).to_owned();
            *basename_counts.entry(base).or_insert(0) += 1;
        }
        self.open_tabs
            .iter()
            .map(|tab| {
                let p = tab.canonical_path();
                // It has no file: the tab says what it is, as its row does.
                if p == BUILT_IN_LIBRARY {
                    return "Built-in behaviors".to_owned();
                }
                let base = p.rsplit('/').next().unwrap_or(p);
                if basename_counts.get(base).copied().unwrap_or(0) > 1 {
                    // Include immediate parent folder to disambiguate!
                    let parts: Vec<&str> = p.split('/').collect();
                    if parts.len() >= 2 {
                        format!("{}/{base}", parts[parts.len() - 2])
                    } else {
                        p.to_owned()
                    }
                } else {
                    base.to_owned()
                }
            })
            .collect()
    }

    /// Builds the flattened visible tree rows honoring `filter_query`, `expanded_folders`,
    /// live dirty state, and diagnostic counts.
    pub fn build_visible_rows(
        &self,
        is_path_dirty: impl Fn(&str) -> bool,
        diagnostics_for_path: impl Fn(&str) -> (usize, usize),
    ) -> Vec<VisibleTreeRow> {
        let q = self.filter_query.trim().to_ascii_lowercase();
        let filtering = !q.is_empty();
        let mut rows = Vec::new();

        for folder in &self.folders {
            let mut folder_children: Vec<&ProjectFileEntry> = self
                .entries
                .values()
                .filter(|e| &e.parent_folder == folder)
                .collect();
            folder_children.sort_by(|a, b| a.display_name.cmp(&b.display_name));

            let matching_children: Vec<&ProjectFileEntry> = if filtering {
                folder_children
                    .iter()
                    .copied()
                    .filter(|e| {
                        e.display_name.to_ascii_lowercase().contains(&q)
                            || e.rel_path.to_ascii_lowercase().contains(&q)
                            || folder.to_ascii_lowercase().contains(&q)
                    })
                    .collect()
            } else {
                folder_children.clone()
            };

            if folder.starts_with("Libraries/") || folder.starts_with("Models/") {
                // Dynamic subfolders under `Libraries/` and `Models/` show only while populated
                // and while their ancestor folders are expanded.
                let below = format!("{folder}/");
                if !self
                    .entries
                    .values()
                    .any(|e| e.parent_folder == *folder || e.parent_folder.starts_with(&below))
                {
                    continue;
                }
                // A folder in a library shows only while the folders above it are open.
                let mut up = folder.as_str();
                let mut shut = false;
                while let Some((parent, _)) = up.rsplit_once('/') {
                    shut |= !self.expanded_folders.contains(parent);
                    up = parent;
                }
                if shut && !filtering {
                    continue;
                }
            }
            if filtering && matching_children.is_empty() {
                continue;
            }

            let mut folder_unsaved = false;
            let mut folder_errs = 0usize;
            let mut folder_warns = 0usize;
            let mut folder_missing = false;
            for ch in &folder_children {
                if is_path_dirty(&ch.rel_path) {
                    folder_unsaved = true;
                }
                let (er, wa) = diagnostics_for_path(&ch.rel_path);
                folder_errs += er;
                folder_warns += wa;
                if ch.is_missing {
                    folder_missing = true;
                }
            }

            let expanded = filtering || self.expanded_folders.contains(folder);
            let folder_depth = folder.matches('/').count();
            rows.push(VisibleTreeRow {
                key: format!("folder:{folder}"),
                depth: folder_depth,
                folder_expanded: Some(expanded),
                target_path: folder.clone(),
                label: folder.rsplit('/').next().unwrap_or(folder).to_owned(),
                kind: ProjectItemKind::Folder,
                is_unsaved: folder_unsaved,
                error_count: folder_errs,
                warning_count: folder_warns,
                is_missing: folder_missing,
                placeable_prefab: None,
                library_version: None,
                child_count: matching_children.len(),
            });

            if expanded {
                for ch in matching_children {
                    let dirty = is_path_dirty(&ch.rel_path);
                    let (er, wa) = diagnostics_for_path(&ch.rel_path);
                    rows.push(VisibleTreeRow {
                        key: format!("file:{}", ch.rel_path),
                        depth: folder_depth + 1,
                        folder_expanded: None,
                        target_path: ch.rel_path.clone(),
                        label: ch.display_name.clone(),
                        kind: ch.kind,
                        is_unsaved: dirty,
                        error_count: er,
                        warning_count: wa,
                        is_missing: ch.is_missing,
                        placeable_prefab: ch.placeable_prefab.clone(),
                        library_version: ch.library_version.clone(),
                        child_count: 0,
                    });
                }
            }
        }
        rows
    }

    /// Moves keyboard selection by `delta` (`-1` = Up, `+1` = Down) within `visible_rows`.
    pub fn move_selection(&mut self, visible_rows: &[VisibleTreeRow], delta: isize) {
        if visible_rows.is_empty() {
            return;
        }
        let cur_idx = self
            .selected_row_key
            .as_ref()
            .and_then(|k| visible_rows.iter().position(|r| &r.key == k))
            .unwrap_or(0);
        let next_idx =
            (cur_idx as isize + delta).clamp(0, visible_rows.len() as isize - 1) as usize;
        self.selected_row_key = Some(visible_rows[next_idx].key.clone());
    }

    /// Jumps keyboard selection to the first (`Home`) or last (`End`) visible row.
    pub fn jump_selection_endpoint(&mut self, visible_rows: &[VisibleTreeRow], to_end: bool) {
        let row = if to_end {
            visible_rows.last()
        } else {
            visible_rows.first()
        };
        if let Some(r) = row {
            self.selected_row_key = Some(r.key.clone());
        }
    }

    /// Expands (`expand = true` / `ArrowRight`) or collapses (`expand = false` / `ArrowLeft`) the selected folder
    /// (or selects the parent folder when pressing `ArrowLeft` on a file row!).
    pub fn set_selected_expanded(&mut self, visible_rows: &[VisibleTreeRow], expand: bool) {
        let Some(sel_key) = self.selected_row_key.clone() else {
            return;
        };
        let Some(row) = visible_rows.iter().find(|r| r.key == sel_key) else {
            return;
        };
        if row.folder_expanded.is_some() {
            if expand {
                self.expanded_folders.insert(row.target_path.clone());
            } else {
                self.expanded_folders.remove(&row.target_path);
            }
        } else if !expand && let Some(entry) = self.entries.get(&row.target_path) {
            self.selected_row_key = Some(format!("folder:{}", entry.parent_folder));
        }
    }

    /// Scans a real project directory on disk, preserving user-created folders inside `Maps`, `Scripts`, etc.!
    #[cfg(not(target_family = "wasm"))]
    pub fn scan_project_directory(&mut self, root: &Path, active_scene_rel: &str) {
        self.project_root = Some(root.to_path_buf());
        if let Some(name) = root.file_name().and_then(|s| s.to_str())
            && !name.is_empty()
        {
            self.project_name = name.to_owned();
        }
        let is_external_custom_project =
            !root.join("scenes").join("meadowbrook.scene.json").exists()
                && (root.join("Prefabs").is_dir() || root.join("assets").is_dir());
        if is_external_custom_project {
            // External project has its own real assets/prefabs: clear sample virtual Sprites/Sounds/Prefabs!
            self.entries
                .retain(|_, e| matches!(e.kind, ProjectItemKind::InstalledLibrary));
        } else {
            // Reset Map/Script/Model3d entries to reflect the actual project directory while keeping built-in Sprites/Prefabs/Libraries available.
            self.entries.retain(|_, e| {
                !matches!(
                    e.kind,
                    ProjectItemKind::MapScene | ProjectItemKind::Script | ProjectItemKind::Model3d
                )
            });
        }
        self.folders
            .retain(|f| f != "Models" && !f.starts_with("Models/"));
        self.expanded_folders
            .retain(|f| f != "Models" && !f.starts_with("Models/"));

        self.open_tabs.clear();
        self.pending_close_dirty_tab = None;
        self.open_or_focus_tab(OpenTabKind::MapScene {
            rel_path: active_scene_rel.to_owned(),
        });
        self.register_map_entry(active_scene_rel);

        self.scan_notes.clear();
        // Read actual on-disk top-level directory names so exact casing (`Maps`, `Behaviors`,
        // `Prefabs`, `scenes`, `behaviors`, `scripts`, `assets`) is preserved on case-insensitive Windows!
        // Entry types come from `DirEntry::file_type`, which does not follow symbolic links:
        // links are skipped (as `engine_sprite` refuses them in project paths), so a link loop
        // cannot make the scan endless or list files many times over.
        if let Ok(top_entries) = std::fs::read_dir(root) {
            let mut dirs: Vec<PathBuf> = Vec::new();
            for entry in top_entries.flatten() {
                let path = entry.path();
                if entry.file_type().is_ok_and(|t| t.is_symlink()) {
                    self.note_skipped_link(root, &path);
                    continue;
                }
                if entry.file_type().is_ok_and(|t| t.is_dir()) {
                    dirs.push(path);
                }
            }
            dirs.retain(|p| {
                p.file_name().and_then(|s| s.to_str()).is_some_and(|name| {
                    matches!(
                        name.to_ascii_lowercase().as_str(),
                        "maps"
                            | "scenes"
                            | "behaviors"
                            | "scripts"
                            | LIBRARIES
                            | "prefabs"
                            | "assets"
                            | "sprites"
                            | "sounds"
                            | "audio"
                            | "models"
                            | "meshes"
                    )
                })
            });
            dirs.sort();
            for sub_dir in dirs {
                self.scan_subdir_recursive(root, &sub_dir, 0);
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn note(&mut self, code: &'static str, root: &Path, path: &Path, detail: String) {
        let rel_path = path
            .strip_prefix(root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        self.scan_notes.push(ProjectScanNote {
            code,
            rel_path,
            detail,
        });
    }

    #[cfg(not(target_family = "wasm"))]
    fn note_skipped_link(&mut self, root: &Path, path: &Path) {
        self.note(
            "project.scan.symlink_skipped",
            root,
            path,
            "Symbolic links are not followed in a project. Move or copy the files into the \
             project folder."
                .to_owned(),
        );
    }

    /// The prefab ID a file offers for placing, read only if it is a regular file of at most
    /// [`MAX_PREFAB_SCAN_BYTES`]. A prefab whose space no map can use, such as a 3D one, is
    /// listed without one.
    #[cfg(not(target_family = "wasm"))]
    fn prefab_name_from(&mut self, root: &Path, path: &Path) -> Option<String> {
        let len = match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.is_file() => meta.len(),
            Ok(_) => return None, // Not a regular file; the walk already noted it.
            Err(e) => {
                self.note(
                    "project.scan.prefab_unreadable",
                    root,
                    path,
                    format!("Could not read the prefab: {e}."),
                );
                return None;
            }
        };
        if len > MAX_PREFAB_SCAN_BYTES {
            self.note(
                "project.scan.prefab_too_large",
                root,
                path,
                format!(
                    "The prefab is {len} bytes; at most {MAX_PREFAB_SCAN_BYTES} are read to find \
                     its name. It is listed without one."
                ),
            );
            return None;
        }
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) => {
                self.note(
                    "project.scan.prefab_unreadable",
                    root,
                    path,
                    format!("Could not read the prefab: {e}."),
                );
                return None;
            }
        };
        if let Err(crate::SceneSdkError::Space(_)) = crate::PrefabDocument::from_json(&text)
            .and_then(|prefab| crate::document::check_prefab_opens(&prefab))
        {
            return None;
        }
        serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .and_then(|v| {
                v.get("prefab_id")
                    .or_else(|| v.get("name"))
                    .and_then(|s| s.as_str())
                    .map(str::to_owned)
            })
    }

    #[cfg(not(target_family = "wasm"))]
    fn scan_subdir_recursive(&mut self, root: &Path, dir: &Path, depth: u32) {
        if depth >= MAX_PROJECT_SCAN_DEPTH {
            self.note(
                "project.scan.too_deep",
                root,
                dir,
                format!(
                    "Folders more than {MAX_PROJECT_SCAN_DEPTH} levels deep are not scanned. \
                     Move the files up."
                ),
            );
            return;
        }
        let Ok(read) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<(PathBuf, std::fs::FileType)> = read
            .filter_map(|e| e.ok())
            .filter_map(|d| d.file_type().ok().map(|t| (d.path(), t)))
            .collect();
        paths.sort_by(|a, b| a.0.cmp(&b.0));
        for (path, file_type) in paths {
            if file_type.is_symlink() {
                self.note_skipped_link(root, &path);
            } else if !file_type.is_dir() && !file_type.is_file() {
                // FIFOs, sockets and devices: opening one could block the scan forever.
                self.note(
                    "project.scan.not_a_file",
                    root,
                    &path,
                    "Not a regular file or folder (a pipe, socket or device); skipped.".to_owned(),
                );
            } else if file_type.is_dir() {
                // A library may use any name, `source` or `art` too: it holds only scripts.
                let in_library = path
                    .strip_prefix(root)
                    .ok()
                    .and_then(|rel| rel.components().next())
                    .is_some_and(|top| {
                        top.as_os_str()
                            .to_str()
                            .is_some_and(|t| t.eq_ignore_ascii_case(LIBRARIES))
                    });
                let skip_raw = path.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                    let nl = n.to_ascii_lowercase();
                    nl.starts_with('.')
                        || !in_library
                            && matches!(
                                nl.as_str(),
                                "art"
                                    | "art-tests"
                                    | "source"
                                    | "mannequin"
                                    | "masks"
                                    | "candidates"
                                    | "rejected"
                                    | "hd"
                            )
                });
                if !skip_raw {
                    self.scan_subdir_recursive(root, &path, depth.saturating_add(1));
                }
            } else if let Ok(rel) = path.strip_prefix(root) {
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                let rel_lower = rel_str.to_ascii_lowercase();
                // Prefabs and other files are loaded from their own folders only, so one listed
                // here could not be used.
                if in_libraries(&rel_str).is_some() && !rel_lower.ends_with(".pscript") {
                    continue;
                }
                if crate::project_path::has_scene_json_suffix(&rel_str) {
                    self.register_map_entry(&rel_str);
                } else if rel_lower.ends_with(".pscript") {
                    self.register_script_entry(&rel_str, false);
                } else if rel_lower.ends_with(".prefab.json") {
                    let prefab_name = self.prefab_name_from(root, &path);
                    self.register_prefab_entry(&rel_str, prefab_name);
                } else if rel_lower.ends_with(".png")
                    && (rel_lower.starts_with("sprites/") || rel_lower.contains("/sprites/"))
                {
                    let basename = rel_str.rsplit('/').next().unwrap_or(&rel_str).to_owned();
                    self.entries.insert(
                        rel_str.clone(),
                        ProjectFileEntry {
                            rel_path: rel_str,
                            parent_folder: "Sprites".to_owned(),
                            display_name: basename,
                            kind: ProjectItemKind::Sprite,
                            placeable_prefab: None,
                            library_version: None,
                            is_missing: false,
                        },
                    );
                } else if (rel_lower.ends_with(".ogg") || rel_lower.ends_with(".wav"))
                    && (rel_lower.starts_with("sounds/")
                        || rel_lower.starts_with("audio/")
                        || rel_lower.contains("/sounds/")
                        || rel_lower.contains("/audio/"))
                {
                    let basename = rel_str.rsplit('/').next().unwrap_or(&rel_str).to_owned();
                    self.entries.insert(
                        rel_str.clone(),
                        ProjectFileEntry {
                            rel_path: rel_str,
                            parent_folder: "Sounds".to_owned(),
                            display_name: basename,
                            kind: ProjectItemKind::Sound,
                            placeable_prefab: None,
                            library_version: None,
                            is_missing: false,
                        },
                    );
                } else if rel_lower.ends_with(".glb") {
                    self.register_model3d_entry(&rel_str);
                }
            }
        }
    }
}
