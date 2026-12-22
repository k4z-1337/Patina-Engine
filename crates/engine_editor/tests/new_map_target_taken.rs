//! New Scene, the starter sample and creator templates, and LDtk import create a map at a path
//! derived from its name (`scenes/<slug>.scene.json`). When anything is already there, they
//! refuse before any write (`SceneSdkError::MapTargetExists`, code `scene_target_exists`), and
//! the file there stays byte for byte. They used to take the path and the next save replaced
//! the file with the new map (HANDOFF item 190's remain, ruling hub #3431).
#![cfg(not(target_family = "wasm"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_editor::{StudioModal, StudioState};
use engine_scene::SceneSdkError;
use glam::IVec2;

const MAIN: &str = "scenes/meadowbrook.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";
const KEEP: &[u8] = b"{\"not\": \"the new map\"}\n";

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "patina-map-target-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let mut seed = StudioState::new_with_sample();
        seed.bootstrap_and_open_sample_project(&root).unwrap();
        Self(root)
    }
    fn open(&self) -> StudioState {
        let mut state = StudioState::new_with_sample();
        state.open_project_directory(&self.0).unwrap();
        state
    }
    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
    /// Every path under the project with its bytes (folders as `None`), to tell any write.
    fn tree(&self) -> Vec<(PathBuf, Option<Vec<u8>>)> {
        fn walk(dir: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
            let mut entries: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap()).collect();
            entries.sort_by_key(fs::DirEntry::path);
            for entry in entries {
                let path = entry.path();
                let kind = entry.file_type().unwrap();
                if kind.is_dir() {
                    out.push((path.clone(), None));
                    walk(&path, out);
                } else if kind.is_file() {
                    out.push((path.clone(), Some(fs::read(&path).unwrap())));
                } else {
                    out.push((path, None));
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.0, &mut out);
        out
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Paints a tile that differs from the map's, leaving unsaved edits.
fn make_dirty(studio: &mut StudioState) {
    studio.selected_tile_id = 7;
    studio.paint_tile_at(IVec2::new(0, 0), None).unwrap();
    assert!(studio.undo.is_dirty());
}

fn refusal(rel: &str) -> String {
    SceneSdkError::MapTargetExists {
        path: rel.to_owned(),
    }
    .to_string()
}

/// Asserts `studio` refused creating a map at `rel`: the banner says so, the map shown is still
/// the main map, and a save afterwards writes only the main map, never `rel`.
fn assert_refused(project: &Project, studio: &mut StudioState, rel: &str, case: &str) {
    assert_eq!(
        studio.last_error_banner.as_deref(),
        Some(refusal(rel).as_str()),
        "{case}"
    );
    assert_eq!(studio.scene_path, project.path(MAIN), "{case}");
    let before = fs::read(project.path(rel)).ok();
    let _ = studio.save_scene();
    if rel == MAIN {
        let saved =
            engine_scene::SceneDocument::from_json(&fs::read_to_string(project.path(rel)).unwrap())
                .unwrap();
        assert_eq!(saved, studio.doc, "{case}");
    } else {
        assert_eq!(fs::read(project.path(rel)).ok(), before, "{case}");
    }
}

#[test]
fn new_scene_onto_a_taken_target_is_refused_and_its_dialog_stays_open() {
    let rel = "scenes/north.scene.json";
    for (case, dirty, taken_by) in [
        ("clean, an unopened map", false, "map"),
        ("unsaved edits, an unopened map", true, "map"),
        ("clean, a folder", false, "folder"),
        ("clean, a broken link", false, "broken link"),
        ("clean, the map shown", false, "shown"),
    ] {
        let project = Project::new();
        let rel = if taken_by == "shown" { MAIN } else { rel };
        match taken_by {
            "map" => fs::write(project.path(rel), KEEP).unwrap(),
            "folder" => fs::create_dir(project.path(rel)).unwrap(),
            // Windows needs a privilege to make a symlink, so the case runs on Unix only.
            "broken link" => {
                #[cfg(unix)]
                std::os::unix::fs::symlink(project.path("gone"), project.path(rel)).unwrap();
                #[cfg(not(unix))]
                continue;
            }
            _ => {}
        }
        let mut studio = project.open();
        if dirty {
            make_dirty(&mut studio);
        }
        let doc = studio.doc.clone();
        let tree = project.tree();
        let name = if taken_by == "shown" {
            "Meadowbrook"
        } else {
            " North "
        };
        studio.request_new_scene(name, 64);
        // Refused before the unsaved-changes prompt, with the dialog kept as typed.
        assert_eq!(
            studio.modal,
            Some(StudioModal::NewScene {
                space: engine_scene::document::Space::TwoD,
                name: name.to_owned(),
                tile_size: 64,
                refused: Some(refusal(rel)),
            }),
            "{case}"
        );
        assert_eq!(studio.doc, doc, "{case}");
        assert_eq!(studio.undo.is_dirty(), dirty, "{case}");
        assert_eq!(project.tree(), tree, "{case}");
        // The direct call is refused too.
        studio.new_blank_scene(name, 64);
        assert_eq!(project.tree(), tree, "{case}");
        assert_refused(&project, &mut studio, rel, case);
        if taken_by == "map" {
            assert_eq!(fs::read(project.path(rel)).unwrap(), KEEP, "{case}");
        }
    }
}

/// The target is taken after the unsaved-changes prompt opened: Save and Discard are refused
/// before saving anything or discarding any draft, and the dialog reopens as typed.
#[test]
fn a_target_taken_after_the_prompt_opened_is_refused_before_save_or_discard() {
    let rel = "scenes/north.scene.json";
    for choice in ["save", "discard"] {
        let project = Project::new();
        let mut studio = project.open();
        make_dirty(&mut studio);
        // A script draft with unsaved edits, which Discard would throw away.
        studio.open_project_file(GUIDE);
        let script = studio.scripts.drafts.documents.get_mut(GUIDE).unwrap();
        let draft = format!("{}\n# still editing", script.source);
        script.set_source(draft.clone(), &studio.scripts.drafts.behavior_registry);
        studio.open_project_file(MAIN);
        studio.request_new_scene("North", 32);
        assert!(
            matches!(studio.modal, Some(StudioModal::UnsavedChangesPrompt { .. })),
            "{choice}: {:?}",
            studio.modal
        );
        fs::write(project.path(rel), KEEP).unwrap();
        let doc = studio.doc.clone();
        let tree = project.tree();
        let refused = match choice {
            "save" => studio.confirm_save_and_continue(),
            _ => studio.confirm_discard_and_continue(),
        };
        assert!(
            matches!(refused, Err(SceneSdkError::MapTargetExists { ref path }) if path == rel),
            "{choice}: {refused:?}"
        );
        assert_eq!(
            studio.modal,
            Some(StudioModal::NewScene {
                space: engine_scene::document::Space::TwoD,
                name: "North".to_owned(),
                tile_size: 32,
                refused: Some(refusal(rel)),
            }),
            "{choice}"
        );
        assert_eq!(studio.doc, doc, "{choice}");
        assert!(studio.undo.is_dirty(), "{choice}");
        assert_eq!(
            studio.scripts.drafts.documents[GUIDE].source, draft,
            "{choice}"
        );
        assert!(studio.is_project_path_dirty(GUIDE), "{choice}");
        assert_eq!(project.tree(), tree, "{choice}: nothing saved");
    }
}

#[test]
fn every_sample_and_template_onto_a_taken_target_is_refused() {
    type Open = fn(&mut StudioState);
    let cases: [(&str, Open); 8] = [
        (
            "scenes/meadowbrook_sample.scene.json",
            StudioState::request_open_sample,
        ),
        (
            "scenes/trial_courtyard.scene.json",
            StudioState::request_open_trial_template,
        ),
        (
            "scenes/approach_road.scene.json",
            StudioState::request_open_approach_template,
        ),
        (
            "scenes/supply_waystation.scene.json",
            StudioState::request_open_supply_template,
        ),
        (
            "scenes/roster_gate.scene.json",
            StudioState::request_open_roster_template,
        ),
        (
            "scenes/reconnect_digest.scene.json",
            StudioState::request_open_digest_template,
        ),
        (
            "scenes/errand_notice_board.scene.json",
            StudioState::open_errand_notice_board_scene,
        ),
        (
            "scenes/practice_trial.scene.json",
            StudioState::open_practice_trial_scene,
        ),
    ];
    for (rel, open) in cases {
        for dirty in [false, true] {
            let project = Project::new();
            fs::write(project.path(rel), KEEP).unwrap();
            let mut studio = project.open();
            if dirty {
                make_dirty(&mut studio);
            }
            let doc = studio.doc.clone();
            let tree = project.tree();
            open(&mut studio);
            let case = format!("{rel}, dirty {dirty}");
            // No unsaved-changes prompt: the refusal comes first.
            assert_eq!(studio.modal, None, "{case}");
            assert_eq!(studio.doc, doc, "{case}");
            assert_eq!(studio.undo.is_dirty(), dirty, "{case}");
            assert_eq!(project.tree(), tree, "{case}");
            assert_refused(&project, &mut studio, rel, &case);
            assert_eq!(fs::read(project.path(rel)).unwrap(), KEEP, "{case}");
        }
    }
}

#[test]
fn an_ldtk_import_onto_a_taken_target_is_refused() {
    let ldtk =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine_tilemap/tests/fixtures/small.ldtk");
    // Where the level lands when nothing is in the way.
    let free = Project::new();
    let mut studio = free.open();
    studio.import_ldtk_from(&ldtk, Some("Level_0")).unwrap();
    let rel = studio
        .scene_path
        .strip_prefix(&free.0)
        .unwrap()
        .to_string_lossy()
        .replace('\\', "/");
    assert!(
        rel.starts_with("scenes/") && rel.ends_with(".scene.json"),
        "{rel}"
    );

    let project = Project::new();
    fs::write(project.path(&rel), KEEP).unwrap();
    let mut studio = project.open();
    let doc = studio.doc.clone();
    let tree = project.tree();
    let refused = studio.import_ldtk_from(&ldtk, Some("Level_0"));
    assert!(
        matches!(refused, Err(SceneSdkError::MapTargetExists { ref path }) if *path == rel),
        "{refused:?}"
    );
    assert_eq!(studio.doc, doc);
    assert_eq!(project.tree(), tree);
    assert_refused(&project, &mut studio, &rel, "ldtk");
    assert_eq!(fs::read(project.path(&rel)).unwrap(), KEEP);
}

/// A crash can leave unsaved work of a map that was never saved, or is gone. A new map of the
/// other space could not recover it and would replace it at the first autosave, so its name is
/// refused; one of the same space is made and offers it.
#[test]
fn new_scene_leaves_unsaved_work_of_the_other_space_alone() {
    use engine_scene::{SceneDocument, document::Space};
    let copy = "scenes/north.scene.json.autosave.json";
    let flat = SceneDocument::new_template("North", 32);
    for (left, taken) in [
        (flat.to_json_pretty().unwrap(), Space::ThreeD),
        (
            SceneDocument::new_3d("North").to_json_pretty().unwrap(),
            Space::TwoD,
        ),
    ] {
        let project = Project::new();
        fs::write(project.path(copy), &left).unwrap();
        let mut studio = project.open();
        let (doc, tree) = (studio.doc.clone(), project.tree());
        studio.request_new_scene_in(taken, "North", 32);
        let Some(StudioModal::NewScene {
            refused: Some(why), ..
        }) = &studio.modal
        else {
            panic!("{:?}", studio.modal);
        };
        assert!(why.contains("recovery"), "{why}");
        studio.new_scene(taken, "North", 32);
        assert_eq!((&studio.doc, project.tree()), (&doc, tree));
        assert_eq!(fs::read_to_string(project.path(copy)).unwrap(), left);

        let same = if taken == Space::TwoD {
            Space::ThreeD
        } else {
            Space::TwoD
        };
        studio.new_scene(same, "North", 32);
        assert_eq!(studio.modal, None);
        assert_eq!(studio.scene_path, project.path("scenes/north.scene.json"));
        assert_eq!(fs::read_to_string(project.path(copy)).unwrap(), left);
    }
}
