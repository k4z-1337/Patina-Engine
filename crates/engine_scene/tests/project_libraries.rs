//! A project library is a folder in `libraries/` holding scripts (#5343): what the Files list
//! makes of one on disk, and where a new behavior named in Studio or over MCP goes.
#![cfg(feature = "project-files")]
#![cfg(not(target_family = "wasm"))]

use engine_scene::file_ops::new_behavior_path;
use engine_scene::project_files::{BUILT_IN_LIBRARY, BehaviorPlace, ProjectExplorerState};

fn project(scripts: &[&str]) -> (tempfile::TempDir, ProjectExplorerState) {
    let dir = tempfile::tempdir().unwrap();
    for rel in scripts {
        let path = dir.path().join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "object Thing\nend\n").unwrap();
    }
    let mut files = ProjectExplorerState::new_with_sample();
    files.drop_sample_entries();
    files.scan_project_directory(dir.path(), "");
    (dir, files)
}

fn folder_rows(files: &ProjectExplorerState) -> Vec<(String, usize)> {
    files
        .build_visible_rows(|_| false, |_| (0, 0))
        .into_iter()
        .filter(|r| r.folder_expanded.is_some() && r.target_path.starts_with("Libraries"))
        .map(|r| (r.target_path, r.depth))
        .collect()
}

/// A library named as an art folder the scan skips elsewhere is still found, and a folder in
/// a library always comes under the library's own row, even with no script of its own.
#[test]
fn every_library_folder_is_listed_under_its_library() {
    let (_dir, mut files) = project(&[
        "libraries/source/gate.pscript",
        "libraries/village/zeta.pscript",
        "libraries/village/npc/a.pscript",
        "libraries/village-2/b.pscript",
        "libraries/only/deep/c.pscript",
    ]);
    assert_eq!(
        files.libraries(),
        [
            "libraries/only",
            "libraries/source",
            "libraries/village",
            "libraries/village-2"
        ]
    );
    let rows = |files: &ProjectExplorerState| folder_rows(files);
    assert_eq!(
        rows(&files),
        [
            ("Libraries".to_owned(), 0),
            ("Libraries/only".to_owned(), 1),
            ("Libraries/only/deep".to_owned(), 2),
            ("Libraries/source".to_owned(), 1),
            ("Libraries/village".to_owned(), 1),
            ("Libraries/village/npc".to_owned(), 2),
            ("Libraries/village-2".to_owned(), 1),
        ]
    );
    assert_eq!(
        files.folder_dir("Libraries/village/npc").as_deref(),
        Some("libraries/village/npc")
    );
    assert_eq!(
        files.folder_dir("Libraries/only").as_deref(),
        Some("libraries/only")
    );

    // Closing a library hides the folders inside it too.
    files.expanded_folders.remove("Libraries/village");
    assert!(
        !rows(&files)
            .iter()
            .any(|(f, _)| f == "Libraries/village/npc")
    );
}

/// A new library may not take the name of one the project has, in any case, nor the built-in
/// behaviors' place.
#[test]
fn a_new_library_needs_a_name_of_its_own() {
    let (_dir, files) = project(&["libraries/Village/greeter.pscript"]);
    let new =
        |name: &str| new_behavior_path(&files, "Shop", &BehaviorPlace::NewLibrary(name.into()));
    let taken = new("village").unwrap_err().to_string();
    assert!(taken.contains("libraries/Village"), "{taken}");
    let reserved = new("Built in").unwrap_err().to_string();
    assert!(reserved.contains("built_in"), "{reserved}");
    assert!(BUILT_IN_LIBRARY.ends_with("/built_in"));
    assert_eq!(new("Harbor").unwrap(), "libraries/harbor/shop.pscript");
    assert_eq!(
        new_behavior_path(
            &files,
            "Patrol",
            &BehaviorPlace::Folder("behaviors/ai".into())
        )
        .unwrap(),
        "behaviors/ai/patrol.pscript"
    );
}
