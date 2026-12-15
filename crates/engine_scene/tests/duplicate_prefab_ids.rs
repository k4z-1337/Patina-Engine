//! Of the project files sharing a prefab ID, the last in path order supplies the defaults, on
//! every scan, whatever the registry loaded before (Peter, hub #3097). A registry that stays
//! open across changes (Studio, an agent's session) and one built now (a new session, export)
//! therefore always agree, and each scan names every shadowed file and the one used.
//!
//! Native only: project prefab scans read the project's files on disk, which wasm builds lack.
#![cfg(not(target_family = "wasm"))]
use engine_scene::{PrefabDocument, PrefabRegistry};
use std::{fs, path::Path};

fn write(root: &Path, file: &str, category: &str) {
    let doc = PrefabDocument::new("dup.thing", "Dup", category);
    fs::write(
        root.join("Prefabs").join(file),
        doc.to_json_pretty().unwrap(),
    )
    .unwrap();
}

/// The category a registry resolves `dup.thing` to, and its scan's reports.
fn scan(registry: &mut PrefabRegistry, root: &Path) -> (String, Vec<String>) {
    let reports = registry.load_project_prefabs(root);
    let category = registry.get("dup.thing").unwrap().category.clone();
    (category, reports)
}

fn fresh(root: &Path) -> (String, Vec<String>) {
    scan(&mut PrefabRegistry::new(), root)
}

#[test]
fn a_copy_added_later_resolves_alike_in_open_and_new_registries() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("Prefabs")).unwrap();
    write(root, "b.prefab.json", "From B");
    let mut open = PrefabRegistry::new();
    assert_eq!(scan(&mut open, root), ("From B".to_owned(), Vec::new()));

    // A copy that sorts earlier is shadowed, in the open registry and a new one.
    write(root, "a.prefab.json", "From A");
    let (category, reports) = scan(&mut open, root);
    assert_eq!(category, "From B");
    assert_eq!((category, reports.clone()), fresh(root));
    assert_eq!(reports.len(), 1, "{reports:?}");
    for part in [
        "dup.thing",
        "Prefabs/a.prefab.json",
        "Prefabs/b.prefab.json",
    ] {
        assert!(reports[0].contains(part), "{reports:?}");
    }
    assert_eq!(
        open.project_source("dup.thing"),
        Some("Prefabs/b.prefab.json")
    );

    // The mirror: a copy that sorts later takes over at the next scan, in both.
    write(root, "c.prefab.json", "From C");
    let (category, reports) = scan(&mut open, root);
    assert_eq!(category, "From C");
    assert_eq!((category, reports.clone()), fresh(root));
    assert_eq!(reports.len(), 2, "{reports:?}");
    for (report, shadowed) in reports.iter().zip(["a", "b"]) {
        assert!(
            report.contains(&format!("Prefabs/{shadowed}.prefab.json"))
                && report.contains("Prefabs/c.prefab.json"),
            "{report}"
        );
    }

    // A rename that moves the winner to the front hands the defaults to the new last file.
    fs::rename(
        root.join("Prefabs/c.prefab.json"),
        root.join("Prefabs/0.prefab.json"),
    )
    .unwrap();
    let (category, reports) = scan(&mut open, root);
    assert_eq!(category, "From B");
    assert_eq!((category, reports), fresh(root));
    assert_eq!(
        open.project_source("dup.thing"),
        Some("Prefabs/b.prefab.json")
    );
}

#[test]
fn a_shadowed_draft_saves_without_changing_the_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("Prefabs")).unwrap();
    write(root, "a.prefab.json", "From A");
    write(root, "b.prefab.json", "From B");
    let mut open = PrefabRegistry::new();
    scan(&mut open, root);
    // A draft of the shadowed file, saved: the map keeps the last file's defaults.
    open.register_project_draft(
        "Prefabs/a.prefab.json",
        PrefabDocument::new("dup.thing", "Dup", "Saved A"),
    );
    assert_eq!(open.get("dup.thing").unwrap().category, "From B");
    // The winner's own save, and a new file that sorts after it, do update them.
    open.register_project_draft(
        "Prefabs/b.prefab.json",
        PrefabDocument::new("dup.thing", "Dup", "Saved B"),
    );
    assert_eq!(open.get("dup.thing").unwrap().category, "Saved B");
    open.register_project_draft(
        "Prefabs/z.prefab.json",
        PrefabDocument::new("dup.thing", "Dup", "New Z"),
    );
    assert_eq!(open.get("dup.thing").unwrap().category, "New Z");
    assert_eq!(
        open.project_source("dup.thing"),
        Some("Prefabs/z.prefab.json")
    );
}
