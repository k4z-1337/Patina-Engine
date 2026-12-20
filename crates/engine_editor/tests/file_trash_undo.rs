//! Trash and Undo File Action never lose work: trashed files survive Studio closing, an undo
//! never overwrites a newer file, and undoing a create never deletes an edited script.
#![cfg(not(target_family = "wasm"))]

use engine_editor::{CommandAction, StudioState};
use engine_script::drafts::ScriptOp;
use std::fs;
use std::path::{Path, PathBuf};

fn open_sample(outer: &Path) -> (StudioState, PathBuf) {
    fs::create_dir_all(outer).unwrap();
    let proj = outer.join("proj");
    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&proj).unwrap();
    (studio, proj)
}

fn tree_contains(dir: &Path, needle: &[u8]) -> bool {
    fs::read_dir(dir).unwrap().flatten().any(|e| {
        let p = e.path();
        if p.is_dir() {
            tree_contains(&p, needle)
        } else {
            fs::read(&p).is_ok_and(|b| b.windows(needle.len()).any(|w| w == needle))
        }
    })
}

#[test]
fn a_trashed_file_survives_studio_closing_and_undo_restores_it() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, proj) = open_sample(outer.path());
    let rel = studio.create_project_script("behaviors/lantern").unwrap();
    let marker = b"# patina-trash-regression-marker\n";
    fs::write(proj.join(&rel), marker).unwrap();
    studio.trash_project_file(&rel).unwrap();
    assert!(!proj.join(&rel).exists());
    assert!(tree_contains(&proj.join(".patina-trash"), marker));
    studio.undo_file_operation().unwrap();
    assert_eq!(fs::read(proj.join(&rel)).unwrap(), marker);
    assert!(
        fs::read_dir(proj.join(".patina-trash"))
            .unwrap()
            .next()
            .is_none(),
        "the emptied slot is tidied away"
    );

    studio.trash_project_file(&rel).unwrap();
    drop(studio); // Studio closes: the file is still in the project's Trash.
    assert!(tree_contains(&proj.join(".patina-trash"), marker));
}

#[test]
fn undoing_trash_never_overwrites_a_new_file_at_the_same_path() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, proj) = open_sample(outer.path());
    let rel = studio.create_project_script("behaviors/lantern").unwrap();
    let full = proj.join(&rel);
    studio.trash_project_file(&rel).unwrap();
    fs::write(&full, "# new work written after trashing\n").unwrap();
    assert!(studio.undo_file_operation().is_err());
    assert_eq!(
        fs::read_to_string(&full).unwrap(),
        "# new work written after trashing\n"
    );
    // The record is kept: once the new file is moved aside, Undo works.
    fs::rename(&full, proj.join("behaviors/newer.pscript")).unwrap();
    studio.undo_file_operation().unwrap();
    assert!(full.is_file());
}

#[test]
fn undo_trash_protects_both_the_script_draft_and_a_later_external_save() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, proj) = open_sample(outer.path());
    let rel = studio.create_project_script("behaviors/lantern").unwrap();
    let path = proj.join(&rel);
    let saved = fs::read_to_string(&path).unwrap();
    let local = format!("{saved}\n# local edit\n");
    let external = format!("{saved}\n# external edit\n");
    studio.update_active_script_source(local.clone());
    studio.trash_project_file(&rel).unwrap();
    studio.undo_file_operation().unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), saved);

    fs::write(&path, &external).unwrap();
    studio.execute_command_action(CommandAction::SaveAll);
    assert_eq!(fs::read_to_string(&path).unwrap(), external);
    assert!(
        studio
            .last_error_banner
            .as_deref()
            .is_some_and(|e| e.contains(&rel))
    );
    assert_eq!(studio.scripts.drafts.documents[&rel].source, local);
    assert!(studio.is_project_path_dirty(&rel));

    studio
        .scripts
        .drafts
        .apply(&rel, None, ScriptOp::Undo, false)
        .unwrap();
    assert_eq!(studio.scripts.drafts.documents[&rel].source, saved);
    assert!(!studio.is_project_path_dirty(&rel));
}

#[test]
fn undo_trash_keeps_an_intentionally_empty_script_edit_for_save_all() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, proj) = open_sample(outer.path());
    let rel = studio.create_project_script("behaviors/lantern").unwrap();
    let path = proj.join(&rel);
    assert!(!fs::read(&path).unwrap().is_empty());
    assert!(!studio.is_project_path_dirty(&rel));
    studio.update_active_script_source(String::new());
    assert!(studio.is_project_path_dirty(&rel));
    studio.trash_project_file(&rel).unwrap();
    studio.undo_file_operation().unwrap();
    assert!(studio.is_project_path_dirty(&rel));
    studio.execute_command_action(CommandAction::SaveAll);
    assert!(fs::read(&path).unwrap().is_empty());
    assert!(!studio.is_project_path_dirty(&rel));
}

#[test]
fn undoing_a_create_keeps_a_script_that_was_edited() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, proj) = open_sample(outer.path());

    // Edited in Studio.
    let rel = studio.create_project_script("behaviors/lantern").unwrap();
    let scripts = &mut studio.scripts;
    scripts
        .drafts
        .documents
        .get_mut(&rel)
        .unwrap()
        .set_source("# my work\n".to_owned(), &scripts.drafts.behavior_registry);
    assert!(studio.undo_file_operation().is_err());
    assert!(proj.join(&rel).is_file());
    assert!(studio.scripts.drafts.documents.contains_key(&rel));

    // Edited on disk.
    let other = studio.create_project_script("behaviors/torch").unwrap();
    fs::write(proj.join(&other), "# saved elsewhere\n").unwrap();
    assert!(studio.undo_file_operation().is_err());
    assert_eq!(
        fs::read_to_string(proj.join(&other)).unwrap(),
        "# saved elsewhere\n"
    );

    // Untouched: Undo removes it as before.
    let fresh = outer.path().join("fresh");
    let (mut studio, proj) = open_sample(&fresh);
    let rel = studio.create_project_script("behaviors/lamp").unwrap();
    studio.undo_file_operation().unwrap();
    assert!(!proj.join(&rel).exists());
}

#[test]
fn trash_takes_a_sprite_atlas_with_its_png_and_undo_brings_both_back() {
    let outer = tempfile::tempdir().unwrap();
    let (_, proj) = open_sample(outer.path());
    fs::create_dir_all(proj.join("sprites")).unwrap();
    fs::write(proj.join("sprites/hero.png"), b"png").unwrap();
    fs::write(
        proj.join("sprites/hero.json"),
        br#"{"frames":[],"meta":{"image":"hero.png"}}"#,
    )
    .unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&proj).unwrap();
    assert!(studio.files.entries.contains_key("sprites/hero.png"));
    studio.trash_project_file("sprites/hero.png").unwrap();
    assert!(!proj.join("sprites/hero.png").exists());
    assert!(
        !proj.join("sprites/hero.json").exists(),
        "no orphaned atlas"
    );
    studio.undo_file_operation().unwrap();
    assert!(proj.join("sprites/hero.png").is_file());
    assert!(proj.join("sprites/hero.json").is_file());
}

/// Files renames and trashes a sprite whose `.json` neighbour is some other file without
/// touching that file, and Undo File Action puts back exactly what moved.
#[test]
fn a_sprites_unrelated_json_neighbour_stays_through_rename_trash_and_undo() {
    let outer = tempfile::tempdir().unwrap();
    let (_, proj) = open_sample(outer.path());
    fs::create_dir_all(proj.join("sprites")).unwrap();
    fs::write(proj.join("sprites/hero.png"), b"png").unwrap();
    let notes = br#"{"notes":"palette ideas"}"#;
    fs::write(proj.join("sprites/hero.json"), notes).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&proj).unwrap();
    let renamed = studio
        .rename_project_file("sprites/hero.png", "knight.png")
        .unwrap();
    assert_eq!(renamed, "sprites/knight.png");
    assert!(proj.join("sprites/knight.png").is_file());
    assert!(!proj.join("sprites/knight.json").exists());
    studio.trash_project_file("sprites/knight.png").unwrap();
    assert!(!proj.join("sprites/knight.png").exists());
    studio.undo_file_operation().unwrap();
    studio.undo_file_operation().unwrap();
    assert!(proj.join("sprites/hero.png").is_file());
    assert!(!proj.join("sprites/knight.png").exists());
    assert_eq!(fs::read(proj.join("sprites/hero.json")).unwrap(), notes);
}

#[test]
fn file_undo_does_not_follow_studio_into_another_project() {
    let outer = tempfile::tempdir().unwrap();
    let (mut studio, a) = open_sample(&outer.path().join("a"));
    let rel = studio.create_project_script("behaviors/lantern").unwrap();
    studio.trash_project_file(&rel).unwrap();
    let (_, b) = open_sample(&outer.path().join("b"));
    studio.open_project_directory(&b).unwrap();
    assert!(studio.files.file_undo_stack.is_empty());
    assert!(!b.join(&rel).exists());
    assert!(!a.join(&rel).exists());
}
