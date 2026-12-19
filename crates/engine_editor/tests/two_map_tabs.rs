#![cfg(not(target_family = "wasm"))]

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use engine_editor::StudioState;
use engine_scene::SceneDocument;
use engine_scene::viewport::{LayerSet, ViewportOp, layers::layer_index, studio::StudioPatch};
use glam::{IVec2, Vec2};

const A: &str = "scenes/meadowbrook.scene.json";
const B: &str = "Maps/north/cabin.scene.json";
const GUIDE: &str = "behaviors/guide.pscript";

struct Project(PathBuf);

impl Project {
    fn new() -> Self {
        static ID: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "patina-map-tabs-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let mut seed = StudioState::new_with_sample();
        seed.bootstrap_and_open_sample_project(&root).unwrap();
        let mut other = SceneDocument::load_from_path(&root.join(A)).unwrap();
        other.name = "Cabin".into();
        fs::create_dir_all(root.join(B).parent().unwrap()).unwrap();
        other.save_to_path(&root.join(B)).unwrap();
        Self(root)
    }
    fn open(&self) -> StudioState {
        let mut state = StudioState::new_with_sample();
        state.open_project_directory(&self.0).unwrap();
        state
    }
    fn files(&self) -> Vec<Vec<u8>> {
        [A, B, GUIDE]
            .map(|p| fs::read(self.0.join(p)).unwrap())
            .to_vec()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn locked_layers(studio: &StudioState) -> LayerSet {
    studio
        .view_status()
        .unwrap()
        .studio_controls
        .unwrap()
        .locked_layers
}

fn tab(studio: &StudioState, path: &str) -> usize {
    studio
        .files
        .open_tabs
        .iter()
        .position(|t| t.canonical_path() == path)
        .unwrap()
}

#[test]
fn files_and_tabs_restore_each_maps_draft_history_camera_and_cursor() {
    let project = Project::new();
    let before = project.files();
    let mut studio = project.open();
    assert_eq!(studio.files.open_tabs.len(), 1);
    assert_eq!(studio.files.open_tabs[0].canonical_path(), A);
    let tile = IVec2::new(42, -9);
    studio
        .paint_specific_tile_at("Ground", tile, 4, None)
        .unwrap();
    studio.selected_entity = studio.doc.entities.keys().next_back().copied();
    let selected = studio.selected_entity;
    studio.cursor_tile = IVec2::new(-2, 11);
    studio.set_camera_center(Vec2::new(81.0, 43.0)).unwrap();
    studio.active_layer = "Decor".into();
    studio.pending_fit_to_map = false;
    studio.autosave_timer_secs = 42.0;
    let collision = layer_index(&studio.doc, "Collision").unwrap();
    let locked = LayerSet::default().with(collision, true).unwrap();
    studio
        .apply_viewport(
            &[ViewportOp::Studio {
                controls: StudioPatch {
                    locked_layers: Some(locked),
                    ..Default::default()
                },
            }],
            studio.view_revision(),
            false,
        )
        .unwrap();
    studio.open_project_file(B);
    // B has its own eyes, locks and view history: nothing there undoes A's lock.
    assert_eq!(locked_layers(&studio), LayerSet::default());
    assert!(!studio.view_status().unwrap().can_undo);
    assert!(
        studio
            .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
            .is_err()
    );
    assert_eq!(studio.scene_path, project.0.join(B));
    assert_eq!(studio.doc.name, "Cabin");
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 0);
    assert!(studio.is_project_path_dirty(A));
    assert!(!studio.is_project_path_dirty(B));
    assert_ne!(studio.camera().center_world, Vec2::new(81.0, 43.0));
    assert!(studio.has_any_unsaved_changes());
    studio
        .paint_specific_tile_at("Ground", tile, 7, None)
        .unwrap();
    studio.undo().unwrap();
    studio.cursor_tile = IVec2::new(9, -4);
    studio.activate_open_tab(tab(&studio, A));
    assert_eq!(studio.scene_path, project.0.join(A));
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 4);
    assert_eq!(studio.selected_entity, selected);
    assert_eq!(studio.cursor_tile, IVec2::new(-2, 11));
    assert_eq!(studio.camera().center_world, Vec2::new(81.0, 43.0));
    assert_eq!(studio.active_layer, "Decor");
    assert_eq!(locked_layers(&studio), locked);
    assert!(studio.view_status().unwrap().can_undo);
    assert_eq!(studio.autosave_timer_secs, 42.0);
    assert!(!studio.pending_fit_to_map);
    studio.undo().unwrap();
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 0);
    assert!(!studio.is_project_path_dirty(A));
    studio.open_project_file(B);
    assert_eq!(studio.cursor_tile, IVec2::new(9, -4));
    studio.redo().unwrap();
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 7);
    assert!(studio.is_project_path_dirty(B));
    studio.activate_open_tab(tab(&studio, A));
    assert!(!studio.is_project_path_dirty(A));
    assert!(studio.is_project_path_dirty(B));
    assert_eq!(studio.files.open_tabs.len(), 2);
    assert_eq!(project.files(), before);
}

#[test]
fn saving_an_animator_draft_edits_only_its_map_when_entity_ids_match() {
    use engine_core::animator::Definition;
    use engine_scene::drafts::UnsavedDraft;

    let project = Project::new();
    let mut studio = project.open();
    let id = *studio.doc.entities.keys().next().unwrap();
    // Cabin was copied from Meadowbrook, so both maps have this entity.
    let definition = |clip: &str| {
        let mut def = Definition::default();
        def.states.get_mut("idle").unwrap().clip = clip.into();
        serde_json::to_value(def).unwrap()
    };
    for (map, clip) in [(B, "run"), (A, "rest")] {
        studio.open_project_file(map);
        studio
            .set_entity_property(id, "engine.animator", "definition", definition(clip), None)
            .unwrap();
        studio.save_scene().unwrap();
    }
    let applied = |studio: &StudioState| {
        studio.doc.entities[&id].components["engine.animator"]["definition"].clone()
    };
    let select = |studio: &mut StudioState| {
        let value = applied(studio);
        studio.animator_drafts.select(id, &value).unwrap();
    };
    select(&mut studio);
    studio
        .animator_drafts
        .draft_mut()
        .states
        .get_mut("idle")
        .unwrap()
        .clip = "walk".into();
    assert_eq!(applied(&studio), definition("rest"));

    studio.activate_open_tab(tab(&studio, B));
    select(&mut studio);
    assert_eq!(studio.animator_drafts.draft().states["idle"].clip, "run");
    assert!(studio.has_any_unsaved_changes());
    assert!(matches!(
        &studio.unsaved_drafts()[..],
        [UnsavedDraft::Animator { entity, definition: draft, .. }]
            if *entity == id.0 && *draft == definition("walk")
    ));

    studio.save_unsaved_drafts().unwrap();
    assert!(studio.unsaved_drafts().is_empty());
    assert_eq!(studio.files.active_tab, tab(&studio, B));
    assert_eq!(studio.scene_path, project.0.join(B));
    assert_eq!(applied(&studio), definition("run"));
    assert!(!studio.is_project_path_dirty(B));
    assert!(studio.is_project_path_dirty(A));

    studio.activate_open_tab(tab(&studio, A));
    assert_eq!(applied(&studio), definition("walk"));
    studio.undo().unwrap();
    assert_eq!(applied(&studio), definition("rest"));
    assert!(!studio.has_any_unsaved_changes());
}

// Both copies have the same entity ID and applied definition. Only the map
// distinguishes their drafts. Leave A parked behind B with no applied edits.
fn park_animator(studio: &mut StudioState, invalid: bool) -> engine_scene::SceneEntityId {
    let id = *studio.doc.entities.keys().next().unwrap();
    let mut def = engine_core::animator::Definition::default();
    def.states.get_mut("idle").unwrap().clip = "rest".into();
    let value = serde_json::to_value(def).unwrap();
    for map in [B, A] {
        studio.open_project_file(map);
        studio
            .set_entity_property(id, "engine.animator", "definition", value.clone(), None)
            .unwrap();
        studio.save_scene().unwrap();
    }
    studio.animator_drafts.select(id, &value).unwrap();
    let draft = studio.animator_drafts.draft_mut();
    if invalid {
        draft.states.clear();
    } else {
        draft.states.get_mut("idle").unwrap().clip = "walk".into();
    }
    assert!(!studio.undo.is_dirty());
    studio.activate_open_tab(tab(studio, B));
    id
}

#[test]
#[cfg(unix)]
fn document_open_reuses_held_aliases_and_studios_project_root_spelling() {
    use std::os::unix::fs::symlink;
    const ALIAS: &str = "scenes/alias.scene.json";
    const THIRD: &str = "scenes/third.scene.json";
    let project = Project::new();
    let sessions = tempfile::tempdir().unwrap();
    let linked = sessions.path().join("linked");
    symlink(&project.0, &linked).unwrap();
    symlink(project.0.join(B), project.0.join(ALIAS)).unwrap();
    fs::copy(project.0.join(A), project.0.join(THIRD)).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&linked).unwrap();
    let main = studio.undo.revision().to_string();
    studio
        .start_sharing(Some(&sessions.path().join("s")), std::sync::Arc::new(|| {}))
        .unwrap();
    studio.open_project_file(B);
    let cabin = studio.undo.origin();
    let tile = IVec2::new(42, -9);
    studio
        .paint_specific_tile_at("Ground", tile, 5, None)
        .unwrap();
    studio.open_project_file(A);
    let result = studio.share_map_instead(ALIAS, &main, false).unwrap();
    assert_eq!(result["scene"], B);
    assert_eq!(result["dirty"], true);
    assert_eq!(studio.files.open_tabs.len(), 2);
    studio.open_project_file(B);
    assert_eq!(studio.scene_path, linked.join(B));
    assert_eq!(studio.undo.origin(), cabin);
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 5);
    let rev = studio.undo.revision().to_string();
    let same = studio.share_map_instead(ALIAS, &rev, false).unwrap();
    assert_eq!(same["changed"], false);
    assert_eq!(same["revision"], rev);
    assert_eq!(studio.sharing_status().unwrap().map, B);
    studio.undo().unwrap();
    studio
        .share_map_instead(THIRD, &studio.undo.revision().to_string(), false)
        .unwrap();
    studio.open_project_file(THIRD);
    assert_eq!(studio.scene_path, linked.join(THIRD));
    assert_eq!(studio.files.open_tabs.len(), 3);
    assert!(!studio.pump_shared_session().unwrap().closed);
}

#[test]
fn document_open_keeps_the_viewport_and_blocks_an_animator_only_on_the_outgoing_map() {
    let project = Project::new();
    let sessions = tempfile::tempdir().unwrap();
    let mut studio = project.open();
    studio
        .start_sharing(Some(&sessions.path().join("s")), std::sync::Arc::new(|| {}))
        .unwrap();
    let id = park_animator(&mut studio, false);
    let disk = project.files();
    studio.activate_open_tab(tab(&studio, A));
    let expected = studio.undo.revision().to_string();
    let main_origin = studio.undo.origin();
    assert!(!studio.undo.is_dirty());
    studio.activate_open_tab(tab(&studio, B));
    let cabin = (studio.undo.origin(), studio.undo.revision());
    let tabs = studio.files.open_tabs.clone();
    let active = studio.files.active_tab;
    for dry_run in [true, false] {
        let refused = studio.share_map_instead(B, &expected, dry_run).unwrap_err();
        assert_eq!(refused["code"], "document_dirty", "{refused}");
        assert_eq!(studio.sharing_status().unwrap().map, A);
        assert_eq!(studio.files.active_tab, active);
        assert_eq!(studio.files.open_tabs, tabs);
        assert_eq!((studio.undo.origin(), studio.undo.revision()), cabin);
        assert_eq!(project.files(), disk);
    }
    studio.activate_open_tab(tab(&studio, A));
    assert_eq!(studio.undo.origin(), main_origin);
    assert_eq!(
        studio.animator_drafts.draft_mut().states["idle"].clip,
        "walk"
    );
    studio.animator_drafts.discard_unsaved();
    studio.activate_open_tab(tab(&studio, B));
    studio.selected_entity = Some(id);
    studio.set_camera_center(Vec2::new(321.0, 123.0)).unwrap();
    studio.cursor_tile = IVec2::new(11, -2);
    studio.autosave_timer_secs = 42.0;
    let preview = studio.share_map_instead(B, &expected, true).unwrap();
    assert_eq!(preview["dry_run"], true);
    assert_eq!(studio.undo.revision(), cabin.1);
    assert_eq!(studio.sharing_status().unwrap().map, A);
    let answer = studio.share_map_instead(B, &expected, false).unwrap();
    assert_eq!(answer["scene"], B);
    assert_eq!(answer["revision"], studio.undo.revision().to_string());
    assert_ne!(studio.undo.revision(), cabin.1);
    assert_eq!(studio.undo.origin(), cabin.0);
    assert_eq!(studio.sharing_status().unwrap().map, B);
    assert_eq!(studio.files.active_tab, active);
    assert_eq!(studio.files.open_tabs, tabs);
    assert_eq!(studio.selected_entity, Some(id));
    assert_eq!(studio.camera().center_world, Vec2::new(321.0, 123.0));
    assert_eq!(studio.cursor_tile, IVec2::new(11, -2));
    assert_eq!(studio.autosave_timer_secs, 42.0);
    assert_eq!(project.files(), disk);
    studio.request_close_tab(tab(&studio, A));
    assert!(!studio.pump_shared_session().unwrap().closed);
    assert_eq!(studio.sharing_status().unwrap().map, B);
}

#[test]
fn closing_a_parked_animator_prompts_and_saves_only_its_map() {
    let project = Project::new();
    let mut studio = project.open();
    let id = park_animator(&mut studio, false);
    let before = project.files();
    let a = tab(&studio, A);
    studio.request_close_tab(a);
    assert_eq!(studio.files.pending_close_dirty_tab, Some(a));
    assert_eq!(project.files(), before);
    studio.confirm_save_and_close_tab(a).unwrap();
    assert_eq!(studio.files.pending_close_dirty_tab, None);
    assert_eq!(studio.files.open_tabs.len(), 1);
    assert_eq!(studio.scene_path, project.0.join(B));
    assert_eq!(&project.files()[1..], &before[1..]);
    assert!(!studio.has_any_unsaved_changes());

    studio.open_project_file(A);
    assert_eq!(studio.scene_path, project.0.join(A));
    assert_eq!(
        studio.doc.entities[&id].components["engine.animator"]["definition"]["states"]["idle"]["clip"],
        "walk"
    );
    assert!(!studio.has_any_unsaved_changes());
}

#[test]
fn failed_animator_save_keeps_the_prompt_and_discard_keeps_the_sibling_draft() {
    let project = Project::new();
    let mut studio = project.open();
    let id = park_animator(&mut studio, true);
    let before = project.files();
    let applied = studio.doc.entities[&id].components["engine.animator"]["definition"].clone();
    studio.animator_drafts.select(id, &applied).unwrap();
    studio
        .animator_drafts
        .draft_mut()
        .states
        .get_mut("idle")
        .unwrap()
        .clip = "run".into();
    let drafts = studio.unsaved_drafts();
    assert_eq!(drafts.len(), 2);

    let a = tab(&studio, A);
    studio.request_close_tab(a);
    assert_eq!(studio.files.pending_close_dirty_tab, Some(a));
    assert!(studio.confirm_save_and_close_tab(a).is_err());
    assert_eq!(studio.files.pending_close_dirty_tab, Some(a));
    assert_eq!(studio.scene_path, project.0.join(B));
    assert_eq!(studio.unsaved_drafts(), drafts);
    assert_eq!(project.files(), before);

    studio.force_discard_and_close_tab(a);
    assert_eq!(studio.files.pending_close_dirty_tab, None);
    assert_eq!(studio.files.open_tabs.len(), 1);
    assert_eq!(studio.scene_path, project.0.join(B));
    assert_eq!(studio.animator_drafts.draft().states["idle"].clip, "run");
    assert!(studio.is_project_path_dirty(B));
    assert_eq!(studio.unsaved_drafts().len(), 1);
    studio.open_project_file(A);
    studio.animator_drafts.select(id, &applied).unwrap();
    assert_eq!(studio.animator_drafts.draft().states["idle"].clip, "rest");
    assert!(!studio.is_project_path_dirty(A));
    assert!(studio.is_project_path_dirty(B));
    assert_eq!(project.files(), before);
}

#[test]
fn switching_maps_with_the_same_behavior_preserves_the_script_draft_and_history() {
    let project = Project::new();
    let mut studio = project.open();
    studio.open_project_file(GUIDE);
    let script = studio.scripts.drafts.documents.get_mut(GUIDE).unwrap();
    let draft = format!("{}\n# still editing", script.source);
    script.set_source(draft.clone(), &studio.scripts.drafts.behavior_registry);
    let revision = script.draft_rev;
    let history = script.undo_len();
    let before = project.files();
    studio.open_project_file(B);
    assert_eq!(
        studio.files.open_tabs[studio.files.active_tab].canonical_path(),
        B
    );
    studio.activate_open_tab(tab(&studio, A));
    studio.activate_open_tab(tab(&studio, GUIDE));
    let script = &studio.scripts.drafts.documents[GUIDE];
    assert_eq!(script.source, draft);
    assert_eq!(script.draft_rev, revision);
    assert_eq!(script.undo_len(), history);
    assert!(studio.is_project_path_dirty(GUIDE));
    assert_eq!(project.files(), before);
}

#[test]
fn failed_map_load_preserves_the_real_active_tab_and_dirty_document() {
    let project = Project::new();
    let mut studio = project.open();
    fs::write(project.0.join(B), "{").unwrap();
    let tile = IVec2::new(38, -10);
    studio
        .paint_specific_tile_at("Ground", tile, 8, None)
        .unwrap();
    studio.open_project_file(B);
    assert_eq!(studio.files.open_tabs.len(), 1);
    assert_eq!(
        studio.files.open_tabs[studio.files.active_tab].canonical_path(),
        A
    );
    assert_eq!(studio.scene_path, project.0.join(A));
    assert!(studio.last_error_banner.as_deref().unwrap().contains(B));
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 8);
    assert!(studio.is_project_path_dirty(A));
}

#[test]
fn standalone_open_and_save_as_follow_the_active_tab_on_every_ctrl_s() {
    use engine_editor::CommandAction;

    let project = Project::new();
    let sample = PathBuf::from("scenes/meadowbrook_sample.scene.json");
    let sample_before = fs::read(&sample).ok();
    let first = project.0.join(A);
    let renamed = project.0.join("scenes/renamed.scene.json");
    let norm = |path: &std::path::Path| path.to_string_lossy().replace('\\', "/");
    let mut studio = StudioState::new_with_sample();
    studio.open_scene_from(&first).unwrap();
    assert_eq!(studio.files.open_tabs.len(), 1);
    assert_eq!(
        studio.files.open_tabs[studio.files.active_tab].canonical_path(),
        norm(&first)
    );
    let tile = IVec2::new(48, -19);
    studio
        .paint_specific_tile_at("Ground", tile, 3, None)
        .unwrap();
    studio.execute_command_action(CommandAction::SaveScene);
    assert!(!studio.is_project_path_dirty(&norm(&first)));
    assert_eq!(
        SceneDocument::load_from_path(&first)
            .unwrap()
            .layer("Ground")
            .unwrap()
            .get_tile(tile),
        3
    );
    let first_saved = fs::read(&first).unwrap();
    studio.save_scene_to(&renamed).unwrap();
    assert_eq!(studio.files.open_tabs.len(), 1);
    assert_eq!(
        studio.files.open_tabs[studio.files.active_tab].canonical_path(),
        norm(&renamed)
    );
    studio
        .paint_specific_tile_at("Ground", tile, 6, None)
        .unwrap();
    studio.execute_command_action(CommandAction::SaveScene);
    assert!(!studio.is_project_path_dirty(&norm(&renamed)));
    assert_eq!(
        SceneDocument::load_from_path(&renamed)
            .unwrap()
            .layer("Ground")
            .unwrap()
            .get_tile(tile),
        6
    );
    assert_eq!(fs::read(&first).unwrap(), first_saved);
    studio.open_project_file(&norm(&first));
    assert_eq!(studio.scene_path, first);
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 3);
    assert_eq!(studio.files.open_tabs.len(), 2);
    assert_eq!(fs::read(sample).ok(), sample_before);
}

#[test]
fn direct_scene_open_preserves_shared_drafts_and_project_change_refuses_to_drop_them() {
    let first = Project::new();
    let second = Project::new();
    let other_map = first.0.join("scenes/other.scene.json");
    fs::copy(first.0.join(B), &other_map).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_scene_from(&first.0.join(A)).unwrap();
    let doc = studio.scripts.drafts.documents.get_mut(GUIDE).unwrap();
    let draft = format!("{}\n# incomplete draft", doc.source);
    doc.set_source(draft.clone(), &studio.scripts.drafts.behavior_registry);
    studio.open_scene_from(&other_map).unwrap();
    assert_eq!(studio.doc.name, "Cabin");
    assert_eq!(studio.scripts.drafts.documents[GUIDE].source, draft);
    assert!(studio.is_project_path_dirty(GUIDE));
    let second_before = second.files();
    assert!(studio.open_scene_from(&second.0.join(A)).is_err());
    assert!(studio.open_project_directory(&second.0).is_err());
    assert_eq!(studio.scene_path, other_map);
    assert_eq!(studio.scripts.drafts.documents[GUIDE].source, draft);
    assert_eq!(second.files(), second_before);
}

#[test]
fn changing_projects_does_not_reuse_cached_maps_with_the_same_relative_path() {
    let first = Project::new();
    let second = Project::new();
    let mut second_cabin = SceneDocument::load_from_path(&second.0.join(B)).unwrap();
    second_cabin.name = "Second Cabin".into();
    second_cabin.save_to_path(&second.0.join(B)).unwrap();
    let mut studio = first.open();
    studio.open_project_file(B);
    let tile = IVec2::new(31, -12);
    studio
        .paint_specific_tile_at("Ground", tile, 5, None)
        .unwrap();
    studio.open_project_file(A);
    assert!(studio.open_project_directory(&second.0).is_err());
    assert!(studio.open_scene_from(&second.0.join(B)).is_err());
    assert!(studio.is_project_path_dirty(B));
    studio.open_project_file(B);
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 5);
    studio.undo().unwrap();
    studio.open_project_file(A);
    studio.open_project_directory(&second.0).unwrap();
    assert_eq!(studio.files.open_tabs.len(), 1);
    studio.open_project_file(B);
    assert_eq!(studio.scene_path, second.0.join(B));
    assert_eq!(studio.doc.name, "Second Cabin");
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 0);
    studio.new_blank_scene("Paper Boat", 32);
    assert_eq!(
        studio.scene_path,
        second.0.join("scenes/paper_boat.scene.json")
    );
    assert_eq!(
        studio.files.open_tabs[studio.files.active_tab].canonical_path(),
        "scenes/paper_boat.scene.json"
    );
    assert!(!studio.scene_path.exists());
}

#[test]
fn trash_refuses_a_dirty_parked_map_and_preserves_its_history_until_saved() {
    let project = Project::new();
    let mut studio = project.open();
    let before = project.files();
    let tile = IVec2::new(42, -9);
    studio
        .paint_specific_tile_at("Ground", tile, 4, None)
        .unwrap();
    studio.open_project_file(B);
    assert!(studio.is_project_path_dirty(A));
    assert!(!studio.is_project_path_dirty(B));

    if studio.trash_project_file(A).is_ok() {
        // Undo used to bring back the saved file but lose the edit made before autosave.
        studio.undo_file_operation().unwrap().unwrap();
        studio.open_project_file(A);
        assert_eq!(studio.scene_path, project.0.join(A));
        assert_eq!(
            studio.doc.layer("Ground").unwrap().get_tile(tile),
            4,
            "Undo File Action lost the unsaved tile"
        );
        panic!("Trash must refuse a parked map with unsaved edits");
    }
    assert_eq!(project.files(), before);
    assert_eq!(studio.scene_path, project.0.join(B));
    assert!(studio.files.file_undo_stack.is_empty());
    assert!(studio.is_project_path_dirty(A));
    studio.activate_open_tab(tab(&studio, A));
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 4);
    studio.undo().unwrap();
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 0);
    studio.redo().unwrap();
    studio.save_scene().unwrap();
    studio.open_project_file(B);
    assert!(!studio.is_project_path_dirty(A));
    studio.trash_project_file(A).unwrap();
    assert!(!project.0.join(A).exists());
    studio.undo_file_operation().unwrap().unwrap();
    studio.open_project_file(A);
    assert_eq!(studio.doc.layer("Ground").unwrap().get_tile(tile), 4);
    assert!(!studio.is_project_path_dirty(A));
}

#[test]
fn autosave_protects_a_dirty_parked_map_while_the_active_map_is_clean() {
    let project = Project::new();
    let mut studio = project.open();
    let tile = IVec2::new(42, -9);
    studio
        .paint_specific_tile_at("Ground", tile, 4, None)
        .unwrap();
    studio.open_project_file(B);
    assert!(studio.is_project_path_dirty(A));
    assert!(!studio.undo.is_dirty());
    let sidecar = engine_scene::document::autosave_path_for(&project.0.join(A));
    // The parked map keeps its own minute: not yet...
    studio.tick_autosave(30.0);
    assert!(!sidecar.exists());
    // ...then it is written, though the active map is clean.
    studio.tick_autosave(31.0);
    let recovered = SceneDocument::load_from_path(&sidecar)
        .expect("a dirty parked map needs a recovery sidecar");
    assert_eq!(recovered.layer("Ground").unwrap().get_tile(tile), 4);
    // The clean active map gets none.
    assert!(!engine_scene::document::autosave_path_for(&project.0.join(B)).exists());
}

#[test]
fn discarding_for_recovery_only_clears_the_recovered_maps_animator() {
    let project = Project::new();
    let mut studio = project.open();
    let id = park_animator(&mut studio, false);
    let parked = studio.unsaved_drafts();
    let applied = studio.doc.entities[&id].components["engine.animator"]["definition"].clone();
    studio.animator_drafts.select(id, &applied).unwrap();
    studio
        .animator_drafts
        .draft_mut()
        .states
        .get_mut("idle")
        .unwrap()
        .clip = "run".into();
    let sidecar = engine_scene::document::autosave_path_for(&studio.scene_path);
    let mut recovered = studio.doc.clone();
    recovered.name = "Recovered".into();
    recovered.save_to_path(&sidecar).unwrap();
    studio.request_recover_autosave().unwrap();
    studio.confirm_discard_and_continue().unwrap();
    assert_eq!(studio.doc.name, "Recovered");
    assert_eq!(studio.unsaved_drafts(), parked);
}

#[test]
fn an_applied_edit_under_an_animator_draft_does_not_silently_replace_either_version() {
    let project = Project::new();
    let mut studio = project.open();
    let id = park_animator(&mut studio, false);
    let parked = studio.unsaved_drafts();
    studio.open_project_file(A);
    let mut other = engine_core::animator::Definition::default();
    other.states.get_mut("idle").unwrap().clip = "jump".into();
    let value = serde_json::to_value(other).unwrap();
    studio
        .set_entity_property(id, "engine.animator", "definition", value.clone(), None)
        .unwrap();
    studio.open_project_file(B);
    assert!(studio.save_unsaved_drafts().is_err());
    assert_eq!(studio.scene_path, project.0.join(B));
    studio.open_project_file(A);
    studio.animator_drafts.select(id, &value).unwrap();
    assert_eq!(studio.unsaved_drafts(), parked);
    assert_eq!(
        studio.doc.entities[&id].components["engine.animator"]["definition"],
        value
    );
    studio.undo().unwrap();
    studio.save_unsaved_drafts().unwrap();
    assert_eq!(
        studio.doc.entities[&id].components["engine.animator"]["definition"]["states"]["idle"]["clip"],
        "walk"
    );
}
