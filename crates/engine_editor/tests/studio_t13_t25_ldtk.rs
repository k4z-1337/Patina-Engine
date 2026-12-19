//! Integration tests for `T-53`:
//! - **T-13 First-Time Creator Flow & `editor-scene-authoring`**: Start Screen -> Open Sample / Import LDtk ->
//!   Paint stroke coalescing -> Place prefab -> Inspector edits (including `FieldKind::Json` & fail-first validation) ->
//!   Undo/Redo -> Save `.scene.json` + 60s autosave -> `LoopbackTransport` Play/Stop with temporary Play-mode
//!   Inspector overrides & zero state leak -> Cold Reopen `.scene.json`.
//! - **T-25 Compact & Keyboard Polish**: `1024x640` & `1440x900` Start Screen initial focus on `Open sample`,
//!   `Recent projects` `Locate…` & `Remove`, modal focus restoration (`F1` / `Esc`), and map-scoped writing shortcuts.
//! - **Project File Explorer (`studio-project-files.md` §3 & `#21` §10.C)**: Create, Rename (with entity reference
//!   updates), Move, Move to Trash, and full Undo across disk & in-memory state.
//!
//! Native only: every test drives Studio's egui UI or its project files on disk, which Studio
//! has only off wasm.
#![cfg(not(target_family = "wasm"))]

use egui::{Event, Id, Key, Modifiers, Pos2, RawInput, Rect, TextureId, vec2};
use engine_core::Transform;
use engine_editor::ui::{StudioUiInteraction, draw_studio_ui};
use engine_editor::{
    BehaviorTemplateKind, RecentProjectEntry, StudioModal, StudioState, StudioTheme, StudioTool,
};
use engine_scene::{LdtkEntityMeta, PrefabDocument, SceneDocument, SceneLayerKind};
use glam::{IVec2, Vec2};
use serde_json::json;

fn run_headless_frame(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui_state: &mut StudioUiInteraction,
    size: [f32; 2],
    events: Vec<Event>,
) {
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(size[0], size[1]))),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |root_ui| {
        draw_studio_ui(
            root_ui,
            studio,
            ui_state,
            TextureId::default(),
            TextureId::default(),
            1.0 / 60.0,
        );
    });
    out.textures_delta.clear();
}

fn key_press(key: Key, modifiers: Modifiers) -> Vec<Event> {
    vec![
        Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers,
        },
        Event::Key {
            key,
            physical_key: Some(key),
            pressed: false,
            repeat: false,
            modifiers,
        },
    ]
}

#[test]
fn t25_start_screen_initial_focus_open_sample_recent_locate_remove_and_modal_focus_restore() {
    for size in [[1024.0_f32, 640.0], [1440.0, 900.0]] {
        let ctx = egui::Context::default();
        engine_editor::theme::install_studio_fonts(&ctx);
        let mut studio = StudioState::new_with_sample();
        let mut ui_state = StudioUiInteraction::new();

        // Seed a missing recent project alongside a valid recent entry
        let temp_dir = std::env::temp_dir().join(format!(
            "patina_t25_locate_{}_{}",
            std::process::id(),
            size[0] as u32
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();
        let relocated_scene = temp_dir.join("relocated_meadow.scene.json");
        studio.doc.save_to_path(&relocated_scene).unwrap();

        studio.recent_projects.push(RecentProjectEntry {
            name: "Cave Test".to_owned(),
            path: "nonexistent/moved_cave.scene.json".to_owned(),
            opened_label: "Moved or deleted".to_owned(),
            is_missing: true,
        });
        studio.recent_projects.push(RecentProjectEntry {
            name: "Old Scratch".to_owned(),
            path: "nonexistent/scratch.scene.json".to_owned(),
            opened_label: "Moved".to_owned(),
            is_missing: true,
        });

        // Open Start Screen -> Frame 1 puts keyboard focus directly on `Open sample`!
        studio.open_modal(StudioModal::StartScreen);
        run_headless_frame(&ctx, &mut studio, &mut ui_state, size, Vec::new());

        let open_sample_id = Id::unique("patina_start_open_sample_btn");
        assert_eq!(
            ctx.memory(|m| m.focused()),
            Some(open_sample_id),
            "Start Screen must focus `Open sample` on open at {:?}",
            size
        );

        // Test `Remove` on the second missing recent project
        let count_before = studio.recent_projects.len();
        studio.remove_recent_project(count_before - 1);
        assert_eq!(studio.recent_projects.len(), count_before - 1);

        // Fail-first: locating to a path that still does not exist returns Err & preserves missing flag
        let missing_idx = studio
            .recent_projects
            .iter()
            .position(|r| r.name == "Cave Test")
            .unwrap();
        assert!(
            studio
                .locate_recent_project(missing_idx, "still/missing/file.scene.json")
                .is_err()
        );
        assert!(studio.recent_projects[missing_idx].is_missing);

        // Locate to the real `relocated_scene` on disk -> clears `is_missing` and opens it!
        studio
            .locate_recent_project(missing_idx, relocated_scene.display().to_string())
            .unwrap();
        assert!(!studio.recent_projects[missing_idx].is_missing);
        assert!(studio.modal.is_none());

        // Re-open Start Screen, render 1 frame so the Meadowbrook row receives focus, then press `Enter`!
        studio.new_blank_scene("Scratch Before Sample", 32);
        studio.undo.mark_saved();
        studio.open_modal(StudioModal::StartScreen);
        run_headless_frame(&ctx, &mut studio, &mut ui_state, size, Vec::new());
        assert_eq!(ctx.memory(|m| m.focused()), Some(open_sample_id));

        run_headless_frame(
            &ctx,
            &mut studio,
            &mut ui_state,
            size,
            key_press(Key::Enter, Modifiers::NONE),
        );
        // Enter activates the row, which asks where the person's own copy goes (New project)
        // instead of loading the bundled template in place.
        assert!(studio.modal.is_none());
        assert_eq!(studio.doc.name, "Scratch Before Sample");
        run_headless_frame(&ctx, &mut studio, &mut ui_state, size, Vec::new());
        assert_ne!(ctx.memory(|m| m.focused()), Some(open_sample_id));
        // Esc closes New project, as Cancel does.
        run_headless_frame(
            &ctx,
            &mut studio,
            &mut ui_state,
            size,
            key_press(Key::Escape, Modifiers::NONE),
        );

        // Test Light theme render + F1 modal open & Esc focus restoration!
        studio.theme = StudioTheme::PatinaLight;
        let play_btn_id = Id::unique("patina_primary_play_stop_btn");
        ctx.memory_mut(|m| m.request_focus(play_btn_id));
        run_headless_frame(&ctx, &mut studio, &mut ui_state, size, Vec::new());
        assert_eq!(ctx.memory(|m| m.focused()), Some(play_btn_id));

        // Press F1 -> opens ControlsHelp and remembers `play_btn_id`
        run_headless_frame(
            &ctx,
            &mut studio,
            &mut ui_state,
            size,
            key_press(Key::F1, Modifiers::NONE),
        );
        assert_eq!(studio.modal, Some(StudioModal::ControlsHelp));

        // Press Esc -> closes ControlsHelp; next frame restores focus to `play_btn_id`!
        run_headless_frame(
            &ctx,
            &mut studio,
            &mut ui_state,
            size,
            key_press(Key::Escape, Modifiers::NONE),
        );
        run_headless_frame(&ctx, &mut studio, &mut ui_state, size, Vec::new());
        assert!(studio.modal.is_none());
        assert_eq!(ctx.memory(|m| m.focused()), Some(play_btn_id));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}

#[test]
fn t25_writing_shortcuts_scoped_strictly_to_focused_map_canvas() {
    let ctx = egui::Context::default();
    engine_editor::theme::install_studio_fonts(&ctx);
    let mut studio = StudioState::new_with_sample();
    let mut ui_state = StudioUiInteraction::new();
    let size = [1024.0_f32, 640.0];

    studio.active_tool = StudioTool::Brush;
    studio.selected_tile_id = 6; // Stone Wall / Flower
    studio.cursor_tile = IVec2::new(3, 3);
    let orig_tile = studio
        .doc
        .layer("Ground")
        .unwrap()
        .get_tile(IVec2::new(4, 3));
    let orig_entity_count = studio.doc.entities.len();
    assert!(studio.selected_entity.is_some());

    // 1. Focus the header Play button (NOT the map canvas!)
    let play_btn_id = Id::unique("patina_primary_play_stop_btn");
    run_headless_frame(&ctx, &mut studio, &mut ui_state, size, Vec::new());
    ctx.memory_mut(|m| m.request_focus(play_btn_id));

    // Pressing ArrowRight, Enter, and Delete while focus is outside the map canvas MUST NOT mutate the map!
    let mut non_map_events = Vec::new();
    non_map_events.extend(key_press(Key::ArrowRight, Modifiers::NONE));
    non_map_events.extend(key_press(Key::Delete, Modifiers::NONE));
    run_headless_frame(&ctx, &mut studio, &mut ui_state, size, non_map_events);

    assert_eq!(studio.cursor_tile, IVec2::new(3, 3));
    assert_eq!(
        studio
            .doc
            .layer("Ground")
            .unwrap()
            .get_tile(IVec2::new(4, 3)),
        orig_tile
    );
    assert_eq!(studio.doc.entities.len(), orig_entity_count);

    // 2. Now focus the Map Viewport canvas -> ArrowRight + Enter moves cursor to (4, 3) and paints tile 6!
    let map_id = Id::unique("patina_map_viewport_canvas");
    ctx.memory_mut(|m| m.request_focus(map_id));
    run_headless_frame(
        &ctx,
        &mut studio,
        &mut ui_state,
        size,
        key_press(Key::ArrowRight, Modifiers::NONE),
    );
    assert_eq!(studio.cursor_tile, IVec2::new(4, 3));

    run_headless_frame(
        &ctx,
        &mut studio,
        &mut ui_state,
        size,
        key_press(Key::Enter, Modifiers::NONE),
    );
    assert_eq!(
        studio
            .doc
            .layer("Ground")
            .unwrap()
            .get_tile(IVec2::new(4, 3)),
        6
    );
}

#[test]
fn t13_and_ldtk_import_authoring_undo_save_loopback_pie_zero_leak_and_cold_reopen() {
    let temp_dir = std::env::temp_dir().join(format!("patina_t13_ldtk_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).unwrap();

    // 1. Import an LDtk level with signed coordinates, t=0 tile, IntGrid Solid/TallGrass/Water, and entities!
    let ldtk_sample = r##"{
      "jsonVersion": "1.5.3",
      "worldGridWidth": 320,
      "worldGridHeight": 192,
      "defaultGridSize": 32,
      "defs": {
        "layers": [
          {
            "uid": 1,
            "identifier": "Collision",
            "__type": "IntGrid",
            "gridSize": 32,
            "intGridValues": [
              { "value": 1, "identifier": "Solid", "color": "#D04040" },
              { "value": 2, "identifier": "TallGrass", "color": "#40B050" },
              { "value": 3, "identifier": "Water", "color": "#3070D0" }
            ]
          },
          { "uid": 2, "identifier": "Ground", "__type": "Tiles", "gridSize": 32, "tilesetDefUid": 10 },
          { "uid": 3, "identifier": "Entities", "__type": "Entities", "gridSize": 32 }
        ],
        "tilesets": [
          { "uid": 10, "identifier": "Overworld", "relPath": "tiles/overworld.png", "tileGridSize": 32, "pxWid": 256, "pxHei": 256 }
        ]
      },
      "levels": [
        {
          "uid": 100,
          "identifier": "Canal_Reach",
          "iid": "11111111-2222-3333-4444-555555555555",
          "worldX": -64,
          "worldY": -32,
          "pxWid": 192,
          "pxHei": 128,
          "fieldInstances": [
            { "__identifier": "region", "__type": "String", "__value": "Riverlands" }
          ],
          "layerInstances": [
            {
              "__identifier": "Entities",
              "__type": "Entities",
              "__cWid": 6,
              "__cHei": 4,
              "__gridSize": 32,
              "__pxTotalOffsetX": 0,
              "__pxTotalOffsetY": 0,
              "entityInstances": [
                {
                  "__identifier": "PlayerSpawn",
                  "iid": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                  "px": [64, 64],
                  "__grid": [2, 2],
                  "width": 32,
                  "height": 32,
                  "__pivot": [0.5, 1.0],
                  "fieldInstances": [
                    { "__identifier": "facing", "__type": "String", "__value": "south" }
                  ]
                },
                {
                  "__identifier": "AreaPortal",
                  "iid": "99999999-8888-7777-6666-555555555555",
                  "px": [160, 64],
                  "__grid": [5, 2],
                  "width": 32,
                  "height": 32,
                  "__pivot": [0.5, 0.5],
                  "fieldInstances": [
                    { "__identifier": "target_scene", "__type": "String", "__value": "meadowbrook" }
                  ]
                }
              ]
            },
            {
              "__identifier": "Collision",
              "__type": "IntGrid",
              "__cWid": 6,
              "__cHei": 4,
              "__gridSize": 32,
              "__pxTotalOffsetX": 0,
              "__pxTotalOffsetY": 0,
              "intGridCsv": [
                1,1,1,1,1,1,
                1,0,0,2,0,0,
                1,0,0,2,0,0,
                1,1,3,3,1,1
              ],
              "autoLayerTiles": [],
              "gridTiles": []
            },
            {
              "__identifier": "Ground",
              "__type": "Tiles",
              "__cWid": 6,
              "__cHei": 4,
              "__gridSize": 32,
              "__pxTotalOffsetX": 0,
              "__pxTotalOffsetY": 0,
              "__tilesetRelPath": "tiles/overworld.png",
              "gridTiles": [
                { "px": [0, 0], "src": [0, 0], "f": 0, "t": 0 },
                { "px": [64, 64], "src": [96, 0], "f": 0, "t": 3 }
              ],
              "autoLayerTiles": [],
              "intGridCsv": []
            }
          ]
        }
      ]
    }"##;

    let mut studio = StudioState::new_with_sample();
    studio
        .import_ldtk_json(ldtk_sample, Some("Canal_Reach"))
        .unwrap();

    // Verify signed coordinates: worldX = -64 -> origin_tile = [-2, -1]
    let ground = studio.doc.layer("Ground").unwrap();
    assert_eq!(ground.origin_tile, Some([-2, -1]));
    assert_eq!(ground.get_atlas_tile(IVec2::new(-2, -1)), Some(0)); // t=0 preserved!
    assert_eq!(ground.get_atlas_tile(IVec2::new(0, 1)), Some(3));

    let coll = studio.doc.layer("Collision").unwrap();
    assert_eq!(coll.kind, SceneLayerKind::IntGrid);
    assert_eq!(
        coll.int_grid_legend.get(&2).map(String::as_str),
        Some("TallGrass")
    );
    // (0, 1) is local cell (2, 2) -> walkable Floor (0); (1, 1) is local cell (3, 2) -> walkable TallGrass (2)
    assert_eq!(coll.get_tile(IVec2::new(0, 1)), 0);
    assert_eq!(coll.get_tile(IVec2::new(1, 1)), 2);
    assert_eq!(coll.get_tile(IVec2::new(-2, -1)), 1); // Top-left Solid wall

    // 2. Paint 4 tiles in one coalesced stroke, place a Villager NPC, and edit Inspector fields!
    let stroke = studio.allocate_interaction_group();
    for x in 0..4 {
        studio
            .paint_specific_tile_at("Ground", IVec2::new(x, 0), 3, Some(stroke))
            .unwrap();
    }
    let undo_after_stroke = studio.undo.undo_len();
    assert_eq!(undo_after_stroke, 1);

    let npc_id = studio
        .place_prefab_at("npc.villager", Vec2::new(0.0, 0.0))
        .unwrap();
    studio
        .set_entity_property(npc_id, "sample.npc", "display_name", json!("Mira"), None)
        .unwrap();

    // Edit LDtk JSON custom fields on AreaPortal via `FieldKind::Json` component (`engine.ldtk_entity.fields`)
    let portal_id = *studio
        .doc
        .entities
        .iter()
        .find(|(_, r)| {
            r.components
                .get("engine.ldtk_entity")
                .and_then(|v| v.get("identifier"))
                .and_then(|v| v.as_str())
                == Some("AreaPortal")
        })
        .unwrap()
        .0;
    studio
        .set_entity_property(
            portal_id,
            "engine.ldtk_entity",
            "fields",
            json!({ "target_scene": "ember_trail", "spawn_index": 2 }),
            None,
        )
        .unwrap();

    // Fail-first 1: negative `walk_speed` is rejected by `ComponentRegistry` validation!
    assert!(
        studio
            .set_entity_property(npc_id, "sample.npc", "walk_speed", json!(-10.0), None)
            .is_err()
    );

    // Undo + Redo roundtrip on the LDtk portal custom fields!
    studio.undo().unwrap();
    studio.redo().unwrap();

    // Fail-first 2: attach a `.pscript` with a deliberate syntax/identifier error (`PS0102`) -> blocks cold Play!
    let script_path = studio
        .attach_behavior_template(npc_id, BehaviorTemplateKind::TalkingCharacter, true)
        .unwrap();
    let good_source = studio.scripts.drafts.documents[&script_path].source.clone();
    studio.open_script_for_entity(npc_id, &script_path);
    studio.update_active_script_source(good_source.replace("to player", "to unknown_target"));
    assert!(
        studio.start_play().is_err(),
        "Broken .pscript must block cold Play and preserve draft"
    );
    assert!(studio.scripts.blocked_play_banner.is_some());

    // Repair script -> Save `.scene.json` -> test 60s autosave trigger!
    studio.update_active_script_source(good_source);
    let scene_file = temp_dir.join("scenes").join("canal_reach.scene.json");
    studio.save_scene_to(&scene_file).unwrap();
    assert!(!studio.undo.is_dirty());

    // Make one dirty edit, tick 60s -> writes `.autosave.json`, then save cleanly!
    studio
        .set_entity_property(npc_id, "sample.npc", "walk_speed", json!(3.0), None)
        .unwrap();
    assert!(studio.undo.is_dirty());
    studio.tick_autosave(61.0);
    assert!(studio.has_autosave_recovery());
    studio.save_scene().unwrap();
    assert!(!studio.has_autosave_recovery());

    // 3. Start Play-In-Editor (`LoopbackTransport` + live temporary Inspector tweak + zero leak on Stop)!
    let doc_before_play = studio.doc.clone();
    let undo_len_before_play = studio.undo.undo_len();
    studio.selected_entity = Some(npc_id);

    studio.start_play().unwrap();
    assert!(studio.pie.is_some());

    // Step 10 frames walking east across walkable `TallGrass` (IntGrid value 2 must NOT block movement!)
    let start_pos = {
        let pie = studio.pie.as_ref().unwrap();
        pie.session
            .world()
            .get::<&Transform>(pie.player_entity)
            .unwrap()
            .position
            .truncate()
    };
    for _ in 0..10 {
        studio.step_play(1.0 / 60.0, Vec2::new(1.0, 0.0));
    }
    let pie_ref = studio.pie.as_ref().unwrap();
    let end_pos = pie_ref
        .session
        .world()
        .get::<&Transform>(pie_ref.player_entity)
        .unwrap()
        .position
        .truncate();
    assert!(
        end_pos.x > start_pos.x + 5.0,
        "Player must walk smoothly through IntGrid TallGrass (2)"
    );
    assert!(
        pie_ref.loopback_frames_exchanged >= 20,
        "LoopbackTransport must exchange live client/server frames during Play"
    );

    // Apply temporary Play-mode Inspector tweak (`display_name = "TempPlayGhost"`)
    studio
        .set_entity_property(
            npc_id,
            "sample.npc",
            "display_name",
            json!("TempPlayGhost"),
            None,
        )
        .unwrap();
    // Authoring `doc` & `undo` stay 100% untouched during Play!
    assert_eq!(studio.doc, doc_before_play);
    assert_eq!(studio.undo.undo_len(), undo_len_before_play);
    assert!(!studio.undo.is_dirty());

    // Effective Play-mode Inspector & live ECS world DO see `"TempPlayGhost"`!
    let eff_during_play = studio.resolve_effective_components(npc_id).unwrap();
    assert_eq!(
        eff_during_play["sample.npc"]["display_name"],
        json!("TempPlayGhost")
    );
    {
        let pie = studio.pie.as_ref().unwrap();
        let ecs_npc = pie.session.map.scene_to_ecs[&npc_id];
        let live_npc = pie
            .session
            .world()
            .get::<&engine_editor::SampleNpc>(ecs_npc)
            .unwrap();
        assert_eq!(live_npc.display_name, "TempPlayGhost");

        let ecs_portal = pie.session.map.scene_to_ecs[&portal_id];
        let live_meta = pie
            .session
            .world()
            .get::<&LdtkEntityMeta>(ecs_portal)
            .unwrap();
        assert_eq!(live_meta.fields["target_scene"], json!("ember_trail"));
    }

    // Stop Play -> temporary tweak is discarded with ZERO state leak!
    studio.stop_play();
    assert!(studio.pie.is_none());
    assert_eq!(studio.doc, doc_before_play);
    assert!(!studio.undo.is_dirty());
    let eff_after_stop = studio.resolve_effective_components(npc_id).unwrap();
    assert_eq!(eff_after_stop["sample.npc"]["display_name"], json!("Mira"));

    // 4. Cold Reopen `.scene.json` into a fresh `StudioState` -> all authored changes intact!
    let mut reopened = StudioState::new_with_sample();
    reopened.open_scene_from(&scene_file).unwrap();
    assert_eq!(reopened.doc.name, "Canal_Reach");
    assert_eq!(
        reopened
            .doc
            .layer("Ground")
            .unwrap()
            .get_atlas_tile(IVec2::new(-2, -1)),
        Some(0)
    );
    assert_eq!(
        reopened
            .doc
            .layer("Ground")
            .unwrap()
            .get_tile(IVec2::new(2, 0)),
        3
    );
    assert_eq!(
        reopened.resolve_effective_components(npc_id).unwrap()["sample.npc"]["display_name"],
        json!("Mira")
    );
    assert_eq!(
        reopened.resolve_effective_components(portal_id).unwrap()["engine.ldtk_entity"]["fields"]["target_scene"],
        json!("ember_trail")
    );

    let _ = SceneDocument::load_from_path(&scene_file).unwrap();
    let _ = std::fs::remove_dir_all(&temp_dir);
}

#[test]
fn project_file_explorer_create_rename_move_trash_and_undo_roundtrip() {
    let proj_dir = std::env::temp_dir().join(format!("patina_files_ops_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&proj_dir);

    let mut studio = StudioState::new_with_sample();
    studio.bootstrap_and_open_sample_project(&proj_dir).unwrap();
    assert!(proj_dir.join("behaviors/guide.pscript").exists());

    // 1. Create a new script file in the project
    let created = studio
        .create_project_script("behaviors/lantern_hint.pscript")
        .unwrap();
    assert_eq!(created, "behaviors/lantern_hint.pscript");
    assert!(proj_dir.join("behaviors/lantern_hint.pscript").exists());

    // 2. Rename referenced `behaviors/guide.pscript` -> `behaviors/rowan_guide.pscript`
    // Verify both disk file AND Rowan's `patina.behavior.asset` reference update together!
    let renamed = studio
        .rename_project_file("behaviors/guide.pscript", "rowan_guide.pscript")
        .unwrap();
    assert_eq!(renamed, "behaviors/rowan_guide.pscript");
    assert!(!proj_dir.join("behaviors/guide.pscript").exists());
    assert!(proj_dir.join("behaviors/rowan_guide.pscript").exists());
    assert!(
        !studio
            .dependents_of_project_file("behaviors/rowan_guide.pscript")
            .is_empty()
    );

    // 3. Move `behaviors/lantern_hint.pscript` -> `behaviors/north/lantern_hint.pscript`
    let moved = studio
        .move_project_file("behaviors/lantern_hint.pscript", "behaviors/north")
        .unwrap();
    assert_eq!(moved, "behaviors/north/lantern_hint.pscript");
    assert!(!proj_dir.join("behaviors/lantern_hint.pscript").exists());
    assert!(
        proj_dir
            .join("behaviors/north/lantern_hint.pscript")
            .exists()
    );

    // 4. Trash `behaviors/north/lantern_hint.pscript`
    studio
        .trash_project_file("behaviors/north/lantern_hint.pscript")
        .unwrap();
    assert!(
        !proj_dir
            .join("behaviors/north/lantern_hint.pscript")
            .exists()
    );
    assert!(
        !studio
            .files
            .entries
            .contains_key("behaviors/north/lantern_hint.pscript")
    );

    // 5. Undo all 4 file operations in reverse order and verify disk + references restore cleanly!
    studio.undo_file_operation().unwrap(); // Restore from Trash
    assert!(
        proj_dir
            .join("behaviors/north/lantern_hint.pscript")
            .exists()
    );

    studio.undo_file_operation().unwrap(); // Undo Move
    assert!(proj_dir.join("behaviors/lantern_hint.pscript").exists());

    studio.undo_file_operation().unwrap(); // Undo Rename -> restores `behaviors/guide.pscript` & entity reference!
    assert!(proj_dir.join("behaviors/guide.pscript").exists());
    assert!(
        !studio
            .dependents_of_project_file("behaviors/guide.pscript")
            .is_empty()
    );

    studio.undo_file_operation().unwrap(); // Undo Create
    assert!(!proj_dir.join("behaviors/lantern_hint.pscript").exists());

    let _ = std::fs::remove_dir_all(&proj_dir);
}

#[test]
fn external_game_project_maps_behaviors_prefabs_and_manifest_open_cleanly() {
    let game_dir = std::env::temp_dir().join(format!("patina_ext_game_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&game_dir);
    std::fs::create_dir_all(game_dir.join("Maps")).unwrap();
    std::fs::create_dir_all(game_dir.join("Behaviors")).unwrap();
    std::fs::create_dir_all(game_dir.join("Prefabs")).unwrap();

    // 1. Write `patina.project.json` declaring a custom domain action `game.portal_travel` & query `game.party_size`
    let manifest_json = r#"{
      "name": "River Valley Adventure",
      "default_scene": "Maps/harbor_gate.scene.json",
      "actions": [
        {
          "id": "game.portal_travel",
          "params": [
            { "name": "target_map", "ty": "Text", "default_value": null, "help": "Destination map slug." },
            { "name": "player", "ty": "Entity", "default_value": null, "help": "Traveling player." }
          ],
          "label": "Travel through portal",
          "help": "Requests an authoritative map transition for `player`.",
          "example_pscript": "object Portal\n  on enter_zone(player)\n    do game.portal_travel(target_map: \"north_gate\", player: player)\n  end\nend\n",
          "provider": "game.world 0.1",
          "access": "InstanceOnly",
          "registered_by": "patina.project.json"
        }
      ],
      "queries": [
        {
          "id": "game.party_size",
          "params": [
            { "name": "player", "ty": "Entity", "default_value": null, "help": "Player to inspect." }
          ],
          "return_type": "Int",
          "label": "Party size",
          "help": "Returns party member count.",
          "provider": "game.world 0.1",
          "access": "SharedWorld",
          "registered_by": "patina.project.json"
        }
      ]
    }"#;
    std::fs::write(game_dir.join("patina.project.json"), manifest_json).unwrap();

    // 2. Write `Prefabs/player_spawn.prefab.json` & `Prefabs/harbor_guide.prefab.json`
    let spawn_prefab = PrefabDocument::new("game.player_spawn", "Player Spawn", "Triggers")
        .with_component("engine.transform", json!({ "xy": [0.0, 0.0], "z": 0.0 }))
        .with_component("engine.name", json!({ "value": "Player Spawn" }));
    std::fs::write(
        game_dir.join("Prefabs/player_spawn.prefab.json"),
        serde_json::to_string_pretty(&spawn_prefab).unwrap(),
    )
    .unwrap();

    let guide_prefab = PrefabDocument::new("game.harbor_guide", "Harbor Guide", "Characters")
        .with_component("engine.transform", json!({ "xy": [0.0, 0.0], "z": 0.0 }))
        .with_component("engine.name", json!({ "value": "Harbor Guide" }))
        .with_component(
            "patina.behavior",
            json!({ "asset": "Behaviors/harbor_guide.pscript" }),
        );
    std::fs::write(
        game_dir.join("Prefabs/harbor_guide.prefab.json"),
        serde_json::to_string_pretty(&guide_prefab).unwrap(),
    )
    .unwrap();

    // 3. Write `Behaviors/harbor_guide.pscript` & `Behaviors/route_portal.pscript` (using `game.party_size`, `enter_zone`, + `game.portal_travel`!)
    std::fs::write(
        game_dir.join("Behaviors/harbor_guide.pscript"),
        r#"object HarborGuide
  param greeting: Text = "Mind the canal steps!"
  state greeted: Bool = false

  on interact(player)
    if game.party_size(player: player) >= 0 and not greeted
      say greeting to player
      set greeted = true
    else
      say "Follow the towpath north." to player
    end
  end
end
"#,
    )
    .unwrap();

    std::fs::write(
        game_dir.join("Behaviors/route_portal.pscript"),
        r#"object RoutePortal
  param destination: Text = "canal_reach"

  on enter_zone(player)
    say "Stepping onto the canal towpath..." to player
    do game.portal_travel(target_map: destination, player: player)
  end
end
"#,
    )
    .unwrap();

    // 4. Write `Maps/harbor_gate.scene.json` with Ground tiles, `game.player_spawn`, `game.harbor_guide`, & portal!
    let mut scene = SceneDocument::new_template("Harbor Gate", 32);
    for gx in 0..4 {
        scene
            .layer_mut("Ground")
            .unwrap()
            .set_tile(IVec2::new(gx, 1), 1)
            .unwrap();
    }
    let spawn_id = scene.allocate_entity_id();
    scene.entities.insert(
        spawn_id,
        engine_scene::EntityRecord {
            extra: Default::default(),
            id: spawn_id,
            prefab: Some("game.player_spawn".to_owned()),
            components: std::collections::BTreeMap::from([(
                "engine.transform".to_owned(),
                json!({ "xy": [32.0, 32.0], "z": 0.0 }),
            )]),
        },
    );
    let guide_id = scene.allocate_entity_id();
    scene.entities.insert(
        guide_id,
        engine_scene::EntityRecord {
            extra: Default::default(),
            id: guide_id,
            prefab: Some("game.harbor_guide".to_owned()),
            components: std::collections::BTreeMap::from([(
                "engine.transform".to_owned(),
                json!({ "xy": [64.0, 32.0], "z": 0.0 }),
            )]),
        },
    );
    let portal_id = scene.allocate_entity_id();
    scene.entities.insert(
        portal_id,
        engine_scene::EntityRecord {
            extra: Default::default(),
            id: portal_id,
            prefab: None,
            components: std::collections::BTreeMap::from([
                (
                    "engine.transform".to_owned(),
                    json!({ "xy": [96.0, 32.0], "z": 0.0 }),
                ),
                ("engine.name".to_owned(), json!({ "value": "Canal Portal" })),
                (
                    "patina.behavior".to_owned(),
                    json!({ "asset": "Behaviors/route_portal.pscript" }),
                ),
            ]),
        },
    );
    scene
        .save_to_path(&game_dir.join("Maps/harbor_gate.scene.json"))
        .unwrap();

    // 5. Open `game_dir` in generic `StudioState` -> zero errors, custom prefab + custom `.pscript` vocabulary work!
    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&game_dir).unwrap();
    assert_eq!(studio.files.project_name, "River Valley Adventure");
    assert_eq!(studio.doc.name, "Harbor Gate");
    assert!(
        studio.problems.is_empty(),
        "Unexpected problems: {:?}",
        studio.problems
    );
    assert!(
        studio
            .files
            .entries
            .contains_key("Maps/harbor_gate.scene.json")
    );
    assert!(
        studio
            .files
            .entries
            .contains_key("Behaviors/harbor_guide.pscript")
    );
    assert!(
        studio
            .files
            .entries
            .contains_key("Behaviors/route_portal.pscript")
    );
    assert!(
        studio
            .files
            .entries
            .contains_key("Prefabs/harbor_guide.prefab.json")
    );

    // Verify both `.pscript` files compiled with 0 errors AND built non-empty Cards!
    let portal_sdoc = &studio.scripts.drafts.documents["Behaviors/route_portal.pscript"];
    assert_eq!(
        portal_sdoc.error_count(),
        0,
        "Diagnostics: {:?}",
        portal_sdoc.compile.diagnostics
    );
    assert!(!portal_sdoc.cards.is_empty());

    // Start Play-In-Editor and interact with Harbor Guide + fire `enter_zone` on Route Portal!
    studio.start_play().unwrap();
    let cue = studio.interact_with_entity_in_play(guide_id);
    assert_eq!(
        cue.as_ref().map(|(_, text)| text.as_str()),
        Some("Mind the canal steps!")
    );

    {
        let pie = studio.pie.as_mut().unwrap();
        pie.script_runtime
            .schedule_trigger(
                pie.script_tick + 1,
                portal_id.0,
                "patina.enter_zone",
                std::collections::BTreeMap::from([(
                    "player".to_owned(),
                    engine_script::ScriptValue::Entity(1),
                )]),
            )
            .unwrap();
        let outcome = pie.script_runtime.step_tick(pie.script_tick + 1, &[], None);
        assert_eq!(outcome.dialogue.len(), 1);
        assert_eq!(outcome.commands.len(), 1);
        assert_eq!(outcome.commands[0].action_id, "game.portal_travel");
        assert_eq!(
            outcome.commands[0].args["target_map"],
            engine_script::ScriptValue::Text("canal_reach".to_owned())
        );
    }
    studio.stop_play();

    let _ = std::fs::remove_dir_all(&game_dir);
}

#[test]
fn t53_camera_clamp_missing_asset_diagnostics_and_starter_provenance() {
    // 1. Verify Studio starter provenance manifest parses cleanly and zero source files reference retired sprites!
    let prov_raw = include_str!("../../engine_scene/assets/starter/provenance.json");
    let prov: serde_json::Value = serde_json::from_str(prov_raw).expect("valid provenance.json");
    assert_eq!(prov["provider"], "PixelLab");
    assert_eq!(
        prov["starter_tiles_and_props"]
            .as_object()
            .expect("starter_tiles_and_props map")
            .len(),
        8
    );

    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for entry in std::fs::read_dir(src_dir).unwrap().flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) == Some("rs") {
            let text = std::fs::read_to_string(entry.path()).unwrap();
            assert!(
                !text.contains("npc_rowan.png") && !text.contains("follower48_south.png"),
                "Retired sprite reference found in {:?}",
                entry.path()
            );
        }
    }

    // 2. Verify clamped 640x360 camera center on a 20x22 (`640x704`) map with `PlayerSpawn` at `(336, 187)`
    // AND missing external sprite/prop diagnostics (`#40` item 1 fail-first proof)!
    let proj_dir = std::env::temp_dir().join(format!("patina_t53_parity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&proj_dir);
    std::fs::create_dir_all(proj_dir.join("Maps")).unwrap();

    let mut doc = SceneDocument::new_template("Quay Test", 32);
    if let Some(ground) = doc.layer_mut("Ground") {
        for y in 0..22 {
            for x in 0..20 {
                ground.set_tile(IVec2::new(x, y), 1).unwrap();
            }
        }
    }
    let spawn_id = doc.allocate_entity_id();
    let mut spawn_rec = engine_scene::EntityRecord {
        extra: Default::default(),
        id: spawn_id,
        prefab: None,
        components: std::collections::BTreeMap::new(),
    };
    spawn_rec.components.insert(
        "engine.transform".to_owned(),
        json!({ "xy": [336.0, 187.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
    );
    spawn_rec.components.insert(
        "engine.ldtk_entity".to_owned(),
        json!({ "iid": "spawn-1", "identifier": "PlayerSpawn", "pivot": [0.5, 1.0], "fields": { "facing": "S" } }),
    );
    doc.entities.insert(spawn_id, spawn_rec);

    let missing_prop_id = doc.allocate_entity_id();
    let mut prop_rec = engine_scene::EntityRecord {
        extra: Default::default(),
        id: missing_prop_id,
        prefab: None,
        components: std::collections::BTreeMap::new(),
    };
    prop_rec.components.insert(
        "engine.transform".to_owned(),
        json!({ "xy": [200.0, 200.0], "z": 0.0, "rotation_deg": 0.0, "scale_xy": [1.0, 1.0] }),
    );
    prop_rec.components.insert(
        "engine.ldtk_entity".to_owned(),
        json!({ "iid": "prop-missing", "identifier": "Prop", "pivot": [0.5, 1.0], "fields": { "sprite": "nonexistent_prop_xyz" } }),
    );
    doc.entities.insert(missing_prop_id, prop_rec);

    doc.save_to_path(&proj_dir.join("Maps/quay_test.scene.json"))
        .unwrap();

    let mut studio = StudioState::new_with_sample();
    studio.open_project_directory(&proj_dir).unwrap();

    // Camera clamp with the game's 320 x 180 view: 640px wide -> X `336.0.clamp(160.0, 480.0)`;
    // 704px tall -> Y `187.0.clamp(90.0, 614.0)`.
    let cam = studio.clamped_game_camera_center();
    assert_eq!(cam, Vec2::new(336.0, 187.0));

    // Fit-to-map on a 1440x900 viewport central stage (`1116 x 706`) picks crisp 100% (`zoom_index == 1`), NEVER 50%!
    studio.fit_camera_to_map(Vec2::new(1116.0, 706.0));
    assert_eq!(studio.camera().zoom_index, 1);

    // Missing `nonexistent_prop_xyz.png` MUST surface in `studio.problems` (`#40` item 1)!
    assert!(
        studio
            .problems
            .iter()
            .any(|p| p.entity == Some(missing_prop_id)
                && p.asset_ref.as_deref() == Some("nonexistent_prop_xyz.png")),
        "Expected missing prop diagnostic in Problems, got: {:?}",
        studio.problems
    );

    // Runtime `/sprites/` sheet + `.json` sidecar MUST beat raw `/art/.../source/mannequin/` intermediates!
    let raw_dir = proj_dir.join("assets/art/wardrobe/source/player/mannequin");
    let runtime_dir = proj_dir.join("assets/slice1/sprites");
    std::fs::create_dir_all(&raw_dir).unwrap();
    std::fs::create_dir_all(&runtime_dir).unwrap();
    std::fs::write(raw_dir.join("player.png"), b"raw").unwrap();
    std::fs::write(runtime_dir.join("player.png"), b"runtime").unwrap();
    std::fs::write(runtime_dir.join("player.json"), b"{}").unwrap();
    let resolved_png =
        engine_editor::viewport_gpu::find_external_png_in_project(&proj_dir, "player", false)
            .expect("player.png should resolve");
    assert_eq!(resolved_png, runtime_dir.join("player.png"));

    let _ = std::fs::remove_dir_all(&proj_dir);
}
