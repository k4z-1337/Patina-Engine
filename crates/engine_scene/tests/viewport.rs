//! A map has one transient viewport history. The host supplies its current
//! logical center on every call, including when a pan intervenes.
use engine_scene::{
    ComponentRegistry, PaintTileCommand, PrefabRegistry, SceneDocument, UndoStack,
    viewport::{
        Camera3dHostContext, Camera3dPatch, Camera3dState,
        DiagnosticsMode::{Off, Panel, Summary},
        GridProjection::{Isometric2to1, Orthogonal},
        Renderer3dPatch, Renderer3dQuality, Renderer3dResolution, Renderer3dShading,
        Renderer3dState, Renderer3dTonemap, ViewError, ViewRequest, ViewStatus, Viewport,
        ViewportOp::{self, Redo, SetCamera3d, SetDiagnostics, SetProjection, SetRenderer3d, Undo},
        layers::LayerSet,
        studio::{StudioControls, StudioPatch, Tool},
    },
};
use glam::{IVec2, Vec2};

const OFF: ViewportOp = SetDiagnostics { mode: Off };
const SUMMARY: ViewportOp = SetDiagnostics { mode: Summary };
const PANEL: ViewportOp = SetDiagnostics { mode: Panel };
const ISO: ViewportOp = SetProjection {
    projection: Isometric2to1,
};
const FLAT: ViewportOp = SetProjection {
    projection: Orthogonal,
};

fn run(
    view: &mut Viewport,
    ops: &[ViewportOp],
    center: Vec2,
    revision: u64,
    actor: &str,
    dry_run: bool,
) -> Result<ViewStatus, ViewError> {
    view.execute(
        ViewRequest {
            ops,
            logical_center: center,
            expected_revision: revision,
            actor,
            dry_run,
        },
        &ComponentRegistry::new(),
        &PrefabRegistry::new(),
    )
}

fn hosted(
    view: &mut Viewport,
    ops: &[ViewportOp],
    current: StudioControls,
    revision: u64,
    dry_run: bool,
) -> Result<ViewStatus, ViewError> {
    view.execute_hosted(
        ViewRequest {
            ops,
            logical_center: Vec2::ZERO,
            expected_revision: revision,
            actor: "stdio:agent",
            dry_run,
        },
        &ComponentRegistry::new(),
        &PrefabRegistry::new(),
        current,
        false,
    )
}

fn layers(indices: &[u32]) -> LayerSet {
    indices.iter().fold(LayerSet::default(), |set, &i| {
        set.with(i, true).expect("index below the cap")
    })
}

#[test]
fn a_layer_toggle_previews_commits_and_undoes_only_its_field() {
    use engine_scene::tier::Tier;
    let hide = ViewportOp::Studio {
        controls: StudioPatch {
            hidden_layers: Some(layers(&[1])),
            ..Default::default()
        },
    };
    assert_eq!(hide.tier(), Tier::Write);
    assert_eq!(
        serde_json::to_string(&hide).unwrap(),
        r#"{"op":"viewport.studio","controls":{"hidden_layers":[1]}}"#
    );
    let mut view = Viewport::default();
    // Layer eyes and locks belong to a Studio desktop, never a standalone view.
    assert_eq!(
        run(&mut view, &[hide], Vec2::ZERO, 0, "agent", false)
            .unwrap_err()
            .code,
        "studio_unavailable"
    );
    let host = StudioControls::default();
    let preview = hosted(&mut view, &[hide], host, 0, true).unwrap();
    assert_eq!(preview.revision, 0);
    assert_eq!(
        preview.studio_controls,
        Some(StudioControls {
            hidden_layers: layers(&[1]),
            ..host
        })
    );
    assert_eq!(view.revision(), 0);
    assert_eq!(view.audit().len(), 0);
    assert_eq!(view.undo_label(), None);
    let committed = hosted(&mut view, &[hide], host, 0, false).unwrap();
    assert_eq!(
        committed,
        ViewStatus {
            revision: 1,
            ..preview
        }
    );
    assert_eq!(view.last_tier(), Tier::Write);
    assert_eq!(view.undo_label(), Some("Change Studio layers"));
    // The host changes the grid outside this history. Undo restores only the mask.
    let hidden = committed.studio_controls.unwrap();
    let later = StudioControls {
        grid: !hidden.grid,
        ..hidden
    };
    let undone = hosted(&mut view, &[Undo {}], later, 1, false).unwrap();
    assert_eq!(undone.revision, 2);
    assert_eq!(
        undone.studio_controls,
        Some(StudioControls {
            hidden_layers: LayerSet::default(),
            ..later
        })
    );
    // A lock beside another control is a workspace change, still one entry.
    let lock_and_grid = ViewportOp::Studio {
        controls: StudioPatch {
            locked_layers: Some(layers(&[0, 2])),
            grid: Some(hidden.grid),
            ..Default::default()
        },
    };
    let both = hosted(&mut view, &[lock_and_grid], later, 2, false).unwrap();
    let both = both.studio_controls.unwrap();
    assert_eq!(both.locked_layers.indices().collect::<Vec<_>>(), [0, 2]);
    assert_eq!(both.grid, hidden.grid);
    assert_eq!(view.undo_label(), Some("Change Studio workspace"));
    let lock = ViewportOp::Studio {
        controls: StudioPatch {
            locked_layers: Some(layers(&[0])),
            ..Default::default()
        },
    };
    hosted(&mut view, &[lock], both, 3, false).unwrap();
    assert_eq!(view.undo_label(), Some("Change Studio layers"));
}

#[test]
fn restart_history_keeps_settings_and_never_reuses_a_revision() {
    let mut view = Viewport::default();
    let c = Vec2::new(5., -3.);
    run(&mut view, &[ISO, PANEL], c, 0, "studio", false).unwrap();
    run(&mut view, &[SUMMARY], c, 1, "studio", false).unwrap();
    run(&mut view, &[Undo {}], c, 2, "studio", false).unwrap();
    let before = view.status(c).unwrap();
    assert!(before.can_undo && before.can_redo);
    let old_entries = view.audit().map(|e| e.entry).collect::<Vec<_>>();
    view.restart_history();
    let after = view.status(c).unwrap();
    assert_eq!(after.projection, Isometric2to1);
    assert_eq!(after.diagnostics_mode, Panel);
    assert!(!view.follows_game_projection(), "the pin is kept");
    assert!(!after.can_undo && !after.can_redo);
    assert_eq!(view.audit().len(), 0);
    assert!(after.revision > before.revision);
    // A client that read the old history can never commit against the new one.
    for dry_run in [true, false] {
        assert_eq!(
            run(&mut view, &[FLAT], c, before.revision, "agent", dry_run)
                .unwrap_err()
                .code,
            "view_revision_conflict"
        );
        assert_eq!(
            run(&mut view, &[Undo {}], c, after.revision, "agent", dry_run)
                .unwrap_err()
                .code,
            "view_history_empty"
        );
    }
    let next = run(&mut view, &[FLAT], c, after.revision, "agent", false).unwrap();
    assert!(next.revision > after.revision);
    let entry = view.audit().last().unwrap().entry;
    assert!(old_entries.iter().all(|&old| old < entry));
    assert_eq!(
        run(&mut view, &[Undo {}], c, next.revision, "agent", false)
            .unwrap()
            .projection,
        Isometric2to1
    );
}

#[test]
fn a_pristine_view_follows_the_map_but_explicit_projection_has_its_own_undo() {
    let mut view = Viewport::new(Isometric2to1);
    let c = Vec2::new(96., -32.);
    assert_eq!(view.status(c).unwrap().center_world, Vec2::new(64., 16.));
    view.follow_game_projection(Orthogonal);
    assert_eq!(view.status(c).unwrap().center_world, c);
    assert_eq!(view.revision(), 0);
    assert_eq!(view.audit().len(), 0);
    view.follow_game_projection(Isometric2to1);
    run(&mut view, &[FLAT], c, 0, "studio", false).unwrap();
    view.follow_game_projection(Isometric2to1);
    assert_eq!(view.status(c).unwrap().projection, Orthogonal);
    let restored = run(&mut view, &[Undo {}], c, 1, "studio", false).unwrap();
    assert_eq!(restored.projection, Isometric2to1);
    assert_eq!(restored.revision, 2);
}

#[test]
fn diagnostics_undo_and_redo_follow_later_authored_projection_changes() {
    let mut view = Viewport::default();
    let c = Vec2::new(96., -32.);
    assert_eq!(view.status(c).unwrap().diagnostics_mode, Off);
    // A projection that returns to its starting value also leaves following intact.
    let batch = [SUMMARY, ISO, PANEL, FLAT];
    let changed = run(&mut view, &batch, c, 0, "agent", false).unwrap();
    assert_eq!(changed.diagnostics_mode, Panel);
    assert_eq!(changed.projection, Orthogonal);
    assert!(view.follows_game_projection());
    view.follow_game_projection(Isometric2to1);
    let preview = run(&mut view, &[Undo {}], c, 1, "studio", true).unwrap();
    assert_eq!(preview.diagnostics_mode, Off);
    assert_eq!(preview.projection, Isometric2to1);
    assert_eq!(preview.center_world, Vec2::new(64., 16.));
    assert_eq!(view.status(c).unwrap().diagnostics_mode, Panel);
    let undone = run(&mut view, &[Undo {}], c, 1, "studio", false).unwrap();
    assert_eq!(
        undone,
        ViewStatus {
            revision: 2,
            ..preview
        }
    );
    assert_eq!(
        run(&mut view, &[PANEL, OFF], c, 2, "agent", false).unwrap(),
        undone
    );
    view.follow_game_projection(Orthogonal);
    let redone = run(&mut view, &[Redo {}], c, 2, "agent", false).unwrap();
    assert_eq!(
        redone,
        ViewStatus {
            revision: 3,
            ..changed
        }
    );
    assert!(view.follows_game_projection());
    assert_eq!(
        view.audit().map(|change| change.entry).collect::<Vec<_>>(),
        [1, 1, 1]
    );
}

#[test]
fn mixed_sets_preview_commit_and_reverse_each_field_as_one_edit() {
    let mut view = Viewport::default();
    let c = Vec2::new(23., -7.);
    let original = view.status(c).unwrap();
    let batch = [PANEL, ISO, SUMMARY, FLAT, ISO];
    let preview = run(&mut view, &batch, c, 0, "studio", true).unwrap();
    assert_eq!(preview.diagnostics_mode, Summary);
    assert_eq!(preview.projection, Isometric2to1);
    assert!(preview.can_undo && !preview.can_redo);
    assert_eq!(view.status(c).unwrap(), original);
    assert!(view.follows_game_projection());
    let changed = run(&mut view, &batch, c, 0, "studio", false).unwrap();
    assert_eq!(
        changed,
        ViewStatus {
            revision: 1,
            ..preview
        }
    );
    assert!(!view.follows_game_projection());
    assert_eq!(
        run(&mut view, &batch, c, 1, "agent", false).unwrap(),
        changed
    );
    assert_eq!(view.audit().len(), 1);
    // A second actor changes only diagnostics. Both actors can preview and
    // undo the next real entry after a pan, with no shadow history.
    let panned = Vec2::new(112., -16.);
    for (revision, actor, op, projection, mode, can_undo, can_redo) in [
        (1, "agent", PANEL, Isometric2to1, Panel, true, false),
        (2, "studio", Undo {}, Isometric2to1, Summary, true, true),
        (3, "agent", Undo {}, Orthogonal, Off, false, true),
        (4, "studio", Redo {}, Isometric2to1, Summary, true, true),
        (5, "agent", Redo {}, Isometric2to1, Panel, true, false),
    ] {
        let before = view.status(panned).unwrap();
        let preview = run(&mut view, &[op], panned, revision, actor, true).unwrap();
        assert_eq!(
            preview,
            ViewStatus {
                projection,
                diagnostics_mode: mode,
                camera_3d: Camera3dState::default(),
                renderer_3d: Renderer3dState::default(),
                studio_controls: None,
                center_world: projection.project(panned).unwrap(),
                revision,
                can_undo,
                can_redo,
            }
        );
        assert_eq!(view.status(panned).unwrap(), before);
        let after = run(&mut view, &[op], panned, revision, actor, false).unwrap();
        assert_eq!(
            after,
            ViewStatus {
                revision: revision + 1,
                ..preview
            }
        );
        assert!(!view.follows_game_projection());
    }
    assert_eq!(
        view.audit().map(|change| change.entry).collect::<Vec<_>>(),
        [1, 2, 2, 1, 1, 2]
    );
    assert_eq!(view.audit().last().unwrap().actor.as_deref(), Some("agent"));
}

#[test]
fn projected_camera_uses_each_layers_pixel_origin_and_cell_size() {
    use engine_scene::starter::{
        game_bounds_px, game_camera_center, game_foot_offset, painted_bounds_px,
    };
    let mut doc = SceneDocument::new_template("Offsets", 32);
    let layer = &mut doc.tile_layers[0];
    layer.px_offset = [-4, 12];
    layer.tileset_rel_path = Some("forest.png".into());
    layer.int_grid_size = Some(16);
    layer.set_tile(IVec2::new(-1, 0), 1).unwrap();
    layer.set_tile(IVec2::new(6, 3), 1).unwrap();
    assert_eq!(game_bounds_px(&doc, Orthogonal), painted_bounds_px(&doc));
    let bounds = game_bounds_px(&doc, Isometric2to1);
    assert_eq!(bounds, Some((Vec2::new(-20., 12.), Vec2::new(108., 76.))));
    let center = game_camera_center(
        Isometric2to1,
        Vec2::splat(500.),
        bounds,
        Vec2::new(160., 90.),
    );
    assert_eq!(center, Vec2::new(0., 22.));
    let clamped = game_camera_center(
        Isometric2to1,
        Vec2::new(500., -500.),
        bounds,
        Vec2::splat(8.),
    );
    assert_eq!(clamped, Vec2::new(40., 6.));
    assert_eq!(game_foot_offset(Isometric2to1, 32.), Vec2::splat(16.));
    assert_eq!(game_foot_offset(Orthogonal, 32.), Vec2::new(16., 32.));
}

#[test]
fn projection_changes_use_the_current_center_even_after_panning() {
    let mut a = Viewport::default();
    let b = Viewport::default();
    let c = Vec2::new(96., -32.);
    let preview = run(&mut a, &[ISO], c, 0, "studio", true).unwrap();
    assert_eq!(preview.center_world, Vec2::new(64., 16.));
    assert_eq!(preview.projection, Isometric2to1);
    assert_eq!(preview.revision, 0);
    assert_eq!(a.status(c).unwrap(), b.status(c).unwrap());
    assert_eq!(a.audit().len(), 0);
    let applied = run(&mut a, &[ISO], c, 0, "studio", false).unwrap();
    assert_eq!(applied.center_world, preview.center_world);
    assert_eq!(applied.revision, 1);
    let panned = applied
        .projection
        .logical_center(Vec2::new(74., 12.))
        .unwrap();
    assert_eq!(panned, Vec2::new(98., -50.));
    let inverse = run(&mut a, &[Undo {}], panned, 1, "stdio:A", true).unwrap();
    assert_eq!(inverse.center_world, panned);
    assert!(inverse.can_redo && !inverse.can_undo);
    assert_eq!(a.revision(), 1);
    let undone = run(&mut a, &[Undo {}], panned, 1, "stdio:A", false).unwrap();
    assert_eq!(undone.projection, Orthogonal);
    assert_eq!(undone.center_world, panned);
    // Same projection while a redo is available must leave it available.
    assert_eq!(
        run(&mut a, &[FLAT], panned, 2, "studio", false).unwrap(),
        undone
    );
    let redo = run(
        &mut a,
        &[Redo {}],
        Vec2::new(-17.5, 3.25),
        2,
        "studio",
        false,
    )
    .unwrap();
    assert_eq!(redo.center_world, Vec2::new(-10.375, -3.5625));
    assert_eq!(redo.revision, 3);
    assert_eq!(
        a.audit().map(|e| e.actor.as_deref()).collect::<Vec<_>>(),
        [Some("studio"), Some("stdio:A"), Some("studio")]
    );
    assert_eq!(b.revision(), 0);
    assert_eq!(b.status(c).unwrap().projection, Orthogonal);
}

#[test]
fn rejection_leaves_view_and_redo_intact() {
    let mut view = Viewport::default();
    let c = Vec2::new(1., 2.);
    run(&mut view, &[ISO], c, 0, "studio", false).unwrap();
    let before = run(&mut view, &[Undo {}], c, 1, "studio", false).unwrap();
    let log = view.audit().cloned().collect::<Vec<_>>();
    for dry in [false, true] {
        for (ops, center, rev, actor, code) in [
            (&[FLAT][..], c, 1, "agent", "view_revision_conflict"),
            (&[ISO], c, 2, " ", "invalid_view_actor"),
            (&[ISO], c, 2, "agent\n", "invalid_view_actor"),
            (
                &[ISO],
                Vec2::splat(f32::NAN),
                2,
                "agent",
                "invalid_view_center",
            ),
            (
                &[ISO],
                Vec2::splat(f32::INFINITY),
                2,
                "agent",
                "invalid_view_center",
            ),
            (&[ISO, Undo {}], c, 2, "agent", "invalid_view_batch"),
            (&[PANEL, ISO, Redo {}], c, 2, "agent", "invalid_view_batch"),
            (&[SUMMARY, FLAT], c, 1, "agent", "view_revision_conflict"),
            (&[], c, 2, "agent", "invalid_view_batch"),
            (&[Undo {}], c, 2, "agent", "view_history_empty"),
        ] {
            let e = run(&mut view, ops, center, rev, actor, dry).unwrap_err();
            assert_eq!(e.code, code);
            assert!(
                !e.path.is_empty()
                    && !e.expected.is_empty()
                    && !e.got.is_empty()
                    && !e.hint.is_empty()
            );
            assert_eq!(view.status(c).unwrap(), before);
            assert!(view.audit().eq(log.iter()));
        }
    }
    assert!(Isometric2to1.logical_center(Vec2::splat(f32::MAX)).is_err());
    assert_eq!(
        run(&mut view, &[Redo {}], c, 2, "agent", false)
            .unwrap()
            .projection,
        Isometric2to1
    );
}

#[test]
fn commands_have_a_closed_explicit_spelling() {
    for (op, text) in [
        (
            ISO,
            r#"{"op":"viewport.set_projection","projection":"isometric_2_to_1"}"#,
        ),
        (
            FLAT,
            r#"{"op":"viewport.set_projection","projection":"orthogonal"}"#,
        ),
        (OFF, r#"{"op":"viewport.set_diagnostics","mode":"off"}"#),
        (
            SUMMARY,
            r#"{"op":"viewport.set_diagnostics","mode":"summary"}"#,
        ),
        (PANEL, r#"{"op":"viewport.set_diagnostics","mode":"panel"}"#),
        (
            ViewportOp::Studio {
                controls: StudioPatch {
                    grid: Some(false),
                    ..Default::default()
                },
            },
            r#"{"op":"viewport.studio","controls":{"grid":false}}"#,
        ),
        (
            SetRenderer3d {
                renderer: Renderer3dPatch {
                    resolution: Some(Renderer3dResolution::Native),
                    msaa_samples: Some(4),
                    ..Default::default()
                },
            },
            r#"{"op":"viewport.set_renderer_3d","renderer":{"resolution":"native","msaa_samples":4}}"#,
        ),
        (Undo {}, r#"{"op":"viewport.undo"}"#),
        (Redo {}, r#"{"op":"viewport.redo"}"#),
    ] {
        assert_eq!(op.tier(), engine_scene::tier::Tier::Write);
        assert_eq!(serde_json::to_string(&op).unwrap(), text);
        assert_eq!(serde_json::from_str::<ViewportOp>(text).unwrap(), op);
    }
    for bad in [
        r#"["viewport.undo"]"#,
        r#"["viewport.redo"]"#,
        r#"["viewport.studio",{"theme":"light"}]"#,
        r#"["viewport.set_diagnostics","panel"]"#,
        r#"{"op":"toggle"}"#,
        r#"{"op":"viewport.studio","controls":["light"]}"#,
        r#"{"op":"viewport.studio","controls":[]}"#,
        r#"{"op":"viewport.studio","controls":null}"#,
        r#"{"op":"viewport.studio","controls":{"grid":null}}"#,
        r#"{"op":"viewport.studio","controls":{"grid":true,"grid":false}}"#,
        r#"{"op":"viewport.set_projection","projection":{"isometric_2_to_1":null}}"#,
        r#"{"op":"viewport.set_projection","projection":null}"#,
        r#"{"op":"viewport.set_projection"}"#,
        r#"{"op":"viewport.set_projection","projection":{"orthogonal":null}}"#,
        r#"{"op":"viewport.set_projection","projection":"anything"}"#,
        r#"{"op":"viewport.set_diagnostics"}"#,
        r#"{"op":"viewport.set_diagnostics","mode":"full"}"#,
        r#"{"op":"viewport.set_diagnostics","mode":{"off":null}}"#,
        r#"{"op":"viewport.set_diagnostics","mode":null}"#,
        r#"{"op":"viewport.set_diagnostics","mode":"panel","extra":true}"#,
        r#"{"op":"viewport.undo","extra":true}"#,
        r#"{"op":"viewport.set_projection","projection":"orthogonal","extra":true}"#,
        r#"{"op":"viewport.set_camera_3d","camera":["focus"]}"#,
        r#"{"op":"viewport.set_camera_3d","camera":{"focus_m":null}}"#,
        r#"{"op":"viewport.set_camera_3d","camera":{"extra":1}}"#,
        r#"{"op":"viewport.set_renderer_3d","renderer":["native"]}"#,
        r#"{"op":"viewport.set_renderer_3d","renderer":{"msaa_samples":null}}"#,
        r#"{"op":"viewport.set_renderer_3d","renderer":{"bloom":true,"bloom":false}}"#,
        r#"{"op":"viewport.set_renderer_3d","renderer":{"extra":1}}"#,
    ] {
        assert!(serde_json::from_str::<ViewportOp>(bad).is_err(), "{bad}");
    }
}

#[test]
fn viewport_ops_schema_matches_the_typed_commands() {
    let legacy = ComponentRegistry::viewport_ops_schema();
    assert_eq!(legacy["items"]["oneOf"].as_array().unwrap().len(), 5);

    let schema = ComponentRegistry::current_viewport_ops_schema();
    assert_eq!(schema["type"], "array");
    assert_eq!(schema["minItems"], 1);
    assert_eq!(schema["maxItems"], 16);
    assert_eq!(schema["items"]["type"], "object");
    let variants = schema["items"]["oneOf"].as_array().unwrap();
    assert_eq!(variants.len(), 6);
    let studio = &variants[3];
    let cam3d = &variants[4];
    let ren3d = &variants[5];
    let (set, history, diagnostics) = (&variants[0], &variants[1], &variants[2]);
    for (variant, fields) in [
        (set, &["op", "projection"][..]),
        (history, &["op"]),
        (diagnostics, &["op", "mode"]),
        (studio, &["op", "controls"]),
        (cam3d, &["op", "camera"]),
        (ren3d, &["op", "renderer"]),
    ] {
        assert_eq!(variant["additionalProperties"], false);
        assert_eq!(
            variant["properties"].as_object().unwrap().len(),
            fields.len()
        );
        assert_eq!(variant["required"], serde_json::json!(fields));
    }
    let projections = set["properties"]["projection"]["enum"].as_array().unwrap();
    let history_ids = history["properties"]["op"]["enum"].as_array().unwrap();
    let modes = diagnostics["properties"]["mode"]["enum"]
        .as_array()
        .unwrap();
    assert_eq!(modes.len(), 3);
    assert_eq!(projections.len(), 2);
    assert_eq!(history_ids.len(), 2);
    let desktop = ViewportOp::Studio {
        controls: engine_scene::viewport::studio::StudioPatch {
            mcp: Some(true),
            ..Default::default()
        },
    };
    let camera_op = SetCamera3d {
        camera: Camera3dPatch {
            focus_m: Some([1.0, 2.0, -3.0]),
            distance_m: Some(15.0),
            ..Default::default()
        },
    };
    let renderer_op = SetRenderer3d {
        renderer: Renderer3dPatch {
            resolution: Some(Renderer3dResolution::Native),
            scale_factor: Some(1.25),
            ..Default::default()
        },
    };
    for command in [
        FLAT,
        ISO,
        OFF,
        SUMMARY,
        PANEL,
        desktop,
        camera_op,
        renderer_op,
        Undo {},
        Redo {},
    ] {
        let wire = serde_json::to_value(command).unwrap();
        assert_eq!(command.tier(), engine_scene::tier::Tier::Write);
        assert_eq!(
            engine_scene::tier::of_change(wire["op"].as_str().unwrap()),
            command.tier()
        );
        match command {
            SetProjection { .. } => {
                assert_eq!(wire["op"], set["properties"]["op"]["const"]);
                assert!(projections.contains(&wire["projection"]));
            }
            SetDiagnostics { .. } => {
                assert_eq!(wire["op"], diagnostics["properties"]["op"]["const"]);
                assert!(modes.contains(&wire["mode"]));
            }
            ViewportOp::Studio { .. } => {
                assert_eq!(wire["op"], studio["properties"]["op"]["const"]);
                assert_eq!(wire["controls"]["mcp"], true);
                assert_eq!(studio["properties"]["controls"]["minProperties"], 1);
            }
            SetCamera3d { .. } => {
                assert_eq!(wire["op"], cam3d["properties"]["op"]["const"]);
                assert_eq!(cam3d["properties"]["camera"]["minProperties"], 1);
            }
            SetRenderer3d { .. } => {
                assert_eq!(wire["op"], ren3d["properties"]["op"]["const"]);
                assert_eq!(ren3d["properties"]["renderer"]["minProperties"], 1);
            }
            Undo {} | Redo {} => assert!(history_ids.contains(&wire["op"])),
        }
    }
}

#[test]
fn camera_3d_and_view_3d_tool_coupling_preview_commit_coalesce_and_undo() {
    let mut view = Viewport::default();
    let reg = ComponentRegistry::new();
    let prefabs = PrefabRegistry::new();

    // 1. `tool: Rotate` auto-enables `view_3d: true`, `view_3d: false` auto-reverts `tool: Select`,
    //    and `Undo` restores both `tool: Rotate` and `view_3d: true`!
    let base = StudioControls::default();
    let set_rot = ViewportOp::Studio {
        controls: StudioPatch {
            tool: Some(Tool::Rotate),
            ..Default::default()
        },
    };
    let s1 = hosted(&mut view, &[set_rot], base, 0, false).unwrap();
    let c1 = s1.studio_controls.unwrap();
    assert_eq!(c1.tool, Tool::Rotate);
    assert!(c1.view_3d);

    let exit_3d = ViewportOp::Studio {
        controls: StudioPatch {
            view_3d: Some(false),
            ..Default::default()
        },
    };
    let s2 = hosted(&mut view, &[exit_3d], c1, 1, false).unwrap();
    let c2 = s2.studio_controls.unwrap();
    assert!(!c2.view_3d);
    assert_eq!(c2.tool, Tool::Select);

    let undone = hosted(&mut view, &[Undo {}], c2, 2, false).unwrap();
    let cu = undone.studio_controls.unwrap();
    assert!(cu.view_3d);
    assert_eq!(cu.tool, Tool::Rotate);

    // Conflicting explicit `{tool: Rotate, view_3d: false}` in one batch refuses cleanly.
    let conflict = ViewportOp::Studio {
        controls: StudioPatch {
            tool: Some(Tool::Rotate),
            view_3d: Some(false),
            ..Default::default()
        },
    };
    assert_eq!(
        hosted(&mut view, &[conflict], cu, 3, false)
            .unwrap_err()
            .code,
        "invalid_view_batch"
    );

    // 2. `viewport.set_camera_3d` previews, validates bounds, coalesces continuous gesture frames,
    //    supports `frame_selection: true`, and undoes/redoes cleanly!
    let bad_pitch = SetCamera3d {
        camera: Camera3dPatch {
            pitch_rad: Some(2.5),
            ..Default::default()
        },
    };
    assert_eq!(
        run(&mut view, &[bad_pitch], Vec2::ZERO, 3, "agent", false)
            .unwrap_err()
            .code,
        "invalid_camera_3d"
    );

    let default_cam = view.camera_3d();
    for step in 1..=5 {
        let op = SetCamera3d {
            camera: Camera3dPatch {
                yaw_rad: Some(0.2 * f64::from(step)),
                distance_m: Some(10.0 + f64::from(step)),
                ..Default::default()
            },
        };
        let rev = view.revision();
        view.execute_with_camera(
            ViewRequest {
                ops: &[op],
                logical_center: Vec2::ZERO,
                expected_revision: rev,
                actor: "studio",
                dry_run: false,
            },
            &reg,
            &prefabs,
            Camera3dHostContext {
                frame_target: None,
                gesture: Some(77),
            },
        )
        .unwrap();
    }
    assert_eq!(view.camera_3d().distance_m, 15.0);
    // One `Undo` reverts all 5 coalesced orbit/dolly frames back to `default_cam`!
    let rev_before_undo = view.revision();
    let after_undo = run(
        &mut view,
        &[Undo {}],
        Vec2::ZERO,
        rev_before_undo,
        "studio",
        false,
    )
    .unwrap();
    assert_eq!(after_undo.camera_3d, default_cam);
    let after_redo = run(
        &mut view,
        &[Redo {}],
        Vec2::ZERO,
        after_undo.revision,
        "studio",
        false,
    )
    .unwrap();
    assert_eq!(after_redo.camera_3d.distance_m, 15.0);
}

#[test]
fn view_edits_never_dirty_the_map_or_consume_scene_history_numbers() {
    // Only this test in this integration binary touches the scene history.
    let registry = ComponentRegistry::new();
    let prefabs = PrefabRegistry::new();
    let mut doc = SceneDocument::new_template("View", 16);
    let mut scene = UndoStack::new();
    let paint = |tile| PaintTileCommand::single("Ground", IVec2::ZERO, tile, None);
    scene
        .execute(&mut doc, &registry, &prefabs, paint(1))
        .unwrap();
    scene.mark_saved();
    let id = scene.next_undo_id().unwrap();
    let bytes = serde_json::to_vec(&doc).unwrap();
    let baseline = UndoStack::<SceneDocument>::new().continuing().revision();
    let mut view = Viewport::default();
    for i in 0..8 {
        run(
            &mut view,
            if i % 2 == 0 {
                &[ISO, PANEL]
            } else {
                &[FLAT, OFF]
            },
            Vec2::ZERO,
            i,
            "agent",
            false,
        )
        .unwrap();
    }
    assert_eq!(scene.revision(), 1);
    assert_eq!(scene.undo_len(), 1);
    assert_eq!(scene.redo_len(), 0);
    assert!(!scene.is_dirty());
    assert_eq!(serde_json::to_vec(&doc).unwrap(), bytes);
    assert_eq!(
        UndoStack::<SceneDocument>::new().continuing().revision(),
        baseline + 1
    );
    scene
        .execute(&mut doc, &registry, &prefabs, paint(2))
        .unwrap();
    assert_eq!(scene.next_undo_id(), Some(id + 1));
}

#[test]
fn a_batch_commits_once_or_changes_nothing_and_a_new_edit_cuts_redo() {
    let mut view = Viewport::default();
    let c = Vec2::new(16_777_216., 0.25);
    let initial = view.status(c).unwrap();
    assert_eq!(
        run(&mut view, &[ISO, FLAT], c, 0, "studio", false).unwrap(),
        initial
    );
    for ops in [&[ISO; 17][..], &[Redo {}, ISO]] {
        assert_eq!(
            run(&mut view, ops, c, 0, "studio", false).unwrap_err().code,
            "invalid_view_batch"
        );
    }
    assert_eq!(
        run(&mut view, &[ISO], c, 0, &"x".repeat(257), false)
            .unwrap_err()
            .code,
        "invalid_view_actor"
    );
    assert_eq!(view.status(c).unwrap(), initial);
    assert_eq!(view.audit().len(), 0);
    let projected = run(&mut view, &[ISO, FLAT, ISO], c, 0, "studio", false).unwrap();
    assert_eq!(projected.revision, 1);
    assert_eq!(view.audit().len(), 1);
    assert_eq!(
        view.status(Vec2::splat(f32::MAX)).unwrap().center_world,
        Vec2::new(0., f32::MAX / 2.)
    );
    let undone = run(&mut view, &[Undo {}], c, 1, "studio", false).unwrap();
    assert_eq!(undone.center_world, c);
    assert!(undone.can_redo && !undone.can_undo);
    assert_eq!(
        run(&mut view, &[ISO, FLAT], c, 2, "agent", false).unwrap(),
        undone
    );
    let next = run(&mut view, &[ISO; 16], c, 2, &"a".repeat(256), false).unwrap();
    assert!(!next.can_redo);
    assert_eq!(
        run(&mut view, &[Redo {}], c, 3, "studio", false)
            .unwrap_err()
            .code,
        "view_history_empty"
    );
    assert_eq!(view.audit().map(|e| e.entry).collect::<Vec<_>>(), [1, 1, 3]);
}

#[test]
fn a_full_view_history_drops_its_oldest_entry_instead_of_refusing() {
    let mut view = Viewport::default();
    let c = Vec2::ZERO;
    for revision in 0..4096 {
        let ops = if revision % 2 == 0 { &[ISO] } else { &[FLAT] };
        run(&mut view, ops, c, revision, "studio", false).unwrap();
    }
    let before = view.status(c).unwrap();
    assert_eq!(before.revision, 4096);
    assert_eq!(before.projection, Orthogonal);
    assert_eq!(view.audit().len(), engine_scene::commands::LOG_LIMIT);
    // A no-op still consumes nothing, previewed or committed.
    for preview in [true, false] {
        assert_eq!(
            run(&mut view, &[FLAT], c, 4096, "studio", preview).unwrap(),
            before
        );
    }
    let preview = run(&mut view, &[ISO], c, 4096, "studio", true).unwrap();
    assert_eq!(view.status(c).unwrap(), before);
    let next = run(&mut view, &[ISO], c, 4096, "agent", false).unwrap();
    assert_eq!(
        next,
        ViewStatus {
            revision: 4097,
            ..preview
        }
    );
    assert!(next.can_undo && !next.can_redo);
    assert_eq!(view.audit().last().unwrap().entry, 4097);
    // Only the first edit was dropped: 4,096 undos end on the view it made.
    let mut revision = 4097;
    for _ in 0..4096 {
        run(&mut view, &[Undo {}], c, revision, "studio", false).unwrap();
        revision += 1;
    }
    let oldest = view.status(c).unwrap();
    assert_eq!(oldest.projection, Isometric2to1);
    assert!(!oldest.can_undo && oldest.can_redo);
    assert_eq!(
        run(&mut view, &[Undo {}], c, revision, "studio", false)
            .unwrap_err()
            .code,
        "view_history_empty"
    );
    for _ in 0..4096 {
        run(&mut view, &[Redo {}], c, revision, "studio", false).unwrap();
        revision += 1;
    }
    let back = view.status(c).unwrap();
    assert_eq!(back.projection, next.projection);
    assert!(back.can_undo && !back.can_redo);
}

#[test]
fn renderer_3d_controls_preview_validate_coalesce_reset_and_undo() {
    let schema = ComponentRegistry::renderer_3d_schema();
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    assert_eq!(schema["minProperties"], 1);
    let props = schema["properties"].as_object().unwrap();
    assert_eq!(props.len(), 35);
    assert_eq!(props["reset_defaults"]["const"], true);

    let mut view = Viewport::default();
    let reg = ComponentRegistry::new();
    let prefabs = PrefabRegistry::new();

    // 1. Empty patch returns `invalid_view_batch` (matching `SetCamera3d`), and structured
    //    `invalid_renderer_3d` refusals cover every numeric/enum/reset boundary.
    let empty_err = run(
        &mut view,
        &[SetRenderer3d {
            renderer: Renderer3dPatch::default(),
        }],
        Vec2::ZERO,
        0,
        "agent",
        false,
    )
    .unwrap_err();
    assert_eq!(empty_err.code, "invalid_view_batch");

    let bad_patches = [
        (
            Renderer3dPatch {
                reset_defaults: Some(false),
                ..Default::default()
            },
            "ops[0].renderer.reset_defaults",
        ),
        (
            Renderer3dPatch {
                scale_factor: Some(0.1),
                ..Default::default()
            },
            "ops[0].renderer.scale_factor",
        ),
        (
            Renderer3dPatch {
                scale_factor: Some(f64::NAN),
                ..Default::default()
            },
            "ops[0].renderer.scale_factor",
        ),
        (
            Renderer3dPatch {
                msaa_samples: Some(2),
                ..Default::default()
            },
            "ops[0].renderer.msaa_samples",
        ),
        (
            Renderer3dPatch {
                exposure: Some(0.0),
                ..Default::default()
            },
            "ops[0].renderer.exposure",
        ),
        (
            Renderer3dPatch {
                time_of_day_hours: Some(25.0),
                ..Default::default()
            },
            "ops[0].renderer.time_of_day_hours",
        ),
        (
            Renderer3dPatch {
                local_light_intensity: Some(-0.5),
                ..Default::default()
            },
            "ops[0].renderer.local_light_intensity",
        ),
        (
            Renderer3dPatch {
                shadow_cascades: Some(3),
                ..Default::default()
            },
            "ops[0].renderer.shadow_cascades",
        ),
        (
            Renderer3dPatch {
                shadow_resolution: Some(128),
                ..Default::default()
            },
            "ops[0].renderer.shadow_resolution",
        ),
        (
            Renderer3dPatch {
                shadow_max_distance_m: Some(0.5),
                ..Default::default()
            },
            "ops[0].renderer.shadow_max_distance_m",
        ),
        (
            Renderer3dPatch {
                sky_sun_disc_intensity: Some(80.0),
                ..Default::default()
            },
            "ops[0].renderer.sky_sun_disc_intensity",
        ),
        (
            Renderer3dPatch {
                sky_star_intensity: Some(-0.1),
                ..Default::default()
            },
            "ops[0].renderer.sky_star_intensity",
        ),
        (
            Renderer3dPatch {
                cloud_cover: Some(1.5),
                ..Default::default()
            },
            "ops[0].renderer.cloud_cover",
        ),
        (
            Renderer3dPatch {
                fog_density: Some(1.2),
                ..Default::default()
            },
            "ops[0].renderer.fog_density",
        ),
        (
            Renderer3dPatch {
                fog_max_extinction: Some(12.0),
                ..Default::default()
            },
            "ops[0].renderer.fog_max_extinction",
        ),
        (
            Renderer3dPatch {
                fog_height_falloff_per_m: Some(-0.1),
                ..Default::default()
            },
            "ops[0].renderer.fog_height_falloff_per_m",
        ),
        (
            Renderer3dPatch {
                fog_start_distance_m: Some(-1.0),
                ..Default::default()
            },
            "ops[0].renderer.fog_start_distance_m",
        ),
        (
            Renderer3dPatch {
                fog_max_opacity: Some(1.1),
                ..Default::default()
            },
            "ops[0].renderer.fog_max_opacity",
        ),
        (
            Renderer3dPatch {
                bloom_threshold: Some(-0.1),
                ..Default::default()
            },
            "ops[0].renderer.bloom_threshold",
        ),
        (
            Renderer3dPatch {
                bloom_intensity: Some(9.0),
                ..Default::default()
            },
            "ops[0].renderer.bloom_intensity",
        ),
        (
            Renderer3dPatch {
                grade_strength: Some(1.2),
                ..Default::default()
            },
            "ops[0].renderer.grade_strength",
        ),
        (
            Renderer3dPatch {
                vignette_opacity: Some(-0.05),
                ..Default::default()
            },
            "ops[0].renderer.vignette_opacity",
        ),
    ];
    for (patch, expected_path) in bad_patches {
        let err = run(
            &mut view,
            &[SetRenderer3d { renderer: patch }],
            Vec2::ZERO,
            0,
            "agent",
            false,
        )
        .unwrap_err();
        assert_eq!(err.code, "invalid_renderer_3d");
        assert_eq!(err.path, expected_path);
        assert!(!err.expected.is_empty());
        assert!(!err.hint.is_empty());
    }
    assert_eq!(view.renderer_3d(), Renderer3dState::default());

    // 2. Dry-run previews M7 settings without mutating live viewport state or revision.
    let rich_patch = Renderer3dPatch {
        resolution: Some(Renderer3dResolution::Native),
        scale_factor: Some(1.5),
        msaa_samples: Some(4),
        quality: Some(Renderer3dQuality::Medium),
        gl_quality_cap: Some(Renderer3dQuality::Low),
        tonemap: Some(Renderer3dTonemap::AcesFitted),
        shading: Some(Renderer3dShading::StylizedBanded),
        wireframe_overlay: Some(true),
        exposure: Some(1.35),
        time_of_day_hours: Some(18.25),
        local_lights: Some(false),
        local_light_intensity: Some(2.0),
        shadows: Some(true),
        shadow_cascades: Some(1),
        shadow_resolution: Some(512),
        shadow_max_distance_m: Some(24.0),
        shadow_pcf_3x3: Some(false),
        sky_dome: Some(true),
        sky_sun_disc_intensity: Some(4.5),
        sky_star_intensity: Some(1.5),
        cloud_cover: Some(0.6),
        height_fog: Some(true),
        fog_density: Some(0.75),
        fog_max_extinction: Some(0.08),
        fog_height_falloff_per_m: Some(0.25),
        fog_start_distance_m: Some(3.0),
        fog_max_opacity: Some(0.9),
        bloom: Some(true),
        bloom_threshold: Some(0.8),
        bloom_intensity: Some(0.55),
        grade: Some(true),
        grade_strength: Some(0.65),
        vignette: Some(true),
        vignette_opacity: Some(0.22),
        reset_defaults: None,
    };
    let preview = run(
        &mut view,
        &[SetRenderer3d {
            renderer: rich_patch.clone(),
        }],
        Vec2::ZERO,
        0,
        "agent",
        true,
    )
    .unwrap();
    assert_eq!(preview.revision, 0);
    assert_eq!(preview.renderer_3d.resolution, Renderer3dResolution::Native);
    assert_eq!(preview.renderer_3d.msaa_samples, 4);
    assert!(preview.renderer_3d.grade);
    assert_eq!(view.renderer_3d(), Renderer3dState::default());

    let committed = run(
        &mut view,
        &[SetRenderer3d {
            renderer: rich_patch,
        }],
        Vec2::ZERO,
        0,
        "agent",
        false,
    )
    .unwrap();
    assert_eq!(committed.revision, 1);
    assert_eq!(committed.renderer_3d, preview.renderer_3d);

    // 3. Continuous Studio slider scrubs coalesce by gesture ID into 1 undo entry!
    for (rev, scale, bloom_i) in [(1, 0.75, 0.6), (2, 1.0, 0.75), (3, 1.25, 0.9)] {
        let s = view
            .execute_with_camera(
                ViewRequest {
                    ops: &[SetRenderer3d {
                        renderer: Renderer3dPatch {
                            scale_factor: Some(scale),
                            bloom_intensity: Some(bloom_i),
                            ..Default::default()
                        },
                    }],
                    logical_center: Vec2::ZERO,
                    expected_revision: rev,
                    actor: "studio",
                    dry_run: false,
                },
                &reg,
                &prefabs,
                Camera3dHostContext {
                    gesture: Some(88),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(s.revision, rev + 1);
        assert_eq!(s.renderer_3d.scale_factor, scale);
        assert_eq!(s.renderer_3d.bloom_intensity, bloom_i);
    }
    let after_drag_undo = run(&mut view, &[Undo {}], Vec2::ZERO, 4, "studio", false).unwrap();
    assert_eq!(after_drag_undo.revision, 5);
    assert_eq!(after_drag_undo.renderer_3d, committed.renderer_3d);

    // 4. `reset_defaults: true` restores factory defaults and supports clean Undo / Redo.
    let reset = run(
        &mut view,
        &[SetRenderer3d {
            renderer: Renderer3dPatch {
                reset_defaults: Some(true),
                ..Default::default()
            },
        }],
        Vec2::ZERO,
        5,
        "agent",
        false,
    )
    .unwrap();
    assert_eq!(reset.revision, 6);
    assert_eq!(reset.renderer_3d, Renderer3dState::default());

    let undone_reset = run(&mut view, &[Undo {}], Vec2::ZERO, 6, "agent", false).unwrap();
    assert_eq!(undone_reset.renderer_3d, committed.renderer_3d);

    let redone_reset = run(&mut view, &[Redo {}], Vec2::ZERO, 7, "agent", false).unwrap();
    assert_eq!(redone_reset.renderer_3d, Renderer3dState::default());
}
