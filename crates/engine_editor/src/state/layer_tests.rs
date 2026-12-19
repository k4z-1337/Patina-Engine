//! Studio's layer eyes and locks: view state of each map, changed only through its view
//! history, checked by the same functions as the shared MCP door, and enforced on every tile
//! edit Studio makes.
use super::*;
use engine_scene::viewport::{
    LayerSet, ViewError, ViewStatus, ViewportOp, layers::layer_index, studio::StudioPatch,
};

fn index(studio: &StudioState, name: &str) -> u32 {
    layer_index(&studio.doc, name).expect("the map has this layer")
}

fn set(indices: &[u32]) -> LayerSet {
    indices.iter().fold(LayerSet::default(), |set, &i| {
        set.with(i, true).expect("an index below the cap")
    })
}

/// `(hidden_layers, locked_layers)` as the view reads them.
fn flags(studio: &StudioState) -> (LayerSet, LayerSet) {
    let controls = studio.view_status().unwrap().studio_controls.unwrap();
    (controls.hidden_layers, controls.locked_layers)
}

fn apply(
    studio: &mut StudioState,
    controls: StudioPatch,
    dry_run: bool,
) -> Result<ViewStatus, ViewError> {
    studio.apply_viewport(
        &[ViewportOp::Studio { controls }],
        studio.view_revision(),
        dry_run,
    )
}

fn lock(studio: &mut StudioState, indices: &[u32]) {
    apply(
        studio,
        StudioPatch {
            locked_layers: Some(set(indices)),
            ..Default::default()
        },
        false,
    )
    .unwrap();
}

// Only the desktop adopt and discard test hides a layer.
#[cfg(not(target_family = "wasm"))]
fn hide(studio: &mut StudioState, indices: &[u32]) {
    apply(
        studio,
        StudioPatch {
            hidden_layers: Some(set(indices)),
            ..Default::default()
        },
        false,
    )
    .unwrap();
}

fn view_undo(studio: &mut StudioState) {
    studio
        .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
        .unwrap();
}

/// A Studio tile edit, by what a person does.
type Edit = fn(&mut StudioState) -> Result<(), SceneSdkError>;

fn audit_len(studio: &StudioState) -> usize {
    studio.view.history().audit().len()
}

/// An index past the map's layers and a bit on the Collision layer's eye are refused, in a
/// preview and a commit alike, before any revision or audit entry.
#[test]
fn layer_controls_refuse_unknown_indices_and_the_collision_eye_in_preview_and_commit() {
    let mut studio = StudioState::new_with_sample();
    let count = u32::try_from(studio.doc.tile_layers.len()).unwrap();
    let collision = index(&studio, "Collision");
    let before = studio.view_status().unwrap();
    let audit = audit_len(&studio);
    for dry_run in [true, false] {
        for (patch, code) in [
            (
                StudioPatch {
                    hidden_layers: Some(set(&[count])),
                    ..Default::default()
                },
                "unknown_view_layer",
            ),
            (
                StudioPatch {
                    locked_layers: Some(set(&[0, count])),
                    ..Default::default()
                },
                "unknown_view_layer",
            ),
            (
                StudioPatch {
                    hidden_layers: Some(set(&[collision])),
                    ..Default::default()
                },
                "collision_layer_eye",
            ),
        ] {
            let error = apply(&mut studio, patch, dry_run).unwrap_err();
            assert_eq!(error.code, code, "dry_run {dry_run}: {error}");
            assert_eq!(studio.view_status().unwrap(), before);
            assert_eq!(audit_len(&studio), audit);
        }
    }
    // The Collision layer itself can be locked: only its eye is `collision`.
    lock(&mut studio, &[collision]);
    assert_eq!(flags(&studio), (LayerSet::default(), set(&[collision])));
}

/// A lock refuses every Studio tile edit on its layer with the typed error and leaves the map
/// and its history alone. Undo of an earlier paint there still works, and the view's own Undo
/// lifts the lock.
#[test]
fn a_studio_lock_refuses_tile_edits_but_never_undo() {
    let mut studio = StudioState::new_with_sample();
    let ground = index(&studio, "Ground");
    studio.active_layer = "Ground".into();
    studio.selected_tile_id = 7;
    studio
        .paint_specific_tile_at("Ground", IVec2::new(-30, -30), 5, None)
        .unwrap();
    let painted = studio.doc.clone();
    let entries = studio.undo.undo_len();
    lock(&mut studio, &[ground]);
    let refusals: [(&str, Edit); 4] = [
        ("brush", |s| s.paint_tile_at(IVec2::ZERO, None)),
        ("wide brush", |s| {
            s.brush_footprint = 2;
            let result = s.paint_tile_at(IVec2::ZERO, None);
            s.brush_footprint = 1;
            result
        }),
        ("fill", |s| s.flood_fill_at(IVec2::new(40, 40)).map(drop)),
        ("tileset", |s| s.set_layer_tileset("tiles/other.png")),
    ];
    for (what, edit) in refusals {
        let error = edit(&mut studio).unwrap_err();
        assert!(
            matches!(&error, SceneSdkError::LayerLocked { layer, index } if layer == "Ground" && *index == ground),
            "{what}: {error:?}"
        );
        assert_eq!(
            error.to_string(),
            "Layer 'Ground' is locked — unlock it in the Layers panel before painting."
        );
        assert_eq!(
            studio.last_error_banner.as_deref(),
            Some(error.to_string().as_str())
        );
        assert_eq!(studio.doc, painted, "{what}");
        assert_eq!(studio.undo.undo_len(), entries, "{what}");
    }
    // Decor is not locked.
    studio
        .paint_specific_tile_at("Decor", IVec2::new(-30, -30), 2, None)
        .unwrap();
    studio.undo().unwrap();
    // Undo is never refused, even of an edit on the locked layer.
    studio.undo().unwrap();
    assert_eq!(
        studio
            .doc
            .layer("Ground")
            .unwrap()
            .get_tile(IVec2::new(-30, -30)),
        0
    );
    studio.redo().unwrap();
    assert_eq!(studio.doc, painted);
    view_undo(&mut studio);
    assert_eq!(flags(&studio), (LayerSet::default(), LayerSet::default()));
    studio.paint_tile_at(IVec2::ZERO, None).unwrap();
}

/// A terrain source paints its display layer too, so a lock on the display refuses it.
#[test]
fn studio_terrain_brush_refuses_a_locked_display_layer() {
    let mut studio = StudioState::new_with_sample();
    // The sample's Collision cells are not terrain IDs; start the source empty.
    studio.doc.layer_mut("Collision").unwrap().chunks.clear();
    let set_json: Value =
        serde_json::from_str(include_str!("../../../../testdata/terrain/yard.json")).unwrap();
    studio.doc.properties.insert(
        "autotiles".into(),
        json!({"Collision":{"display":"Ground","seed":"18446744073709551615","set":set_json}}),
    );
    engine_scene::terrain::rebuild_displays(&mut studio.doc).unwrap();
    let (ground, collision) = (index(&studio, "Ground"), index(&studio, "Collision"));
    let before = studio.doc.clone();
    let entries = studio.undo.undo_len();
    for locked in [ground, collision] {
        lock(&mut studio, &[locked]);
        let error = studio
            .paint_specific_tile_at("Collision", IVec2::new(3, 0), 1, None)
            .unwrap_err();
        assert!(
            matches!(&error, SceneSdkError::LayerLocked { index, .. } if *index == locked),
            "{error:?}"
        );
        assert_eq!(studio.doc, before);
        assert_eq!(studio.undo.undo_len(), entries);
    }
    // The wider brushes and the Fill tool paint a terrain source through the terrain brush
    // as well, so the display's lock refuses them too.
    studio.active_layer = "Collision".into();
    studio.selected_tile_id = 1;
    lock(&mut studio, &[ground]);
    let wide: [(&str, Edit); 2] = [
        ("wide brush", |s| {
            s.brush_footprint = 2;
            let result = s.paint_tile_at(IVec2::new(3, 0), None);
            s.brush_footprint = 1;
            result
        }),
        ("fill", |s| s.flood_fill_at(IVec2::new(3, 0)).map(drop)),
    ];
    for (what, edit) in wide {
        let error = edit(&mut studio).unwrap_err();
        assert!(
            matches!(&error, SceneSdkError::LayerLocked { layer, index } if layer == "Ground" && *index == ground),
            "{what}: {error:?}"
        );
        assert_eq!(studio.doc, before, "{what}");
        assert_eq!(studio.undo.undo_len(), entries, "{what}");
    }
    lock(&mut studio, &[]);
    studio
        .paint_specific_tile_at("Collision", IVec2::new(3, 0), 1, None)
        .unwrap();
    assert_eq!(studio.undo.undo_len(), entries + 1);
}

/// Adopting a whole replaced map (recovery, its undo or redo, an agent's cascade) or
/// discarding to the saved copy keeps eyes, locks and view undo when the layer list is the
/// same. A different list restarts them, and the view revision only moves forward.
#[cfg(not(target_family = "wasm"))]
#[test]
fn adopt_and_discard_keep_layer_state_for_the_same_layer_list_and_restart_it_for_a_different_one() {
    let project = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio
        .bootstrap_and_open_sample_project(project.path())
        .unwrap();
    let (ground, decor) = (index(&studio, "Ground"), index(&studio, "Decor"));
    lock(&mut studio, &[ground]);
    hide(&mut studio, &[decor]);
    let kept = (set(&[decor]), set(&[ground]));

    studio.adopt_replaced_map();
    assert_eq!(flags(&studio), kept);
    assert!(studio.view_status().unwrap().can_undo);

    studio
        .paint_specific_tile_at("Decor", IVec2::new(-30, -30), 2, None)
        .unwrap();
    studio.discard_map_document().unwrap();
    assert!(!studio.undo.is_dirty());
    assert_eq!(flags(&studio), kept);
    assert!(studio.view_status().unwrap().can_undo);

    // A replacement with another layer list: the old indices would name other layers.
    let old = studio.view_revision();
    studio
        .doc
        .tile_layers
        .insert(0, engine_scene::TileLayerDoc::new("Under", 0.0));
    studio.adopt_replaced_map();
    assert_eq!(flags(&studio), (LayerSet::default(), LayerSet::default()));
    let status = studio.view_status().unwrap();
    assert!(!status.can_undo && !status.can_redo);
    assert!(studio.view_revision() > old);
    let stale = studio
        .apply_viewport(&[ViewportOp::Undo {}], old, false)
        .unwrap_err();
    assert_eq!(stale.code, "view_revision_conflict");
    assert!(
        studio
            .console
            .iter()
            .any(|e| e.text.contains("view history restarted")),
        "the restart is logged"
    );
    // The new list's indices work.
    let ground = index(&studio, "Ground");
    assert_eq!(ground, 1);
    lock(&mut studio, &[ground]);
    assert_eq!(flags(&studio).1, set(&[1]));
}
