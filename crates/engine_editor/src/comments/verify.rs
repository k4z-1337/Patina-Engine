//! The dock's Verify replay, clicked by accessible name. It replays on its own thread, so the
//! dock keeps drawing while it runs; Cancel, another project's pins or the dock being dropped
//! stop it.
use super::trash::{self, Dock, pinned};
use super::*;
use engine_debug::debug_pins::store::find_project_pin;
use std::time::Instant;

/// Hold the dock's next Verify replay on its thread until the returned sender sends or drops.
fn hold(w: &mut Dock) -> mpsc::Sender<()> {
    let (tx, rx) = mpsc::channel();
    w.dock.hold_verify = Some(rx);
    tx
}

/// Draw until the running Verify replay reports, for at most 60 s.
fn settle(w: &mut Dock, studio: &mut StudioState) {
    let start = Instant::now();
    while w.dock.verify.is_some() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "Verify replay never reported"
        );
        std::thread::sleep(Duration::from_millis(5));
        w.frame(studio, Vec::new());
    }
}

#[test]
fn dock_verify_replay_runs_off_the_ui_thread_and_can_be_cancelled() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, dock, id) = pinned(data.path());
    let pin = find_project_pin(data.path(), &studio.pin_project_root(), &id).unwrap();
    assert!(pin.has_replay());
    let expected =
        studio_replay::verify_studio_pin_with_options(&pin.comment_dir, None, None, false);
    assert!(expected.is_ok(), "{expected:?}");
    let mut w = Dock::new(dock);
    w.frame(&mut studio, Vec::new());
    w.frame(&mut studio, Vec::new());
    assert!(!w.shows("Cancel"), "{:?}", w.nodes);

    // Held on its own thread, the verify leaves the dock drawing, with Cancel offered.
    let gate = hold(&mut w);
    w.click(&mut studio, "Verify replay");
    assert!(w.shows("Cancel"), "{:?}", w.nodes);
    assert!(
        w.shows(&format!("Verifying replay of {id}…")),
        "{:?}",
        w.nodes
    );
    assert_eq!(w.dock.verified(), None);
    // One at a time.
    let again = w.dock.start_verify(&studio, &pin).unwrap_err();
    assert!(again.contains("still running"), "{again}");
    gate.send(()).unwrap();
    settle(&mut w, &mut studio);
    assert_eq!(w.dock.verified(), Some(&(id.clone(), expected.clone())));
    let line = verify_line(&id, &expected).1;
    assert!(line.starts_with(&format!("verified {id}: ")), "{line}");
    assert!(w.shows(&line), "{:?}", w.nodes);
    assert!(
        studio
            .console
            .iter()
            .any(|e| e.text == format!("studio {line}")),
        "{line}"
    );
    assert!(!w.shows("Cancel"));

    // Cancel: the replay stops with Replay cancelled.
    let gate = hold(&mut w);
    w.click(&mut studio, "Verify replay");
    w.click(&mut studio, "Cancel");
    assert!(
        w.shows(&format!("Cancelling Verify replay of {id}…")),
        "{:?}",
        w.nodes
    );
    gate.send(()).unwrap();
    settle(&mut w, &mut studio);
    assert_eq!(
        w.dock.verified(),
        Some(&(id.clone(), Err(REPLAY_CANCELLED.to_owned())))
    );
    assert!(w.shows(&format!("cancelled Verify replay of {id}")));

    // Another project's pins cancel a running verify, and so does the dock closing.
    let gate = hold(&mut w);
    w.click(&mut studio, "Verify replay");
    let token = w.dock.verify.as_ref().unwrap().cancel.clone();
    let other = tempfile::tempdir().unwrap();
    let project = studio.files.project_root.replace(other.path().to_owned());
    w.frame(&mut studio, Vec::new());
    assert!(token.is_cancelled());
    assert!(w.dock.verify.is_none() && w.dock.verified().is_none());
    drop(gate);
    studio.files.project_root = project;
    w.frame(&mut studio, Vec::new());
    let gate = hold(&mut w);
    w.click(&mut studio, "Verify replay");
    let token = w.dock.verify.as_ref().unwrap().cancel.clone();
    assert!(!token.is_cancelled());
    drop(w);
    assert!(token.is_cancelled());
    drop(gate);
}

/// Studio's frames as the window draws them, the dock among them only when its tab shows.
fn studio_frames(
    ctx: &egui::Context,
    studio: &mut StudioState,
    ui: &mut crate::ui::StudioUiInteraction,
    frames: u32,
) {
    for _ in 0..frames {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280., 800.),
            )),
            ..Default::default()
        };
        let texture = egui::TextureId::default();
        let mut out = ctx.run_ui(input, |root| {
            crate::ui::draw_studio_ui(root, studio, ui, texture, texture, 0.05);
        });
        out.textures_delta.clear();
    }
}

/// A Verify replay reports and stops whichever drawer tab shows: Studio's frame polls the dock's
/// job, so its outcome reaches the console while the person watches Console, and opening another
/// project cancels it without the dock being drawn.
#[test]
fn a_verify_reports_and_stops_while_another_drawer_tab_shows() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, dock, id) = pinned(data.path());
    let mut w = Dock::new(dock);
    w.frame(&mut studio, Vec::new());
    let gate = hold(&mut w);
    w.click(&mut studio, "Verify replay");
    assert!(w.dock.verify.is_some());

    // The person moves the drawer to Console; the dock is no longer drawn.
    studio.bottom_tab = crate::state::BottomTab::Console;
    let mut ui = crate::ui::StudioUiInteraction::new();
    ui.comments = std::mem::take(&mut w.dock);
    let ctx = egui::Context::default();
    gate.send(()).unwrap();
    let start = Instant::now();
    while ui.comments.verify.is_some() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "Verify replay never reported with Console shown"
        );
        std::thread::sleep(Duration::from_millis(5));
        studio_frames(&ctx, &mut studio, &mut ui, 1);
    }
    let line = format!("studio verified {id}: ");
    assert!(
        studio.console.iter().any(|e| e.text.starts_with(&line)),
        "{line}"
    );
    assert!(ui.comments.verified().unwrap().1.is_ok());

    // Another project, opened while Console shows, cancels a running verify.
    w.dock = std::mem::take(&mut ui.comments);
    let gate = hold(&mut w);
    // Drawn again first: the outcome line moved the rows since the dock was last drawn.
    w.frame(&mut studio, Vec::new());
    w.click(&mut studio, "Verify replay");
    let token = w.dock.verify.as_ref().unwrap().cancel.clone();
    ui.comments = std::mem::take(&mut w.dock);
    let other = tempfile::tempdir().unwrap();
    studio.files.project_root = Some(other.path().to_owned());
    studio_frames(&ctx, &mut studio, &mut ui, 1);
    assert!(token.is_cancelled());
    assert!(ui.comments.verify.is_none());
    drop(gate);
}

/// With no project open, a pin of a map opened on its own replays against that map, as
/// `patina-studio --verify-replay <pin> --scene <map>` does, not against the built-in sample.
#[test]
fn dock_verify_replay_replays_a_loose_maps_pin_against_that_map() {
    let data = tempfile::tempdir().unwrap();
    let maps = tempfile::tempdir().unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.doc.name = "Loose meadow".into();
    let map = maps.path().join("loose.scene.json");
    studio.doc.save_to_path(&map).unwrap();
    let mut studio = StudioState::new_with_sample();
    studio.open_scene_from(&map).unwrap();
    assert_eq!(studio.files.project_root, None);
    assert_eq!(studio.doc.name, "Loose meadow");
    let (mut studio, dock, id) = trash::pinned_in(studio, data.path());
    let pin = find_project_pin(data.path(), &studio.pin_project_root(), &id).unwrap();
    assert!(pin.has_replay());
    let mut w = Dock::new(dock);
    w.frame(&mut studio, Vec::new());
    w.click(&mut studio, "Verify replay");
    settle(&mut w, &mut studio);
    let (verified, out) = w.dock.verified().unwrap();
    assert_eq!(verified, &id);
    assert!(out.is_ok(), "{out:?}");
}
