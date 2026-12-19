//! The dock's Verify replay, clicked by accessible name. It replays on its own thread, so the
//! dock keeps drawing while it runs; Cancel, another project's pins or the dock being dropped
//! stop it.
use super::trash::{Dock, pinned};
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
