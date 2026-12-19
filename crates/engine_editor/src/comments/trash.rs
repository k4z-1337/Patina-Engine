//! The dock's pin Trash and pin history, clicked by accessible name: Move to Trash, the Trash
//! list's Restore, and Undo and Redo pin change, each one step of the history agents share.
use super::*;
use engine_debug::debug_pins::store::{find_project_pin, find_trashed_pin};
use std::path::Path;

/// Draws the dock headless and clicks controls by their accessible names.
pub(super) struct Dock {
    ctx: egui::Context,
    pub(super) dock: StudioComments,
    time: f64,
    /// Each drawn node's accessible name and value, its description (hover text) and where it
    /// is.
    pub(super) nodes: Vec<(String, String, egui::Rect)>,
}

impl Dock {
    pub(super) fn new(dock: StudioComments) -> Self {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        Self {
            ctx,
            dock,
            time: 0.0,
            nodes: Vec::new(),
        }
    }

    pub(super) fn frame(&mut self, studio: &mut StudioState, events: Vec<egui::Event>) {
        self.time += 0.1;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1200.0, 900.0),
            )),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let ctx = self.ctx.clone();
        let dock = &mut self.dock;
        let mut out = ctx.run_ui(input, |ui| dock.draw(ui, studio));
        out.textures_delta.clear();
        self.nodes = out
            .platform_output
            .accesskit_update
            .map(|u| {
                u.nodes
                    .iter()
                    .filter_map(|(_, n)| {
                        let b = n.bounds()?;
                        // AccessKit widens egui's f32 rectangles to f64; narrowing is exact.
                        #[allow(clippy::cast_possible_truncation)]
                        let rect = egui::Rect::from_min_max(
                            egui::pos2(b.x0 as f32, b.y0 as f32),
                            egui::pos2(b.x1 as f32, b.y1 as f32),
                        );
                        Some((
                            format!(
                                "{}{}",
                                n.label().unwrap_or_default(),
                                n.value().unwrap_or_default()
                            ),
                            n.description().unwrap_or_default().to_owned(),
                            rect,
                        ))
                    })
                    .collect()
            })
            .unwrap_or_default();
    }

    pub(super) fn node(&self, label: &str) -> &(String, String, egui::Rect) {
        self.nodes
            .iter()
            .find(|(l, ..)| l == label)
            .unwrap_or_else(|| panic!("no {label}: {:?}", self.nodes))
    }

    pub(super) fn shows(&self, label: &str) -> bool {
        self.nodes.iter().any(|(l, ..)| l == label)
    }

    pub(super) fn click(&mut self, studio: &mut StudioState, label: &str) {
        let pos = self.node(label).2.center();
        let press = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        self.frame(studio, vec![egui::Event::PointerMoved(pos), press(true)]);
        self.frame(studio, vec![press(false)]);
        self.frame(studio, Vec::new());
        // Away from every control, so no later frame reads a stale hover.
        self.frame(
            studio,
            vec![egui::Event::PointerMoved(egui::pos2(1190.0, 890.0))],
        );
    }
}

/// The person's pin of the paused Play moment, saved through the dock.
pub(super) fn pinned(data: &Path) -> (StudioState, StudioComments, String) {
    pinned_in(StudioState::new_with_sample(), data)
}

/// The person's pin of `studio`'s paused Play moment, saved through the dock.
pub(super) fn pinned_in(
    mut studio: StudioState,
    data: &Path,
) -> (StudioState, StudioComments, String) {
    studio.pin_store_root = Some(data.to_owned());
    studio.start_play().unwrap();
    studio.advance_play(0.05, Vec2::ZERO, false);
    let mut dock = StudioComments::default();
    dock.toggle(&mut studio);
    studio
        .set_camera_center(StudioComments::point(&studio).unwrap())
        .unwrap();
    dock.note = "Fence gap".into();
    let receipt = dock
        .save(&mut studio, &RgbaImage::solid(640, 360, [30, 80, 50, 255]))
        .unwrap();
    (studio, dock, receipt.pin.comment.comment_id)
}

#[test]
fn dock_buttons_trash_restore_undo_and_redo_a_pin() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, dock, id) = pinned(data.path());
    let project = studio.pin_project_root();
    let live = |studio: &StudioState| {
        let p = studio.pin_project_root();
        match (
            find_project_pin(data.path(), &p, &id).is_ok(),
            find_trashed_pin(data.path(), &p, &id).is_ok(),
        ) {
            (true, false) => "live",
            (false, true) => "trash",
            other => panic!("{id}: {other:?}"),
        }
    };
    let mut w = Dock::new(dock);
    w.frame(&mut studio, Vec::new());
    w.frame(&mut studio, Vec::new());
    let (_, hover, _) = w.node("Move to Trash");
    assert_eq!(
        hover,
        &format!(
            "Destructive: {}",
            engine_scene::tier::description("debug_pin.trash").unwrap()
        )
    );
    assert!(hover.starts_with("Destructive: Moves a local DBG-* debug pin"));
    let (_, hover, _) = w.node("Undo pin change");
    assert_eq!(hover, &format!("Undo studio's pin of {id} (step 1)"));
    assert!(!w.shows("Trash (1)"), "{:?}", w.nodes);

    w.click(&mut studio, "Move to Trash");
    assert_eq!(live(&studio), "trash");
    assert_eq!(w.dock.listed(), Vec::<String>::new());
    assert_eq!(w.dock.listed_trash(), std::slice::from_ref(&id));
    assert_eq!(studio.last_error_banner, None);
    let (_, hover, _) = w.node("Undo pin change");
    assert_eq!(
        hover,
        &format!("Undo studio's Move to Trash of {id} (step 2)")
    );

    w.click(&mut studio, "Trash (1)");
    assert!(w.shows(&id), "{:?}", w.nodes);
    w.click(&mut studio, "Restore");
    assert_eq!(live(&studio), "live");
    assert_eq!(w.dock.listed(), std::slice::from_ref(&id));
    assert!(!w.shows("Trash (1)"));

    w.click(&mut studio, "Undo pin change");
    assert_eq!(live(&studio), "trash", "the restore undid");
    let (_, hover, _) = w.node("Redo pin change");
    assert_eq!(hover, &format!("Redo studio's Restore of {id} (step 3)"));
    w.click(&mut studio, "Redo pin change");
    assert_eq!(live(&studio), "live", "the restore redid");
    assert_eq!(studio.pins_revision(), 5);
    let lines: Vec<_> = studio
        .console
        .iter()
        .map(|e| e.text.as_str())
        .filter(|t| t.contains(&id))
        .collect();
    assert_eq!(
        lines[1..],
        [
            format!("studio moved {id} to Trash"),
            format!("studio restored {id} from Trash"),
            format!("studio undid restored {id} from Trash"),
            format!("studio redid restored {id} from Trash"),
        ],
        "{lines:?}"
    );
    // Nothing is ever deleted: the session holds the pin under its own ID.
    assert!(find_project_pin(data.path(), &project, &id).is_ok());
}

/// A refused dock change says why in the banner and moves nothing.
#[test]
fn a_refused_dock_change_names_its_reason_and_moves_nothing() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, dock, id) = pinned(data.path());
    let mut w = Dock::new(dock);
    w.frame(&mut studio, Vec::new());
    // Another program moves the pin to Trash behind the dock's back.
    let pin = find_project_pin(data.path(), &studio.pin_project_root(), &id).unwrap();
    let trash = pin.session_dir.join("comments-trash");
    std::fs::create_dir_all(&trash).unwrap();
    std::fs::rename(&pin.comment_dir, trash.join(&id)).unwrap();
    w.click(&mut studio, "Move to Trash");
    let banner = studio.last_error_banner.clone().unwrap();
    assert!(banner.contains("is in Trash"), "{banner}");
    assert_eq!(studio.pins_revision(), 1);
    w.click(&mut studio, "Undo pin change");
    let banner = studio.last_error_banner.clone().unwrap();
    assert!(banner.contains("changed outside this history"), "{banner}");
    assert_eq!(studio.pins_revision(), 1, "the step stays");
    assert!(studio.pin_history.next_undo().is_some());
}

/// The dock's Undo and Redo pin change take the person's own newest step, as Ctrl+Z does on
/// the map (ADR-0014 (g)), so an agent's change is never taken back without asking. Pin history
/// lists every step, an agent's too, each with its own Undo or Redo, so a step stuck behind a
/// pin changed elsewhere never hides the older ones: whatever an agent can name by `entry`,
/// the person can click.
#[test]
fn dock_undo_takes_the_persons_own_step_and_pin_history_reaches_any_step() {
    let data = tempfile::tempdir().unwrap();
    let (mut studio, mut dock, first) = pinned(data.path());
    dock.note = "Second gap".into();
    let second = dock
        .save(&mut studio, &RgbaImage::solid(640, 360, [30, 80, 50, 255]))
        .unwrap()
        .pin
        .comment
        .comment_id;
    let place = |studio: &StudioState, id: &str| {
        let p = studio.pin_project_root();
        match (
            find_project_pin(data.path(), &p, id).is_ok(),
            find_trashed_pin(data.path(), &p, id).is_ok(),
        ) {
            (true, false) => "live",
            (false, true) => "trash",
            other => panic!("{id}: {other:?}"),
        }
    };
    // An agent's step, made through the history the person's dock shares (entry 3).
    studio.trash_pin(&first, "stdio:artist", false).unwrap();
    let mut w = Dock::new(dock);
    w.frame(&mut studio, Vec::new());
    w.frame(&mut studio, Vec::new());
    let (_, hover, _) = w.node("Undo pin change");
    assert_eq!(hover, &format!("Undo studio's pin of {second} (step 2)"));

    // The person's Undo takes back the person's own newest step, not the agent's trash.
    w.click(&mut studio, "Undo pin change");
    assert_eq!(studio.last_error_banner, None);
    assert_eq!(
        (place(&studio, &first), place(&studio, &second)),
        ("trash", "trash")
    );
    let (_, hover, _) = w.node("Redo pin change");
    assert_eq!(hover, &format!("Redo studio's pin of {second} (step 2)"));
    w.click(&mut studio, "Redo pin change");
    assert_eq!(place(&studio, &second), "live");

    // The person's newest step is stuck behind a hand edit of its pin...
    let dir = find_project_pin(data.path(), &studio.pin_project_root(), &second)
        .unwrap()
        .comment_dir;
    let mut changed = std::fs::read(dir.join("comment.json")).unwrap();
    changed.extend_from_slice(b"\n");
    std::fs::write(dir.join("comment.json"), &changed).unwrap();
    w.click(&mut studio, "Undo pin change");
    let banner = studio.last_error_banner.take().unwrap();
    assert!(banner.contains("changed outside this history"), "{banner}");

    // ...and Pin history still reaches every other step, the agent's and the person's older one.
    w.click(&mut studio, "Pin history");
    let (_, hover, _) = w.node("Undo step 3");
    assert_eq!(
        hover,
        &format!("Undo stdio:artist's Move to Trash of {first} (step 3)")
    );
    assert!(
        w.shows("Undo step 2") && w.shows("Undo step 1"),
        "{:?}",
        w.nodes
    );
    w.click(&mut studio, "Undo step 3");
    assert_eq!(studio.last_error_banner, None);
    assert_eq!(place(&studio, &first), "live");
    w.click(&mut studio, "Undo step 1");
    assert_eq!(studio.last_error_banner, None);
    assert_eq!(place(&studio, &first), "trash");
    assert!(
        w.shows("Redo step 1") && w.shows("Redo step 3"),
        "{:?}",
        w.nodes
    );
    w.click(&mut studio, "Redo step 1");
    assert_eq!(place(&studio, &first), "live");
    // A step whose pin needs an undone one first is refused with its reason, as over MCP.
    w.click(&mut studio, "Undo step 1");
    w.click(&mut studio, "Redo step 3");
    let banner = studio.last_error_banner.take().unwrap();
    assert!(banner.contains("cannot be redone"), "{banner}");
    assert_eq!(place(&studio, &first), "trash");
    let lines: Vec<_> = studio
        .console
        .iter()
        .map(|e| e.text.as_str())
        .filter(|t| t.starts_with("studio undid") || t.starts_with("studio redid"))
        .collect();
    assert_eq!(
        lines,
        [
            format!("studio undid pinned {second} at tick 1"),
            format!("studio redid pinned {second} at tick 1"),
            format!("studio undid moved {first} to Trash"),
            format!("studio undid pinned {first} at tick 1"),
            format!("studio redid pinned {first} at tick 1"),
            format!("studio undid pinned {first} at tick 1"),
        ],
        "{lines:?}"
    );
}
