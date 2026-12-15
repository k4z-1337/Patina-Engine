//! The scene's game menu (the scene property `accessible_menu`) as the exported game's pause
//! menu, through the shared host Studio's Play drives too (`engine_ui`'s `PauseMenu`).
//!
//! Esc or a gamepad's Start opens it over the paused game: while it is open the game holds its
//! pause (`engine_platform::hold_game_pause`), so no fixed step and no script tick runs.
//! Scripts see the kept answers when play resumes. Esc, a gamepad's B (East) or Back returns
//! to the previous page or closes the menu on its starting page. Arrows or the pad move
//! focus, and Enter or A presses.
use engine::{
    core::GamePause,
    input::{ActionMap, GamepadButtonKind, InputBinding, InputState, KeyCode},
    platform::hold_game_pause,
    prelude::*,
    ui::{
        UiEvent, UiTheme, UiTree,
        accessibility::{
            menu::MenuDef,
            pause::{MenuChange, PauseMenu},
        },
    },
};

/// The open or closed menu, and the UI events it has read.
pub(crate) struct GameMenu {
    menu: PauseMenu,
    events: EventReader<UiEvent>,
    /// `pause` (Esc, Start) and `back` (a gamepad's B or Back).
    keys: ActionMap,
}

/// Whether the game is paused under its menu, when gameplay input must wait.
pub(crate) fn is_open(res: &Resources) -> bool {
    GamePause::is_active(res)
}

/// Sets up the menu `property` (the scene's `accessible_menu`, if it has one) describes, drawn
/// with `font` in the scene's colors. A menu that does not read is reported and left out.
pub(crate) fn install(res: &mut Resources, property: Option<&serde_json::Value>, font: &str) {
    let Some(property) = property else {
        return;
    };
    let menu = serde_json::from_value::<MenuDef>(property.clone())
        .map_err(|e| e.to_string())
        .and_then(PauseMenu::new);
    let menu = match menu {
        Ok(menu) => menu,
        Err(e) => {
            eprintln!("The scene's game menu is left out: {e}");
            return;
        }
    };
    if let Some(theme) = res.get_mut::<UiTheme>() {
        menu.session().apply_palette(theme);
        theme
            .text_styles
            .entry("access_text".into())
            .or_default()
            .font = font.into();
    }
    let mut keys = ActionMap::new();
    keys.bind_all(
        "pause",
        [
            InputBinding::key(KeyCode::Escape),
            InputBinding::Gamepad(GamepadButtonKind::Start),
        ],
    );
    keys.bind_all(
        "back",
        [
            InputBinding::Gamepad(GamepadButtonKind::East),
            InputBinding::Gamepad(GamepadButtonKind::Select),
        ],
    );
    res.insert(GameMenu {
        menu,
        events: EventReader::default(),
        keys,
    });
}

/// `PreUpdate`, after input: the pause key opens the menu or is Back in it, and Back keys step
/// back. Holds the game's pause while the menu is open, before this frame's fixed steps.
pub(crate) fn keys(_: &mut World, res: &mut Resources) {
    let Some(mut game) = res.remove::<GameMenu>() else {
        return;
    };
    let (pause, back) = res.get::<InputState>().map_or((false, false), |i| {
        (
            i.action_just_pressed(&game.keys, "pause"),
            i.action_just_pressed(&game.keys, "back"),
        )
    });
    #[cfg(not(target_family = "wasm"))]
    let pause = pause || smoke_key(res, &game);
    if let Some(mut tree) = res.remove::<UiTree>() {
        let change = if pause {
            game.menu.pause_key(&mut tree)
        } else if back {
            game.menu.back(&mut tree)
        } else {
            None
        };
        res.insert(tree);
        if change == Some(MenuChange::Closed)
            && let Some(scripts) = res.get_mut::<super::Scripts>()
        {
            scripts
                .play
                .set_menu_answers(game.menu.session().answers().clone());
        }
        report(res, &game.menu, change);
    }
    if game.menu.is_open() != is_open(res) {
        hold_game_pause(res, game.menu.is_open());
    }
    res.insert(game);
}

/// `Update`, after the UI: a pressed button leads to its page.
pub(crate) fn pages(_: &mut World, res: &mut Resources) {
    let Some(mut game) = res.remove::<GameMenu>() else {
        return;
    };
    let events: Vec<UiEvent> = res
        .events::<UiEvent>()
        .map(|e| game.events.read(e).cloned().collect())
        .unwrap_or_default();
    if let Some(mut tree) = res.remove::<UiTree>() {
        for event in &events {
            let change = game.menu.handle(&mut tree, event);
            report(res, &game.menu, change);
        }
        res.insert(tree);
    }
    res.insert(game);
}

/// One `PATINA_MENU` line for each change, with the page and the fixed tick the game stands
/// at, and one `PATINA_MENU_CUE_NOT_PLAYED` line for each caption cue of a page shown: a scene
/// cannot name the sound a menu cue is yet.
fn report(res: &Resources, menu: &PauseMenu, change: Option<MenuChange>) {
    let Some(change) = change else {
        return;
    };
    let tick = res.get::<Time>().map_or(0, Time::fixed_tick_count);
    say(&format!(
        "PATINA_MENU {} page={} fixed_tick={tick}",
        change.as_str(),
        menu.page()
    ));
    for cue in menu.cues() {
        say(&format!(
            "PATINA_MENU_CUE_NOT_PLAYED cue={cue} page={}: scenes cannot name menu sounds yet",
            menu.page()
        ));
    }
}

/// A report line: standard output natively, the browser console on the web.
fn say(line: &str) {
    #[cfg(not(target_family = "wasm"))]
    println!("{line}");
    #[cfg(target_family = "wasm")]
    engine::log::info!("{line}");
}

/// The smoke run's menu (`--smoke-menu`): opened once the game has run 10 fixed ticks, held for
/// 30 frames, then closed.
#[cfg(not(target_family = "wasm"))]
pub(crate) struct SmokeMenu {
    pub(crate) frames_open: u32,
}

#[cfg(not(target_family = "wasm"))]
fn smoke_key(res: &mut Resources, game: &GameMenu) -> bool {
    let tick = res.get::<Time>().map_or(0, Time::fixed_tick_count);
    let Some(smoke) = res.get_mut::<SmokeMenu>() else {
        return false;
    };
    if !game.menu.is_open() {
        return tick >= 10 && smoke.frames_open == 0;
    }
    smoke.frames_open += 1;
    if smoke.frames_open >= 30 {
        res.remove::<SmokeMenu>();
        return true;
    }
    false
}

#[test]
fn menu_answer_pair_in_exported_player() {
    use super::{SceneCamera, ScenePlay, Scripts, scene_play};
    use engine::{input::ActiveInputDevice, ui::accessibility::Input};

    let mut world = World::new();
    let mut res = Resources::new();
    let def =
        serde_json::from_str(include_str!("../../../../testdata/accessibility/menu.json")).unwrap();
    install(&mut res, Some(&def), "patina-ui");
    res.insert(UiTree::new());
    let source = include_str!("../../../../testdata/accessibility/menu_answers.pscript");
    let reader = scene_play::Attachment {
        entity: 2,
        asset: "reader.pscript".into(),
        params: Default::default(),
    };
    let sources = [(reader.asset.clone(), source.to_owned())].into();
    res.insert(Scripts {
        play: ScenePlay::start(&sources, &[reader], 1).unwrap(),
        tweens: Default::default(),
        registry: Default::default(),
        map: Default::default(),
        pending_ns: 0,
        scripted: Vec::new(),
        player: world.spawn(()),
        tile_size: 16.,
        camera: SceneCamera::with_profile(Ok(Default::default()), 1),
    });
    let read = |res: &mut Resources| {
        let play = &mut res.get_mut::<Scripts>().unwrap().play;
        play.interact(2);
        play.step().dialogue.remove(0).text
    };
    let mut escape = |res: &mut Resources| {
        let mut input = InputState::default();
        input.set_binding_state(
            InputBinding::key(KeyCode::Escape),
            true,
            ActiveInputDevice::KeyboardMouse,
        );
        res.insert(input);
        keys(&mut world, res);
    };
    assert_eq!(read(&mut res), "absent");
    for (input, expected) in [
        (None, "Ari"),
        (Some(" Zoë "), " Zoë "),
        (Some(""), "cleared"),
    ] {
        escape(&mut res);
        assert!(is_open(&res));
        if let Some(text) = input {
            let mut tree = res.remove::<UiTree>().unwrap();
            res.get_mut::<GameMenu>()
                .unwrap()
                .menu
                .act(&mut tree, "name", Input::SetValue { value: text.into() })
                .unwrap();
            res.insert(tree);
        }
        escape(&mut res);
        assert!(!is_open(&res));
        assert_eq!(read(&mut res), expected);
    }
}
