//! The scene's game menu (the scene property `accessible_menu`) as the exported game's pause
//! menu, through the shared host Studio's Play drives too (`engine_ui`'s `PauseMenu`).
//!
//! Esc or a gamepad's Start opens it over the paused game: while it is open the game holds its
//! pause (`engine_platform::hold_game_pause`), so no fixed step and no script tick runs.
//! Scripts see the kept answers when play resumes. Esc, a gamepad's B (East) or Back returns
//! to the previous page or closes the menu on its starting page. Arrows or the pad move
//! focus, and Enter or A presses.
use engine::{
    audio::MenuSounds,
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
    sounds: MenuSounds,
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
pub(crate) fn install(
    res: &mut Resources,
    property: &serde_json::Value,
    sounds: MenuSounds,
    font: &str,
) {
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
        sounds,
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
        report(res, &mut game, change);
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
    game.sounds.check(res, not_played);
    let events: Vec<UiEvent> = res
        .events::<UiEvent>()
        .map(|e| game.events.read(e).cloned().collect())
        .unwrap_or_default();
    if let Some(mut tree) = res.remove::<UiTree>() {
        for event in &events {
            let change = game.menu.handle(&mut tree, event);
            report(res, &mut game, change);
        }
        res.insert(tree);
    }
    res.insert(game);
}

/// Play a caption once when its page appears. Closing the menu leaves no cues.
fn report(res: &mut Resources, game: &mut GameMenu, change: Option<MenuChange>) {
    let Some(change) = change else {
        return;
    };
    let tick = res.get::<Time>().map_or(0, Time::fixed_tick_count);
    let page = game.menu.page();
    say(&format!(
        "PATINA_MENU {} page={page} fixed_tick={tick}",
        change.as_str()
    ));
    for cue in game.menu.cues() {
        if let Err(reason) = game.sounds.play(res, page, cue, |assets, path| {
            if !assets.manifest().files.contains_key(path) {
                return Err("sound is missing from the export manifest".into());
            }
            Ok(assets.load_audio(path))
        }) {
            not_played(page, cue, &reason);
        }
    }
}

fn not_played(page: &str, cue: &str, reason: &str) {
    say(&format!(
        "PATINA_MENU_CUE_NOT_PLAYED cue={cue} page={page}: {reason}"
    ));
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
    install(
        &mut res,
        &def,
        MenuSounds::new(Ok(Default::default())),
        "patina-ui",
    );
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

#[cfg(not(target_family = "wasm"))]
#[test]
fn shown_page_queues_its_menu_cue() {
    use engine::input::ActiveInputDevice;
    let mut res = Resources::new();
    let mut doc = engine::scene_sdk::SceneDocument::new_template("Harbor", 16);
    doc.properties.insert(
        "accessible_menu".into(),
        serde_json::from_str(include_str!("../../../../testdata/accessibility/menu.json")).unwrap(),
    );
    doc.properties.get_mut("accessible_menu").unwrap()["start"] = serde_json::json!("ferry");
    doc.properties.insert(
        "menu_cue_sounds".into(),
        serde_json::json!({"bell":"sounds/bell.wav"}),
    );
    let mut assets = AssetServer::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/timeline"
    ));
    let mut manifest = engine::assets::AssetManifest::default();
    manifest
        .files
        .insert("sounds/bell.wav".into(), "audio/gate-bell.wav".into());
    res.insert(super::Loading(assets.insert(super::Project {
        scene: doc,
        manifest,
        scripts: Default::default(),
    })));
    res.insert(assets);
    res.insert(engine::audio::Audio::new(engine::audio::AudioSettings {
        enabled: false,
        ..Default::default()
    }));
    let mut world = World::new();
    super::load(&mut world, &mut res);
    res.insert(UiTree::new());
    let mut input = InputState::default();
    input.set_binding_state(
        InputBinding::key(KeyCode::Escape),
        true,
        ActiveInputDevice::KeyboardMouse,
    );
    res.insert(input);
    keys(&mut world, &mut res);
    assert_eq!(res.get::<GameMenu>().unwrap().menu.cues(), ["bell"]);
    // No additional key press: a frame on the same page and closing it must not replay the sound.
    pages(&mut world, &mut res);
    keys(&mut world, &mut res);
    assert!(!is_open(&res));
    let mut assets = res.remove::<AssetServer>().unwrap();
    assets.pump(&mut res);
    let sound = assets.load_audio("sounds/bell.wav");
    assert!(
        assets.get(&sound).is_some(),
        "the page requested the exported recording"
    );
    let audio = res.get_mut::<engine::audio::Audio>().unwrap();
    assert_eq!(
        audio.play_sfx(&sound, Default::default()),
        engine::audio::VoiceId(2)
    );
}
