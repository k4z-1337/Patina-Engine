# Accessible game menus

Enable the engine’s `accessibility` and `ui` features. Run `cargo run -p engine --features accessibility,audio --example harbor_menu` to play Harbor Office. Type a name, move focus to **Speak to the ferryman**, and confirm. The dialogue includes the ferryman’s line and a caption for the two-note harbor bell. Returning to the first page restores the name. The sample defaults to 200% text with reduced motion and flashes disabled.

## Author and inspect a menu

In Studio’s Inspector, clear the entity selection and choose **Add Game menu**. The scene property holds page headings, labeled buttons, labeled text inputs and captions with speaker names. Button destinations refer to page keys. Sound captions can also name the game’s actual audio cue. The **Game menu accessibility** preview lets you edit text inputs, read live speaker/audio captions, activate buttons across pages, inspect the retained accessibility tree and roles, check WCAG and simulated color-vision contrast (`protanopia`, `deuteranopia`, `tritanopia`), verify missing control labels, and test reduced-motion, high-contrast and 200% text settings through the exact same retained interpreter as MCP `ui_accessibility`. The [Harbor menu definition](../testdata/accessibility/menu.json) is a complete two-page example.

## The game menu in Play and exported games

The scene's game menu is its pause menu. In an exported game, Esc or a gamepad's Start opens it over the paused game. No fixed tick or script tick runs while it is open. Arrow keys or the pad move focus, and Enter or A presses a button. On the web the menu's controls are the browser's own, so Tab moves focus and screen readers read them. Esc, a gamepad's B or Back returns to the previous page, and on the starting page it closes the menu. In Studio's Play, Esc stops Play, so F1 opens the menu and acts as Back. Studio's Play drives the menu through the same host as the game (`engine_ui::accessibility::pause`), so pages, Back and the reports match.

Text typed into the menu's fields stays in the menu, kept across pages and openings. When the menu closes, desktop Studio Play and exported games make that text available to [scripts](design/SCRIPTING_DESIGN.md#scene-hosts). In Harbor, `patina.has_menu_answer(page: "welcome", key: "name")` tells you whether the menu kept a value, even an empty one. Read the value with `patina.menu_answer(page: "welcome", key: "name")`. A host replaying a game that uses these queries must supply the same answers before the same ticks.

### Menu cue sounds

To play the Harbor bell, put a WAV or Ogg Vorbis recording at `sounds/bell.wav` in the project. With no entity selected, choose **Add Menu cue sounds** in the Inspector and enter `{"bell":"sounds/bell.wav"}`. The key matches the caption’s `"cue":"bell"` in **Game menu**. Paths start at the project folder and use `/` between folders.

Studio Play and exported games play one sound effect per mapped caption each time its page appears, including on Back. Closing the menu plays nothing. Export includes the recording and its optional `.meta.json` sidecar even without a sound emitter. The Preview 1 player predates this, so use a player built from `main`.

Studio’s Problems list and MCP `scene_validate` identify a missing or unusable recording by cue and path (`scene.menu_sound_unusable`). Fix the recording or change the mapping before exporting. A caption can keep its cue without a mapping. If a cue is unmapped or cannot play, Studio Play logs a warning and the player reports `PATINA_MENU_CUE_NOT_PLAYED` with the cue, page and reason on standard output or in the browser console. `PATINA_MENU` still reports each menu change and its fixed tick.

### Author and preview over MCP

Discover `accessible_menu` and `menu_cue_sounds` through `scene_properties`. Set either with `scene.property.set` inside `transaction_apply`. Preview with `dry_run: true`, then commit with the same `expected_revision` and `dry_run: false`. Both properties use normal scene Undo and Redo. For example, the edit for the bell is `{"op":"scene.property.set","field":"menu_cue_sounds","value":{"bell":"sounds/bell.wav"}}`. Read `ui_accessibility` to replay actions against a fresh retained tree. This call previews the current document without affecting the player’s game or undo history.

```json
{
  "text_scale": 2,
  "reduced_motion": true,
  "actions": [
    {"target":"name","input":{"action":"focus"}},
    {"target":"name","input":{"action":"preedit","text":"か"}},
    {"target":"name","input":{"action":"commit","text":"海"}},
    {"target":"speak","input":{"action":"activate"}}
  ]
}
```

The response includes page, focused control, roles, labels, values, bounds and visible captions. The preview uses a six-by-ten logical pixel bitmap font at a 640-by-360 canvas. The running game uses its actual fonts and window size. Text color and panel color are audited as opaque sRGB. A 4.5:1 ratio passes the normal-text contrast check. `high_contrast: true` previews white text on black. `simulated_contrast_milli` estimates the palette ratio multiplied by 1,000 for three full-severity color-vision simulations. Use labels or shapes as additional cues for states and controls. [WCAG 2.2 contrast guidance](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) · [Machado, Oliveira and Fernandes color-vision model](https://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/CVD_Simulation.html)

## Connect a game

Install `UiPlugin` before running the app. `Node::text_input(label, value, style)` supports native composition, selection replacement, grapheme navigation and deletion. Read committed text with `UiTree::text_value(id)`. The visible text includes the active preedit and cancellation restores the committed value. `Node::accessible_label` names custom controls and meaningful images. Use `Node::live_region()` for an updated caption. The active modal scopes the tree. Activating a semantic button goes through the same `UiEvent::Activated` path as a controller or pointer.

On desktop the platform adapter uses AccessKit. On the web the engine keeps a DOM input or button for each interactive retained widget. Browser text selection, IME, keyboard and assistive actions operate on those native controls. When applying a theme to a `MenuSession`, use `apply_palette_for(theme, high_contrast)`. Games drawing localized modern text can attach the same semantics to their retained nodes.

`engine_ui::accessibility::preferences::PlayerPreferences` reads and writes `accessibility.v1` in the game’s `LocalStorage`. Pass the game’s own namespace. Apply preferences to the running resources after plugin setup and when the player changes a setting. The profile supports integer text scale, high contrast, an explicit reduced-motion override, individual effect permissions, navigation repeat timing and an optional single-switch scan interval. Bind the player’s physical switch to the ordinary Confirm action. Fixed game speed ranges from 25% to 100%. Render-frame and UI timing stay on the wall clock while movement and simulation continue to receive their fixed tick duration. Gameplay can use `HeldAction` for hold/toggle input and `assisted_aim` with its own chosen visible target.

## Repeat the checks

```sh
cargo test --locked -p engine_ui --features accessibility accessibility
cargo test --locked -p engine_platform --features ui-accessibility ui_access
cargo test --locked -p engine_core --features accessibility accessible_menu
cargo test --locked -p engine_mcp --test stdio
cargo build --locked -p engine --features accessibility,audio --example harbor_menu
dbus-run-session -- xvfb-run -a /usr/bin/python3 tools/accessibility_verify/desktop.py target/debug/examples/harbor_menu
cargo xtask web-build --example harbor_menu
node tools/accessibility_verify/harbor.mjs target/web-dist/harbor_menu webgpu
node tools/accessibility_verify/harbor.mjs target/web-dist/harbor_menu webgl2
```

The Linux test uses Python D-Bus bindings, AT-SPI and an X display. It reads the live accessibility bus, activates both navigation buttons, and reads the speaker and sound captions. When `PATINA_EXPECT_GPU_BACKEND` is set, it also requires the game's logged renderer adapter to be on that backend. The browser checks use the Playwright installation and environment from [Browser 2D CI](../.github/workflows/browser-2d.yml). They exercise Chromium IME input, keyboard-only page changes, the browser accessibility tree and presented text pixels. The gamepad regression feeds D-pad and South button edges into the real input map. Spoken output on physical screen readers, macOS VoiceOver, Windows NVDA and a hardware controller remain manual acceptance checks.
