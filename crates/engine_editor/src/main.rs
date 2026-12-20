#![forbid(unsafe_code)]
//! Binary entry point (`patina-studio`) for the **Patina Studio** native desktop editor.

#[cfg(not(target_family = "wasm"))]
fn main() -> std::process::ExitCode {
    let _ = env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
        .try_init();

    let mut journey = false;
    let mut verify_pin = None;
    let mut verify_json = false;
    let mut verify_ignore_project_digest = false;
    let mut args = std::env::args().skip(1).peekable();
    // A desktop launch should offer the installed projects. An explicit
    // scene, project or scripted run keeps its original startup behavior.
    let mut opts = engine_editor::runner::StudioLaunchOptions::default();
    let mut has_showcase_flag = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--journey" => journey = true,
            "--verify-replay" => {
                let Some(dir) = args.next() else {
                    eprintln!("--verify-replay needs a pin directory");
                    return std::process::ExitCode::FAILURE;
                };
                verify_pin = Some(std::path::PathBuf::from(dir));
            }
            "--json" => verify_json = true,
            "--ignore-project-digest" => verify_ignore_project_digest = true,
            "--scene" => {
                if let Some(p) = args.next() {
                    opts.initial_scene = Some(std::path::PathBuf::from(p));
                }
            }
            "--import-ldtk" => {
                if let Some(p) = args.next() {
                    opts.initial_ldtk = Some(std::path::PathBuf::from(p));
                }
            }
            "--project" => {
                if let Some(p) = args.next() {
                    opts.initial_project = Some(std::path::PathBuf::from(p));
                }
            }
            "--start-screen" => opts.show_start_screen = true,
            "--simple" => opts.start_simple_mode = true,
            "--advanced" => opts.start_advanced_mode = true,
            "--tab" => {
                if let Some(t) = args.next() {
                    opts.initial_tab = match t.to_ascii_lowercase().as_str() {
                        "tiles" => Some(engine_editor::SimpleTab::Tiles),
                        "place" => Some(engine_editor::SimpleTab::Place),
                        "inspector" => Some(engine_editor::SimpleTab::Inspector),
                        _ => None,
                    };
                }
            }
            "--theme" => {
                if let Some(th) = args.next() {
                    opts.initial_theme = match th.to_ascii_lowercase().as_str() {
                        "light" => Some(engine_editor::StudioTheme::PatinaLight),
                        "dark" => Some(engine_editor::StudioTheme::PatinaDark),
                        _ => None,
                    };
                }
            }
            "--ui-zoom" => {
                if let Some(z) = args.next()
                    && let Ok(val) = z.parse::<f32>()
                {
                    opts.ui_zoom_factor = Some(val);
                }
            }
            "--iso" => opts.start_isometric = true,
            "--demo-e1" => {
                opts.apply_demo_e1 = true;
                has_showcase_flag = true;
            }
            "--trial-template" => {
                opts.start_trial_template = true;
                has_showcase_flag = true;
            }
            "--trial-cards" => {
                opts.start_trial_cards_demo = true;
                has_showcase_flag = true;
            }
            "--approach-template" => {
                opts.start_approach_template = true;
                has_showcase_flag = true;
            }
            "--approach-cards" => {
                opts.start_approach_cards_demo = true;
                has_showcase_flag = true;
            }
            "--supply-template" => {
                opts.start_supply_template = true;
                has_showcase_flag = true;
            }
            "--supply-cards" => {
                opts.start_supply_cards_demo = true;
                has_showcase_flag = true;
            }
            "--roster-template" => {
                opts.start_roster_template = true;
                has_showcase_flag = true;
            }
            "--roster-cards" => {
                opts.start_roster_cards_demo = true;
                has_showcase_flag = true;
            }
            "--digest-template" => {
                opts.start_digest_template = true;
                has_showcase_flag = true;
            }
            "--digest-cards" => {
                opts.start_digest_cards_demo = true;
                has_showcase_flag = true;
            }
            "--digest-banner" => {
                opts.start_digest_banner_demo = true;
                has_showcase_flag = true;
            }
            "--errand-template" => {
                opts.start_errand_template = true;
                has_showcase_flag = true;
            }
            "--errand-cards" => {
                opts.start_errand_cards_demo = true;
                has_showcase_flag = true;
            }
            "--practice-trial-template" => {
                opts.start_practice_trial_template = true;
                has_showcase_flag = true;
            }
            "--practice-trial-cards" => {
                opts.start_practice_trial_cards_demo = true;
                has_showcase_flag = true;
            }
            "--script-cards" => {
                opts.start_script_cards_demo = true;
                has_showcase_flag = true;
            }
            "--script-text" => {
                opts.start_script_text_demo = true;
                has_showcase_flag = true;
            }
            "--script-broken-play" => {
                opts.start_script_broken_play_demo = true;
                has_showcase_flag = true;
            }
            "--files-demo" => {
                opts.start_files_demo = true;
                has_showcase_flag = true;
            }
            "--files-split-demo" => {
                opts.start_files_split_demo = true;
                has_showcase_flag = true;
            }
            "--keyboard-accept" => opts.run_keyboard_acceptance = true,
            "--files-keyboard-accept" => opts.run_files_keyboard_acceptance = true,
            "--play" => opts.start_in_play_mode = true,
            "--screenshot" => {
                if let Some(p) = args.next() {
                    opts.screenshot_path = Some(std::path::PathBuf::from(p));
                }
            }
            "--screenshot-game-frame" => {
                if let Some(p) = args.next() {
                    opts.screenshot_game_frame_path = Some(std::path::PathBuf::from(p));
                }
            }
            "--keep-open" => opts.keep_open_after_screenshot = true,
            "--headless" => opts.headless = true,
            "--share" => opts.share_with_agents = true,
            "--size" => {
                if let Some(spec) = args.next()
                    && let Some((w_str, h_str)) = spec.split_once('x')
                    && let (Ok(w), Ok(h)) = (w_str.parse::<f64>(), h_str.parse::<f64>())
                {
                    opts.window_logical_size = Some((w, h));
                }
            }
            "--help" | "-h" => {
                println!(
                    "Patina Studio (Desktop Editor)\n\
                     Usage: cargo run -p engine_editor --bin patina-studio -- [OPTIONS]\n\n\
                     Options:\n  \
                       --journey                   Run a Play request from stdin with --project\n  \
                       --verify-replay <pin-dir>   Verify a recorded 2D play session headlessly\n  \
                       --ignore-project-digest     Continue replay after project edits (find first divergent tick)\n  \
                       --json                      Emit structured JSON output for --verify-replay\n  \
                       --scene <path.scene.json>   Open a scene file on startup\n  \
                       --project <dir>             Bootstrap or open a project directory on startup\n  \
                       --share                     Share the opened map with agents (patina-mcp --stdio joins Studio)\n  \
                       --start-screen              Show Welcome (default with no arguments)\n  \
                       --simple | --advanced       Choose Simple (default) or Advanced Dock layout\n  \
                       --tab <tiles|place|inspector> Initial contextual tab in Simple Mode\n  \
                       --theme <dark|light>        Initial Patina Dark or Light theme\n  \
                       --ui-zoom <factor>          UI zoom factor (e.g. 2.0 for 200% high-DPI)\n  \
                       --iso                       Launch in 2:1 Diamond Isometric view\n  \
                       --demo-e1                   Populate E1 showcase edits on startup\n  \
                       --files-demo                Open Files explorer + persistent tabs showcase\n  \
                       --files-split-demo          Open Files + side-by-side Map + Script showcase\n  \
                       --keyboard-accept           Execute keyboard paint + place acceptance flow\n  \
                       --files-keyboard-accept     Execute Files keyboard open + edit + save + reopen flow\n  \
                       --size <WxH>                Logical window dimensions (e.g. 1920x1080, 1024x640)\n  \
                       --screenshot <output.png>   Capture rendered desktop window PNG\n  \
                       --keep-open                 Stay open after saving --screenshot"
                );
                return std::process::ExitCode::SUCCESS;
            }
            other => {
                log::warn!("Ignoring unrecognized CLI flag: {other}");
            }
        }
    }

    if journey {
        return engine_editor::journey::run_stdin(opts.initial_project.as_deref());
    }
    if !opts.show_start_screen
        && opts.initial_project.is_none()
        && opts.initial_scene.is_none()
        && opts.initial_ldtk.is_none()
        && !opts.headless
        && opts.screenshot_path.is_none()
        && opts.screenshot_game_frame_path.is_none()
        && !opts.run_keyboard_acceptance
        && !opts.run_files_keyboard_acceptance
        && !opts.start_in_play_mode
        && !has_showcase_flag
    {
        opts.show_start_screen = true;
    }
    if let Some(pin) = verify_pin {
        match engine_editor::replay::verify_studio_pin_with_options(
            &pin,
            opts.initial_project.as_deref(),
            opts.initial_scene.as_deref(),
            verify_ignore_project_digest,
        ) {
            Ok((state_digest, report)) => {
                if verify_json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "verified": true,
                            "simulated_ticks": report.simulated_ticks,
                            "verified_checkpoints": report.verified_checkpoints,
                            "state_digest": state_digest,
                        })
                    );
                } else {
                    println!(
                        "Verified {} checkpoints across {} fixed ticks.",
                        report.verified_checkpoints, report.simulated_ticks
                    );
                }
                return std::process::ExitCode::SUCCESS;
            }
            Err(e) => {
                if verify_json {
                    let first_divergent_tick =
                        e.split("diverged at tick ").nth(1).and_then(|rest| {
                            rest.chars()
                                .take_while(|c| c.is_ascii_digit())
                                .collect::<String>()
                                .parse::<u64>()
                                .ok()
                        });
                    println!(
                        "{}",
                        serde_json::json!({
                            "verified": false,
                            "first_divergent_tick": first_divergent_tick,
                            "reason": e,
                        })
                    );
                } else {
                    eprintln!("Replay failed: {e}");
                }
                return std::process::ExitCode::FAILURE;
            }
        }
    }
    match engine_editor::runner::run_patina_studio(opts) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Patina Studio error: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(target_family = "wasm")]
fn main() {}
