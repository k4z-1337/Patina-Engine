//! Execute one bounded test against the saved project in Studio's isolated Play fork.
//! Each advance is a real fixed step. Checks, rendering, storage and the independent
//! verifier run outside the timed interval and never feed input into the game.
mod check;
mod game;
mod slot;

use crate::{StudioState, state::LivePieRuntime};
use engine_playtest::journey::{
    HZ, Launch, MAX_REPLY_BYTES, MAX_REQUEST_BYTES, Sample, Step, decimal, issue,
};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    path::Path,
    time::Instant,
};

fn unavailable(why: impl std::fmt::Display) -> Value {
    issue(
        "journey_play",
        "scene",
        "a saved playable project",
        why.to_string(),
        "Check the manifest, map, scripts and project assets. Save and reopen the project.",
    )
}

fn live(studio: &StudioState) -> Result<&LivePieRuntime, Value> {
    studio
        .pie
        .as_ref()
        .ok_or_else(|| unavailable("Play is not active"))
}

fn count<T>(items: &[T]) -> Result<u64, Value> {
    u64::try_from(items.len()).map_err(unavailable)
}

struct World<'a> {
    root: &'a Path,
    scene: &'a str,
    content: String,
    staged: Option<engine_scene::SceneDocument>,
    expected_baseline: Option<&'a str>,
    primary: Option<StudioState>,
    /// Independently started and never restored. This is an oracle only.
    uninterrupted: Option<StudioState>,
    saved: Option<(tempfile::TempDir, String)>,
}

fn remove_consumed_staged_scene(path: &Path, project_root: &Path) {
    if path.file_name() != Some(std::ffi::OsStr::new("staged.scene.json")) {
        return;
    }
    let Some(parent) = path.parent() else {
        return;
    };
    if !std::fs::symlink_metadata(parent).is_ok_and(|m| m.file_type().is_dir()) {
        return;
    }
    let is_staging_name = |dir: &Path| {
        dir.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("patina-journey-scene-"))
    };
    if !is_staging_name(parent) {
        return;
    }
    let (Ok(canonical_parent), Ok(canonical_root)) =
        (parent.canonicalize(), project_root.canonicalize())
    else {
        return;
    };
    if !is_staging_name(&canonical_parent) || canonical_parent.starts_with(&canonical_root) {
        return;
    }
    if std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file()) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_dir(parent);
    }
}

impl<'a> World<'a> {
    fn start(root: &'a Path, request: &'a Launch) -> Result<Self, Value> {
        let scene = request.scene.as_str();
        let staged = match request.staged_scene.as_deref() {
            Some(path) => {
                let loaded = engine_scene::document::load_staged_map(path);
                remove_consumed_staged_scene(path, root);
                Some(loaded.map_err(unavailable)?)
            }
            None => None,
        };
        let expected_baseline = request.expected_baseline.as_deref();
        let saving = request
            .journey
            .steps
            .iter()
            .any(|s| matches!(s, Step::Save {}));
        let (studio, content) = game::open(
            root,
            scene,
            request.expected_content.as_deref(),
            saving,
            staged.as_ref(),
            expected_baseline,
        )?;
        let uninterrupted = if saving {
            Some(
                game::open(
                    root,
                    scene,
                    Some(&content),
                    true,
                    staged.as_ref(),
                    expected_baseline,
                )?
                .0,
            )
        } else {
            None
        };
        Ok(Self {
            root,
            scene,
            content,
            staged,
            expected_baseline,
            primary: Some(studio),
            uninterrupted,
            saved: None,
        })
    }

    fn game(&self) -> Result<&StudioState, Value> {
        self.primary
            .as_ref()
            .ok_or_else(|| unavailable("world is closed"))
    }

    fn sample(&self, previous: Option<&Sample>) -> Result<Sample, Value> {
        let Some(game) = &self.primary else {
            // No game remains at the close boundary. Keep the last completed
            // clocks and bind the closure itself into the rolling prefix.
            let prior = previous.ok_or_else(|| unavailable("missing previous sample"))?;
            let digest =
                engine_core::digest::canonical_digest(json!({"closed":prior.state_digest}))
                    .map_err(unavailable)?;
            return Ok(Sample::new(
                previous,
                decimal(&prior.tick, "tick")?,
                decimal(&prior.script_tick, "script_tick")?,
                digest,
            ));
        };
        let digest = game.journey_digest()?;
        if let Some(reference) = &self.uninterrupted
            && reference.journey_digest()? != digest
        {
            return Err(slot::failure("Play differs from the uninterrupted world"));
        }
        let pie = live(game)?;
        // Studio stores the next script tick. Report the last tick committed.
        let script = pie
            .script_tick
            .checked_sub(1)
            .ok_or_else(|| unavailable("invalid script clock"))?;
        Ok(Sample::new(previous, pie.world_tick, script, digest))
    }

    fn advance(
        &mut self,
        movement: [f32; 2],
        interact: bool,
        profile: bool,
    ) -> Result<Option<u64>, Value> {
        let game = self
            .primary
            .as_mut()
            .ok_or_else(|| unavailable("world is closed"))?;
        let before = live(game)?.world_tick;
        let start = profile.then(Instant::now);
        game.journey_advance(movement, interact)?;
        let elapsed = start
            .map(|s| u64::try_from(s.elapsed().as_nanos()))
            .transpose()
            .map_err(unavailable)?;
        if before.checked_add(1) != Some(live(game)?.world_tick) {
            return Err(unavailable(
                "Play did not advance by exactly one fixed tick",
            ));
        }
        if let Some(reference) = &mut self.uninterrupted {
            reference.journey_advance(movement, interact)?;
        }
        Ok(elapsed)
    }

    fn lifecycle(&mut self, action: &Step) -> Result<(), Value> {
        match action {
            Step::Save {} => {
                let dir = tempfile::tempdir().map_err(slot::failure)?;
                let digest = self
                    .game()?
                    .save_journey(dir.path(), self.scene, &self.content)?;
                self.saved = Some((dir, digest));
            }
            Step::Close {} => drop(self.primary.take()),
            Step::Reopen {} => {
                let (dir, digest) = self
                    .saved
                    .take()
                    .ok_or_else(|| slot::failure("no saved slot"))?;
                let (mut fresh, _) = game::open(
                    self.root,
                    self.scene,
                    Some(&self.content),
                    true,
                    self.staged.as_ref(),
                    self.expected_baseline,
                )?;
                fresh.restore_journey(dir.path(), self.scene, &self.content, &digest)?;
                self.primary = Some(fresh);
            }
            Step::Restart {} => {
                let saving = self.uninterrupted.is_some();
                drop(self.primary.take());
                self.primary = Some(
                    game::open(
                        self.root,
                        self.scene,
                        Some(&self.content),
                        saving,
                        self.staged.as_ref(),
                        self.expected_baseline,
                    )?
                    .0,
                );
                if saving {
                    self.uninterrupted = Some(
                        game::open(
                            self.root,
                            self.scene,
                            Some(&self.content),
                            true,
                            self.staged.as_ref(),
                            self.expected_baseline,
                        )?
                        .0,
                    );
                }
            }
            _ => return Err(unavailable("invalid lifecycle operation")),
        }
        Ok(())
    }
}

/// Native headless entry point shared by the CLI and the in-process regression tests.
pub fn run(root: &Path, request: Launch) -> Result<Value, Value> {
    decimal(&request.revision, "revision")?;
    let journey = &request.journey;
    journey.validate()?;
    let input = journey.input_digest()?;
    let limit = request
        .through_step
        .as_deref()
        .map(|v| decimal(v, "through_step"))
        .transpose()?;
    let total = journey.steps.iter().try_fold(0u64, |count, action| {
        let n = match action {
            Step::Advance { ticks, .. } => u64::from(*ticks),
            Step::Check { .. } => 0,
            _ => 1,
        };
        count
            .checked_add(n)
            .ok_or_else(|| unavailable("journey step overflow"))
    })?;
    if let Some(end) = limit
        && end > total
    {
        return Err(issue(
            "invalid_journey",
            "through_step",
            format!("0..={total}"),
            end.to_string(),
            "Count advance ticks and save, close, reopen and restart actions. Checks observe the current step.",
        ));
    }
    let through = limit.unwrap_or(total);
    // Script reads compare resolved parents with the project root. Use the same
    // canonical root for the initial play, cold restores and final content check.
    let root = root.canonicalize().map_err(unavailable)?;
    let mut world = World::start(&root, &request)?;
    let mut trace = vec![world.sample(None)?];
    let mut step = 0u64;
    let mut checks = check::Checks::default();
    let mut lifecycle = Vec::new();
    let mut timings = Vec::new();
    let mut timed_steps = Vec::new();
    'steps: for action in &journey.steps {
        match action {
            Step::Check { .. } => {
                let current = trace
                    .last()
                    .ok_or_else(|| unavailable("missing current sample"))?;
                checks.observe(world.game()?, journey, action, step, current)?;
            }
            Step::Advance {
                ticks,
                movement,
                interact,
            } => {
                for n in 1..=*ticks {
                    if step == through {
                        break 'steps;
                    }
                    step = count(&trace)?;
                    if let Some(elapsed) =
                        world.advance(*movement, *interact && n == *ticks, request.profile)?
                    {
                        timings.push(elapsed);
                        timed_steps.push(step);
                    }
                    trace.push(world.sample(trace.last())?);
                }
            }
            _ => {
                if step == through {
                    break;
                }
                step = count(&trace)?;
                world.lifecycle(action)?;
                let sample = world.sample(trace.last())?;
                if matches!(action, Step::Restart {})
                    && sample.state_digest != trace[0].state_digest
                {
                    return Err(slot::failure("restart did not reproduce the initial world"));
                }
                let mut event = serde_json::to_value(action).map_err(unavailable)?;
                event["step"] = json!(step.to_string());
                event["tick"] = json!(sample.tick);
                event["script_tick"] = json!(sample.script_tick);
                event["state_digest"] = json!(sample.state_digest);
                if let Some((_, digest)) = &world.saved {
                    event["slot_digest"] = json!(digest);
                }
                lifecycle.push(event);
                trace.push(sample);
            }
        }
    }
    let final_world = world
        .primary
        .as_ref()
        .or(world.uninterrupted.as_ref())
        .ok_or_else(|| unavailable("no world to verify"))?;
    if final_world.journey_content_checked(
        &root,
        &request.scene,
        world.staged.is_some(),
        world.expected_baseline,
    )? != world.content
    {
        return Err(unavailable("project changed while playing"));
    }
    let last = trace.last().ok_or_else(|| unavailable("no trajectory"))?;
    let mut report = json!({
        "scenario":"journey","scene":request.scene,"revision":request.revision,"seed":journey.seed,
        "fixed_hz":HZ,"build":engine_mcp::journey_build_id(),"content_digest":world.content,
        "input_digest":input,"step":step.to_string(),"tick":last.tick,"script_tick":last.script_tick,
        "complete":step==total,"state_digest":last.state_digest,"prefix_digest":last.prefix_digest,
        "lifecycle":lifecycle,"mutated":false
    });
    checks.finish(&mut report, &request.revision)?;
    if request.profile && report["passed"] == true {
        if timings.is_empty() {
            return Err(issue(
                "journey_profile",
                "profile",
                "at least one advance tick",
                "none",
                "Include an advance action before the requested stop or disable profiling.",
            ));
        }
        report["profile_steps_ns"] = json!(timings);
        report["profile_step_ids"] = json!(timed_steps);
    }
    report["trace"] = serde_json::to_value(trace).map_err(unavailable)?;
    Ok(report)
}

/// One private, size-limited message from the sibling MCP host. No editor window,
/// project creation, upgrade, recovery acceptance or writes to the project.
pub fn run_stdin(root: Option<&Path>) -> std::process::ExitCode {
    let execute = || -> Result<Vec<u8>, Value> {
        let root = root.ok_or_else(|| unavailable("--journey requires --project <dir>"))?;
        let mut data = Vec::new();
        std::io::stdin()
            .lock()
            .take(MAX_REQUEST_BYTES + 1)
            .read_to_end(&mut data)
            .map_err(unavailable)?;
        if count(&data)? > MAX_REQUEST_BYTES {
            return Err(unavailable("journey request exceeded 64 KiB"));
        }
        let request: Launch = serde_json::from_slice(&data).map_err(unavailable)?;
        let bytes = serde_json::to_vec(&run(root, request)?).map_err(unavailable)?;
        if count(&bytes)? > MAX_REPLY_BYTES {
            return Err(unavailable("journey reply exceeded 2 MiB"));
        }
        Ok(bytes)
    };
    let reply = std::panic::catch_unwind(execute)
        .unwrap_or_else(|_| Err(unavailable("Studio Play stopped unexpectedly")));
    let mut output = std::io::stdout().lock();
    match reply {
        Ok(data) if output.write_all(&data).is_ok() => std::process::ExitCode::SUCCESS,
        Ok(_) => std::process::ExitCode::FAILURE,
        Err(error) => {
            let _ = serde_json::to_writer(output, &error);
            std::process::ExitCode::FAILURE
        }
    }
}
