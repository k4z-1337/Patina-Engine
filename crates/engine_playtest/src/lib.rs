#![forbid(unsafe_code)]
//! Deterministic, GPU-free bot runs. Adapters drive normal gameplay entry points. The host can
//! capture diagnostic timings alongside a run, but timings are excluded from its state digest.
use engine_core::digest::canonical_digest;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub mod corridor;
pub mod journey;
pub mod town;
pub use engine_core::profiling::FrameReport;

pub const SCENARIOS: &[&str] = &[corridor::NAME, town::NAME, town::CLOSED];

/// Run one built-in fixture without accessing a game project or a display.
pub fn play(scenario: &str, profile: bool) -> Result<(BotReport, Vec<FrameReport>), BotError> {
    match scenario {
        corridor::NAME => corridor::play(profile),
        town::NAME => town::play(profile, false),
        town::CLOSED => town::play(profile, true),
        _ => Err(failure(
            "unknown_scenario",
            0,
            format!("unknown scenario {scenario}"),
        )),
    }
}

pub const MAX_TICKS: u32 = 600;
const MAX_ENTRIES: usize = 1200;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtTick<T> {
    pub tick: u32,
    pub value: T,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BotScript<Input, Assertion> {
    pub version: u32,
    pub ticks: u32,
    pub inputs: Vec<AtTick<Input>>,
    pub assertions: Vec<AtTick<Assertion>>,
}

pub trait BotGame {
    type Input;
    type Assertion;
    fn input(&mut self, input: &Self::Input) -> Result<(), String>;
    fn step(&mut self) -> Result<(), String>;
    fn check(&self, assertion: &Self::Assertion) -> Result<(), String>;
    fn snapshot(&self) -> Value;
}

#[derive(Debug, Serialize)]
pub struct BotError {
    pub code: &'static str,
    pub tick: u32,
    pub message: String,
}

fn failure(code: &'static str, tick: u32, message: impl Into<String>) -> BotError {
    BotError {
        code,
        tick,
        message: message.into(),
    }
}

#[derive(Debug, Serialize)]
pub struct BotReport {
    pub ticks: u32,
    pub assertions: u32,
    pub digest: String,
    pub state: Value,
}

fn validate_events<T>(rows: &[AtTick<T>], ticks: u32) -> Result<(), BotError> {
    if rows.len() > MAX_ENTRIES {
        return Err(failure(
            "too_many_entries",
            0,
            "at most 1200 entries per list",
        ));
    }
    let mut previous = 0;
    for entry in rows {
        if entry.tick == 0 || entry.tick > ticks || entry.tick < previous {
            return Err(failure(
                "invalid_tick",
                entry.tick,
                "ticks must be in order and inside 1..=ticks",
            ));
        }
        previous = entry.tick;
    }
    Ok(())
}

/// Inputs at a tick run in file order before its one fixed step. Assertions run afterwards.
/// The first failure returns its tick. Validation precedes all input and simulation work.
pub fn run<G: BotGame>(
    game: &mut G,
    script: &BotScript<G::Input, G::Assertion>,
) -> Result<BotReport, BotError> {
    if script.version != 1 || !(1..=MAX_TICKS).contains(&script.ticks) {
        return Err(failure(
            "invalid_script",
            0,
            "expected schema version 1 and 1..=600 ticks",
        ));
    }
    validate_events(&script.inputs, script.ticks)?;
    validate_events(&script.assertions, script.ticks)?;
    let mut inputs = script.inputs.iter().peekable();
    let mut assertions = script.assertions.iter().peekable();
    let mut passed = 0;
    for tick in 1..=script.ticks {
        while let Some(entry) = inputs.next_if(|e| e.tick == tick) {
            game.input(&entry.value)
                .map_err(|e| failure("input_failed", tick, e))?;
        }
        game.step().map_err(|e| failure("step_failed", tick, e))?;
        while let Some(entry) = assertions.next_if(|e| e.tick == tick) {
            game.check(&entry.value)
                .map_err(|e| failure("assertion_failed", tick, e))?;
            passed += 1;
        }
    }
    let state = game.snapshot();
    let digest = canonical_digest(state.clone())
        .map_err(|e| failure("digest_failed", script.ticks, e.to_string()))?;
    Ok(BotReport {
        ticks: script.ticks,
        assertions: passed,
        digest,
        state,
    })
}
