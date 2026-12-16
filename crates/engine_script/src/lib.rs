//! Patina Script (`.pscript`) S1 compiler, lossless Cards <-> Text projection,
//! offline manual, and deterministic fixed-tick authoritative runtime (`SCRIPTING_DESIGN.md`).

#![forbid(unsafe_code)]

pub mod ast;
pub mod camera;
pub mod cards;
pub mod compiler;
pub mod damage;
#[cfg(feature = "drafts")]
pub mod drafts;
pub mod parser;
pub mod runtime;
pub mod scene_play;
pub mod tween;
pub mod types;
pub mod unplayed;

pub use ast::ScriptFile;
pub use cards::{
    APPROACH_ANCHOR_TEMPLATE, APPROACH_SIGNPOST_TEMPLATE, EMPTY_SCRIPT_TEMPLATE,
    ERRAND_NOTICE_BOARD_TEMPLATE, EventCardGroup, MILESTONE_LEDGER_TEMPLATE,
    PRACTICE_TRIAL_TEMPLATE, RECONNECT_DIGEST_TEMPLATE, REST_WAYSTATION_TEMPLATE,
    ROSTER_GATE_TEMPLATE, STEWARD_TRIAL_TEMPLATE, SUPPLY_COUNTER_TEMPLATE, ScriptCard,
    ScriptCardKind, TALKING_CHARACTER_TEMPLATE, TOGGLE_MARKER_TEMPLATE, action_card_caption,
    append_say_card_to_handler, apply_card_bool_toggle, apply_card_say_edit, build_cards_from_ast,
    escape_pscript_string,
};
pub use compiler::{
    CompileResult, CompiledBehavior, CompiledField, CompiledHandler, CompiledProc, CompiledVerb,
    MAX_INHERITANCE_DEPTH, PackageCompileResult, SUPPORTED_LANGUAGE_MAJOR, compile_package,
    compile_package_with_version, compile_pscript, compile_pscript_with_version,
};
pub use parser::{MAX_NESTING_DEPTH, parse_pscript};
pub use runtime::{
    CameraCueDropReason, ClientCueInbox, CueLimiterState, CueRateLimit, DialogueCue,
    DroppedCameraCue, ExecutionLimits, HostActionValidatorFn, HostQueryFn, InstanceRuntimeState,
    InteractionIntent, MAX_CHECKPOINT_COUNTER, MAX_VM_NESTING, PatinaBehavior, PendingTimer,
    RuntimeCheckpoint, ScriptCameraCue, ScriptCameraKind, ScriptRuntime, StagedDomainCommand,
    TickOutcome, UiActionIntent, patina_behavior_descriptor, register_authoring,
};
pub use types::{
    AccessFootprint, ActionDescriptor, BehaviorRegistry, CAMERA_SHAKE_ACTION,
    DESTRUCTION_DAMAGE_ACTION, DiagnosticSeverity, HAPTIC_ACTION, MAX_REPORTED_DIAGNOSTICS,
    ManualEntry, PLAY_TWEEN_ACTION, ParamSpec, QueryDescriptor, QuickFix, ScriptDiagnostic,
    ScriptProjectManifest, ScriptType, ScriptValue, Span, TriggerDescriptor, closest_match,
};
