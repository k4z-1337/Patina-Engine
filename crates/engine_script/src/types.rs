//! Core types, source spans, diagnostics, `BehaviorRegistry`, and offline manual entries
//! for **Patina Script** (`SCRIPTING_DESIGN.md` & `docs/design/studio-script-editor.md`).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// UTF-8 byte range `start..end` and 1-based `(line, col)` source coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Span {
    /// 0-based start byte offset in `.pscript` source. Fixed-width because spans are saved in
    /// compiled scripts and diagnostics (pointer-width hard rule 3); sources are capped at
    /// [`crate::parser::MAX_SOURCE_BYTES`], so offsets always fit.
    pub start: u32,
    /// 0-based exclusive end byte offset in `.pscript` source.
    pub end: u32,
    /// 1-based starting line number.
    pub line: u32,
    /// 1-based starting column (in Unicode scalar values).
    pub col: u32,
    /// 1-based ending line number.
    pub end_line: u32,
    /// 1-based ending column.
    pub end_col: u32,
}

impl Span {
    /// The byte range to slice the source with. Offsets come from a source of at most
    /// [`crate::parser::MAX_SOURCE_BYTES`], so they fit `usize` on every target.
    pub fn range(&self) -> std::ops::Range<usize> {
        offset(self.start)..offset(self.end)
    }

    /// The source text this span covers, or `None` if it does not lie on `source`'s character
    /// boundaries (a span from another revision of the file).
    pub fn text<'a>(&self, source: &'a str) -> Option<&'a str> {
        source.get(self.range())
    }

    /// Merges `self` and `other` into an enclosing `Span`.
    pub fn cover(self, other: Self) -> Self {
        if other.end >= self.end {
            Self {
                start: self.start.min(other.start),
                end: other.end,
                line: self.line,
                col: self.col,
                end_line: other.end_line,
                end_col: other.end_col,
            }
        } else {
            self
        }
    }
}

/// A span offset as an index. `u32` fits `usize` on every target Patina builds for (16-bit
/// targets are not supported).
pub(crate) fn offset(at: u32) -> usize {
    usize::try_from(at).unwrap_or(usize::MAX)
}

/// A source index as a span offset, saturating past [`crate::parser::MAX_SOURCE_BYTES`] (the
/// parser refuses such sources before any span is used).
pub(crate) fn to_offset(at: usize) -> u32 {
    u32::try_from(at).unwrap_or(u32::MAX)
}

/// Static value types in Patina Script v1 (`SCRIPTING_DESIGN.md` §Language v1).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScriptType {
    /// Boolean (`true` / `false`).
    Bool,
    /// Signed 64-bit integer.
    Int,
    /// UTF-8 text string.
    Text,
    /// Event-scoped entity handle (`self`, `player`, etc.).
    Entity,
    /// Signed 2D cell coordinate `tile(x: i32, y: i32)`.
    Tile,
    /// Registry-typed project asset reference (`Asset<Item>`, `Asset<Key>`, etc.).
    Asset(String),
    /// Internal unit type for procedures without a return value.
    Void,
}

impl ScriptType {
    /// Canonical Patina Script type syntax (`Bool`, `Int`, `Text`, `Entity`, `Tile`, `Asset<Kind>`).
    pub fn display_name(&self) -> String {
        match self {
            Self::Bool => "Bool".to_owned(),
            Self::Int => "Int".to_owned(),
            Self::Text => "Text".to_owned(),
            Self::Entity => "Entity".to_owned(),
            Self::Tile => "Tile".to_owned(),
            Self::Asset(kind) => format!("Asset<{kind}>"),
            Self::Void => "Void".to_owned(),
        }
    }

    /// True when values of this type can be persisted in `state`, `param`, or `after ... ticks` timers.
    pub fn is_durable(&self) -> bool {
        matches!(
            self,
            Self::Bool | Self::Int | Self::Text | Self::Tile | Self::Asset(_)
        )
    }
}

/// Runtime value in Patina Script (`Bool`, `Int`, `Text`, `Entity`, `Tile`, `Asset`, `Void`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScriptValue {
    /// Boolean value.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// UTF-8 string.
    Text(String),
    /// Stable runtime/scene entity identifier.
    Entity(u64),
    /// Signed 2D cell `[x, y]`.
    Tile([i32; 2]),
    /// Durable asset reference `asset("path")`.
    Asset {
        /// Asset kind (`"Item"`, `"Key"`, etc.).
        kind: String,
        /// Project-relative asset path.
        path: String,
    },
    /// Unit result.
    Void,
}

impl ScriptValue {
    /// Static `ScriptType` of this runtime value.
    pub fn script_type(&self) -> ScriptType {
        match self {
            Self::Bool(_) => ScriptType::Bool,
            Self::Int(_) => ScriptType::Int,
            Self::Text(_) => ScriptType::Text,
            Self::Entity(_) => ScriptType::Entity,
            Self::Tile(_) => ScriptType::Tile,
            Self::Asset { kind, .. } => ScriptType::Asset(kind.clone()),
            Self::Void => ScriptType::Void,
        }
    }
}

/// Severity of a compiler or runtime diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagnosticSeverity {
    /// Blocks Play & export until fixed (while preserving draft saves).
    Error,
    /// Non-blocking authoring hint.
    Warning,
}

/// Most diagnostics reported for one script file. A file of junk would otherwise give one per
/// character (a 256 KiB file gave 262,145, about 32 MiB of text, all returned by MCP
/// `script_read`); past this many, one `PS0003` diagnostic gives the count of the rest. A policy
/// limit: raise it by decision.
pub const MAX_REPORTED_DIAGNOSTICS: u32 = 200;

/// Keeps the first `limit` of `diags` and replaces the rest with one `PS0003` diagnostic that
/// counts them, at the first one's span, an error if any of them is. Nothing is dropped silently:
/// a `PS0003` among the rest (a file's own count, capped again in its package) adds its count.
pub(crate) fn cap_diagnostics(diags: &mut Vec<ScriptDiagnostic>, limit: usize) {
    if diags.len() <= limit {
        return;
    }
    let omitted = diags.split_off(limit);
    let count = omitted.iter().fold(0_usize, |sum, d| {
        sum.saturating_add(if d.code == "PS0003" {
            omitted_count(&d.title)
        } else {
            1
        })
    });
    let severity = if omitted
        .iter()
        .any(|d| d.severity == DiagnosticSeverity::Error)
    {
        DiagnosticSeverity::Error
    } else {
        DiagnosticSeverity::Warning
    };
    diags.push(ScriptDiagnostic {
        code: "PS0003".to_owned(),
        severity,
        title: format!("{count} more problems not listed"),
        message: format!(
            "Only the first {limit} problems are listed. Fix those and check again to see the \
             rest."
        ),
        span: omitted[0].span,
        quick_fix: None,
    });
}

/// The count a `PS0003` title written by [`cap_diagnostics`] gives.
fn omitted_count(title: &str) -> usize {
    title
        .split(' ')
        .next()
        .and_then(|n| n.parse().ok())
        .unwrap_or(1)
}

/// One-click / one-key (`Enter` / `Ctrl+.`) source repair attached to a `ScriptDiagnostic`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuickFix {
    /// Human-readable button caption (e.g. `"Change to player"`).
    pub title: String,
    /// Replacement text inserted at `replace_span`.
    pub replacement: String,
    /// Exact byte span in the `.pscript` source to replace.
    pub replace_span: Span,
}

/// Compiler, linker, or runtime diagnostic with stable code, span, plain-English message, and optional `QuickFix`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptDiagnostic {
    /// Stable diagnostic code (`"PS0001"`, `"PS0102"`, `"PS0103"`, etc.).
    pub code: String,
    /// Error or Warning.
    pub severity: DiagnosticSeverity,
    /// Short headline (e.g. `"Unknown name playr"`).
    pub title: String,
    /// Beginner-friendly explanation.
    pub message: String,
    /// Offending token/statement span.
    pub span: Span,
    /// Optional one-click repair (`Did you mean ...?`).
    pub quick_fix: Option<QuickFix>,
}

impl ScriptDiagnostic {
    /// Applies `self.quick_fix` to `source` and returns the repaired `.pscript` string.
    pub fn apply_quick_fix(&self, source: &str) -> Option<String> {
        let fix = self.quick_fix.as_ref()?;
        let range = fix.replace_span.range();
        if let (Some(before), Some(after)) = (source.get(..range.start), source.get(range.end..))
            && range.start <= range.end
        {
            let mut out = String::with_capacity(source.len() + fix.replacement.len());
            out.push_str(before);
            out.push_str(&fix.replacement);
            out.push_str(after);
            Some(out)
        } else {
            None
        }
    }
}

/// Parallel scheduling access footprint declared on `BehaviorRegistry` queries and actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccessFootprint {
    /// Reads/writes only the receiving behavior instance (`self`) and stages recipient cues.
    InstanceOnly,
    /// Reads or mutates shared world state; runs on the serial authority lane.
    SharedWorld,
}

/// Typed parameter descriptor on a registered trigger, query, or action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamSpec {
    /// Parameter name (`"player"`, `"text"`, `"to"`, etc.).
    pub name: String,
    /// Expected static type.
    pub ty: ScriptType,
    /// Optional default constant value.
    pub default_value: Option<ScriptValue>,
    /// Short parameter description shown in Inspector & F1 help.
    pub help: String,
}

/// Registered trigger descriptor (`patina.interact`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriggerDescriptor {
    /// Namespaced ID (`"patina.interact"`).
    pub id: String,
    /// Optional short trigger alias (`Some("interact")`).
    pub alias: Option<String>,
    /// Ordered parameter list.
    pub params: Vec<ParamSpec>,
    /// Studio card label (`"When someone interacts"`).
    pub label: String,
    /// Offline manual description.
    pub help: String,
    /// Originating plugin/package and version (`"patina.core 0.1"`).
    pub provider: String,
    /// Registration site for duplicate-ID diagnostics.
    pub registered_by: String,
}

/// Registered pure query descriptor (`inventory.has_key`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryDescriptor {
    /// Namespaced ID (`"inventory.count"`).
    pub id: String,
    /// Named parameters.
    pub params: Vec<ParamSpec>,
    /// Query result type.
    pub return_type: ScriptType,
    /// Studio card label.
    pub label: String,
    /// Offline manual description.
    pub help: String,
    /// Originating plugin/package (`"patina.core 0.1"`).
    pub provider: String,
    /// Parallel access footprint.
    pub access: AccessFootprint,
    /// Registration site.
    pub registered_by: String,
}

/// Registered host/domain action descriptor (`patina.show_dialogue`, `game.open_door`, etc.).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionDescriptor {
    /// Namespaced ID (`"patina.show_dialogue"`).
    pub id: String,
    /// Named parameters.
    pub params: Vec<ParamSpec>,
    /// Studio card label (`"Say a line"`).
    pub label: String,
    /// Offline manual description.
    pub help: String,
    /// Runnable `.pscript` snippet for the offline F1 manual (`Run example` / `Copy to project`).
    pub example_pscript: String,
    /// Originating plugin/package (`"patina.core 0.1"`).
    pub provider: String,
    /// Parallel access footprint.
    pub access: AccessFootprint,
    /// Registration site.
    pub registered_by: String,
}

/// Searchable offline F1 documentation topic (`docs/design/studio-script-editor.md` §The manual ships with Studio).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManualEntry {
    /// Symbol / keyword key (`"say"`, `"patina.show_dialogue"`, `"on interact"`, `"if"`, `"state"`, `"param"`).
    pub symbol: String,
    /// Category badge (`"Action"`, `"Trigger"`, `"Query"`, `"Keyword"`).
    pub kind_badge: String,
    /// Breadcrumb (`"Patina Script > Actions > say"`).
    pub breadcrumb: String,
    /// Summary paragraph.
    pub summary: String,
    /// Signature box (`say <text> to <player>`).
    pub signature: String,
    /// Optional desugared call note (`do patina.show_dialogue(text: greeting, to: player)`).
    pub equivalent_call: Option<String>,
    /// Parameter descriptions `(name, type_str, help)`.
    pub params: Vec<(String, String, String)>,
    /// Runnable isolated `.pscript` example (`Run example` & `Copy to project`).
    pub example_pscript: String,
    /// Provider & version tag (`"patina.core 0.1"`).
    pub provider: String,
}

/// Data-driven `patina.project.json` manifest allowing any game repository to declare its
/// display name, default starting scene, and custom `.pscript` triggers, actions, and queries
/// so both game binaries (`engine::script`) and `Patina Studio` share the exact same vocabulary!
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptProjectManifest {
    /// Human-readable project display name (`"Meadowbrook"`, `"River Valley"`, etc.).
    #[serde(default)]
    pub name: String,
    /// Optional default scene path relative to the project root (`"Maps/meadowbrook.scene.json"`).
    #[serde(default)]
    pub default_scene: Option<String>,
    /// Custom project-specific event triggers (`on <alias_or_id>(...)`).
    #[serde(default)]
    pub triggers: Vec<TriggerDescriptor>,
    /// Custom project-specific domain actions (`do <id>(...)`).
    #[serde(default)]
    pub actions: Vec<ActionDescriptor>,
    /// Custom project-specific read-only queries (`<id>(...)`).
    #[serde(default)]
    pub queries: Vec<QueryDescriptor>,
}

pub(crate) const HAS_MENU_ANSWER: &str = "patina.has_menu_answer";
pub(crate) const PLAYER_IN_AREA: &str = "patina.player_in_area";
pub(crate) const MENU_ANSWER: &str = "patina.menu_answer";

/// ID of the built-in camera cue action `patina.camera_shake(to: Entity, preset: Text)`.
///
/// The runtime stages it as a recipient-scoped [`crate::runtime::ScriptCameraCue`] in
/// [`crate::runtime::TickOutcome::camera`], never as a domain command, and the host's
/// [`crate::runtime::CueRateLimit`] applies to it. Preset names are game data.
pub const CAMERA_SHAKE_ACTION: &str = "patina.camera_shake";

/// Plays a named clip from the receiving scene entity's reflected tween library.
pub const PLAY_TWEEN_ACTION: &str = "patina.play_tween";
/// Requests an authored haptic pattern for a single player's local device.
pub const HAPTIC_ACTION: &str = "patina.haptic";
/// Hits a destructible: `patina.destruction_damage(entity: Entity, x: Int, y: Int, kind: Text,
/// amount: Int)`, the hit Studio's Play and MCP's `debug_session` send. The host lands it
/// through the destruction runtime ([`crate::damage`]); a game built without destruction
/// reports it and changes nothing.
pub const DESTRUCTION_DAMAGE_ACTION: &str = "patina.destruction_damage";

/// Game-agnostic `BehaviorRegistry` shared by compiler, runtime, Cards/Text UI, and offline manual.
#[derive(Debug, Clone, Default)]
pub struct BehaviorRegistry {
    triggers: BTreeMap<String, TriggerDescriptor>,
    trigger_aliases: BTreeMap<String, String>,
    queries: BTreeMap<String, QueryDescriptor>,
    // Additions since Preview 2 enter a compiled artifact's fingerprint when
    // used. A pre-existing host registration always keeps the old hash rules.
    additive_queries: BTreeSet<&'static str>,
    actions: BTreeMap<String, ActionDescriptor>,
    registration_errors: Vec<ScriptDiagnostic>,
    frozen: bool,
}

impl BehaviorRegistry {
    /// Creates an empty unfrozen registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry populated with Patina's game-agnostic core primitives:
    /// - Shared-world queries `patina.has_menu_answer` and `patina.menu_answer` for kept text
    /// - Shared-world query `patina.player_in_area` for the local player's logical cell
    /// - Trigger `patina.interact(player: Entity)` (alias `interact`)
    /// - Trigger `patina.enter_zone(player: Entity)` (alias `enter_zone`)
    /// - Action `patina.show_dialogue(text: Text, to: Entity)` (`say <text> to <player>`)
    /// - Action `patina.camera_shake(to: Entity, preset: Text)`: a recipient-scoped camera cue
    ///   ([`CAMERA_SHAKE_ACTION`]). Preset names are game data; the engine ships none.
    pub fn with_patina_defaults() -> Self {
        let mut reg = Self::new();
        reg.additive_queries.insert(PLAYER_IN_AREA);
        reg.register_query(QueryDescriptor {
            id: PLAYER_IN_AREA.into(),
            params: [
                ("left", "Smallest tile X, inclusive."),
                ("top", "Smallest tile Y, inclusive."),
                ("right", "Largest tile X, inclusive."),
                ("bottom", "Largest tile Y, inclusive."),
            ]
            .into_iter()
            .map(|(name, help)| ParamSpec {
                name: name.into(),
                ty: ScriptType::Int,
                default_value: None,
                help: help.into(),
            })
            .collect(),
            return_type: ScriptType::Bool,
            label: "Player in area".into(),
            help: "Is the local player's centre inside these logical world tiles this tick? Edges count. Camera and projection do not affect the result. False without a player.".into(),
            provider: "patina.core 0.1".into(),
            access: AccessFootprint::SharedWorld,
            registered_by: "engine_script::with_patina_defaults".into(),
        });
        for (id, return_type, label, help) in [
            (
                HAS_MENU_ANSWER,
                ScriptType::Bool,
                "Has menu answer",
                "True if the game menu kept this text field when it closed, including an empty value or unchanged default. False for a missing page, key or answer.",
            ),
            (
                MENU_ANSWER,
                ScriptType::Text,
                "Menu answer",
                "Reads the exact text kept when the game menu closed. Returns empty text if absent. Use patina.has_menu_answer to distinguish a kept empty value.",
            ),
        ] {
            reg.register_query(QueryDescriptor {
                id: id.into(),
                params: [
                    ("page", "Menu page ID."),
                    ("key", "Text input ID on that page."),
                ]
                .into_iter()
                .map(|(name, help)| ParamSpec {
                    name: name.into(),
                    ty: ScriptType::Text,
                    default_value: None,
                    help: help.into(),
                })
                .collect(),
                return_type,
                label: label.into(),
                help: help.into(),
                provider: "patina.core 0.1".into(),
                access: AccessFootprint::SharedWorld,
                registered_by: "engine_script::with_patina_defaults".into(),
            });
        }
        reg.register_trigger(TriggerDescriptor {
            id: "patina.interact".to_owned(),
            alias: Some("interact".to_owned()),
            params: vec![ParamSpec {
                name: "player".to_owned(),
                ty: ScriptType::Entity,
                default_value: None,
                help: "The player entity who initiated the interaction.".to_owned(),
            }],
            label: "When someone interacts".to_owned(),
            help: "Runs on the authority tick when a player interacts with this object.".to_owned(),
            provider: "patina.core 0.1".to_owned(),
            registered_by: "engine_script::with_patina_defaults".to_owned(),
        });

        reg.register_trigger(TriggerDescriptor {
            id: "patina.enter_zone".to_owned(),
            alias: Some("enter_zone".to_owned()),
            params: vec![ParamSpec {
                name: "player".to_owned(),
                ty: ScriptType::Entity,
                default_value: None,
                help: "The player entity who stepped into this region or portal.".to_owned(),
            }],
            label: "When someone enters this zone".to_owned(),
            help:
                "Runs on the authority tick when a player steps onto this area trigger or portal."
                    .to_owned(),
            provider: "patina.core 0.1".to_owned(),
            registered_by: "engine_script::with_patina_defaults".to_owned(),
        });

        reg.register_trigger(TriggerDescriptor {
            id: "patina.ui_action".to_owned(),
            alias: Some("ui_action".to_owned()),
            params: vec![
                ParamSpec {
                    name: "player".to_owned(),
                    ty: ScriptType::Entity,
                    default_value: None,
                    help: "The player entity who invoked the panel action.".to_owned(),
                },
                ParamSpec {
                    name: "verb".to_owned(),
                    ty: ScriptType::Text,
                    default_value: None,
                    help: "Action verb (e.g. act, dismiss, close, search, trail, resume).".to_owned(),
                },
                ParamSpec {
                    name: "arg".to_owned(),
                    ty: ScriptType::Text,
                    default_value: None,
                    help: "Optional action payload (item ID, search query, or dismiss reason).".to_owned(),
                },
            ],
            label: "When panel action runs".to_owned(),
            help: "Runs on the authority tick when a player triggers a named UI action on this object.".to_owned(),
            provider: "patina.core 0.1".to_owned(),
            registered_by: "engine_script::with_patina_defaults".to_owned(),
        });

        reg.register_action(ActionDescriptor {
            id: "patina.show_dialogue".to_owned(),
            params: vec![
                ParamSpec {
                    name: "text".to_owned(),
                    ty: ScriptType::Text,
                    default_value: None,
                    help: "What to show in the dialogue box, up to 200 characters.".to_owned(),
                },
                ParamSpec {
                    name: "to".to_owned(),
                    ty: ScriptType::Entity,
                    default_value: None,
                    help: "Who sees the line. Usually the player from the event.".to_owned(),
                },
            ],
            label: "Say a line".to_owned(),
            help: "Shows a line of dialogue to one player. The next line of your script runs straight away.".to_owned(),
            example_pscript: "object Guide\n  on interact(player)\n    say \"Lovely weather for a walk!\" to player\n  end\nend\n".to_owned(),
            provider: "patina.core 0.1".to_owned(),
            access: AccessFootprint::InstanceOnly,
            registered_by: "engine_script::with_patina_defaults".to_owned(),
        });

        reg.register_action(ActionDescriptor {
            id: "patina.show_message".into(),
            params: vec![
                ParamSpec { name: "key".into(), ty: ScriptType::Text, default_value: None, help: "Catalog key from the game's Fluent messages.".into() },
                ParamSpec { name: "to".into(), ty: ScriptType::Entity, default_value: None, help: "Recipient who resolves the message in their locale.".into() },
            ],
            label: "Say a localized line".into(),
            help: "Send a dialogue key to one player.".into(),
            example_pscript: "object Guide\n  on interact(player)\n    do patina.show_message(key: \"guide-welcome\", to: player)\n  end\nend\n".into(),
            provider: "patina.core 0.1".into(),
            access: AccessFootprint::InstanceOnly,
            registered_by: "engine_script::with_patina_defaults".into(),
        });

        reg.register_action(ActionDescriptor {
            id: CAMERA_SHAKE_ACTION.to_owned(),
            params: vec![
                ParamSpec {
                    name: "to".to_owned(),
                    ty: ScriptType::Entity,
                    default_value: None,
                    help: "Whose camera shakes. Usually the player from the event.".to_owned(),
                },
                ParamSpec {
                    name: "preset".to_owned(),
                    ty: ScriptType::Text,
                    default_value: None,
                    help: "Name of one of the scene's camera shakes (the scene property camera_shakes), such as \"tremor\".".to_owned(),
                },
            ],
            label: "Shake the camera".to_owned(),
            help: "Shakes the player's camera with one of the scene's named camera shakes, set in the scene property camera_shakes (Studio's Inspector, or MCP's scene property edits). A name the scene does not have, or a shake sent to anyone but the player, does nothing and is reported. Windowed Studio Play and exported games suppress shakes when the OS or browser requests reduced motion. The shake moves only the view. The game limits how often one player's camera can shake and skips extra shakes. The next line of your script runs straight away.".to_owned(),
            example_pscript: "object Bell\n  on interact(player)\n    do patina.camera_shake(to: player, preset: \"tremor\")\n    say \"The old bell booms and the ground shudders.\" to player\n  end\nend\n".to_owned(),
            provider: "patina.core 0.1".to_owned(),
            access: AccessFootprint::InstanceOnly,
            registered_by: "engine_script::with_patina_defaults".to_owned(),
        });
        reg.register_action(ActionDescriptor {
            id:HAPTIC_ACTION.into(),
            params:vec![
                ParamSpec{name:"to".into(),ty:ScriptType::Entity,default_value:None,help:"Recipient from the interaction.".into()},
                ParamSpec{name:"pattern".into(),ty:ScriptType::Text,default_value:None,help:"Name of a pattern from the game's haptic library.".into()},
            ],
            label:"Play controller haptics".into(),
            help:"Play a two-motor pattern at the recipient's preferred intensity.".into(),
            example_pscript:"object Bell\n  on interact(player)\n    do patina.haptic(to: player, pattern: \"bell\")\n  end\nend\n".into(),
            provider:"patina.core 0.1".into(), access:AccessFootprint::InstanceOnly,
            registered_by:"engine_script::with_patina_defaults".into(),
        });
        reg.register_action(ActionDescriptor {
            id: DESTRUCTION_DAMAGE_ACTION.to_owned(),
            params: vec![
                ParamSpec {
                    name: "entity".to_owned(),
                    ty: ScriptType::Entity,
                    default_value: None,
                    help: "The destructible to hit. Usually self, on a script attached to it.".to_owned(),
                },
                ParamSpec {
                    name: "x".to_owned(),
                    ty: ScriptType::Int,
                    default_value: None,
                    help: "World position of the hit, in whole pixels across.".to_owned(),
                },
                ParamSpec {
                    name: "y".to_owned(),
                    ty: ScriptType::Int,
                    default_value: None,
                    help: "World position of the hit, in whole pixels down.".to_owned(),
                },
                ParamSpec {
                    name: "kind".to_owned(),
                    ty: ScriptType::Text,
                    default_value: None,
                    help: "melee, bullet, explosive, impact or debris.".to_owned(),
                },
                ParamSpec {
                    name: "amount".to_owned(),
                    ty: ScriptType::Int,
                    default_value: None,
                    help: "Damage in whole joules, from 0 to 16,777,216.".to_owned(),
                },
            ],
            label: "Damage a destructible".to_owned(),
            help: "Hits a destructible on this fixed tick, as Studio's Hit in Play and MCP's debug_session hit do: the same damage, breaking, rubble and push. The game lands at most 8 script hits each script tick and refuses the rest. A hit on something that is not a standing destructible, an unknown kind, or a position or amount out of range is refused, reported, and changes nothing. A game built without destruction reports every hit and changes nothing. The next script line executes immediately.".to_owned(),
            example_pscript: "object Wall\n  on interact(player)\n    do patina.destruction_damage(entity: self, x: 160, y: 88, kind: \"explosive\", amount: 60000)\n  end\nend\n".to_owned(),
            provider: "patina.core 0.1".to_owned(),
            access: AccessFootprint::SharedWorld,
            registered_by: "engine_script::with_patina_defaults".to_owned(),
        });
        reg.register_action(ActionDescriptor {
            id: PLAY_TWEEN_ACTION.to_owned(),
            params: vec![ParamSpec {
                name: "clip".to_owned(),
                ty: ScriptType::Text,
                default_value: None,
                help: "Name of a clip on this object's Tween clips component.".to_owned(),
            }],
            label: "Play a tween".to_owned(),
            help: "Starts the named clip on this fixed tick. Each track animates a registered property. The next script line executes immediately.".to_owned(),
            example_pscript: "object Door\n  on interact(player)\n    do patina.play_tween(clip: \"open\")\n  end\nend\n".to_owned(),
            provider: "patina.core 0.1".to_owned(),
            access: AccessFootprint::SharedWorld,
            registered_by: "engine_script::with_patina_defaults".to_owned(),
        });
        reg
    }

    /// Registers every custom trigger, action, and query from a `ScriptProjectManifest` (`patina.project.json`).
    pub fn apply_project_manifest(&mut self, manifest: &ScriptProjectManifest) {
        for t in &manifest.triggers {
            self.register_trigger(t.clone());
        }
        for a in &manifest.actions {
            self.register_action(a.clone());
        }
        for q in &manifest.queries {
            self.register_query(q.clone());
        }
    }

    /// Parses a `patina.project.json` string and returns `(BehaviorRegistry, ScriptProjectManifest)`
    /// seeded with `with_patina_defaults()` plus the manifest's vocabulary.
    pub fn from_project_manifest_json(
        manifest_json: &str,
    ) -> Result<(Self, ScriptProjectManifest), serde_json::Error> {
        let manifest: ScriptProjectManifest = serde_json::from_str(manifest_json)?;
        let mut reg = Self::with_patina_defaults();
        reg.apply_project_manifest(&manifest);
        Ok((reg, manifest))
    }

    /// Registers a trigger descriptor before `freeze()`. Duplicate IDs record a diagnostic naming both sites.
    pub fn register_trigger(&mut self, desc: TriggerDescriptor) {
        if self.frozen {
            return;
        }
        if let Some(prev) = self.triggers.get(&desc.id) {
            self.registration_errors.push(ScriptDiagnostic {
                code: "PS0101".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Duplicate trigger `{}`", desc.id),
                message: format!(
                    "Trigger `{}` was registered by `{}` and again by `{}`.",
                    desc.id, prev.registered_by, desc.registered_by
                ),
                span: Span::default(),
                quick_fix: None,
            });
            return;
        }
        if let Some(alias) = &desc.alias {
            self.trigger_aliases.insert(alias.clone(), desc.id.clone());
        }
        self.triggers.insert(desc.id.clone(), desc);
    }

    /// Registers a pure query descriptor before `freeze()`.
    pub fn register_query(&mut self, desc: QueryDescriptor) {
        if self.frozen {
            return;
        }
        if let Some(prev) = self.queries.get(&desc.id) {
            self.registration_errors.push(ScriptDiagnostic {
                code: "PS0101".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Duplicate query `{}`", desc.id),
                message: format!(
                    "Query `{}` was registered by `{}` and again by `{}`.",
                    desc.id, prev.registered_by, desc.registered_by
                ),
                span: Span::default(),
                quick_fix: None,
            });
            return;
        }
        self.queries.insert(desc.id.clone(), desc);
    }

    /// Registers an action descriptor before `freeze()`.
    pub fn register_action(&mut self, desc: ActionDescriptor) {
        if self.frozen {
            return;
        }
        if let Some(prev) = self.actions.get(&desc.id) {
            self.registration_errors.push(ScriptDiagnostic {
                code: "PS0101".to_owned(),
                severity: DiagnosticSeverity::Error,
                title: format!("Duplicate action `{}`", desc.id),
                message: format!(
                    "Action `{}` was registered by `{}` and again by `{}`.",
                    desc.id, prev.registered_by, desc.registered_by
                ),
                span: Span::default(),
                quick_fix: None,
            });
            return;
        }
        self.actions.insert(desc.id.clone(), desc);
    }

    /// Freezes the registry prior to compilation.
    pub fn freeze(&mut self) {
        self.frozen = true;
    }

    /// Whether `freeze()` has been called.
    pub fn is_frozen(&self) -> bool {
        self.frozen
    }

    /// Registration-time duplicate/conflict diagnostics.
    pub fn registration_diagnostics(&self) -> &[ScriptDiagnostic] {
        &self.registration_errors
    }

    /// Resolves a trigger name or built-in alias (`"interact"` -> `"patina.interact"`).
    pub fn resolve_trigger(&self, name: &str) -> Option<&TriggerDescriptor> {
        if let Some(t) = self.triggers.get(name) {
            return Some(t);
        }
        let target = self.trigger_aliases.get(name)?;
        self.triggers.get(target)
    }

    /// Looks up a registered pure query by qualified ID.
    pub fn query(&self, id: &str) -> Option<&QueryDescriptor> {
        self.queries.get(id)
    }

    /// Looks up a registered action by qualified ID.
    pub fn action(&self, id: &str) -> Option<&ActionDescriptor> {
        self.actions.get(id)
    }

    /// Iterates all registered actions.
    pub fn actions(&self) -> impl Iterator<Item = &ActionDescriptor> {
        self.actions.values()
    }

    /// Iterates all registered queries.
    pub fn queries(&self) -> impl Iterator<Item = &QueryDescriptor> {
        self.queries.values()
    }

    /// Iterates all registered triggers.
    pub fn triggers(&self) -> impl Iterator<Item = &TriggerDescriptor> {
        self.triggers.values()
    }

    /// Deterministic 64-bit schema fingerprint covering all registered triggers, queries, and actions.
    pub fn schema_hash(&self) -> u64 {
        self.hash_signatures(|_| true)
    }

    /// Keep earlier checkpoints and replays readable when a new built-in
    /// query is installed. The compiler supplies resolved calls, so comments
    /// and string literals cannot opt a script into a new signature.
    pub(crate) fn artifact_schema_hash(&self, used_queries: &BTreeSet<&str>) -> u64 {
        self.hash_signatures(|id| !self.additive_queries.contains(id) || used_queries.contains(id))
    }

    fn hash_signatures(&self, include_query: impl Fn(&str) -> bool) -> u64 {
        // FNV-1a over a framed encoding: every string is preceded by its byte length and every
        // list by its count, both as little-endian `u64` (pointer-width hard rule 6), so
        // `x`,`Int` and `xInt` cannot hash alike.
        let mut h = 0xcbf29ce484222325u64;
        let mut bytes = |data: &[u8]| {
            for &b in data {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        let count = |n: usize| u64::try_from(n).unwrap_or(u64::MAX).to_le_bytes();
        let mut feed = |s: &str| {
            bytes(&count(s.len()));
            bytes(s.as_bytes());
        };
        let access = |a: AccessFootprint| match a {
            AccessFootprint::InstanceOnly => "instance",
            AccessFootprint::SharedWorld => "shared",
        };
        let params = |feed: &mut dyn FnMut(&str), list: &[ParamSpec]| {
            feed(&list.len().to_string());
            for p in list {
                feed(&p.name);
                feed(&p.ty.display_name());
            }
        };
        for t in self.triggers.values() {
            feed("T");
            feed(&t.id);
            params(&mut feed, &t.params);
        }
        for q in self.queries.values().filter(|q| include_query(&q.id)) {
            feed("Q");
            feed(&q.id);
            feed(&q.return_type.display_name());
            feed(access(q.access));
            params(&mut feed, &q.params);
        }
        for a in self.actions.values() {
            feed("A");
            feed(&a.id);
            feed(access(a.access));
            params(&mut feed, &a.params);
        }
        h
    }

    /// Builds the complete offline searchable manual (`F1` / `Ctrl+F1`) combining language reference & registered APIs.
    pub fn offline_manual(&self) -> Vec<ManualEntry> {
        let mut entries = vec![
            ManualEntry {
                symbol: "say".to_owned(),
                kind_badge: "Action".to_owned(),
                breadcrumb: "Patina Script > Actions > say".to_owned(),
                summary: "Shows a line of dialogue to one player. The next line of your script runs straight away.".to_owned(),
                signature: "say <text> to <player>".to_owned(),
                equivalent_call: Some("do patina.show_dialogue(text: greeting, to: player)".to_owned()),
                params: vec![
                    ("text".to_owned(), "Text".to_owned(), "What to show, up to 200 characters.".to_owned()),
                    ("player".to_owned(), "Entity".to_owned(), "Who sees it. Usually the player from the event.".to_owned()),
                ],
                example_pscript: "object Guide\n  on interact(player)\n    say \"Lovely weather for a walk!\" to player\n  end\nend\n".to_owned(),
                provider: "patina.core 0.1".to_owned(),
            },
            ManualEntry {
                symbol: "on interact".to_owned(),
                kind_badge: "Trigger".to_owned(),
                breadcrumb: "Patina Script > Events > on interact".to_owned(),
                summary: "Runs when a player interacts with this character or object on an authoritative fixed tick.".to_owned(),
                signature: "on interact(player)\n  ...\nend".to_owned(),
                equivalent_call: Some("on patina.interact(player)".to_owned()),
                params: vec![(
                    "player".to_owned(),
                    "Entity".to_owned(),
                    "The player who interacted with `self`.".to_owned(),
                )],
                example_pscript: "object Guide\n  state greeted: Bool = false\n\n  on interact(player)\n    if not greeted\n      say \"Welcome to the valley!\" to player\n      set greeted = true\n    else\n      say \"The bridge is east of here.\" to player\n    end\n  end\nend\n".to_owned(),
                provider: "patina.core 0.1".to_owned(),
            },
            ManualEntry {
                symbol: "state".to_owned(),
                kind_badge: "Keyword".to_owned(),
                breadcrumb: "Patina Script > Declarations > state".to_owned(),
                summary: "Declares a persistent per-instance field saved across checkpoints and sessions.".to_owned(),
                signature: "state <name>: <Type> = <default>".to_owned(),
                equivalent_call: None,
                params: vec![(
                    "default".to_owned(),
                    "Bool | Int | Text | Tile | Asset".to_owned(),
                    "Compile-time constant initial value for each placed instance.".to_owned(),
                )],
                example_pscript: "object Guide\n  state greeted: Bool = false\n\n  on interact(player)\n    set greeted = true\n    say \"I will remember you!\" to player\n  end\nend\n".to_owned(),
                provider: "patina.lang 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "param".to_owned(),
                kind_badge: "Keyword".to_owned(),
                breadcrumb: "Patina Script > Declarations > param".to_owned(),
                summary: "Declares a read-only parameter exposed in Patina Studio's Inspector per placed instance.".to_owned(),
                signature: "param <name>: <Type> = <default>".to_owned(),
                equivalent_call: None,
                params: vec![],
                example_pscript: "object Guide\n  param greeting: Text = \"Welcome to Meadowbrook!\"\n\n  on interact(player)\n    say greeting to player\n  end\nend\n".to_owned(),
                provider: "patina.lang 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "if".to_owned(),
                kind_badge: "Keyword".to_owned(),
                breadcrumb: "Patina Script > Control Flow > if ... else".to_owned(),
                summary: "Branches on a `Bool` expression without implicit truthiness.".to_owned(),
                signature: "if <condition>\n  ...\nelse\n  ...\nend".to_owned(),
                equivalent_call: None,
                params: vec![],
                example_pscript: "object Guide\n  state visited: Bool = false\n  on interact(player)\n    if not visited\n      say \"First visit!\" to player\n      set visited = true\n    else\n      say \"Welcome back!\" to player\n    end\n  end\nend\n".to_owned(),
                provider: "patina.lang 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Gated 3v3 Trial".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Gated 3v3 Trial".to_owned(),
                summary: "Steward-style gated 3v3 trial: gate on chain + free roam (never items/coins), require 3 companions, fix 3 non-scaled slots (excluding 1 rare species), check won flag BEFORE reward grant, and keep losses safe.".to_owned(),
                signature: "object StewardTrial\n  # 1. Gate chain + free roam\n  # 2. Refuse if party_size < 3\n  # 3. Fixed 3-slot roster (exclude 1 rare)\n  # 4. Check trial_won before reward grant\n  # 5. Safe loss & unlimited retry\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("chain_done".to_owned(), "Bool".to_owned(), "True once the prerequisite quest chain is complete.".to_owned()),
                    ("free_roam_open".to_owned(), "Bool".to_owned(), "True once local free roam is unlocked.".to_owned()),
                    ("party_size".to_owned(), "Int".to_owned(), "Active companion count; refuses cleanly below 3.".to_owned()),
                ],
                example_pscript: crate::cards::STEWARD_TRIAL_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Seen-Based Ledger".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Seen-Based Ledger".to_owned(),
                summary: "Seen-based zone milestone ledger: records one witnessed entry per zone [1..4] at the ledger station after free roam opens and sets a completion flag without requiring a payout.".to_owned(),
                signature: "object MilestoneLedger\n  param zones_total: Int = 4\n  state zones_seen: Int = 0\n  state ledger_complete: Bool = false\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("free_roam_open".to_owned(), "Bool".to_owned(), "Requires free roam before stamping zone milestones.".to_owned()),
                    ("zones_total".to_owned(), "Int".to_owned(), "Number of zone SEEN entries needed to complete the ledger.".to_owned()),
                ],
                example_pscript: crate::cards::MILESTONE_LEDGER_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Approach Road Tease".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Approach Road Tease".to_owned(),
                summary: "Tease-and-return approach road: gate on a seen flag (never items/coins), give Ledger-complete priority so lines never stack, emit one tease per talk, exclude one unrevealed species, and grant zero rewards or flags.".to_owned(),
                signature: "object ApproachAnchor\n  # 1. Gate on seen_gate first\n  # 2. Ledger-complete priority (never stack)\n  # 3. One tease line per talk; exclude 1 rare\n  # 4. Walk back reuses rest point; 0 rewards\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("seen_gate".to_owned(), "Bool".to_owned(), "True once the prerequisite epilogue/seen flag is set.".to_owned()),
                    ("ledger_complete".to_owned(), "Bool".to_owned(), "When true, takes priority over tease lines.".to_owned()),
                    ("approach_walked".to_owned(), "Bool".to_owned(), "True on return after walking the approach road.".to_owned()),
                ],
                example_pscript: crate::cards::APPROACH_ANCHOR_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: 3-Line Signpost Cycle".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > 3-Line Signpost Cycle".to_owned(),
                summary: "Turn-back signpost cycle: rotates three lines in order (way back, single rest point, unopened area beyond) and loops cleanly without granting flags, items, or portals.".to_owned(),
                signature: "object ApproachSignpost\n  # Click 1: way back   Click 2: single rest point\n  # Click 3: [future area]: beyond, unopened.\n  state click_step: Int = 0\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("seen_gate".to_owned(), "Bool".to_owned(), "Shows full 3-line approach cycle once seen_gate is set.".to_owned()),
                ],
                example_pscript: crate::cards::APPROACH_SIGNPOST_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Supply Counter (Coin-Checked)".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Supply Counter (Coin-Checked)".to_owned(),
                summary: "Copy the SupplyCounter template, fill [brackets], set solo_price and bundle_price as params, map host [balance] and [grant action], press F5 Play, and test at balance = price - 1, price, and price + 1. Only the last two may spend; balance < price changes 0 coins, 0 goods, and 0 flags.".to_owned(),
                signature: "object SupplyCounter\n  # 1. Stock first (stock 0 refuses, 0 spent)\n  # 2. Coin check (balance < price changes nothing)\n  # 3. Spend + grant together (bundle all-or-nothing)\n  # Boundary check: price - 1, price, price + 1\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("solo_price".to_owned(), "Int".to_owned(), "Price for one solo good; re-price in Inspector.".to_owned()),
                    ("bundle_price".to_owned(), "Int".to_owned(), "Single bundle price below the sum of solo prices.".to_owned()),
                    ("buyer_balance".to_owned(), "Int".to_owned(), "Host [balance] preview value (test price - 1, price, price + 1).".to_owned()),
                    ("stock_count".to_owned(), "Int".to_owned(), "Available stock checked before any coin check.".to_owned()),
                ],
                example_pscript: crate::cards::SUPPLY_COUNTER_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Rest Waystation (No-Cost Rest)".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Rest Waystation (No-Cost Rest)".to_owned(),
                summary: "Copy the RestWaystation template, fill [brackets], map the host [rest action], press F5 Play, then test rest, rest again, and decline. Rest costs nothing, gates on nothing, and quest state reads identical after all three.".to_owned(),
                signature: "object RestWaystation\n  # Free rest: no coin gate, no item gate, 0 quest flags\n  # Test: rest, rest again, and decline_rest = true\n  state rested_here: Bool = false\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("decline_rest".to_owned(), "Bool".to_owned(), "When true, declines rest and changes nothing at all.".to_owned()),
                ],
                example_pscript: crate::cards::REST_WAYSTATION_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Party / Roster Gate".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Party / Roster Gate".to_owned(),
                summary: "Safe-hub roster fixture (ledger, bunk board, or locker wall) with 8 Inspector fields (gate_name, party_name, storage_name, page_name, party_limit, open_key, inspect_key, lead_rule_line) and 3 beats: 1. two-pane open, 2. atomic swap with 0-side-effect full-party and last-unit guards (storage never heals; no release action; overflow to first page with room), and 3. read-only inspect (status row only when present).".to_owned(),
                signature: "object RosterGate\n  # 8 fields: gate_name, party_name, storage_name, page_name,\n  #   party_limit, open_key, inspect_key, lead_rule_line\n  # Beat 1: open  Beat 2: atomic swap  Beat 3: inspect\n  # Storage never heals; 0 encounters; 0 story flags\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("gate_name".to_owned(), "Text".to_owned(), "Title shown on Beat 1 open (e.g. Roster Ledger).".to_owned()),
                    ("party_limit".to_owned(), "Int".to_owned(), "Max active party units before withdraw refuses or recruit overflows.".to_owned()),
                    ("beat_mode".to_owned(), "Int".to_owned(), "1 = first/repeat open, 2 = atomic swap/guards, 3 = read-only inspect.".to_owned()),
                    ("lead_rule_line".to_owned(), "Text".to_owned(), "Refusal line when a spent unit is asked to take the lead.".to_owned()),
                ],
                example_pscript: crate::cards::ROSTER_GATE_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Reconnect Digest".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Reconnect Digest".to_owned(),
                summary: "Drop-in 'While You Were Away' reconnect digest with fixed 5-section order (1. Needs You oldest-first designated-responder only, 2. Mentions, 3. Progress, 4. World newest-first capped at 5, 5. Resume 'Back to where I left off'), exact-ID search, cursor-safe trail view, partial-sync fallback, and 0 flags or rewards on view.".to_owned(),
                signature: "object ReconnectDigest\n  # Fixed order: 1. Needs You  2. Mentions  3. Progress\n  #   4. World (max 5)  5. Resume: Back to where I left off\n  # Knobs: project_name, world_greeting, world_source_1..5,\n  #   resume_target, accent_color_token\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("project_name".to_owned(), "Text".to_owned(), "Project name shown in the reconnect banner.".to_owned()),
                    ("world_greeting".to_owned(), "Text".to_owned(), "One-line world greeting below While You Were Away.".to_owned()),
                    ("resume_target".to_owned(), "Text".to_owned(), "Last safe moment returned to once by Resume.".to_owned()),
                    ("accent_color_token".to_owned(), "Text".to_owned(), "Theme accent token (layout and section order stay fixed).".to_owned()),
                ],
                example_pscript: crate::cards::RECONNECT_DIGEST_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Errand / Notice Board".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Errand / Notice Board".to_owned(),
                summary: "Reusable Errand / Notice Board recipe: board object, offer/accept/return states, and read-only log line out. Reading the board or log sets 0 flags, grants 0 rewards, and starts 0 timers; accepting an errand is the only board action that sets a flag, and the done flag is checked first so repeat turn-ins grant nothing.".to_owned(),
                signature: "object ErrandNoticeBoard\n  # Shape: board object, offer/accept/return states, log line out\n  # Read-only on interact and read_log: 0 flags, 0 rewards\n  # Done flag checked first: 1x completion, 0 repeat rewards\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("board_title".to_owned(), "Text".to_owned(), "Header shown when inspecting the notice board.".to_owned()),
                    ("errand_title".to_owned(), "Text".to_owned(), "Short title for the posted errand.".to_owned()),
                    ("log_active_line".to_owned(), "Text".to_owned(), "Read-only ACTIVE log line once accepted.".to_owned()),
                    ("log_done_line".to_owned(), "Text".to_owned(), "Read-only DONE log line after turn-in.".to_owned()),
                ],
                example_pscript: crate::cards::ERRAND_NOTICE_BOARD_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
            ManualEntry {
                symbol: "Recipe: Practice Trial".to_owned(),
                kind_badge: "Recipe".to_owned(),
                breadcrumb: "Patina Script > Recipes > Practice Trial / Tactical Challenge".to_owned(),
                summary: "Reusable Practice Trial / Tactical Challenge recipe: prep check, two staged practice bouts, safe win or loss exit with full entry restore and zero wager or penalty, daily-once clear bonus without permanent lockout, and read-only log line out. Reading the ring or log sets 0 flags, grants 0 rewards, and blocks 0 quests.".to_owned(),
                signature: "object PracticeTrial\n  # Shape: prep check, staged bouts, safe exit, log line out\n  # Safety: 0 wager, 0 penalty, entry health restored win or lose\n  # Daily clear: 1x bonus per cycle, repeatable practice anytime\nend".to_owned(),
                equivalent_call: None,
                params: vec![
                    ("trial_title".to_owned(), "Text".to_owned(), "Header shown when inspecting the practice ring.".to_owned()),
                    ("prep_ready".to_owned(), "Bool".to_owned(), "Whether active squad and pack prep check passed.".to_owned()),
                    ("bout_1_line".to_owned(), "Text".to_owned(), "Prompt shown when Bout 1 of 2 begins.".to_owned()),
                    ("log_clear_line".to_owned(), "Text".to_owned(), "Read-only log line recorded after clearing both bouts.".to_owned()),
                ],
                example_pscript: crate::cards::PRACTICE_TRIAL_TEMPLATE.to_owned(),
                provider: "patina.recipes 1.0".to_owned(),
            },
        ];

        for act in self.actions.values() {
            let sig_args: Vec<String> = act
                .params
                .iter()
                .map(|p| format!("{}: {}", p.name, p.ty.display_name()))
                .collect();
            entries.push(ManualEntry {
                symbol: act.id.clone(),
                kind_badge: "Action".to_owned(),
                breadcrumb: format!("Patina Script > Actions > {}", act.id),
                summary: act.help.clone(),
                signature: format!("do {}({})", act.id, sig_args.join(", ")),
                equivalent_call: None,
                params: act
                    .params
                    .iter()
                    .map(|p| (p.name.clone(), p.ty.display_name(), p.help.clone()))
                    .collect(),
                example_pscript: act.example_pscript.clone(),
                provider: act.provider.clone(),
            });
        }

        for q in self.queries.values() {
            let sig_args: Vec<String> = q
                .params
                .iter()
                .map(|p| format!("{}: {}", p.name, p.ty.display_name()))
                .collect();
            entries.push(ManualEntry {
                symbol: q.id.clone(),
                kind_badge: "Query".to_owned(),
                breadcrumb: format!("Patina Script > Queries > {}", q.id),
                summary: q.help.clone(),
                signature: format!(
                    "{}({}) -> {}",
                    q.id,
                    sig_args.join(", "),
                    q.return_type.display_name()
                ),
                equivalent_call: None,
                params: q
                    .params
                    .iter()
                    .map(|p| (p.name.clone(), p.ty.display_name(), p.help.clone()))
                    .collect(),
                example_pscript: String::new(),
                provider: q.provider.clone(),
            });
        }

        entries
    }
}

/// Computes bounded Levenshtein edit distance to suggest `"Did you mean ...?"` fixes.
pub fn closest_match<'a>(
    needle: &str,
    candidates: impl IntoIterator<Item = &'a str>,
    max_dist: usize,
) -> Option<String> {
    let mut best: Option<(usize, String)> = None;
    for cand in candidates {
        let d = edit_distance(needle, cand);
        if d > 0 && d <= max_dist && best.as_ref().is_none_or(|(b, _)| d < *b) {
            best = Some((d, cand.to_owned()));
        }
    }
    best.map(|(_, s)| s)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bc.len()]
}

#[cfg(test)]
#[test]
fn player_area_only_changes_the_artifacts_that_call_it() {
    let registry = BehaviorRegistry::with_patina_defaults();
    let mut old = registry.clone();
    old.queries.remove(PLAYER_IN_AREA);
    old.additive_queries.clear();
    assert_ne!(registry.schema_hash(), old.schema_hash());
    let compile = |source: &str, reg: &BehaviorRegistry| {
        let result = crate::compile_pscript("test.pscript", source, reg);
        assert!(result.is_ok(), "{:?}", result.diagnostics);
        result.artifact.unwrap()
    };
    let text = "object Story\n  on interact(player)\n    say \"patina.player_in_area\" to player\n  end\nend";
    assert_eq!(
        compile(text, &old).artifact_hash,
        compile(text, &registry).artifact_hash
    );
    let uses = "object Watch\n  proc look(who: Entity)\n    if patina.player_in_area(left: -3, top: -2, right: 2, bottom: 1)\n      say \"here\" to who\n    end\n  end\n  on interact(player)\n    call look(who: player)\n  end\nend";
    let current = compile(uses, &registry);
    assert!(current.handlers.values().all(|h| h.uses_shared_world));
    let mut changed = registry.clone();
    changed.queries.get_mut(PLAYER_IN_AREA).unwrap().access = AccessFootprint::InstanceOnly;
    assert_ne!(current.artifact_hash, compile(uses, &changed).artifact_hash);
    assert_eq!(
        compile(text, &registry).artifact_hash,
        compile(text, &changed).artifact_hash
    );
}
