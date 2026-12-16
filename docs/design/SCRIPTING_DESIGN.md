# Patina Script

**Design for implementation.** Patina Script is the proposed game-authoring language for Patina Studio. A creator can build an interaction with visual cards, switch to text to extend it, and return to the cards. Both views edit the same `.pscript` asset. The engine, editor and games can continue to provide native systems as Rust plugins.

The first vertical slice is a talking NPC. A first-time user should be able to place one, give it two different greetings, press Play, and discover why the second greeting appears. This document defines the language and the acceptance criteria. The current engine already supplies scenes, component registration, fixed ticks and isolated preview worlds. The script compiler, runner and editor integration are new work.

## The first five minutes

1. Open the sample scene, select the guide, and choose **Add behavior → Talking character**.
2. Studio shows **When someone interacts**, a **First greeting?** condition, and editable **Say** cards. Change the greeting in place.
3. Press **Play**, walk to the guide, and interact twice. The first greeting appears once, followed by the repeat greeting. **Stop** restores the authoring scene.
4. Choose **Text** to see the full behavior. Selecting an action in either view selects the same action in the other. The Inspector describes each argument and offers entity and asset pickers.

```text
object Guide
  state greeted: Bool = false

  on interact(player)
    if not greeted
      say "Welcome to the valley!" to player
      set greeted = true
    else
      say "The bridge is east of here." to player
    end
  end
end
```

Each guide instance has its own `greeted` field. This example remembers whether **anyone** has spoken to that guide. A per-player quest uses player-owned progress through a game action. Dialogue goes to the player who interacted. The game registers the input binding and verifies who can interact with which entity.

## Authoring contract

A UTF-8 `.pscript` file contains one object logic type, `object Name ... end`; only comments and blank lines may follow its `end`, and the compiler reports anything else as a syntax error. One UTF-8 byte order mark at the very start of the file, as some editors save one, is not part of the script: the file means and compiles as it would without it (its artifact hash, which covers the source's bytes as for any byte change, differs), spans stay byte offsets into the text as given, and the mark takes no column. A mark anywhere else is an unexpected character. A directory can contain a reusable package of types. It is the source of truth under version control. Cards operate on its syntax tree and write a minimal edit. Preserve comments and unaffected formatting. Text editors may save incomplete text for later. Play and export use a successfully compiled revision. The project format declares the language major version. The compiler rejects an unsupported major with a migration diagnostic.

One source feeds three stages: parse with byte spans and line/column locations, type-check against the project's registry, then lower to a versioned, typed instruction representation. Ship source maps with development builds. Cache a compiled artifact by its source, language major, compiler version/options, registry signatures, package lock and the transitive content hashes of linked dependencies. Editing a parent procedure invalidates each dependent artifact even if its public signature stays the same. Independent visual graphs and Rhai source are outside the v1 file contract. Patina owns the grammar and evaluator, which keeps card/text round-tripping and behavior consistent across targets.

Attach an asset through a proposed registered component, `patina.behavior`, with a project-relative asset reference and optional typed parameter overrides. For example, an existing scene entity's `components` map can contain the following entry.

```json
{
  "patina.behavior": {
    "asset": "behaviors/guide.pscript"
  }
}
```

### Parameter overrides

Studio's Inspector and MCP's `component.set` edit the registered `patina.behavior.params` object through the shared commands. Its values are booleans, whole numbers or text. Each key selects a parameter by stable ID first, then by authored name. If both keys select the same parameter, both values must match its type and the stable ID wins.

For example, suppose `speed` was renamed to `velocity` and kept `@id("speed")`. A new parameter named `speed` has `@id("enabled")`. In `"params": {"speed": 7, "enabled": true}`, the first key sets `velocity` and the second sets the new `speed` parameter.

Studio's Problems panel and MCP's `scene_validate` report `scene.script_param_shadowed` once per reused name in an attached script, even before you add an override. The warning names both parameters and the stable ID to use. Play and export still work. No value is rewritten. An unknown key or a value of the wrong type still blocks Play and export with `scene.script_param_unknown` or `scene.script_param_invalid` on the affected entity.

Use the current `EntityRecord.components` and prefab overrides. Resolve scene references through `SceneEntityId` and the instantiated scene mapping. Persist stable authoring IDs and asset references. ECS handles, operating-system paths and process-specific type IDs stay inside their own runtime. Validate that the referenced behavior exists, compiles, and matches any exposed parameters before export.

## Objects, reusable procedures and player commands

Patina borrows three ideas from Dream Maker: browsing a tree of object types, defining a reusable procedure on a type, and exposing a player command as a verb on an object. Studio makes the distinction visible: **Types** shows reusable definitions; **Scene** shows placed instances. Selecting a bench in the map can take the creator to its type, inherited actions or just its local property overrides. [Dream Maker guide](https://secure.byond.com/docs/guide/contents2.html) · [Object verbs](https://secure.byond.com/docs/guide/chap04.html)

Here are two assets from a project that reuses a character toolkit. Each code block is one file.

```text
module village.characters
object Villager
  param greeting: Text = "Hello."

  proc welcome(player: Entity)
    say greeting to player
  end

  verb talk(player: Entity) label "Talk"
    require world.can_interact(actor: player, target: self)
    call welcome(player: player)
  end
end
```

```text
module village.story
import village.characters.Villager

object BridgeGuide extends Villager
  override proc welcome(player: Entity)
    say "The bridge is open today." to player
  end
end
```

A placed BridgeGuide inherits **Talk** and dispatches to its own `welcome`. The host binds the initiating player from the input session. The same predicate governs whether Studio offers the verb and whether the authority executes it on receipt. Clients send a target ID, verb ID and ordinary argument values. They do not choose the initiating actor. Input mapping chooses one route for an interaction: either the generic interaction event or the chosen verb. A default verb replaces that mapping for its target so one button press calls one handler.

Object types have single inheritance. A parent is found by its module-qualified name, then an explicit `import`, then its bare object name, and must name exactly one file: two files may declare the same object name, but an `extends` that cannot tell them apart is an error naming both files. Require matching signatures and explicit `override` on inherited procs or verbs. A `call super.welcome(...)` invokes the immediate parent implementation. Flatten inherited descriptors during linking; reject cycles and ambiguous imported names. State defaults are copied per instance. A child can write `override param greeting: Text = "Hello again."` to change an inherited default, retaining its type and stable ID. Resolve each parameter independently from inherited defaults through the derived type, prefab and finally placed-instance overrides. The behavior adapter merges parameter entries by stable ID and preserves unrelated entries. Scene placement, parenting and transforms remain under the scene SDK. An `extends` relationship has no spatial meaning.

The optional `module` header names a stable project namespace; a template supplies the project namespace when it is omitted. Expose types by qualified name; imports bring a type into local scope. A package manifest records its stable package ID, public modules, version and required action signatures. The build locks dependency versions. Construct a package dependency graph, reject cycles, report missing dependencies at the import, and retain the prior valid revision. A map creator can use a package through the Inspector without writing imports. Normal imports load bundled project content and never fetch arbitrary code during a game.

## Language v1

Keywords use lowercase ASCII. Identifiers use ASCII letters, digits and underscores, beginning with a letter or underscore. Names are case-sensitive. Strings hold Unicode text and support JSON string escapes. A newline ends a statement. Indentation communicates structure to the reader; explicit `end` closes blocks. `#` begins a line comment outside a string. Studio supplies closing keywords and indentation.

```ebnf
asset     = [ "module" qualified_name NL ] { "import" qualified_name NL }
            "object" name [ "extends" qualified_name ] NL
            { declaration | signal | handler | procedure | verb } "end" NL? ;
declaration = [ id_annotation NL ] ("state" | [ "override" ] "param") name ":" type "=" constant NL ;
signal    = [ id_annotation NL ] "signal" name "(" [ typed_parameters ] ")" NL ;
handler   = [ id_annotation NL ] "on" trigger "(" [ names ] ")" NL statements "end" NL ;
procedure = [ "override" ] "proc" name "(" [ typed_parameters ] ")" [ "->" type ]
            NL statements "end" NL ;
verb      = [ "override" ] "verb" name "(" typed_parameters ")" "label" string NL
            "require" expression NL statements "end" NL ;
typed_parameters = name ":" type { "," name ":" type } ;
statements = { simple NL | "repeat" expression NL statements "end" NL
             | "if" expression NL statements
               [ "else" NL statements ] "end" NL } ;
simple    = "let" name "=" expression | "set" name "=" expression
          | "say" expression "to" expression
          | ("do" | "call") qualified_name "(" [ named_arguments ] ")" | "return" [ expression ]
          | "after" expression "ticks" "emit" trigger "(" [ named_arguments ] ")" ;
id_annotation = "@id" "(" string ")" ;
names = name { "," name } ;
named_arguments = name ":" expression { "," name ":" expression } ;
qualified_name = name { "." name } ;
trigger = qualified_name ;
```

The initial types are `Bool`, signed 64-bit `Int`, `Text`, `Entity`, `Tile` (signed i32 pair) and registry-typed asset references. Persistable `state` defaults and editable `param` defaults are compile-time constants; v1 supports Bool, Int, Text, Tile and asset defaults. `Entity` is an event-scoped reference. `self` is the current behavior's entity. Parameters are read-only at runtime. `let` creates a block-local binding whose type is inferred. `set` updates a declared state field of the same type. Unknown names, shadowed names and implicit numeric/text conversions are diagnostics.

Expressions support literals, named values, parentheses, value-returning pure script procedures and registry queries with named arguments, checked integer arithmetic, comparisons and short-circuit boolean operations. In increasing precedence the operators are `or`, `and`, equality, ordered comparisons, addition/subtraction, multiplication/division/remainder, then unary `not`/minus. A group, `( expression )`, an argument or parameter list (a handler's names included), an `@id("…")` annotation or an `asset("…")` constant left without its `)` is a PS0001 "Expected `)`" error where the `)` was expected (where what it holds is missing or not understood, that is told instead). An `@id` annotation whose string has no `(` before it is a PS0001 "Expected `(`" error at its string. An asset type left without its `>` (`Asset<Key`) is a PS0001 "Expected `>`" error where the `>` was expected. An asset type's `>` may be written against the `=` after it (`Asset<Key>= …`, which the lexer would otherwise read as `>=`): it is read as the `>` and the `=`, as if written apart, while a `>=` in an expression stays a comparison. An annotation with no member on the lines below it, meeting the object's `end` or the file's end instead, is a PS0001 "Expected declaration after annotation" error there; that `end` still closes the object. An annotation with no name, a bare `@` where a declaration may start, is a PS0001 "Expected annotation name" error where its name was expected, told once, and the rest of its line is skipped. Binary arithmetic is left-associative. Comparisons cannot be chained. Integer division truncates toward zero. Division by zero and arithmetic overflow fail the invocation with a source location. Text equality is ordinal. Write `score(player: self)` to call a pure procedure on this object and a registered qualified name such as `inventory.count(owner: self)` for a registry query. Reserve `super.` for an inherited procedure. A registry query must have a namespace. A card can represent every v1 expression.

`interact(player)` is the built-in trigger alias for `patina.interact`, with one `Entity` parameter. `say text to player` lowers to exactly the same registered action as `do patina.show_dialogue(text: text, to: player)`. It queues a dialogue cue and completes. A game that needs a choice resumes on a separate dialogue-result event. `after n ticks emit ...` schedules an explicitly declared trigger on the same behavior instance, with checked, serializable arguments. The delay must be at least one; the due tick must fit in a u64. Timer arguments and state may store stable authored references when supported by a registered type. Reject transient entity references in a timer payload at compile time. Each locally declared `signal` supplies a typed event signature for scheduled handlers. For example, a behavior can declare `signal close_gate()`, schedule `after 30 ticks emit close_gate()` and implement `on close_gate()`. Only the authority delivers that internal signal. In the first release, a timer may hold typed scalar values, tiles and durable asset references; a stale target instance cancels the timer.

`repeat n` evaluates a nonnegative Int once, charges each iteration against the invocation budget, and allows finite iteration without an implicit frame delay. A proc without a result can stage effects through `call`. A proc with a declared result can be used in an expression, must return a value on all paths and is checked for purity transitively. Calls share one transaction, instruction budget and call-depth limit. Public verbs declare the initiating Entity as their first parameter. Studio generates controls for additional typed arguments. Registry action names and script procs occupy separate namespaces.

A scheduled signal keeps its argument keys from the declaration. With `signal toll(times: Int)`, the call `after 3 ticks emit toll(times: 2)` delivers 2 to `n` in `on toll(n)`. Arguments bind to handler locals by declaration order, even when a call supplies named values in reverse order. A pending timer survives renaming those locals. Changing the stored argument names, types or count requires migration. Use unique parameter names and keep signal names distinct from registered triggers and aliases. Invalid payloads fail before a handler can write state.

The parser treats comments and blank lines as trivia and accepts a final line with or without a newline. A diagnostic's line and column count a comment's characters as any text's (one column per character, none for `\r`), so one at the end of a line or file that ends in a comment is placed after the comment, where its bytes are. Where a backslash inside a text is followed by a line break (not one of JSON's escapes; whether to refuse it is undecided), that break is still counted as a line break, so what follows it is placed on the line its bytes are on. Tile constants use `tile(x: -2, y: 4)`: `x` and `y` each exactly once, as whole numbers in the `i32` range; anything else is a PS0001 error. A handler may write its parameters' types (`on interact(player: Entity)`); the trigger decides them, so a different type is a PS0104 error with a quick fix. Asset constants use `asset("project/relative/path")`; the declaration or descriptor supplies the required asset kind. Argument names are unique and their order in a call has no effect on binding. Evaluate argument expressions in source order. Unregistered engine callbacks, implicit global state and type inference across module boundaries are outside the first language version.

## The plugin interface

Use a game-agnostic `BehaviorRegistry`. A descriptor supplies a stable, namespaced ID, kind (trigger, pure query or action), argument names and types, optional return type for queries, display label, help text and execution authority. Reuse Inspector field hints where appropriate. Freeze the registry before compiling a project. Reject duplicate IDs and incompatible signatures with both registration sites in the diagnostic.

| Kind | Example | Contract |
| --- | --- | --- |
| Trigger | `patina.interact(player: Entity)` | The host delivers a validated event to a particular instance. |
| Query | `inventory.has_key(owner: Entity, key: Asset<Key>) → Bool` | Reads the current invocation view. No side effects. |
| Action | `patina.show_dialogue(text: Text, to: Entity)` | Validates arguments and stages a recipient-scoped cue. |
| Action | `patina.camera_shake(to: Entity, preset: Text)` | Stages a recipient-scoped camera cue (presentation only). Preset names one of the scene's `camera_shakes`. The host's per-recipient rate limit drops extra cues at commit without rolling anything back. |
| Action | `patina.destruction_damage(entity: Entity, x: Int, y: Int, kind: Text, amount: Int)` | Stages a hit on a destructible (shared world). The host lands it through the destruction runtime, as Studio's Hit in Play and MCP's `debug_session` hit do. Positions are whole world pixels and the amount whole joules, both up to 2^24. At most 8 land per script tick. Refusals are reported with a code and change nothing; a game built without destruction reports every hit (`destruction.not_built`). See `docs/destruction.md`. |
| Game action | `game.open_door(door: Entity)` | Stages a typed domain command. The game supplies its validation and effect. |

Studio generates cards, autocomplete, pickers and diagnostics from these descriptors. A Rust project registers additional triggers, queries and actions through its normal plugin setup. The script runner receives a narrow context with staged state, queries and commands. Scripts cannot access arbitrary Rust objects. Expensive host actions must meter their work or enqueue bounded game jobs. An asset loader supplies project-bundled sources on web and desktop.

## Scene hosts

After a game menu closes, scripts in desktop Studio Play and in an exported game can read
the text it kept. Use the page ID and the text input ID, both of type `Text`.

```text
object Greeter
  on interact(player)
    if patina.has_menu_answer(page: "welcome", key: "name")
      say patina.menu_answer(page: "welcome", key: "name") to player
    else
      say "Welcome, traveler!" to player
    end
  end
end
```

`patina.has_menu_answer` returns `Bool`. It is true for a kept value, including a cleared field
or the original default kept on leaving a page. `patina.menu_answer` returns the exact kept
`Text`. Before the first close, without a menu, or for a missing page, key or answer, the
queries return false and empty text. Both are read-only `SharedWorld` queries. They cannot
change the menu or read an edit in progress. Search for `menu_answer` in the Studio manual
or through MCP `docs_search` to see both signatures.

Studio's Play and the exported game (`authored_scene`) host scene scripts. Each committed tick goes through the same shared code:
- **Lines:** `say` lines are shown.
- **Tweens:** `engine_script::tween::step` advances tweens once per script tick, on entities with `engine.tweens`.
- **Hits:** `engine_destruction_2d::runtime::land_script_hits` lands destructible hits.
- **Reports:** `engine_script::unplayed::not_played` names everything else once per occurrence, in a fixed order, with a stable code. Studio logs these and keeps the last 64; the game prints them.

A camera shake names one of the scene's camera shakes, the scene property `camera_shakes` (kicks and rumbles, edited in Studio's Inspector or through MCP's scene property edits). Studio Play and the exported game step `engine_script::camera::SceneCamera` once per script tick. With the same preference, both hosts show the same offset after the same tick. The offset moves only the view. A shake to anyone but the player, or a name the scene does not have, is reported (`script.camera_not_played`) with the reason.

Windowed Studio and the exported desktop or web player sample the OS or browser preference at startup. A reduced-motion request turns off scripted shakes. A valid shake then produces one `script.camera_not_played` report with the reason `shake preset "tremor" suppressed by reduced motion` for a preset named `tremor`. It produces no shake-start log. Script ticks, checkpoints and replay digests are unchanged. An unknown preference leaves shakes at full strength. Headless Studio and native `--smoke-ticks` runs use full strength regardless of local settings. Standalone MCP captures do not query the desktop. The MCP viewport attached to a running Studio reports the displayed camera centre, including any shake Studio shows.

Haptic patterns are game data: the scene hosts have no pattern library to resolve them, so they report them (`script.haptic_not_played`) and never guess. A game with its own entry point plays them in its own code; `engine::player_cues::haptics` is that host for haptics. Keyed lines (`show_message`) are shown as their key, because exports carry no message catalog (`script.message_unlocalized`). Run-time errors that roll an invocation back are reported (`script.runtime_error`). A new built-in action must be played by both hosts or reported: `every_built_in_action_is_played_or_reported` fails until it takes a side.

MCP runs no scene scripts. Its `docs_search` lists the script manual.

## Fixed ticks, authority and failure

Keep the compiler, runtime and UI usable independently. The compiler accepts a source snapshot, dependencies and registry schema and returns diagnostics or a typed artifact with its source map. The runtime accepts that artifact, a tick input and a host transaction and returns an ordered effect batch or a diagnostic. Studio's language service consumes the compiler's symbols and spans for both Cards and Text. Game plugins implement the registry callbacks and supply serializable descriptions for tools. None of those three first components should depend on the Studio window or on Keepkin. Exercise the same linked artifact in a headless game and in Studio before adding more syntax.

Install the runner in the game's fixed simulation tick after validated inputs and before presentation extraction. Use the same compiled behavior and call order in local play, dedicated servers and Play-In-Editor. Use a tick-indexed queue for script work; Patina's existing frame-rotated presentation event buffers have a different lifetime.

1. The authority assigns a monotonic sequence to each accepted interaction. Order work by due tick then enqueue sequence. For fan-out, enumerate stable instance IDs in ascending order before allocating sequence numbers. A replay records accepted inputs, revision, seed and their order.
2. Run one handler to completion. Each handler observes prior committed handlers for that tick plus its own staged writes. A successful invocation commits its state, domain commands, RNG advancement, cues and timers together. Validate the whole batch before applying it. A failed invocation discards the batch. An external I/O side effect must consume a committed event afterwards.
3. Commands that generate more script work enqueue it for a subsequent tick. Branches and host calls charge a deterministic work budget. Set limits on source/AST size, reported diagnostics (`MAX_REPORTED_DIAGNOSTICS`, 200 per file, then one `PS0003` that counts the rest), instructions per invocation, timer count, pending events, text length and commands per tick. Validate the limits as part of the project profile; standalone and server use the same profile. Start the sample profile at 10,000 instructions/invocation, 32 nested calls, 64 queued effects/invocation and 256 queued timers/instance; measure workloads before finalizing export defaults. Nesting is capped independently of the profile, because every level is a native stack frame and the web stack is 1 MiB: a file may nest blocks, parentheses, operator-chain steps and `not`/`-` at most `MAX_NESTING_DEPTH` (128) levels (one PS0001 "Script nested too deeply", then parsing stops), and a running handler may nest blocks, expressions and proc calls at most `MAX_VM_NESTING` (256) levels (PS0201, rolled back like any runtime error), whatever its limits. An object may sit at most `MAX_INHERITANCE_DEPTH` (32) `extends` levels below its root object, because each level copies its ancestors' members into the compiled object (one PS0107 "Inheritance chain too deep" on the first object past the cap; cycles and depth are found in one pass). A source may be at most `MAX_SOURCE_BYTES` (16 MiB; one PS0001 "Script too large"), so spans are fixed-width `u32` byte offsets in ASTs, compiled scripts and diagnostics, and the limits in `ExecutionLimits` are `u32`. Resource-limit diagnostics identify the specific cap and source span. Finish accepted backlog in stable order, with scheduled due ticks retained. On exhausted capacity report an explicit diagnostic; never silently discard a required state transition.
4. Multiplayer clients send intents. The authoritative game validates the target and runs the handler once. Committed effects carry a stable delivery identity and recipients. Clients deduplicate deliveries, render cues and return player choices as new intents. Scene previews use a local authoritative simulation. Render frame rate never selects gameplay outcomes.

Host capabilities are opt-in per registry entry. The language has no implicit filesystem, network, wall-clock or process calls. Cosmetic effects can run on a client but only write presentation state. Gameplay randomness comes from an explicitly seeded authority stream; reserve and commit RNG advancement together with the rest of the invocation. Deterministic outcomes must match for native and browser builds.

## Parallel execution with deterministic commits

Native Patina uses workers for asset preparation, compiling/linking independent modules, and independent simulation jobs. Keep windowing, the browser DOM and backend-specific device operations on the threads required by the platform. A compiler job returns a candidate artifact to the editor; only the tick-boundary activation step publishes it.

For authoritative handlers, the single-worker interpreter defines the reference result. Registry entries declare what they read and write, including whether an effect touches shared resources or only the receiving instance. The scheduler may evaluate disjoint handlers against an immutable snapshot on several workers. Track actual read versions and staged writes. Commit in the same order as the reference queue. If an earlier commit invalidates a read, discard the speculative batch and re-evaluate in order. A host action with an unknown access footprint runs on the serial lane. So does any handler that can reach a `SharedWorld` action or query, directly or through the procedures it calls (resolved through the object's overrides); the compiler records this as `uses_shared_world` on handlers and procedures. Per-instance caps such as `max_timers_per_instance` are checked when an invocation is evaluated, against what earlier commits in the tick left queued, so a refused invocation never stages state a later one builds on. Worker completion order, local CPU count and timing cannot change gameplay or consume a random draw twice.

The first release can parallelize asset/compiler work before enabling speculative gameplay handlers. Ship parallel behavior evaluation when the one-, two- and four-worker traces are identical for a two-player shared door, independent NPCs, timer delivery and hot reload. Report measured throughput and tail tick time on named hardware. Browsers without shared-memory support run the same semantics on the main simulation worker; advertise accelerated browser execution only after testing the threaded build and its isolation requirements. [Browser shared-memory requirements](https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/SharedArrayBuffer)

## Saves, editing and diagnostics

Save the behavior asset ID and compiled revision, stable instance ID, persistent typed state, RNG state and pending timers with due tick, handler ID, order and argument values. Save after a committed tick boundary. A timer is consumed once when execution commits or records a terminal error. Reloading a save preserves the timer's original deadline. Despawning an instance cancels its pending timers predictably. A strict restore refuses, before changing anything, a checkpoint missing a declared state or param (`migrate_checkpoint` fills defaults), counters outside 1..=`MAX_CHECKPOINT_COUNTER` (2^62) and a pending timer order never issued. Counter allocation is checked: a commit that would exhaust one rolls back with PS0201 "Delivery counter exhausted" and `schedule_trigger` returns an error.

Both restore and compatible migration check each instance's `write_version` against the same counter range before changing the runtime. A handler that would exceed the limit fails with PS0201 before staging any effects or writes. Hot reload checks all affected instances before migrating the first one. The last committed version remains restorable.

By default a field, local signal or handler's authored name is its stable ID within its declaration kind and behavior. A signal and its handler have distinct roles and may share a name. A renamed field keeps its old ID with `@id("old_name")`. Signal and handler IDs are not implemented yet: Patina finds a signal or handler by its declared name, so `@id` on one has no effect, and the compiler warns with PS0108. As a name is never empty, an empty one, `@id("")`, is a PS0001 "Empty string in `@id(...)`" error at its `""`. Reject duplicate persistent IDs at compile time. New fields take their declared defaults. Renames with preserved IDs retain state. Incompatible types, removed fields with saved values, or removal of a pending timer's handler require a versioned migration or an explicit preview reset. Never silently reset a player's save.

Studio compiles edits against a scratch copy. Parse/type errors keep the last runnable revision active and show the exact line, column and card that failed. It must be obvious when the preview is running an older revision. Install a compatible change at a tick boundary, preserving state and timers. Play forks the unsaved scene **and** its referenced unsaved behaviors. Stop discards runtime state. In multiplayer the authority activates a revision at a recorded tick; a client cannot hot-reload authoritative logic independently.

For example, a misspelled action should produce **Unknown action `patina.show_dialgue`. Did you mean `patina.show_dialogue`?** Selecting it opens the source span or corresponding card. A runtime error includes behavior, instance, tick, trigger and failing action. A creator can pause preview, inspect current state and replay the last interaction. The [Studio code editor and offline manual](studio-script-editor.md) and [map authoring design](studio-map-editor.md) describe the shared language service, embedded help, and spatial tools. Keep diagnostics out of the game's player-facing UI by default.

## Delivery and acceptance

| Milestone | Done when |
| --- | --- |
| **S1. Talk to an NPC** | Open a sample in Studio, add or edit `say`, and see it in Play. Switch between cards and text, undo, save, reopen and run the same behavior. Parse errors point to the original text/card. |
| **S2. Remember and react** | The guide example, a keyed door and a timed spawner use typed state, conditions, plugin actions and timers. Paused/reloaded timers fire exactly once. Saving or previewing never mutates the authoring source unexpectedly. |
| **S3. Ship a project** | Export and run the same assets in native and browser games. A standalone game and two-client authoritative session agree on state and event order. A failed handler commits no partial effects. A migration preserves compatible saves and clearly identifies incompatible ones. |

Antigravity owns compiler, runner and SDK integration. Studio's first controls should use the same compiler as the runtime. Codex owns language decisions and conformance fixtures. Coordinate editor presentation with Claude while preserving the game art and renderer assignments.

The [guide script](../../testdata/patina-script/guide.pscript) and its [four-tick conformance trace](../../testdata/patina-script/guide-trace.json) define the expected result for two placed guides and two players. A repeated request from Alice produces one welcome. Bea then gets the repeat greeting from that guide. When both players talk to the second guide in the same tick, the first arrival gets the welcome and the second gets the repeat greeting.

The fixture lists requests in authority arrival order within each tick. The host maps session to player and deduplicates the pair `(session, sequence)` before delivering `interact(player)` to the target. `expected_greeted` is the complete sorted set of guides whose state is true. `expected_dialogue` lists committed cues in order, with sender and sole recipient. For each tick named in `redeliver_committed_cues_at_ticks`, deliver each committed cue to its client twice with the original delivery ID. The client must display it once.

Run the trace first without interruption. Checkpoint at the specified end of tick, including both the script state and the test host's accepted input cursors. Restore and feed the same remaining requests. Compare state, ordered cues and each player's displayed lines after every tick. Run with the listed worker counts and two logical sessions on both local and server authorities. The transport test harness owns the client delivery history and input cursors. The script itself owns only the guide's persistent field.

The conformance suite must cover dependency invalidation after editing a parent, card/text semantic equivalence, deterministic replay at different render rates, stable ordering of simultaneous interactions, interval/overflow errors, recipient-only cues, duplicate intent/delivery, failed-action rollback, unknown extensions, invalid hot reload, and save/reload with a pending timer. Compare canonical state and ordered effect traces tick by tick. Include a novice usability check: with only the starter project and Studio's labels, a new creator can change a greeting, make the second interaction different, and find a deliberately misspelled action.
