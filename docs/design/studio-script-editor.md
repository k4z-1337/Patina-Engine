# Scripting inside Patina Studio

This design covers the proposed script editor, debugger and offline manual. Studio should let a first-time creator make a visible change in a scene and give an experienced author a quick route from a runtime failure to its source. E1 already provides registered component and field descriptions, reversible scene edits and an isolated Play-In-Editor world. Script compilation, language services and debugging are additions to that foundation. [E1 SDK decision](../adr/0005-reflection-scene-document-and-editor-sdk.md)

## From a scene to a running script

Select the guide, choose **Add behavior → Talking character**, and edit its greeting. The Inspector shows which entity owns this instance and where its dialogue goes. An empty script and a second example, **Toggle a marker**, are also available from the same picker. Creating and attaching the asset shows its project path and makes the scene attachment undoable. Choosing an existing script attaches another instance and preserves its source. A starter template whose path already holds a script file Studio could not load (not UTF-8 text, unreadable, over the size cap) is refused in validation's words and attaches nothing, rather than putting the template over the file. Once that file is fixed outside Studio, the starter attaches the file's own text, as a Files open loads it.

Open the script beside the viewport. **Play** validates the current draft and starts an isolated preview. Interact with the guide, read the edited greeting, then interact again to see the repeat greeting. **Stop** discards preview changes and returns focus to the edited handler. An author who changes a value and presses Play again can see which revision ran. A failed compile selects the first actionable problem and leaves the draft available for editing. An attached script file Studio could not load (one that is not UTF-8 text, or that export cannot read) is refused with the reason validation gives, which is export's read error (`engine_sprite::project_checks::project_script`; for example "Play didn't start: behaviors/guide.pscript is not UTF-8 text", which export also says word for word; for an unreadable or over-cap file export puts the entity before it), never as missing; a script with no file in the project is missing. A script fixed outside Studio after it failed to load is still missing to Play until the map or project is opened again, or until it is opened from Files, attached by a starter template, or switched to on its Script tab.

## One script, two views

The **Cards** and **Text** views edit one `.pscript` document. Cards displays the event graph. Selecting a call in either view highlights its corresponding expression or node in the other. A graph edit applies a targeted source edit through the shared document model and preserves unrelated formatting and comments. Text changes update the graph after parsing. An incomplete expression remains editable in Text. Cards marks the affected region stale and offers a jump to its source. A valid construct without a graphical editor appears as a source-backed node that opens the exact text.

Track **Draft**, **Saved** and **Running** revisions independently. Save writes the author's draft, including incomplete work. Play requires a successful build. During live editing, a failed build leaves the last-known-good revision running and displays both revisions beside the diagnostic. An eligible replacement takes effect at the runtime's activation boundary. Stopping the preview never overwrites the authored script or scene.

## Editing and navigating

The text view provides line numbers, indentation, folding, find and replace, and keyboard commands discoverable from menus. Completion uses the types in scope and the project's enabled API registry. A call tip highlights the current parameter, its type and its default. Hover or keyboard focus reveals an inferred type or a field's units and allowed range when registered. Go to Definition opens project code or the installed reference page. Find References lists uses across text, graphs and supported scene bindings.

Problems lists severity, file, location and an explanation with a suggested repair when available. Selecting an entry opens the precise span or node, including from the viewport. A project-wide rename previews the definition and each resolved use, grouped by file. Flag ambiguous string references for inspection. Validate the entire change set against current document revisions, apply it as one undoable operation, and preserve all originals if validation or writing fails. An external edit invalidates the preview and offers a refreshed diff.

## Debugging in the preview

A breakpoint belongs to a source location with a corresponding graph highlight. On pause, show the instance, handler, simulation tick and running revision. Step advances to the next source operation. Step Over, Continue and Stop remain available from either view. Locals and read-only watches show typed values for the selected instance. Watches cannot invoke mutating commands. A replaced or removed line leaves a breakpoint visibly unbound until it can be resolved. In a local multiplayer preview, label the authority and each client so the creator can inspect the correct instance.

## The manual ships with Studio

F1 or **Help → Context Help** opens documentation inside Studio at the selected symbol. Package a searchable index for the installed engine, language and enabled plugin versions. Generate signatures, field constraints, availability and deprecations from the same registry used by completion and validation. Plugin authors supply descriptions, examples and related topics alongside their registered symbols. Every result identifies its provider and version. A missing plugin page explains the missing dependency and keeps the script open.

Pair the generated reference with short guides organized by tasks such as attaching a script, responding to input and diagnosing a missing reference. **Run Example** opens a disposable preview with its declared sample assets, limited execution budget and isolated state. The example cannot modify project files or use undeclared host capabilities. **Copy to Project** previews the assets and destinations before import. Both search and execution work from the installed package offline.

## Integration, delivery and acceptance

Use one UI-independent language service for parsing, diagnostics, completion, source mappings, navigation and refactoring. Studio's rendering layer supplies text edits and draws the returned results. The headless host and CLI use the same project snapshot, registry and diagnostic codes for build checks. E1's `UndoStack` remains responsible for supported scene commands. Script editing and cross-file undo need document transactions coordinated with those commands.

The first release includes the ordinary workflow above, keyboard navigation between code, graph, Problems and Help, adjustable type size, and accessible names and textual severity labels. Graph operations also have keyboard-accessible text equivalents. Later releases can add conditional breakpoints, profiler overlays and richer project-wide search after the basic workflow is reliable.

- A new user starting with the bundled example can attach, edit, run and stop it in five minutes using Studio and its installed help.
- Switching views, editing a value and reopening preserves behavior, comments and unrelated text. Undo restores the prior document. An invalid draft survives closing and reopening.
- A Studio build and a CLI build of the same broken project report the same diagnostic code and span. Selecting that error highlights the same operation in Cards and Text.
- A breakpoint hits the expected instance and tick. One step advances one source operation. Inspecting a watch leaves the state unchanged. An unsuccessful reload keeps the previous revision running.
- With the network disabled, keyboard-only users can find a plugin symbol, open matching versioned help, run its example and return to the original selection. The project files remain byte-identical.
- A rename spanning a script and scene binding either updates both or preserves both. An external change between preview and apply produces a fresh diff and keeps the external edit.
