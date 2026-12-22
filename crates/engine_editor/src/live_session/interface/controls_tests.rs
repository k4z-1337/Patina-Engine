//! Real bridges into the shared Studio workspace. Only the host may grant sharing.
use super::{
    Client, FIRST, MAIN, OTHER, StudioState, Value, absent, connect, hosted, json, published,
    request,
};
use crate::state::{StudioTheme, StudioTool};

fn controls(patch: Value) -> Value {
    json!({"op":"viewport.studio","controls":patch})
}

fn with_diagnostics(view: &Value, op: Value, dry_run: bool) -> Value {
    let mut edit = request(view, op, dry_run);
    edit["ops"]
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"op":"viewport.set_diagnostics","mode":"summary"}));
    edit
}

fn actions(client: &mut Client, studio: &mut StudioState) -> Vec<Value> {
    let result = client.rpc(
        studio,
        "tools/call",
        json!({"name":"history_list","arguments":{}}),
    );
    assert_eq!(result["isError"], false, "{result}");
    let history = &result["structuredContent"];
    assert_eq!(history["undo_count"], 0);
    assert_eq!(history["redo_count"], 0);
    history["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["tool"] == "viewport")
        .cloned()
        .collect()
}

fn assert_live_controls(reply: &Value, last_present: &Value) {
    let controls = &reply["studio_controls"];
    let live = &reply["display"]["studio"];
    let drawn = &last_present["display"]["studio"];
    assert_eq!(live["workspace"]["theme"], controls["theme"]);
    assert_eq!(live["selection"]["tool"], controls["tool"]);
    assert_eq!(
        live["viewport"]["diagnostics_mode"],
        reply["diagnostics_mode"]
    );
    assert_eq!(live["frame_id"], drawn["frame_id"]);
    assert_eq!(live["workspace"]["panels"], drawn["workspace"]["panels"]);
    assert_eq!(reply["display"]["stats"], last_present["display"]["stats"]);
}

#[test]
fn start_screen_reports_the_mcp_menu_on_the_frame_that_draws_it() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        studio.execute_command_action(crate::state::CommandAction::OpenStartScreen);
        super::publish(studio, FIRST);
        let mut view = viewer.read(studio);
        let menu_drawn = |reply: &Value| {
            reply["display"]["studio"]["workspace"]["panels"]
                .as_array()
                .unwrap()
                .contains(&json!("mcp"))
        };
        assert!(!menu_drawn(&view));
        for (id, op, open) in [
            (FIRST + 1, controls(json!({"mcp":true})), true),
            (FIRST + 2, json!({"op":"viewport.undo"}), false),
        ] {
            let reply = writer.viewport(studio, request(&view, op, false), true);
            assert_eq!(reply["studio_controls"]["mcp"], open);
            assert_live_controls(&reply, &view);
            assert_eq!(menu_drawn(&reply), !open);

            super::publish(studio, id);
            view = viewer.read(studio);
            let live = &view["display"]["studio"];
            assert_eq!(live["frame_id"], id.to_string());
            assert_eq!(live["workspace"]["surface"], "start");
            assert_eq!(menu_drawn(&view), open);
            assert_eq!(live["mcp"]["shared_map"], MAIN);
        }
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn hosted_workspace_and_diagnostics_preview_commit_and_undo_together() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let cold = viewer.read(studio);
        absent(&cold, MAIN);
        assert_eq!(cold["studio_controls"]["grid"], true);
        for key in [
            "lighting_gizmos",
            "physics_gizmos",
            "rig_gizmos",
            "spline_gizmos",
        ] {
            assert_eq!(
                cold["studio_controls_schema"]["properties"][key]["type"],
                "boolean"
            );
        }
        assert_eq!(
            cold["studio_controls_schema"],
            engine_scene::ComponentRegistry::studio_controls_schema()
        );
        assert!(
            cold["ops_schema"]["items"]["oneOf"]
                .as_array()
                .unwrap()
                .iter()
                .any(|s| s["properties"]["op"]["const"] == "viewport.studio")
        );

        let before = published(studio, &mut viewer, FIRST, MAIN);
        let patch = json!({
            "grid":false,"theme":"light","mcp":true,"tool":"move",
            "lighting_gizmos":true,"physics_gizmos":false,"rig_gizmos":false,"spline_gizmos":false
        });
        let mut proposed = before["studio_controls"].clone();
        for (key, value) in patch.as_object().unwrap() {
            assert_ne!(proposed[key], *value);
            proposed[key] = value.clone();
        }
        let mut edit = with_diagnostics(&before, controls(patch), true);
        let preview = viewer.viewport(studio, edit.clone(), true);
        assert_eq!(preview["studio_controls"], proposed);
        assert_eq!(preview["diagnostics_mode"], "summary");
        for key in ["view_revision", "revision", "audit"] {
            assert_eq!(preview[key], before[key]);
        }
        // Serving a preview advances the host counters independently of the display.
        let mut seen = before["display"].clone();
        let mut shown = preview["display"].clone();
        for field in ["uptime_ms", "calls_served"] {
            seen["studio"]["mcp"][field].take();
            shown["studio"]["mcp"][field].take();
        }
        assert_eq!(shown, seen);

        edit["dry_run"] = json!(false);
        assert_eq!(
            viewer.viewport(studio, edit.clone(), false)["code"],
            "permission_denied"
        );
        let held = studio.lease_command("acquire", None, false).unwrap();
        let error = writer.viewport(studio, edit.clone(), false);
        assert_eq!(error["code"], "lease_held");
        assert_eq!(error["lease_id"], held["lease"]["lease_id"]);
        studio
            .lease_command("release", held["lease"]["lease_id"].as_str(), false)
            .unwrap();
        // Scene revisions come from one counter for the whole test process, so any fixed
        // number can be the current one; one past the current revision never is.
        let current: u64 = edit["expected_revision"].as_str().unwrap().parse().unwrap();
        let mut stale = edit.clone();
        stale["expected_revision"] = json!((current + 1).to_string());
        assert_eq!(
            writer.viewport(studio, stale, false)["code"],
            "revision_conflict"
        );
        assert_eq!(
            viewer.read(studio)["studio_controls"],
            before["studio_controls"]
        );
        assert!(actions(&mut viewer, studio).is_empty());

        let committed = writer.viewport(studio, edit.clone(), true);
        assert_eq!(committed["studio_controls"], proposed);
        assert_eq!(committed["diagnostics_mode"], "summary");
        assert_eq!(committed["view_revision"], "1");
        assert_live_controls(&committed, &before);
        assert_eq!(studio.theme, StudioTheme::PatinaLight);
        assert_eq!(studio.active_tool, StudioTool::Move);
        assert!(!studio.camera().show_grid);
        assert_eq!(serde_json::to_value(studio.controls()).unwrap(), proposed);
        let error = writer.viewport(studio, edit, false);
        assert_eq!(error["code"], "view_revision_conflict");
        assert_eq!(error["path"], "expected_view_revision");
        assert_eq!(error["expected"], "1");
        assert_eq!(error["got"], "0");

        let now = published(studio, &mut viewer, FIRST + 1, MAIN);
        assert_eq!(now["studio_controls"], proposed);
        let live = &now["display"]["studio"];
        assert_eq!(live["workspace"]["theme"], "light");
        assert_eq!(live["selection"]["tool"], "move");
        assert!(
            live["workspace"]["panels"]
                .as_array()
                .unwrap()
                .contains(&json!("mcp"))
        );
        let undone = writer.viewport(
            studio,
            request(&now, json!({"op":"viewport.undo"}), false),
            true,
        );
        assert_eq!(undone["view_revision"], "2");
        assert_eq!(undone["can_redo"], true);
        assert_eq!(undone["diagnostics_mode"], before["diagnostics_mode"]);
        assert_eq!(undone["studio_controls"], before["studio_controls"]);
        assert_live_controls(&undone, &now);
        assert!(studio.sharing_status().is_some());
        let restored = published(studio, &mut viewer, FIRST + 2, MAIN);
        assert_eq!(restored["studio_controls"], before["studio_controls"]);
        assert!(
            !restored["display"]["studio"]["workspace"]["panels"]
                .as_array()
                .unwrap()
                .contains(&json!("mcp"))
        );
        assert_eq!(
            restored["audit"],
            json!([
                {"entry":"1","view_revision":"1","actor":"stdio:artist","change":"edit"},
                {"entry":"1","view_revision":"2","actor":"stdio:artist","change":"undo"}
            ])
        );
        let log = actions(&mut viewer, studio);
        assert_eq!(log.len(), 2);
        for (action, rev) in log.iter().zip(["1", "2"]) {
            assert_eq!(action["actor"], "stdio:artist");
            assert_eq!(action["tier"], "write");
            assert_eq!(action["scene"], MAIN);
            assert_eq!(action["revision"], before["revision"]);
            assert_eq!(action["view_revision"], rev);
        }
        assert_eq!(studio.undo.revision().to_string(), before["revision"]);
        assert!(!studio.undo.is_dirty());
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn hosted_explicit_tool_and_context_survive_stop_and_its_inverses() {
    hosted(false, |studio, sessions| {
        let mut viewer = Client::connect(studio, sessions, "viewer", false);
        let mut player = Client::with_grants(studio, sessions, "player", true, true);
        let mut view = viewer.read(studio);
        let brush = ("brush", "tiles");
        let eraser = ("eraser", "inspector");
        assert_eq!(view["studio_controls"]["tool"], brush.0);
        assert_eq!(view["studio_controls"]["context"], brush.1);

        // Stop must restore the latest explicit authoring settings, including a
        // change made during Play. Undoing that change must retain a real Redo.
        let undo = json!({"op":"viewport.undo"});
        let redo = json!({"op":"viewport.redo"});
        let change_tool = controls(json!({"tool":"eraser","context":"inspector"}));
        let steps = [
            (controls(json!({"playing":true})), true, brush, "edit"),
            (change_tool, true, eraser, "edit"),
            (controls(json!({"playing":false})), false, eraser, "edit"),
            (undo.clone(), true, eraser, "undo"),
            (undo, true, brush, "undo"),
            (redo.clone(), true, eraser, "redo"),
            (redo, false, eraser, "redo"),
        ];
        for (revision, (op, playing, (tool, context), change)) in (1_u64..).zip(steps) {
            let mut edit = request(&view, op, true);
            let preview = viewer.viewport(studio, edit.clone(), true);
            let proposed = &preview["studio_controls"];
            assert_eq!(proposed["playing"], playing);
            assert_eq!(proposed["tool"], tool);
            assert_eq!(proposed["context"], context);
            assert_eq!(viewer.read(studio), view);

            edit["dry_run"] = json!(false);
            let committed = player.viewport(studio, edit, true);
            assert_eq!(committed["studio_controls"], *proposed);
            assert_eq!(committed["view_revision"], revision.to_string());
            view = viewer.read(studio);
            assert_eq!(view["studio_controls"], *proposed);
            assert_eq!(studio.pie.is_some(), playing);
            let last = view["audit"].as_array().unwrap().last().unwrap();
            assert_eq!(last["change"], change);
            assert_eq!(last["actor"], "stdio:player");
        }
        assert_eq!(view["can_redo"], false);
        let log = actions(&mut viewer, studio);
        let tiers = [
            "execute", "write", "execute", "execute", "write", "write", "execute",
        ];
        assert_eq!(log.len(), tiers.len());
        for (action, tier) in log.iter().zip(tiers) {
            assert_eq!(action["tier"], tier);
        }
        viewer.close(studio);
        player.close(studio);
    });
}

#[test]
fn hosted_play_and_undo_stop_preview_validate_the_draft_without_changing_studio() {
    hosted(false, |studio, sessions| {
        let mut viewer = Client::connect(studio, sessions, "viewer", false);
        let mut player = Client::with_grants(studio, sessions, "player", true, true);
        let mut view = viewer.read(studio);
        for playing in [true, false] {
            let op = controls(json!({"playing":playing}));
            view = player.viewport(studio, request(&view, op, false), true);
        }

        // The sample already attaches the guide to Rowan. Break the held
        // source after Stop, leaving the project's saved script playable.
        const GUIDE: &str = "behaviors/guide.pscript";
        studio.open_project_file(GUIDE);
        let source = studio.scripts.drafts.documents[GUIDE].source.clone();
        studio.update_active_script_source(source.replace("to player", "to unknown_target"));
        let broken = &studio.scripts.drafts.documents[GUIDE];
        let code = broken.first_error().unwrap().code.clone();
        studio.open_project_file(MAIN);

        let before = viewer.read(studio);
        assert_eq!(before["view_revision"], "2");
        assert_eq!(before["can_undo"], true);
        let local_state = |s: &StudioState| {
            (
                s.scripts.surface,
                s.scripts.active_script.clone(),
                s.scripts.owner_entity,
                s.scripts.selected_diagnostic,
                s.scripts.selected_span,
                s.scripts.blocked_play_banner.clone(),
                s.last_error_banner.clone(),
                s.console.len(),
                s.script_revisions(),
                s.selected_entity,
            )
        };
        let held = local_state(studio);
        let log = actions(&mut viewer, studio);
        let undo = json!({"op":"viewport.undo"});
        for op in [controls(json!({"playing":true})), undo.clone()] {
            let error = viewer.viewport(studio, request(&before, op, true), false);
            assert_eq!(error["code"], "studio_play_failed", "{error}");
            assert_eq!(error["mutated"], false);
            let reason = error["got"].as_str().unwrap();
            assert!(
                reason.contains("guide.pscript") && reason.contains(&code),
                "{error}"
            );
            assert!(studio.pie.is_none());
            assert_eq!(local_state(studio), held);
            assert_eq!(viewer.read(studio), before);
            assert_eq!(actions(&mut viewer, studio), log);
        }

        // Repair through script history, then retry the original view inverse
        // at its original revisions. No fresh Stop entry is needed.
        studio.open_project_file(GUIDE);
        assert!(studio.undo_script());
        assert_eq!(studio.scripts.drafts.documents[GUIDE].source, source);
        studio.open_project_file(MAIN);
        let preview = viewer.viewport(studio, request(&before, undo.clone(), true), true);
        assert_eq!(preview["studio_controls"]["playing"], true);
        assert!(studio.pie.is_none());
        let live = player.viewport(studio, request(&before, undo, false), true);
        assert_eq!(live["view_revision"], "3");
        assert_eq!(live["studio_controls"]["playing"], true);
        assert!(studio.pie.is_some());
        viewer.close(studio);
        player.close(studio);
    });
}

#[test]
fn strict_controls_and_parked_map_refusals_leave_both_views_intact() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let before = viewer.read(studio);
        for dry_run in [true, false] {
            for bad in [
                controls(json!({"grid":null})),
                controls(json!({"comment_paused":null})),
                controls(json!({"lighting_gizmos":null})),
                controls(json!({"spline_gizmos":"on"})),
                controls(json!({"theme":"sepia"})),
                controls(json!({"files_focus":"filter"})),
                controls(json!({"files_focus":{"search":null}})),
                controls(json!({"tool":{"move":null}})),
                controls(json!({"zoom":62})),
                controls(json!({"share":false})),
                json!({"op":"viewport.studio","controls":{"grid":false},"extra":true}),
            ] {
                let error = writer.viewport(studio, with_diagnostics(&before, bad, dry_run), false);
                assert_eq!(error["code"], "invalid_arguments", "{error}");
                assert_eq!(error["mutated"], false);
                for key in ["path", "expected", "got", "hint"] {
                    assert!(
                        error[key].as_str().is_some_and(|s| !s.is_empty()),
                        "{error}"
                    );
                }
            }
            let empty = with_diagnostics(&before, controls(json!({})), dry_run);
            assert_eq!(
                writer.viewport(studio, empty, false)["code"],
                "invalid_view_batch"
            );
        }
        assert_eq!(viewer.read(studio), before);
        assert!(actions(&mut viewer, studio).is_empty());

        let edit = request(&before, controls(json!({"theme":"light"})), false);
        let committed = writer.viewport(studio, edit, true);
        studio.open_project_file(OTHER);
        let parked = viewer.read(studio);
        absent(&parked, MAIN);
        assert_eq!(parked.get("studio_controls"), Some(&Value::Null));
        assert_eq!(parked["audit"], committed["audit"]);
        let theme = studio.theme;
        for dry_run in [true, false] {
            for op in [
                controls(json!({"theme":"dark"})),
                controls(json!({"files_focus":"search"})),
                controls(json!({"drawer":"comments","focus":false})),
                controls(json!({"comment_paused":true})),
                json!({"op":"viewport.undo"}),
            ] {
                let error = writer.viewport(studio, request(&parked, op, dry_run), false);
                assert_eq!(error["code"], "studio_unavailable", "{error}");
                assert_eq!(error["mutated"], false);
            }
        }
        assert_eq!(studio.theme, theme);
        assert_eq!(viewer.read(studio), parked);
        studio.open_project_file(MAIN);
        let active = viewer.read(studio);
        assert_eq!(active["studio_controls"]["theme"], "light");
        let undo = request(&active, json!({"op":"viewport.undo"}), false);
        assert_eq!(
            writer.viewport(studio, undo, true)["studio_controls"]["theme"],
            before["studio_controls"]["theme"]
        );
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn hosted_writer_can_undo_a_tab_during_play_but_cannot_stop_it() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let mut player = Client::with_grants(studio, sessions, "player", true, true);
        let before = viewer.read(studio);
        let start = request(&before, controls(json!({"playing":true})), false);
        let running = player.viewport(studio, start, true);

        // Revealing Comments changes the workspace only. The writer can
        // undo the reveal without obtaining permission to stop Play.
        let reveal = controls(json!({"drawer":"comments","focus":false}));
        let preview = viewer.viewport(studio, request(&running, reveal.clone(), true), true);
        assert_eq!(preview["studio_controls"]["drawer"], "comments");
        assert_eq!(
            viewer.read(studio)["studio_controls"],
            running["studio_controls"]
        );
        let open = request(&running, reveal, false);
        assert_eq!(
            viewer.viewport(studio, open.clone(), false)["code"],
            "permission_denied"
        );
        let opened = writer.viewport(studio, open, true);
        assert_eq!(opened["studio_controls"], preview["studio_controls"]);
        assert_eq!(opened["studio_controls"]["playing"], true);
        let undo = request(&opened, json!({"op":"viewport.undo"}), false);
        let back = writer.viewport(studio, undo, true);
        assert_eq!(back["studio_controls"], running["studio_controls"]);

        let tool = request(&back, controls(json!({"tool":"eraser"})), false);
        let denied = viewer.viewport(studio, tool.clone(), false);
        assert_eq!(denied["code"], "permission_denied");
        assert_eq!(denied["mutated"], false);
        let eraser = writer.viewport(studio, tool, true);
        let tab = request(&eraser, controls(json!({"context":"inspector"})), false);
        let inspecting = writer.viewport(studio, tab, true);
        assert_eq!(inspecting["studio_controls"]["context"], "inspector");
        let undo = request(&inspecting, json!({"op":"viewport.undo"}), false);
        let restored = writer.viewport(studio, undo, true);
        assert_eq!(restored["studio_controls"], eraser["studio_controls"]);

        // Commit Stop immediately after Undo. Its restore point must reflect
        // the undone tab and the earlier, independent tool change.
        let stop = request(&restored, controls(json!({"playing":false})), false);
        let denied = writer.viewport(studio, stop.clone(), false);
        assert_eq!(denied["code"], "permission_denied");
        assert_eq!(denied["mutated"], false);
        assert!(studio.pie.is_some());
        let stopped = player.viewport(studio, stop, true);
        assert_eq!(stopped["studio_controls"]["tool"], "eraser");
        assert_eq!(stopped["studio_controls"]["context"], "tiles");
        assert_eq!(stopped["studio_controls"]["playing"], false);
        assert_eq!(
            viewer.read(studio)["studio_controls"],
            stopped["studio_controls"]
        );
        viewer.close(studio);
        writer.close(studio);
        player.close(studio);
    });
}

#[test]
fn hosted_play_and_its_history_require_write_and_execute() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let mut execute_only = Client::with_grants(studio, sessions, "observer", false, true);
        let mut player = Client::with_grants(studio, sessions, "player", true, true);
        let mut view = viewer.read(studio);
        let start = controls(json!({"playing":true}));
        assert_eq!(view["studio_controls"]["playing"], false);
        for dry_run in [true, false] {
            for mixed in [
                request(
                    &view,
                    controls(json!({"playing":true,"grid":false})),
                    dry_run,
                ),
                with_diagnostics(&view, start.clone(), dry_run),
            ] {
                assert_eq!(
                    player.viewport(studio, mixed, false)["code"],
                    "invalid_view_batch"
                );
            }
        }
        for (op, playing, rev, change) in [
            (start, true, "1", "edit"),
            (json!({"op":"viewport.undo"}), false, "2", "undo"),
            (json!({"op":"viewport.redo"}), true, "3", "redo"),
            (controls(json!({"playing":false})), false, "4", "edit"),
        ] {
            let mut edit = request(&view, op, true);
            let preview = viewer.viewport(studio, edit.clone(), true);
            assert_eq!(preview["studio_controls"]["playing"], playing);
            assert_eq!(preview["display"]["playing"], !playing);
            assert_eq!(preview["view_revision"], view["view_revision"]);
            assert_eq!(studio.pie.is_some(), !playing);
            edit["dry_run"] = json!(false);
            for denied in [&mut writer, &mut execute_only] {
                let error = denied.viewport(studio, edit.clone(), false);
                assert_eq!(error["code"], "permission_denied", "{error}");
                assert_eq!(error["mutated"], false);
            }
            assert_eq!(studio.pie.is_some(), !playing);
            assert_eq!(viewer.read(studio)["audit"], view["audit"]);
            let committed = player.viewport(studio, edit, true);
            assert_eq!(committed["view_revision"], rev);
            assert_eq!(studio.pie.is_some(), playing);
            view = viewer.read(studio);
            assert_eq!(view["studio_controls"]["playing"], playing);
            assert_eq!(view["display"]["playing"], playing);
            let last = view["audit"].as_array().unwrap().last().unwrap();
            assert_eq!(last["change"], change);
            assert_eq!(last["actor"], "stdio:player");
            assert_eq!(last["view_revision"], rev);
        }
        let log = actions(&mut viewer, studio);
        assert_eq!(log.len(), 4);
        for action in log {
            assert_eq!(action["tier"], "execute");
            assert_eq!(action["actor"], "stdio:player");
            assert_eq!(action["revision"], view["revision"]);
        }
        viewer.close(studio);
        writer.close(studio);
        execute_only.close(studio);
        player.close(studio);
    });
}

#[test]
fn hosted_files_focus_is_guarded_reversible_and_scoped_to_the_active_map() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        // The first frame fits the map. Take the baseline after it has set zoom.
        let before = published(studio, &mut viewer, FIRST, MAIN);
        assert_eq!(
            before["studio_controls_schema"]["properties"]["files_focus"]["enum"],
            json!(["none", "tree", "search"])
        );
        assert_eq!(before["studio_controls"]["files_focus"], "tree");
        let find = controls(
            json!({"files_focus":"search","hierarchy":false,"project":true,"focus":false,"compact_properties":false}),
        );
        let preview = viewer.viewport(studio, request(&before, find.clone(), true), true);
        assert_eq!(preview["studio_controls"]["files_focus"], "search");
        let unchanged = viewer.read(studio);
        for key in ["revision", "view_revision", "audit", "studio_controls"] {
            assert_eq!(unchanged[key], before[key]);
        }
        let change = request(&before, find, false);
        assert_eq!(
            viewer.viewport(studio, change.clone(), false)["code"],
            "permission_denied"
        );
        let lease = studio.lease_command("acquire", None, false).unwrap();
        assert_eq!(
            writer.viewport(studio, change.clone(), false)["code"],
            "lease_held"
        );
        studio
            .lease_command("release", lease["lease"]["lease_id"].as_str(), false)
            .unwrap();
        assert!(!studio.files.request_filter_focus && !studio.files.request_tree_focus);
        let committed = writer.viewport(studio, change, true);
        assert_eq!(committed["studio_controls"], preview["studio_controls"]);
        assert!(studio.files.request_filter_focus && !studio.files.request_tree_focus);
        let shown = published(studio, &mut viewer, FIRST + 1, MAIN);
        assert!(
            shown["display"]["studio"]["workspace"]["panels"]
                .as_array()
                .unwrap()
                .contains(&json!("files"))
        );
        assert!(!studio.files.request_filter_focus && !studio.files.request_tree_focus);
        let undone = writer.viewport(
            studio,
            request(&shown, json!({"op":"viewport.undo"}), false),
            true,
        );
        assert_eq!(undone["studio_controls"], before["studio_controls"]);
        assert!(studio.files.request_tree_focus && !studio.files.request_filter_focus);
        let redone = writer.viewport(
            studio,
            request(&undone, json!({"op":"viewport.redo"}), false),
            true,
        );
        assert_eq!(redone["studio_controls"], preview["studio_controls"]);
        assert_eq!(redone["revision"], before["revision"]);
        assert!(studio.files.request_filter_focus && !studio.files.request_tree_focus);
        assert_eq!(actions(&mut viewer, studio).len(), 3);
        studio.open_project_file(OTHER);
        assert!(!studio.files.request_filter_focus && !studio.files.request_tree_focus);
        assert!(viewer.read(studio)["studio_controls"].is_null());
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn hosted_files_focus_never_leaks_through_play() {
    hosted(false, |studio, sessions| {
        let mut player = Client::with_grants(studio, sessions, "player", true, true);
        let before = player.read(studio);
        let search = controls(json!({"files_focus":"search"}));
        let editing = player.viewport(studio, request(&before, search.clone(), false), true);
        assert!(studio.files.request_filter_focus);
        let playing = player.viewport(
            studio,
            request(&editing, controls(json!({"playing":true})), false),
            true,
        );
        assert!(studio.pie.is_some());
        for dry_run in [true, false] {
            let error = player.viewport(studio, request(&playing, search.clone(), dry_run), false);
            assert_eq!(error["code"], "studio_files_during_play", "{error}");
            assert_eq!(error["mutated"], false);
        }
        assert_eq!(
            player.read(studio)["view_revision"],
            playing["view_revision"]
        );
        assert!(!studio.files.request_filter_focus && !studio.files.request_tree_focus);
        player.close(studio);
    });
}

#[test]
fn hosted_comment_pause_requires_execution_lease_and_preserves_the_focus_inverse() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let mut player = Client::with_grants(studio, sessions, "player", true, true);
        let mut view = viewer.read(studio);
        assert_eq!(
            view["studio_controls_schema"]["properties"]["comment_paused"]["type"],
            "boolean"
        );
        let pause = controls(json!({"comment_paused":true}));
        let resume = controls(json!({"comment_paused":false}));
        for op in [pause.clone(), resume.clone()] {
            for preview in [true, false] {
                let edit = request(&view, op.clone(), preview);
                let error = player.viewport(studio, edit, false);
                assert_eq!(error["code"], "studio_not_playing", "{error}");
                assert_eq!(error["mutated"], false);
            }
        }
        let play = request(&view, controls(json!({"playing":true})), false);
        view = player.viewport(studio, play, true);
        let focus = request(
            &view,
            controls(json!({"drawer":"console","focus":true})),
            false,
        );
        view = writer.viewport(studio, focus, true);
        let focused = view["studio_controls"].clone();
        assert_eq!(focused["focus"], true);
        assert_eq!(focused["drawer"], "console");

        for edit in [
            request(
                &view,
                controls(json!({"comment_paused":true,"grid":true})),
                false,
            ),
            with_diagnostics(&view, pause.clone(), true),
        ] {
            assert_eq!(
                player.viewport(studio, edit, false)["code"],
                "invalid_view_batch"
            );
        }
        let held = studio.lease_command("acquire", None, false).unwrap();
        let blocked = request(&view, pause.clone(), false);
        assert_eq!(
            player.viewport(studio, blocked, false)["code"],
            "lease_held"
        );
        studio
            .lease_command("release", held["lease"]["lease_id"].as_str(), false)
            .unwrap();

        let undo = json!({"op":"viewport.undo"});
        let redo = json!({"op":"viewport.redo"});
        let mut paused = focused.clone();
        paused["comment_paused"] = json!(true);
        paused["focus"] = json!(false);
        paused["drawer"] = json!("comments");
        let mut resumed = paused.clone();
        resumed["comment_paused"] = json!(false);
        for (op, target) in [
            (pause, &paused),
            (undo.clone(), &focused),
            (redo.clone(), &paused),
            (resume, &resumed),
            (undo, &paused),
            (redo, &resumed),
        ] {
            let preview = request(&view, op.clone(), true);
            let proposed = viewer.viewport(studio, preview, true);
            assert_eq!(&proposed["studio_controls"], target);
            assert_eq!(proposed["view_revision"], view["view_revision"]);
            let commit = request(&view, op, false);
            let denied = writer.viewport(studio, commit.clone(), false);
            assert_eq!(denied["code"], "permission_denied", "{denied}");
            assert_eq!(denied["mutated"], false);
            let current = viewer.read(studio);
            assert_eq!(current["studio_controls"], view["studio_controls"]);
            assert_eq!(current["audit"], view["audit"]);
            let result = player.viewport(studio, commit, true);
            view = viewer.read(studio);
            assert_eq!(&result["studio_controls"], target);
            assert_eq!(&view["studio_controls"], target);
            assert_eq!(view["revision"], current["revision"]);
        }
        // A repeated explicit target is still execute-tier. An authorized
        // no-op never consumes history or reopens a drawer.
        let same = request(&view, controls(json!({"comment_paused":false})), false);
        assert_eq!(
            writer.viewport(studio, same.clone(), false)["code"],
            "permission_denied"
        );
        let unchanged = player.viewport(studio, same, true);
        assert_eq!(unchanged["view_revision"], view["view_revision"]);
        assert_eq!(unchanged["audit"], view["audit"]);
        let log = actions(&mut viewer, studio);
        assert_eq!(log.len(), 8);
        for action in &log[2..] {
            assert_eq!(action["tier"], "execute");
            assert_eq!(action["actor"], "stdio:player");
        }
        // Switching maps ends the preview outside the viewport command.
        // Old pause history remains navigable when the map returns. No
        // pause inverse can start Play or report a paused Edit session.
        studio.open_project_file(OTHER);
        assert!(studio.pie.is_none());
        studio.open_project_file(MAIN);
        view = viewer.read(studio);
        let undo = json!({"op":"viewport.undo"});
        for (op, drawer, focus) in [
            (undo.clone(), "comments", false),
            (undo, "console", true),
            (json!({"op":"viewport.redo"}), "comments", false),
        ] {
            let edit = request(&view, op, false);
            assert_eq!(
                writer.viewport(studio, edit.clone(), false)["code"],
                "permission_denied"
            );
            view = player.viewport(studio, edit, true);
            let current = &view["studio_controls"];
            assert_eq!(current["drawer"], drawer);
            assert_eq!(current["focus"], focus);
            assert_eq!(current["playing"], false);
            assert_eq!(current["comment_paused"], false);
            assert!(studio.pie.is_none());
        }
        viewer.close(studio);
        writer.close(studio);
        player.close(studio);
    });
}

#[test]
fn hosted_title_and_palette_follow_the_start_screen_and_last_presented_panels() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        studio.execute_command_action(crate::state::CommandAction::OpenStartScreen);
        super::publish(studio, FIRST);
        let mut view = viewer.read(studio);
        let palette_count = |reply: &Value| {
            reply["display"]["studio"]["workspace"]["panels"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|panel| **panel == "command_palette")
                .count()
        };
        assert_eq!(palette_count(&view), 0);
        for (id, op, visible) in [
            (FIRST + 1, controls(json!({"command_palette":true})), true),
            (FIRST + 2, json!({"op":"viewport.undo"}), false),
        ] {
            let reply = writer.viewport(studio, request(&view, op, false), true);
            assert_eq!(reply["studio_controls"]["command_palette"], visible);
            assert_eq!(palette_count(&reply), usize::from(!visible));
            super::publish(studio, id);
            view = viewer.read(studio);
            assert_eq!(palette_count(&view), usize::from(visible));
            let live = &view["display"]["studio"];
            assert_eq!(live["workspace"]["surface"], "start");
            assert_eq!(live["window"]["title"], "Patina Studio — Projects");
        }
        studio.cancel_modal();
        let active = writer.viewport(
            studio,
            request(&view, controls(json!({"command_palette":true})), false),
            true,
        );
        assert_eq!(palette_count(&active), 0);
        super::publish(studio, FIRST + 3);
        assert_eq!(palette_count(&viewer.read(studio)), 1);
        writer.close(studio);
        viewer.close(studio);
    });
}

#[test]
fn hosted_title_tracks_unsaved_scripts_even_when_the_map_is_clean() {
    hosted(false, |studio, sessions| {
        const GUIDE: &str = "behaviors/guide.pscript";
        let mut viewer = Client::connect(studio, sessions, "viewer", false);
        studio.files.project_name = "  First play  ".to_owned();
        let caption = format!("Patina Studio — First play  /  {}", studio.doc.name.trim());
        studio.open_project_file(GUIDE);
        let source = studio.scripts.drafts.documents[GUIDE].source.clone();
        studio.update_active_script_source(format!("{source}\n# local draft sentinel\n"));
        studio.open_project_file(MAIN);
        assert!(!studio.active_map_dirty() && studio.has_any_unsaved_changes());
        super::publish(studio, FIRST);
        let read = viewer.read(studio);
        let ui = &read["display"]["studio"];
        assert_eq!(ui["project"]["dirty"], true);
        assert_eq!(ui["window"]["title"], format!("{caption} •"));
        assert_eq!(ui["window"]["title"], studio.window_title());
        assert!(!read.to_string().contains("local draft sentinel"));
        viewer.close(studio);
    });
}

/// The person at Studio keeps their own view: an agent's lease reserves the map,
/// not the person's zoom, tool, theme, diagnostics, Play or F5 Stop (#4819).
#[test]
fn an_agent_lease_never_locks_the_person_out_of_local_view_controls() {
    use crate::state::CommandAction;
    use engine_scene::viewport::{
        DiagnosticsMode,
        studio::{StudioPatch, Theme},
    };
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let held = writer.rpc(
            studio,
            "tools/call",
            json!({"name":"session_lease","arguments":{"op":"acquire","dry_run":false}}),
        );
        assert_eq!(held["isError"], false, "{held}");
        // The lease still reserves the map document for the agent.
        assert!(studio.check_active_lease(None, false).is_err());
        studio.last_error_banner = None;

        let zoom = studio.camera().zoom_index;
        studio.step_zoom(1);
        assert_ne!(
            studio.camera().zoom_index,
            zoom,
            "{:?}",
            studio.last_error_banner
        );
        studio.execute_command_action(CommandAction::SelectTool(StudioTool::Move));
        assert_eq!(
            studio.active_tool,
            StudioTool::Move,
            "{:?}",
            studio.last_error_banner
        );
        studio.set_workspace(StudioPatch {
            theme: Some(Theme::Light),
            ..Default::default()
        });
        assert_eq!(
            studio.theme,
            StudioTheme::PatinaLight,
            "{:?}",
            studio.last_error_banner
        );
        studio.set_diagnostics(DiagnosticsMode::Summary).unwrap();
        studio.execute_command_action(CommandAction::TogglePlayStop);
        assert!(studio.pie.is_some(), "{:?}", studio.last_error_banner);
        studio.execute_command_action(CommandAction::TogglePlayStop);
        assert!(
            studio.pie.is_none(),
            "F5 Stop: {:?}",
            studio.last_error_banner
        );
        assert_eq!(studio.last_error_banner, None);

        // The agent sees the person's view changes and plans against them.
        let view = viewer.read(studio);
        assert_eq!(view["studio_controls"]["theme"], "light");
        assert_eq!(view["view_revision"], "6");
        let mut stale = request(&view, controls(json!({"theme":"dark"})), false);
        stale["expected_view_revision"] = json!("5");
        let refused = writer.viewport(studio, stale, false);
        assert_eq!(refused["code"], "view_revision_conflict", "{refused}");
        let dark = request(&view, controls(json!({"theme":"dark"})), false);
        let changed = writer.viewport(studio, dark, true);
        assert_eq!(changed["view_revision"], "7");
        assert_eq!(studio.theme, StudioTheme::PatinaDark);
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn new_scene_and_document_open_keep_first_steps_and_activate_tab_with_undo() {
    const SECOND: &str = "scenes/second.scene.json";
    const GUIDE: &str = "behaviors/guide.pscript";
    hosted(false, |studio, sessions| {
        let mut writer = Client::connect(studio, sessions, "artist", true);
        super::publish(studio, FIRST);
        let initial = writer.read(studio);
        assert_eq!(initial["studio_controls"]["active_tab"], true);
        assert_eq!(
            initial["display"]["first_steps"],
            initial["display"]["studio"]["first_steps"]
        );
        assert_eq!(
            initial["studio_controls_schema"]["properties"]["active_tab"]["type"],
            "boolean"
        );

        let created = writer.rpc(
            studio,
            "tools/call",
            json!({
                "name": "project_file_edit",
                "arguments": {
                    "op": "new_scene",
                    "new_name": "Second",
                    "tile_size": 32,
                    "expected_revision": initial["revision"],
                    "dry_run": false
                }
            }),
        );
        assert_eq!(created["isError"], false, "{created}");
        let opened = writer.rpc(
            studio,
            "tools/call",
            json!({
                "name": "project_file_edit",
                "arguments": {
                    "op": "open",
                    "path": SECOND,
                    "expected_revision": initial["revision"],
                    "dry_run": false
                }
            }),
        );
        assert_eq!(opened["isError"], false, "{opened}");
        assert_eq!(studio.current_map_path(), MAIN);
        let mut viewer = Client::connect(studio, sessions, "viewer", false);

        // While the newly opened map is parked in a background tab, display.studio and
        // studio_controls are null, while display.first_steps stays readable.
        let parked = viewer.read(studio);
        absent(&parked, SECOND);
        assert_eq!(parked["studio_controls"], Value::Null);
        assert_eq!(parked["display"]["first_steps"]["version"], 1);
        assert_eq!(parked["display"]["first_steps"]["completed"], 1);
        assert_eq!(parked["display"]["first_steps"]["total"], 7);

        let bad_false = writer.viewport(
            studio,
            request(&parked, controls(json!({"active_tab": false})), false),
            false,
        );
        assert_eq!(bad_false["code"], "invalid_view_batch", "{bad_false}");
        assert_eq!(bad_false["path"], "ops[0].controls.active_tab");
        assert_eq!(bad_false["mutated"], false);

        let bad_mixed = writer.viewport(
            studio,
            request(
                &parked,
                controls(json!({"active_tab": true, "theme": "light"})),
                false,
            ),
            false,
        );
        assert_eq!(bad_mixed["code"], "invalid_view_batch", "{bad_mixed}");
        assert_eq!(bad_mixed["mutated"], false);

        let unavailable = writer.viewport(
            studio,
            request(&parked, controls(json!({"theme": "light"})), false),
            false,
        );
        assert_eq!(unavailable["code"], "studio_unavailable", "{unavailable}");

        studio.start_play().unwrap();
        for dry_run in [true, false] {
            let busy = writer.viewport(
                studio,
                request(&parked, controls(json!({"active_tab": true})), dry_run),
                false,
            );
            assert_eq!(busy["code"], "document_busy", "{busy}");
            assert_eq!(busy["mutated"], false);
        }
        studio.stop_play();

        let preview = viewer.viewport(
            studio,
            request(&parked, controls(json!({"active_tab": true})), true),
            true,
        );
        assert_eq!(preview["studio_controls"]["active_tab"], true);
        assert_eq!(preview["view_revision"], "0");
        assert_eq!(studio.current_map_path(), MAIN);
        assert_eq!(
            viewer.viewport(
                studio,
                request(&parked, controls(json!({"active_tab": true})), false),
                false
            )["code"],
            "permission_denied"
        );

        let focused = writer.viewport(
            studio,
            request(&parked, controls(json!({"active_tab": true})), false),
            true,
        );
        assert_eq!(focused["studio_controls"]["active_tab"], true);
        assert_eq!(focused["view_revision"], "1");
        assert_eq!(focused["can_undo"], true);
        assert_eq!(studio.current_map_path(), SECOND);

        super::publish(studio, FIRST + 1);
        let live = viewer.read(studio);
        assert_eq!(live["display"]["studio"]["project"]["path"], SECOND);
        assert_eq!(live["display"]["studio"]["workspace"]["active_tab"], SECOND);
        assert_eq!(
            live["display"]["studio"]["first_steps"],
            live["display"]["first_steps"]
        );

        // Studio's own View -> Undo view change returns to the previous tab too.
        studio
            .apply_viewport(&[engine_scene::viewport::ViewportOp::Undo {}], 1, false)
            .unwrap();
        assert_eq!(studio.current_map_path(), MAIN);
        let back_to_main = viewer.read(studio);
        absent(&back_to_main, SECOND);
        assert_eq!(back_to_main["studio_controls"], Value::Null);
        assert_eq!(back_to_main["view_revision"], "2");
        assert_eq!(back_to_main["can_redo"], true);

        let redone = writer.viewport(
            studio,
            request(&back_to_main, json!({"op": "viewport.redo"}), false),
            true,
        );
        assert_eq!(redone["studio_controls"]["active_tab"], true);
        assert_eq!(redone["view_revision"], "3");
        assert_eq!(studio.current_map_path(), SECOND);

        // Focusing the active map over a Script tab and undoing restores the Script tab,
        // then undoing again returns to MAIN.
        studio.open_project_file(GUIDE);
        assert_eq!(studio.current_map_path(), SECOND);
        assert_eq!(
            studio.files.open_tabs[studio.files.active_tab].canonical_path(),
            GUIDE
        );
        let behind_script = viewer.read(studio);
        assert_eq!(behind_script["studio_controls"]["active_tab"], false);
        let over_script = writer.viewport(
            studio,
            request(&behind_script, controls(json!({"active_tab": true})), false),
            true,
        );
        assert_eq!(over_script["studio_controls"]["active_tab"], true);
        assert_eq!(over_script["view_revision"], "4");
        assert_eq!(
            studio.files.open_tabs[studio.files.active_tab].canonical_path(),
            SECOND
        );

        let back_to_script = writer.viewport(
            studio,
            request(&over_script, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(back_to_script["tab_restored"], true);
        assert_eq!(back_to_script["studio_controls"]["active_tab"], false);
        assert_eq!(back_to_script["view_revision"], "5");
        assert_eq!(studio.current_map_path(), SECOND);
        assert_eq!(
            studio.files.open_tabs[studio.files.active_tab].canonical_path(),
            GUIDE
        );
        let after_undo_read = viewer.read(studio);
        assert_eq!(after_undo_read["studio_controls"]["active_tab"], false);

        let preview_parked = viewer.viewport(
            studio,
            request(&after_undo_read, json!({"op": "viewport.undo"}), true),
            true,
        );
        assert_eq!(preview_parked["tab_restored"], true);
        assert_eq!(preview_parked["studio_controls"], Value::Null);
        assert!(
            preview_parked["hint"]
                .as_str()
                .is_some_and(|h| h.contains("would undo") && h.contains("restore")),
            "{preview_parked}"
        );

        let parked_again = writer.viewport(
            studio,
            request(&after_undo_read, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(parked_again["tab_restored"], true);
        assert_eq!(parked_again["hint"], Value::Null);
        assert_eq!(parked_again["studio_controls"], Value::Null);
        assert_eq!(parked_again["view_revision"], "6");
        assert_eq!(parked_again["can_redo"], true);
        assert_eq!(studio.current_map_path(), MAIN);

        let log = actions(&mut viewer, studio);
        assert_eq!(log[0]["label"], "Studio map tab");
        assert_eq!(log[0]["tier"], "write");
        viewer.close(studio);
        writer.close(studio);
    });
}

#[test]
fn closed_or_discarded_tab_returns_never_block_view_undo_and_previews_stay_side_effect_free() {
    const GUIDE: &str = "behaviors/guide.pscript";
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        super::publish(studio, FIRST);
        let before = viewer.read(studio);
        assert_eq!(before["studio_controls"]["grid"], true);
        assert_eq!(before["studio_controls"]["active_tab"], true);

        // 1. Finding 2: Record an older grid view change, focus MAIN over GUIDE, then close GUIDE.
        // Undoing the tab-focus entry reports tab_restored: false (previous_tab_closed) without
        // moving focus or blocking the older grid view change behind it.
        let grid_off = writer.viewport(
            studio,
            request(&before, controls(json!({"grid": false})), false),
            true,
        );
        assert_eq!(grid_off["studio_controls"]["grid"], false);
        assert_eq!(grid_off["view_revision"], "1");

        studio.open_project_file(GUIDE);
        let covered = viewer.read(studio);
        assert_eq!(covered["studio_controls"]["active_tab"], false);
        let refocused = writer.viewport(
            studio,
            request(&covered, controls(json!({"active_tab": true})), false),
            true,
        );
        assert_eq!(refocused["studio_controls"]["active_tab"], true);
        assert_eq!(refocused["view_revision"], "2");

        let guide_idx = studio
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == GUIDE)
            .expect("GUIDE tab open");
        studio.request_close_tab(guide_idx);
        assert!(
            !studio
                .files
                .open_tabs
                .iter()
                .any(|t| t.canonical_path() == GUIDE)
        );

        let preview_closed = viewer.viewport(
            studio,
            request(&refocused, json!({"op": "viewport.undo"}), true),
            true,
        );
        assert_eq!(preview_closed["tab_restored"], false);
        assert_eq!(preview_closed["tab_return_reason"], "previous_tab_closed");
        assert!(
            preview_closed["hint"]
                .as_str()
                .is_some_and(|h| h.contains("would undo")),
            "{preview_closed}"
        );
        assert_eq!(preview_closed["studio_controls"]["active_tab"], true);
        assert_eq!(preview_closed["view_revision"], "2");

        let undone_closed = writer.viewport(
            studio,
            request(&refocused, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(undone_closed["tab_restored"], false);
        assert_eq!(undone_closed["tab_return_reason"], "previous_tab_closed");
        assert!(
            undone_closed["hint"]
                .as_str()
                .is_some_and(|h| h.contains("was undone")),
            "{undone_closed}"
        );
        assert_eq!(undone_closed["studio_controls"]["active_tab"], true);
        assert_eq!(undone_closed["view_revision"], "3");
        assert_eq!(undone_closed["can_undo"], true);

        let undone_grid = writer.viewport(
            studio,
            request(&undone_closed, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(undone_grid["tab_restored"], Value::Null);
        assert_eq!(undone_grid["studio_controls"]["grid"], true);
        assert_eq!(undone_grid["view_revision"], "4");
        assert!(studio.camera().show_grid);

        // 2. Finding 3 + N2 + N4 + N5: Side-effect-free dry-run preview and switch-then-execute
        // atomicity on studio_tab_switch_failed, plus docs_search coverage.
        studio.open_project_file(GUIDE);
        let covered_again = viewer.read(studio);
        assert_eq!(covered_again["studio_controls"]["active_tab"], false);
        let focused_again = writer.viewport(
            studio,
            request(&covered_again, controls(json!({"active_tab": true})), false),
            true,
        );
        assert_eq!(focused_again["view_revision"], "5");

        // Evict the held draft so GUIDE is an unheld valid script on disk.
        assert!(studio.scripts.drafts.documents.remove(GUIDE).is_some());
        studio.last_error_banner = None;
        let console_len = studio.console.len();

        let preview_unheld = viewer.viewport(
            studio,
            request(&focused_again, json!({"op": "viewport.undo"}), true),
            true,
        );
        assert_eq!(preview_unheld["tab_restored"], true);
        assert!(
            preview_unheld["hint"]
                .as_str()
                .is_some_and(|h| h.contains("would undo") && h.contains("restore")),
            "{preview_unheld}"
        );
        assert_eq!(preview_unheld["studio_controls"]["active_tab"], false);
        assert!(
            !studio.scripts.drafts.documents.contains_key(GUIDE),
            "dry_run preview must not hold_loaded an unheld script draft"
        );
        assert_eq!(studio.last_error_banner, None);
        assert_eq!(studio.console.len(), console_len);

        // Corrupt GUIDE on disk with non-UTF-8 bytes while unheld: both preview and commit must
        // refuse with studio_tab_switch_failed without mutating banner, logs, drafts, or view_revision.
        let guide_disk = studio.files.project_root.as_ref().unwrap().join(GUIDE);
        let good_bytes = std::fs::read(&guide_disk).unwrap();
        std::fs::write(&guide_disk, [0xff_u8, 0xfe, 0xfd]).unwrap();

        for (is_preview, client) in [(true, &mut viewer), (false, &mut writer)] {
            let refused = client.viewport(
                studio,
                request(&focused_again, json!({"op": "viewport.undo"}), is_preview),
                false,
            );
            assert_eq!(refused["code"], "studio_tab_switch_failed", "{refused}");
            assert!(
                refused["hint"]
                    .as_str()
                    .is_some_and(|h| h.contains("or close that tab to undo without switching")),
                "{refused}"
            );
            assert_eq!(refused["mutated"], false);
            assert_eq!(studio.view_revision(), 5);
            assert!(studio.active_map_tab_focused());
            assert!(!studio.scripts.drafts.documents.contains_key(GUIDE));
            assert_eq!(studio.last_error_banner, None);
            assert_eq!(studio.console.len(), console_len);
        }

        // Restore GUIDE on disk: commit now switches to GUIDE and advances view_revision.
        std::fs::write(guide_disk, good_bytes).unwrap();
        let switched = writer.viewport(
            studio,
            request(&focused_again, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(switched["tab_restored"], true);
        assert_eq!(switched["hint"], Value::Null);
        assert_eq!(switched["studio_controls"]["active_tab"], false);
        assert_eq!(switched["view_revision"], "6");
        assert!(studio.scripts.drafts.documents.contains_key(GUIDE));

        let switch_docs = viewer.rpc(
            studio,
            "tools/call",
            json!({"name": "docs_search", "arguments": {"query": "studio_tab_switch_failed"}}),
        );
        assert_eq!(switch_docs["isError"], false, "{switch_docs}");
        assert!(
            switch_docs["structuredContent"]["matches"]
                .as_array()
                .unwrap()
                .iter()
                .any(|h| {
                    h["tool"] == "viewport"
                        && h["details"]
                            .as_str()
                            .is_some_and(|d| d.contains("tab_restored"))
                }),
            "{switch_docs}"
        );
        let steps_docs = viewer.rpc(
            studio,
            "tools/call",
            json!({
                "name": "docs_search",
                "arguments": {"query": "passing authored playtest_bot_run"}
            }),
        );
        assert_eq!(steps_docs["isError"], false, "{steps_docs}");
        assert!(
            !steps_docs["structuredContent"]["matches"]
                .as_array()
                .unwrap()
                .is_empty(),
            "{steps_docs}"
        );

        viewer.close(studio);
        writer.close(studio);

        // 3. Nit N1: Discarding map edits resets undo.origin() while preserving MapView.tab_returns.
        let origin_before = studio.undo.origin();
        studio
            .apply_viewport(&[engine_scene::viewport::ViewportOp::Redo {}], 6, false)
            .unwrap();
        assert!(studio.active_map_tab_focused());
        studio
            .paint_specific_tile_at("Ground", glam::IVec2::new(2, 2), 3, None)
            .unwrap();
        assert!(studio.active_map_dirty());
        studio.discard_map_document().unwrap();
        assert_ne!(studio.undo.origin(), origin_before);
        studio.stop_sharing();
        studio
            .start_sharing(Some(sessions), std::sync::Arc::new(|| {}))
            .unwrap();

        let mut after_discard_writer = Client::connect(studio, sessions, "after-discard", true);
        let after_discard_view = after_discard_writer.read(studio);
        let restored_after_discard = after_discard_writer.viewport(
            studio,
            request(&after_discard_view, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(restored_after_discard["tab_restored"], true);
        assert_eq!(
            restored_after_discard["studio_controls"]["active_tab"],
            false
        );
        assert_eq!(
            studio.files.open_tabs[studio.files.active_tab].canonical_path(),
            GUIDE
        );

        // 4. Renamed open return tab follows the file move, and an unrecorded return (such as
        // full-screen Script surface opened without a separate tab) reports no_previous_tab.
        const SCRATCH_SCRIPT: &str = "behaviors/scratch.pscript";
        std::fs::write(
            studio
                .files
                .project_root
                .as_ref()
                .unwrap()
                .join(SCRATCH_SCRIPT),
            b"fn on_interact() {}\n",
        )
        .unwrap();
        studio.open_project_file(SCRATCH_SCRIPT);
        let before_rename = after_discard_writer.read(studio);
        let focused_for_rename = after_discard_writer.viewport(
            studio,
            request(&before_rename, controls(json!({"active_tab": true})), false),
            true,
        );
        assert_eq!(focused_for_rename["studio_controls"]["active_tab"], true);
        let renamed = after_discard_writer.rpc(
            studio,
            "tools/call",
            json!({
                "name": "project_file_edit",
                "arguments": {
                    "op": "rename",
                    "path": SCRATCH_SCRIPT,
                    "new_name": "elder.pscript",
                    "expected_revision": focused_for_rename["revision"],
                    "dry_run": false
                }
            }),
        );
        assert_eq!(renamed["isError"], false, "{renamed}");
        let post_rename_view = after_discard_writer.read(studio);
        let back_to_renamed = after_discard_writer.viewport(
            studio,
            request(&post_rename_view, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(back_to_renamed["tab_restored"], true);
        assert_eq!(back_to_renamed["studio_controls"]["active_tab"], false);
        assert_eq!(
            studio.files.open_tabs[studio.files.active_tab].canonical_path(),
            "behaviors/elder.pscript"
        );

        // #5177 Nit 1 & Nit 4: If the person manually clicks MAIN and then runs Redo while MAIN
        // is already focused, the stale elder.pscript return record on that entry ID is cleared,
        // so the next Undo does not jump back to elder.pscript and Studio's own Undo logs a notice.
        let map_idx = studio
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == MAIN)
            .unwrap();
        studio.activate_open_tab(map_idx);
        let already_focused = after_discard_writer.read(studio);
        assert_eq!(already_focused["studio_controls"]["active_tab"], true);
        let redone_in_place = after_discard_writer.viewport(
            studio,
            request(&already_focused, json!({"op": "viewport.redo"}), false),
            true,
        );
        assert_eq!(redone_in_place["studio_controls"]["active_tab"], true);
        let preview_no_prev = after_discard_writer.viewport(
            studio,
            request(&redone_in_place, json!({"op": "viewport.undo"}), true),
            true,
        );
        assert_eq!(preview_no_prev["tab_restored"], false);
        assert_eq!(preview_no_prev["tab_return_reason"], "no_previous_tab");
        assert!(
            preview_no_prev["hint"]
                .as_str()
                .is_some_and(|h| h.contains("would undo")),
            "{preview_no_prev}"
        );
        let rev_before_local_undo = studio.view_revision();
        studio
            .apply_viewport(
                &[engine_scene::viewport::ViewportOp::Undo {}],
                rev_before_local_undo,
                false,
            )
            .unwrap();
        assert_eq!(
            studio.files.open_tabs[studio.files.active_tab].canonical_path(),
            MAIN
        );
        assert!(
            studio
                .console
                .last()
                .is_some_and(|e| e.text.contains("No previous Studio tab was recorded")),
            "{:?}",
            studio.console.last()
        );

        // #5177 Nit 3 & Nit 7: Pure-preview refusal on the map branch (an unparked return MapScene
        // tab whose file on disk is corrupt) stays side-effect-free, names closing the tab in its
        // hint, and closing that tab unblocks Studio's own Undo with a closed-tab console notice.
        const BROKEN_MAP: &str = "scenes/broken_return.scene.json";
        let pre_broken = after_discard_writer.read(studio);
        let made_broken = after_discard_writer.rpc(
            studio,
            "tools/call",
            json!({
                "name": "project_file_edit",
                "arguments": {
                    "op": "new_scene",
                    "new_name": "Broken Return",
                    "tile_size": 32,
                    "expected_revision": pre_broken["revision"],
                    "dry_run": false
                }
            }),
        );
        assert_eq!(made_broken["isError"], false, "{made_broken}");
        studio.open_project_file(BROKEN_MAP);
        assert_eq!(studio.current_map_path(), BROKEN_MAP);
        let parked_behind_broken = after_discard_writer.read(studio);
        let focused_from_broken = after_discard_writer.viewport(
            studio,
            request(
                &parked_behind_broken,
                controls(json!({"active_tab": true})),
                false,
            ),
            true,
        );
        assert_eq!(studio.current_map_path(), MAIN);
        assert!(studio.parked_maps.remove(BROKEN_MAP).is_some());
        let broken_disk = studio.files.project_root.as_ref().unwrap().join(BROKEN_MAP);
        std::fs::write(broken_disk, b"{ not valid scene json").unwrap();
        studio.last_error_banner = None;
        let map_console_len = studio.console.len();
        let rev_at_broken = studio.view_revision();
        for dry_run in [true, false] {
            let map_refused = after_discard_writer.viewport(
                studio,
                request(
                    &focused_from_broken,
                    json!({"op": "viewport.undo"}),
                    dry_run,
                ),
                false,
            );
            assert_eq!(
                map_refused["code"], "studio_tab_switch_failed",
                "{map_refused}"
            );
            assert!(
                map_refused["hint"]
                    .as_str()
                    .is_some_and(|h| h.contains("or close that tab to undo without switching")),
                "{map_refused}"
            );
            assert_eq!(studio.view_revision(), rev_at_broken);
            assert_eq!(studio.last_error_banner, None);
            assert_eq!(studio.console.len(), map_console_len);
            assert!(!studio.parked_maps.contains_key(BROKEN_MAP));
        }
        let broken_idx = studio
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == BROKEN_MAP)
            .unwrap();
        studio.request_close_tab(broken_idx);
        studio
            .apply_viewport(
                &[engine_scene::viewport::ViewportOp::Undo {}],
                rev_at_broken,
                false,
            )
            .unwrap();
        assert!(
            studio
                .console
                .last()
                .is_some_and(|e| e.text.contains("Previous Studio tab was closed")),
            "{:?}",
            studio.console.last()
        );

        // Focus MAIN, close the script tabs so only MAIN's tab remains, then enter full-screen
        // Script surface without a separate Script tab: active_tab reads false, active_tab: true
        // returns to Map without recording a self-tab return, and viewport.undo reports no_previous_tab.
        let map_idx = studio
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == MAIN)
            .unwrap();
        studio.activate_open_tab(map_idx);
        for script_tab in [GUIDE, "behaviors/elder.pscript"] {
            let idx = studio
                .files
                .open_tabs
                .iter()
                .position(|t| t.canonical_path() == script_tab)
                .unwrap();
            studio.request_close_tab(idx);
        }
        studio.scripts.surface = crate::script_workspace::WorkspaceSurface::Script;
        let surface_covered = after_discard_writer.read(studio);
        assert_eq!(surface_covered["studio_controls"]["active_tab"], false);
        let surface_focused = after_discard_writer.viewport(
            studio,
            request(
                &surface_covered,
                controls(json!({"active_tab": true})),
                false,
            ),
            true,
        );
        assert_eq!(surface_focused["studio_controls"]["active_tab"], true);
        let undone_missing = after_discard_writer.viewport(
            studio,
            request(&surface_focused, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(undone_missing["tab_restored"], false);
        assert_eq!(undone_missing["tab_return_reason"], "no_previous_tab");
        assert!(undone_missing["hint"].as_str().is_some());
        assert_eq!(undone_missing["studio_controls"]["active_tab"], true);
        after_discard_writer.close(studio);
    });
}

#[test]
fn save_scene_as_and_staged_save_retarget_parked_tab_returns_without_false_self_restore() {
    use engine_scene::viewport::ViewportOp;

    const RENAMED: &str = "scenes/other_renamed.scene.json";
    const RENAMED_2: &str = "scenes/other_renamed_2.scene.json";

    // 1. Save Scene As on an open map tab renames parked maps' recorded tab returns so
    //    viewport.undo restores the renamed tab instead of reporting previous_tab_closed,
    //    while document replacement (`new_blank_scene`) still reports previous_tab_closed.
    hosted(false, |studio, sessions| {
        let root = studio.files.project_root.clone().unwrap();
        std::fs::copy(root.join(MAIN), root.join(OTHER)).unwrap();
        studio.files.register_map_entry(OTHER);
        studio.open_project_file(OTHER);
        assert_eq!(studio.current_map_path(), OTHER);

        let (mut viewer, mut writer) = connect(studio, sessions);
        let parked_read = viewer.read(studio);
        assert_eq!(parked_read["studio_controls"], Value::Null);
        let focused = writer.viewport(
            studio,
            request(&parked_read, controls(json!({"active_tab": true})), false),
            true,
        );
        assert_eq!(studio.current_map_path(), MAIN);
        assert_eq!(focused["studio_controls"]["active_tab"], true);

        studio.open_project_file(OTHER);
        assert_eq!(studio.current_map_path(), OTHER);
        studio.save_scene_to(&root.join(RENAMED)).unwrap();
        assert_eq!(studio.current_map_path(), RENAMED);

        studio.open_project_file(MAIN);
        assert_eq!(studio.current_map_path(), MAIN);
        let preview = viewer.viewport(
            studio,
            request(&focused, json!({"op": "viewport.undo"}), true),
            true,
        );
        assert_eq!(preview["tab_restored"], true);
        assert!(
            preview["hint"]
                .as_str()
                .is_some_and(|h| h.contains("would undo")),
            "{preview}"
        );
        assert_eq!(studio.current_map_path(), MAIN);

        let restored = writer.viewport(
            studio,
            request(&focused, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(restored["tab_restored"], true);
        assert_eq!(restored["hint"], Value::Null);
        assert_eq!(studio.current_map_path(), RENAMED);

        let redone_first = writer.viewport(
            studio,
            request(&restored, json!({"op": "viewport.redo"}), false),
            true,
        );
        assert_eq!(studio.current_map_path(), MAIN);
        let _ = redone_first;

        // Exercise Studio's own `apply_viewport` undo after a `Save Scene As` rename (the path
        // that logs `"Previous Studio tab was closed"` on `LocalTabReturn::Closed`).
        studio.open_project_file(RENAMED);
        studio.save_scene_to(&root.join(RENAMED_2)).unwrap();
        assert_eq!(studio.current_map_path(), RENAMED_2);
        studio.open_project_file(MAIN);
        assert_eq!(studio.current_map_path(), MAIN);
        let console_before = studio.console.len();
        studio
            .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
            .unwrap();
        assert_eq!(studio.current_map_path(), RENAMED_2);
        assert!(
            !studio.console[console_before..]
                .iter()
                .any(|e| e.text.contains("Previous Studio tab was closed")),
            "Studio view undo must restore renamed return tab without logging closed"
        );

        let parked_after_studio_undo = viewer.read(studio);
        let redone = writer.viewport(
            studio,
            request(
                &parked_after_studio_undo,
                json!({"op": "viewport.redo"}),
                false,
            ),
            true,
        );
        assert_eq!(studio.current_map_path(), MAIN);

        studio.open_project_file(RENAMED_2);
        studio.new_blank_scene("Replaced", 32);
        studio.open_project_file(MAIN);
        let closed_after_replace = writer.viewport(
            studio,
            request(&redone, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(closed_after_replace["tab_restored"], false);
        assert_eq!(
            closed_after_replace["tab_return_reason"],
            "previous_tab_closed"
        );
        viewer.close(studio);
        writer.close(studio);
    });

    // 2. Self-tab overwrite: focusing MAIN over open OTHER and then running Save Scene As onto
    //    OTHER overwrites OTHER with MAIN; undoing that view entry must report Closed rather than
    //    falsely reporting Restored to itself.
    let self_dir = tempfile::tempdir().unwrap();
    let self_root = self_dir.path();
    let mut self_studio = StudioState::new_with_sample();
    self_studio
        .bootstrap_and_open_sample_project(self_root)
        .unwrap();
    std::fs::copy(self_root.join(MAIN), self_root.join(OTHER)).unwrap();
    self_studio.files.register_map_entry(OTHER);
    self_studio.open_project_file(OTHER);
    assert_eq!(self_studio.current_map_path(), OTHER);
    let sessions_dir = tempfile::tempdir().unwrap();
    let sessions_path = sessions_dir.path().join("s");
    self_studio.open_project_file(MAIN);
    self_studio
        .start_sharing(Some(&sessions_path), std::sync::Arc::new(|| {}))
        .unwrap();
    self_studio.open_project_file(OTHER);
    let mut writer = Client::with_grants(&mut self_studio, &sessions_path, "writer", true, false);
    let read_bg = writer.read(&mut self_studio);
    writer.viewport(
        &mut self_studio,
        request(&read_bg, controls(json!({"active_tab": true})), false),
        true,
    );
    assert_eq!(self_studio.current_map_path(), MAIN);
    writer.close(&mut self_studio);
    self_studio.stop_sharing();

    self_studio.save_scene_to(&self_root.join(OTHER)).unwrap();
    assert_eq!(self_studio.current_map_path(), OTHER);
    let logs_before = self_studio.console.len();
    self_studio
        .apply_viewport(&[ViewportOp::Undo {}], self_studio.view_revision(), false)
        .unwrap();
    assert!(
        self_studio.console[logs_before..]
            .iter()
            .any(|e| e.text.contains("Previous Studio tab was closed")),
        "overwriting return tab OTHER via Save Scene As must report closed, not self-restored"
    );

    // 3. Unrooted staged project save renames the active map's tab key to `scenes/main.scene.json`
    //    and updates parked maps' tab_returns pointing to the old loose tab key.
    let loose_dir = tempfile::tempdir().unwrap();
    let mut unrooted = StudioState::new_with_sample();
    unrooted.entered_unrooted_workspace = true;
    unrooted.scene_path = loose_dir.path().join("loose_demo.scene.json");
    let first_key = unrooted.current_map_path();
    unrooted
        .files
        .open_or_focus_tab(crate::project_files::OpenTabKind::MapScene {
            rel_path: first_key.clone(),
        });
    unrooted
        .files
        .register_map_entry("scenes/second.scene.json");
    unrooted.parked_maps.insert(
        "scenes/second.scene.json".into(),
        crate::state::MapTabState::new(
            engine_scene::SceneDocument::new_template("Second", 32),
            std::path::PathBuf::from("scenes/second.scene.json"),
        ),
    );
    unrooted
        .files
        .open_or_focus_tab(crate::project_files::OpenTabKind::MapScene {
            rel_path: "scenes/second.scene.json".into(),
        });
    unrooted
        .activate_map_document("scenes/second.scene.json")
        .unwrap();
    unrooted.files.active_tab = unrooted
        .files
        .open_tabs
        .iter()
        .position(|t| t.canonical_path() == first_key)
        .unwrap();
    assert!(!unrooted.active_map_tab_focused());
    // Focus `scenes/second.scene.json` over `first_key` via Studio's shared viewport command bus,
    // recording `first_key` into `scenes/second.scene.json`'s `tab_returns`.
    unrooted
        .apply_viewport(
            &[ViewportOp::Studio {
                controls: engine_scene::viewport::studio::StudioPatch {
                    active_tab: Some(true),
                    ..Default::default()
                },
            }],
            unrooted.view_revision(),
            false,
        )
        .unwrap();
    assert!(unrooted.active_map_tab_focused());
    unrooted.activate_map_document(&first_key).unwrap();
    unrooted
        .files
        .open_or_focus_tab(crate::project_files::OpenTabKind::MapScene {
            rel_path: first_key,
        });
    let mut staged_draft = engine_scene::project::ProjectDraft::default();
    staged_draft
        .create(
            0,
            engine_scene::project::EmptyProject {
                name: "StagedProj".into(),
                tile_size: 32,
                start: Default::default(),
            },
            false,
            "studio",
        )
        .unwrap();
    let staged_dest = loose_dir.path().join("staged_proj");
    unrooted
        .save_current_session_into_staged_project(&staged_dest, &staged_draft)
        .unwrap();
    assert_eq!(unrooted.current_map_path(), "scenes/main.scene.json");
    unrooted
        .activate_map_document("scenes/second.scene.json")
        .unwrap();
    unrooted
        .files
        .open_or_focus_tab(crate::project_files::OpenTabKind::MapScene {
            rel_path: "scenes/second.scene.json".into(),
        });
    let unrooted_logs_before = unrooted.console.len();
    unrooted
        .apply_viewport(&[ViewportOp::Undo {}], unrooted.view_revision(), false)
        .unwrap();
    assert_eq!(unrooted.current_map_path(), "scenes/main.scene.json");
    assert!(
        !unrooted.console[unrooted_logs_before..]
            .iter()
            .any(|e| e.text.contains("Previous Studio tab was closed"))
    );
}

#[test]
fn start_play_picks_lowest_scene_id_across_archetypes_and_failed_conflict_autosave_stays_unowned() {
    use engine_scene::{EntityRecord, SceneDocument, SceneEntityId};

    // 1. Multi-archetype orthogonal fallback (#5299 #3): id 1 creates `(Transform, Name)`,
    //    id 2 creates `(Transform, Name, SpriteSource)` (`"PlayerSpawn"`), and id 3 lands in
    //    already-created `(Transform, Name)` (`"PlayerSpawn"`). `start_play` must pick id 2
    //    (lowest `SceneEntityId`), matching MCP `IsolatedSim::default_actor`.
    let mut ortho = SceneDocument::new_template("MultiArchetypeFallback", 32);
    let mut crate_prop = std::collections::BTreeMap::new();
    crate_prop.insert("engine.transform".into(), json!({"xy": [0.0, 0.0]}));
    crate_prop.insert("engine.name".into(), json!({"value": "Crate"}));
    ortho.entities.insert(
        SceneEntityId(1),
        EntityRecord {
            extra: Default::default(),
            id: SceneEntityId(1),
            prefab: None,
            components: crate_prop,
        },
    );
    let mut candidate_low = std::collections::BTreeMap::new();
    candidate_low.insert("engine.transform".into(), json!({"xy": [64.0, 32.0]}));
    candidate_low.insert("engine.name".into(), json!({"value": "PlayerSpawn"}));
    candidate_low.insert(
        "engine.sprite_source".into(),
        json!({"source": "sprites/hero.sprite.json"}),
    );
    ortho.entities.insert(
        SceneEntityId(2),
        EntityRecord {
            extra: Default::default(),
            id: SceneEntityId(2),
            prefab: None,
            components: candidate_low,
        },
    );
    let mut candidate_high = std::collections::BTreeMap::new();
    candidate_high.insert("engine.transform".into(), json!({"xy": [256.0, 32.0]}));
    candidate_high.insert("engine.name".into(), json!({"value": "PlayerSpawn"}));
    ortho.entities.insert(
        SceneEntityId(3),
        EntityRecord {
            extra: Default::default(),
            id: SceneEntityId(3),
            prefab: None,
            components: candidate_high,
        },
    );
    ortho.next_entity_id = 4;

    let mut studio = StudioState::new_with_sample();
    studio.doc = ortho;
    studio.start_play().unwrap();
    studio.step_play(0.05, glam::Vec2::X);
    let pie = studio.pie.as_ref().unwrap();
    let e2 = *pie.session.map.scene_to_ecs.get(&SceneEntityId(2)).unwrap();
    let e3 = *pie.session.map.scene_to_ecs.get(&SceneEntityId(3)).unwrap();
    assert_eq!(pie.player_entity, e2);
    assert!(
        pie.session
            .world()
            .get::<&engine_core::Transform>(e2)
            .unwrap()
            .position
            .x
            > 64.0
    );
    assert_eq!(
        pie.session
            .world()
            .get::<&engine_core::Transform>(e3)
            .unwrap()
            .position
            .x,
        256.0
    );
    studio.stop_play();

    // 2. Failed recovery write on save conflict (#5299 #5): when `<scene>.autosave.json` holds
    //    another process's copy and cannot be overwritten, neither `save_scene_to` nor `save_scene`
    //    may adopt the foreign digest into `studio.autosave_owned`.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut conflict_studio = StudioState::new_with_sample();
    conflict_studio
        .bootstrap_and_open_sample_project(root)
        .unwrap();
    let scene_path = conflict_studio.scene_path.clone();
    conflict_studio
        .paint_tile_at(glam::IVec2::new(2, 2), None)
        .unwrap();

    let mut external_doc = SceneDocument::load_from_path(&scene_path).unwrap();
    external_doc.name = "External Disk Edit".into();
    external_doc.write_snapshot_to(&scene_path).unwrap();

    let mut foreign_recovery = SceneDocument::new_template("ForeignRecovery", 32);
    foreign_recovery.name = "Foreign Autosave".into();
    let (autosave_path, foreign_sha) = foreign_recovery
        .write_autosave_with_digest(&scene_path)
        .unwrap();

    let mut perms = std::fs::metadata(&autosave_path).unwrap().permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&autosave_path, perms).unwrap();

    if std::fs::OpenOptions::new()
        .write(true)
        .open(&autosave_path)
        .is_err()
    {
        let err_to = conflict_studio
            .save_scene_to(&scene_path)
            .unwrap_err()
            .to_string();
        assert!(
            err_to.contains("recovery copy could not be written"),
            "{err_to}"
        );
        assert_eq!(conflict_studio.autosave_owned, None);

        let err_save = conflict_studio.save_scene().unwrap_err().to_string();
        assert!(
            err_save.contains("recovery copy could not be written"),
            "{err_save}"
        );
        assert_eq!(conflict_studio.autosave_owned, None);
    }

    let mut writable = std::fs::metadata(&autosave_path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    writable.set_readonly(false);
    std::fs::set_permissions(&autosave_path, writable).unwrap();

    let err_ok = conflict_studio.save_scene().unwrap_err().to_string();
    assert!(
        err_ok.contains("Your edits are kept unsaved and in its recovery copy."),
        "{err_ok}"
    );
    assert_eq!(
        conflict_studio.autosave_owned,
        engine_scene::document::map_recovery_digest(&scene_path)
    );
    assert_ne!(conflict_studio.autosave_owned, Some(foreign_sha));

    // 3. `save_map_document` via `CommandAction::SaveAll` on a modified parked map tab whose
    //    recovery sidecar write fails against a cross-platform directory obstacle (and against a
    //    readonly foreign sidecar when permissions enforce it), paired with an external on-disk
    //    edit: `Save All` refuses to overwrite the external edit and never adopts a phantom
    //    `autosave_owned` digest on the parked tab.
    let other_path = root.join(OTHER);
    std::fs::copy(root.join(MAIN), &other_path).unwrap();
    conflict_studio.files.register_map_entry(OTHER);
    conflict_studio.open_project_file(OTHER);
    assert_eq!(conflict_studio.current_map_path(), OTHER);
    conflict_studio
        .paint_specific_tile_at("Ground", glam::IVec2::new(99, 99), 3, None)
        .unwrap();
    conflict_studio.open_project_file(MAIN);
    conflict_studio.discard_map_document().unwrap();
    assert!(!conflict_studio.is_project_path_dirty(MAIN));
    assert!(conflict_studio.is_project_path_dirty(OTHER));

    let other_autosave = engine_scene::document::autosave_path_for(&other_path);
    std::fs::create_dir(&other_autosave).unwrap();

    conflict_studio.tick_autosave(61.0);
    assert_eq!(conflict_studio.parked_maps[OTHER].autosave_owned, None);

    let mut external_other = SceneDocument::load_from_path(&other_path).unwrap();
    external_other.name = "External Parked Edit".into();
    external_other.write_snapshot_to(&other_path).unwrap();
    let external_other_bytes = std::fs::read(&other_path).unwrap();

    conflict_studio.execute_command_action(crate::state::CommandAction::SaveAll);
    assert_eq!(std::fs::read(&other_path).unwrap(), external_other_bytes);
    let parked_err = conflict_studio
        .last_error_banner
        .as_deref()
        .unwrap_or_default();
    assert!(
        parked_err.contains(engine_scene::document::MAP_CHANGED_ON_DISK)
            && parked_err.contains("recovery copy could not be written"),
        "{parked_err}"
    );
    assert!(conflict_studio.is_project_path_dirty(OTHER));
    assert_eq!(conflict_studio.parked_maps[OTHER].autosave_owned, None);

    std::fs::remove_dir(&other_autosave).unwrap();
    let (_, foreign_other_sha) = foreign_recovery
        .write_autosave_with_digest(&other_path)
        .unwrap();
    let mut ro_other = std::fs::metadata(&other_autosave).unwrap().permissions();
    ro_other.set_readonly(true);
    std::fs::set_permissions(&other_autosave, ro_other).unwrap();
    if std::fs::OpenOptions::new()
        .write(true)
        .open(&other_autosave)
        .is_err()
    {
        conflict_studio.execute_command_action(crate::state::CommandAction::SaveAll);
        assert_eq!(std::fs::read(&other_path).unwrap(), external_other_bytes);
        assert_eq!(conflict_studio.parked_maps[OTHER].autosave_owned, None);
    }
    let mut rw_other = std::fs::metadata(&other_autosave).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)]
    rw_other.set_readonly(false);
    std::fs::set_permissions(&other_autosave, rw_other).unwrap();

    conflict_studio.execute_command_action(crate::state::CommandAction::SaveAll);
    assert_eq!(std::fs::read(&other_path).unwrap(), external_other_bytes);
    assert!(
        conflict_studio
            .last_error_banner
            .as_deref()
            .unwrap_or_default()
            .contains("Your edits are kept unsaved and in its recovery copy.")
    );
    assert_eq!(
        conflict_studio.parked_maps[OTHER].autosave_owned,
        engine_scene::document::map_recovery_digest(&other_path)
    );
    assert_ne!(
        conflict_studio.parked_maps[OTHER].autosave_owned,
        Some(foreign_other_sha)
    );
}

#[test]
fn live_studio_play_steps_interacts_journals_and_rolls_back_over_mcp_with_full_guards() {
    use engine_scene::first_steps::Step;

    hosted(true, |studio, sessions| {
        let pin_dir = tempfile::tempdir().unwrap();
        studio.pin_store_root = Some(pin_dir.path().to_path_buf());
        let (mut viewer, mut writer_only) = connect(studio, sessions);
        let mut runner = Client::with_grants(studio, sessions, "runner", true, true);

        // Argument validation runs before Play state.
        for bad in [
            json!({"play": {"ticks": 0}}),
            json!({"play": {"ticks": 601}}),
            json!({"play": {"movement": [1.5, 0.0]}}),
            json!({"play": {"movement": [0.0]}}),
            json!({"play": {"interact": "yes"}}),
            json!({"play": {"dry_run": 1}}),
            json!({"play": {"unknown": true}}),
            json!({"play": {}, "pick": [0.0, 0.0]}),
        ] {
            let err = runner.viewport(studio, bad, false);
            assert_eq!(err["code"], "invalid_arguments", "{err}");
            assert_eq!(err["mutated"], false);
        }
        let bad_tick = runner.viewport(studio, json!({"play": {"expected_tick": "01"}}), false);
        assert_eq!(bad_tick["code"], "invalid_id", "{bad_tick}");
        assert_eq!(bad_tick["mutated"], false);

        // Edit mode refuses with `studio_not_playing`.
        let stopped = runner.viewport(studio, json!({"play": {"ticks": 1}}), false);
        assert_eq!(stopped["code"], "studio_not_playing", "{stopped}");
        assert_eq!(stopped["mutated"], false);

        // Start Play via MCP (`view_revision` advances by 1).
        let before_play = runner.read(studio);
        let pre_camera = before_play["logical_center"].clone();
        let started = runner.viewport(
            studio,
            request(&before_play, controls(json!({"playing": true})), false),
            true,
        );
        assert_eq!(started["display"]["playing"], true);
        let play_view_rev = started["view_revision"].clone();

        // Reader can preview (`dry_run: true`), but `dry_run: false` refuses both reader and
        // `--write`-without-`--execute`.
        let reader_preview = viewer.viewport(
            studio,
            json!({"play": {"ticks": 5, "movement": [-1.0, 0.0], "dry_run": true}}),
            true,
        );
        assert_eq!(reader_preview["play"]["dry_run"], true);
        assert_eq!(reader_preview["play"]["mutated"], false);
        assert_eq!(reader_preview["play"]["tick_before"], "0");
        assert_eq!(reader_preview["play"]["tick_after"], "5");
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, 0);

        let reader_commit = viewer.viewport(studio, json!({"play": {"ticks": 1}}), false);
        assert_eq!(reader_commit["code"], "permission_denied");
        assert_eq!(reader_commit["got"], "read-only");
        assert_eq!(reader_commit["mutated"], false);

        let writer_commit = writer_only.viewport(studio, json!({"play": {"ticks": 1}}), false);
        assert_eq!(writer_commit["code"], "permission_denied");
        assert_eq!(writer_commit["got"], "no execute grant");
        assert_eq!(writer_commit["mutated"], false);

        // Lease held by `writer_only` blocks `runner`'s commit (`lease_held`), while reader preview still works.
        let leased = writer_only.rpc(
            studio,
            "tools/call",
            json!({"name": "session_lease", "arguments": {"op": "acquire", "dry_run": false}}),
        )["structuredContent"]["lease"]["lease_id"]
            .as_str()
            .unwrap()
            .to_owned();
        let lease_blocked = runner.viewport(studio, json!({"play": {"ticks": 1}}), false);
        assert_eq!(lease_blocked["code"], "lease_held", "{lease_blocked}");
        assert_eq!(lease_blocked["mutated"], false);
        let released = writer_only.rpc(
            studio,
            "tools/call",
            json!({
                "name": "session_lease",
                "arguments": {"op": "release", "lease_id": leased, "dry_run": false}
            }),
        );
        assert_eq!(released["isError"], false, "{released}");

        // Highlighting a Script tab during Play keeps Play owning the canvas (`studio.undo.origin()`
        // still matches `self.origin`), so `viewport` `play` continues to step cleanly!
        studio.open_project_file("behaviors/guide.pscript");
        assert!(!studio.active_map_tab_focused());
        let walked = runner.viewport(
            studio,
            json!({"play": {"ticks": 31, "movement": [-1.0, 0.0], "expected_tick": "0"}}),
            true,
        );
        assert_eq!(walked["play"]["mutated"], true);
        assert_eq!(walked["play"]["tick_after"], "31");
        assert_eq!(walked["play"]["recording"]["replay"], true);
        assert_eq!(walked["view_revision"], play_view_rev);
        assert_eq!(walked["revision"], before_play["revision"]);

        // Walk up to Rowan and trigger edge-triggered `interact: true` once on tick 40.
        let greeted = runner.viewport(
            studio,
            json!({
                "play": {
                    "ticks": 9,
                    "movement": [0.0, -1.0],
                    "interact": true,
                    "expected_tick": "31"
                }
            }),
            true,
        );
        assert_eq!(greeted["play"]["tick_after"], "40");
        assert_eq!(greeted["play"]["interacted"], "2");
        assert!(
            greeted["play"]["dialogue"]["text"]
                .as_str()
                .is_some_and(|s| s.contains("Welcome to Meadowbrook")),
            "{greeted}"
        );

        // Focus back on MAIN, pause with F9 (`comment_paused: true`), step 2 ticks while paused,
        // and verify audit recording (`Tier::Execute`).
        studio.open_project_file(MAIN);
        let current = runner.read(studio);
        let paused = runner.viewport(
            studio,
            request(&current, controls(json!({"comment_paused": true})), false),
            true,
        );
        assert_eq!(paused["studio_controls"]["comment_paused"], true);
        let paused_step = runner.viewport(
            studio,
            json!({"play": {"ticks": 2, "expected_tick": "40"}}),
            true,
        );
        assert_eq!(paused_step["play"]["tick_after"], "42");
        assert_eq!(paused_step["play"]["comment_paused"], true);
        assert_eq!(paused_step["studio_controls"]["comment_paused"], true);
        assert_eq!(
            paused_step["display"]["studio"]["play"]["comment_paused"],
            true
        );

        let audit_rows = actions(&mut runner, studio);
        assert!(
            audit_rows.iter().any(|row| {
                row["label"] == "Studio Play step"
                    && row["tier"] == "execute"
                    && row["tick_before"] == "40"
                    && row["tick_after"] == "42"
            }),
            "{audit_rows:?}"
        );

        // Undo comment_paused (`viewport.undo`), then undo `playing: true` (`viewport.undo`):
        // discards the entire Play fork, restores pre-Play camera, keeps `revision` unchanged, and
        // completes `FirstSteps` `Step::Play`!
        let unpaused = runner.viewport(
            studio,
            request(&paused_step, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(unpaused["studio_controls"]["comment_paused"], false);
        let rolled_back = runner.viewport(
            studio,
            request(&unpaused, json!({"op": "viewport.undo"}), false),
            true,
        );
        assert_eq!(rolled_back["display"]["playing"], false);
        assert_eq!(rolled_back["logical_center"], pre_camera);
        assert_eq!(rolled_back["revision"], before_play["revision"]);
        assert!(studio.first_steps().done(Step::Play));

        // Parked shared map refuses `viewport` `play` with `studio_play_unavailable`.
        studio.open_project_file(OTHER);
        studio.start_play().unwrap();
        let parked_refusal = runner.viewport(studio, json!({"play": {"ticks": 1}}), false);
        assert_eq!(
            parked_refusal["code"], "studio_play_unavailable",
            "{parked_refusal}"
        );
        assert_eq!(parked_refusal["got"], "shared map is parked");
        assert_eq!(parked_refusal["mutated"], false);
        studio.stop_play();

        viewer.close(studio);
        writer_only.close(studio);
        runner.close(studio);
    });
}

/// Previewing a switch to the shared map's parked tab gives the controls the switch gives, when
/// one of the two maps is 3D and has no tiles to show a panel for.
#[test]
fn a_tab_switch_between_spaces_previews_the_controls_it_gives() {
    use crate::state::{BottomTab, SimpleTab, UiMode};
    const SKY: &str = "scenes/sky.scene.json";
    for (shared, shown, context, drawer) in [
        (SKY, MAIN, "inspector", "problems"),
        (MAIN, SKY, "tiles", "tile_palette"),
    ] {
        hosted(false, |studio, sessions| {
            let root = studio.files.project_root.clone().unwrap();
            let map = engine_scene::SceneDocument::new_3d("Sky");
            std::fs::write(root.join(SKY), map.to_json_pretty().unwrap()).unwrap();
            studio.files.register_map_entry(SKY);
            // Sharing keeps to the map it began with.
            studio.stop_sharing();
            studio.open_project_file(shared);
            assert_eq!(studio.current_map_path(), shared);
            studio
                .start_sharing(Some(sessions), std::sync::Arc::new(|| {}))
                .unwrap();
            studio.open_project_file(shown);
            assert_eq!(studio.current_map_path(), shown);
            studio.simple_tab = SimpleTab::Tiles;
            studio.ui_mode = UiMode::Advanced;
            studio.bottom_tab = BottomTab::TilePalette;

            let mut writer = Client::connect(studio, sessions, "artist", true);
            let parked = writer.read(studio);
            assert_eq!(parked["studio_controls"], Value::Null, "{parked}");
            let focus =
                |dry_run: bool| request(&parked, controls(json!({"active_tab": true})), dry_run);
            let preview = writer.viewport(studio, focus(true), true);
            assert_eq!(studio.current_map_path(), shown);
            assert_eq!(preview["studio_controls"]["context"], context, "{shared}");
            assert_eq!(preview["studio_controls"]["drawer"], drawer, "{shared}");
            let done = writer.viewport(studio, focus(false), true);
            assert_eq!(studio.current_map_path(), shared);
            // Every control, so one added later cannot differ either.
            assert_eq!(
                preview["studio_controls"], done["studio_controls"],
                "{shared}"
            );
            writer.close(studio);
        });
    }
}
