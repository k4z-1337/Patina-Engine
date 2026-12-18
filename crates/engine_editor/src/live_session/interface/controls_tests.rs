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

#[test]
fn hosted_workspace_and_diagnostics_preview_commit_and_undo_together() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let cold = viewer.read(studio);
        absent(&cold, MAIN);
        assert_eq!(cold["studio_controls"]["grid"], true);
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
        let patch = json!({"grid":false,"theme":"light","mcp":true,"tool":"move"});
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
        let mut stale = edit.clone();
        stale["expected_revision"] = json!("99");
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
        assert_eq!(studio.theme, StudioTheme::PatinaLight);
        assert_eq!(studio.active_tool, StudioTool::Move);
        assert!(!studio.camera().show_grid);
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
fn strict_controls_and_parked_map_refusals_leave_both_views_intact() {
    hosted(false, |studio, sessions| {
        let (mut viewer, mut writer) = connect(studio, sessions);
        let before = viewer.read(studio);
        for dry_run in [true, false] {
            for bad in [
                controls(json!({"grid":null})),
                controls(json!({"theme":"sepia"})),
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
