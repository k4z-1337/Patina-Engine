//! A sound's optional loop sidecar (`<sound>.meta.json`) must be readable and parse as loop
//! metadata when present. `scene_validate` and Studio's Problems list report each refusal
//! alike (`scene.sound_sidecar_unusable`), with the entity, sidecar and export's own reason.
//! Oversized files here are sparse, so they take no disk space. The
//! symlinked and unreadable sidecars are Unix only: `std` sets permission bits only there, and
//! a link elsewhere needs a privilege a test cannot count on. The rest runs everywhere.
use super::file_caps::{BELL, component, edit_json, export_for_real, fixture, put, sparse};
use super::meadowbrook::open;
use super::rename_prefab_references::{KIT, MAIN};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use engine_scene::preview::{ASSET_MISSING, ASSET_TOO_LARGE, SOUND_SIDECAR_UNUSABLE};
use serde_json::{Value, json};
#[cfg(unix)]
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;

const LIMIT: u64 = 1 << 20;
const EMITTER: &str = "engine.audio_emitter_2d";

fn sidecar(sound: &str) -> String {
    format!("{sound}.meta.json")
}

/// The problem validation reports for entity `id`'s sound `sound`, whose sidecar export refuses
/// with `reason`.
fn problem(id: u64, sound: &str, reason: &str) -> Value {
    let side = sidecar(sound);
    json!({
        "severity": "error",
        "message": format!("Entity #{id}'s sound `{sound}` has a loop sidecar `{side}` export cannot read ({reason}), so export refuses this map. Fix or remove the sidecar; a sound needs none."),
        "entity": id.to_string(),
        "asset_ref": side,
        "code": SOUND_SIDECAR_UNUSABLE,
        "asset_kind": "sound_sidecar",
    })
}

/// Each sidecar export refuses, by how [`make`] sets it up on `sound`, with export's words.
fn refused(sound: &str) -> Vec<(&'static str, String)> {
    let side = sidecar(sound);
    vec![
        (
            "malformed JSON",
            format!("{side}: EOF while parsing an object at line 1 column 1"),
        ),
        (
            "wrong-typed field",
            format!(r#"{side}: invalid type: string "bad", expected u64 at line 1 column 27"#),
        ),
        (
            "invalid key",
            format!("{side}: key must be a string at line 1 column 3"),
        ),
        (
            "not UTF-8",
            format!("{side}: expected value at line 1 column 1"),
        ),
        (
            "too large",
            format!("{side} exceeds the {LIMIT}-byte sprite import limit"),
        ),
        (
            "a folder",
            format!("missing or invalid sprite file: {side}"),
        ),
        #[cfg(unix)]
        (
            "a symlink",
            format!("sprite project paths may not contain symlinks: {side}"),
        ),
        #[cfg(unix)]
        (
            "a dangling symlink",
            format!("sprite project paths may not contain symlinks: {side}"),
        ),
        #[cfg(unix)]
        (
            "unreadable",
            format!("{side}: Permission denied (os error 13)"),
        ),
    ]
}

/// Makes `sound`'s sidecar `what` (one of [`refused`]'s cases).
fn make(root: &Path, sound: &str, what: &str) {
    let p = root.join(sidecar(sound));
    match what {
        "malformed JSON" => std::fs::write(&p, "{").unwrap(),
        "wrong-typed field" => std::fs::write(&p, r#"{"loop_start_samples":"bad"}"#).unwrap(),
        "invalid key" => std::fs::write(&p, "{ x").unwrap(),
        "not UTF-8" => std::fs::write(&p, [0xff, 0xfe]).unwrap(),
        "too large" => sparse(root, &sidecar(sound), LIMIT + 1),
        "a folder" => std::fs::create_dir(&p).unwrap(),
        #[cfg(unix)]
        "a symlink" => {
            std::fs::write(root.join("audio/loop.json"), "{}").unwrap();
            symlink(root.join("audio/loop.json"), &p).unwrap();
        }
        #[cfg(unix)]
        "a dangling symlink" => symlink(root.join("audio/nowhere.json"), &p).unwrap(),
        #[cfg(unix)]
        "unreadable" => {
            std::fs::write(&p, r#"{"volume_db": -3}"#).unwrap();
            std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).unwrap();
        }
        _ => unreachable!("{what}"),
    }
}

/// Makes `sound`'s sidecar readable again, so the project can be cleaned up.
#[cfg(unix)]
fn unlock(root: &Path, sound: &str) {
    let p = root.join(sidecar(sound));
    if p.is_file() && !p.is_symlink() {
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
    }
}

/// Every sidecar export refuses is reported on the entity whose sound it belongs to, word for
/// word alike in both hosts, with the reason from preflight and export. Studio Play still starts.
#[test]
fn every_sidecar_export_refuses_is_reported_alike() {
    for (what, words) in refused(BELL) {
        let (_p, root) = fixture();
        make(&root, BELL, what);
        let mut c = open(&root, true);
        let problems = mcp_problems(&mut c);
        let preflight = export_error(&mut c);
        let export = export_for_real(&mut c);
        drop(c);
        let mut s = studio(&root);
        assert_eq!(
            (problems, preflight, export),
            (
                vec![problem(2, BELL, &words)],
                Some(words.clone()),
                Some(words.clone())
            ),
            "{what}"
        );
        assert_eq!(studio_problems(&s), [problem(2, BELL, &words)], "{what}");
        assert!(s.start_play().is_ok(), "{what}");
        #[cfg(unix)]
        unlock(&root, BELL);
    }
}

/// A missing sidecar, valid metadata, unknown keys and valid JSON at the size limit are clean.
#[test]
fn a_missing_or_accepted_sidecar_is_clean() {
    let side = sidecar(BELL);
    let mut at_limit = b"{}".to_vec();
    at_limit.resize(usize::try_from(LIMIT).unwrap(), b' ');
    let cases = [
        ("none", None),
        ("good", Some(br#"{"volume_db": -3}"#.to_vec())),
        (
            "unknown key",
            Some(br#"{"version":4294967296,"loop_start_samples":5,"other":true}"#.to_vec()),
        ),
        ("at limit", Some(at_limit)),
    ];
    for (what, bytes) in cases {
        let (_p, root) = fixture();
        if let Some(bytes) = bytes {
            std::fs::write(root.join(&side), bytes).unwrap();
        }
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{what}");
        assert_eq!(export_error(&mut c), None, "{what}");
        assert_eq!(
            studio_problems(&studio(&root)),
            Vec::<Value>::new(),
            "{what}"
        );
    }
}

/// A sound in the kit prefab file, on the instance, or set by the instance over the prefab's,
/// is judged by its own sidecar and reported on the instance (#12).
#[test]
fn prefab_and_instance_sounds_are_judged_alike() {
    let words = format!(
        "missing or invalid sprite file: {}",
        sidecar("audio/kit.ogg")
    );
    for case in ["prefab", "instance", "override"] {
        let (_p, root) = fixture();
        sparse(&root, "audio/kit.ogg", 16);
        make(&root, "audio/kit.ogg", "a folder");
        let kit = component(EMITTER, json!({"sound": "audio/kit.ogg"}));
        match case {
            "prefab" => edit_json(&root, KIT, |k| k["components"][EMITTER] = kit),
            "instance" => put(&root, "12", EMITTER, kit),
            _ => {
                edit_json(&root, KIT, |k| {
                    k["components"][EMITTER] = component(EMITTER, json!({"sound": BELL}));
                });
                put(&root, "12", EMITTER, json!({"sound": "audio/kit.ogg"}));
            }
        }
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(mcp, [problem(12, "audio/kit.ogg", &words)], "{case}");
        assert_eq!(studio_problems(&studio(&root)), mcp, "{case}");
        assert_eq!(export_error(&mut c), Some(words.clone()), "{case}");
    }
}

/// Export reads a sound before its sidecar, so a missing or oversized sound keeps its one
/// problem; a sound shared by two entities is reported on each, once.
#[test]
fn the_sound_keeps_its_own_problem_and_nothing_is_reported_twice() {
    let (_p, root) = fixture();
    make(&root, BELL, "a folder");
    std::fs::remove_file(root.join(BELL)).unwrap();
    let mut c = open(&root, true);
    let codes = |c: &mut super::Client| -> Vec<Value> {
        mcp_problems(c)
            .iter()
            .map(|p| json!([p["entity"], p["code"]]))
            .collect()
    };
    assert_eq!(codes(&mut c), [json!(["2", ASSET_MISSING])]);
    assert_eq!(
        export_error(&mut c),
        Some(format!("missing or invalid sprite file: {BELL}"))
    );
    sparse(&root, BELL, (64 << 20) + 1);
    assert_eq!(codes(&mut c), [json!(["2", ASSET_TOO_LARGE])]);
    assert_eq!(studio_problems(&studio(&root)), mcp_problems(&mut c));
    drop(c);

    sparse(&root, BELL, 16);
    put(
        &root,
        "4",
        EMITTER,
        component(EMITTER, json!({"sound": BELL})),
    );
    let words = format!("missing or invalid sprite file: {}", sidecar(BELL));
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(mcp, [problem(2, BELL, &words), problem(4, BELL, &words)]);
    assert_eq!(studio_problems(&studio(&root)), mcp);
}

/// Removing the sidecar, or replacing it with one export accepts, clears both hosts, and export
/// then accepts the map.
#[test]
fn fixing_or_removing_the_sidecar_clears_both_hosts() {
    let side = sidecar(BELL);
    for fix in ["remove", "replace", "repair JSON"] {
        let (_p, root) = fixture();
        make(
            &root,
            BELL,
            if fix == "repair JSON" {
                "malformed JSON"
            } else {
                "a folder"
            },
        );
        let mut c = open(&root, true);
        let mut s = studio(&root);
        assert_eq!(mcp_problems(&mut c).len(), 1, "{fix}");
        assert_eq!(studio_problems(&s).len(), 1, "{fix}");
        if fix != "repair JSON" {
            std::fs::remove_dir(root.join(&side)).unwrap();
        }
        if fix != "remove" {
            std::fs::write(root.join(&side), r#"{"loop_start_secs": 0.5}"#).unwrap();
        }
        assert_eq!(mcp_problems(&mut c), Vec::<Value>::new(), "{fix}");
        s.refresh_validation();
        assert_eq!(studio_problems(&s), Vec::<Value>::new(), "{fix}");
        assert_eq!(export_error(&mut c), None, "{fix}");
    }
}

/// Validating a map whose sidecar export refuses changes no file, and both hosts still save it.
#[test]
fn a_refused_sidecar_refuses_nothing_else() {
    let (_p, root) = fixture();
    make(&root, BELL, "too large");
    let before = std::fs::read(root.join(MAIN)).unwrap();
    let side = std::fs::metadata(root.join(sidecar(BELL))).unwrap().len();
    let mut c = open(&root, true);
    let first = c.call("scene_validate", json!({}), true);
    assert_eq!(c.call("scene_validate", json!({}), true), first);
    assert_eq!(first["revision"], "0");
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), before);
    assert_eq!(
        std::fs::metadata(root.join(sidecar(BELL))).unwrap().len(),
        side
    );
    c.call("scene_save", json!({"expected_revision": "0"}), true);
    drop(c);
    let mut s = studio(&root);
    s.save_scene().unwrap();
    assert_eq!(studio_problems(&s).len(), 1);
}
