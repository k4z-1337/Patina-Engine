//! A file an entity's component names, or that a material it names names, which is in the
//! project but cannot be opened (here, no read permission), is reported by `scene_validate` and
//! Studio's Problems list alike (`scene.asset_unreadable`), with the entity, the file, its kind
//! and export's own reason. Export opens a file before it measures it or reads its sidecar, so
//! that is the file's one problem. Validation opens the file and reads nothing.
//!
//! Unix only: a file is made unreadable by its permission bits (`0o000`), which `std` sets only
//! on Unix.
#![cfg(unix)]
use super::file_caps::{
    BELL, FILE_CAP, INK, NOISE, SPARK, component, edit_json, export_for_real, fixture, put, sparse,
};
use super::meadowbrook::open;
use super::preflight_files::SHADER;
use super::rename_prefab_references::{KIT, MAIN};
use super::uncompilable_script::{export_error, mcp_problems, studio, studio_problems};
use engine_scene::preview::{ASSET_MISSING, ASSET_TOO_LARGE, ASSET_UNREADABLE};
use serde_json::{Value, json};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

pub(super) fn lock(root: &Path, file: &str) {
    std::fs::set_permissions(root.join(file), std::fs::Permissions::from_mode(0o000)).unwrap();
}

pub(super) fn unlock(root: &Path, file: &str) {
    std::fs::set_permissions(root.join(file), std::fs::Permissions::from_mode(0o644)).unwrap();
}

/// The problem validation reports for entity `id`'s `kind` file `file`, named through
/// `material` when one names it, which cannot be opened.
fn problem(id: u64, kind: &str, file: &str, material: Option<&str>) -> Value {
    let what = if kind == "audio" { "sound" } else { kind };
    let (subject, fix) = match material {
        Some(m) => (
            format!("material `{m}` names a {what} `{file}` that"),
            "fix the material",
        ),
        None => (
            format!("{what} `{file}`"),
            "choose another in the Inspector",
        ),
    };
    let mut p = json!({
        "severity": "error",
        "message": format!("Entity #{id}'s {subject} cannot be read ({file}: Permission denied (os error 13)), so export refuses this map. Make the file readable, or {fix}."),
        "entity": id.to_string(),
        "asset_ref": file,
        "code": ASSET_UNREADABLE,
        "asset_kind": kind,
    });
    if let Some(m) = material {
        p["material"] = json!(m);
    }
    p
}

fn denied(file: &str) -> String {
    format!("{file}: Permission denied (os error 13)")
}

/// Each kind of file, once unreadable, is reported on its entity word for word alike in both
/// hosts. Preflight and export refuse each in export's words; preflight judges a material's
/// shader and textures as the export's copy reads them (item 84). Studio's Play still starts.
#[test]
fn every_unreadable_file_is_reported_alike() {
    let cases = [
        (BELL, problem(2, "audio", BELL, None), Some(denied(BELL))),
        (SPARK, problem(4, "image", SPARK, None), Some(denied(SPARK))),
        (
            INK,
            problem(3, "material", INK, None),
            Some(format!("Scene entity 3 material {INK}: {}", denied(INK))),
        ),
        (
            SHADER,
            problem(3, "shader", SHADER, Some(INK)),
            Some(denied(SHADER)),
        ),
        (
            NOISE,
            problem(3, "texture", NOISE, Some(INK)),
            Some(denied(NOISE)),
        ),
    ];
    for (file, want, preflight) in cases {
        let (_p, root) = fixture();
        lock(&root, file);
        let mut c = open(&root, true);
        assert_eq!(mcp_problems(&mut c), std::slice::from_ref(&want), "{file}");
        assert_eq!(export_error(&mut c), preflight, "{file}");
        // The real export refuses each, the material in its own words.
        let real = match file {
            INK => format!("Scene entity 3 material {INK}: {}", denied(INK)),
            _ => denied(file),
        };
        assert_eq!(export_for_real(&mut c), Some(real), "{file}");
        drop(c);
        let mut s = studio(&root);
        assert_eq!(studio_problems(&s), [want], "{file}");
        assert!(s.start_play().is_ok(), "{file}");
        unlock(&root, file);
    }
}

/// Export opens a file before it measures it or reads a sound's sidecar, so an unreadable file
/// that is also over its limit, or whose sidecar export refuses, has this one problem. A missing
/// file keeps its own.
#[test]
fn an_unreadable_file_is_its_one_problem() {
    let (_p, root) = fixture();
    sparse(&root, BELL, FILE_CAP + 1);
    lock(&root, BELL);
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), [problem(2, "audio", BELL, None)]);
    assert_eq!(export_error(&mut c), Some(denied(BELL)));
    drop(c);
    unlock(&root, BELL);
    // Readable again, the size is what export refuses next.
    let mut c = open(&root, true);
    let codes: Vec<_> = mcp_problems(&mut c)
        .iter()
        .map(|p| p["code"].clone())
        .collect();
    assert_eq!(codes, [json!(ASSET_TOO_LARGE)]);
    drop(c);

    let (_q, root) = fixture();
    std::fs::create_dir(root.join(format!("{BELL}.meta.json"))).unwrap();
    lock(&root, BELL);
    let mut c = open(&root, true);
    assert_eq!(mcp_problems(&mut c), [problem(2, "audio", BELL, None)]);
    assert_eq!(studio_problems(&studio(&root)), mcp_problems(&mut c));
    drop(c);
    unlock(&root, BELL);

    let (_r, root) = fixture();
    std::fs::remove_file(root.join(BELL)).unwrap();
    let mut c = open(&root, true);
    let codes: Vec<_> = mcp_problems(&mut c)
        .iter()
        .map(|p| p["code"].clone())
        .collect();
    assert_eq!(codes, [json!(ASSET_MISSING)]);
}

/// A sound in the kit prefab file, or on the instance itself, is reported on the instance (#12);
/// one shared by two entities is reported on each.
#[test]
fn prefab_instance_and_shared_files_are_judged_alike() {
    for in_prefab in [true, false] {
        let (_p, root) = fixture();
        sparse(&root, "audio/kit.ogg", 16);
        lock(&root, "audio/kit.ogg");
        let sound = component("engine.audio_emitter_2d", json!({"sound": "audio/kit.ogg"}));
        if in_prefab {
            edit_json(&root, KIT, |k| {
                k["components"]["engine.audio_emitter_2d"] = sound
            });
        } else {
            put(&root, "12", "engine.audio_emitter_2d", sound);
        }
        let mut c = open(&root, true);
        let mcp = mcp_problems(&mut c);
        assert_eq!(
            mcp,
            [problem(12, "audio", "audio/kit.ogg", None)],
            "{in_prefab}"
        );
        assert_eq!(studio_problems(&studio(&root)), mcp, "{in_prefab}");
        unlock(&root, "audio/kit.ogg");
    }
    let (_p, root) = fixture();
    put(
        &root,
        "5",
        "engine.audio_emitter_2d",
        component("engine.audio_emitter_2d", json!({"sound": BELL})),
    );
    lock(&root, BELL);
    let mut c = open(&root, true);
    let mcp = mcp_problems(&mut c);
    assert_eq!(
        mcp,
        [
            problem(2, "audio", BELL, None),
            problem(5, "audio", BELL, None)
        ]
    );
    assert_eq!(studio_problems(&studio(&root)), mcp);
    unlock(&root, BELL);
}

/// Making the file readable clears both hosts, and export then accepts the map; validating an
/// unreadable file changes no file, and both hosts still save.
#[test]
fn making_it_readable_clears_both_hosts_and_validation_refuses_nothing() {
    let (_p, root) = fixture();
    lock(&root, SPARK);
    let before = std::fs::read(root.join(MAIN)).unwrap();
    let mut c = open(&root, true);
    let mut s = studio(&root);
    let first = c.call("scene_validate", json!({}), true);
    assert_eq!(c.call("scene_validate", json!({}), true), first);
    assert_eq!(std::fs::read(root.join(MAIN)).unwrap(), before);
    assert_eq!(studio_problems(&s).len(), 1);
    c.call("scene_save", json!({"expected_revision": "0"}), true);
    s.save_scene().unwrap();
    unlock(&root, SPARK);
    assert_eq!(mcp_problems(&mut c), Vec::<Value>::new());
    s.refresh_validation();
    assert_eq!(studio_problems(&s), Vec::<Value>::new());
    assert_eq!(export_error(&mut c), None);
}
