//! An independent annotated format and binary companions, exercised on native and WASI.
use engine_core::digest::sha256_hex;
use engine_upgrade::{
    Companion, EncodedDocument, FileStatus, Format, FormatInfo, Issue, PlanStatus, Registry, Step,
    StepContext, StepNotes, UpgradePlan, version_field,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

const MAP: &str = "a.map";
const RAW: &str = "b.raw";
const DEP: &str = "palette.map";
const CREATE: &str = "parts/new.bin";
const REPLACE: &str = "parts/tiles.bin";
const RETIRE: &str = "parts/legacy.bin";
const ORIGINAL: &str = "# 雪 \"v\" : 1\r\n{ \"v\" : 1, \"unknown\": [2.5000, \"⛄\"] }\r\n";
const EDITED: &str = "# 雪 \"v\" : 1\r\n{ \"v\" : 2, \"unknown\": [2.5000, \"⛄\"] }\r\n";
const CURRENT: &[u8] = b"# ochre\r\n{\"v\" : 2}\r\n";
const COMMENT: &[u8] = b"# umber\r\n{\"v\" : 2}\r\n";
const OLD: &[u8] = b"\xfa\0old";
const OBSOLETE: &[u8] = b"\0\xfdlegacy";
const LEGACY_MAPS: [&str; 3] = [
    "scenes/aux.map",
    "scenes/Act 1: Start.map",
    "scenes/.draft.map",
];

// The publication order is independent of both directory order and owner emission order.
type Transition = (&'static str, Option<&'static [u8]>, Option<&'static [u8]>);
const OUTPUTS: [Transition; 5] = [
    (CREATE, None, Some(b"\xff\0new")),
    (REPLACE, Some(OLD), Some(b"\0tiles\xfe")),
    (MAP, Some(ORIGINAL.as_bytes()), Some(EDITED.as_bytes())),
    (RAW, Some(b"\xff\x01\0\x80"), Some(b"\xff\x02\0\x80")),
    (RETIRE, Some(OBSOLETE), None),
];
type Image = BTreeMap<&'static str, &'static [u8]>;

fn image(published: usize) -> Image {
    let mut files = Image::from([(DEP, CURRENT)]);
    for (i, (path, before, after)) in OUTPUTS.into_iter().enumerate() {
        let bytes = if i < published { after } else { before };
        if let Some(bytes) = bytes {
            files.insert(path, bytes);
        }
    }
    files
}

fn legacy_image(path: &'static str, published: usize) -> Image {
    let mut files = image(published);
    let data = files.remove(MAP).unwrap();
    files.insert(path, data);
    files
}

struct Owner {
    extra: Vec<String>,
    required: Option<&'static str>,
}

impl Format for Owner {
    fn info(&self) -> FormatInfo {
        FormatInfo {
            id: "test.board",
            name: "Board",
            current: 2,
        }
    }

    fn owns(&self, path: &str) -> bool {
        path.ends_with(".map") || path == RAW
    }

    fn required_path(&self) -> Option<&'static str> {
        self.required
    }

    fn owns_companion(&self, owner: &str, path: &str) -> bool {
        owner.ends_with(".map") && path != "foreign.bin"
    }

    fn decode(&self, path: &str, bytes: &[u8]) -> Result<Value, Issue> {
        let invalid = || Issue::new("board.invalid", path, "Restore the board header.");
        if path == RAW {
            let [0xff, version, ..] = bytes else {
                return Err(invalid());
            };
            return Ok(json!({"v":version}));
        }
        let (_, body) = std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.split_once("\r\n"))
            .ok_or_else(invalid)?;
        serde_json::from_str(body).map_err(|_| invalid())
    }

    fn version_of(&self, doc: &Value) -> Result<u32, String> {
        version_field(doc, "v", 0)
    }

    fn set_version(&self, doc: &mut Value, version: u32) {
        doc["v"] = json!(version);
    }

    fn steps(&self) -> Vec<Step> {
        let mut steps = vec![Step {
            from: 1,
            summary: "Update the board.",
            apply: |_, _| Ok(StepNotes::change("Use revision 2.")),
        }];
        if self.required.is_some() {
            steps.insert(
                0,
                Step {
                    from: 0,
                    summary: "Create the required board.",
                    apply: |_, _| Ok(StepNotes::default()),
                },
            );
        }
        steps
    }

    fn encode(
        &self,
        ctx: &StepContext<'_>,
        original: Option<&[u8]>,
        doc: Value,
    ) -> Result<EncodedDocument, String> {
        let Some(bytes) = original else {
            return Ok(EncodedDocument::text(format!("# generated\r\n{doc}\r\n")));
        };
        if ctx.path == RAW {
            let mut raw = bytes.to_vec();
            raw[1] = u8::try_from(self.version_of(&doc)?).map_err(|_| "bad version")?;
            return Ok(EncodedDocument::binary(raw));
        }
        if doc["break_encoder"] == true {
            return Ok(EncodedDocument::text("invalid".into()));
        }
        // Edit only the version token in the body. The annotation repeats that token.
        let (note, body) = std::str::from_utf8(bytes)
            .map_err(|_| "bad text")?
            .split_once("\r\n")
            .ok_or("missing annotation")?;
        let (left, right) = body.split_once("\"v\" : 1").ok_or("missing token")?;
        let mut out = EncodedDocument::text(format!("{note}\r\n{left}\"v\" : {}{right}", doc["v"]));
        out.companions = vec![
            Companion::Retire {
                path: RETIRE.into(),
                expected_sha256: sha256_hex(OBSOLETE),
            },
            Companion::Replace {
                path: REPLACE.into(),
                expected_sha256: sha256_hex(OLD),
                bytes: b"\0tiles\xfe".to_vec(),
            },
            Companion::Create {
                path: CREATE.into(),
                bytes: b"\xff\0new".to_vec(),
            },
        ];
        for path in &self.extra {
            out.companions.push(if ctx.project_files.contains(path) {
                Companion::Replace {
                    path: path.clone(),
                    expected_sha256: sha256_hex(OLD),
                    bytes: vec![0xff],
                }
            } else {
                Companion::Create {
                    path: path.clone(),
                    bytes: vec![0xff],
                }
            });
        }
        Ok(out)
    }
}

fn registry<'a>(extra: impl IntoIterator<Item = &'a str>) -> Registry {
    let mut registry = Registry::new();
    registry
        .register(Box::new(Owner {
            extra: extra.into_iter().map(str::to_owned).collect(),
            required: None,
        }))
        .unwrap();
    registry
}

fn plan<'a>(files: &Image, extra: impl IntoIterator<Item = &'a str>) -> UpgradePlan {
    let paths: Vec<_> = files.keys().rev().map(|p| (*p).to_owned()).collect();
    registry(extra).plan(&paths, &mut |p| {
        files.get(p).map(|b| b.to_vec()).ok_or_else(|| p.into())
    })
}

#[test]
fn reviewed_bytes_include_annotations_binary_outputs_and_absence() {
    let source = image(0);
    let review = plan(&source, None);
    assert_eq!(review.status, PlanStatus::Ready, "{}", review.to_text());
    let paths: Vec<_> = source.keys().map(|p| (*p).to_owned()).collect();
    assert_eq!(
        review,
        registry(None).plan(&paths, &mut |p| Ok(source[p].to_vec()))
    );
    assert_eq!(review.writes().len(), 1);
    assert_eq!(review.writes()[MAP].text, EDITED);
    let fingerprint = |bytes: &[u8]| {
        json!({
            "sha256":sha256_hex(bytes), "bytes":u64::try_from(bytes.len()).unwrap()
        })
    };
    let inputs = [MAP, RAW, DEP, RETIRE, CREATE, REPLACE]
        .map(|path| json!({"path":path, "before":source.get(path).copied().map(fingerprint)}));
    let mut expected = Vec::new();
    for (path, before, after) in OUTPUTS {
        assert_eq!(review.output_bytes(path), after, "{path}");
        let action = match (before, after) {
            (None, _) => "create",
            (_, None) => "retire",
            _ => "replace",
        };
        let owner = if path == RAW { RAW } else { MAP };
        let encoding = if path == MAP { "text" } else { "binary" };
        expected.push(json!({
            "path":path, "owner":owner, "action":action, "encoding":encoding,
            "before":before.map(fingerprint), "after":after.map(fingerprint)
        }));
    }
    let report = review.to_json();
    assert_eq!(report["inputs"], json!(inputs));
    assert_eq!(report["outputs"], json!(expected));
    // Text is 56 UTF-8 bytes. Both generations carry the 4-byte raw primary.
    assert_eq!(
        report["storage"],
        json!({"backup_bytes":73,"staged_bytes":72})
    );
    assert_eq!(review.output_bytes(DEP), None);
    assert_eq!(
        review.plan_id,
        "f65ce2c9521e707e3d965bd63a3f67d81ac09f2653f1150919b6622872cea6d9"
    );
    let mut changed = source;
    changed.insert(DEP, COMMENT);
    let saved = plan(&changed, None);
    assert_eq!(saved.outputs, review.outputs);
    assert_ne!(saved.plan_id, review.plan_id);
    let reopened = plan(&image(OUTPUTS.len()), None);
    assert_eq!(reopened.status, PlanStatus::Current);
    assert!(reopened.outputs.is_empty());
}

fn blocked(review: UpgradePlan, owner: &str, code: &str) {
    assert_eq!(review.status, PlanStatus::Blocked, "{}", review.to_text());
    let report = review.files.iter().find(|f| f.path == owner).unwrap();
    let issue = report.issue.as_ref().unwrap();
    assert_eq!(issue.code, code, "{issue:?}");
    assert!(!issue.hint.is_empty());
    assert!(review.outputs.iter().all(|o| o.owner != owner));
}

fn comparison(error: &Value, path: &str, expected: &str, got: &str) {
    assert_eq!(error["path"], path);
    assert_eq!(error["expected"], expected);
    assert_eq!(error["got"], got);
    assert!(error.get("comparison").is_none());
}

#[test]
fn reject_collisions_unsafe_names_and_unowned_companions() {
    for path in [
        CREATE,
        "parts/NEW.bin",
        "parts/new.bin/tail",
        "parts",
        MAP,
        RAW,
    ] {
        blocked(plan(&image(0), Some(path)), MAP, "upgrade.output_conflict");
    }
    for path in [
        "../outside",
        "/absolute",
        "parts\\tile",
        ".patina-upgrade/lock",
        "parts/.draft.bin",
        "target/file",
        "parts/new.bin.autosave.json",
        "parts/NUL.bin",
        "parts/aux.bin",
        "parts/Act 1: Start.bin",
        "parts/data.bin:stream",
        "parts/LPT².bin",
    ] {
        blocked(
            plan(&image(0), Some(path)),
            MAP,
            "upgrade.invalid_output_path",
        );
    }
    blocked(
        plan(&image(0), Some("foreign.bin")),
        MAP,
        "upgrade.unowned_output",
    );
    let mut source = image(0);
    source.insert("second.map", ORIGINAL.as_bytes());
    let collision = plan(&source, None);
    assert_eq!(collision.status, PlanStatus::Blocked);
    assert!(collision.files.iter().any(|f| {
        f.issue
            .as_ref()
            .is_some_and(|i| i.code == "upgrade.output_conflict" && i.message.contains("parts/"))
    }));
}

#[test]
fn generated_primary_requires_a_portable_name() {
    for path in std::iter::once("scenes/board.map").chain(LEGACY_MAPS) {
        let mut reg = Registry::new();
        reg.register(Box::new(Owner {
            extra: Vec::new(),
            required: Some(path),
        }))
        .unwrap();
        let review = reg.plan(&[DEP.to_owned()], &mut |p| {
            assert_eq!(p, DEP);
            Ok(CURRENT.to_vec())
        });
        if path == "scenes/board.map" {
            assert_eq!(review.status, PlanStatus::Ready);
            assert_eq!(review.outputs[0].action, "create");
        } else {
            blocked(review, path, "upgrade.invalid_output_path");
        }
    }
}

#[test]
fn only_exact_readable_existing_primaries_may_keep_a_legacy_spelling() {
    for path in LEGACY_MAPS {
        let files = legacy_image(path, 0);
        let reviewed = plan(&files, None);
        assert_eq!(reviewed.status, PlanStatus::Ready, "{}", reviewed.to_text());
        assert_eq!(reviewed.output_bytes(path), Some(EDITED.as_bytes()));
        assert_eq!(
            reviewed.writes()[path].original.as_deref(),
            Some(ORIGINAL.as_bytes())
        );
        let names: Vec<_> = files.keys().map(|p| (*p).to_owned()).collect();
        let unreadable = registry(None).plan(&names, &mut |p| {
            if p == path {
                Err("unavailable".into())
            } else {
                Ok(files[p].to_vec())
            }
        });
        blocked(unreadable, path, "upgrade.unreadable");
    }
    for (path, other) in [
        ("scenes/aux.map", "scenes/AUX.map"),
        ("scenes/aux.map", "Scenes/other.map"),
        ("scenes/.draft.map", "scenes/.DRAFT.map"),
    ] {
        let mut files = legacy_image(path, 0);
        files.insert(other, CURRENT);
        blocked(plan(&files, None), path, "upgrade.output_conflict");
    }
    for path in ["scenes/.hidden/a.map", "scenes/.PATINA-private.map"] {
        blocked(
            plan(&legacy_image(path, 0), None),
            path,
            "upgrade.invalid_output_path",
        );
    }
    let mut files = image(0);
    files.insert("parts/aux.bin", OLD);
    blocked(
        plan(&files, ["parts/aux.bin"]),
        MAP,
        "upgrade.invalid_output_path",
    );
}

#[test]
fn directory_spelling_must_match_even_when_leaf_names_differ() {
    let mut files = image(0);
    files.insert("Regions/Sea/low.tile", b"art");
    for path in [
        "regions/new.bin",
        "Regions/SEA/high.bin",
        "Regions/sea/inner/new.bin",
    ] {
        blocked(plan(&files, [path]), MAP, "upgrade.output_conflict");
    }
    for paths in [
        ["new/East/a.bin", "new/east/b.bin"],
        ["new/east/b.bin", "new/East/a.bin"],
        ["Tiles/sub/a.bin", "tiles/other/b.bin"],
    ] {
        blocked(plan(&files, paths), MAP, "upgrade.output_conflict");
    }
    let valid = plan(
        &files,
        [
            "Regions/Sea/high.bin",
            "Regions/Sea/inner/a.bin",
            "Regions/Lake/b.bin",
        ],
    );
    assert_eq!(valid.status, PlanStatus::Ready, "{}", valid.to_text());
    files.insert("Regions/sea/calm.tile", b"art");
    blocked(
        plan(&files, ["Regions/Sea/high.bin"]),
        MAP,
        "upgrade.output_conflict",
    );
}

#[test]
fn companion_requires_expected_presence_and_exact_original_hash() {
    let stale = |source: &Image, path: &str, expected: &str, got: &str| {
        let review = plan(source, None);
        let report = review.to_json();
        assert_eq!(report["files"][0]["path"], MAP);
        comparison(&report["files"][0]["issue"], path, expected, got);
        blocked(review, MAP, "upgrade.stale_output");
    };
    for path in [CREATE, REPLACE, RETIRE] {
        let mut source = image(0);
        let expected = source.get(path).map(|bytes| sha256_hex(bytes));
        source.insert(path, b"");
        if let Some(hash) = expected {
            stale(&source, path, &hash, &sha256_hex(b""));
            source.remove(path);
            stale(&source, path, &hash, "absent");
        } else {
            stale(&source, path, "absent", "present");
        }
    }
    let mut recovery = image(0);
    recovery.insert("parts/legacy.bin.autosave.json", b"unsaved");
    let review = plan(&recovery, None);
    assert_eq!(review.status, PlanStatus::Blocked);
    let owner = review.files.iter().find(|f| f.path == MAP).unwrap();
    assert_eq!(owner.status, FileStatus::NeedsDecision);
    assert!(owner.decisions.iter().any(|d| d.contains(RETIRE)));
}

#[test]
fn bad_input_bad_output_and_future_versions_never_migrate() {
    let mut source = image(0);
    source.insert(MAP, b"broken");
    blocked(plan(&source, None), MAP, "board.invalid");
    source.insert(MAP, b"# note\r\n{\"v\" : 1, \"break_encoder\":true}");
    blocked(plan(&source, None), MAP, "upgrade.result_invalid");
    source.insert(MAP, b"# future\r\n{\"v\":4294967297}");
    source.insert(RAW, b"\xff\x03\0");
    let future = plan(&source, None);
    assert_eq!(future.status, PlanStatus::Blocked);
    for path in [MAP, RAW] {
        let report = future.files.iter().find(|f| f.path == path).unwrap();
        assert_eq!(report.status, FileStatus::Future);
        assert!(report.steps.is_empty());
    }
    assert!(future.outputs.is_empty());
}

#[cfg(not(target_family = "wasm"))]
mod windows_wof;

#[cfg(not(target_family = "wasm"))]
mod native {
    use super::*;
    use engine_upgrade::fs::{self, Fault, UpgradeError};
    use std::{fs as disk, path::Path};

    const ACTOR: &str = "board tests";
    const EDIT: &str = "another save";

    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (path, bytes) in image(0) {
            let dest = dir.path().join(path);
            disk::create_dir_all(dest.parent().unwrap()).unwrap();
            disk::write(dest, bytes).unwrap();
        }
        dir
    }

    fn check(root: &Path, expected: Image) {
        let paths: Vec<_> = expected.keys().copied().collect();
        assert_eq!(fs::scan(root).unwrap(), paths);
        for (path, bytes) in expected {
            assert_eq!(disk::read(root.join(path)).unwrap(), bytes, "{path}");
        }
    }

    fn original(root: &Path) {
        check(root, image(0));
        let seen = fs::inspect(root, &registry(None)).unwrap();
        assert!(seen.interrupted.is_empty());
        assert_eq!(seen.plan, plan(&image(0), None));
        fs::with_project_read(root, || ()).unwrap();
    }

    /// Use an already hydrated file in a dedicated folder. Copying it to a
    /// temporary directory could materialize an ordinary file and miss the case.
    #[cfg(windows)]
    #[test]
    #[ignore = "requires PATINA_REPARSE_FIXTURE pointing to a real WOF or hydrated cloud b.raw"]
    fn regular_windows_reparse_file_is_read_during_upgrade_review() {
        use std::os::windows::fs::MetadataExt;

        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        let path = std::path::PathBuf::from(
            std::env::var_os("PATINA_REPARSE_FIXTURE")
                .expect("Set PATINA_REPARSE_FIXTURE to the absolute path of b.raw"),
        );
        assert!(path.is_absolute());
        assert_eq!(path.file_name().and_then(|s| s.to_str()), Some(RAW));
        let root = path.parent().unwrap();
        let fixture = || {
            let mut entries = disk::read_dir(root).unwrap();
            assert_eq!(entries.next().unwrap().unwrap().file_name(), RAW);
            assert!(
                entries.next().is_none(),
                "Use a folder containing only b.raw"
            );
            let meta = disk::symlink_metadata(&path).unwrap();
            assert_ne!(meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT, 0);
            assert!(meta.file_type().is_file() && !meta.file_type().is_symlink());
            assert!(meta.len() <= engine_upgrade::MAX_UPGRADE_FILE_BYTES);
            disk::read(&path).unwrap()
        };
        let before = fixture();
        assert!(
            before.starts_with(b"\xff\x01"),
            "b.raw needs the two-byte FF 01 header"
        );
        let inspection = fs::inspect(root, &registry(None)).unwrap();
        assert_eq!(inspection.skipped_count, 0);
        let review = inspection.plan;
        assert_eq!(review.status, PlanStatus::Ready, "{}", review.to_text());
        assert_eq!(review.inputs[0].path, RAW);
        assert_eq!(
            review.inputs[0].before.as_ref().unwrap().sha256,
            sha256_hex(&before)
        );
        assert!(fixture() == before, "review changed the source bytes");
        let mut expected = before;
        expected[1] = 2;
        assert!(review.output_bytes(RAW) == Some(expected.as_slice()));
    }

    #[cfg(windows)]
    mod windows_reparse {
        use super::*;
        use std::os::windows::fs::{MetadataExt, symlink_dir, symlink_file};
        use std::process::Command;

        fn unavailable(reason: impl std::fmt::Display) {
            assert!(
                std::env::var("PATINA_REQUIRE_WINDOWS_REPARSE").as_deref() != Ok("1"),
                "Required Windows fixture unavailable. {reason}"
            );
            eprintln!("SKIP Windows fixture. {reason}");
        }

        fn compressed_file(
            base: &Path,
            before: &[u8],
        ) -> Result<(tempfile::TempDir, String), String> {
            let dir =
                tempfile::tempdir_in(base).map_err(|e| format!("Create fixture folder: {e}"))?;
            let root = dir.path();
            let path = root.join(RAW);
            disk::write(&path, before).map_err(|e| format!("Create fixture: {e}"))?;
            if disk::symlink_metadata(&path)
                .map_err(|e| e.to_string())?
                .file_attributes()
                & 0x400
                != 0
            {
                return Err("WOF needs a fresh file without a reparse point.".into());
            }
            windows_wof::ordinary(&path)?;
            let compact = Command::new("compact.exe")
                .args(["/C", "/F", "/EXE:XPRESS4K", RAW])
                .current_dir(root)
                .output()
                .map_err(|e| format!("Cannot run compact.exe: {e}"))?;
            let output = || {
                format!(
                    "compact.exe ({}) {} {}",
                    compact.status,
                    String::from_utf8_lossy(&compact.stdout),
                    String::from_utf8_lossy(&compact.stderr)
                )
            };
            if !compact.status.success() {
                return Err(output());
            }
            let proof = windows_wof::verified(&path).map_err(|e| format!("{e}. {}", output()))?;
            Ok((dir, proof))
        }

        #[test]
        fn wof_regular_file_round_trips_whole_bytes_when_available() {
            const SIZE: u64 = 1 << 20;
            let mut before = vec![0x5a; usize::try_from(SIZE).unwrap()];
            before[..2].copy_from_slice(b"\xff\x01");
            // The runner's workspace, job temp and per-user temp can live on
            // different volumes. Only try another location during fixture setup.
            let mut bases = vec![std::env::temp_dir()];
            for key in ["RUNNER_TEMP", "GITHUB_WORKSPACE", "LOCALAPPDATA"] {
                if let Some(value) = std::env::var_os(key) {
                    let mut path = std::path::PathBuf::from(value);
                    if key == "LOCALAPPDATA" {
                        path.push("Temp");
                    }
                    if path.is_absolute() && !bases.contains(&path) {
                        bases.push(path);
                    }
                }
            }
            let mut errors = Vec::new();
            let Some((dir, proof)) =
                bases
                    .iter()
                    .find_map(|base| match compressed_file(base, &before) {
                        Ok(fixture) => Some(fixture),
                        Err(e) => {
                            let volume = base
                                .components()
                                .next()
                                .map(|s| s.as_os_str())
                                .unwrap_or_default();
                            errors.push(format!("WOF on {volume:?}: {e}"));
                            None
                        }
                    })
            else {
                return unavailable(errors.join("\n"));
            };
            println!("Windows WOF before inspection: {proof}");
            let root = dir.path();
            let path = root.join(RAW);
            let meta = disk::symlink_metadata(&path).unwrap();
            assert!(meta.is_file() && !meta.is_symlink());
            assert_eq!(meta.len(), SIZE);
            let reg = registry(None);
            let inspection = fs::inspect(root, &reg).unwrap();
            assert_eq!(inspection.skipped_count, 0);
            let review = inspection.plan;
            assert_eq!(review.status, PlanStatus::Ready, "{}", review.to_text());
            assert_eq!(review.inputs[0].path, RAW);
            let input = review.inputs[0].before.as_ref().unwrap();
            assert_eq!(input.bytes, SIZE);
            assert_eq!(input.sha256, sha256_hex(&before));
            let reviewed =
                windows_wof::verified(&path).expect("Inspection must preserve WOF backing");
            assert!(disk::read(&path).unwrap() == before);
            let mut after = before.clone();
            after[1] = 2;
            assert!(review.output_bytes(RAW) == Some(after.as_slice()));

            let applied = fs::apply(root, &reg, &review.plan_id, ACTOR).unwrap();
            assert_eq!(applied.files, [RAW]);
            let backup = root.join(applied.backup).join("before").join(RAW);
            assert!(disk::read(backup).unwrap() == before);
            assert!(disk::read(&path).unwrap() == after);
            assert_eq!(
                fs::inspect(root, &reg).unwrap().plan.status,
                PlanStatus::Current
            );
            let restored = fs::restore(root, applied.record, ACTOR).unwrap();
            assert_eq!(restored.restored, [RAW]);
            assert!(disk::read(&path).unwrap() == before);
            assert_eq!(
                fs::inspect(root, &reg).unwrap().plan.plan_id,
                review.plan_id
            );
            println!(
                "Verified Windows WOF round trip for {SIZE} bytes with {reviewed} and original SHA-256 {}",
                input.sha256
            );
        }

        #[test]
        fn upgrade_journal_refuses_a_junction() {
            check_journal_link("junction", |root, _| {
                let result = Command::new("cmd.exe")
                    .args([
                        "/D",
                        "/C",
                        "mklink",
                        "/J",
                        r"project\.patina-upgrade",
                        "outside",
                    ])
                    .current_dir(root.parent().unwrap())
                    .output()
                    .unwrap();
                assert!(result.status.success(), "{result:?}");
                true
            });
        }

        #[test]
        fn upgrade_journal_refuses_directory_and_file_symlinks_when_permitted() {
            for (kind, directory) in [("directory symlink", true), ("file symlink", false)] {
                check_journal_link(kind, |root, outside| {
                    let journal = root.join(fs::UPGRADE_DIR);
                    let result = if directory {
                        symlink_dir(outside, journal)
                    } else {
                        disk::create_dir(&journal).unwrap();
                        symlink_file(outside.join("access"), journal.join("access"))
                    };
                    if let Err(error) = result {
                        // ERROR_PRIVILEGE_NOT_HELD when Developer Mode is unavailable.
                        if error.raw_os_error() == Some(1314)
                            || matches!(
                                error.kind(),
                                std::io::ErrorKind::PermissionDenied
                                    | std::io::ErrorKind::Unsupported
                            )
                        {
                            unavailable(format_args!("Could not create the {kind} ({error})."));
                            return false;
                        }
                        panic!("Could not create the {kind} ({error}).");
                    }
                    true
                });
            }
        }

        fn check_journal_link(kind: &str, install: impl FnOnce(&Path, &Path) -> bool) {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().join("project");
            let outside = dir.path().join("outside");
            disk::create_dir(&root).unwrap();
            disk::create_dir(&outside).unwrap();
            disk::write(root.join(RAW), b"\xff\x01board").unwrap();
            disk::write(outside.join("access"), b"sentinel").unwrap();
            let reg = registry(None);
            let review = fs::inspect(&root, &reg).unwrap().plan;
            assert_eq!(review.status, PlanStatus::Ready);
            if !install(&root, &outside) {
                return;
            }
            let journal = root.join(fs::UPGRADE_DIR);
            assert_eq!(disk::read(journal.join("access")).unwrap(), b"sentinel");
            for error in [
                fs::inspect(&root, &reg).unwrap_err(),
                fs::apply(&root, &reg, &review.plan_id, ACTOR).unwrap_err(),
                fs::restore(&root, 1, ACTOR).unwrap_err(),
            ] {
                assert_eq!(error.code, "upgrade.unsafe_path", "{error}");
                assert_eq!(error.path.as_deref(), Some(".patina-upgrade/access"));
            }
            assert_eq!(disk::read(root.join(RAW)).unwrap(), b"\xff\x01board");
            assert_eq!(disk::read(outside.join("access")).unwrap(), b"sentinel");
            assert_eq!(disk::read_dir(&outside).unwrap().count(), 1);
            if disk::symlink_metadata(&journal).unwrap().is_symlink() {
                disk::remove_dir(journal).unwrap();
            } else {
                assert!(
                    disk::symlink_metadata(journal.join("access"))
                        .unwrap()
                        .is_symlink()
                );
                disk::remove_file(journal.join("access")).unwrap();
            }
            println!(
                "Verified Windows {kind} refusal on inspect, apply and restore with unchanged files"
            );
        }
    }

    fn publications(restoring: bool) -> impl Iterator<Item = (usize, Transition)> {
        let mut order = OUTPUTS;
        if restoring {
            order.reverse();
        }
        order.into_iter().enumerate()
    }

    // Always pass the ID reviewed on the original bytes, even for stale-input cases.
    fn run(root: &Path, restoring: bool, fault: Fault) -> Result<u64, UpgradeError> {
        let id = plan(&image(0), None).plan_id;
        let first = if restoring { Fault::None } else { fault };
        let record = fs::apply_with_fault(root, &registry(None), &id, ACTOR, first)?.record;
        if restoring {
            let receipt = fs::restore_with_fault(root, record, ACTOR, fault)?;
            if matches!(fault, Fault::StopAfterRenames(_)) {
                assert_eq!(receipt.status, "restoring");
            }
        }
        Ok(record)
    }

    #[test]
    fn exact_backup_apply_reopen_and_restore() {
        let dir = project();
        let root = dir.path();
        let reg = registry(None);
        let before = fs::inspect(root, &reg).unwrap().plan;
        assert_eq!(before, plan(&image(0), None));
        check(root, image(0));
        let receipt = fs::apply(root, &reg, &before.plan_id, ACTOR).unwrap();
        assert_eq!(receipt.files, OUTPUTS.map(|(path, _, _)| path));
        let backup = root.join(receipt.backup).join("before");
        for (path, old, _) in OUTPUTS {
            let saved = backup.join(path);
            match old {
                Some(bytes) => assert_eq!(disk::read(saved).unwrap(), bytes),
                None => assert!(!saved.try_exists().unwrap()),
            }
        }
        check(root, image(OUTPUTS.len()));
        let current = fs::inspect(root, &registry(None)).unwrap().plan;
        assert_eq!(current.status, PlanStatus::Current);
        assert!(current.outputs.is_empty());
        assert_eq!(
            fs::apply(root, &reg, &current.plan_id, ACTOR)
                .unwrap_err()
                .code,
            "upgrade.nothing_to_do"
        );
        let restored = fs::restore(root, receipt.record, ACTOR).unwrap();
        assert_eq!(restored.status, "restored");
        assert_eq!(restored.removed, [CREATE]);
        assert!(restored.restored.iter().any(|p| p == RETIRE));
        original(root);
    }

    #[test]
    #[cfg(unix)]
    fn exact_nonportable_primary_round_trips_on_its_original_host() {
        for path in LEGACY_MAPS {
            let dir = project();
            let root = dir.path();
            disk::create_dir(root.join("scenes")).unwrap();
            disk::rename(root.join(MAP), root.join(path)).unwrap();
            let reg = registry(None);
            let reviewed = fs::inspect(root, &reg).unwrap().plan;
            assert_eq!(reviewed, plan(&legacy_image(path, 0), None));
            let receipt = fs::apply(root, &reg, &reviewed.plan_id, ACTOR).unwrap();
            check(root, legacy_image(path, OUTPUTS.len()));
            assert_eq!(
                fs::inspect(root, &reg).unwrap().plan.status,
                PlanStatus::Current
            );
            assert_eq!(
                disk::read(root.join(receipt.backup).join("before").join(path)).unwrap(),
                ORIGINAL.as_bytes()
            );
            fs::restore(root, receipt.record, ACTOR).unwrap();
            check(root, legacy_image(path, 0));
            assert_eq!(fs::inspect(root, &reg).unwrap().plan, reviewed);
        }
    }

    #[test]
    fn new_directories_are_undone_only_while_empty() {
        const EXTRA: &str = "added/inner/chunk.bin";
        let reg = registry(Some(EXTRA));
        for fault in [
            Fault::FailRenameAt(1),
            Fault::StopAfterRenames(1),
            Fault::None,
        ] {
            let dir = project();
            let root = dir.path();
            let reviewed = fs::inspect(root, &reg).unwrap().plan;
            assert_eq!(reviewed.outputs[0].path, EXTRA);
            let applied = fs::apply_with_fault(root, &reg, &reviewed.plan_id, ACTOR, fault);
            let mut expected = image(0);
            if matches!(fault, Fault::FailRenameAt(_)) {
                assert_eq!(applied.unwrap_err().code, "upgrade.write_failed");
            } else {
                let id = applied.unwrap().record;
                assert_eq!(disk::read(root.join(EXTRA)).unwrap(), [0xff]);
                if fault == Fault::None {
                    disk::write(root.join("added/note"), b"later").unwrap();
                    expected.insert("added/note", b"later");
                }
                fs::restore(root, id, ACTOR).unwrap();
            }
            check(root, expected);
            assert!(!root.join("added/inner").try_exists().unwrap());
            if fault != Fault::None {
                assert!(!root.join("added").try_exists().unwrap());
                assert_eq!(fs::inspect(root, &reg).unwrap().plan, reviewed);
            }
        }
    }

    #[test]
    fn saves_before_and_during_apply_invalidate_the_review() {
        for (path, bytes) in [
            (DEP, COMMENT),
            (CREATE, b"occupied"),
            (REPLACE, b"edited"),
            (RETIRE, b"edited"),
        ] {
            let dir = project();
            let root = dir.path();
            disk::write(root.join(path), bytes).unwrap();
            let stale = run(root, false, Fault::None).unwrap_err();
            assert_eq!(stale.code, "upgrade.stale_plan", "{path}");
            assert!(fs::history(root).unwrap().is_empty());
            let mut expected = image(0);
            expected.insert(path, bytes);
            check(root, expected);
        }

        let dir = project();
        let root = dir.path();
        let fault = Fault::EditPathBeforeRenameAt(OUTPUTS.len() - 1, DEP, COMMENT);
        let stale = run(root, false, fault).unwrap_err();
        assert_eq!(
            (stale.code, stale.path.as_deref()),
            ("upgrade.stale_plan", Some(DEP))
        );
        comparison(
            &json!(stale),
            DEP,
            &sha256_hex(CURRENT),
            &sha256_hex(COMMENT),
        );
        let mut expected = image(0);
        expected.insert(DEP, COMMENT);
        check(root, expected);
    }

    #[test]
    fn changes_to_the_scanned_file_set_during_publication_roll_back_all_outputs() {
        let reg = registry(None);
        for (path, remove) in [
            ("notes.txt", false),
            ("a.map.autosave.json", false),
            ("notes.txt", true),
        ] {
            let dir = project();
            let root = dir.path();
            if remove {
                disk::write(root.join(path), b"unowned").unwrap();
            }
            let before = fs::inspect(root, &reg).unwrap().plan;
            // The injected path is neither an input digest nor a transaction output.
            assert!(before.inputs.iter().all(|input| input.path != path));
            let mut expected = image(0);
            let fault = if remove {
                Fault::RemovePathBeforeRenameAt(2, path)
            } else {
                expected.insert(path, EDIT.as_bytes());
                Fault::EditPathBeforeRenameAt(2, path, EDIT.as_bytes())
            };
            let error =
                fs::apply_with_fault(root, &reg, &before.plan_id, ACTOR, fault).unwrap_err();
            assert_eq!(
                (error.code, error.path.as_deref()),
                ("upgrade.stale_plan", Some(path))
            );
            let detail = error.comparison.as_deref().unwrap();
            let presence = if remove {
                ("present", "absent")
            } else {
                ("absent", "present")
            };
            assert_eq!((detail.expected.as_str(), detail.got.as_str()), presence);
            check(root, expected);
            assert_eq!(fs::history(root).unwrap()[0].status, "rolled_back");
            let retry = fs::inspect(root, &reg).unwrap();
            assert!(retry.interrupted.is_empty());
            assert_ne!(retry.plan.plan_id, before.plan_id);
            if path.ends_with(engine_upgrade::RECOVERY_COPY_SUFFIX) {
                assert_eq!(retry.plan.status, PlanStatus::Blocked);
            }
        }
    }

    #[test]
    fn missing_or_damaged_original_blocks_the_whole_restore() {
        for (name, remove) in [(RETIRE, false), (RETIRE, true), (REPLACE, true)] {
            let dir = project();
            let root = dir.path();
            let id = run(root, false, Fault::None).unwrap();
            let record = root.join(fs::UPGRADE_DIR).join(id.to_string());
            let path = record.join("before").join(name);
            if remove {
                disk::remove_file(path).unwrap();
            } else {
                disk::write(path, b"\xffdamaged").unwrap();
            }
            let error = fs::restore(root, id, ACTOR).unwrap_err();
            assert_eq!(error.code, "upgrade.backup_damaged");
            let got = if remove {
                "unreadable".to_owned()
            } else {
                sha256_hex(b"\xffdamaged")
            };
            comparison(&json!(error), name, &sha256_hex(image(0)[name]), &got);
            assert_eq!(fs::read_record(root, id).unwrap()["status"], "applied");
            check(root, image(OUTPUTS.len()));
        }
    }

    #[test]
    fn changed_journal_checksum_or_destination_refuses_read_and_restore() {
        for change_path in [true, false] {
            let dir = project();
            let root = dir.path();
            let id = run(root, false, Fault::None).unwrap();
            let path = root
                .join(fs::UPGRADE_DIR)
                .join(id.to_string())
                .join("record.json");
            let mut record = fs::read_record(root, id).unwrap();
            if change_path {
                record["files"][0]["path"] = json!("parts/other.bin");
            } else {
                record["files_sha256"] = json!(sha256_hex(b"changed"));
            }
            let bytes = serde_json::to_vec(&record).unwrap();
            disk::write(&path, &bytes).unwrap();
            assert_eq!(
                fs::with_project_read(root, || ()).unwrap_err().code,
                "upgrade.backup_damaged"
            );
            assert_eq!(
                fs::restore(root, id, ACTOR).unwrap_err().code,
                "upgrade.backup_damaged"
            );
            assert_eq!(disk::read(path).unwrap(), bytes);
            check(root, image(OUTPUTS.len()));
        }
    }

    #[test]
    fn every_interrupted_prefix_excludes_readers_and_recovers() {
        for restoring in [false, true] {
            for n in 0..=OUTPUTS.len() {
                let dir = project();
                let root = dir.path();
                let id = run(root, restoring, Fault::StopAfterRenames(n)).unwrap();
                check(root, image(if restoring { OUTPUTS.len() - n } else { n }));
                let seen = fs::inspect(root, &registry(None)).unwrap();
                let status = if restoring { "restoring" } else { "applying" };
                assert_eq!(seen.interrupted.len(), 1);
                assert_eq!(seen.interrupted[0].status, status);
                let read: Result<(), _> =
                    fs::with_project_read(root, || panic!("read a mixed generation"));
                assert_eq!(read.unwrap_err().code, "upgrade.interrupted");
                let error =
                    fs::apply(root, &registry(None), &seen.plan.plan_id, ACTOR).unwrap_err();
                assert_eq!(error.code, "upgrade.interrupted");
                fs::restore(root, id, ACTOR).unwrap();
                original(root);
            }
        }
    }

    #[test]
    fn partial_first_creation_cannot_be_abandoned_or_erased_as_an_untouched_project() {
        for prefix in [b"".as_slice(), b"\xff"] {
            let dir = project();
            let root = dir.path();
            let id = run(root, false, Fault::StopAfterRenames(0)).unwrap();
            // An exclusive copy stopped after opening the destination or writing
            // a prefix. On recovery those bytes could also be a different save.
            disk::write(root.join(CREATE), prefix).unwrap();
            let error = fs::restore(root, id, ACTOR).unwrap_err();
            assert_eq!(error.code, "upgrade.changed_since_upgrade");
            comparison(
                &json!(error),
                CREATE,
                &sha256_hex(OUTPUTS[0].2.unwrap()),
                &sha256_hex(prefix),
            );
            assert_eq!(
                fs::with_project_read(root, || ()).unwrap_err().code,
                "upgrade.interrupted"
            );
            let saved = tempfile::tempdir().unwrap();
            let copy = saved.path().join("partial.bin");
            disk::rename(root.join(CREATE), &copy).unwrap();
            fs::restore(root, id, ACTOR).unwrap();
            original(root);
            assert_eq!(disk::read(copy).unwrap(), prefix);
        }
    }

    #[test]
    fn resumed_restore_rechecks_an_already_restored_file_before_commit() {
        let dir = project();
        let root = dir.path();
        // The first reverse publication has already put the retired file back.
        let id = run(root, true, Fault::StopAfterRenames(1)).unwrap();
        check(root, image(OUTPUTS.len() - 1));
        let fault = Fault::EditPathBeforeRenameAt(1, RETIRE, EDIT.as_bytes());
        let error = fs::restore_with_fault(root, id, ACTOR, fault).unwrap_err();
        assert_eq!(
            (error.code, error.path.as_deref()),
            ("upgrade.changed_since_upgrade", Some(RETIRE))
        );
        comparison(
            &json!(error),
            RETIRE,
            &sha256_hex(OBSOLETE),
            &sha256_hex(EDIT.as_bytes()),
        );
        let mut expected = image(OUTPUTS.len() - 1);
        expected.insert(RETIRE, EDIT.as_bytes());
        check(root, expected);
        assert_eq!(fs::read_record(root, id).unwrap()["status"], "restoring");
        assert_eq!(
            fs::with_project_read(root, || ()).unwrap_err().code,
            "upgrade.interrupted"
        );
    }

    #[test]
    fn failed_start_sync_recloses_the_prior_journal_without_publishing() {
        for restoring in [false, true] {
            let dir = project();
            let root = dir.path();
            let error = run(root, restoring, Fault::FailStartSync).unwrap_err();
            assert_eq!(error.code, "upgrade.record_failed", "{error}");
            let status = if restoring { "applied" } else { "abandoned" };
            let id = check_closed_record(root, status);
            assert_eq!(
                error.path,
                Some(format!("{}/{id}/record.json", fs::UPGRADE_DIR))
            );
            if restoring {
                fs::restore(root, id, ACTOR).unwrap();
                original(root);
            }
        }
    }

    #[test]
    fn failed_commit_sync_rolls_back_after_the_active_journal_is_reinstated() {
        for restoring in [false, true] {
            let dir = project();
            let root = dir.path();
            let error = run(root, restoring, Fault::FailCommitSync).unwrap_err();
            assert_eq!(error.code, "upgrade.record_failed", "{error}");
            let status = if restoring { "applied" } else { "rolled_back" };
            let id = check_closed_record(root, status);
            assert_eq!(
                error.path,
                Some(format!("{}/{id}/record.json", fs::UPGRADE_DIR))
            );
            if restoring {
                fs::restore(root, id, ACTOR).unwrap();
                original(root);
            }
        }
    }

    fn check_closed_record(root: &Path, status: &str) -> u64 {
        let records = fs::history(root).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].status, status);
        let journal = fs::read_record(root, records[0].id).unwrap();
        for key in ["restored_by", "restored_unix_s"] {
            assert_eq!(journal.get(key).is_some(), status == "restored", "{key}");
        }
        let expected = image(if status == "applied" {
            OUTPUTS.len()
        } else {
            0
        });
        let seen = fs::inspect(root, &registry(None)).unwrap();
        assert!(seen.interrupted.is_empty());
        assert_eq!(seen.plan, plan(&expected, None));
        fs::with_project_read(root, || check(root, expected)).unwrap();
        records[0].id
    }

    #[test]
    fn unconfirmed_commit_keeps_the_whole_published_generation_when_recovery_fails() {
        for restoring in [false, true] {
            let dir = project();
            let root = dir.path();
            let error = run(root, restoring, Fault::FailCommitRecovery).unwrap_err();
            assert_eq!(error.code, "upgrade.record_unconfirmed", "{error}");
            let status = if restoring { "restored" } else { "applied" };
            let mut id = check_closed_record(root, status);
            comparison(
                &json!(error),
                &format!("{}/{id}/record.json", fs::UPGRADE_DIR),
                "a synced final journal",
                &format!(
                    "{}/{id}/record.json: Injected journal directory sync failure.",
                    fs::UPGRADE_DIR
                ),
            );
            let hint = error.hint.to_lowercase();
            assert!(
                hint.contains("status") && hint.contains(&format!("restore upgrade {id}")),
                "{error:?}"
            );
            if restoring {
                assert_eq!(
                    fs::restore(root, id, ACTOR).unwrap_err().code,
                    "upgrade.nothing_to_restore"
                );
                id = run(root, false, Fault::None).unwrap();
            }
            fs::restore(root, id, ACTOR).unwrap();
            original(root);
        }
    }

    #[test]
    fn rolled_back_files_need_recovery_if_sync_or_journal_close_fails() {
        for restoring in [false, true] {
            for fault in [Fault::FailUndoJournal, Fault::FailUndoSync] {
                let dir = project();
                let root = dir.path();
                let error = run(root, restoring, fault).unwrap_err();
                assert_eq!(
                    error.code, "upgrade.recovery_required",
                    "{restoring} {fault:?} {error}"
                );
                check(root, image(if restoring { OUTPUTS.len() } else { 0 }));
                let records = fs::history(root).unwrap();
                assert_eq!(records.len(), 1);
                let id = records[0].id;
                assert_eq!(
                    records[0].status,
                    if restoring { "restoring" } else { "applying" }
                );
                assert_eq!(
                    fs::inspect(root, &registry(None)).unwrap().interrupted,
                    records
                );
                let message = error.message.to_lowercase();
                assert!(
                    ["rolled back", "rollback", "put back"]
                        .into_iter()
                        .any(|phrase| message.contains(phrase)),
                    "{error:?}"
                );
                assert!(error.hint.to_lowercase().contains("restore"), "{error:?}");
                assert!(
                    error
                        .hint
                        .split(|c: char| !c.is_ascii_digit())
                        .any(|n| n.parse::<u64>() == Ok(id)),
                    "{error:?}"
                );
                let read: Result<(), _> =
                    fs::with_project_read(root, || panic!("read before recovery"));
                assert_eq!(read.unwrap_err().code, "upgrade.interrupted");
                if !restoring {
                    let retry =
                        fs::restore_with_fault(root, id, ACTOR, Fault::FailResumeSync).unwrap_err();
                    assert_eq!(retry.code, "upgrade.recovery_required");
                    assert_eq!(
                        fs::inspect(root, &registry(None)).unwrap().interrupted,
                        records
                    );
                    check(root, image(0));
                }
                fs::restore(root, id, ACTOR).unwrap();
                original(root);
            }
        }
    }

    #[test]
    fn fail_each_publication_and_verify_every_staged_write_in_both_directions() {
        for restoring in [false, true] {
            let code = if restoring {
                "upgrade.restore_failed"
            } else {
                "upgrade.write_failed"
            };
            for (i, (path, before, after)) in publications(restoring) {
                let write = if restoring { before } else { after };
                for fault in [Fault::FailRenameAt(i), Fault::CorruptStageAt(i)] {
                    if write.is_none() && matches!(fault, Fault::CorruptStageAt(_)) {
                        continue;
                    }
                    let dir = project();
                    let root = dir.path();
                    let error = run(root, restoring, fault).unwrap_err();
                    assert_eq!(error.code, code, "{restoring} {fault:?} {error}");
                    if matches!(fault, Fault::CorruptStageAt(_)) {
                        comparison(
                            &json!(error),
                            path,
                            &sha256_hex(write.unwrap()),
                            &sha256_hex(b""),
                        );
                    }
                    if restoring {
                        check(root, image(OUTPUTS.len()));
                        let id = fs::history(root).unwrap()[0].id;
                        fs::restore(root, id, ACTOR).unwrap();
                    }
                    original(root);
                }
            }
        }
    }

    #[test]
    fn competing_save_at_every_publication_survives_rollback() {
        for restoring in [false, true] {
            for (i, (path, _, _)) in publications(restoring) {
                let dir = project();
                let root = dir.path();
                let fault = Fault::EditBeforeRenameAt(i, EDIT);
                let error = run(root, restoring, fault).unwrap_err();
                let code = if restoring {
                    "upgrade.changed_since_upgrade"
                } else {
                    "upgrade.stale_plan"
                };
                assert_eq!((error.code, error.path.as_deref()), (code, Some(path)));
                let mut expected = image(if restoring { OUTPUTS.len() } else { 0 });
                expected.insert(path, EDIT.as_bytes());
                check(root, expected);
            }
        }
    }

    #[test]
    fn rollback_preserves_a_later_edit_to_an_already_published_file() {
        for (restoring, path) in [(false, CREATE), (true, RETIRE)] {
            let dir = project();
            let root = dir.path();
            let fault = Fault::EditPathBeforeRenameAt(OUTPUTS.len() - 1, path, EDIT.as_bytes());
            let error = run(root, restoring, fault).unwrap_err();
            assert_eq!(
                (error.code, error.path.as_deref()),
                ("upgrade.rollback_incomplete", Some(path))
            );
            assert!(!error.hint.is_empty());
            let mut expected = image(if restoring { OUTPUTS.len() } else { 0 });
            expected.insert(path, EDIT.as_bytes());
            check(root, expected.clone());
            let pending = fs::inspect(root, &registry(None)).unwrap().interrupted;
            assert_eq!(pending.len(), 1);
            let id = pending[0].id;
            assert_eq!(
                fs::restore(root, id, ACTOR).unwrap_err().code,
                "upgrade.changed_since_upgrade"
            );
            check(root, expected);
            // Both conflicting paths should be absent in the pre-operation generation.
            // Keep the later save separately and let the journal finish recovery.
            let saved = tempfile::tempdir().unwrap();
            let copy = saved.path().join("later.bin");
            disk::rename(root.join(path), &copy).unwrap();
            fs::restore(root, id, ACTOR).unwrap();
            original(root);
            assert_eq!(disk::read(copy).unwrap(), EDIT.as_bytes());
        }
    }
}
