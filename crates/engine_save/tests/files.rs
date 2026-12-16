#![cfg(not(target_family = "wasm"))]
use std::{fs, process::Command};
#[test]
fn portable_file_import_export_and_inspection_match_the_golden_archive() {
    let dir = tempfile::tempdir().unwrap();
    let fixture = dir.path().join("bug report.sav");
    let exported = dir.path().join("export.sav");
    let slots = dir.path().join("slots");
    let bytes = include_bytes!("fixtures/town-v1.sav");
    fs::write(&fixture, bytes).unwrap();
    let run = |args: &[&std::ffi::OsStr]| {
        Command::new(env!("CARGO_BIN_EXE_patina-save"))
            .args(args)
            .output()
            .unwrap()
    };
    let imported = run(&[
        "import".as_ref(),
        slots.as_ref(),
        "town".as_ref(),
        fixture.as_ref(),
    ]);
    assert!(
        imported.status.success(),
        "{}",
        String::from_utf8_lossy(&imported.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&imported.stdout).unwrap();
    assert_eq!(summary["thumbnail_size"], serde_json::json!([2, 1]));
    assert_eq!(run(&["list".as_ref(), slots.as_ref()]).stdout, b"town\n");
    assert!(
        run(&[
            "export".as_ref(),
            slots.as_ref(),
            "town".as_ref(),
            exported.as_ref()
        ])
        .status
        .success()
    );
    assert_eq!(fs::read(&exported).unwrap(), bytes);
    assert_eq!(
        run(&["inspect".as_ref(), exported.as_ref()]).stdout,
        imported.stdout
    );
    fs::write(&exported, b"keep my file").unwrap();
    assert!(
        !run(&[
            "export".as_ref(),
            slots.as_ref(),
            "town".as_ref(),
            exported.as_ref()
        ])
        .status
        .success()
    );
    assert_eq!(fs::read(&exported).unwrap(), b"keep my file");
}

#[test]
fn import_names_the_generation_that_blocked_the_write() {
    use engine_save::SaveArchive;
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("import.sav");
    let primary = dir.path().join("slot-town.sav");
    let backup = dir.path().join("slot-town.bak");
    let golden = include_bytes!("fixtures/town-v1.sav");
    fs::write(&input, golden).unwrap();
    let mut other = SaveArchive::decode(golden).unwrap();
    let mut newer = other.clone();
    other.header.game_id = "other".into();
    newer.header.schema_version = 2;
    let mut future = golden.to_vec();
    future[8..12].copy_from_slice(&2_u32.to_le_bytes());
    for (blocked, reason) in [
        (other.encode().unwrap(), "WrongGame"),
        (newer.encode().unwrap(), "FutureSchema"),
        (future, "UnsupportedFormat"),
    ] {
        for (generation, first, second) in [
            ("Primary", blocked.as_slice(), &golden[..]),
            ("Backup", &golden[..], blocked.as_slice()),
        ] {
            fs::write(&primary, first).unwrap();
            fs::write(&backup, second).unwrap();
            let result = Command::new(env!("CARGO_BIN_EXE_patina-save"))
                .arg("import")
                .arg(dir.path())
                .arg("town")
                .arg(&input)
                .output()
                .unwrap();
            assert!(!result.status.success());
            assert_eq!(fs::read(&primary).unwrap(), first);
            assert_eq!(fs::read(&backup).unwrap(), second);
            let error = String::from_utf8_lossy(&result.stderr);
            assert!(
                error.contains(reason) && error.contains(generation),
                "{error}"
            );
        }
    }
}

#[test]
fn older_import_cannot_hide_the_only_recoverable_newer_save() {
    use engine_save::{
        LoadOutcome, Migrations, NativeSlots, SaveArchive, SaveError, SaveSlot, StorageBackend,
    };
    let dir = tempfile::tempdir().unwrap();
    let store = NativeSlots::open(dir.path()).unwrap();
    let slot = SaveSlot::new("town").unwrap();
    let golden = include_bytes!("fixtures/town-v1.sav");
    let input = dir.path().join("old.sav");
    fs::write(&input, golden).unwrap();
    let mut newer = SaveArchive::decode(golden).unwrap();
    newer.header.schema_version = 2;
    let mut damaged = newer.encode().unwrap();
    fs::write(dir.path().join("slot-town.bak"), &damaged).unwrap();
    damaged[27] ^= 1;
    for primary in [None, Some(&golden[..20]), Some(damaged.as_slice())] {
        if let Some(bytes) = primary {
            fs::write(dir.path().join("slot-town.sav"), bytes).unwrap();
        }
        let before = pollster::block_on(store.read(&slot)).unwrap();
        assert!(matches!(
            before.load(&Migrations::new("town.demo", 1)),
            Err(SaveError::FutureSchema {
                generation: None,
                found: 2,
                supported: 1
            })
        ));
        let result = Command::new(env!("CARGO_BIN_EXE_patina-save"))
            .arg("import")
            .arg(dir.path())
            .arg("town")
            .arg(&input)
            .output()
            .unwrap();
        assert!(!result.status.success(), "older import masked schema 2");
        assert!(String::from_utf8_lossy(&result.stderr).contains("FutureSchema"));
        assert_eq!(pollster::block_on(store.read(&slot)).unwrap(), before);
    }

    // A compatible game can still recover and upgrade without rotating the damaged primary.
    let mut migrations = Migrations::new("town.demo", 3);
    migrations.register(2, |_| Ok(())).unwrap();
    let before = pollster::block_on(store.read(&slot)).unwrap();
    let LoadOutcome::Recovered { archive, .. } = before.load(&migrations).unwrap() else {
        panic!("expected recovery from schema 2");
    };
    assert_eq!(archive.header.schema_version, 3);
    pollster::block_on(store.save(&slot, &before, &archive)).unwrap();
    let after = pollster::block_on(store.read(&slot)).unwrap();
    assert_eq!(after.primary.unwrap(), archive.encode().unwrap());
    assert_eq!(after.backup, before.backup);
}

#[test]
fn rotation_cannot_overwrite_an_incompatible_backup_in_an_existing_slot() {
    use engine_save::{Generation, NativeSlots, SaveArchive, SaveError, SaveSlot, StorageBackend};
    let dir = tempfile::tempdir().unwrap();
    let store = NativeSlots::open(dir.path()).unwrap();
    let slot = SaveSlot::new("town").unwrap();
    let golden = include_bytes!("fixtures/town-v1.sav");
    fs::write(dir.path().join("slot-town.sav"), golden).unwrap();
    let mut next = SaveArchive::decode(golden).unwrap();
    next.world.ticks += 1;
    let replace = |backup: &[u8]| {
        fs::write(dir.path().join("slot-town.bak"), backup).unwrap();
        let before = pollster::block_on(store.read(&slot)).unwrap();
        let result = pollster::block_on(store.save(&slot, &before, &next));
        if result.is_err() {
            assert_eq!(pollster::block_on(store.read(&slot)).unwrap(), before);
        }
        result
    };
    let mut newer = next.clone();
    newer.header.schema_version = 2;
    assert!(matches!(
        replace(&newer.encode().unwrap()),
        Err(SaveError::FutureSchema {
            generation: Some(Generation::Backup),
            found: 2,
            supported: 1
        })
    ));
    let mut other = next.clone();
    other.header.game_id = "other".into();
    assert!(matches!(
        replace(&other.encode().unwrap()),
        Err(SaveError::WrongGame {
            generation: Some(Generation::Backup), expected, found
        }) if expected == "town.demo" && found == "other"
    ));
    let mut future = golden.to_vec();
    future[8..12].copy_from_slice(&2_u32.to_le_bytes());
    assert!(matches!(
        replace(&future),
        Err(SaveError::UnsupportedFormat {
            generation: Some(Generation::Backup),
            version: 2
        })
    ));

    // A broken backup can still be replaced with a complete primary.
    replace(&golden[..20]).unwrap();
    let after = pollster::block_on(store.read(&slot)).unwrap();
    assert_eq!(after.primary, Some(next.encode().unwrap()));
    assert_eq!(after.backup.as_deref(), Some(golden.as_slice()));

    // With two compatible copies the next write rotates the intact primary.
    next.world.ticks += 1;
    pollster::block_on(store.save(&slot, &after, &next)).unwrap();
    let rotated = pollster::block_on(store.read(&slot)).unwrap();
    assert_eq!(rotated.primary.unwrap(), next.encode().unwrap());
    assert_eq!(rotated.backup, after.primary);
}

#[test]
fn oversized_generations_leave_intact_progress_readable_and_preserve_compare_and_swap() {
    use engine_save::{
        Generation, LoadOutcome, MAX_SAVE_BYTES, Migrations, NativeSlots, SaveArchive, SaveError,
        SaveSlot, StorageBackend,
    };
    let dir = tempfile::tempdir().unwrap();
    let store = NativeSlots::open(dir.path()).unwrap();
    let slot = SaveSlot::new("con").unwrap();
    let valid = include_bytes!("fixtures/town-v1.sav");
    let archive = SaveArchive::decode(valid).unwrap();
    let migrations = Migrations::new("town.demo", 1);
    pollster::block_on(store.save(&slot, &Default::default(), &archive)).unwrap();
    let old = pollster::block_on(store.read(&slot)).unwrap();
    let primary = dir.path().join("slot-con.sav");
    let backup = dir.path().join("slot-con.bak");
    assert!(primary.is_file());
    for (generation, oversize, intact) in [
        (Generation::Primary, &primary, &backup),
        (Generation::Backup, &backup, &primary),
    ] {
        fs::write(intact, valid).unwrap();
        std::fs::File::create(oversize)
            .unwrap()
            .set_len(MAX_SAVE_BYTES + 1)
            .unwrap();
        let observation = pollster::block_on(store.read(&slot)).unwrap();
        assert_eq!(observation.oversized[&generation], MAX_SAVE_BYTES + 1);
        assert_eq!(
            pollster::block_on(store.list()).unwrap().as_slice(),
            std::slice::from_ref(&slot)
        );
        let recovered = match observation.load(&migrations).unwrap() {
            LoadOutcome::Primary(a) => {
                assert_eq!(generation, Generation::Backup);
                a
            }
            LoadOutcome::Recovered {
                archive,
                primary_error:
                    SaveError::OversizedGeneration {
                        generation: Generation::Primary,
                        ..
                    },
            } => archive,
            _ => panic!("lost the intact generation"),
        };
        assert_eq!(recovered, archive);
        assert!(matches!(
            pollster::block_on(store.save(&slot, &observation, &recovered)),
            Err(SaveError::OversizedGeneration { .. })
        ));
        assert!(matches!(
            pollster::block_on(store.save(&slot, &old, &recovered)),
            Err(SaveError::Conflict)
        ));
        assert_eq!(fs::metadata(oversize).unwrap().len(), MAX_SAVE_BYTES + 1);
    }
    for id in ["prn", "aux", "nul", "com1", "com9", "lpt1", "lpt9"] {
        let slot = SaveSlot::new(id).unwrap();
        pollster::block_on(store.save(&slot, &Default::default(), &archive)).unwrap();
        assert!(dir.path().join(format!("slot-{id}.sav")).is_file());
    }
}
