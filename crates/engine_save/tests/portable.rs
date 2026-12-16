use engine_save::{
    Generation, LoadOutcome, Migrations, SaveArchive, SaveError, SaveSlot, SlotCopies,
    StorageBackend,
};
use serde_json::json;
const GOLDEN: &[u8] = include_bytes!("fixtures/town-v1.sav");
#[test]
fn golden_bytes_and_replay_digest_survive_restore_and_migration() {
    let snapshot = SaveArchive::decode(GOLDEN).unwrap();
    assert_eq!(snapshot.world.ticks, 9_007_199_254_740_993);
    assert_eq!(
        snapshot.thumbnail.as_ref().unwrap().rgba8,
        [0, 0, 0, 255, 11, 42, 33, 255]
    );
    assert_eq!(snapshot.encode().unwrap(), GOLDEN);
    assert_eq!(
        snapshot.world.digest().unwrap(),
        "c2555464f42e715deaa8660dbe890b1713d9f17f15072e9baa26c590f51c370c"
    );
    assert_eq!(
        engine_core::digest::canonical_digest(serde_json::to_value(&snapshot.world).unwrap())
            .unwrap(),
        snapshot.world.digest().unwrap()
    );
    let mut migrations = Migrations::new("town.demo", 2);
    assert!(matches!(
        migrations.load(GOLDEN),
        Err(SaveError::MissingMigration(1))
    ));
    migrations
        .register(1, |world| {
            let coins = world
                .state
                .as_object_mut()
                .and_then(|map| map.remove("coins"))
                .ok_or("missing coins")?;
            world.state["inventory"] = json!({"coins":coins});
            Ok(())
        })
        .unwrap();
    let migrated = migrations.load(GOLDEN).unwrap();
    assert_eq!(migrated.header.schema_version, 2);
    assert_eq!(migrated.world.state["inventory"]["coins"], 7);
    let bytes = migrated.encode().unwrap();
    assert_eq!(migrations.load(&bytes).unwrap(), migrated);
    assert!(matches!(
        Migrations::new("town.demo", 1).load(&bytes),
        Err(SaveError::FutureSchema {
            generation: None,
            ..
        })
    ));
    assert!(matches!(
        Migrations::new("other", 1).load(GOLDEN),
        Err(SaveError::WrongGame {
            generation: None,
            ..
        })
    ));
}
#[test]
fn rejects_truncation_corruption_and_wide_lengths_before_allocation() {
    for i in 0..GOLDEN.len() {
        assert!(SaveArchive::decode(&GOLDEN[..i]).is_err());
    }
    for length in [(1_u64 << 32) - 1, 1_u64 << 32, (1_u64 << 32) + 1, u64::MAX] {
        let mut bytes = GOLDEN.to_vec();
        bytes[12..20].copy_from_slice(&length.to_le_bytes());
        assert!(matches!(
            SaveArchive::decode(&bytes),
            Err(SaveError::Format(_))
        ));
    }
    let mut bad = GOLDEN.to_vec();
    bad[27] ^= 1;
    assert!(matches!(
        SaveArchive::decode(&bad),
        Err(SaveError::Checksum)
    ));
    let copies = SlotCopies {
        primary: Some(bad),
        backup: Some(GOLDEN.to_vec()),
        ..Default::default()
    };
    assert!(matches!(
        copies.load(&Migrations::new("town.demo", 1)).unwrap(),
        LoadOutcome::Recovered {
            primary_error: SaveError::Checksum,
            ..
        }
    ));
    for id in ["../slot", "Hero", "slot/file", "", "é"] {
        assert!(SaveSlot::new(id).is_err());
    }
}

// A refusal must happen before any backend I/O, including on Wasm.
struct NoWrites;
impl StorageBackend for NoWrites {
    async fn list(&self) -> Result<Vec<SaveSlot>, SaveError> {
        unreachable!()
    }
    async fn read(&self, _: &SaveSlot) -> Result<SlotCopies, SaveError> {
        unreachable!()
    }
    async fn commit(
        &self,
        _: &SaveSlot,
        _: &SlotCopies,
        _: &[u8],
        _: bool,
    ) -> Result<(), SaveError> {
        panic!("refused save reached commit")
    }
}

fn check_refusal(generation: Generation, game: &str, schema: u32) {
    use std::task::{Context, Poll, Waker};
    let slot = SaveSlot::new("town").unwrap();
    let incoming = SaveArchive::decode(GOLDEN).unwrap();
    let mut incompatible = incoming.clone();
    incompatible.header.game_id = game.into();
    incompatible.header.schema_version = schema;
    let mut copies = SlotCopies {
        primary: Some(GOLDEN.to_vec()),
        backup: Some(GOLDEN.to_vec()),
        ..Default::default()
    };
    let blocked = Some(incompatible.encode().unwrap());
    match generation {
        Generation::Primary => copies.primary = blocked,
        Generation::Backup => copies.backup = blocked,
    }
    let mut save = std::pin::pin!(NoWrites.save(&slot, &copies, &incoming));
    let Poll::Ready(Err(error)) = save.as_mut().poll(&mut Context::from_waker(Waker::noop()))
    else {
        panic!("expected refusal before commit")
    };
    let message = error.to_string().to_ascii_lowercase();
    let name = match generation {
        Generation::Primary => "primary",
        Generation::Backup => "backup",
    };
    assert!(message.contains(name), "{error}");
    let source = match error {
        SaveError::WrongGame {
            generation,
            expected,
            found,
        } if game != "town.demo" => {
            assert_eq!(expected, "town.demo");
            assert_eq!(found, game);
            generation
        }
        SaveError::FutureSchema {
            generation,
            found,
            supported: 1,
        } if schema > 1 && found == schema => generation,
        other => panic!("unexpected refusal: {other:?}"),
    };
    assert_eq!(source, Some(generation));
}

#[test]
fn wrong_game_names_primary() {
    check_refusal(Generation::Primary, "other", 1);
}
#[test]
fn wrong_game_names_backup() {
    check_refusal(Generation::Backup, "other", 1);
}
#[test]
fn future_schema_names_primary() {
    check_refusal(Generation::Primary, "town.demo", 2);
}
#[test]
fn future_schema_names_backup() {
    check_refusal(Generation::Backup, "town.demo", 2);
}
