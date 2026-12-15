//! Cross-platform save acceptance using the same prefab pack, authored map and reflected ranger
//! as the Studio starter project. The browser harness drives the exported functions below.
//! Its two ends are the browser's IndexedDB slots and the desktop's slot files; WASI has
//! neither, so nothing here builds for it.
#![cfg(any(not(target_family = "wasm"), target_os = "unknown"))]
use engine_core::{Transform, World};
use engine_save::{
    AreaDeltas, LoadOutcome, Migrations, SaveArchive, SaveHeader, SaveSlot, StorageBackend,
    Thumbnail, WorldSnapshot,
};
use engine_scene::{
    ComponentRegistry, PrefabRegistry, SceneDocument, SceneEntityId, persistence::PersistentScene,
};
use serde_json::{Value, json};

const AREA: &str = "meadowbrook";
const SCENE: &str = "scenes/meadowbrook.scene.json";
const RANGER: SceneEntityId = SceneEntityId(2);
struct Town {
    doc: SceneDocument,
    registry: ComponentRegistry,
    scene: PersistentScene,
    world: World,
    ticks: u64,
}
impl Town {
    fn start(save: Option<&SaveArchive>) -> Result<Self, String> {
        let mut registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::new();
        engine_editor::register_studio_sample_pack(&mut registry, &mut prefabs);
        registry.register(engine_script::patina_behavior_descriptor());
        let doc = engine_editor::build_meadowbrook_sample_scene(&registry, &prefabs);
        let mut world = World::new();
        let delta = save.and_then(|s| s.world.areas.get(AREA)?.get(SCENE));
        let scene = PersistentScene::instantiate(&doc, delta, &mut world, &registry, &prefabs)?;
        Ok(Self {
            doc,
            registry,
            scene,
            world,
            ticks: save.map_or(0, |s| s.world.ticks),
        })
    }
    fn step(&mut self, dx: i32, dy: i32) -> Result<(), String> {
        let entity = self.scene.bindings()[&RANGER];
        if !matches!((dx, dy), (0, -1) | (0, 1) | (-1, 0) | (1, 0)) {
            return Err("one cardinal step per tick".into());
        }
        let mut ranger = self
            .world
            .get::<&mut Transform>(entity)
            .map_err(|e| e.to_string())?;
        ranger.position.x += dx as f32 * 16.0;
        ranger.position.y += dy as f32 * 16.0;
        self.ticks = self.ticks.checked_add(1).ok_or("tick overflow")?;
        Ok(())
    }
    fn capture(&self, thumbnail: Option<Thumbnail>) -> Result<SaveArchive, String> {
        let delta = self.scene.capture(&self.world, &self.registry)?;
        let areas = AreaDeltas::from([(AREA.into(), [(SCENE.into(), delta)].into())]);
        Ok(SaveArchive {
            header: SaveHeader {
                game_id: "town.demo".into(),
                game_version: "1.0".into(),
                schema_version: 1,
                label: "Meadowbrook".into(),
                saved_unix_seconds: 1_735_689_600,
            },
            world: WorldSnapshot {
                active_area: AREA.into(),
                ticks: self.ticks,
                state: json!({}),
                areas,
            },
            thumbnail,
        })
    }
    fn map(&self) -> Value {
        let ground = self.doc.layer("Ground").unwrap();
        let tiles = ground.extract_dense_grid([-10, -6].into(), 20, 12);
        let figures=self.scene.bindings().iter().map(|(id,entity)|{
            let position=self.world.get::<&Transform>(*entity).unwrap().position;json!({"id":id.0.to_string(),"kind":self.doc.entities[id].prefab,"x":position.x,"y":position.y})
        }).collect::<Vec<_>>();
        json!({"tiles":tiles,"figures":figures})
    }
}
fn slot() -> SaveSlot {
    SaveSlot::new("adventure").unwrap()
}
fn restored(copies: &engine_save::SlotCopies) -> Result<SaveArchive, String> {
    match copies
        .load(&Migrations::new("town.demo", 1))
        .map_err(|e| e.to_string())?
    {
        LoadOutcome::Primary(a) | LoadOutcome::Recovered { archive: a, .. } => Ok(a),
        LoadOutcome::Empty => Err("empty adventure slot".into()),
    }
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod browser {
    use super::*;
    use engine_save::IndexedDbSlots;
    use wasm_bindgen::prelude::*;
    fn store() -> IndexedDbSlots {
        IndexedDbSlots::open("meadowbrook-transfer-test").unwrap()
    }
    #[wasm_bindgen]
    pub struct Meadowbrook(Town);
    #[wasm_bindgen]
    impl Meadowbrook {
        #[wasm_bindgen(constructor)]
        pub fn new() -> Result<Meadowbrook, String> {
            Ok(Self(Town::start(None)?))
        }
        pub fn step(&mut self, dx: i32, dy: i32) -> Result<(), String> {
            self.0.step(dx, dy)
        }
        pub fn map(&self) -> String {
            self.0.map().to_string()
        }
        pub fn digest(&self) -> Result<String, String> {
            self.0
                .capture(None)?
                .world
                .digest()
                .map_err(|e| e.to_string())
        }
        pub async fn save(&self, width: u16, height: u16, rgba: Vec<u8>) -> Result<(), String> {
            let store = store();
            let observed = store.read(&slot()).await.map_err(|e| e.to_string())?;
            let archive = self.0.capture(Some(Thumbnail {
                width,
                height,
                rgba8: rgba,
            }))?;
            store
                .save(&slot(), &observed, &archive)
                .await
                .map_err(|e| e.to_string())
        }
    }
    #[wasm_bindgen]
    pub async fn load_town() -> Result<Meadowbrook, String> {
        let copies = store().read(&slot()).await.map_err(|e| e.to_string())?;
        Ok(Meadowbrook(Town::start(Some(&restored(&copies)?))?))
    }
    #[wasm_bindgen]
    pub async fn export_slot() -> Result<Vec<u8>, String> {
        let copies = store().read(&slot()).await.map_err(|e| e.to_string())?;
        copies.primary.ok_or_else(|| "empty save".into())
    }
    #[wasm_bindgen]
    pub async fn compare_and_swap() -> Result<bool, String> {
        let store = store();
        let before = store.read(&slot()).await.map_err(|e| e.to_string())?;
        let mut next = restored(&before)?;
        next.header.label = "Autosave".into();
        store
            .save(&slot(), &before, &next)
            .await
            .map_err(|e| e.to_string())?;
        Ok(matches!(
            store.save(&slot(), &before, &next).await,
            Err(engine_save::SaveError::Conflict)
        ) && store.list().await.map_err(|e| e.to_string())? == [slot()])
    }
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn import_played_browser_slot_into_desktop() {
    let mut expected = Town::start(None).unwrap();
    expected.step(1, 0).unwrap();
    expected.step(0, 1).unwrap();
    let archive = if let Some(path) = std::env::var_os("PATINA_BROWSER_SAVE_EXPORT") {
        let bytes = std::fs::read(path).unwrap();
        Migrations::new("town.demo", 1).load(&bytes).unwrap()
    } else {
        expected
            .capture(Some(Thumbnail {
                width: 1,
                height: 1,
                rgba8: vec![3, 7, 11, 255],
            }))
            .unwrap()
    };
    let dir = tempfile::tempdir().unwrap();
    let store = engine_save::NativeSlots::open(dir.path()).unwrap();
    pollster::block_on(store.save(&slot(), &Default::default(), &archive)).unwrap();
    let again = restored(&pollster::block_on(store.read(&slot())).unwrap()).unwrap();
    let restored = Town::start(Some(&again)).unwrap();
    assert_eq!(restored.map(), expected.map());
    assert_eq!(
        restored.capture(None).unwrap().world.digest().unwrap(),
        expected.capture(None).unwrap().world.digest().unwrap()
    );
    assert!(again.thumbnail.is_some());
    if let Ok(browser_digest) = std::env::var("PATINA_BROWSER_SAVE_DIGEST") {
        assert_eq!(again.world.digest().unwrap(), browser_digest);
        assert_eq!(again.thumbnail.unwrap().rgba8.len(), 160 * 96 * 4);
    }
}
