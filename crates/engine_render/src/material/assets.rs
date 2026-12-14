use super::{MaterialDef, MaterialLibrary};
use engine_assets::{Asset, AssetLoadState, AssetServer, Handle, ImageAsset};
use engine_core::{App, Entity, InheritedVisibility, Plugin, Stage, Visibility};
use std::collections::{BTreeMap, BTreeSet};

struct Definition(MaterialDef);
impl Asset for Definition {}
struct ShaderText(String);
impl Asset for ShaderText {}
pub(super) struct TrackedFile {
    preloaded: bool,
    definition: Handle<Definition>,
    revision: Option<u64>,
    id: Option<String>,
    shader: Option<Handle<ShaderText>>,
    textures: Vec<Handle<ImageAsset>>,
    observed: Vec<u64>,
    error: Option<String>,
}

/// Register after the asset plugin. Failed descriptor, texture and shader edits keep the
/// previous installed pass available while the file watcher waits for a correction.
pub struct MaterialPlugin;
impl Plugin for MaterialPlugin {
    fn build(&self, app: &mut App) {
        app.add_event::<engine_assets::AssetEvent<Definition>>();
        app.add_event::<engine_assets::AssetEvent<ShaderText>>();
        app.resources.get_or_insert_default::<MaterialLibrary>();
        app.add_system(Stage::PreUpdate, |world, resources| {
            let Some(mut library) = resources.remove::<MaterialLibrary>() else {
                return;
            };
            if let Some(server) = resources.get_mut::<AssetServer>() {
                let mut query = world.query::<(
                    Entity,
                    &super::MaterialInstance2d,
                    Option<&Visibility>,
                    Option<&InheritedVisibility>,
                )>();
                let mut referenced = BTreeSet::new();
                let mut active: Vec<_> = query
                    .iter()
                    .filter(|(_, instance, vis, inherited)| {
                        if instance.material.is_empty() {
                            return false;
                        }
                        referenced.insert(instance.material.as_str());
                        vis.is_none_or(|v| v.visible) && inherited.is_none_or(|v| v.0)
                    })
                    .collect();
                library.release_unreferenced(&referenced);
                active.sort_by_key(|(entity, ..)| entity.to_bits().get());
                for (_, instance, ..) in &active {
                    if !library.requests.contains_key(&instance.material) {
                        let _ = library.track(server, &instance.material, false);
                    }
                }
                library.refresh(server);
                library.scene_passes.clear();
                library.surface_entities.clear();
                for (entity, instance, ..) in active {
                    let Some(id) = library
                        .files
                        .get(&instance.material)
                        .and_then(|file| file.id.as_ref())
                        .or_else(|| {
                            library
                                .requests
                                .get_key_value(&instance.material)
                                .map(|(k, _)| k)
                        })
                    else {
                        continue;
                    };
                    if let Ok(binding) = library.surface(id, &instance.overrides) {
                        library
                            .surface_entities
                            .insert(entity.to_bits().get(), binding);
                    } else if let Ok((phase, pass)) = library.pass(id, &instance.overrides) {
                        library.scene_passes.entry(phase).or_insert(pass);
                    }
                }
            }
            resources.insert(library);
        });
    }
}

impl MaterialLibrary {
    pub fn load(&mut self, server: &mut AssetServer, path: &str) -> Result<(), String> {
        self.track(server, path, true)
    }

    fn release_unreferenced(&mut self, referenced: &BTreeSet<&str>) {
        self.files.retain(|path, file| {
            if file.preloaded
                || referenced.contains(path.as_str())
                || file.id.as_deref().is_some_and(|id| referenced.contains(id))
            {
                return true;
            }
            if let Some(id) = &file.id
                && self.requests.get(id).is_some_and(|r| !r.preloaded)
            {
                self.requests.remove(id);
                self.reports.lock().unwrap().entries.remove(id);
            }
            false
        });
    }

    fn track(
        &mut self,
        server: &mut AssetServer,
        path: &str,
        preloaded: bool,
    ) -> Result<(), String> {
        if !engine_material::logical_path(path) || !path.ends_with(".material.json") {
            return Err("expected a project-relative .material.json file".into());
        }
        self.files
            .entry(path.into())
            .and_modify(|f| f.preloaded |= preloaded)
            .or_insert_with(|| {
                let definition = server.load_with_decoder(path, None, |bytes, _, path| {
                    let def =
                        MaterialDef::from_file_json(&bytes).map_err(|e| format!("{path}: {e}"))?;
                    def.validate().map_err(|e| format!("{path}: {e}"))?;
                    Ok(Definition(def))
                });
                server.release_when_unused(&definition);
                TrackedFile {
                    preloaded,
                    definition,
                    revision: None,
                    id: None,
                    shader: None,
                    textures: Vec::new(),
                    observed: Vec::new(),
                    error: None,
                }
            });
        Ok(())
    }
    /// Asset decode errors can precede a valid material ID.
    pub fn file_error(&self, path: &str) -> Option<&str> {
        self.files.get(path).and_then(|f| f.error.as_deref())
    }
    pub fn refresh(&mut self, server: &mut AssetServer) {
        let mut files = std::mem::take(&mut self.files);
        let mut owners: BTreeMap<String, String> = files
            .iter()
            .filter_map(|(p, f)| Some((f.id.clone()?, p.clone())))
            .collect();
        for (path, file) in &mut files {
            let result = file.read(server).and_then(|source| {
                if let Some((def, shader, images, revisions)) = source {
                    if owners.get(&def.id).is_some_and(|owner| owner != path) {
                        return Err(format!("material ID {} is already in use", def.id));
                    }
                    let id = def.id.clone();
                    self.enqueue(def, shader, images, false)?;
                    owners.insert(id.clone(), path.clone());
                    file.id = Some(id);
                    file.observed = revisions;
                }
                Ok(())
            });
            match result {
                Ok(()) => file.error = None,
                Err(message) => {
                    if file.error.as_ref() != Some(&message) {
                        log::warn!("{path}: {message}");
                    }
                    file.error = Some(message);
                }
            }
        }
        self.files = files;
    }
}

fn loaded<T: Asset>(server: &AssetServer, h: &Handle<T>) -> Result<Option<u64>, String> {
    match server.state(h) {
        AssetLoadState::Failed(e) => Err(e),
        AssetLoadState::NotFound => Err("material dependency was evicted".into()),
        AssetLoadState::Loading => Ok(None),
        AssetLoadState::Loaded => Ok(server.revision(h)),
    }
}
type FileSource = (MaterialDef, String, Vec<ImageAsset>, Vec<u64>);
impl TrackedFile {
    fn read(&mut self, server: &mut AssetServer) -> Result<Option<FileSource>, String> {
        let Some(rev) = loaded(server, &self.definition)? else {
            return Ok(None);
        };
        if self.revision != Some(rev) {
            let def = &server
                .get(&self.definition)
                .ok_or("missing material definition")?
                .0;
            if self.id.as_ref().is_some_and(|id| *id != def.id) {
                return Err("an active material's stable ID changed".into());
            }
            let path = def.shader.clone();
            let images = def.textures.clone();
            let shader = server.load_with_decoder(&path, None, |bytes, _, p| {
                String::from_utf8(bytes)
                    .map(ShaderText)
                    .map_err(|e| format!("{p}: {e}"))
            });
            server.release_when_unused(&shader);
            self.shader = Some(shader);
            self.textures = images
                .iter()
                .map(|i| {
                    let image = server.load_image(&i.path);
                    server.release_when_unused(&image);
                    image
                })
                .collect();
            self.revision = Some(rev);
        }
        let shader = self.shader.as_ref().ok_or("missing shader handle")?;
        let Some(shader_rev) = loaded(server, shader)? else {
            return Ok(None);
        };
        let mut revisions = vec![rev, shader_rev];
        for image in &self.textures {
            let Some(r) = loaded(server, image)? else {
                return Ok(None);
            };
            revisions.push(r);
        }
        if self.observed == revisions {
            return Ok(None);
        }
        let def = server
            .get(&self.definition)
            .ok_or("missing material definition")?
            .0
            .clone();
        let source = server.get(shader).ok_or("missing WGSL asset")?.0.clone();
        let images = self
            .textures
            .iter()
            .map(|h| server.get(h).cloned().ok_or("missing material image"))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some((def, source, images, revisions)))
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use engine_assets::AssetPlugin;
    use std::time::Duration;

    #[test]
    fn scene_material_retires_after_last_owner_while_explicit_preload_survives() {
        let mut app = App::new(Default::default());
        app.add_plugin(AssetPlugin {
            base_dir: concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/materials").into(),
        })
        .add_plugin(MaterialPlugin);
        let path = "ink.material.json";
        let instance = || super::super::MaterialInstance2d {
            material: path.into(),
            overrides: Default::default(),
        };
        let first = app.world.spawn((instance(),));
        let second = app.world.spawn((instance(), Visibility::HIDDEN));
        let pump = |app: &mut App| {
            for _ in 0..5 {
                app.tick_frame_with_dt(Duration::from_millis(16));
            }
        };
        let ids = |app: &App| {
            let file = &app.resources.get::<MaterialLibrary>().unwrap().files[path];
            (
                file.definition.id().raw(),
                file.shader.as_ref().unwrap().id().raw(),
            )
        };
        pump(&mut app);
        let old = ids(&app);
        app.world.despawn(first).unwrap();
        pump(&mut app);
        assert_eq!(ids(&app), old);
        app.world.despawn(second).unwrap();
        pump(&mut app);
        let lib = app.resources.get::<MaterialLibrary>().unwrap();
        assert!(lib.files.is_empty() && lib.requests.is_empty());
        let back = app.world.spawn((instance(),));
        pump(&mut app);
        let new_ids = ids(&app);
        assert_ne!(
            old.0, new_ids.0,
            "descriptor was retired by the asset server"
        );
        assert_ne!(
            old.1, new_ids.1,
            "shader bytes were retired by the asset server"
        );
        let mut lib = app.resources.remove::<MaterialLibrary>().unwrap();
        lib.load(app.resources.get_mut::<AssetServer>().unwrap(), path)
            .unwrap();
        app.resources.insert(lib);
        app.world.despawn(back).unwrap();
        pump(&mut app);
        assert_eq!(ids(&app), new_ids);
        assert!(
            app.resources
                .get::<MaterialLibrary>()
                .unwrap()
                .requests
                .contains_key("ink")
        );
    }
}
