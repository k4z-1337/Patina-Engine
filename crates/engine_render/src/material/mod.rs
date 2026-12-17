//! Authored post materials. Queue a warm-up list before showing the scene, then select a
//! registered pass using typed overrides. Desktop asset revisions use the same path.
mod assets;
mod gpu;
mod shade;
mod surface;
use crate::{RegisteredPostPass, RenderPhase};
pub use assets::MaterialPlugin;
use engine_assets::ImageAsset;
use engine_core::Color;
pub use engine_material::{
    Blend, MaterialDef, MaterialInstance2d, Parameter, Stage, TextureDef, TileFilterTarget,
    TileSurfaceFilter, UniformDef,
};
pub(crate) use gpu::{PipelineUpdates, SurfacePrograms};
pub(crate) use shade::surface_layout;
pub use shade::{SURFACE_PAGE_FORMAT, SurfaceParams, SurfaceProgram, SurfaceShader};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
pub(crate) use surface::SurfaceCache;
pub use surface::{ExtractedSurfaces, SurfaceBinding, SurfaceBudget};

pub(super) struct Request {
    preloaded: bool,
    revision: u64,
    def: MaterialDef,
    source: String,
    images: Vec<ImageAsset>,
}

#[derive(Default)]
struct Receipt {
    installed: Option<MaterialDef>,
    generation: u64,
    error: Option<String>,
}
#[derive(Default)]
struct Reports {
    builds: u64,
    entries: BTreeMap<String, Receipt>,
}

#[derive(Default)]
pub struct MaterialLibrary {
    requests: BTreeMap<String, Request>,
    files: BTreeMap<String, assets::TrackedFile>,
    pub(crate) surface_entities: BTreeMap<u64, SurfaceBinding>,
    pub(crate) scene_passes: BTreeMap<RenderPhase, RegisteredPostPass>,
    reports: Arc<Mutex<Reports>>,
}

impl MaterialLibrary {
    /// Register or replace source. Equal submissions reuse the existing GPU pipeline.
    pub fn queue(
        &mut self,
        def: MaterialDef,
        source: String,
        images: Vec<ImageAsset>,
    ) -> Result<(), String> {
        self.enqueue(def, source, images, true)
    }

    fn enqueue(
        &mut self,
        def: MaterialDef,
        source: String,
        images: Vec<ImageAsset>,
        preloaded: bool,
    ) -> Result<(), String> {
        def.validate()?;
        if images.len() != def.textures.len() {
            return Err(format!(
                "{} needs {} textures, received {}",
                def.id,
                def.textures.len(),
                images.len()
            ));
        }
        let preloaded = preloaded || self.requests.get(&def.id).is_some_and(|r| r.preloaded);
        if let Some(old) = self.requests.get_mut(&def.id)
            && old.def == def
            && old.source == source
            && old
                .images
                .iter()
                .zip(&images)
                .all(|(a, b)| a.width == b.width && a.height == b.height && a.rgba8 == b.rgba8)
        {
            old.preloaded = preloaded;
            return Ok(());
        }
        self.requests.insert(
            def.id.clone(),
            Request {
                preloaded,
                revision: crate::post::next_generation(),
                def,
                source,
                images,
            },
        );
        Ok(())
    }

    pub fn ready(&self, id: &str) -> bool {
        self.reports
            .lock()
            .unwrap()
            .entries
            .get(id)
            .is_some_and(|r| r.installed.is_some())
    }
    pub fn error(&self, id: &str) -> Option<String> {
        self.reports
            .lock()
            .unwrap()
            .entries
            .get(id)
            .and_then(|r| r.error.clone())
    }
    /// Number of build attempts, including rejected edits. Frame draws never compile a program.
    pub fn compile_count(&self) -> u64 {
        self.reports.lock().unwrap().builds
    }
    pub fn pass(
        &self,
        id: &str,
        overrides: &BTreeMap<String, Parameter>,
    ) -> Result<(RenderPhase, RegisteredPostPass), String> {
        let reports = self.reports.lock().unwrap();
        let def = reports
            .entries
            .get(id)
            .and_then(|r| r.installed.as_ref())
            .ok_or_else(|| format!("{id} is not ready"))?;
        let [parameters, [r, g, b, a]] = def.parameters(overrides)?;
        let phase = match def.stage {
            Stage::Surface => return Err(format!("{id} is a sprite or tile surface material")),
            Stage::PostLights => RenderPhase::PostLights,
            Stage::PostBloom => RenderPhase::PostBloom,
            Stage::PostFog => RenderPhase::PostFog,
            Stage::PostContactShadows => RenderPhase::PostContactShadows,
            Stage::PostDepthOfField => RenderPhase::PostDepthOfField,
        };
        Ok((
            phase,
            RegisteredPostPass {
                shader: format!("material/{}", def.id),
                color: Color::rgba(r, g, b, a),
                parameters,
            },
        ))
    }
}
