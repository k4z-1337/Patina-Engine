//! Adapter B. Upload immutable assets once. Leave submission, waits, and timer queries to
//! the benchmark loop. Only a separately requested proof frame enqueues a texture copy.

#[path = "lean/evidence.rs"]
mod evidence;
#[path = "lean/scene.rs"]
mod scene;

use crate::input::Fixture;
use engine_gpu::{
    CaptureRing, ClearColor, FrameEncoder, GpuDevice, GpuError, ResourceStats, TextureFormat,
};
use engine_gpu_3d::{
    CaptureMode3d, ExternalTarget3d, Frame3dStats, MaterialTexturesHandle3d, MeshHandle3d,
    PrefilteredEnvMap3d, Renderer3d, Renderer3dConfig, Scene3d, TargetLoadOp3d,
};

pub struct Lean {
    pub renderer: Renderer3d,
    pub scene: Scene3d,
    target: ExternalTarget3d,
    meshes: Vec<MeshHandle3d>,
    normal: Option<MaterialTexturesHandle3d>,
    name: String,
    digest: String,
    tick: u64,
    triangles: u64,
    baseline: ResourceStats,
}

const SHADOW_TILE: u32 = 512;
const SHADOW_ATLAS: u32 = 2 * SHADOW_TILE;

fn target(gpu: &mut GpuDevice, size: [u32; 2], srgb: bool) -> Result<ExternalTarget3d, GpuError> {
    let texture = Renderer3d::create_capture_target(gpu, size, srgb)?;
    Ok(ExternalTarget3d {
        texture,
        format: gpu.texture_format(texture)?,
        target_size_px: size,
        viewport_rect_px: [0, 0, size[0], size[1]],
        load_op: TargetLoadOp3d::Clear(ClearColor::BLACK),
    })
}

fn check_size(gpu: &GpuDevice, width: u32, height: u32) -> Result<(), String> {
    let max = gpu.capabilities().max_texture_dimension_2d;
    if !(16..=max).contains(&width) || !(16..=max).contains(&height) {
        return Err(format!("lean viewport {width}×{height} outside 16..={max}"));
    }
    Ok(())
}

impl Lean {
    pub fn new(gpu: &mut GpuDevice, fixture: &Fixture) -> Result<Self, String> {
        Self::create(gpu, fixture, None)
    }

    #[cfg(target_family = "wasm")]
    pub fn new_for_surface(
        gpu: &mut GpuDevice,
        fixture: &Fixture,
        present_format: TextureFormat,
    ) -> Result<Self, String> {
        Self::create(gpu, fixture, Some(present_format))
    }

    fn create(
        gpu: &mut GpuDevice,
        fixture: &Fixture,
        present_format: Option<TextureFormat>,
    ) -> Result<Self, String> {
        check_size(gpu, fixture.width, fixture.height)?;
        scene::validate(fixture)?;
        let diagnostic = scene::courtyard_reference(fixture);
        if diagnostic && gpu.capabilities().max_texture_dimension_2d < SHADOW_ATLAS {
            return Err(format!(
                "lean reference requires a {SHADOW_ATLAS} px shadow atlas"
            ));
        }
        let config = Renderer3dConfig {
            width: fixture.width,
            height: fixture.height,
            enable_shadows: diagnostic,
            shadow_map_size: SHADOW_TILE,
            enable_bloom: diagnostic,
            enable_cel_outlines: false,
            enable_ssao: false,
            enable_ssr: false,
            enable_hiz_occlusion: false,
            msaa_samples: 1,
            present_format,
            ..Renderer3dConfig::default()
        };
        let baseline = gpu.resource_stats();
        gpu.run_transactional(|gpu| {
            let mut renderer = Renderer3d::new(gpu, config)?;
            let mut meshes = Vec::with_capacity(fixture.meshes.len());
            for mesh in &fixture.meshes {
                let data = scene::mesh_data(mesh)?;
                meshes.push(renderer.upload_mesh(gpu, "shared_fixture", &data)?);
            }
            let normal = if diagnostic {
                Some(renderer.upload_pbr_texture_set(
                    gpu,
                    "carved_stone",
                    &scene::stone_textures(fixture),
                )?)
            } else {
                None
            };
            // Renderer3d starts with a sunny specular probe independent of Scene3d's SH.
            // Replace it once, including every roughness mip, even when using a black sky.
            let black = PrefilteredEnvMap3d::from_radiance(|_| glam::Vec3::ZERO);
            renderer.set_environment_ibl(gpu, &black)?;
            let target = target(gpu, [fixture.width, fixture.height], diagnostic)?;
            let mut adapter = Self {
                renderer,
                scene: scene::environment(fixture),
                target,
                meshes,
                normal,
                name: fixture.name.clone(),
                digest: fixture.digest.clone(),
                tick: fixture.tick,
                triangles: fixture.triangles,
                baseline,
            };
            adapter
                .prepare(fixture)
                .map_err(|detail| GpuError::InvalidDescriptor {
                    field: "benchmark.fixture",
                    detail,
                })?;
            Ok(adapter)
        })
        .map_err(|e| e.to_string())
    }

    /// Refill the dynamic scene from the canonical input. Motion changes only the camera.
    /// No GPU uploads, report construction, or readback take place in this step.
    pub fn prepare(&mut self, fixture: &Fixture) -> Result<(), String> {
        if self.name != fixture.name || (self.name != "motion" && self.digest != fixture.digest) {
            return Err(
                "lean preparation requires the original fixture or another motion tick".into(),
            );
        }
        scene::populate(&mut self.scene, fixture, &self.meshes, self.normal)?;
        if self.name == "motion" {
            self.digest.clone_from(&fixture.digest);
        }
        self.tick = fixture.tick;
        Ok(())
    }

    pub fn encode(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
    ) -> Result<Frame3dStats, String> {
        self.renderer
            .encode_to_target(gpu, enc, &self.scene, self.target)
            .map_err(|e| e.to_string())
    }

    /// Submit a new clean frame, with its own frame and simulation identities. The caller
    /// must poll for this exact pair and verify dimensions before accepting the image.
    pub fn capture(
        &mut self,
        gpu: &mut GpuDevice,
        ring: &mut CaptureRing,
        frame: u64,
        tick: u64,
    ) -> Result<Frame3dStats, String> {
        if tick != self.tick {
            return Err(format!(
                "lean prepared tick {}, requested {tick}",
                self.tick
            ));
        }
        let (stats, queued) = self
            .renderer
            .encode_and_enqueue_capture(
                gpu,
                ring,
                self.target.texture,
                &self.scene,
                CaptureMode3d::CleanTonemapped,
                frame,
                tick,
            )
            .map_err(|e| e.to_string())?;
        if !queued {
            return Err(format!(
                "lean frame {frame} tick {tick} submitted without a capture slot"
            ));
        }
        Ok(stats)
    }

    /// Replace the external output alongside the renderer's internal targets. Failed
    /// allocations leave the old external handle valid.
    pub fn resize(&mut self, gpu: &mut GpuDevice, width: u32, height: u32) -> Result<(), String> {
        check_size(gpu, width, height)?;
        if self.target.target_size_px == [width, height] {
            return Ok(());
        }
        let next = gpu
            .run_transactional(|gpu| {
                let next = target(gpu, [width, height], self.target.format.is_srgb())?;
                self.renderer.resize(gpu, width, height)?;
                Ok(next)
            })
            .map_err(|e| e.to_string())?;
        let old = std::mem::replace(&mut self.target, next);
        gpu.destroy_texture(old.texture).map_err(|e| e.to_string())
    }

    pub fn destroy(self, gpu: &mut GpuDevice) -> Result<serde_json::Value, String> {
        let output = gpu.destroy_texture(self.target.texture);
        let renderer = self.renderer.destroy(gpu);
        output.and(renderer).map_err(|e| e.to_string())?;
        let after = gpu.resource_stats();
        Ok(serde_json::json!({
            "before":self.baseline,
            "after":after,
            "matched":after == self.baseline,
        }))
    }
}

#[cfg(test)]
#[path = "lean/tests.rs"]
mod tests;
