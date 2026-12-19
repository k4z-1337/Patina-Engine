//! Adapter A. The ECS world and assets are built once from the shared input. Each frame
//! runs the production extract systems and `Renderer::render_to_external`, as a game does.
//! Mesh and texture uploads and pipeline creation happen lazily in the first frame, which
//! this adapter renders inside startup. Waits and readback are left to the benchmark loop.
#[path = "scene.rs"]
mod scene;

use crate::input::Fixture;
use engine_core::{Entity, Resources, Transform, ViewportConfig, World};
use engine_render::mesh3d::{MAX_LOCAL_LIGHTS_3D, Mesh3dFrameStats, extract_mesh3d};
use engine_render::{
    ExternalTarget, GpuContext, RenderFrameStats, RenderSettings, Renderer, extract_lighting,
    extract_look, extract_sprites, extract_view_zoom, oblique,
};
use glam::UVec2;
use serde_json::{Value, json};
use std::sync::Arc;

/// The two counter sets A exposes after a frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    pub frame: RenderFrameStats,
    pub mesh: Mesh3dFrameStats,
}

impl Frame {
    pub fn json(&self) -> Value {
        let (f, m) = (&self.frame, &self.mesh);
        json!({
            "frame":{"rendered":f.rendered,"backend":f.backend.map(|b|format!("{b:?}")),
                "output_size":[f.output_size.x,f.output_size.y],
                "output_format":f.output_format.map(|x|format!("{x:?}")),
                "logical_size":[f.logical_size.x,f.logical_size.y],"scale":f.scale,
                "shift":[f.shift.x,f.shift.y],"draw_calls":f.draw_calls,"zoom_steps":f.zoom_steps,
                "sprites_submitted":f.sprites.submitted,"sprites_drawn":f.sprites.drawn,
                "ui_drawn":f.ui.drawn},
            "mesh3d":{"active":m.active,"drawn_submeshes":m.drawn_submeshes,
                "culled_submeshes":m.culled_submeshes,"draw_calls":m.draw_calls,
                "directional_lights":m.directional_lights,"local_lights":m.local_lights,
                "culled_local_lights":m.culled_local_lights,"capped_local_lights":m.capped_local_lights,
                "shadow_passes":m.shadow_passes,"shadow_caster_draws":m.shadow_caster_draws,
                "shadow_pipelines_compiled":m.shadow_pipelines_compiled,
                "shadow_pipeline_variants_compiled":m.shadow_pipeline_variants_compiled,
                "shadow_atlas_bytes":m.shadow_atlas_bytes,"shadow_ubo_writes":m.shadow_ubo_writes,
                "sky_drawn":m.sky_drawn,"sky_pipeline_compiled":m.sky_pipeline_compiled,
                "active_fog_density":m.active_fog_density,
                "atmosphere_ubo_writes":m.atmosphere_ubo_writes},
        })
    }
}

/// Allocated and reserved bytes from wgpu's allocator report, where the backend has one.
pub fn allocator(gpu: &GpuContext) -> Option<[u64; 2]> {
    gpu.device
        .generate_allocator_report()
        .map(|r| [r.total_allocated_bytes, r.total_reserved_bytes])
}

/// An `Rgba8Unorm` offscreen output and its external target, as `render-bench-current` uses.
fn output(gpu: &GpuContext, size: [u32; 2]) -> (wgpu::Texture, ExternalTarget) {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("render_bench_3d_a_output"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target = ExternalTarget {
        view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        size: UVec2::from_array(size),
        format,
    };
    (texture, target)
}

/// Uncaptured validation errors become the run's first error.
pub fn watch_errors(gpu: &GpuContext) {
    gpu.device.on_uncaptured_error(Arc::new(|e: wgpu::Error| {
        let _ = crate::ERROR.set(format!("wgpu: {e}"));
    }));
}

fn check_size(gpu: &GpuContext, width: u32, height: u32) -> Result<(), String> {
    let max = gpu.max_texture_dimension();
    if !(16..=max).contains(&width) || !(16..=max).contains(&height) {
        return Err(format!(
            "integrated viewport {width}×{height} outside 16..={max}"
        ));
    }
    Ok(())
}

pub struct Integrated {
    pub renderer: Renderer,
    world: World,
    res: Resources,
    render_world: Resources,
    texture: wgpu::Texture,
    target: ExternalTarget,
    camera: Entity,
    clear: engine_core::Color,
    reference: bool,
    materials: u32,
    name: String,
    digest: String,
    tick: u64,
    triangles: u64,
    items: u32,
    lights: u32,
    baseline: Option<[u64; 2]>,
}

impl Integrated {
    /// Build the world, create the renderer and render one frame so every asset is resident.
    pub fn new(gpu: GpuContext, fixture: &Fixture) -> Result<Self, String> {
        check_size(&gpu, fixture.width, fixture.height)?;
        let built = scene::build(fixture)?;
        let viewport = built
            .res
            .get::<ViewportConfig>()
            .cloned()
            .ok_or("no viewport")?;
        let baseline = allocator(&gpu);
        watch_errors(&gpu);
        let (texture, target) = output(&gpu, [fixture.width, fixture.height]);
        let renderer = Renderer::new(gpu, None, &viewport);
        let mut adapter = Self {
            renderer,
            world: built.world,
            res: built.res,
            render_world: Resources::new(),
            texture,
            target,
            camera: built.camera,
            clear: built.clear,
            reference: scene::courtyard_reference(fixture),
            materials: built.materials,
            name: fixture.name.clone(),
            digest: fixture.digest.clone(),
            tick: fixture.tick,
            triangles: fixture.triangles,
            items: u32::try_from(fixture.items.len()).map_err(|_| "item count overflow")?,
            lights: u32::try_from(fixture.lights.len()).map_err(|_| "light count overflow")?,
            baseline,
        };
        adapter.prepare(fixture)?;
        adapter.render()?;
        Ok(adapter)
    }

    /// Run the production extract systems in `RenderPlugin` order. Motion changes only the
    /// camera transform. No uploads, report construction or readback take place here.
    pub fn prepare(&mut self, fixture: &Fixture) -> Result<(), String> {
        if self.name != fixture.name || (self.name != "motion" && self.digest != fixture.digest) {
            return Err(
                "integrated preparation requires the original fixture or another motion tick"
                    .into(),
            );
        }
        if self.name == "motion" {
            let mut transform = self
                .world
                .get::<&mut Transform>(self.camera)
                .map_err(|e| format!("camera transform: {e}"))?;
            *transform = fixture.camera_transform();
            drop(transform);
            self.digest.clone_from(&fixture.digest);
        }
        self.tick = fixture.tick;
        let rw = &mut self.render_world;
        extract_look(&self.world, &self.res, rw);
        extract_lighting(&self.world, &self.res, rw);
        oblique::extract_oblique_meshes(&self.world, &self.res, rw);
        extract_sprites(&self.world, &self.res, rw);
        extract_view_zoom(&self.world, &self.res, rw);
        extract_mesh3d(&self.world, &self.res, rw);
        Ok(())
    }

    /// Record and submit one frame into the offscreen output.
    pub fn render(&mut self) -> Result<Frame, String> {
        let target = ExternalTarget {
            view: self.target.view.clone(),
            size: self.target.size,
            format: self.target.format,
        };
        self.render_into(&target)
    }

    /// Record and submit one frame into `target`, for example a browser surface texture.
    pub fn render_into(&mut self, target: &ExternalTarget) -> Result<Frame, String> {
        let frame = self
            .renderer
            .render_to_external(&self.render_world, &self.res, target);
        if !frame.rendered {
            return Err("engine_render skipped the frame".into());
        }
        let mesh = self.renderer.mesh3d_stats();
        if !mesh.active {
            return Err("engine_render did not run the 3D route".into());
        }
        Ok(Frame { frame, mesh })
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn size(&self) -> [u32; 2] {
        self.target.size.to_array()
    }

    /// Change the authored internal size and replace the harness-owned output. The renderer
    /// resizes its own targets on the next frame.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<(), String> {
        check_size(self.renderer.gpu(), width, height)?;
        self.res
            .get_mut::<ViewportConfig>()
            .ok_or("no viewport")?
            .internal_size = UVec2::new(width, height);
        (self.texture, self.target) = output(self.renderer.gpu(), [width, height]);
        Ok(())
    }

    /// Destroy the actual device. The loss callback may arrive later.
    pub fn lose(&self) {
        self.renderer.gpu().device.destroy();
    }

    /// Recreate the device through the renderer's public recovery path, then rebuild the
    /// harness-owned output on the replacement device.
    pub async fn recover(&mut self) -> Result<Value, String> {
        if !self.renderer.is_device_lost() {
            return Err("device loss was not observed".into());
        }
        let before = self.renderer.gpu().adapter.get_info();
        let old = self.renderer.gpu().device.clone();
        let viewport = self
            .res
            .get::<ViewportConfig>()
            .cloned()
            .ok_or("no viewport")?;
        let settings = RenderSettings {
            present_to_window: false,
            ..RenderSettings::default()
        };
        self.renderer
            .recreate_device(&settings, &viewport)
            .await
            .map_err(|e| e.to_string())?;
        let gpu = self.renderer.gpu();
        if self.renderer.is_device_lost() || old == gpu.device {
            return Err("replacement device unavailable".into());
        }
        let after = gpu.adapter.get_info();
        if (
            &before.name,
            before.backend,
            &before.driver,
            &before.driver_info,
        ) != (
            &after.name,
            after.backend,
            &after.driver,
            &after.driver_info,
        ) {
            return Err("adapter changed on recovery".into());
        }
        watch_errors(gpu);
        (self.texture, self.target) = output(gpu, self.size());
        Ok(
            json!({"destroyed_device":true,"recreated":true,"same_adapter":true,
            "scope":"Real wgpu device destruction, then Renderer::recreate_device on the original instance."}),
        )
    }

    pub fn settings(&self) -> Value {
        let reference = self.reference;
        let mut differences = vec![
            "A shades into the 8-bit sRGB scene target (Route A2 PixelArtSceneTarget) and composites at scale 1. Blending and quantization happen there.",
            "A applies PBR Neutral to lit materials only. Unlit materials bypass the tone curve.",
        ];
        if self.lights > 0 {
            differences.push("A attenuates local lights with ADR-0007 distance bands (light_band), culls them to the frustum and caps the nearest 32.");
        }
        if reference {
            differences.push("A uses two 512 px directional cascades to 22 m, its procedural sky dome, height fog, the M6 light reference and the 2D bloom pass.");
        }
        let camera = self
            .world
            .get::<&Transform>(self.camera)
            .map(|t| json!({"position":t.position.to_array(),"rotation":t.rotation.to_array()}))
            .unwrap_or(Value::Null);
        let projection = self
            .world
            .get::<&engine_mesh::Camera3d>(self.camera)
            .map(|c| format!("{:?}", c.projection))
            .unwrap_or_default();
        json!({
            "input_sha256":self.digest,
            "size":self.size(),
            "output_format":format!("{:?}",self.target.format),
            "output_transfer":"sRGB bytes in a Unorm texture",
            "route":"RenderResolution3d::PixelArtSceneTarget, scene_density 1",
            "camera":camera,
            "projection":projection,
            "coordinates":"right-handed Y-up metres. Lights enter as (Transform, LightHeight) at 32 px per metre.",
            "clear_srgb":[self.clear.r,self.clear.g,self.clear.b,self.clear.a],
            "materials":self.materials,
            "look":if reference {"M6 09:30 panel: High quality, lighting on, bloom on, 2D post fog on"} else {"LookSettings::default, black SkyLight, no sky dome, fog or shadows"},
            "differences":differences,
        })
    }

    /// Report A's own frame counters with the offered workload.
    pub fn counters(&self, stats: &Frame) -> Result<Value, String> {
        let m = &stats.mesh;
        let offered = m
            .drawn_submeshes
            .checked_add(m.culled_submeshes)
            .ok_or("submesh count overflow")?;
        Ok(json!({
            "items_offered":self.items,
            "submeshes_drawn":m.drawn_submeshes,
            "submeshes_culled":m.culled_submeshes,
            "submeshes_seen":offered,
            "materials":self.materials,
            "color_pass_draw_calls":m.draw_calls,
            "frame_draw_calls":stats.frame.draw_calls,
            "lights_offered":self.lights,
            "lights_packed":m.local_lights,
            "lights_culled":m.culled_local_lights,
            "lights_capped":m.capped_local_lights,
            "light_cap":MAX_LOCAL_LIGHTS_3D,
            "light_order":"entity ID, equal to fixture order",
            "directional_lights":m.directional_lights,
            "shadow_passes":m.shadow_passes,
            "shadow_caster_draws":m.shadow_caster_draws,
            "shadow_atlas_bytes":m.shadow_atlas_bytes,
            "sky_draws":u32::from(m.sky_drawn),
            "input_triangles":self.triangles,
            "rasterized_triangles":Value::Null,
            "triangle_limit":"No per-pixel visibility or rasterized triangle counter is exposed.",
        }))
    }

    /// Drop every renderer resource and report the allocator against the pre-renderer level.
    pub fn destroy(self) -> Value {
        let device = self.renderer.gpu().device.clone();
        let adapter = self.renderer.gpu().adapter.clone();
        let baseline = self.baseline;
        drop(self);
        let _ = device.poll(wgpu::PollType::Poll);
        let after = device
            .generate_allocator_report()
            .map(|r| [r.total_allocated_bytes, r.total_reserved_bytes]);
        json!({
            "allocator_before":baseline,"allocator_after":after,
            "returned_to_baseline":match (baseline, after) {
                (Some(b), Some(a)) => Some(a[0] <= b[0]),
                _ => None,
            },
            "backend":format!("{:?}",adapter.get_info().backend),
            "scope":"wgpu allocator bytes where the backend reports them. No per-handle registry in engine_render.",
        })
    }
}
