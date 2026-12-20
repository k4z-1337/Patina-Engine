//! Ordered screen effects for the internal scene and the native post target.
use bytemuck::{Pod, Zeroable};
use engine_core::{Color, web_time::Instant};
use glam::Vec2;
use std::collections::HashMap;

use crate::{
    GpuContext, RenderPhase, SceneTarget,
    post::{PostStack, PostTarget, fullscreen_pass, fullscreen_pipeline},
    transitions::{FlashLimiter, ScreenTransition, TransitionKind},
};

/// An ellipse in normalized aperture coordinates (top-left origin).
#[derive(Debug, Clone, Copy)]
pub struct PostContact {
    pub center: Vec2,
    pub radius: Vec2,
}

/// Screen Y approximates depth on a flat 2D ground plane. Inside the focus band art stays sharp.
#[derive(Debug, Clone, Copy)]
pub struct GroundFocus {
    pub center_y: f32,
    pub half_width: f32,
    pub max_radius_px: f32,
}

/// A previously registered WGSL pass, executed before its native phase.
#[derive(Debug, Clone)]
pub struct RegisteredPostPass {
    pub shader: String,
    pub color: Color,
    /// Available as `effect.values` in the shader.
    pub parameters: [f32; 4],
}

/// Native effects in phase order. Up to 32 contacts are drawn per frame.
#[derive(Debug, Clone)]
pub struct PostEffects {
    /// Optional programmable pass before each of the five native stages in `RenderPhase::POST_STACK`.
    pub passes: HashMap<RenderPhase, RegisteredPostPass>,
    pub contacts: Vec<PostContact>,
    pub contact_color: Color,
    pub focus: Option<GroundFocus>,
}
impl Default for PostEffects {
    fn default() -> Self {
        Self {
            passes: HashMap::new(),
            contacts: Vec::new(),
            contact_color: Color::rgba(0., 0., 0., 0.35),
            focus: None,
        }
    }
}
impl PostEffects {
    fn has_contacts(&self) -> bool {
        self.contact_color.a > 0. && self.contacts.iter().any(valid_contact)
    }
    fn focus(&self) -> Option<GroundFocus> {
        self.focus.filter(|f| {
            f.center_y.is_finite()
                && f.half_width.is_finite()
                && f.max_radius_px.is_finite()
                && f.max_radius_px > 0.
        })
    }
    pub(crate) fn active(&self) -> bool {
        self.has_contacts()
            || self.focus().is_some()
            || self
                .passes
                .keys()
                .any(|p| RenderPhase::POST_STACK.contains(p))
    }
}
fn valid_contact(c: &PostContact) -> bool {
    c.center.is_finite() && c.radius.is_finite() && c.radius.min_element() > 0.
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    color: [f32; 4],
    values: [f32; 4],
    rect: [f32; 4],
    ellipses: [[f32; 4]; 32],
}

const FULLSCREEN: &str = include_str!("shaders/fullscreen.wgsl");
const EFFECTS: &str = include_str!("shaders/screen_effects.wgsl");

pub(crate) struct CustomProgram {
    pub pipeline: wgpu::RenderPipeline,
    pub textures: Option<wgpu::BindGroup>,
}
struct Programs {
    layout: wgpu::BindGroupLayout,
    #[cfg(feature = "materials")]
    surface_layout: wgpu::BindGroupLayout,
    builtin: wgpu::RenderPipeline,
    custom: HashMap<String, CustomProgram>,
    #[cfg(feature = "materials")]
    surface_programs: crate::material::SurfacePrograms,
}
impl Programs {
    fn new(device: &wgpu::Device) -> Self {
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("screen effect"),
            entries: &entries,
        });
        #[cfg(feature = "materials")]
        let surface_layout = crate::material::surface_layout(device);
        let builtin = Self::compile(device, &layout, "", "fs_effect");
        Self {
            layout,
            #[cfg(feature = "materials")]
            surface_layout,
            builtin,
            custom: HashMap::new(),
            #[cfg(feature = "materials")]
            surface_programs: Default::default(),
        }
    }
    fn compile(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        extra: &str,
        entry: &str,
    ) -> wgpu::RenderPipeline {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("screen effect"),
            source: wgpu::ShaderSource::Wgsl(format!("{FULLSCREEN}\n{EFFECTS}\n{extra}").into()),
        });
        fullscreen_pipeline(
            device,
            "screen effect",
            &module,
            &[Some(layout)],
            entry,
            PostTarget::FORMAT,
            None,
        )
    }
}

struct Scratch {
    source: wgpu::Texture,
    uniform: wgpu::Buffer,
    bindings: wgpu::BindGroup,
}
impl Scratch {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, size: wgpu::Extent3d) -> Self {
        let source = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("screen effect input"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PostTarget::FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("screen effect settings"),
            size: size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("screen effect"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &source.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        Self {
            source,
            uniform,
            bindings,
        }
    }
}

/// The registry dispatches transitions and the ordered native stages through one frame graph.
#[derive(Default)]
pub(crate) struct PostPassRegistry {
    programs: Option<Programs>,
    registered: std::collections::BTreeMap<String, String>,
    surfaces: HashMap<(RenderPhase, bool), Scratch>,
    flash: FlashLimiter,
    #[cfg(feature = "materials")]
    materials: crate::material::PipelineUpdates,
}
impl PostPassRegistry {
    pub(crate) async fn restore(
        &mut self,
        device: &wgpu::Device,
        previous: &Self,
    ) -> Result<(), crate::RenderInitError> {
        for (name, source) in &previous.registered {
            self.register(device, name.clone(), source)
                .await
                .map_err(|e| crate::RenderInitError::RestoreShader(format!("{name}: {e}")))?;
        }
        Ok(())
    }

    pub(crate) fn inherit_flash_limit(&mut self, previous: &mut Self) {
        self.flash = std::mem::take(&mut previous.flash);
    }

    #[cfg(feature = "materials")]
    pub(crate) fn warm_materials(
        &mut self,
        gpu: &GpuContext,
        library: &crate::material::MaterialLibrary,
        active: Option<&crate::material::ExtractedSurfaces>,
    ) {
        let programs = self
            .programs
            .get_or_insert_with(|| Programs::new(&gpu.device));
        self.materials.update(
            gpu,
            &programs.layout,
            &programs.surface_layout,
            &mut programs.custom,
            &mut programs.surface_programs,
            library,
        );
        programs.surface_programs.finish_install(active);
    }

    #[cfg(feature = "materials")]
    pub(crate) fn surface_program(
        &self,
        id: &str,
        version: u64,
    ) -> Option<(&wgpu::BindGroupLayout, &CustomProgram)> {
        let p = self.programs.as_ref()?;
        Some((&p.surface_layout, p.surface_programs.get(id, version)?))
    }

    pub(crate) async fn register(
        &mut self,
        device: &wgpu::Device,
        name: String,
        shader: &str,
    ) -> Result<(), wgpu::Error> {
        let programs = self.programs.get_or_insert_with(|| Programs::new(device));
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = Programs::compile(device, &programs.layout, shader, "fs_custom");
        if let Some(e) = scope.pop().await {
            return Err(e);
        }
        self.registered.insert(name.clone(), shader.to_owned());
        programs.custom.insert(
            name,
            CustomProgram {
                pipeline,
                textures: None,
            },
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        gpu: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        phase: RenderPhase,
        input: &wgpu::Texture,
        output: &wgpu::TextureView,
        rect: [u32; 4],
        mut u: Uniform,
        custom: Option<&str>,
    ) -> u32 {
        if rect[2] == 0 || rect[3] == 0 {
            return 0;
        }
        let programs = self
            .programs
            .get_or_insert_with(|| Programs::new(&gpu.device));
        let (pipeline, textures) = match custom {
            Some(name) => match programs.custom.get(name) {
                Some(p) => (&p.pipeline, p.textures.as_ref()),
                None => return 0,
            },
            None => (&programs.builtin, None),
        };
        let scratch = self
            .surfaces
            .entry((phase, custom.is_some()))
            .or_insert_with(|| Scratch::new(&gpu.device, &programs.layout, input.size()));
        if scratch.source.size() != input.size() {
            *scratch = Scratch::new(&gpu.device, &programs.layout, input.size());
        }
        enc.copy_texture_to_texture(
            input.as_image_copy(),
            scratch.source.as_image_copy(),
            input.size(),
        );
        u.rect = rect.map(|n| n as f32);
        gpu.queue
            .write_buffer(&scratch.uniform, 0, bytemuck::bytes_of(&u));
        let groups = [&scratch.bindings, textures.unwrap_or(&scratch.bindings)];
        fullscreen_pass(
            enc,
            "post effect",
            output,
            wgpu::LoadOp::Load,
            pipeline,
            &groups[..if textures.is_some() { 2 } else { 1 }],
            Some(rect),
        );
        1
    }

    pub(crate) fn transition(
        &mut self,
        gpu: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        scene: &SceneTarget,
        #[cfg(feature = "mesh3d")] native: Option<&PostStack>,
        transition: Option<&ScreenTransition>,
        flash_enabled: bool,
    ) -> u32 {
        let Some(t) = transition else {
            self.flash.interrupt();
            return 0;
        };
        let strength = t.coverage();
        if t.kind != TransitionKind::Flash || strength <= 0. {
            self.flash.interrupt();
        }
        if strength <= 0. {
            return 0;
        }
        let (mode, block, custom) = match &t.kind {
            TransitionKind::Wipe => (1., 0., None),
            TransitionKind::Mosaic { block_px } => (2., (*block_px).clamp(1, 4096) as f32, None),
            TransitionKind::Custom(name) => (0., 0., Some(name.as_str())),
            TransitionKind::Flash
                if !self
                    .flash
                    .allow(t.id, strength, Instant::now(), flash_enabled) =>
            {
                return 0;
            }
            TransitionKind::Flash | TransitionKind::Fade => (0., 0., None),
        };
        let uniform = Uniform {
            color: t.color.to_array(),
            values: [mode, strength, block, 0.],
            ..Uniform::zeroed()
        };
        // Native frames preflight the post target. It holds the graded
        // image even when there is no sprite layer to composite.
        #[cfg(feature = "mesh3d")]
        if let Some(stack) = native
            && let Some(post) = stack.target()
        {
            return self.draw(
                gpu,
                enc,
                RenderPhase::Transition,
                post.texture(),
                post.view(),
                stack.frame().scissor,
                uniform,
                custom,
            );
        }
        let size = scene.size();
        self.draw(
            gpu,
            enc,
            RenderPhase::Transition,
            scene.color_texture(),
            scene.color_view(),
            [0, 0, size.x, size.y],
            uniform,
            custom,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn native(
        &mut self,
        gpu: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        phase: RenderPhase,
        post: &PostStack,
        effects: Option<&PostEffects>,
        output: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) -> u32 {
        let Some(target) = post.target() else {
            return 0;
        };
        let custom_draws = effects
            .and_then(|e| e.passes.get(&phase))
            .map_or(0, |pass| {
                let u = Uniform {
                    color: pass.color.to_array(),
                    values: pass.parameters,
                    ..Uniform::zeroed()
                };
                self.draw(
                    gpu,
                    enc,
                    phase,
                    target.texture(),
                    target.view(),
                    post.frame().scissor,
                    u,
                    Some(&pass.shader),
                )
            });
        let mut u = Uniform::zeroed();
        match phase {
            RenderPhase::PostLights => return custom_draws + post.encode_lights(enc),
            RenderPhase::PostBloom => return custom_draws + post.encode_bloom(enc),
            RenderPhase::PostFog => return custom_draws + post.encode_resolve(enc, output, format),
            RenderPhase::PostContactShadows => {
                let Some(e) = effects.filter(|e| e.has_contacts()) else {
                    return custom_draws;
                };
                u.color = e.contact_color.to_array();
                let mut count = 0;
                for (dst, c) in u
                    .ellipses
                    .iter_mut()
                    .zip(e.contacts.iter().filter(|c| valid_contact(c)))
                {
                    *dst = [c.center.x, c.center.y, c.radius.x, c.radius.y];
                    count += 1;
                }
                u.values = [3., 1., count as f32, 0.];
            }
            RenderPhase::PostDepthOfField => {
                let Some(f) = effects.and_then(PostEffects::focus) else {
                    return custom_draws;
                };
                u.values = [
                    4.,
                    f.center_y.clamp(0., 1.),
                    f.half_width.clamp(0., 1.),
                    f.max_radius_px.min(32.),
                ];
            }
            _ => return custom_draws,
        }
        custom_draws
            + self.draw(
                gpu,
                enc,
                phase,
                target.texture(),
                target.view(),
                post.frame().scissor,
                u,
                None,
            )
    }
}
