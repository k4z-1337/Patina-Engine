//! Surface shading on any wgpu device: the one path that the game's renderer and Studio's
//! viewport both paint a sprite frame through. A surface material's program reads the frame's
//! source texels (and, for indexed art, its palette) and writes shaded albedo into a page the
//! size of the source image, at the frame's own rectangle. The sprite is then drawn from the
//! page with its original coordinates.
use super::{MaterialDef, Parameter, Stage};
use crate::{SpriteRect, post_registry::CustomProgram};
use std::collections::BTreeMap;
use wgpu::util::DeviceExt;

/// Format of a shaded page, and of the source texels the program reads: gamma-space RGBA8, as
/// the game uploads sprite art.
pub const SURFACE_PAGE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The surface program's group 0: source texels (0), the frame's settings (1) and the palette
/// strip (2).
pub(crate) fn surface_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let texture = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sprite/tile surface"),
        entries: &[
            texture(0),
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
            texture(2),
        ],
    })
}

/// A surface material's parameters, resolved from its definition and an instance's overrides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SurfaceParams {
    lanes: [[u32; 4]; 2],
    blend: u8,
}
impl SurfaceParams {
    /// `def`'s parameters with `overrides` applied.
    ///
    /// # Errors
    /// `def` is not a surface material, or an override does not fit its uniforms.
    pub fn new(def: &MaterialDef, overrides: &BTreeMap<String, Parameter>) -> Result<Self, String> {
        if def.stage != Stage::Surface {
            return Err(format!("{} is not a surface material", def.id));
        }
        let lanes = def.parameters(overrides)?.map(|c| c.map(f32::to_bits));
        let blend = match def.blend {
            super::Blend::Replace => 0,
            super::Blend::Alpha => 1,
            super::Blend::Add => 2,
        };
        Ok(Self { lanes, blend })
    }
}

/// A compiled surface program for one device.
pub struct SurfaceProgram(pub(crate) CustomProgram);

/// Compiles, and paints with, surface materials on one device (see the module docs).
pub struct SurfaceShader {
    layout: wgpu::BindGroupLayout,
}
impl SurfaceShader {
    /// The shader for `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            layout: surface_layout(device),
        }
    }

    /// Compiles `def` with its WGSL hook `source` and its textures (`images`, in `def`'s
    /// order), validating the hook for `backend`. The returned future resolves once the device
    /// has validated the program.
    ///
    /// # Errors
    /// `def` is not a surface material, the hook does not validate, or a texture is invalid.
    pub fn compile(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        backend: wgpu::Backend,
        def: &MaterialDef,
        source: &str,
        images: &[engine_assets::ImageAsset],
    ) -> Result<impl Future<Output = Result<SurfaceProgram, String>> + use<>, String> {
        if def.stage != Stage::Surface {
            return Err(format!("{} is not a surface material", def.id));
        }
        let program =
            super::gpu::compile(device, queue, backend, &self.layout, def, source, images)?;
        Ok(async move { program.await.map(SurfaceProgram) })
    }

    /// An empty page for a `size` source image: frames are painted into it, and it is sampled
    /// like the source, or copied from.
    #[must_use]
    pub fn page(device: &wgpu::Device, size: glam::UVec2) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("material albedo atlas"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SURFACE_PAGE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Records the shading of frame `rect` of `source` into the same rectangle of `page`.
    /// `palette` is the palette strip of indexed art, read at `palette_row`; plain art passes
    /// its own `source` and `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        program: &SurfaceProgram,
        params: &SurfaceParams,
        rect: SpriteRect,
        palette_row: Option<u32>,
        [source, palette]: [&wgpu::TextureView; 2],
        page: &wgpu::TextureView,
    ) {
        paint(
            device,
            encoder,
            &self.layout,
            &program.0,
            params,
            rect,
            palette_row,
            [source, palette],
            page,
        );
    }
}

/// See [`SurfaceShader::paint`]; the game's renderer calls this with its registry's layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    layout: &wgpu::BindGroupLayout,
    program: &CustomProgram,
    params: &SurfaceParams,
    rect: SpriteRect,
    palette_row: Option<u32>,
    [source, palette]: [&wgpu::TextureView; 2],
    page: &wgpu::TextureView,
) {
    let mut uniform = [[0f32; 4]; 35];
    uniform[0] = params.lanes[1].map(f32::from_bits);
    uniform[1] = params.lanes[0].map(f32::from_bits);
    uniform[2] = [rect.x, rect.y, rect.width, rect.height].map(texel_coordinate);
    uniform[3] = [
        palette_row.map_or(-1., texel_coordinate),
        f32::from(params.blend),
        0.,
        0.,
    ];
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("surface frame settings"),
        contents: bytemuck::cast_slice(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("surface source"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(source),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(palette),
            },
        ],
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("shade sprite frame"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: page,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_viewport(
        texel_coordinate(rect.x),
        texel_coordinate(rect.y),
        texel_coordinate(rect.width),
        texel_coordinate(rect.height),
        0.,
        1.,
    );
    pass.set_scissor_rect(rect.x, rect.y, rect.width, rect.height);
    pass.set_pipeline(&program.pipeline);
    pass.set_bind_group(0, &group, &[]);
    if let Some(images) = &program.textures {
        pass.set_bind_group(1, images, &[]);
    }
    pass.draw(0..3, 0..1);
}

/// A texel coordinate as the GPU takes it. Texture sides are at most the device's
/// `max_texture_dimension_2d` (far below 2^24), and palette rows at most a strip's height, so
/// the `f32` is exact.
#[allow(
    clippy::cast_precision_loss,
    reason = "texel coordinates are below 2^24, where f32 is exact"
)]
fn texel_coordinate(v: u32) -> f32 {
    v as f32
}
