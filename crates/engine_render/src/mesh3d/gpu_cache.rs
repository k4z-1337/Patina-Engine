//! GPU geometry, material UBO, and sRGB/linear texture upload cache for 3D rendering
//! (`ADR-0010` §3.1 & §5.2).

#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use engine_assets::{AssetCacheScope, AssetEvent, AssetLoadState, AssetServer, Handle, ImageAsset};
use engine_core::{EventReader, Resources};
use engine_mesh::{
    Aabb3d, AlphaMode3d, IndexBuffer3d, MaterialUniform3d, MeshAsset, StandardMaterial3d, Vertex3d,
    linear_channel_to_srgb, srgb_channel_to_linear,
};

use crate::gpu::GpuContext;
use wgpu::util::DeviceExt;

// The fixed material binding fits the 16 KiB minimum requested by GpuContext.
const MATERIAL_UNIFORM_BYTES: u64 = 96;
const _: () = assert!(std::mem::size_of::<MaterialUniform3d>() == 96);

/// One uploaded GPU submesh range with `base_vertex` pre-baked to `0` so every WebGL2
/// `gl.drawElementsInstanced` call executes with `base_vertex == 0` and `first_instance == 0`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuSubMesh3d {
    pub first_index: u32,
    pub index_count: u32,
    pub material_slot: usize,
    pub local_aabb: Aabb3d,
}

/// Uploaded GPU vertex + index buffers for a validated [`MeshAsset`].
#[derive(Debug)]
pub(crate) struct GpuMesh3d {
    revision: u64,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub index_format: wgpu::IndexFormat,
    pub submeshes: Vec<GpuSubMesh3d>,
}

#[derive(Debug)]
struct GpuTex3d {
    revision: u64,
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Uploaded GPU material bind group (`@group(1)`) and rasterizer flags.
#[derive(Debug)]
pub(crate) struct GpuMaterial3d {
    pub uniform_buffer: wgpu::Buffer,
    pub uniform: MaterialUniform3d,
    pub tex_ids: [Option<u64>; 5],
    pub bind_group: wgpu::BindGroup,
    pub alpha_mode: AlphaMode3d,
    pub double_sided: bool,
}

/// Manages lazy GPU uploads and invalidation for [`MeshAsset`], [`StandardMaterial3d`], and 3D
/// `Rgba8UnormSrgb` / linear `Rgba8Unorm` textures.
pub struct Mesh3dGpuCache {
    scope: AssetCacheScope,
    material_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white_srgb: GpuTex3d,
    white_linear: GpuTex3d,
    flat_normal: GpuTex3d,
    default_material: GpuMaterial3d,
    meshes: HashMap<u64, GpuMesh3d>,
    rejected_meshes: HashMap<u64, u64>,
    materials: HashMap<u64, GpuMaterial3d>,
    srgb_textures: HashMap<u64, GpuTex3d>,
    linear_textures: HashMap<u64, GpuTex3d>,
    rejected_images: HashMap<u64, u64>,
    mesh_reader: EventReader<AssetEvent<MeshAsset>>,
    material_reader: EventReader<AssetEvent<StandardMaterial3d>>,
}

impl std::fmt::Debug for Mesh3dGpuCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mesh3dGpuCache")
            .field("meshes", &self.meshes.len())
            .field("materials", &self.materials.len())
            .field("srgb_textures", &self.srgb_textures.len())
            .field("linear_textures", &self.linear_textures.len())
            .finish_non_exhaustive()
    }
}

impl Mesh3dGpuCache {
    /// Creates the `@group(1)` bind-group layout, trilinear repeat sampler, 1×1 fallback textures,
    /// and default white PBR material.
    pub fn new(gpu: &GpuContext) -> Self {
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let material_layout =
            gpu.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("mesh3d_material_bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: std::num::NonZeroU64::new(MATERIAL_UNIFORM_BYTES),
                            },
                            count: None,
                        },
                        tex_entry(1),
                        tex_entry(2),
                        tex_entry(3),
                        tex_entry(4),
                        tex_entry(5),
                        wgpu::BindGroupLayoutEntry {
                            binding: 6,
                            visibility: wgpu::ShaderStages::FRAGMENT,
                            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                            count: None,
                        },
                    ],
                });

        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mesh3d_trilinear_repeat_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let white_srgb = upload_1x1_texture(
            gpu,
            "mesh3d_fallback_white_srgb",
            [255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let white_linear = upload_1x1_texture(
            gpu,
            "mesh3d_fallback_white_linear",
            [255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let flat_normal = upload_1x1_texture(
            gpu,
            "mesh3d_fallback_flat_normal",
            [128, 128, 255, 255],
            wgpu::TextureFormat::Rgba8Unorm,
        );

        let default_mat_asset = StandardMaterial3d::default();
        let default_material = build_gpu_material(
            gpu,
            &material_layout,
            &sampler,
            &default_mat_asset,
            [
                &white_srgb.view,
                &white_linear.view,
                &flat_normal.view,
                &white_linear.view,
                &white_srgb.view,
            ],
            [None; 5],
        );

        Self {
            scope: AssetCacheScope::default(),
            material_layout,
            sampler,
            white_srgb,
            white_linear,
            flat_normal,
            default_material,
            meshes: HashMap::new(),
            rejected_meshes: HashMap::new(),
            materials: HashMap::new(),
            srgb_textures: HashMap::new(),
            linear_textures: HashMap::new(),
            rejected_images: HashMap::new(),
            mesh_reader: EventReader::default(),
            material_reader: EventReader::default(),
        }
    }

    pub(crate) fn material_layout(&self) -> &wgpu::BindGroupLayout {
        &self.material_layout
    }

    /// Bind once before preparing a frame. Only the device resources and
    /// built-in fallbacks are independent of the server's ID namespace.
    pub(super) fn bind_server(&mut self, assets: &AssetServer) {
        if self.scope.bind(assets) {
            self.meshes.clear();
            self.materials.clear();
            self.srgb_textures.clear();
            self.linear_textures.clear();
            self.rejected_meshes.clear();
            self.rejected_images.clear();
            self.mesh_reader = EventReader::default();
            self.material_reader = EventReader::default();
        }
    }

    /// Consumes [`MeshAsset`] and [`StandardMaterial3d`] asset lifecycle events.
    pub fn handle_events(&mut self, res: &Resources) {
        if let Some(events) = res.events::<AssetEvent<MeshAsset>>() {
            for event in self.mesh_reader.read(events) {
                match event {
                    AssetEvent::Loaded(h) | AssetEvent::Modified(h) => {
                        let raw = h.id().raw();
                        self.meshes.remove(&raw);
                        self.rejected_meshes.remove(&raw);
                    }
                    AssetEvent::Unloaded(id) => {
                        let raw = id.raw();
                        self.meshes.remove(&raw);
                        self.rejected_meshes.remove(&raw);
                    }
                    AssetEvent::Failed { .. } => {}
                }
            }
        }
        if let Some(events) = res.events::<AssetEvent<StandardMaterial3d>>() {
            for event in self.material_reader.read(events) {
                match event {
                    AssetEvent::Loaded(h) | AssetEvent::Modified(h) => {
                        self.materials.remove(&h.id().raw());
                    }
                    AssetEvent::Unloaded(id) => {
                        self.materials.remove(&id.raw());
                    }
                    AssetEvent::Failed { .. } => {}
                }
            }
        }
    }

    /// Evicts a cached [`MeshAsset`] by raw id.
    pub fn invalidate_mesh(&mut self, mesh_id: u64) {
        self.meshes.remove(&mesh_id);
        self.rejected_meshes.remove(&mesh_id);
    }

    /// Evicts a cached [`ImageAsset`] (both sRGB and linear views) and any material bind groups
    /// referencing it.
    pub fn invalidate_image(&mut self, image_id: u64) {
        self.srgb_textures.remove(&image_id);
        self.linear_textures.remove(&image_id);
        self.rejected_images.remove(&image_id);
        self.materials
            .retain(|_, mat| !mat.tex_ids.contains(&Some(image_id)));
    }

    pub(crate) fn ensure_mesh(
        &mut self,
        gpu: &GpuContext,
        handle: &Handle<MeshAsset>,
        assets: &AssetServer,
    ) -> Option<&GpuMesh3d> {
        let id = handle.id().raw();
        let (Some(asset), Some(revision)) = (assets.get(handle), assets.revision(handle)) else {
            self.invalidate_mesh(id);
            return None;
        };
        // A foreign handle may have the same raw ID as a live upload.
        // Leave the live entry intact for other draws in this frame.
        if !assets.owns_handle(handle) {
            return None;
        }
        if self
            .meshes
            .get(&id)
            .is_some_and(|mesh| mesh.revision == revision)
        {
            return self.meshes.get(&id);
        }
        if self.rejected_meshes.get(&id) == Some(&revision) {
            return None;
        }
        self.invalidate_mesh(id);
        let Some(uploaded) = upload_mesh(gpu, asset, revision) else {
            log::warn!(
                "engine_render::mesh3d: rejecting mesh {id} with invalid geometry or out-of-limit buffers"
            );
            self.rejected_meshes.insert(id, revision);
            return None;
        };
        self.meshes.insert(id, uploaded);
        self.meshes.get(&id)
    }

    pub(crate) fn get_mesh(&self, id: u64) -> Option<&GpuMesh3d> {
        self.meshes.get(&id)
    }

    pub(crate) fn lookup_material_id(&self, handle: &Handle<StandardMaterial3d>) -> Option<u64> {
        let id = handle.id().raw();
        self.materials.contains_key(&id).then_some(id)
    }

    pub(crate) fn ensure_material(
        &mut self,
        gpu: &GpuContext,
        handle: &Handle<StandardMaterial3d>,
        assets: &AssetServer,
    ) -> Option<u64> {
        self.resolve_material(gpu, handle, assets, false)
    }

    /// The authored pass may use built-ins only for intentionally absent slots.
    /// A referenced image which is pending, failed or rejected aborts the draw.
    pub(super) fn ensure_complete_material(
        &mut self,
        gpu: &GpuContext,
        handle: &Handle<StandardMaterial3d>,
        assets: &AssetServer,
    ) -> Option<u64> {
        self.resolve_material(gpu, handle, assets, true)
    }

    fn resolve_material(
        &mut self,
        gpu: &GpuContext,
        handle: &Handle<StandardMaterial3d>,
        assets: &AssetServer,
        complete: bool,
    ) -> Option<u64> {
        let id = handle.id().raw();
        let Some(asset) = assets.get(handle) else {
            self.materials.remove(&id);
            return None;
        };
        if !assets.owns_handle(handle) {
            return None;
        }
        if complete && assets.state(handle) != AssetLoadState::Loaded {
            self.materials.remove(&id);
            return None;
        }
        let tex_handles = [
            asset.base_color_texture.as_ref(),
            asset.metallic_roughness_texture.as_ref(),
            asset.normal_texture.as_ref(),
            asset.occlusion_texture.as_ref(),
            asset.emissive_texture.as_ref(),
        ];
        let is_srgb = [true, false, false, false, true];
        let mut resolved_ids = [None; 5];
        for (slot, texture) in tex_handles.into_iter().enumerate() {
            let Some(th) = texture else { continue };
            if self.ensure_texture(gpu, th, assets, is_srgb[slot], complete) {
                resolved_ids[slot] = Some(th.id().raw());
            } else if complete {
                self.materials.remove(&id);
                return None;
            }
        }

        let mut uniform = asset.to_uniform();
        // Mask out texture presence flags for any texture handle still loading or rejected so the
        // shader never interprets a 1x1 fallback normal map as a bound tangent-space normal map.
        let slot_bits = [
            engine_mesh::MAT_TEX_BASE_COLOR,
            engine_mesh::MAT_TEX_METALLIC_ROUGHNESS,
            engine_mesh::MAT_TEX_NORMAL,
            engine_mesh::MAT_TEX_OCCLUSION,
            engine_mesh::MAT_TEX_EMISSIVE,
        ];
        for slot in 0..5 {
            if resolved_ids[slot].is_none() {
                uniform.flags[0] &= !slot_bits[slot];
            }
        }

        if let Some(existing) = self.materials.get_mut(&id) {
            if existing.tex_ids == resolved_ids {
                if existing.uniform != uniform {
                    gpu.queue.write_buffer(
                        &existing.uniform_buffer,
                        0,
                        bytemuck::bytes_of(&uniform),
                    );
                    existing.uniform = uniform;
                }
                existing.alpha_mode = asset.alpha_mode;
                existing.double_sided = asset.double_sided;
                return Some(id);
            }
            self.materials.remove(&id);
        }

        let view_for = |slot: usize, tex_id: Option<u64>| -> &wgpu::TextureView {
            match (slot, tex_id) {
                (0 | 4, Some(tid)) => self
                    .srgb_textures
                    .get(&tid)
                    .map_or(&self.white_srgb.view, |t| &t.view),
                (1 | 3, Some(tid)) => self
                    .linear_textures
                    .get(&tid)
                    .map_or(&self.white_linear.view, |t| &t.view),
                (2, Some(tid)) => self
                    .linear_textures
                    .get(&tid)
                    .map_or(&self.flat_normal.view, |t| &t.view),
                (0 | 4, None) => &self.white_srgb.view,
                (2, None) => &self.flat_normal.view,
                _ => &self.white_linear.view,
            }
        };

        let views = [
            view_for(0, resolved_ids[0]),
            view_for(1, resolved_ids[1]),
            view_for(2, resolved_ids[2]),
            view_for(3, resolved_ids[3]),
            view_for(4, resolved_ids[4]),
        ];
        let mut gpu_mat = build_gpu_material(
            gpu,
            &self.material_layout,
            &self.sampler,
            asset,
            views,
            resolved_ids,
        );
        if gpu_mat.uniform != uniform {
            gpu.queue
                .write_buffer(&gpu_mat.uniform_buffer, 0, bytemuck::bytes_of(&uniform));
            gpu_mat.uniform = uniform;
        }
        self.materials.insert(id, gpu_mat);
        Some(id)
    }

    pub(crate) fn get_material(&self, id: Option<u64>) -> &GpuMaterial3d {
        id.and_then(|k| self.materials.get(&k))
            .unwrap_or(&self.default_material)
    }

    fn ensure_texture(
        &mut self,
        gpu: &GpuContext,
        handle: &Handle<ImageAsset>,
        assets: &AssetServer,
        srgb: bool,
        complete: bool,
    ) -> bool {
        let id = handle.id().raw();
        let Some((asset, revision)) = image_source(assets, handle, complete) else {
            return false;
        };
        // Event delivery can lag the first read after a mutation. Discard both
        // colour spaces and dependent bind groups before publishing a new view.
        if self
            .srgb_textures
            .get(&id)
            .or_else(|| self.linear_textures.get(&id))
            .is_some_and(|tex| tex.revision != revision)
        {
            self.invalidate_image(id);
        }
        let map = if srgb {
            &self.srgb_textures
        } else {
            &self.linear_textures
        };
        if map.contains_key(&id) {
            return true;
        }
        if self.rejected_images.get(&id) == Some(&revision) {
            return false;
        }
        let format = if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let Some(uploaded) = upload_mipmapped_texture(gpu, asset, format, srgb, revision) else {
            self.rejected_images.insert(id, revision);
            return false;
        };
        self.rejected_images.remove(&id);
        if srgb {
            self.srgb_textures.insert(id, uploaded);
        } else {
            self.linear_textures.insert(id, uploaded);
        }
        true
    }
}

fn image_source<'a>(
    assets: &'a AssetServer,
    handle: &Handle<ImageAsset>,
    complete: bool,
) -> Option<(&'a ImageAsset, u64)> {
    if !assets.owns_handle(handle) {
        return None;
    }
    let asset = assets.get(handle)?;
    if complete && (assets.state(handle) != AssetLoadState::Loaded || !valid_rgba(asset)) {
        return None;
    }
    Some((asset, assets.revision(handle)?))
}

fn reserved<T>(count: u64) -> Option<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(usize::try_from(count).ok()?).ok()?;
    Some(data)
}

fn buffer_fits(count: u64, stride: u64, limit: u64) -> Option<()> {
    let padded = count
        .checked_mul(stride)?
        .checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)?;
    (padded != 0 && padded <= limit).then_some(())
}

fn baked_index(raw: u32, base: i32, vertex_count: u32) -> Option<u32> {
    let index = u32::try_from(i64::from(raw) + i64::from(base)).ok()?;
    (index < vertex_count).then_some(index)
}

struct MeshUpload<'a> {
    indices: Cow<'a, IndexBuffer3d>,
    submeshes: Vec<GpuSubMesh3d>,
}

// Validate ranges before calling MeshAsset::validate, which iterates u32 ranges.
// A bake can repeat input ranges and promote a compact source to 32-bit indices.
fn prepare_mesh<'a>(asset: &'a MeshAsset, limits: &wgpu::Limits) -> Option<MeshUpload<'a>> {
    let vertices = u32::try_from(asset.vertices.len()).ok()?;
    let index_count = u32::try_from(asset.indices.len()).ok()?;
    let valid_bounds =
        |b: Aabb3d| b.is_valid() && b.center().is_finite() && b.half_extents().is_finite();
    if !valid_bounds(asset.aabb)
        || !asset.bounding_sphere.center.is_finite()
        || !asset.bounding_sphere.radius.is_finite()
        || asset.bounding_sphere.radius < 0.0
        || Vertex3d::STRIDE > u64::from(limits.max_vertex_buffer_array_stride)
    {
        return None;
    }
    buffer_fits(
        u64::from(vertices),
        Vertex3d::STRIDE,
        limits.max_buffer_size,
    )?;
    // Publicly constructed U16 buffers may bypass from_u32_auto. Widen
    // WebGL2's primitive-restart index if it names an actual vertex.
    let restart = vertices > u32::from(u16::MAX)
        && matches!(&asset.indices, IndexBuffer3d::U16(data) if data.contains(&u16::MAX));
    let bake = restart || asset.submeshes.iter().any(|sm| sm.base_vertex != 0);
    let mut total = 0u32;
    for sm in &asset.submeshes {
        if sm.index_count == 0
            || !valid_bounds(sm.aabb)
            || sm.first_index.checked_add(sm.index_count)? > index_count
        {
            return None;
        }
        if bake {
            total = total.checked_add(sm.index_count)?;
        }
    }
    if bake {
        // The smallest possible result must fit before traversing repeated ranges.
        buffer_fits(u64::from(total), 2, limits.max_buffer_size)?;
    } else {
        let stride = if asset.indices.is_u16() { 2 } else { 4 };
        buffer_fits(u64::from(index_count), stride, limits.max_buffer_size)?;
    }
    if let Err(err) = asset.validate() {
        log::warn!("engine_render::mesh3d: invalid mesh: {err}");
        return None;
    }
    let mut submeshes = reserved(u64::try_from(asset.submeshes.len()).ok()?)?;
    let mut cursor = 0u32;
    for sm in &asset.submeshes {
        submeshes.push(GpuSubMesh3d {
            first_index: if bake { cursor } else { sm.first_index },
            index_count: sm.index_count,
            material_slot: sm.material_slot,
            local_aabb: sm.aabb,
        });
        if bake {
            cursor = cursor.checked_add(sm.index_count)?;
        }
    }
    let indices = if bake {
        let resolved = || {
            asset.submeshes.iter().flat_map(move |sm| {
                (0..sm.index_count).map(move |offset| {
                    let i = usize::try_from(sm.first_index.checked_add(offset)?).ok()?;
                    baked_index(asset.indices.get_u32(i)?, sm.base_vertex, vertices)
                })
            })
        };
        let max = resolved().try_fold(0u32, |max, v| Some(max.max(v?)))?;
        // WebGL2 reserves u16::MAX for primitive restart.
        if max < u32::from(u16::MAX) {
            let mut data = reserved(u64::from(total))?;
            for index in resolved() {
                data.push(u16::try_from(index?).ok()?);
            }
            Cow::Owned(IndexBuffer3d::U16(data))
        } else {
            buffer_fits(u64::from(total), 4, limits.max_buffer_size)?;
            let mut data = reserved(u64::from(total))?;
            for index in resolved() {
                data.push(index?);
            }
            Cow::Owned(IndexBuffer3d::U32(data))
        }
    } else {
        Cow::Borrowed(&asset.indices)
    };
    Some(MeshUpload { indices, submeshes })
}

fn upload_mesh(gpu: &GpuContext, asset: &MeshAsset, revision: u64) -> Option<GpuMesh3d> {
    let upload = prepare_mesh(asset, &gpu.device.limits())?;
    let index_format = if upload.indices.is_u16() {
        wgpu::IndexFormat::Uint16
    } else {
        wgpu::IndexFormat::Uint32
    };
    // DeviceExt pads to COPY_BUFFER_ALIGNMENT, accounted for above.
    let vertex_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh3d_vertex_buf"),
            contents: bytemuck::cast_slice(&asset.vertices),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
    let index_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh3d_index_buf"),
            contents: upload.indices.raw_bytes(),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        });
    Some(GpuMesh3d {
        revision,
        vertex_buffer,
        index_buffer,
        index_format,
        submeshes: upload.submeshes,
    })
}

fn upload_1x1_texture(
    gpu: &GpuContext,
    label: &str,
    rgba: [u8; 4],
    format: wgpu::TextureFormat,
) -> GpuTex3d {
    let extent = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        extent,
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTex3d {
        revision: 0,
        _texture: texture,
        view,
    }
}

/// One level in a CPU-generated RGBA8 mipmap chain (`ADR-0010` §5.2 `M3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuMipLevel {
    /// Mip level width in texels (`>= 1`).
    pub width: u32,
    /// Mip level height in texels (`>= 1`).
    pub height: u32,
    /// Tightly packed `width * height * 4` RGBA8 bytes (sRGB-encoded when `srgb == true`, linear
    /// otherwise).
    pub rgba8: Vec<u8>,
}

fn rgba_bytes(width: u32, height: u32) -> Option<u64> {
    if width == 0 || height == 0 {
        return None;
    }
    u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(4)
}

fn valid_rgba(asset: &ImageAsset) -> bool {
    rgba_bytes(asset.width, asset.height)
        .is_some_and(|bytes| u64::try_from(asset.rgba8.len()) == Ok(bytes))
}

// Queue writes accept tightly packed rows. Bound even an internally padded
// staging slice by the active device's buffer limit, splitting by complete rows.
fn upload_rows(width: u32, height: u32, limits: &wgpu::Limits) -> Option<(u32, u32)> {
    if width == 0 || height == 0 || width.max(height) > limits.max_texture_dimension_2d {
        return None;
    }
    let row = width.checked_mul(4)?;
    let padded =
        u64::from(row).checked_next_multiple_of(u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))?;
    let rows = (limits.max_buffer_size / padded).min(u64::from(height));
    (rows > 0).then_some((row, u32::try_from(rows).ok()?))
}

/// Builds a full `1 + max(width, height).ilog2()` CPU box-filter mipmap chain down to `1×1`:
/// - `srgb == true` (`Rgba8UnormSrgb` base-colour and emissive textures): converts each RGB tap
///   sRGB -> linear before averaging, then re-encodes linear -> sRGB (`alpha` stays linear).
/// - `srgb == false` (`Rgba8Unorm` metallic-roughness, normal, and occlusion maps): averages all
///   four channels directly in linear space.
/// - Handles both power-of-two (`2×2` exact taps) and non-power-of-two / odd dimensions without
///   dropping trailing edge texels (`WebGL2`-safe, zero compute/render-to-mip dependency).
pub fn build_cpu_mipmap_chain(asset: &ImageAsset, srgb: bool) -> Option<Vec<CpuMipLevel>> {
    if !valid_rgba(asset) {
        return None;
    }
    let mip_level_count = 1 + asset.width.max(asset.height).ilog2();
    let mut chain = reserved(u64::from(mip_level_count))?;
    let mut base = reserved(u64::try_from(asset.rgba8.len()).ok()?)?;
    base.extend_from_slice(&asset.rgba8);
    chain.push(CpuMipLevel {
        width: asset.width,
        height: asset.height,
        rgba8: base,
    });

    for _ in 1..mip_level_count {
        let prev = chain.last()?;
        let next_w = (prev.width / 2).max(1);
        let next_h = (prev.height / 2).max(1);
        let next_bytes =
            downsample_box_rgba8(&prev.rgba8, prev.width, prev.height, next_w, next_h, srgb)?;
        chain.push(CpuMipLevel {
            width: next_w,
            height: next_h,
            rgba8: next_bytes,
        });
    }
    Some(chain)
}

fn upload_mipmapped_texture(
    gpu: &GpuContext,
    asset: &ImageAsset,
    format: wgpu::TextureFormat,
    srgb: bool,
    revision: u64,
) -> Option<GpuTex3d> {
    let limits = gpu.device.limits();
    if upload_rows(asset.width, asset.height, &limits).is_none() {
        log::warn!(
            "engine_render::mesh3d: texture {}x{} exceeds device limits or has an invalid row size",
            asset.width,
            asset.height
        );
        return None;
    }
    let Some(chain) = build_cpu_mipmap_chain(asset, srgb) else {
        log::warn!(
            "engine_render::mesh3d: invalid RGBA8 byte length {} for {}x{} texture",
            asset.rgba8.len(),
            asset.width,
            asset.height
        );
        return None;
    };

    let mip_level_count = u32::try_from(chain.len()).ok()?;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(if srgb {
            "mesh3d_tex_srgb"
        } else {
            "mesh3d_tex_linear"
        }),
        size: wgpu::Extent3d {
            width: asset.width,
            height: asset.height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    for (mip_level, level) in (0..mip_level_count).zip(&chain) {
        // Each level is smaller than the checked base level and tightly packed.
        let (bytes_per_row, rows) = upload_rows(level.width, level.height, &limits)?;
        let chunk = usize::try_from(u64::from(bytes_per_row).checked_mul(u64::from(rows))?).ok()?;
        let mut y = 0;
        for pixels in level.rgba8.chunks(chunk) {
            let height = rows.min(level.height.checked_sub(y)?);
            gpu.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture,
                    mip_level,
                    origin: wgpu::Origin3d { x: 0, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width: level.width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            y = y.checked_add(height)?;
        }
    }

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Some(GpuTex3d {
        revision,
        _texture: texture,
        view,
    })
}

struct SrgbMipLuts {
    srgb_to_lin: [f32; 256],
    lin_to_srgb: [u8; 16_385],
}

fn srgb_mip_luts() -> &'static SrgbMipLuts {
    static LUTS: OnceLock<SrgbMipLuts> = OnceLock::new();
    LUTS.get_or_init(|| {
        let mut srgb_to_lin = [0.0f32; 256];
        for (b, slot) in (0u8..=u8::MAX).zip(&mut srgb_to_lin) {
            *slot = srgb_channel_to_linear(f32::from(b) / 255.0);
        }
        let mut lin_to_srgb = [0u8; 16_385];
        for (i, slot) in (0u16..).zip(&mut lin_to_srgb) {
            let lin = f32::from(i) / 16_384.0;
            // An IEC transfer result rounded and explicitly clamped to a byte.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let rounded = (linear_channel_to_srgb(lin) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            *slot = rounded;
        }
        SrgbMipLuts {
            srgb_to_lin,
            lin_to_srgb,
        }
    })
}

#[inline]
fn encode_linear_to_srgb_u8(luts: &SrgbMipLuts, lin: f32) -> u8 {
    // Finite non-negative input clamped before rounding gives 0..=16_384.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = (lin.clamp(0.0, 1.0) * 16_384.0 + 0.5) as u16;
    luts.lin_to_srgb[usize::from(idx)]
}

fn downsample_box_rgba8(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    srgb: bool,
) -> Option<Vec<u8>> {
    if u64::try_from(src.len()).ok()? != rgba_bytes(src_w, src_h)?
        || dst_w != (src_w / 2).max(1)
        || dst_h != (src_h / 2).max(1)
    {
        return None;
    }
    let size = rgba_bytes(dst_w, dst_h)?;
    let mut dst = reserved(size)?;
    dst.resize(usize::try_from(size).ok()?, 0u8);

    // Exact 2x2 path. Byte sizes above prove that every row start and
    // pixel offset within these rows is addressable as an in-memory index.
    if src_w.is_multiple_of(2) && src_h.is_multiple_of(2) {
        let src_row_bytes = usize::try_from(src_w).ok()?.checked_mul(4)?;
        let dst_row_bytes = src_row_bytes / 2;
        let rows = usize::try_from(dst_h).ok()?;
        let columns = usize::try_from(dst_w).ok()?;
        if srgb {
            let luts = srgb_mip_luts();
            let s2l = &luts.srgb_to_lin;
            for dy in 0..rows {
                let r0 = &src[(dy * 2) * src_row_bytes..(dy * 2 + 1) * src_row_bytes];
                let r1 = &src[(dy * 2 + 1) * src_row_bytes..(dy * 2 + 2) * src_row_bytes];
                let out_row = &mut dst[dy * dst_row_bytes..(dy + 1) * dst_row_bytes];
                for dx in 0..columns {
                    let s_off = dx * 8;
                    let d_off = dx * 4;
                    let p00 = &r0[s_off..s_off + 4];
                    let p10 = &r0[s_off + 4..s_off + 8];
                    let p01 = &r1[s_off..s_off + 4];
                    let p11 = &r1[s_off + 4..s_off + 8];

                    let a00 = u16::from(p00[3]);
                    let a10 = u16::from(p10[3]);
                    let a01 = u16::from(p01[3]);
                    let a11 = u16::from(p11[3]);
                    let sum_a = a00 + a10 + a01 + a11;

                    let (lr, lg, lb) = if sum_a == 1020 {
                        (
                            0.25 * (s2l[usize::from(p00[0])]
                                + s2l[usize::from(p10[0])]
                                + s2l[usize::from(p01[0])]
                                + s2l[usize::from(p11[0])]),
                            0.25 * (s2l[usize::from(p00[1])]
                                + s2l[usize::from(p10[1])]
                                + s2l[usize::from(p01[1])]
                                + s2l[usize::from(p11[1])]),
                            0.25 * (s2l[usize::from(p00[2])]
                                + s2l[usize::from(p10[2])]
                                + s2l[usize::from(p01[2])]
                                + s2l[usize::from(p11[2])]),
                        )
                    } else if sum_a > 0 {
                        let w00 = f32::from(a00);
                        let w10 = f32::from(a10);
                        let w01 = f32::from(a01);
                        let w11 = f32::from(a11);
                        let inv_a = 1.0 / f32::from(sum_a);
                        (
                            (s2l[usize::from(p00[0])] * w00
                                + s2l[usize::from(p10[0])] * w10
                                + s2l[usize::from(p01[0])] * w01
                                + s2l[usize::from(p11[0])] * w11)
                                * inv_a,
                            (s2l[usize::from(p00[1])] * w00
                                + s2l[usize::from(p10[1])] * w10
                                + s2l[usize::from(p01[1])] * w01
                                + s2l[usize::from(p11[1])] * w11)
                                * inv_a,
                            (s2l[usize::from(p00[2])] * w00
                                + s2l[usize::from(p10[2])] * w10
                                + s2l[usize::from(p01[2])] * w01
                                + s2l[usize::from(p11[2])] * w11)
                                * inv_a,
                        )
                    } else {
                        (
                            0.25 * (s2l[usize::from(p00[0])]
                                + s2l[usize::from(p10[0])]
                                + s2l[usize::from(p01[0])]
                                + s2l[usize::from(p11[0])]),
                            0.25 * (s2l[usize::from(p00[1])]
                                + s2l[usize::from(p10[1])]
                                + s2l[usize::from(p01[1])]
                                + s2l[usize::from(p11[1])]),
                            0.25 * (s2l[usize::from(p00[2])]
                                + s2l[usize::from(p10[2])]
                                + s2l[usize::from(p01[2])]
                                + s2l[usize::from(p11[2])]),
                        )
                    };
                    out_row[d_off] = encode_linear_to_srgb_u8(luts, lr);
                    out_row[d_off + 1] = encode_linear_to_srgb_u8(luts, lg);
                    out_row[d_off + 2] = encode_linear_to_srgb_u8(luts, lb);
                    out_row[d_off + 3] = u8::try_from((sum_a + 2) / 4).ok()?;
                }
            }
        } else {
            for dy in 0..rows {
                let r0 = &src[(dy * 2) * src_row_bytes..(dy * 2 + 1) * src_row_bytes];
                let r1 = &src[(dy * 2 + 1) * src_row_bytes..(dy * 2 + 2) * src_row_bytes];
                let out_row = &mut dst[dy * dst_row_bytes..(dy + 1) * dst_row_bytes];
                for dx in 0..columns {
                    let s_off = dx * 8;
                    let d_off = dx * 4;
                    for c in 0..4 {
                        let sum = u32::from(r0[s_off + c])
                            + u32::from(r0[s_off + 4 + c])
                            + u32::from(r1[s_off + c])
                            + u32::from(r1[s_off + 4 + c]);
                        out_row[d_off + c] = u8::try_from((sum + 2) / 4).ok()?;
                    }
                }
            }
        }
        return Some(dst);
    }

    // General NPOT / odd-dimension fallback (also LUT-accelerated + alpha-weighted for `srgb`).
    let luts_opt = srgb.then(srgb_mip_luts);
    let src_width = usize::try_from(src_w).ok()?;
    // A mip halves each non-unit axis. Every interval has 1..=3 taps,
    // so each pixel averages at most 9 bytes per channel (9 * 255 fits u16).
    let taps = |d: u32, source: u32, dest: u32| {
        let edge =
            |p: u32| usize::try_from(u64::from(p) * u64::from(source) / u64::from(dest)).ok();
        Some(edge(d)?..edge(d.checked_add(1)?)?)
    };
    let mut pixels = dst.as_chunks_mut::<4>().0.iter_mut();
    for dy in 0..dst_h {
        let y = taps(dy, src_h, dst_h)?;
        for dx in 0..dst_w {
            let x = taps(dx, src_w, dst_w)?;
            let pixel = pixels.next()?;
            if let Some(luts) = luts_opt {
                let s2l = &luts.srgb_to_lin;
                let mut weighted_rgb = [0.0f32; 3];
                let mut unweighted_rgb = [0.0f32; 3];
                let mut sum_a = 0u16;
                let mut count = 0u16;
                for ty in y.clone() {
                    for tx in x.clone() {
                        let idx = (ty * src_width + tx) * 4;
                        let lr = s2l[usize::from(src[idx])];
                        let lg = s2l[usize::from(src[idx + 1])];
                        let lb = s2l[usize::from(src[idx + 2])];
                        let alpha = u16::from(src[idx + 3]);
                        let w = f32::from(alpha);
                        weighted_rgb[0] += lr * w;
                        weighted_rgb[1] += lg * w;
                        weighted_rgb[2] += lb * w;
                        unweighted_rgb[0] += lr;
                        unweighted_rgb[1] += lg;
                        unweighted_rgb[2] += lb;
                        sum_a += alpha;
                        count += 1;
                    }
                }
                let denom_count = count.max(1);
                let (avg_r, avg_g, avg_b) = if sum_a > 0 {
                    let inv_a = 1.0 / f32::from(sum_a);
                    (
                        weighted_rgb[0] * inv_a,
                        weighted_rgb[1] * inv_a,
                        weighted_rgb[2] * inv_a,
                    )
                } else {
                    let inv_c = 1.0 / f32::from(denom_count);
                    (
                        unweighted_rgb[0] * inv_c,
                        unweighted_rgb[1] * inv_c,
                        unweighted_rgb[2] * inv_c,
                    )
                };
                pixel[0] = encode_linear_to_srgb_u8(luts, avg_r);
                pixel[1] = encode_linear_to_srgb_u8(luts, avg_g);
                pixel[2] = encode_linear_to_srgb_u8(luts, avg_b);
                pixel[3] = u8::try_from((sum_a + denom_count / 2) / denom_count).ok()?;
            } else {
                let mut sum_rgba = [0u16; 4];
                let mut count = 0u16;
                for ty in y.clone() {
                    for tx in x.clone() {
                        let idx = (ty * src_width + tx) * 4;
                        sum_rgba[0] += u16::from(src[idx]);
                        sum_rgba[1] += u16::from(src[idx + 1]);
                        sum_rgba[2] += u16::from(src[idx + 2]);
                        sum_rgba[3] += u16::from(src[idx + 3]);
                        count += 1;
                    }
                }
                let denom = count.max(1);
                for c in 0..4 {
                    pixel[c] = u8::try_from((sum_rgba[c] + denom / 2) / denom).ok()?;
                }
            }
        }
    }
    Some(dst)
}

fn build_gpu_material(
    gpu: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    material: &StandardMaterial3d,
    views: [&wgpu::TextureView; 5],
    tex_ids: [Option<u64>; 5],
) -> GpuMaterial3d {
    let uniform = material.to_uniform();
    let uniform_buffer = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mesh3d_material_ubo"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
    let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mesh3d_material_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(views[3]),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(views[4]),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    GpuMaterial3d {
        uniform_buffer,
        uniform,
        tex_ids,
        bind_group,
        alpha_mode: material.alpha_mode,
        double_sided: material.double_sided,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_sizes_check_alignment_and_device_limits_at_four_gib() {
        const FOUR_GIB: u64 = 1 << 32;
        assert!(buffer_fits(0, 64, 1024).is_none());
        assert!(buffer_fits(3, 2, 7).is_none()); // six index bytes need eight
        assert!(buffer_fits(3, 2, 8).is_some());
        assert!(buffer_fits(FOUR_GIB / 64, 64, FOUR_GIB - 1).is_none());
        assert!(buffer_fits(FOUR_GIB / 64, 64, FOUR_GIB).is_some());
        assert!(buffer_fits(u64::MAX, 1, u64::MAX).is_none());
        assert!(buffer_fits(FOUR_GIB, FOUR_GIB, u64::MAX).is_none());
        assert_eq!(rgba_bytes(32768, 32768), Some(FOUR_GIB));
        assert_eq!(rgba_bytes(u32::MAX, u32::MAX), None);
        let mut limits = wgpu::Limits {
            max_texture_dimension_2d: 256,
            max_buffer_size: 1024,
            ..wgpu::Limits::downlevel_webgl2_defaults()
        };
        assert_eq!(upload_rows(65, 7, &limits), Some((260, 2))); // padded to 512
        assert_eq!(upload_rows(64, 7, &limits), Some((256, 4)));
        assert_eq!(upload_rows(64, 1, &limits), Some((256, 1)));
        assert_eq!(upload_rows(257, 1, &limits), None);
        assert_eq!(upload_rows(1, 257, &limits), None);
        limits.max_buffer_size = 511;
        assert_eq!(upload_rows(65, 1, &limits), None);
        limits.max_texture_dimension_2d = u32::MAX;
        limits.max_buffer_size = u64::MAX;
        assert_eq!(upload_rows(1 << 30, 1, &limits), None);
    }

    #[test]
    fn baking_resolves_repeated_ranges_and_rejects_out_of_range_bases() {
        let limits = wgpu::Limits::downlevel_webgl2_defaults();
        let mut mesh = MeshAsset::from_triangles(vec![Vertex3d::default(); 5], vec![1, 2, 3], None);
        assert!(matches!(
            prepare_mesh(&mesh, &limits).unwrap().indices,
            Cow::Borrowed(_)
        ));
        mesh.submeshes.push(mesh.submeshes[0]);
        mesh.submeshes[0].base_vertex = -1;
        mesh.submeshes[1].base_vertex = 1;
        mesh.submeshes[1].material_slot = 2;
        let upload = prepare_mesh(&mesh, &limits).unwrap();
        assert_eq!(*upload.indices, IndexBuffer3d::U16(vec![0, 1, 2, 2, 3, 4]));
        assert_eq!(upload.submeshes[1].first_index, 3);
        assert_eq!(upload.submeshes[1].material_slot, 2);
        mesh.submeshes[0].base_vertex = -2;
        assert!(prepare_mesh(&mesh, &limits).is_none());
        assert_eq!(baked_index(u32::MAX, 1, 5), None);
        assert_eq!(baked_index(u32::MAX, -1, u32::MAX), Some(u32::MAX - 1));
    }

    #[test]
    fn compact_and_rebased_indices_widen_at_the_webgl_restart_sentinel() {
        let limits = wgpu::Limits::downlevel_webgl2_defaults();
        let mut mesh = MeshAsset::from_triangles(vec![Vertex3d::default(); 3], vec![0, 1, 2], None);
        mesh.vertices
            .resize(usize::from(u16::MAX) + 1, Vertex3d::default());
        for (first, base) in [(1, 0), (0, 1)] {
            mesh.indices = IndexBuffer3d::U16(vec![first, first + 1, u16::MAX - 1 + first]);
            mesh.submeshes[0].base_vertex = base;
            let upload = prepare_mesh(&mesh, &limits).unwrap();
            assert_eq!(
                *upload.indices,
                IndexBuffer3d::U32(vec![1, 2, u32::from(u16::MAX)])
            );
        }
    }

    #[test]
    fn mesh_shape_and_budget_are_checked_before_upload() {
        let limits = wgpu::Limits::downlevel_webgl2_defaults();
        let triangle = MeshAsset::from_triangles(vec![Vertex3d::default(); 3], vec![0, 1, 2], None);
        let mut invalid = triangle.clone();
        invalid.submeshes[0].first_index = u32::MAX;
        assert!(prepare_mesh(&invalid, &limits).is_none());
        invalid.submeshes[0].first_index = 0;
        invalid.submeshes[0].index_count = 0;
        assert!(prepare_mesh(&invalid, &limits).is_none());
        invalid.submeshes = triangle.submeshes.clone();
        invalid.vertices[0].uv0[1] = f32::NAN;
        assert!(prepare_mesh(&invalid, &limits).is_none());
        invalid.vertices = triangle.vertices.clone();
        invalid.submeshes[0].aabb = Aabb3d::EMPTY;
        assert!(prepare_mesh(&invalid, &limits).is_none());
        let mut small = limits;
        small.max_buffer_size = Vertex3d::STRIDE * 3 - 1;
        assert!(prepare_mesh(&triangle, &small).is_none());
        small.max_buffer_size += 1;
        assert!(prepare_mesh(&triangle, &small).is_some());
        small.max_vertex_buffer_array_stride = 63;
        assert!(prepare_mesh(&triangle, &small).is_none());
    }

    #[test]
    fn strict_image_resolution_observes_edits_and_unload_before_event_delivery() {
        let mut assets = AssetServer::new("");
        let image = assets.insert(ImageAsset::solid(1, 1, [0; 4]));
        let revision = image_source(&assets, &image, true).unwrap().1;
        let mut other = AssetServer::new("");
        let foreign = other.insert(ImageAsset::solid(1, 1, [255; 4]));
        assert_eq!(image.id(), foreign.id());
        assert_eq!(other.revision(&foreign), Some(revision));
        assert!(image_source(&assets, &foreign, true).is_none());
        assert!(image_source(&assets, &foreign, false).is_none());
        assets.get_mut(&image).unwrap().rgba8.clear();
        assert!(image_source(&assets, &image, true).is_none());
        assets.get_mut(&image).unwrap().rgba8 = vec![127; 4];
        assert!(image_source(&assets, &image, true).unwrap().1 > revision);
        assert!(assets.unload(image.id()));
        assert!(image_source(&assets, &image, true).is_none());
    }

    #[test]
    fn mipmaps_require_exact_shapes_and_keep_straight_alpha_and_odd_edges() {
        for (width, height) in [(0, 1), (1, 0), (1, 2), (32768, 32768), (u32::MAX, u32::MAX)] {
            let image = ImageAsset {
                width,
                height,
                rgba8: vec![0; 4],
            };
            assert!(build_cpu_mipmap_chain(&image, false).is_none());
        }
        assert!(downsample_box_rgba8(&[0; 16], 2, 2, 1, 2, true).is_none());
        let mut image = ImageAsset::solid(2, 2, [0; 4]);
        image.rgba8[..4].copy_from_slice(&[0, 255, 0, 255]);
        assert_eq!(
            build_cpu_mipmap_chain(&image, true).unwrap()[1].rgba8,
            [0, 255, 0, 64]
        );
        assert_eq!(
            build_cpu_mipmap_chain(&image, false).unwrap()[1].rgba8,
            [0, 64, 0, 64]
        );
        let mut odd = ImageAsset::solid(3, 3, [0, 0, 0, 255]);
        odd.rgba8[32..].fill(255);
        assert_eq!(
            build_cpu_mipmap_chain(&odd, false).unwrap()[1].rgba8,
            [28, 28, 28, 255]
        );
    }
}
