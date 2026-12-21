//! Offscreen `wgpu` Render-to-Texture Viewport (`EDITOR_DESIGN.md` `S5` & `docs/studio-design/`).
//!
//! Exposes:
//! - `ViewportRenderTarget` (`Rgba8UnormSrgb` `render_view` for scene rendering +
//!   gamma-space `Rgba8Unorm` `egui_view` registered with `egui_wgpu::Renderer` for zero double-gamma)
//! - `StudioAtlasData` (`512×256` RGBA pixel-art atlas built exclusively from PixelLab-provenanced
//!   `32 px` Wang tiles, starter props, and neutral village sprites — see `assets/starter/provenance.json`)
//! - `WgpuViewportRenderer` (dual-grid 4-corner Wang autotiling, external project tilesets/sprites/props
//!   with Aseprite JSON frame-0 & slice-pivot parity, Y-sorted draw layers, and non-character missing-asset pins).

mod diamond;
#[cfg(test)]
mod diamond_tests;
mod followers;
#[cfg(test)]
mod grid_tests;
mod imported;
mod particles;
mod surfaces;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use bytemuck::{Pod, Zeroable};
use engine_core::{Entity, Transform};
use engine_render::material::{MaterialInstance2d, TileFilterTarget, TileSurfaceFilter};
use engine_render::{ExtractedLight, LightInstance};
use engine_scene::lights2d::{point_light, spot_light};
use glam::{IVec2, Mat2, Vec2};
use serde::Deserialize;
use serde_json::Value;
use wgpu::util::DeviceExt;

use crate::runner::gpu_timing::Markers;
use crate::sample::PlayerSpawn;
use crate::state::game_projection::LayerGrid;
use crate::state::{
    GAME_VIEW_PX, GridProjection, StudioState, StudioTheme, StudioTool, extract_xy,
};

/// The clean frame and comment pins share one projected camera. A transient
/// edit view never changes game pixels. Shake already uses screen-space axes.
pub(crate) fn game_frame_center(studio: &StudioState) -> Vec2 {
    let projection = studio.game_projection();
    let Some(play) = &studio.pie else {
        return projection.to_view(studio.clamped_game_camera_center());
    };
    projection.to_view(studio.camera_center()) + play.camera_shake
}

/// The whole-number zoom at which a `size` game frame shows the game's view: the largest one
/// at which [`GAME_VIEW_PX`] fits, and never below `1`. A `640 × 360` frame is `2`, as the
/// exported player upscales its `320 × 180` scene; a `320 × 180` frame is `1`.
pub fn game_frame_zoom(size: glam::UVec2) -> u32 {
    (size.x / GAME_VIEW_PX.x)
        .min(size.y / GAME_VIEW_PX.y)
        .max(1)
}

/// Atlas dimensions in texels (`16` columns × `32 px` = `512 px` wide, `256 px` tall).
pub const ATLAS_W: u32 = 512;
/// Atlas height in texels.
pub const ATLAS_H: u32 = 256;

/// UV rectangle `[u0, v0, u1, v1]` in normalized `[0.0, 1.0]` coordinates inside `StudioAtlasData` or an external texture.
#[derive(Clone, Copy, Debug)]
pub struct AtlasUv {
    /// Minimum UV `(u0, v0)`.
    pub min: [f32; 2],
    /// Maximum UV `(u1, v1)`.
    pub max: [f32; 2],
    /// Pixel size `(width, height)` of the sprite/tile in native art pixels.
    pub px_size: [u32; 2],
}

impl AtlasUv {
    const fn from_rect(r: engine_scene::starter::AtlasRect) -> Self {
        Self::from_px(r[0], r[1], r[2], r[3])
    }

    const fn from_px(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self {
            min: [x as f32 / ATLAS_W as f32, y as f32 / ATLAS_H as f32],
            max: [
                (x + w) as f32 / ATLAS_W as f32,
                (y + h) as f32 / ATLAS_H as f32,
            ],
            px_size: [w, h],
        }
    }

    /// The complete, zero-based cell in a project's tileset. Reject a partial edge or
    /// out-of-image index before multiplying, even for an oversized painted value.
    fn tileset_cell(id: u32, grid: u32, width: u32, height: u32) -> Option<Self> {
        let cols = width.checked_div(grid)?;
        let row = id.checked_div(cols)?;
        if row >= height / grid {
            return None;
        }
        // Both coordinates are now within the image's whole cells, including the far edge.
        let at = glam::UVec2::new(id % cols, row) * grid;
        let size = glam::UVec2::new(width, height).as_vec2();
        Some(Self {
            min: (at.as_vec2() / size).to_array(),
            max: ((at + glam::UVec2::splat(grid)).as_vec2() / size).to_array(),
            px_size: [grid, grid],
        })
    }

    fn flipped_x(self) -> Self {
        Self {
            min: [self.max[0], self.min[1]],
            max: [self.min[0], self.max[1]],
            px_size: self.px_size,
        }
    }
}

/// UV lookup helpers shared by `WgpuViewportRenderer` and `egui` UI palette/inspector thumbnails.
/// The rectangles come from [`engine_scene::starter`], which exported games draw from too.
pub mod atlas_uvs {
    use super::AtlasUv;
    use engine_scene::starter::{self, sprite_rects};

    // `idx % 16` is below 16, so the casts below are lossless.
    /// Dirt-path Wang tile variant `0..16` (`6` = solid dirt path, `12` = pure grass).
    pub const fn path_variant(idx: usize) -> AtlasUv {
        AtlasUv::from_rect(starter::path_variant_rect((idx % 16) as u32))
    }

    /// Tall-grass Wang tile variant `0..16` (`6` = plain meadow grass, `12` = solid tall grass).
    pub const fn tall_variant(idx: usize) -> AtlasUv {
        AtlasUv::from_rect(starter::tall_variant_rect((idx % 16) as u32))
    }

    /// Keyed-out tall-grass Wang variant `0..16` (meadow background transparent for Decor layering).
    pub const fn tall_keyed_variant(idx: usize) -> AtlasUv {
        AtlasUv::from_rect(starter::tall_keyed_variant_rect((idx % 16) as u32))
    }

    /// Representative `32×32` thumbnail UV for `STUDIO_TILE_PALETTE` `tile_id` (`1..=8`).
    pub const fn palette_tile(tile_id: i32) -> AtlasUv {
        AtlasUv::from_rect(starter::palette_tile_rect(tile_id))
    }

    /// Edge-rich `32×32` terrain card preview UV (`Dirt Path` shows grass-to-dirt edge `tile_path_03`).
    pub const fn terrain_card_preview(tile_id: i32) -> AtlasUv {
        match tile_id {
            1 => tall_variant(6),
            2 => tall_variant(3),
            3 => path_variant(3),
            other => palette_tile(other),
        }
    }

    /// Neutral Explorer / Player Spawn sprite (`31×66`, PixelLab `S_player64_south.png`).
    pub const PLAYER_SOUTH: AtlasUv = AtlasUv::from_rect(sprite_rects::PLAYER_SOUTH);
    /// Neutral Village Guide sprite (`27×72`, PixelLab `elder64_south.png` / `nana_wren.png`).
    pub const NPC_GUIDE: AtlasUv = AtlasUv::from_rect(sprite_rects::NPC_GUIDE);
    /// Meadow Oak Tree sprite (`54×76`, PixelLab `S_tree64x96.png`).
    pub const OAK_TREE: AtlasUv = AtlasUv::from_rect(sprite_rects::OAK_TREE);
    /// Village Cottage sprite (`97×91`, PixelLab `S_cottage128.png`).
    pub const COTTAGE: AtlasUv = AtlasUv::from_rect(sprite_rects::COTTAGE);
    /// Wooden Signpost (`32×32`, PixelLab `signpost.png`).
    pub const SIGNPOST: AtlasUv = AtlasUv::from_rect(sprite_rects::SIGNPOST);
    /// Smooth Pebbles / Boulder (`32×32`, PixelLab `pebbles_a.png`).
    pub const BOULDER: AtlasUv = AtlasUv::from_rect(sprite_rects::BOULDER);
    /// Mossy Standing Stone (`32×32`, PixelLab `standstone_a.png`).
    pub const WAYSTONE: AtlasUv = AtlasUv::from_rect(sprite_rects::WAYSTONE);
    /// Trail Post (`32×32`, PixelLab `mailbox.png`).
    pub const PORTAL_PAD: AtlasUv = AtlasUv::from_rect(sprite_rects::PORTAL_PAD);
    /// Solid white texel for untextured editor wireframes, grid lines & non-character pins.
    pub const SOLID_WHITE: AtlasUv = AtlasUv::from_px(492, 76, 8, 8);
}

// 4-corner Wang lookup tables (`bit3 = TL, bit2 = TR, bit1 = BL, bit0 = BR`), shared with games.
use engine_scene::starter::{PATH_WANG_BY_CORNERS, TALL_WANG_BY_CORNERS};

/// Decoded RGBA8 pixel-art atlas (`512×256`) shared between `wgpu` and `egui`.
pub struct StudioAtlasData {
    /// Raw RGBA8 pixels (`ATLAS_W * ATLAS_H * 4` bytes).
    pub rgba: Vec<u8>,
}

impl StudioAtlasData {
    /// Decodes the PixelLab-provenanced Studio starter PNGs (`assets/starter/provenance.json`) into one `512×256` RGBA buffer.
    pub fn build() -> Self {
        let mut rgba = engine_scene::starter_art::compose_atlas();
        paint_editor_overlay_patches(&mut rgba);

        Self { rgba }
    }

    /// Converts the RGBA buffer into an `egui::ColorImage` for nearest-neighbour UI thumbnails.
    pub fn to_egui_color_image(&self) -> egui::ColorImage {
        egui::ColorImage::from_rgba_unmultiplied([ATLAS_W as usize, ATLAS_H as usize], &self.rgba)
    }
}

/// Paints ONLY non-art editor UI gizmo patches: `(128, 64)` Collision-layer hatched overlay and `(488..504, 72..88)` solid white.
fn paint_editor_overlay_patches(rgba: &mut [u8]) {
    let mut set_px = |x: u32, y: u32, c: [u8; 4]| {
        if x < ATLAS_W && y < ATLAS_H {
            let idx = ((y * ATLAS_W + x) * 4) as usize;
            rgba[idx..idx + 4].copy_from_slice(&c);
        }
    };

    // Col 4 (128, 64): Editor Collision-layer hatched overlay
    for y in 0..32u32 {
        for x in 0..32u32 {
            let border = x <= 1 || x >= 30 || y <= 1 || y >= 30;
            let hatch = (x + y) % 8 < 3;
            let c = if border {
                [242, 112, 95, 235]
            } else if hatch {
                [242, 112, 95, 165]
            } else {
                [28, 36, 44, 95]
            };
            set_px(128 + x, 64 + y, c);
        }
    }

    // Solid white patch at (488..504, 72..88) for wireframes, grid lines & non-character markers
    for y in 72..88u32 {
        for x in 488..504u32 {
            set_px(x, y, [255, 255, 255, 255]);
        }
    }
}

/// External viewport render target (`S5`) shared between `egui_wgpu` and the engine renderer.
pub struct ViewportRenderTarget {
    /// The finished frame egui shows and readbacks read (`Rgba8Unorm`, with an
    /// `Rgba8UnormSrgb` view capability where the adapter grants it).
    pub texture: wgpu::Texture,
    /// Linear-to-sRGB hardware encoding view (`Rgba8UnormSrgb`) passed to scene render passes.
    pub render_view: wgpu::TextureView,
    /// Gamma-space view (`Rgba8Unorm`) sampled by `egui_wgpu` without double-gamma washout.
    pub egui_view: wgpu::TextureView,
    /// Registered `egui::TextureId` displayed inside the Viewport panel.
    pub egui_texture_id: egui::TextureId,
    /// Current target width in physical pixels.
    pub width: u32,
    /// Current target height in physical pixels.
    pub height: u32,
    /// The scene's own `Rgba8UnormSrgb` texture, behind `render_view`, on adapters that cannot
    /// view one texture in both formats (no `DownlevelFlags::VIEW_FORMATS`: native GL). Each
    /// frame its bytes are copied unchanged into `texture` before the glow. `None` where
    /// `texture` has both views.
    scene: Option<wgpu::Texture>,
    /// Texture pixels per panel pixel: 1, or less where the panel is larger than the device
    /// allows a texture. The scene is drawn at this fraction of its zoom, so the stretched
    /// texture shows the same world the panel maps pointer positions to.
    pub render_scale: f32,
}

impl ViewportRenderTarget {
    /// Format used by scene render pipelines targeting `self.render_view`.
    pub const RENDER_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

    /// The texture size for a panel of `(width, height)` pixels, and its `render_scale`. Each
    /// side is at least 64 pixels and at most the smaller of 4096 and the device's texture
    /// limit, which a WebGL2-class adapter may set at 2048. A larger panel shrinks both sides
    /// by one factor, so the texture keeps the panel's shape and egui stretches it to fill.
    fn fit(device: &wgpu::Device, width: u32, height: u32) -> (u32, u32, f32) {
        let max = device.limits().max_texture_dimension_2d.clamp(64, 4096);
        let (width, height) = (width.max(64), height.max(64));
        let longest = width.max(height);
        if longest <= max {
            return (width, height, 1.0);
        }
        // `side * max / longest` is at most `max`, so it fits `u32`; computed in `u64`.
        let shrink = |side: u32| {
            u32::try_from(u64::from(side) * u64::from(max) / u64::from(longest))
                .unwrap_or(max)
                .max(64)
        };
        // `max` is at most 4096, exact in `f32`; `longest` only needs to be close.
        let scale = max as f32 / longest as f32;
        (shrink(width), shrink(height), scale)
    }

    /// Allocates and registers a new offscreen viewport render target.
    pub fn new(
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) -> Self {
        let (width, height, render_scale) = Self::fit(device, width, height);
        let (texture, scene, render_view, egui_view) =
            create_viewport_texture_and_views(device, width, height);
        let egui_texture_id =
            egui_renderer.register_native_texture(device, &egui_view, wgpu::FilterMode::Nearest);
        Self {
            texture,
            render_view,
            egui_view,
            egui_texture_id,
            width,
            height,
            scene,
            render_scale,
        }
    }

    /// Exercise the separate presentation texture even on timestamp-capable
    /// adapters with a shared sRGB view. Keep the scene's original render view.
    #[cfg(test)]
    pub(crate) fn split_for_test(&mut self, device: &wgpu::Device, ui: &mut egui_wgpu::Renderer) {
        if self.scene.is_some() {
            return;
        }
        let gamma = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test viewport copy destination"),
            size: self.texture.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.texture.format(),
            usage: self.texture.usage() | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.scene = Some(std::mem::replace(&mut self.texture, gamma));
        self.egui_view = self.texture.create_view(&Default::default());
        ui.update_egui_texture_from_wgpu_texture(
            device,
            &self.egui_view,
            wgpu::FilterMode::Nearest,
            self.egui_texture_id,
        );
    }

    /// Resizes the offscreen texture if `(width, height)` changed and rebinds `self.egui_texture_id`.
    pub fn ensure_size(
        &mut self,
        device: &wgpu::Device,
        egui_renderer: &mut egui_wgpu::Renderer,
        width: u32,
        height: u32,
    ) {
        let (width, height, render_scale) = Self::fit(device, width, height);
        self.render_scale = render_scale;
        if self.width == width && self.height == height {
            return;
        }
        let (texture, scene, render_view, egui_view) =
            create_viewport_texture_and_views(device, width, height);
        egui_renderer.update_egui_texture_from_wgpu_texture(
            device,
            &egui_view,
            wgpu::FilterMode::Nearest,
            self.egui_texture_id,
        );
        self.texture = texture;
        self.scene = scene;
        self.render_view = render_view;
        self.egui_view = egui_view;
        self.width = width;
        self.height = height;
    }
}

/// Copies a gamma frame up by a whole number, nearest, byte for byte: each output pixel loads
/// the source texel under it, as the player presents its `320 × 180` scene. `pad` centres a
/// source that overhangs the output by less than one zoom step.
const GAME_FRAME_UPSCALE_WGSL: &str = r#"
struct Upscale {
    zoom: u32,
    pad_x: u32,
    pad_y: u32,
    _unused: u32,
};

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> up: Upscale;

@vertex
fn vs_upscale(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    // One triangle over the whole target.
    let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(corner * 2.0 - vec2<f32>(1.0), 0.0, 1.0);
}

@fragment
fn fs_upscale(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = (vec2<u32>(pos.xy) + vec2<u32>(up.pad_x, up.pad_y)) / up.zoom;
    return textureLoad(src, vec2<i32>(texel), 0);
}
"#;

/// The pipeline for [`GAME_FRAME_UPSCALE_WGSL`], built on the first upscaled game frame.
struct UpscalePass {
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
}

impl UpscalePass {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("patina_studio_game_frame_upscale"),
            source: wgpu::ShaderSource::Wgsl(GAME_FRAME_UPSCALE_WGSL.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("patina_studio_game_frame_upscale_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("patina_studio_game_frame_upscale_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("patina_studio_game_frame_upscale_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_upscale"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_upscale"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, bgl }
    }

    /// Draws `src` (a gamma `Rgba8Unorm` view) `zoom` times larger into `dst`.
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        dst: &wgpu::TextureView,
        zoom: u32,
        pad: glam::UVec2,
    ) {
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("patina_studio_game_frame_upscale_params"),
            contents: bytemuck::cast_slice(&[zoom, pad.x, pad.y, 0u32]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("patina_studio_game_frame_upscale_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("patina_studio_game_frame_upscale_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// The viewport's gamma texture and views. Where the adapter can view one texture as both
/// `Rgba8Unorm` and `Rgba8UnormSrgb` (`DownlevelFlags::VIEW_FORMATS`), the scene and egui share
/// it. Otherwise (native GL) the scene draws into its own `Rgba8UnormSrgb` texture, returned
/// second, whose bytes `render_internal` copies unchanged into the first.
fn create_viewport_texture_and_views(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (
    wgpu::Texture,
    Option<wgpu::Texture>,
    wgpu::TextureView,
    wgpu::TextureView,
) {
    let texture = |label, format, usage, view_formats| {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats,
        })
    };
    let view = |texture: &wgpu::Texture, label, format| {
        texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(label),
            format: Some(format),
            ..Default::default()
        })
    };
    let shown = wgpu::TextureUsages::RENDER_ATTACHMENT
        | wgpu::TextureUsages::TEXTURE_BINDING
        | wgpu::TextureUsages::COPY_SRC;
    // `Device` does not expose its downlevel flags, so wgpu's own validation answers.
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shared = texture(
        "patina_studio_viewport_texture",
        wgpu::TextureFormat::Rgba8Unorm,
        shown,
        &[
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ],
    );
    if pollster::block_on(scope.pop()).is_none() {
        let render_view = view(
            &shared,
            "patina_studio_viewport_srgb_render_view",
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let egui_view = view(
            &shared,
            "patina_studio_viewport_gamma_egui_view",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        return (shared, None, render_view, egui_view);
    }
    // Any other refusal repeats below, outside the scope, and reports as before.
    log::debug!("viewport: no sRGB view of a gamma texture; copying the scene each frame");
    let gamma = texture(
        "patina_studio_viewport_texture",
        wgpu::TextureFormat::Rgba8Unorm,
        shown | wgpu::TextureUsages::COPY_DST,
        &[],
    );
    let scene = texture(
        "patina_studio_viewport_scene_texture",
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        &[],
    );
    let render_view = view(
        &scene,
        "patina_studio_viewport_srgb_render_view",
        wgpu::TextureFormat::Rgba8UnormSrgb,
    );
    let egui_view = view(
        &gamma,
        "patina_studio_viewport_gamma_egui_view",
        wgpu::TextureFormat::Rgba8Unorm,
    );
    (gamma, Some(scene), render_view, egui_view)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewportUniforms {
    camera_center: [f32; 2],
    viewport_size: [f32; 2],
    zoom_scale: f32,
    _pad: [f32; 3],
}

/// One destruction piece drawn from its art: texture, world top-left and size before turning,
/// rotation about its centre (radians, `y` down), UVs and linear tint.
struct ArtDraw {
    key: String,
    min: Vec2,
    size: Vec2,
    rotation: f32,
    uv: AtlasUv,
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadInstance {
    world_min: [f32; 2],
    world_size: [f32; 2],
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    tint: [f32; 4],
    // [0] = 1.0 for 2:1 isometric diamond clip, 2.0 for diamond outline; [1] = rotation in
    // radians about the quad's centre (y down), 0 for none. [2] = camera-relative position for flat grid lines only.
    // Mode 3 is an affine sprite or ground cell. See QuadInstance::set_axes.
    // An affine particle uses [2] = 2 for alpha-weighted additive blending.
    shape_flags: [f32; 4],
}

const QUAD_INSTANCE_BYTES: u64 = 64;
const _: () = assert!(std::mem::size_of::<QuadInstance>() == 64);

/// Grow geometrically only if the spare slots also fit. Each draw run uses u32
/// instance indices, independently of the device's byte limit.
fn quad_buffer_bytes(count: u64, max_bytes: u64) -> Option<u64> {
    let limit = (max_bytes / QUAD_INSTANCE_BYTES).min(u64::from(u32::MAX));
    if count > limit {
        return None;
    }
    let rounded = count.checked_next_power_of_two()?;
    let capacity = if rounded <= limit { rounded } else { count };
    capacity.checked_mul(QUAD_INSTANCE_BYTES)
}

// Beyond the signed tile domain there is no neighbor. In particular a
// singleton on the last row/column still contributes its own corner.
fn wang_mask(x: i32, y: i32, painted: impl Fn(IVec2) -> bool) -> usize {
    let right = x.checked_add(1);
    let below = y.checked_add(1);
    let tl = painted(IVec2::new(x, y));
    let tr = right.is_some_and(|r| painted(IVec2::new(r, y)));
    let bl = below.is_some_and(|b| painted(IVec2::new(x, b)));
    let br = right
        .zip(below)
        .is_some_and(|(r, b)| painted(IVec2::new(r, b)));
    (usize::from(tl) << 3) | (usize::from(tr) << 2) | (usize::from(bl) << 1) | usize::from(br)
}

const VIEWPORT_WGSL: &str = r#"
struct Uniforms {
    camera_center: vec2<f32>,
    viewport_size: vec2<f32>,
    zoom_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u_view: Uniforms;
@group(0) @binding(1) var t_atlas: texture_2d<f32>;
@group(0) @binding(2) var s_atlas: sampler;

struct InstanceIn {
    @location(0) world_min: vec2<f32>,
    @location(1) world_size: vec2<f32>,
    @location(2) uv_min: vec2<f32>,
    @location(3) uv_max: vec2<f32>,
    @location(4) tint: vec4<f32>,
    @location(5) shape_flags: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) local_uv: vec2<f32>,
    @location(3) shape_mode: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstanceIn) -> VsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid];
    var world_pos = inst.world_min + c * inst.world_size;
    // Turned quads (destruction pieces) rotate about their centre; every other quad keeps
    // exactly the corner it had.
    let turn = inst.shape_flags.y;
    let affine = inst.shape_flags.x == 3.0;
    if (affine) {
        let dx = vec2<f32>(inst.world_size.x, inst.shape_flags.y);
        let dy = vec2<f32>(inst.shape_flags.w, inst.world_size.y);
        world_pos = inst.world_min + c.x * dx + c.y * dy;
    } else if (turn != 0.0) {
        let mid = inst.world_min + 0.5 * inst.world_size;
        let d = world_pos - mid;
        let s = sin(turn);
        let k = cos(turn);
        world_pos = mid + vec2<f32>(d.x * k - d.y * s, d.x * s + d.y * k);
    }
    let relative = select(world_pos - u_view.camera_center, world_pos, inst.shape_flags.z == 1.0);
    // Projected neighbours share their actual edges, including half-texel
    // offsets. Rounding each vertex independently distorts the tile basis.
    let screen = relative * u_view.zoom_scale + u_view.viewport_size * 0.5;
    let screen_px = select(round(screen), screen, affine);
    let ndc = vec2<f32>(
        (screen_px.x / u_view.viewport_size.x) * 2.0 - 1.0,
        1.0 - (screen_px.y / u_view.viewport_size.y) * 2.0,
    );

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = mix(inst.uv_min, inst.uv_max, c);
    out.tint = inst.tint;
    out.local_uv = c;
    let art = select(-1.0, -2.0, inst.shape_flags.z == 2.0);
    out.shape_mode = select(inst.shape_flags.x, art, affine);
    return out;
}

// The shared art pages are sRGB textures sampled with nearest filtering.
// Recover the source bytes for the game's Rgba8Unorm compositing.
fn srgb(rgb: vec3<f32>) -> vec3<f32> {
    let hi = 1.055 * pow(max(rgb, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, 12.92 * rgb, rgb <= vec3<f32>(0.0031308));
}

fn shade(in: VsOut, game: bool) -> vec4<f32> {
    let manhattan = abs(in.local_uv.x - 0.5) + abs(in.local_uv.y - 0.5);
    if (in.shape_mode > 0.5 && manhattan > 0.5) {
        discard;
    }
    if (in.shape_mode > 1.5 && manhattan < 0.455) {
        discard;
    }
    let texel = textureSample(t_atlas, s_atlas, in.uv);
    var out_col = texel * in.tint;
    if (in.shape_mode > 0.5 && in.shape_mode < 1.5 && manhattan > 0.468) {
        out_col = vec4<f32>(out_col.rgb * 0.78, out_col.a);
    }
    if (game) {
        // Editor guides have a linear tint. Art and particle tints are raw
        // sRGB values just as in the game's sprite and particle passes.
        var rgb: vec3<f32>;
        if (in.shape_mode < 0.0) {
            rgb = round(srgb(texel.rgb) * 255.0) * (1.0 / 255.0) * in.tint.rgb;
        } else {
            rgb = srgb(out_col.rgb);
        }
        // Premultiplied over gives alpha-weighted addition when the outgoing
        // alpha is zero. Each emitter can keep its place in the layer order.
        return vec4<f32>(rgb * out_col.a, select(out_col.a, 0.0, in.shape_mode == -2.0));
    }
    if (out_col.a <= 0.005) {
        discard;
    }
    return out_col;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return shade(in, false);
}

@fragment
fn fs_game(in: VsOut) -> @location(0) vec4<f32> {
    return shade(in, true);
}
"#;

/// The point- and spot-light glow the exported game's `PostLights` pass draws, added in the
/// viewport's gamma (byte) space as the game adds it, and evaluated per world texel with
/// `engine_render`'s `patina_light_glow` (prepended at pipeline creation).
const VIEWPORT_GLOW_WGSL: &str = r#"
struct GlowView {
    camera_center: vec2<f32>,
    viewport_size: vec2<f32>,
    zoom_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> g_view: GlowView;

struct GlowIn {
    @location(0) center: vec2<f32>,
    @location(1) radius_bands: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) cone: vec4<f32>,
    @location(4) axis: vec4<f32>,
};

struct GlowOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) @interpolate(flat) center: vec2<f32>,
    @location(1) @interpolate(flat) radius_bands: vec2<f32>,
    @location(2) @interpolate(flat) color: vec4<f32>,
    @location(3) @interpolate(flat) cone: vec4<f32>,
    @location(4) @interpolate(flat) axis: vec4<f32>,
};

@vertex
fn vs_glow(@builtin(vertex_index) vid: u32, light: GlowIn) -> GlowOut {
    // The light's reach (radius + 1 texel) about its centre, as the game's light quad.
    let corner = vec2<f32>(f32(vid & 1u), f32((vid >> 1u) & 1u));
    let reach = light.radius_bands.x + 1.0;
    let world = light.center + (corner * 2.0 - vec2<f32>(1.0)) * reach;
    let screen = (world - g_view.camera_center) * g_view.zoom_scale + g_view.viewport_size * 0.5;
    var out: GlowOut;
    out.clip_pos = vec4<f32>(
        screen.x / g_view.viewport_size.x * 2.0 - 1.0,
        1.0 - screen.y / g_view.viewport_size.y * 2.0,
        0.0,
        1.0,
    );
    out.center = light.center;
    out.radius_bands = light.radius_bands;
    out.color = light.color;
    out.cone = light.cone;
    out.axis = light.axis;
    return out;
}

@fragment
fn fs_glow(in: GlowOut) -> @location(0) vec4<f32> {
    // The centre of the world texel shown at this pixel: bands step on texel edges.
    let world = (in.clip_pos.xy - g_view.viewport_size * 0.5) / g_view.zoom_scale
        + g_view.camera_center;
    let w = floor(world) + vec2<f32>(0.5);
    let glow = patina_light_glow(w, in.center, in.radius_bands, in.cone, in.axis);
    return vec4<f32>(in.color.rgb * glow, 0.0);
}
"#;

#[derive(Clone, Copy, Debug)]
struct AsepriteFrameSpec {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    duration_ms: u32,
}

#[derive(Clone, Debug)]
struct AsepriteTagSpec {
    name: String,
    from: usize,
    to: usize,
}

#[derive(Clone, Debug)]
struct AsepriteSheetMeta {
    frames: Vec<AsepriteFrameSpec>,
    tags: Vec<AsepriteTagSpec>,
    pivot_keys: Vec<(usize, Vec2)>,
    has_embedded_shadow: bool,
}

impl AsepriteSheetMeta {
    fn parse(json_str: &str, rgba: &[u8], img_w: u32, img_h: u32) -> Option<Self> {
        let val: Value = serde_json::from_str(json_str).ok()?;
        let mut frames = Vec::new();
        if let Some(arr) = val.get("frames").and_then(Value::as_array) {
            for item in arr {
                if let Some(f) = parse_frame_item(item) {
                    frames.push(f);
                }
            }
        } else if let Some(obj) = val.get("frames").and_then(Value::as_object) {
            for item in obj.values() {
                if let Some(f) = parse_frame_item(item) {
                    frames.push(f);
                }
            }
        }
        if frames.is_empty() {
            return None;
        }

        let mut tags = Vec::new();
        if let Some(tag_arr) = val
            .get("meta")
            .and_then(|m| m.get("frameTags"))
            .and_then(Value::as_array)
        {
            for t in tag_arr {
                if let (Some(name), Some(from), Some(to)) = (
                    t.get("name").and_then(Value::as_str),
                    t.get("from").and_then(Value::as_u64),
                    t.get("to").and_then(Value::as_u64),
                ) {
                    let f = (from as usize).min(frames.len() - 1);
                    let e = (to as usize).min(frames.len() - 1).max(f);
                    tags.push(AsepriteTagSpec {
                        name: name.to_owned(),
                        from: f,
                        to: e,
                    });
                }
            }
        }

        let mut pivot_keys = Vec::new();
        if let Some(slices) = val
            .get("meta")
            .and_then(|m| m.get("slices"))
            .and_then(Value::as_array)
            && let Some(piv_slice) = slices.iter().find(|s| {
                s.get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|n| n.eq_ignore_ascii_case("pivot"))
            })
            && let Some(keys) = piv_slice.get("keys").and_then(Value::as_array)
        {
            for k in keys {
                let frame_idx = k.get("frame").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some(bounds) = k.get("bounds")
                    && let (Some(bx), Some(by)) = (
                        bounds.get("x").and_then(Value::as_f64),
                        bounds.get("y").and_then(Value::as_f64),
                    )
                {
                    pivot_keys.push((frame_idx, Vec2::new(bx as f32, by as f32)));
                }
            }
        }
        pivot_keys.sort_by_key(|(f, _)| *f);

        let baked_flag = val
            .get("meta")
            .and_then(|m| m.get("bakedShadow"))
            .and_then(Value::as_bool);
        let has_embedded_shadow = baked_flag.unwrap_or_else(|| {
            let f0 = frames[0];
            let piv_y = pivot_keys.first().map_or(f0.h as f32, |(_, p)| p.y);
            let start_y =
                f0.y.saturating_add((piv_y.floor().max(0.0) as u32).saturating_sub(2));
            let end_y = (f0.y + f0.h).min(img_h);
            let end_x = (f0.x + f0.w).min(img_w);
            let mut translucent = 0u32;
            for y in start_y..end_y {
                for x in f0.x..end_x {
                    let a = rgba[((y * img_w + x) * 4 + 3) as usize];
                    if (16..=230).contains(&a) {
                        translucent += 1;
                        if translucent >= 8 {
                            return true;
                        }
                    }
                }
            }
            false
        });

        Some(Self {
            frames,
            tags,
            pivot_keys,
            has_embedded_shadow,
        })
    }

    fn resolve_tag(&self, requested: &str) -> (usize, usize, bool) {
        let find_exact = |name: &str| {
            self.tags
                .iter()
                .find(|t| t.name == name)
                .map(|t| (t.from, t.to))
        };
        if let Some((f, t)) = find_exact(requested) {
            return (f, t, false);
        }
        let lower = requested.to_ascii_lowercase();
        if let Some(tag) = self
            .tags
            .iter()
            .find(|t| t.name.to_ascii_lowercase() == lower)
        {
            return (tag.from, tag.to, false);
        }
        if let Some((family, dir)) = requested.rsplit_once('_') {
            let mirror = match dir.to_ascii_uppercase().as_str() {
                "E" => Some("W"),
                "W" => Some("E"),
                _ => None,
            };
            if let Some(m) = mirror
                && let Some((f, t)) = find_exact(&format!("{family}_{m}"))
            {
                return (f, t, true);
            }
            if family != "idle"
                && let Some((f, t)) = find_exact(&format!("idle_{dir}"))
            {
                return (f, t, false);
            }
        }
        for fallback in ["idle", "idle_S", "idle_W", "idle_E", "idle_N"] {
            if let Some((f, t)) = find_exact(fallback) {
                return (f, t, false);
            }
        }
        (0, 0, false)
    }

    fn sample_clip(
        &self,
        clip_name: &str,
        anim_ms: Option<u64>,
        tex_w: u32,
        tex_h: u32,
        rgba: &[u8],
    ) -> (AtlasUv, Vec2) {
        let (from, to, flip_x) = self.resolve_tag(clip_name);
        let frame_idx = if let Some(ms) = anim_ms
            && to > from
        {
            let total_ms: u64 = self.frames[from..=to]
                .iter()
                .map(|f| u64::from(f.duration_ms.max(16)))
                .sum();
            let mut rem = if total_ms > 0 { ms % total_ms } else { 0 };
            let mut chosen = from;
            for (offset, f) in self.frames[from..=to].iter().enumerate() {
                let d = u64::from(f.duration_ms.max(16));
                if rem < d {
                    chosen = from + offset;
                    break;
                }
                rem -= d;
            }
            chosen
        } else {
            from
        };

        let f = self.frames[frame_idx.min(self.frames.len() - 1)];
        let base_uv = AtlasUv {
            min: [
                f.x as f32 / tex_w.max(1) as f32,
                f.y as f32 / tex_h.max(1) as f32,
            ],
            max: [
                (f.x + f.w) as f32 / tex_w.max(1) as f32,
                (f.y + f.h) as f32 / tex_h.max(1) as f32,
            ],
            px_size: [f.w, f.h],
        };
        let uv = if flip_x { base_uv.flipped_x() } else { base_uv };

        let raw_piv = self
            .pivot_keys
            .iter()
            .rfind(|(k_frame, _)| *k_frame <= frame_idx)
            .or_else(|| self.pivot_keys.first())
            .map(|(_, p)| *p)
            .unwrap_or_else(|| compute_region_foot_pivot(rgba, tex_w, tex_h, f.x, f.y, f.w, f.h));
        let pivot = if flip_x {
            Vec2::new(f.w as f32 - raw_piv.x, raw_piv.y)
        } else {
            raw_piv
        };
        (uv, pivot)
    }
}

fn parse_frame_item(item: &Value) -> Option<AsepriteFrameSpec> {
    let fr = item.get("frame")?;
    // Sheet numbers are untrusted: one past `u32`, or a frame whose far edge is (`x + w`,
    // `y + h` are added later), makes the frame unreadable; nothing wraps.
    let field = |v: &Value, key: &str| v.get(key)?.as_u64().and_then(|n| u32::try_from(n).ok());
    let (x, y, w, h) = (
        field(fr, "x")?,
        field(fr, "y")?,
        field(fr, "w")?,
        field(fr, "h")?,
    );
    x.checked_add(w)?;
    y.checked_add(h)?;
    // A missing or non-whole duration keeps the 150 ms default; one past `u32` is refused.
    let duration_ms = item
        .get("duration")
        .and_then(Value::as_u64)
        .map_or(Some(150), |n| u32::try_from(n).ok())?;
    Some(AsepriteFrameSpec {
        x,
        y,
        w,
        h,
        duration_ms,
    })
}

/// Bottom-centre of visible pixels (`alpha > 8`), matching standard 2D pixel-art sprite `foot_pivot` conventions.
fn compute_region_foot_pivot(
    rgba: &[u8],
    img_w: u32,
    img_h: u32,
    rx: u32,
    ry: u32,
    rw: u32,
    rh: u32,
) -> Vec2 {
    let end_x = (rx + rw).min(img_w);
    let end_y = (ry + rh).min(img_h);
    let (mut x0, mut x1, mut y1) = (rw as usize, 0usize, 0usize);
    for y in ry..end_y {
        for x in rx..end_x {
            let a = rgba[((y * img_w + x) * 4 + 3) as usize];
            if a > 8 {
                let lx = (x - rx) as usize;
                let ly = (y - ry) as usize;
                x0 = x0.min(lx);
                x1 = x1.max(lx + 1);
                y1 = y1.max(ly + 1);
            }
        }
    }
    if x1 <= x0 {
        Vec2::new(rw as f32 * 0.5, rh as f32)
    } else {
        Vec2::new(((x0 + x1) / 2) as f32, y1 as f32)
    }
}

/// When an external texture was last loaded or looked for, and what to watch for changes.
struct ExternalProbe {
    /// The PNG and its `.json` sheet, as stamped when read.
    files: Vec<(PathBuf, imported::Stamp)>,
    /// Whether the stamps can show the next change (see [`crate::import_checks::SETTLE`]).
    settled: bool,
    /// No file was found; look for it again from time to time.
    missing: bool,
    checked: std::time::Instant,
}

/// How often a loaded external texture's files are checked for edits.
const EXTERNAL_RECHECK: std::time::Duration = std::time::Duration::from_millis(500);
/// How often a texture that was not found is looked for again (a project search).
const EXTERNAL_MISSING_RECHECK: std::time::Duration = std::time::Duration::from_secs(1);

struct ExternalTextureGpu {
    /// The `Rgba8UnormSrgb` texture, kept for surface materials to copy from.
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    visible_foot_pivot: Vec2,
    aseprite: Option<AsepriteSheetMeta>,
}

pub use engine_scene::project_path::find_project_png as find_external_png_in_project;

/// Decode `path` to 8-bit RGBA, or `None` (with a warning) for a PNG this GPU cannot hold:
/// a side of 0 or over `max_side`. 16-bit channels are reduced to 8 bits, the upload format.
fn decode_rgba_png(path: &Path, max_side: u32) -> Option<(u32, u32, Vec<u8>)> {
    let bytes = std::fs::read(path).ok()?;
    let mut decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
    decoder.set_transformations(
        png::Transformations::EXPAND | png::Transformations::ALPHA | png::Transformations::STRIP_16,
    );
    let mut reader = decoder.read_info().ok()?;
    // Checked from the header, before allocating the image.
    let (w, h) = (reader.info().width, reader.info().height);
    if !(1..=max_side).contains(&w) || !(1..=max_side).contains(&h) {
        log::warn!(
            "Not drawing `{}`: {w}x{h} exceeds this GPU's {max_side}px texture limit.",
            path.display()
        );
        return None;
    }
    let buf_len = reader.output_buffer_size()?;
    let mut buf = vec![0u8; buf_len];
    let info = reader.next_frame(&mut buf).ok()?;
    let raw = &buf[..info.buffer_size()];
    let rgba = match info.color_type {
        png::ColorType::Rgba => raw.to_vec(),
        png::ColorType::Rgb => {
            let mut out = Vec::with_capacity(rgba_len(info.width, info.height)?);
            for px in raw.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let mut out = Vec::with_capacity(rgba_len(info.width, info.height)?);
            for px in raw.as_chunks::<2>().0 {
                out.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
            }
            out
        }
        png::ColorType::Grayscale => {
            let mut out = Vec::with_capacity(rgba_len(info.width, info.height)?);
            for &g in raw {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        _ => return None,
    };
    // Exactly one 4-byte texel per pixel, or the upload would be refused by the GPU.
    (rgba.len() == rgba_len(info.width, info.height)?).then_some((info.width, info.height, rgba))
}

/// Bytes of an 8-bit RGBA image, if they fit in memory on this target.
fn rgba_len(width: u32, height: u32) -> Option<usize> {
    let bytes = u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(4)?;
    usize::try_from(bytes).ok()
}

/// Actual viewport draws in one invocation. No state survives into a
/// later frame or an offscreen game capture. Each material-page draw
/// contributes one instance and a glow draw contributes one per light.
pub(crate) struct ViewportStats {
    pub(crate) counts: Option<(u32, u32)>,
    pub(crate) surface_submission: bool,
}

impl ViewportStats {
    fn new() -> Self {
        Self {
            counts: Some((0, 0)),
            surface_submission: false,
        }
    }

    fn draw(&mut self, instances: u32) {
        if let Some((calls, total)) = self.counts {
            self.counts = calls.checked_add(1).zip(total.checked_add(instances));
            if self.counts.is_none() {
                log::error!("Studio viewport draw totals exceed the u32 reporting range");
            }
        }
    }
}

/// Built-in pixel-crisp `wgpu` scene & gizmo renderer targeting `ViewportRenderTarget`.
pub struct WgpuViewportRenderer {
    pipeline: wgpu::RenderPipeline,
    diamond_pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    atlas_sampler: wgpu::Sampler,
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buffer: wgpu::Buffer,
    max_quad_buffer_bytes: u64,
    instances: Vec<QuadInstance>,
    draw_runs: Vec<(Option<String>, Range<u32>)>,
    imports: imported::Cache,
    external_textures: HashMap<String, Option<ExternalTextureGpu>>,
    /// Reload bookkeeping for the `{scope}::{name}` entries of `external_textures`.
    external_probes: HashMap<String, ExternalProbe>,
    /// The project's `follower_*` sprites, kept until the disk shows a change.
    follower_stems: followers::FollowerStems,
    /// The project or scene the external textures were loaded for.
    external_scope: String,
    /// The light glow pass ([`VIEWPORT_GLOW_WGSL`]) and this frame's lights.
    glow: GlowPass,
    /// Built on the first game frame larger than the game's view.
    upscale: Option<UpscalePass>,
    /// The built-in atlas, kept for surface materials to copy from.
    atlas_texture: wgpu::Texture,
    /// Surface materials, shaded as the game shades them.
    surfaces: surfaces::Surfaces,
}

/// Draws the scene's point and spot lights as the exported game's `PostLights` pass does.
struct GlowPass {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    /// Lights `buffer` holds.
    capacity: u64,
    lights: Vec<LightInstance>,
}

/// Bytes of one [`LightInstance`].
const GLOW_INSTANCE_BYTES: u64 = 64;
const _: () = assert!(std::mem::size_of::<LightInstance>() == 64);

impl GlowPass {
    fn new(device: &wgpu::Device, uniform_buffer: &wgpu::Buffer) -> Self {
        let source = format!("{}\n{VIEWPORT_GLOW_WGSL}", engine_render::LIGHT_GLOW_WGSL);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("patina_studio_viewport_glow_shader"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("patina_studio_viewport_glow_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("patina_studio_viewport_glow_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("patina_studio_viewport_glow_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        const ADD: wgpu::BlendComponent = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("patina_studio_viewport_glow_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_glow"),
                buffers: &[Some(LightInstance::layout())],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_glow"),
                // The gamma-space view: the glow adds to the bytes, as the game's does.
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState {
                        color: ADD,
                        alpha: ADD,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        let capacity = 16;
        Self {
            pipeline,
            bind_group,
            buffer: Self::buffer(device, capacity),
            capacity,
            lights: Vec::new(),
        }
    }

    fn buffer(device: &wgpu::Device, capacity: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("patina_studio_viewport_glow_instances"),
            size: capacity.saturating_mul(GLOW_INSTANCE_BYTES),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Resolve each visible lamp from the same effective properties and projected
    /// position as its sprite. In Play these include temporary Inspector edits.
    fn gather_at(&mut self, values: &std::collections::BTreeMap<String, Value>, at: Vec2) {
        let point = values
            .get("engine.point_light2d")
            .and_then(|v| point_light(v).ok())
            .and_then(|l| ExtractedLight::point(&l, at));
        let spot = values
            .get("engine.spot_light2d")
            .and_then(|v| spot_light(v).ok())
            .and_then(|l| ExtractedLight::spot(&l, at, None));
        let global = engine_render::LightSettings::default().intensity;
        self.lights.extend(
            point
                .into_iter()
                .chain(spot)
                .map(|l| LightInstance::new(&l, global, 1)),
        );
    }

    /// Adds this frame's glow to `view` (the target's gamma-space view). More lights than a
    /// buffer can count are refused with a log line, none drawn, rather than cut short.
    fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        stats: &mut ViewportStats,
    ) {
        if self.lights.is_empty() {
            return;
        }
        let (Ok(count), Ok(wanted)) = (
            u32::try_from(self.lights.len()),
            u64::try_from(self.lights.len()),
        ) else {
            log::error!(
                "{} lights are more than the viewport can count",
                self.lights.len()
            );
            return;
        };
        if wanted > self.capacity {
            self.capacity = wanted.next_power_of_two();
            self.buffer = Self::buffer(device, self.capacity);
        }
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&self.lights));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("patina_studio_viewport_glow_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(0, self.buffer.slice(..wanted * GLOW_INSTANCE_BYTES));
        pass.draw(0..4, 0..count);
        stats.draw(count);
    }
}

impl WgpuViewportRenderer {
    /// Compiles the WGSL instanced sprite/tile pipeline and uploads `atlas` (`512×256` RGBA8).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, atlas: &StudioAtlasData) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("patina_studio_viewport_shader"),
            source: wgpu::ShaderSource::Wgsl(VIEWPORT_WGSL.into()),
        });

        let atlas_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("patina_studio_starter_atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &atlas_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ATLAS_W * 4),
                rows_per_image: Some(ATLAS_H),
            },
            wgpu::Extent3d {
                width: ATLAS_W,
                height: ATLAS_H,
                depth_or_array_layers: 1,
            },
        );
        let atlas_view = atlas_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("patina_studio_nearest_sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("patina_studio_viewport_uniforms"),
            contents: bytemuck::bytes_of(&ViewportUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("patina_studio_viewport_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("patina_studio_viewport_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&atlas_sampler),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("patina_studio_viewport_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let make_pipeline = |format, fragment: &'static str, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("patina_studio_viewport_pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: QUAD_INSTANCE_BYTES,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x2,
                            1 => Float32x2,
                            2 => Float32x2,
                            3 => Float32x2,
                            4 => Float32x4,
                            5 => Float32x4,
                        ],
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline = make_pipeline(
            ViewportRenderTarget::RENDER_FORMAT,
            "fs_main",
            wgpu::BlendState::ALPHA_BLENDING,
        );
        let diamond_pipeline = make_pipeline(
            wgpu::TextureFormat::Rgba8Unorm,
            "fs_game",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
        );

        let max_quad_buffer_bytes = device.limits().max_buffer_size;
        let instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("patina_studio_viewport_instances"),
            size: (16384 * QUAD_INSTANCE_BYTES).min(max_quad_buffer_bytes),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let glow = GlowPass::new(device, &uniform_buffer);
        Self {
            pipeline,
            diamond_pipeline,
            bgl,
            atlas_sampler,
            uniform_buffer,
            bind_group,
            instance_buffer,
            max_quad_buffer_bytes,
            instances: Vec::with_capacity(4096),
            draw_runs: Vec::with_capacity(16),
            imports: Default::default(),
            external_textures: HashMap::new(),
            external_probes: HashMap::new(),
            follower_stems: Default::default(),
            external_scope: String::new(),
            glow,
            upscale: None,
            atlas_texture: atlas_tex,
            surfaces: surfaces::Surfaces::default(),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn infer_project_root(studio: &StudioState) -> Option<PathBuf> {
        studio.files.project_root.clone().or_else(|| {
            studio.scene_path.exists().then(|| {
                crate::script_workspace::ScriptWorkspaceState::project_root_for_scene(
                    &studio.scene_path,
                )
            })
        })
    }

    #[cfg(target_family = "wasm")]
    fn infer_project_root(_studio: &StudioState) -> Option<PathBuf> {
        None
    }

    fn set_external_scope(&mut self, scope_prefix: &str) {
        if self.external_scope != scope_prefix {
            // Imported sprites and surface pages manage their own lifetimes.
            self.external_textures
                .retain(|k, _| k.starts_with("import/") || k.starts_with("surface::"));
            self.external_probes.clear();
            scope_prefix.clone_into(&mut self.external_scope);
        }
    }

    fn ensure_external_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        studio: &StudioState,
        stem_or_rel: &str,
    ) -> Option<String> {
        let root_opt = Self::infer_project_root(studio);
        #[cfg(not(target_family = "wasm"))]
        let scope_prefix = root_opt.as_ref().map_or_else(
            || studio.scene_path.display().to_string(),
            |r| r.display().to_string(),
        );
        #[cfg(target_family = "wasm")]
        let scope_prefix = String::from("wasm");

        self.set_external_scope(&scope_prefix);
        let key = format!("{scope_prefix}::{stem_or_rel}");
        if self.external_needs_load(&key) {
            #[cfg(not(target_family = "wasm"))]
            let resolved_file = {
                let scene_dir = studio.scene_path.parent().unwrap_or_else(|| Path::new("."));
                // A path the scene names is relative to its folder and may climb to the
                // project folder, never past it: a scene must not show files from elsewhere.
                let direct = root_opt.as_ref().and_then(|root| {
                    let base = scene_dir
                        .strip_prefix(root)
                        .ok()?
                        .to_string_lossy()
                        .replace('\\', "/");
                    let rel = engine_scene::project_path::resolve_rel(
                        &base,
                        &stem_or_rel.replace('\\', "/"),
                    )
                    .ok()?;
                    engine_scene::project_path::confined_join(root, &rel).ok()
                });
                if let Some(direct) = direct.filter(|p| p.is_file()) {
                    Some(direct)
                } else if let Some(ref root) = root_opt {
                    let norm = stem_or_rel.replace('\\', "/").to_ascii_lowercase();
                    let wants_hd = norm.contains("/hd/") || norm.contains("@2x");
                    find_external_png_in_project(root, stem_or_rel, wants_hd)
                } else {
                    None
                }
            };
            #[cfg(target_family = "wasm")]
            let resolved_file: Option<PathBuf> = {
                let _ = &root_opt;
                None
            };

            let read_at = std::time::SystemTime::now();
            let mut probe = ExternalProbe {
                files: Vec::new(),
                settled: true,
                missing: resolved_file.is_none(),
                checked: std::time::Instant::now(),
            };
            if let Some(png_path) = &resolved_file {
                probe.files = [png_path.clone(), png_path.with_extension("json")]
                    .into_iter()
                    .map(|p| {
                        let t = imported::stamp(&p);
                        (p, t)
                    })
                    .collect();
                probe.settled = imported::settled(&probe.files, read_at);
            }
            self.external_probes.insert(key.clone(), probe);
            let loaded = resolved_file.and_then(|png_path| {
                let max_side = device.limits().max_texture_dimension_2d;
                let (w, h, rgba) = decode_rgba_png(&png_path, max_side)?;
                let visible_foot_pivot = compute_region_foot_pivot(&rgba, w, h, 0, 0, w, h);
                let json_path = png_path.with_extension("json");
                // The PNG is inside the project; its sheet must be too, through any link.
                #[cfg(not(target_family = "wasm"))]
                let sheet_inside = root_opt.as_ref().is_some_and(|root| {
                    engine_scene::project_path::is_inside_project(root, &json_path)
                });
                #[cfg(target_family = "wasm")]
                let sheet_inside = false;
                let aseprite = sheet_inside
                    .then(|| std::fs::read_to_string(&json_path).ok())
                    .flatten()
                    .and_then(|raw| AsepriteSheetMeta::parse(&raw, &rgba, w, h));

                let mut uploaded = self.upload_external(
                    device,
                    queue,
                    engine_assets::ImageAsset {
                        width: w,
                        height: h,
                        rgba8: rgba,
                    },
                    visible_foot_pivot,
                    aseprite,
                )?;
                // Only Aseprite sheets sample the pixels again (per-frame pivots); everything
                // else needs just the GPU copy.
                if uploaded.aseprite.is_none() {
                    uploaded.rgba = Vec::new();
                }
                Some(uploaded)
            });
            self.external_textures.insert(key.clone(), loaded);
        }

        self.external_textures
            .get(&key)
            .and_then(|opt| opt.as_ref().map(|_| key))
    }

    /// Whether the external texture `key` must be (re)loaded: never loaded, its PNG or sheet
    /// changed on disk, or it was missing and is due to be looked for again.
    fn external_needs_load(&mut self, key: &str) -> bool {
        if !self.external_textures.contains_key(key) {
            return true;
        }
        let Some(probe) = self.external_probes.get_mut(key) else {
            return false;
        };
        let now = std::time::Instant::now();
        let every = if probe.missing {
            EXTERNAL_MISSING_RECHECK
        } else {
            EXTERNAL_RECHECK
        };
        if now.duration_since(probe.checked) < every {
            return false;
        }
        probe.checked = now;
        probe.missing || !probe.settled || probe.files.iter().any(|(p, t)| imported::stamp(p) != *t)
    }

    /// The quad pipeline's bind group drawing from `texture`.
    fn texture_bind_group(
        &self,
        device: &wgpu::Device,
        texture: &wgpu::Texture,
    ) -> wgpu::BindGroup {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("patina_external_texture_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.atlas_sampler),
                },
            ],
        })
    }

    /// Uploads `image` as a texture, or `None` with a warning when the device cannot hold a
    /// texture that size or the pixels do not fill it: wgpu would panic on either.
    fn upload_external(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        image: engine_assets::ImageAsset,
        visible_foot_pivot: Vec2,
        aseprite: Option<AsepriteSheetMeta>,
    ) -> Option<ExternalTextureGpu> {
        let engine_assets::ImageAsset {
            width: w,
            height: h,
            rgba8: rgba,
        } = image;
        let max_side = device.limits().max_texture_dimension_2d;
        if !(1..=max_side).contains(&w) || !(1..=max_side).contains(&h) {
            log::warn!(
                "viewport: a {w}x{h} image is not drawn; this GPU allows at most {max_side} \
                 pixels a side"
            );
            return None;
        }
        if rgba_len(w, h) != Some(rgba.len()) {
            log::warn!(
                "viewport: a {w}x{h} image is not drawn; it has {} bytes of pixels, not {w}x{h}x4",
                rgba.len()
            );
            return None;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("patina_external_texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let bg = self.texture_bind_group(device, &tex);
        Some(ExternalTextureGpu {
            texture: tex,
            bind_group: bg,
            width: w,
            height: h,
            rgba,
            visible_foot_pivot,
            aseprite,
        })
    }

    fn ensure_external_tileset(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        studio: &StudioState,
        rel_path: &str,
    ) -> Option<(String, u32, u32)> {
        let key = self.ensure_external_texture(device, queue, studio, rel_path)?;
        let tex = self.external_textures.get(&key)?.as_ref()?;
        Some((key, tex.width, tex.height))
    }

    /// Renders `studio` (authoring scene OR live `PreviewSession` world) into `target.render_view`.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &ViewportRenderTarget,
        studio: &StudioState,
        hovered_world: Option<Vec2>,
    ) {
        self.render_profiled(device, queue, encoder, target, studio, hovered_world, None);
    }

    /// Only the primary window passes markers and consumes these counters.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn render_profiled(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &ViewportRenderTarget,
        studio: &StudioState,
        hovered_world: Option<Vec2>,
        markers: Option<&Markers>,
    ) -> ViewportStats {
        self.render_internal(
            device,
            queue,
            encoder,
            target,
            studio,
            hovered_world,
            false,
            markers,
        )
    }

    /// Renders a pure game-camera frame (`hide_editor_chrome = true`) into a standalone `width × height`
    /// gamma `Rgba8Unorm` texture for pixel-exact Edit / Play / Game parity verification. As the
    /// exported player does, it draws the game's [`GAME_VIEW_PX`] view at `1×`, then upscales it
    /// nearest by [`game_frame_zoom`]: a `640 × 360` frame is the `320 × 180` frame at `2×`.
    pub fn render_game_frame_to_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        studio: &StudioState,
        width: u32,
        height: u32,
    ) -> wgpu::Texture {
        let size = glam::UVec2::new(width, height);
        let zoom = game_frame_zoom(size);
        // Whole source texels cover the frame; any overhang is under one zoom step.
        let inner = glam::UVec2::new(width.div_ceil(zoom), height.div_ceil(zoom));
        let (texture, scene, render_view, egui_view) =
            create_viewport_texture_and_views(device, inner.x, inner.y);
        let dummy_target = ViewportRenderTarget {
            texture,
            render_view,
            egui_view,
            egui_texture_id: egui::TextureId::default(),
            width: inner.x,
            height: inner.y,
            scene,
            render_scale: 1.0,
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("patina_studio_game_frame_parity_encoder"),
        });
        self.render_internal(
            device,
            queue,
            &mut encoder,
            &dummy_target,
            studio,
            None,
            true,
            None,
        );
        if zoom == 1 {
            queue.submit(std::iter::once(encoder.finish()));
            return dummy_target.texture;
        }
        let frame = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("patina_studio_game_frame_upscaled"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = frame.create_view(&Default::default());
        let pad = (inner * zoom - size) / 2;
        self.upscale
            .get_or_insert_with(|| UpscalePass::new(device))
            .encode(
                device,
                &mut encoder,
                &dummy_target.egui_view,
                &view,
                zoom,
                pad,
            );
        queue.submit(std::iter::once(encoder.finish()));
        frame
    }

    #[expect(clippy::too_many_arguments)]
    fn render_internal(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &ViewportRenderTarget,
        studio: &StudioState,
        hovered_world: Option<Vec2>,
        hide_editor_chrome: bool,
        markers: Option<&Markers>,
    ) -> ViewportStats {
        self.imports.begin(&mut self.external_textures);
        self.follower_stems.begin_frame();
        self.instances.clear();
        self.draw_runs.clear();
        let destruction_art = self.prepare_destruction_art(device, queue, studio);

        let vp_size = Vec2::new(target.width as f32, target.height as f32);
        let ts = studio.doc.tile_size.max(1) as f32;
        let game_projection = studio.game_projection();
        let projection = if hide_editor_chrome {
            game_projection
        } else {
            studio.camera().projection
        };
        let is_iso = projection == GridProjection::Isometric2to1;
        // A temporary isometric grid on an orthogonal game keeps its schematic overlay.
        let diamond_map = game_projection == GridProjection::Isometric2to1;
        let diamond = is_iso && diamond_map;
        // Panel pixels per world pixel: chrome (outlines, handles, grid lines) is sized in
        // these, so it keeps its look on a texture shrunk to the device's limit.
        let chrome_zoom = if hide_editor_chrome {
            // The game's own scale; `render_game_frame_to_texture` upscales the result.
            1.0
        } else {
            studio.camera().effective_px_scale().max(0.25)
        };
        // Texture pixels per world pixel, which places everything drawn.
        let zoom = chrome_zoom * target.render_scale;
        let active_cam_center = if hide_editor_chrome {
            game_frame_center(studio)
        } else {
            studio.camera().center_world
        };

        let cell_bounds = |ts: f32| {
            if is_iso {
                let half = vp_size * 0.5 / zoom;
                let (min_l, max_l) =
                    projection.logical_bounds(active_cam_center - half, active_cam_center + half);
                (
                    (min_l / ts)
                        .floor()
                        .as_ivec2()
                        .saturating_sub(IVec2::splat(2)),
                    (max_l / ts)
                        .ceil()
                        .as_ivec2()
                        .saturating_add(IVec2::splat(2)),
                )
            } else {
                let half_world = (vp_size * 0.5) / zoom + Vec2::splat(ts * 2.0);
                let world_min = active_cam_center - half_world;
                let world_max = active_cam_center + half_world;
                (
                    (world_min / ts)
                        .floor()
                        .as_ivec2()
                        .saturating_sub(IVec2::ONE),
                    (world_max / ts)
                        .ceil()
                        .as_ivec2()
                        .saturating_add(IVec2::ONE),
                )
            }
        };
        let (view_min, view_max) = cell_bounds(ts);
        let grid = studio.doc.tile_size.max(1);
        let paint = studio.grid_for(&studio.active_layer);
        let paint_size = paint.size();
        let local_cells = |layer: LayerGrid| {
            let (lo, hi) = if layer.cell_px == grid {
                (view_min, view_max)
            } else {
                cell_bounds(layer.size())
            };
            diamond::local_cells(lo, hi, layer.origin, layer.cell_px)
        };

        let cell_box_at = |logical_min: Vec2, ts: f32| -> (Vec2, Vec2, f32) {
            if is_iso {
                let top_center = projection.to_view(logical_min);
                (
                    Vec2::new(top_center.x - ts * 0.5, top_center.y),
                    Vec2::new(ts, ts * 0.5),
                    if diamond { diamond::AFFINE } else { 1.0 },
                )
            } else {
                (logical_min, Vec2::splat(ts), 0.0)
            }
        };

        let layer_box = |cell, layer: LayerGrid| cell_box_at(layer.min(cell), layer.size());
        let tile_box = |tx: i32, ty: i32| layer_box(IVec2::new(tx, ty), paint);

        // 1. Subtle studio dot-matrix canvas outside painted tiles (`map-workspace-dark`).
        if !hide_editor_chrome && studio.pie.is_none() && !is_iso {
            let dot_col = match studio.theme {
                StudioTheme::PatinaDark => srgb_u8_to_linear([36, 42, 46, 255]),
                StudioTheme::PatinaLight => srgb_u8_to_linear([176, 184, 188, 255]),
            };
            let dot_sz = (2.0 / chrome_zoom).max(1.0);
            let (first, last) = local_cells(paint);
            for ty in first.y..=last.y {
                for tx in first.x..=last.x {
                    self.push_solid_rect(
                        paint.min(IVec2::new(tx, ty)),
                        Vec2::splat(dot_sz),
                        dot_col,
                    );
                }
            }
        }

        // Unified entity collector so Studio Edit and Studio Play (`PreviewSession`) resolve IDENTICAL sprites/props!
        let mut live_positions: HashMap<engine_scene::SceneEntityId, Vec2> = HashMap::new();
        let mut live_linear = HashMap::new();
        let mut extra_pie_actors: Vec<Vec2> = Vec::new();
        let live_frames = studio
            .pie
            .as_ref()
            .map(crate::state::LivePieRuntime::sprite_frames)
            .unwrap_or_default();
        if let Some(pie) = &studio.pie {
            let w = pie.session.world();
            for (e, tf) in w.query::<(Entity, &Transform)>().iter() {
                let p = tf.position.truncate();
                if let Some(&sid) = pie.session.map.ecs_to_scene.get(&e) {
                    live_positions.insert(sid, p);
                    if diamond {
                        let m = pie.display_transform(e, *tf).compute_matrix();
                        live_linear.insert(
                            sid,
                            Mat2::from_cols(
                                m.x_axis.truncate().truncate(),
                                m.y_axis.truncate().truncate(),
                            ),
                        );
                    }
                } else if !diamond_map && w.get::<&PlayerSpawn>(e).is_ok() {
                    extra_pie_actors.push(p);
                }
            }
        }

        self.glow.lights.clear();
        // Resolve each prefab and its live overrides once per frame. Tile filters
        // and shared depth anchors need a full pass before drawing any sprites.
        let mut visible_entities = Vec::with_capacity(studio.doc.entities.len());

        // Resolve surface bindings alongside the shared sorting anchors, before the tile pass.
        // Iteration is in scene ID order. Validation and export refuse a second map filter.
        let mut surface_materials: HashMap<
            engine_scene::SceneEntityId,
            (MaterialInstance2d, TileSurfaceFilter),
        > = HashMap::new();
        let mut painted_owner = None;
        // Use the fixed-width runtime fields in both passes, so invalid authoring values
        // cannot wrap into another group's ID or layer.
        let sorting_group = |id: engine_scene::SceneEntityId, raw: &Value| {
            engine_core::SortingGroup::deserialize(raw)
                .inspect_err(|e| {
                    log::warn!("Invalid engine.sorting_group on scene entity {}: {e}", id.0)
                })
                .ok()
        };
        // Resolve deterministic shared SortingGroup anchors (lowest SceneEntityId per group_id).
        let mut shared_group_anchors: std::collections::BTreeMap<
            u32,
            engine_render::SpriteSortKey,
        > = std::collections::BTreeMap::new();
        for &id in studio.doc.entities.keys() {
            let Ok(resolved) = studio.resolve_effective_components(id) else {
                continue;
            };
            let visible = resolved
                .get("engine.visibility")
                .and_then(|v| v.get("visible"))
                .and_then(Value::as_bool)
                .unwrap_or(true);
            if !visible {
                continue;
            }
            let pos = live_positions
                .get(&id)
                .copied()
                .unwrap_or_else(|| extract_xy(&resolved));
            self.glow.gather_at(&resolved, projection.to_view(pos));
            if let Some(raw) = resolved.get(engine_scene::material::COMPONENT)
                && let Ok(instance) = MaterialInstance2d::deserialize(raw)
                && !instance.material.is_empty()
                && let Some(filter) = resolved
                    .get(engine_scene::material::TILE_FILTER)
                    .map_or(Some(TileSurfaceFilter::default()), |value| {
                        TileSurfaceFilter::deserialize(value).ok()
                    })
            {
                if filter.target == TileFilterTarget::PaintedMap {
                    painted_owner.get_or_insert(id);
                }
                surface_materials.insert(id, (instance, filter));
            }
            let depth =
                diamond.then(|| engine_sprite::project::DiamondDepth::new(&resolved, pos, ts));
            if let Some(depth) = &depth {
                if let Some((group, anchor)) = depth.shared_anchor() {
                    shared_group_anchors.entry(group).or_insert(anchor);
                }
            } else if let Some(group) = resolved
                .get("engine.sorting_group")
                .and_then(|sg| sorting_group(id, sg))
                && group.group_id != 0
                && !shared_group_anchors.contains_key(&group.group_id)
            {
                let foot_off = resolved
                    .get("engine.ysort")
                    .and_then(|y| y.get("foot_offset_y"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32;
                let elev = resolved
                    .get("engine.ysort")
                    .and_then(|y| y.get("elevation"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32;
                shared_group_anchors.insert(
                    group.group_id,
                    engine_render::SpriteSortKey::from_parts(
                        group.layer.0,
                        elev,
                        pos.y + foot_off,
                        group.order,
                    ),
                );
            }
            visible_entities.push((id, resolved, pos, depth));
        }

        let project_root = std::cell::LazyCell::new(|| Self::infer_project_root(studio));
        let mut shading = self.begin_surfaces(markers);
        let surface_root = if surface_materials.is_empty() {
            None
        } else {
            project_root.as_deref()
        };
        let painted = painted_owner
            .and_then(|id| surface_materials.get(&id))
            .zip(surface_root);

        // Ground, Decor and imported layers share cell numbering and shading. Keep the
        // original draw order and use starter art only when there is no external image.
        let mut draw_own_tileset = |renderer: &mut Self, layer: &engine_scene::TileLayerDoc| {
            let Some((key, width, height)) = layer
                .tileset_rel_path
                .as_deref()
                .and_then(|rel| renderer.ensure_external_tileset(device, queue, studio, rel))
            else {
                return false;
            };
            let binding = painted.filter(|((_, filter), _)| {
                layer.visible
                    && layer.kind != engine_scene::SceneLayerKind::IntGrid
                    && !filter.layer.trim().is_empty()
                    && filter.layer == layer.name
            });
            let mut atlas = studio.grid_for(&layer.name);
            // Orthogonal own tilesets also draw at their imported offset.
            atlas.origin = IVec2::from(layer.px_offset);
            let (first, last) = local_cells(atlas);

            // Tiles repeated in this layer share the same shaded image cell. Resolve the
            // material and its page once per distinct selected cell this frame.
            let mut pages = HashMap::new();
            for ty in first.y..=last.y {
                for tx in first.x..=last.x {
                    let cell = IVec2::new(tx, ty);
                    let Some(id) = layer.get_atlas_tile(cell) else {
                        continue;
                    };
                    let Some(uv) = AtlasUv::tileset_cell(id, atlas.cell_px, width, height) else {
                        continue;
                    };
                    let shaded = if let Some(((instance, filter), root)) = binding
                        && i32::try_from(id).is_ok_and(|tile| filter.matches(&layer.name, tile))
                    {
                        pages
                            .entry(id)
                            .or_insert_with(|| {
                                renderer.shade_quad(
                                    device,
                                    queue,
                                    &mut shading,
                                    root,
                                    instance,
                                    Some(&key),
                                    &uv,
                                )
                            })
                            .as_deref()
                    } else {
                        None
                    };
                    let (bmin, bsize, mode) = layer_box(cell, atlas);
                    renderer.push_uv_shaped_with_atlas(
                        Some(shaded.unwrap_or(&key)),
                        bmin,
                        bsize,
                        uv,
                        [1.0; 4],
                        mode,
                    );
                }
            }
            true
        };

        // 2. Render visible Ground and Decor tile layers (with seamless 4-corner Wang autotiling or external 1x atlas!).
        let (map_min, map_max) = studio.painted_map_tile_bounds();
        let wang_limits = |first: IVec2, last: IVec2| {
            // A Wang quad samples the next row and column as well as its origin.
            (
                first.saturating_sub(IVec2::ONE).max(map_min),
                last.min(map_max.saturating_sub(IVec2::ONE).max(map_min)),
            )
        };
        let hidden = studio.layer_flags().hidden;
        // `index` is the layer's place in scene order, `None` past the eye's cap.
        let visible = |layer: &engine_scene::TileLayerDoc, index: Option<u32>| {
            // Match the game's starter and own-tileset passes. Collision is
            // drawn separately below. Layer eyes belong to the Edit viewport.
            let art = layer.visible && layer.kind != engine_scene::SceneLayerKind::IntGrid;
            if hide_editor_chrome || studio.pie.is_some() {
                return art;
            }
            let eye = !index.is_some_and(|i| hidden.contains(i));
            // Orthogonal editing can show imported logic as schematic tiles.
            eye && (!diamond_map || art)
        };
        let index_of = |name| engine_scene::viewport::layers::layer_index(&studio.doc, name);
        if let Some(ground) = studio.doc.layer("Ground")
            && visible(ground, index_of("Ground"))
            && !draw_own_tileset(self, ground)
        {
            let layout = studio.grid_for(&ground.name);
            let (first, last) = local_cells(layout);
            let (wang_min, wang_max) = wang_limits(first, last);
            let uses_studio_wang = ground.tileset_rel_path.is_none();
            for ty in first.y..=last.y {
                for tx in first.x..=last.x {
                    let tid = ground.get_tile(IVec2::new(tx, ty));
                    if tid <= 0 {
                        continue;
                    }
                    let (bmin, bsize, mode) = layer_box(IVec2::new(tx, ty), layout);
                    let safe_tid = if tid > 7 {
                        ((tid - 1).rem_euclid(7)) + 1
                    } else {
                        tid
                    };
                    let uv = match safe_tid {
                        1 | 3 if uses_studio_wang => atlas_uvs::tall_variant(6),
                        2 => atlas_uvs::tall_variant(12),
                        other => atlas_uvs::palette_tile(other),
                    };
                    self.push_uv_shaped(bmin, bsize, uv, [1.0, 1.0, 1.0, 1.0], mode);
                }
            }

            if uses_studio_wang {
                for ty in wang_min.y..=wang_max.y {
                    for tx in wang_min.x..=wang_max.x {
                        let mask = wang_mask(tx, ty, |cell| ground.get_tile(cell) == 3);
                        if mask == 0 {
                            continue;
                        }
                        let variant = PATH_WANG_BY_CORNERS[mask];
                        let dual_logical =
                            Vec2::new((tx as f32 + 0.5) * ts, (ty as f32 + 0.5) * ts);
                        let (bmin, bsize, mode) =
                            cell_box_at(dual_logical + layout.origin.as_vec2(), ts);
                        self.push_uv_shaped(
                            bmin,
                            bsize,
                            AtlasUv::from_rect(engine_scene::starter::path_variant_rect(variant)),
                            [1.0, 1.0, 1.0, 1.0],
                            mode,
                        );
                    }
                }
            }
        }

        if let Some(decor) = studio.doc.layer("Decor")
            && visible(decor, index_of("Decor"))
            && !draw_own_tileset(self, decor)
        {
            let layout = studio.grid_for(&decor.name);
            let (first, last) = local_cells(layout);
            let (wang_min, wang_max) = wang_limits(first, last);
            for ty in wang_min.y..=wang_max.y {
                for tx in wang_min.x..=wang_max.x {
                    let mask = wang_mask(tx, ty, |cell| decor.get_tile(cell) == 2);
                    if mask == 0 {
                        continue;
                    }
                    let variant = TALL_WANG_BY_CORNERS[mask];
                    let dual_logical = Vec2::new((tx as f32 + 0.5) * ts, (ty as f32 + 0.5) * ts);
                    let (bmin, bsize, mode) =
                        cell_box_at(dual_logical + layout.origin.as_vec2(), ts);
                    self.push_uv_shaped(
                        bmin,
                        bsize,
                        AtlasUv::from_rect(engine_scene::starter::tall_keyed_variant_rect(variant)),
                        [1.0, 1.0, 1.0, 1.0],
                        mode,
                    );
                }
            }

            for ty in first.y..=last.y {
                for tx in first.x..=last.x {
                    let tid = decor.get_tile(IVec2::new(tx, ty));
                    if tid <= 0 || tid == 2 {
                        continue;
                    }
                    let safe_tid = if tid > 7 {
                        ((tid - 1).rem_euclid(7)) + 1
                    } else {
                        tid
                    };
                    let (bmin, bsize, mode) = layer_box(IVec2::new(tx, ty), layout);
                    self.push_uv_shaped(
                        bmin,
                        bsize,
                        atlas_uvs::palette_tile(safe_tid),
                        [1.0, 1.0, 1.0, 1.0],
                        mode,
                    );
                }
            }
        }

        // Render any additional imported tile layers (`Terrain`, `Tufts`, `Flowers`, etc.) when visible.
        for (at, extra_layer) in studio.doc.tile_layers.iter().enumerate() {
            if matches!(extra_layer.name.as_str(), "Ground" | "Decor" | "Collision") {
                continue;
            }
            // A later layer sharing a name follows the first one's eye, as the panel shows it.
            let index = engine_scene::viewport::layers::view_index(&studio.doc, at);
            if !visible(extra_layer, index) || draw_own_tileset(self, extra_layer) {
                continue;
            }
            let layout = studio.grid_for(&extra_layer.name);
            let (first, last) = local_cells(layout);
            for ty in first.y..=last.y {
                for tx in first.x..=last.x {
                    let tid = extra_layer.get_tile(IVec2::new(tx, ty));
                    if tid <= 0 {
                        continue;
                    }
                    let (bmin, bsize, mode) = layer_box(IVec2::new(tx, ty), layout);
                    let mapped_palette = ((tid - 1).rem_euclid(7)) + 1;
                    self.push_uv_shaped(
                        bmin,
                        bsize,
                        atlas_uvs::palette_tile(mapped_palette),
                        [1.0; 4],
                        mode,
                    );
                }
            }
        }

        // 3. Keep Edit collision feedback above every painted layer, including opaque imports.
        for col_layer in studio.doc.tile_layers.iter().filter(|layer| {
            if hide_editor_chrome || studio.pie.is_some() {
                return false;
            }
            let active = studio.active_layer == layer.name;
            if layer.name == "Collision" {
                // Painting needs feedback even when the shared overlay is off.
                active || studio.camera().show_collision
            } else {
                diamond_map && layer.kind == engine_scene::SceneLayerKind::IntGrid && active
            }
        }) {
            let logic = studio.grid_for(&col_layer.name);
            let (first, last) = local_cells(logic);
            for ty in first.y..=last.y {
                for tx in first.x..=last.x {
                    let cval = col_layer.get_tile(IVec2::new(tx, ty));
                    if cval != 0 {
                        let (bmin, bsize, mode) = layer_box(IVec2::new(tx, ty), logic);
                        let uv = if col_layer.kind == engine_scene::SceneLayerKind::IntGrid {
                            match cval {
                                2 => atlas_uvs::palette_tile(2),
                                3 => atlas_uvs::palette_tile(5),
                                _ => atlas_uvs::palette_tile(8),
                            }
                        } else {
                            atlas_uvs::palette_tile(8)
                        };
                        self.push_uv_shaped(bmin, bsize, uv, [1.0, 1.0, 1.0, 0.85], mode);
                    }
                }
            }
        }

        // 4. Crisp tile grid lines over the map bounds (Edit mode).
        if !hide_editor_chrome && studio.camera().show_grid && studio.pie.is_none() {
            // A finer collision grid can cover many more cells than the
            // visual map. Bound its grid lines in its own coordinates.
            let (map_min, map_max) = if diamond_map
                && (paint.cell_px != grid || paint.origin != IVec2::ZERO)
                && let Some((min, max)) =
                    engine_scene::starter::game_bounds_px(&studio.doc, game_projection)
            {
                // Grid lines to draw, not cells to edit: both ends saturate alike.
                let first = ((min - paint.origin.as_vec2()) / paint_size)
                    .floor()
                    .as_ivec2();
                let end = ((max - paint.origin.as_vec2()) / paint_size)
                    .ceil()
                    .as_ivec2();
                (first, end.saturating_sub(IVec2::ONE))
            } else {
                (map_min, map_max)
            };
            if is_iso {
                let (first, last) = local_cells(paint);
                let first = map_min.max(first);
                let last = map_max.min(last);
                let grid_col = srgb_u8_to_linear([36, 68, 44, 72]);
                for ty in first.y..=last.y {
                    for tx in first.x..=last.x {
                        let (bmin, bsize, _) = tile_box(tx, ty);
                        self.push_solid_rect_shaped(bmin, bsize, grid_col, 2.0);
                    }
                }
            } else {
                // At i32::MAX even a whole tile disappears if its world
                // position is rounded to f32 before subtracting the camera.
                // Match the flat view's three guard cells in wider arithmetic.
                let center = active_cam_center.as_dvec2() - paint.origin.as_dvec2();
                let tile = f64::from(paint.cell_px);
                let half = vp_size.as_dvec2() * 0.5 / f64::from(zoom);
                let pad = glam::DVec2::splat(3.);
                let first = map_min
                    .as_i64vec2()
                    .max((((center - half) / tile).floor() - pad).as_i64vec2());
                let outer = map_max.as_i64vec2() + glam::I64Vec2::ONE;
                let last = outer.min((((center + half) / tile).ceil() + pad).as_i64vec2());
                if first.cmple(last).all() {
                    // The intersection bounds all coordinates to i32::MIN
                    // through i32::MAX + 1, exactly representable in f64.
                    let span = ((last - first).as_dvec2() * tile).as_vec2();
                    let line_w = (1.0 / chrome_zoom).max(0.5);
                    let grid_col = srgb_u8_to_linear([24, 52, 28, 48]);
                    let start = self.instances.len();
                    for x in first.x..=last.x {
                        let at = glam::I64Vec2::new(x, first.y);
                        self.push_solid_rect(
                            (at.as_dvec2() * tile - center).as_vec2(),
                            Vec2::new(line_w, span.y),
                            grid_col,
                        );
                    }
                    for y in first.y..=last.y {
                        let at = glam::I64Vec2::new(first.x, y);
                        self.push_solid_rect(
                            (at.as_dvec2() * tile - center).as_vec2(),
                            Vec2::new(span.x, line_w),
                            grid_col,
                        );
                    }
                    for line in &mut self.instances[start..] {
                        line.shape_flags[2] = 1.0;
                    }
                }
            }
        }

        // 5. Collect and Y-sort entities across passes (`shadow`, `ground`, `ysort`, `overhead`, `pin`).
        enum EntityVisual {
            Quad {
                atlas_key: Option<String>,
                draw_min: Vec2,
                draw_size: Vec2,
                uv: AtlasUv,
                tint: [f32; 4],
                axes: Option<Mat2>,
            },
            TriggerZone {
                rect_min: Vec2,
                rect_size: Vec2,
            },
            NonCharacterPin {
                color_rgba: [u8; 4],
                missing_warning: bool,
            },
            ArtPiece {
                atlas_key: String,
                draw_min: Vec2,
                draw_size: Vec2,
                rotation: f32,
                uv: AtlasUv,
                tint: [f32; 4],
            },
        }

        struct DrawableEntity {
            scene_id: Option<engine_scene::SceneEntityId>,
            foot_pos: Vec2,
            layer_pass: i32, // -1 = shadow, 0 = ground, 1 = ysort actors/props, 2 = overhead/pins
            sort_override: Option<engine_render::SpriteSortKey>,
            visual: EntityVisual,
        }

        impl FromShadowQuad for DrawableEntity {
            fn from_shadow_quad(
                atlas_key: String,
                foot_pos: Vec2,
                draw_min: Vec2,
                draw_size: Vec2,
                uv: AtlasUv,
            ) -> Self {
                Self {
                    scene_id: None,
                    foot_pos,
                    layer_pass: -1,
                    sort_override: None,
                    visual: EntityVisual::Quad {
                        atlas_key: Some(atlas_key),
                        draw_min,
                        draw_size,
                        uv,
                        tint: [1.0, 1.0, 1.0, 1.0],
                        axes: None,
                    },
                }
            }
        }

        let anim_ms = studio
            .pie
            .as_ref()
            .map(crate::state::LivePieRuntime::animation_ms);
        let mut drawables: Vec<DrawableEntity> = Vec::new();
        // Indices in `drawables` of tilemap tiles that their entity's filter leaves unshaded.
        let mut unfiltered_tiles: HashSet<usize> = HashSet::new();

        let compute_sort_override = |id: engine_scene::SceneEntityId,
                                     resolved: &std::collections::BTreeMap<String, Value>,
                                     pos: Vec2|
         -> Option<engine_render::SpriteSortKey> {
            let has_explicit = resolved.contains_key("engine.sorting_group")
                || resolved.contains_key("engine.render_layer")
                || resolved.contains_key("engine.ysort");
            if !has_explicit {
                return None;
            }
            let layer = i16::try_from(
                resolved
                    .get("engine.render_layer")
                    .and_then(|v| v.get("layer"))
                    .and_then(Value::as_i64)
                    .unwrap_or(0),
            )
            .ok()?;
            let foot_off = resolved
                .get("engine.ysort")
                .and_then(|v| v.get("foot_offset_y"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32;
            let elev = resolved
                .get("engine.ysort")
                .and_then(|v| v.get("elevation"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0) as f32;
            let z_bias = i16::try_from(
                resolved
                    .get("engine.ysort")
                    .and_then(|v| v.get("z_bias"))
                    .and_then(Value::as_i64)
                    .unwrap_or(0),
            )
            .ok()?;
            let inner =
                engine_render::SpriteSortKey::from_parts(layer, elev, pos.y + foot_off, z_bias);
            if let Some(sg) = resolved.get("engine.sorting_group") {
                let group = sorting_group(id, sg)?;
                let group_id = group.group_id;
                let token = if group_id != 0 {
                    u64::from(group_id)
                } else {
                    (1u64 << 63) | id.0
                };
                let outer = if group_id != 0 && group.sort_at_root {
                    shared_group_anchors
                        .get(&group_id)
                        .copied()
                        .unwrap_or(inner)
                } else {
                    engine_render::SpriteSortKey::from_parts(
                        group.layer.0,
                        elev,
                        pos.y + foot_off,
                        group.order,
                    )
                };
                Some(engine_render::SpriteSortKey::in_group(outer, token, inner))
            } else {
                Some(inner)
            }
        };

        let mut particle_previews: Vec<(
            engine_scene::SceneEntityId,
            Vec2,
            engine_core::ParticleEmitterConfig2d,
        )> = Vec::new();
        let mut audio_gizmos: Vec<(
            engine_scene::SceneEntityId,
            Vec2,
            engine_core::AudioEmitterConfig2d,
        )> = Vec::new();

        for (id, resolved, pos, depth) in visible_entities {
            if !(diamond && studio.pie.is_some())
                && let Some(raw_particles) = resolved.get(engine_scene::particles::COMPONENT)
                && let Ok(cfg) = engine_core::ParticleEmitterConfig2d::deserialize(raw_particles)
                && cfg.enabled
                && cfg.validate().is_ok()
            {
                particle_previews.push((id, pos, cfg));
            }
            if !hide_editor_chrome
                && studio.pie.is_none()
                && studio.selected_entity == Some(id)
                && let Some(raw_audio) = resolved.get(engine_scene::audio_emitter::COMPONENT)
                && let Ok(cfg) = engine_core::AudioEmitterConfig2d::deserialize(raw_audio)
                && cfg.enabled
                && cfg.validate().is_ok()
            {
                audio_gizmos.push((id, pos, cfg));
            }
            let sort_override = match depth {
                Some(d) => Some(d.sort_key(id, &shared_group_anchors)),
                None => compute_sort_override(id, &resolved, pos),
            };
            let linear = std::cell::LazyCell::new(|| {
                live_linear
                    .get(&id)
                    .copied()
                    .unwrap_or_else(|| diamond::linear(resolved.get("engine.transform")))
            });
            // Mask writes and sprite colour are independent. In a projected
            // game, use the same colour decision as the picker, after collecting
            // the lamp, particle and audio effects attached to this entity.
            let sprite_mask_edit_tint = if diamond_map {
                if !engine_sprite::project::diamond::draws_color(&resolved) {
                    continue;
                }
                None
            } else {
                resolved.get("engine.sprite_mask").and_then(|m| {
                    let enabled = m.get("enabled").and_then(Value::as_bool).unwrap_or(true);
                    let draw_sprite = m
                        .get("draw_sprite")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    if enabled && !draw_sprite {
                        Some([0.55f32, 0.85, 1.0, 0.42])
                    } else {
                        None
                    }
                })
            };
            if sprite_mask_edit_tint.is_some() && (hide_editor_chrome || studio.pie.is_some()) {
                continue;
            }

            // A destructible with art is drawn piece by piece in Play, not as its whole sprite.
            if !is_iso && let Some(pieces) = destruction_art.get(&id.0) {
                for p in pieces {
                    drawables.push(DrawableEntity {
                        scene_id: Some(id),
                        foot_pos: pos,
                        layer_pass: 1,
                        sort_override,
                        visual: EntityVisual::ArtPiece {
                            atlas_key: p.key.clone(),
                            draw_min: p.min,
                            draw_size: p.size,
                            rotation: p.rotation,
                            uv: p.uv,
                            tint: p.tint,
                        },
                    });
                }
                continue;
            }
            if let Some(reference) = imported::Reference::from_components(&resolved) {
                let view = projection.to_view(pos);
                let scale = resolved
                    .get("engine.transform")
                    .and_then(|t| t["scale_xy"].as_array())
                    .map_or(Vec2::ONE, |v| {
                        Vec2::new(
                            v.first().and_then(Value::as_f64).unwrap_or(1.) as f32,
                            v.get(1).and_then(Value::as_f64).unwrap_or(1.) as f32,
                        )
                    });
                if let Some(root) = project_root.as_deref() {
                    self.prepare_import(device, queue, root, &reference);
                    if let Some(pieces) = self.imports.draw(
                        root,
                        &reference,
                        anim_ms.unwrap_or(0),
                        live_frames.get(&id).copied(),
                    ) {
                        for draw in pieces {
                            let size = glam::UVec2::from(draw.uv.px_size).as_vec2();
                            let draw_size = size * scale * draw.density_scale;
                            let (minimum, axes) = if diamond {
                                let (origin, axes) = if reference.tiles() {
                                    diamond::tile(pos, *linear, draw.offset, size)
                                } else {
                                    diamond::billboard(
                                        view,
                                        *linear,
                                        draw.offset,
                                        size * draw.density_scale,
                                    )
                                };
                                let (lo, span) = diamond::extent(origin, axes);
                                let half = vp_size * 0.5 / zoom;
                                if (lo + span).cmplt(active_cam_center - half).any()
                                    || lo.cmpgt(active_cam_center + half).any()
                                {
                                    continue;
                                }
                                (origin, Some(axes))
                            } else {
                                let minimum = (view + draw.offset * scale).round();
                                if (minimum.x + draw_size.x
                                    < active_cam_center.x - vp_size.x / zoom
                                    || minimum.x > active_cam_center.x + vp_size.x / zoom)
                                    && !is_iso
                                {
                                    continue;
                                }
                                (minimum, None)
                            };
                            if let (Some((layer, tile)), Some((_, filter))) =
                                (&draw.tile, surface_materials.get(&id))
                                && (filter.target != TileFilterTarget::Entity
                                    || !filter.matches(layer, *tile))
                            {
                                unfiltered_tiles.insert(drawables.len());
                            }
                            drawables.push(DrawableEntity {
                                scene_id: Some(id),
                                foot_pos: pos,
                                layer_pass: if reference.tiles() { 0 } else { 1 },
                                sort_override,
                                visual: EntityVisual::Quad {
                                    atlas_key: Some(draw.texture.clone()),
                                    draw_min: minimum,
                                    draw_size,
                                    uv: draw.uv,
                                    tint: sprite_mask_edit_tint
                                        .map_or([1., 1., 1., draw.alpha], |m| {
                                            [m[0], m[1], m[2], m[3] * draw.alpha]
                                        }),
                                    axes,
                                },
                            });
                        }
                        continue;
                    }
                }
                if !hide_editor_chrome {
                    drawables.push(DrawableEntity {
                        scene_id: Some(id),
                        foot_pos: pos,
                        layer_pass: 1,
                        sort_override,
                        visual: EntityVisual::NonCharacterPin {
                            color_rgba: [225, 82, 74, 255],
                            missing_warning: true,
                        },
                    });
                }
                continue;
            }
            if let Some(ldtk_ent) = resolved.get("engine.ldtk_entity") {
                let ident = ldtk_ent
                    .get("identifier")
                    .and_then(Value::as_str)
                    .unwrap_or("Entity");
                let pivot_arr = ldtk_ent.get("pivot").and_then(Value::as_array);
                let ldtk_piv = Vec2::new(
                    pivot_arr
                        .and_then(|a| a.first())
                        .and_then(Value::as_f64)
                        .unwrap_or(0.5) as f32,
                    pivot_arr
                        .and_then(|a| a.get(1))
                        .and_then(Value::as_f64)
                        .unwrap_or(1.0) as f32,
                );
                let fields = ldtk_ent.get("fields");

                // 5a. Portal / Area Trigger Zone: invisible during Play & parity capture; clean non-character outline in Edit!
                if ident.eq_ignore_ascii_case("Portal")
                    || fields.and_then(|f| f.get("target_area")).is_some()
                {
                    if studio.pie.is_none() && !hide_editor_chrome {
                        let span = fields
                            .and_then(|f| f.get("span_tiles"))
                            .and_then(Value::as_array);
                        let sw = span
                            .and_then(|a| a.first())
                            .and_then(Value::as_f64)
                            .unwrap_or(1.0)
                            .max(1.0) as f32
                            * ts;
                        let sh = span
                            .and_then(|a| a.get(1))
                            .and_then(Value::as_f64)
                            .unwrap_or(1.0)
                            .max(1.0) as f32
                            * ts;
                        let rmin = Vec2::new(pos.x - sw * ldtk_piv.x, pos.y - sh * ldtk_piv.y);
                        drawables.push(DrawableEntity {
                            scene_id: Some(id),
                            foot_pos: pos,
                            layer_pass: 0,
                            sort_override,
                            visual: EntityVisual::TriggerZone {
                                rect_min: rmin,
                                rect_size: Vec2::new(sw, sh),
                            },
                        });
                    }
                    continue;
                }

                // 5b. Static Prop (`Prop` or `fields.sprite` present)
                if let Some(prop_stem) = fields
                    .and_then(|f| f.get("sprite"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    let layer_name = fields
                        .and_then(|f| f.get("layer"))
                        .and_then(Value::as_str)
                        .unwrap_or("ysort");
                    let flip = fields
                        .and_then(|f| f.get("flip"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let shadow_opt = fields
                        .and_then(|f| f.get("shadow"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty());

                    if let Some(ext_key) =
                        self.ensure_external_texture(device, queue, studio, prop_stem)
                        && let Some(Some(tex)) = self.external_textures.get(&ext_key)
                    {
                        let size = Vec2::new(tex.width as f32, tex.height as f32);
                        let (layer_pass, piv) = match layer_name {
                            "ground" => (0, tex.visible_foot_pivot),
                            "overhead" => (2, tex.visible_foot_pivot),
                            "overhead_tl" => (2, Vec2::ZERO),
                            _ => (1, tex.visible_foot_pivot),
                        };
                        let eff_piv = if flip && layer_name != "overhead_tl" {
                            Vec2::new(size.x - piv.x, piv.y)
                        } else {
                            piv
                        };
                        let base_uv = AtlasUv {
                            min: [0.0, 0.0],
                            max: [1.0, 1.0],
                            px_size: [tex.width, tex.height],
                        };
                        let uv = if flip { base_uv.flipped_x() } else { base_uv };
                        let draw_min = if is_iso {
                            let view_foot = projection.to_view(pos);
                            Vec2::new(
                                (view_foot.x - eff_piv.x).round(),
                                (view_foot.y - eff_piv.y).round(),
                            )
                        } else {
                            Vec2::new((pos.x - eff_piv.x).round(), (pos.y - eff_piv.y).round())
                        };
                        drawables.push(DrawableEntity {
                            scene_id: Some(id),
                            foot_pos: pos,
                            layer_pass,
                            sort_override,
                            visual: EntityVisual::Quad {
                                atlas_key: Some(ext_key),
                                draw_min,
                                draw_size: size,
                                uv,
                                tint: [1.0, 1.0, 1.0, 1.0],
                                axes: None,
                            },
                        });
                        if let Some(sh_stem) = shadow_opt {
                            self.push_external_shadow_drawable(
                                device,
                                queue,
                                studio,
                                sh_stem,
                                pos,
                                projection,
                                &mut drawables,
                            );
                        }
                    } else if !hide_editor_chrome && studio.pie.is_none() {
                        drawables.push(DrawableEntity {
                            scene_id: Some(id),
                            foot_pos: pos,
                            layer_pass: 2,
                            sort_override,
                            visual: EntityVisual::NonCharacterPin {
                                color_rgba: [242, 112, 95, 245],
                                missing_warning: true,
                            },
                        });
                    }
                    continue;
                }

                // 5c. Animated Character / Starter / Critter Sheet (`Critter`, `PlayerSpawn`, `FollowerSpawn`, `BotSpawn`, `BotFollowerSpawn`)
                let explicit_sheet = fields
                    .and_then(|f| f.get("sheet"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty());
                let (candidates, clip_name, default_shadow): (Vec<String>, String, Option<&str>) =
                    if explicit_sheet.is_some() {
                        let cl = fields
                            .and_then(|f| f.get("clip"))
                            .and_then(Value::as_str)
                            .unwrap_or("idle")
                            .to_owned();
                        let shd = fields
                            .and_then(|f| f.get("shadow"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty());
                        (Vec::new(), cl, shd)
                    } else {
                        let facing = fields
                            .and_then(|f| f.get("facing"))
                            .and_then(Value::as_str)
                            .unwrap_or("S");
                        let species_stem = fields
                            .and_then(|f| f.get("species"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(|s| format!("follower_{s}"));
                        match ident {
                            "PlayerSpawn" | "Hero" => (
                                vec!["player".to_owned()],
                                format!("idle_{facing}"),
                                Some("shadow_30x8"),
                            ),
                            "FollowerSpawn" => {
                                let mut cands = Vec::new();
                                if let Some(sp) = species_stem {
                                    cands.push(sp);
                                }
                                if let Some(df) = studio
                                    .doc
                                    .properties
                                    .get("default_follower")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                {
                                    cands.push(df.to_owned());
                                }
                                if let Some(proj_root) = project_root.as_deref() {
                                    cands
                                        .extend(self.follower_stems.get(proj_root).iter().cloned());
                                }
                                cands.push("follower".to_owned());
                                (cands, format!("idle_{facing}"), Some("shadow_30x8"))
                            }
                            "BotSpawn" => (
                                vec!["villager".to_owned()],
                                "idle_S".to_owned(),
                                Some("shadow_30x8"),
                            ),
                            "BotFollowerSpawn" => {
                                let mut cands = Vec::new();
                                if let Some(sp) = species_stem {
                                    cands.push(sp);
                                }
                                cands.push("follower".to_owned());
                                (cands, "idle_S".to_owned(), Some("shadow_30x8"))
                            }
                            _ => (Vec::new(), "idle".to_owned(), None),
                        }
                    };

                let resolved_sheet_key = if let Some(sh) = explicit_sheet {
                    self.ensure_external_texture(device, queue, studio, sh)
                } else {
                    candidates
                        .iter()
                        .find_map(|c| self.ensure_external_texture(device, queue, studio, c))
                };

                if let Some(ext_key) = resolved_sheet_key
                    && let Some(Some(tex)) = self.external_textures.get(&ext_key)
                {
                    let (uv, piv, has_baked_shadow) = if let Some(ref ase) = tex.aseprite {
                        let (u, p) =
                            ase.sample_clip(&clip_name, anim_ms, tex.width, tex.height, &tex.rgba);
                        (u, p, ase.has_embedded_shadow)
                    } else {
                        (
                            AtlasUv {
                                min: [0.0, 0.0],
                                max: [1.0, 1.0],
                                px_size: [tex.width, tex.height],
                            },
                            tex.visible_foot_pivot,
                            false,
                        )
                    };
                    let size = Vec2::new(uv.px_size[0] as f32, uv.px_size[1] as f32);
                    let draw_min = if is_iso {
                        let view_foot = projection.to_view(pos);
                        Vec2::new((view_foot.x - piv.x).round(), (view_foot.y - piv.y).round())
                    } else {
                        Vec2::new((pos.x - piv.x).round(), (pos.y - piv.y).round())
                    };
                    drawables.push(DrawableEntity {
                        scene_id: Some(id),
                        foot_pos: pos,
                        layer_pass: 1,
                        sort_override,
                        visual: EntityVisual::Quad {
                            atlas_key: Some(ext_key),
                            draw_min,
                            draw_size: size,
                            uv,
                            tint: [1.0, 1.0, 1.0, 1.0],
                            axes: None,
                        },
                    });
                    if !has_baked_shadow && let Some(sh_stem) = default_shadow {
                        self.push_external_shadow_drawable(
                            device,
                            queue,
                            studio,
                            sh_stem,
                            pos,
                            projection,
                            &mut drawables,
                        );
                    }
                } else if !hide_editor_chrome && studio.pie.is_none() {
                    // Never fall back to a sample character when an external entity sheet is absent!
                    let pin_col = if explicit_sheet.is_some() {
                        [242, 112, 95, 245]
                    } else if ident.contains("Player") || ident == "Hero" {
                        [61, 190, 163, 235]
                    } else {
                        [218, 138, 82, 235]
                    };
                    drawables.push(DrawableEntity {
                        scene_id: Some(id),
                        foot_pos: pos,
                        layer_pass: 2,
                        sort_override,
                        visual: EntityVisual::NonCharacterPin {
                            color_rgba: pin_col,
                            missing_warning: explicit_sheet.is_some(),
                        },
                    });
                }
                continue;
            }

            // 5d. Built-in Patina Studio Sample Prefabs (`sample.player_spawn`, `sample.npc`, `sample.prop`)
            let (uv, tint, missing_pin) = if let Some(sp) = resolved.get("sample.player_spawn") {
                let t = sp
                    .get("tint")
                    .and_then(Value::as_array)
                    .map(|a| {
                        [
                            a.first().and_then(Value::as_f64).unwrap_or(1.0) as f32,
                            a.get(1).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                            a.get(2).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                            a.get(3).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                        ]
                    })
                    .unwrap_or([1.0, 1.0, 1.0, 1.0]);
                (atlas_uvs::PLAYER_SOUTH, t, false)
            } else if let Some(npc) = resolved.get("sample.npc") {
                let look = npc
                    .get("look")
                    .and_then(Value::as_str)
                    .unwrap_or("villager");
                let (rect, tint) = engine_scene::starter::npc_sprite(look);
                (AtlasUv::from_rect(rect), tint, false)
            } else if let Some(prop) = resolved.get("sample.prop") {
                let kind = prop
                    .get("sprite_kind")
                    .and_then(Value::as_str)
                    .unwrap_or("oak_tree");
                match prop_uv_checked(kind) {
                    Some(u) => (u, [1.0, 1.0, 1.0, 1.0], false),
                    None => (atlas_uvs::WAYSTONE, [1.0, 1.0, 1.0, 1.0], true),
                }
            } else {
                (atlas_uvs::WAYSTONE, [1.0, 1.0, 1.0, 1.0], true)
            };

            let foot = pos + engine_scene::starter::game_foot_offset(projection, ts);
            let foot_center = projection.to_view(foot);
            if missing_pin {
                if !hide_editor_chrome
                    && studio.pie.is_none()
                    && !resolved.contains_key(crate::physics_gizmos::JOINT_COMPONENT)
                {
                    let pin_color = if resolved.contains_key(engine_scene::particles::COMPONENT) {
                        [246, 174, 72, 240]
                    } else if resolved.contains_key(engine_scene::audio_emitter::COMPONENT) {
                        [78, 214, 198, 240]
                    } else if resolved.contains_key(crate::physics_gizmos::RIGID_BODY_COMPONENT) {
                        [128, 176, 248, 220]
                    } else if resolved.contains_key(engine_scene::rig2d::COMPONENT) {
                        [244, 114, 182, 230]
                    } else if resolved.contains_key(engine_scene::spline_terrain::COMPONENT) {
                        [108, 206, 134, 230]
                    } else {
                        [218, 138, 82, 235]
                    };
                    drawables.push(DrawableEntity {
                        scene_id: Some(id),
                        foot_pos: foot,
                        layer_pass: 2,
                        sort_override,
                        visual: EntityVisual::NonCharacterPin {
                            color_rgba: pin_color,
                            missing_warning: false,
                        },
                    });
                }
            } else {
                let sprite_size = glam::UVec2::from(uv.px_size).as_vec2();
                let (draw_min, axes) = if diamond {
                    let offset = -sprite_size * Vec2::new(0.5, 1.);
                    let (origin, axes) =
                        diamond::billboard(foot_center, *linear, offset, sprite_size);
                    (origin, Some(axes))
                } else {
                    (starter_origin(projection, pos, sprite_size, ts), None)
                };
                drawables.push(DrawableEntity {
                    scene_id: Some(id),
                    foot_pos: foot,
                    layer_pass: 1,
                    sort_override,
                    visual: EntityVisual::Quad {
                        atlas_key: None,
                        draw_min,
                        draw_size: sprite_size,
                        uv,
                        tint,
                        axes,
                    },
                });
            }
        }

        // Temporary preview explorer spawned when an empty template has no `PlayerSpawn` entity yet.
        for p in extra_pie_actors {
            let foot = p + engine_scene::starter::game_foot_offset(projection, ts);
            let uv = atlas_uvs::PLAYER_SOUTH;
            let sprite_size = glam::UVec2::from(uv.px_size).as_vec2();
            let draw_min = starter_origin(projection, p, sprite_size, ts);
            drawables.push(DrawableEntity {
                scene_id: None,
                foot_pos: foot,
                layer_pass: 1,
                sort_override: None,
                visual: EntityVisual::Quad {
                    atlas_key: None,
                    draw_min,
                    draw_size: sprite_size,
                    uv,
                    tint: [1.0, 1.0, 1.0, 1.0],
                    axes: None,
                },
            });
        }

        if let Some(root) = surface_root {
            for (i, d) in drawables.iter_mut().enumerate() {
                if let (Some(id), EntityVisual::Quad { atlas_key, uv, .. }) =
                    (d.scene_id, &mut d.visual)
                    && let Some((instance, _)) = surface_materials.get(&id)
                    && !unfiltered_tiles.contains(&i)
                    && let Some(shaded) = self.shade_quad(
                        device,
                        queue,
                        &mut shading,
                        root,
                        instance,
                        atlas_key.as_deref(),
                        uv,
                    )
                {
                    *atlas_key = Some(shaded);
                }
            }
        }
        let mut stats = self.finish_surfaces(queue, shading);

        let key_of = |d: &DrawableEntity| {
            if let Some(k) = d.sort_override {
                return k;
            }
            let layer = match d.layer_pass {
                i32::MIN..=-1 => -15i16,
                0 => engine_core::RenderLayer::GROUND.0,
                1 => engine_core::RenderLayer::ACTORS.0,
                _ => engine_core::RenderLayer::OVERHEAD.0,
            };
            let y = projection.to_view(d.foot_pos).y;
            engine_render::SpriteSortKey::from_parts(layer, 0.0, y, 0)
        };
        drawables.sort_by(|a, b| {
            key_of(a)
                .cmp(&key_of(b))
                .then_with(|| a.scene_id.map(|s| s.0).cmp(&b.scene_id.map(|s| s.0)))
        });

        let show_transform_handles =
            matches!(studio.active_tool, StudioTool::Select | StudioTool::Move);
        let mut selected_gizmo_box: Option<(Vec2, Vec2, Vec2)> = None;

        // Flat Ground, Decor and other painted layers all use (GROUND, 0,
        // −∞, bias) in engine_tilemap. The outer group key decides which
        // sprites precede that stack. Only move draw ranges, never quad data.
        let first_tile = engine_render::SpriteSortKey::from_parts(
            engine_core::RenderLayer::GROUND.0,
            0.,
            f32::NEG_INFINITY,
            i16::MIN,
        );
        let mut painted_runs =
            if diamond && drawables.first().is_some_and(|d| key_of(d) < first_tile) {
                std::mem::take(&mut self.draw_runs)
            } else {
                Vec::new()
            };
        for d in &drawables {
            if !painted_runs.is_empty() && key_of(d) >= first_tile {
                self.draw_runs.append(&mut painted_runs);
            }
            match &d.visual {
                EntityVisual::Quad {
                    atlas_key,
                    draw_min,
                    draw_size,
                    uv,
                    tint,
                    axes,
                } => {
                    let anchor = projection.to_view(d.foot_pos);
                    self.push_uv_shaped_with_atlas(
                        atlas_key.as_deref(),
                        *draw_min,
                        *draw_size,
                        *uv,
                        *tint,
                        0.0,
                    );
                    if let (Some(axes), Some(quad)) = (axes, self.instances.last_mut()) {
                        quad.set_axes(*axes);
                    }
                    if !hide_editor_chrome
                        && studio.pie.is_none()
                        && d.scene_id.is_some()
                        && d.scene_id == studio.selected_entity
                    {
                        let (min, span) =
                            axes.map_or((*draw_min, *draw_size), |m| diamond::extent(*draw_min, m));
                        selected_gizmo_box = Some((min, span, anchor));
                    }
                }
                EntityVisual::ArtPiece {
                    atlas_key,
                    draw_min,
                    draw_size,
                    rotation,
                    uv,
                    tint,
                } => {
                    self.push_uv_shaped_with_atlas(
                        Some(atlas_key),
                        *draw_min,
                        *draw_size,
                        *uv,
                        *tint,
                        0.0,
                    );
                    if let Some(last) = self.instances.last_mut() {
                        last.shape_flags[1] = *rotation;
                    }
                }
                EntityVisual::TriggerZone {
                    rect_min,
                    rect_size,
                } => {
                    self.push_solid_rect(
                        *rect_min,
                        *rect_size,
                        srgb_u8_to_linear([61, 190, 163, 38]),
                    );
                    self.push_outline_rect(
                        *rect_min,
                        *rect_size,
                        (1.5 / chrome_zoom).max(1.0),
                        srgb_u8_to_linear([61, 190, 163, 185]),
                    );
                    if !hide_editor_chrome
                        && studio.pie.is_none()
                        && d.scene_id.is_some()
                        && d.scene_id == studio.selected_entity
                    {
                        selected_gizmo_box =
                            Some((*rect_min, *rect_size, *rect_min + *rect_size * 0.5));
                    }
                }
                EntityVisual::NonCharacterPin {
                    color_rgba,
                    missing_warning,
                } => {
                    let p_view = projection.to_view(d.foot_pos);
                    let pin_sz = Vec2::splat(if *missing_warning { 18.0 } else { 14.0 });
                    let pin_min = p_view - pin_sz * 0.5;
                    let col = srgb_u8_to_linear(*color_rgba);
                    self.push_solid_rect_shaped(pin_min, pin_sz, col, 2.0);
                    let cross = (2.0 / chrome_zoom).max(1.0);
                    self.push_solid_rect(
                        Vec2::new(p_view.x - 4.0, p_view.y - cross * 0.5),
                        Vec2::new(8.0, cross),
                        col,
                    );
                    self.push_solid_rect(
                        Vec2::new(p_view.x - cross * 0.5, p_view.y - 4.0),
                        Vec2::new(cross, 8.0),
                        col,
                    );
                    if !hide_editor_chrome
                        && studio.pie.is_none()
                        && d.scene_id.is_some()
                        && d.scene_id == studio.selected_entity
                    {
                        selected_gizmo_box = Some((pin_min, pin_sz, p_view));
                    }
                }
            }
        }

        // All sprites may sort behind the map. Particles always draw later.
        self.draw_runs.append(&mut painted_runs);

        // Play consumes the fixed-step particle pool. Edit keeps a stable
        // 1.5-second preview so emitters are visible on a paused map.
        if diamond && let Some(pie) = &studio.pie {
            self.draw_live_particles(device, queue, || project_root.as_deref(), pie);
        }
        particle_previews.sort_by_key(|(id, _, cfg)| (cfg.layer, id.0));
        let particle_secs = studio.pie.as_ref().map_or(1.5_f32, |p| p.elapsed_secs);
        for (id, pos, cfg) in &particle_previews {
            let image = if diamond && !cfg.image.is_empty() {
                let Some(key) = project_root
                    .as_deref()
                    .and_then(|root| self.particle_texture(device, queue, root, &cfg.image))
                else {
                    continue;
                };
                Some(key)
            } else {
                None
            };
            for p in cfg.sample_projected_particles(*pos, particle_secs, 48, projection) {
                if diamond {
                    self.push_particle(
                        image.as_deref(),
                        p.center_plane,
                        p.size,
                        p.color,
                        cfg.blend.into(),
                    );
                    continue;
                }
                let center = p.center_plane;
                let size = p.size.max(Vec2::splat(1.0));
                let rgba_u8 = [
                    (p.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (p.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (p.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (p.color[3].clamp(0.0, 1.0) * 255.0).round() as u8,
                ];
                if rgba_u8[3] == 0 {
                    continue;
                }
                self.push_solid_rect(center - size * 0.5, size, srgb_u8_to_linear(rgba_u8));
            }
            if !hide_editor_chrome && studio.pie.is_none() && studio.selected_entity == Some(*id) {
                let center = projection.to_plane(pos.extend(0.) + cfg.offset_vec3());
                let spread = Vec2::from_array(cfg.position_spread);
                let half = if diamond {
                    projection.project_bounds(-spread, spread).1 + Vec2::Y * cfg.height_spread
                } else {
                    spread
                }
                .max(Vec2::splat(2.0));
                self.push_outline_rect(
                    center - half,
                    half * 2.0,
                    (1.5 / chrome_zoom).max(1.0),
                    srgb_u8_to_linear([252, 186, 68, 220]),
                );
            }
        }

        // Draw spatial audio near/far attenuation reach gizmos when selected in Edit mode.
        if !hide_editor_chrome && studio.pie.is_none() {
            for (id, pos, cfg) in &audio_gizmos {
                if studio.selected_entity != Some(*id) || !cfg.spatial {
                    continue;
                }
                let center = projection.to_plane(pos.extend(cfg.height_offset));
                let near_r = cfg.near_px.max(2.0);
                let far_r = cfg.far_px.max(near_r + 1.0);
                self.push_outline_rect(
                    center - Vec2::splat(far_r),
                    Vec2::splat(far_r * 2.0),
                    (1.25 / chrome_zoom).max(0.9),
                    srgb_u8_to_linear([78, 214, 198, 128]),
                );
                self.push_outline_rect(
                    center - Vec2::splat(near_r),
                    Vec2::splat(near_r * 2.0),
                    (1.75 / chrome_zoom).max(1.1),
                    srgb_u8_to_linear([110, 242, 224, 230]),
                );
            }
        }

        // Draw selection outline & handles AFTER all Y-sorted sprites so selection UI is never occluded!
        if let Some((draw_min, sprite_size, foot_center)) = selected_gizmo_box {
            let box_min = draw_min - Vec2::splat(3.0);
            let box_size = sprite_size + Vec2::splat(6.0);
            if show_transform_handles {
                // Hide only the outline. Keep the transform handles and axes usable.
                if studio.camera().show_bounds {
                    self.push_outline_rect(
                        box_min - Vec2::splat(1.0 / chrome_zoom),
                        box_size + Vec2::splat(2.0 / chrome_zoom),
                        (3.0 / chrome_zoom).max(1.5),
                        srgb_u8_to_linear([8, 18, 14, 205]),
                    );
                    self.push_outline_rect(
                        box_min,
                        box_size,
                        (1.75 / chrome_zoom).max(1.0),
                        [1.0, 1.0, 1.0, 1.0],
                    );
                }
                let hs = (6.0 / chrome_zoom).max(3.0);
                for corner in [
                    box_min,
                    Vec2::new(box_min.x + box_size.x, box_min.y),
                    Vec2::new(box_min.x, box_min.y + box_size.y),
                    box_min + box_size,
                ] {
                    self.push_solid_rect(
                        corner - Vec2::splat(hs * 0.5),
                        Vec2::splat(hs),
                        [1.0, 1.0, 1.0, 1.0],
                    );
                }
                let bar = (3.0 / chrome_zoom).max(1.5);
                let len = ts * 1.15;
                self.push_solid_rect(
                    Vec2::new(foot_center.x, foot_center.y - bar * 0.5),
                    Vec2::new(len, bar),
                    srgb_u8_to_linear([255, 138, 92, 255]),
                );
                self.push_solid_rect(
                    Vec2::new(foot_center.x - bar * 0.5, foot_center.y),
                    Vec2::new(bar, len),
                    srgb_u8_to_linear([92, 200, 255, 255]),
                );
            } else if studio.camera().show_bounds {
                self.push_outline_rect(
                    box_min,
                    box_size,
                    (1.25 / chrome_zoom).max(0.75),
                    srgb_u8_to_linear([255, 255, 255, 160]),
                );
            }
        }

        // 6. Hovered tile brush footprint (`1x1`, `2x2`, `3x3`) / placement preview ghost in Edit mode.
        if !hide_editor_chrome
            && studio.pie.is_none()
            && let Some(hw) = hovered_world
            && let Some(tc) = studio.world_to_tile(hw)
        {
            let fp = i32::from(studio.brush_footprint.clamp(1, 3));
            let half = fp / 2;
            match studio.active_tool {
                StudioTool::Brush | StudioTool::Fill => {
                    let span = if studio.active_tool == StudioTool::Brush {
                        fp
                    } else {
                        1
                    };
                    let span_half = if studio.active_tool == StudioTool::Brush {
                        half
                    } else {
                        0
                    };
                    let uv = atlas_uvs::palette_tile(studio.selected_tile_id);
                    for dy in 0..span {
                        for dx in 0..span {
                            let Some(cell) =
                                tc.checked_add(IVec2::new(dx - span_half, dy - span_half))
                            else {
                                continue;
                            };
                            let (cmin, csize, mode) = tile_box(cell.x, cell.y);
                            self.push_uv_shaped(cmin, csize, uv, [1.0, 1.0, 1.0, 0.78], mode);
                        }
                    }
                    if !is_iso {
                        let min = tc.as_i64vec2() - glam::I64Vec2::splat(i64::from(span_half));
                        let omin = paint.origin.as_vec2() + min.as_vec2() * paint_size;
                        let osize = IVec2::splat(span).as_vec2() * paint_size;
                        self.push_outline_rect(
                            omin,
                            osize,
                            (2.0 / chrome_zoom).max(1.0),
                            [1.0, 1.0, 1.0, 0.92],
                        );
                    } else {
                        let (cmin, csize, _) = tile_box(tc.x, tc.y);
                        self.push_solid_rect_shaped(
                            cmin,
                            csize,
                            srgb_u8_to_linear([61, 190, 163, 240]),
                            2.0,
                        );
                    }
                }
                StudioTool::Eraser => {
                    let (cell_min, cell_size, _) = tile_box(tc.x, tc.y);
                    if is_iso {
                        self.push_solid_rect_shaped(
                            cell_min,
                            cell_size,
                            srgb_u8_to_linear([242, 112, 95, 240]),
                            2.0,
                        );
                    } else {
                        self.push_outline_rect(
                            cell_min,
                            cell_size,
                            (2.0 / chrome_zoom).max(1.0),
                            srgb_u8_to_linear([242, 112, 95, 235]),
                        );
                    }
                }
                StudioTool::Select | StudioTool::Move | StudioTool::Rotate | StudioTool::Scale => {}
            }
        }

        // 7. The game's camera view guide centered on `PlayerSpawn` clamped to map bounds (`#39` item 2.1).
        if !hide_editor_chrome
            && studio.pie.is_none()
            && studio.camera().show_camera_frame
            && projection == game_projection
        {
            let cam_center = game_frame_center(studio);
            let cam_half = GAME_VIEW_PX.as_vec2() * 0.5;
            self.push_outline_rect(
                cam_center - cam_half,
                cam_half * 2.0,
                (1.5 / chrome_zoom).max(1.0),
                srgb_u8_to_linear([218, 138, 82, 165]),
            );
        }

        let uniforms = ViewportUniforms {
            camera_center: active_cam_center.to_array(),
            viewport_size: vp_size.to_array(),
            zoom_scale: zoom,
            _pad: [0.0; 3],
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let limit = self.max_quad_buffer_bytes;
        if let Some(bytes) = u64::try_from(self.instances.len())
            .ok()
            .and_then(|count| quad_buffer_bytes(count, limit))
        {
            if bytes > self.instance_buffer.size() {
                self.instance_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("patina_studio_viewport_instances_grown"),
                    size: bytes,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
            }
        } else {
            log::error!(
                "viewport_quad_limit: {} visible quads exceed the u32 draw count or the device's \
                 {limit} byte buffer limit. Zoom in or hide a layer.",
                self.instances.len()
            );
            self.instances.clear();
            self.draw_runs.clear();
        }
        if !self.instances.is_empty() {
            queue.write_buffer(
                &self.instance_buffer,
                0,
                bytemuck::cast_slice(&self.instances),
            );
        }

        let clear_color = if hide_editor_chrome {
            let ink = srgb_u8_to_linear([26, 22, 38, 255]);
            wgpu::Color {
                r: f64::from(ink[0]),
                g: f64::from(ink[1]),
                b: f64::from(ink[2]),
                a: 1.0,
            }
        } else if studio.pie.is_some() {
            wgpu::Color {
                r: 0.008,
                g: 0.014,
                b: 0.012,
                a: 1.0,
            }
        } else {
            match studio.theme {
                StudioTheme::PatinaDark => wgpu::Color {
                    r: 0.0044,
                    g: 0.0052,
                    b: 0.0056,
                    a: 1.0,
                },
                StudioTheme::PatinaLight => wgpu::Color {
                    r: 0.610,
                    g: 0.658,
                    b: 0.665,
                    a: 1.0,
                },
            }
        };

        let (view, pipeline, clear_color) = if diamond {
            (
                &target.egui_view,
                &self.diamond_pipeline,
                diamond::srgb_clear(clear_color),
            )
        } else {
            (&target.render_view, &self.pipeline, clear_color)
        };
        // A copy or additive glow belongs to the same viewport interval.
        // In those cases defer its end timestamp until both are complete.
        let copy = target.scene.as_ref().filter(|_| !diamond);
        let trailing_work = copy.is_some() || !self.glow.lights.is_empty();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("patina_studio_viewport_scene_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: markers.map(|m| m.viewport_writes(trailing_work)),
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if !self.instances.is_empty() {
            pass.set_pipeline(pipeline);
            pass.set_vertex_buffer(0, self.instance_buffer.slice(..));
            for (atlas_key, range) in &self.draw_runs {
                let bg = atlas_key
                    .as_ref()
                    .and_then(|k| self.external_textures.get(k))
                    .and_then(Option::as_ref)
                    .map_or(&self.bind_group, |ext| &ext.bind_group);
                pass.set_bind_group(0, bg, &[]);
                pass.draw(0..6, range.clone());
                // Each run starts at end - 1 and can only grow at its end.
                stats.draw(range.end - range.start);
            }
        }
        drop(pass);
        // Without a shared texture the scene drew into its own: its bytes, unchanged, are the
        // gamma frame the glow adds to and egui shows.
        if let Some(scene) = copy {
            encoder.copy_texture_to_texture(
                scene.as_image_copy(),
                target.texture.as_image_copy(),
                scene.size(),
            );
        }
        self.glow
            .encode(device, queue, encoder, &target.egui_view, &mut stats);
        if trailing_work && let Some(markers) = markers {
            markers.end_viewport(encoder);
        }
        stats
    }

    #[expect(clippy::too_many_arguments)]
    fn push_external_shadow_drawable<T>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        studio: &StudioState,
        sh_stem: &str,
        pos: Vec2,
        projection: GridProjection,
        out: &mut Vec<T>,
    ) where
        T: FromShadowQuad,
    {
        let Some(sh_key) = self.ensure_external_texture(device, queue, studio, sh_stem) else {
            return;
        };
        let Some(Some(sh_tex)) = self.external_textures.get(&sh_key) else {
            return;
        };
        let sh_size = Vec2::new(sh_tex.width as f32, sh_tex.height as f32);
        let sh_piv = Vec2::new(
            sh_tex.visible_foot_pivot.x,
            sh_tex.visible_foot_pivot.y * 0.5,
        );
        let sh_anchor = Vec2::new(pos.x, pos.y - 1.0);
        let sh_min = (projection.to_view(sh_anchor) - sh_piv).round();
        let sh_uv = AtlasUv {
            min: [0.0, 0.0],
            max: [1.0, 1.0],
            px_size: [sh_tex.width, sh_tex.height],
        };
        out.push(T::from_shadow_quad(sh_key, pos, sh_min, sh_size, sh_uv));
    }

    /// Upload each Play destructible's art (once per image), drop art no longer in Play, and
    /// return the pieces to draw by scene entity: the same quads MCP's capture rasterizes.
    fn prepare_destruction_art(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        studio: &StudioState,
    ) -> std::collections::BTreeMap<u64, Vec<ArtDraw>> {
        let mut out: std::collections::BTreeMap<u64, Vec<ArtDraw>> = Default::default();
        let mut keep = std::collections::BTreeSet::new();
        if let (Some((d, sim)), Some(art)) =
            (studio.play_destruction(), studio.play_destruction_art())
        {
            for q in art.quads(d, sim) {
                let Some(a) = art.get(q.structure) else {
                    continue;
                };
                let key = format!("destruction/{:016x}", a.digest);
                if !self.external_textures.contains_key(&key) {
                    let image = engine_assets::ImageAsset {
                        width: a.width,
                        height: a.height,
                        rgba8: a.rgba8.clone(),
                    };
                    // Art this GPU cannot hold is remembered as missing, so it is not tried
                    // again every frame. Its structure is then drawn as its entity, whose
                    // sprite page is as large and so is refused too: the missing-sprite pin.
                    let tex = self.upload_external(device, queue, image, Vec2::ZERO, None);
                    self.external_textures.insert(key.clone(), tex);
                }
                keep.insert(key.clone());
                if !matches!(self.external_textures.get(&key), Some(Some(_))) {
                    continue;
                }
                let size = Vec2::new(a.width as f32, a.height as f32);
                let (lo, wh) = (
                    Vec2::new(q.src[0] as f32, q.src[1] as f32),
                    Vec2::new(q.src[2] as f32, q.src[3] as f32),
                );
                let uv = AtlasUv {
                    min: (lo / size).to_array(),
                    max: ((lo + wh) / size).to_array(),
                    px_size: [q.src[2], q.src[3]],
                };
                let half = Vec2::from(q.half);
                // The cue tint is a display colour; the shader multiplies in linear light.
                let tint = srgb_u8_to_linear(q.tint);
                out.entry(q.structure.0).or_default().push(ArtDraw {
                    key,
                    min: Vec2::from(q.centre) - half,
                    size: half * 2.0,
                    rotation: q.rotation,
                    uv,
                    tint,
                });
            }
        }
        self.external_textures
            .retain(|k, _| !k.starts_with("destruction/") || keep.contains(k));
        out
    }

    fn push_uv_shaped(
        &mut self,
        world_min: Vec2,
        world_size: Vec2,
        uv: AtlasUv,
        tint: [f32; 4],
        shape_mode: f32,
    ) {
        self.push_uv_shaped_with_atlas(None, world_min, world_size, uv, tint, shape_mode);
    }

    fn push_uv_shaped_with_atlas(
        &mut self,
        atlas_key: Option<&str>,
        world_min: Vec2,
        world_size: Vec2,
        uv: AtlasUv,
        tint: [f32; 4],
        shape_mode: f32,
    ) {
        let mut quad = QuadInstance {
            world_min: world_min.to_array(),
            world_size: world_size.to_array(),
            uv_min: uv.min,
            uv_max: uv.max,
            tint,
            shape_flags: [shape_mode, 0.0, 0.0, 0.0],
        };
        if shape_mode == diamond::AFFINE {
            // The overlay needs a bounding box. Draw the cell itself from its
            // top point using the two projected edges and all four UV corners.
            quad.world_min[0] += world_size.x * 0.5;
            quad.set_axes(GridProjection::Isometric2to1.matrix() * world_size.x);
        }
        self.instances.push(quad);
        let Ok(end) = u32::try_from(self.instances.len()) else {
            // quad_buffer_bytes refuses the entire frame's quad upload and reports it.
            return;
        };
        // A painted run inserted between two sprites can use the very same
        // atlas while referring to nonadjacent instances in the vertex buffer.
        if let Some((last_key, last_range)) = self.draw_runs.last_mut()
            && last_range.end == end - 1
            && last_key.as_deref() == atlas_key
        {
            last_range.end = end;
        } else {
            self.draw_runs
                .push((atlas_key.map(str::to_owned), end - 1..end));
        }
    }

    fn push_solid_rect(&mut self, world_min: Vec2, world_size: Vec2, color: [f32; 4]) {
        self.push_solid_rect_shaped(world_min, world_size, color, 0.0);
    }

    fn push_solid_rect_shaped(
        &mut self,
        world_min: Vec2,
        world_size: Vec2,
        color: [f32; 4],
        shape_mode: f32,
    ) {
        self.push_uv_shaped(
            world_min,
            world_size,
            atlas_uvs::SOLID_WHITE,
            color,
            shape_mode,
        );
    }

    fn push_outline_rect(
        &mut self,
        world_min: Vec2,
        world_size: Vec2,
        thickness: f32,
        color: [f32; 4],
    ) {
        let t = thickness.max(0.5);
        self.push_solid_rect(world_min, Vec2::new(world_size.x, t), color);
        self.push_solid_rect(
            Vec2::new(world_min.x, world_min.y + world_size.y - t),
            Vec2::new(world_size.x, t),
            color,
        );
        self.push_solid_rect(world_min, Vec2::new(t, world_size.y), color);
        self.push_solid_rect(
            Vec2::new(world_min.x + world_size.x - t, world_min.y),
            Vec2::new(t, world_size.y),
            color,
        );
    }
}

trait FromShadowQuad {
    fn from_shadow_quad(
        atlas_key: String,
        foot_pos: Vec2,
        draw_min: Vec2,
        draw_size: Vec2,
        uv: AtlasUv,
    ) -> Self;
}

fn prop_uv_checked(kind: &str) -> Option<AtlasUv> {
    match kind {
        "oak_tree" => Some(atlas_uvs::OAK_TREE),
        "cottage" => Some(atlas_uvs::COTTAGE),
        "signpost" => Some(atlas_uvs::SIGNPOST),
        "boulder" => Some(atlas_uvs::BOULDER),
        "waystone" => Some(atlas_uvs::WAYSTONE),
        "portal_pad" => Some(atlas_uvs::PORTAL_PAD),
        _ => None,
    }
}

fn srgb_channel_to_linear(c: u8) -> f32 {
    let x = f32::from(c) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_u8_to_linear([r, g, b, a]: [u8; 4]) -> [f32; 4] {
    [
        srgb_channel_to_linear(r),
        srgb_channel_to_linear(g),
        srgb_channel_to_linear(b),
        f32::from(a) / 255.0,
    ]
}

/// Match the exported sprite's translation minus pivot and its 1x texel snap.
/// Rounding the centred frame directly moves negative half pixels to the left.
fn starter_origin(projection: GridProjection, pos: Vec2, size: Vec2, tile_size: f32) -> Vec2 {
    if projection == GridProjection::Isometric2to1 {
        // Temporary diamond view of a top-down game. Keep the schematic
        // billboard attached to the projected cell, including in Play.
        let foot = pos + engine_scene::starter::game_foot_offset(projection, tile_size);
        return (projection.to_view(foot) - size * Vec2::new(0.5, 1.)).round();
    }
    let pivot = engine_sprite::starter_play::top_down_pivot(size, tile_size);
    (pos - pivot + Vec2::splat(0.5)).floor()
}

#[cfg(test)]
pub(crate) fn test_gpu() -> Option<(
    std::sync::MutexGuard<'static, ()>,
    engine_render::GpuContext,
)> {
    // Overlapping headless contexts intermittently fault on software Vulkan, even
    // with serialized creation. Bind the guard first so it drops after the GPU
    // and all resources created by the test. Each test still gets a fresh device.
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = DEVICE.lock().unwrap_or_else(|err| err.into_inner());
    let expected = std::env::var("PATINA_EXPECT_GPU_BACKEND").ok();
    let Ok(gpu) = engine_render::GpuContext::new_headless_blocking(&Default::default()) else {
        assert!(
            expected.is_none(),
            "required adapter unavailable: {expected:?}"
        );
        eprintln!("skipped: no GPU adapter");
        return None;
    };
    let info = gpu.adapter.get_info();
    eprintln!("viewport: {:?} {}", info.backend, info.name);
    if let Some(expected) = expected {
        assert_eq!(format!("{:?}", info.backend).to_lowercase(), expected);
    }
    Some((guard, gpu))
}

/// A device from `gpu`'s adapter that allows textures of at most 2048 pixels a side, as a
/// GLES 3.0 adapter Studio accepts may.
#[cfg(test)]
fn small_texture_device(gpu: &engine_render::GpuContext) -> (wgpu::Device, wgpu::Queue) {
    let limits = wgpu::Limits {
        max_texture_dimension_2d: 2048,
        ..gpu.adapter.limits()
    };
    pollster::block_on(gpu.adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }))
    .unwrap()
}

/// Destruction art larger than the device allows, or whose pixels do not fill it, is refused
/// with a warning instead of reaching wgpu, which panics on either.
#[test]
fn external_images_larger_than_the_device_allows_are_refused() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let (device, queue) = small_texture_device(&gpu);
    let renderer = WgpuViewportRenderer::new(&device, &queue, &StudioAtlasData::build());
    let upload = |w: u32, h: u32, len: usize| {
        let image = engine_assets::ImageAsset {
            width: w,
            height: h,
            rgba8: vec![255; len],
        };
        renderer.upload_external(&device, &queue, image, Vec2::ZERO, None)
    };
    let fits = upload(2048, 2, 2048 * 2 * 4).expect("an image at the limit uploads");
    assert_eq!((fits.width, fits.height), (2048, 2));
    assert!(upload(2049, 2, 2049 * 2 * 4).is_none());
    assert!(upload(2, 3000, 2 * 3000 * 4).is_none());
    assert!(upload(0, 2, 0).is_none());
    assert!(upload(4, 4, 4 * 4 * 4 - 1).is_none(), "too few bytes");
    assert!(upload(4, 4, 4 * 4 * 4 + 4).is_none(), "too many bytes");
}

/// The viewport panel's texture fits the device's texture limit, so a panel wider than a
/// 2048-pixel GL adapter allows draws stretched instead of panicking in wgpu.
#[test]
fn the_viewport_texture_fits_the_devices_limit() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let (device, _queue) = small_texture_device(&gpu);
    let mut ui = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        egui_wgpu::RendererOptions::default(),
    );
    let fitted = |t: &ViewportRenderTarget| (t.width, t.height, t.render_scale);
    let mut target = ViewportRenderTarget::new(&device, &mut ui, 960, 560);
    assert_eq!(fitted(&target), (960, 560, 1.0));
    // Both sides shrink by one factor, keeping the panel's shape.
    target.ensure_size(&device, &mut ui, 4096, 1024);
    assert_eq!(fitted(&target), (2048, 512, 0.5));
    assert_eq!(target.texture.width(), 2048);
    target.ensure_size(&device, &mut ui, 1000, 8192);
    assert_eq!(fitted(&target), (250, 2048, 0.25));
    target.ensure_size(&device, &mut ui, 2048, 2048);
    assert_eq!(fitted(&target), (2048, 2048, 1.0));
    target.ensure_size(&device, &mut ui, 5000, 10);
    assert_eq!((target.width, target.height), (2048, 64));
    assert_eq!(
        ViewportRenderTarget::new(&device, &mut ui, 4096, 4096).width,
        2048
    );
}

/// A target drawn at half scale shows the same world as a full-size one, at half the pixels:
/// the stretched texture then agrees with where the panel maps the pointer.
#[test]
fn a_scaled_viewport_texture_shows_the_panels_whole_world() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let mut renderer =
        WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &StudioAtlasData::build());
    let mut studio = StudioState::new_with_sample();
    *studio.camera_show_grid_mut() = false;
    *studio.camera_show_frame_mut() = false;
    let mut shot = |width: u32, height: u32, render_scale: f32| {
        let (texture, scene, render_view, egui_view) =
            create_viewport_texture_and_views(&gpu.device, width, height);
        let target = ViewportRenderTarget {
            texture,
            render_view,
            egui_view,
            egui_texture_id: egui::TextureId::default(),
            width,
            height,
            scene,
            render_scale,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.render(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            &target,
            &studio,
            None,
        );
        gpu.queue.submit([encoder.finish()]);
        engine_render::read_texture_rgba8(&gpu, &target.texture).unwrap()
    };
    let full = shot(640, 360, 1.0);
    let half = shot(320, 180, 0.5);
    fn px(img: &[u8], w: usize, x: usize, y: usize) -> &[u8] {
        &img[(y * w + x) * 4..][..4]
    }
    let mut same = 0;
    for y in 0..180 {
        for x in 0..320 {
            let h = px(&half, 320, x, y);
            if (0..2).any(|dy| (0..2).any(|dx| px(&full, 640, 2 * x + dx, 2 * y + dy) == h)) {
                same += 1;
            }
        }
    }
    assert!(
        same * 10 >= 320 * 180 * 9,
        "{same} of {} pixels match",
        320 * 180
    );
}

#[test]
fn starter_snap_is_translation_invariant_and_keeps_the_temporary_diamond_view() {
    let size = Vec2::new(31., 66.);
    let flat = |pos| starter_origin(GridProjection::Orthogonal, pos, size, 32.);
    for x in [-64., 0., 64.] {
        let pos = Vec2::new(x, -32.);
        assert_eq!(flat(pos), Vec2::new(x + 1., -66.));
        assert_eq!(flat(pos - Vec2::splat(0.5)), flat(pos));
        assert_eq!(flat(pos + Vec2::splat(0.5)), flat(pos) + Vec2::ONE);
    }
    let schematic = starter_origin(
        GridProjection::Isometric2to1,
        Vec2::new(-64., -32.),
        size,
        32.,
    );
    assert_eq!(schematic, Vec2::new(-32., -82.));
}

#[test]
fn starter_game_frame_matches_the_exported_pivot_and_clear_ground() {
    let Some((_guard, gpu)) = test_gpu() else {
        return;
    };
    let atlas = StudioAtlasData::build();
    let mut renderer = WgpuViewportRenderer::new(&gpu.device, &gpu.queue, &atlas);
    let [u, v, w, h] = engine_scene::starter::sprite_rects::PLAYER_SOUTH;
    assert_eq!((w, h), (31, 66));
    // A 32 px cell puts this frame's exported pivot at (-1, 34). The
    // camera follows the foot to (160, 90) on either side of world zero.
    for x in [-64., 64.] {
        let mut studio = StudioState::new_with_sample();
        studio.new_blank_scene("Starter feet", 32);
        let player = studio.selected_entity.unwrap();
        studio
            .move_entity_to(player, Vec2::new(x, -32.), None)
            .unwrap();
        for play in [false, true] {
            if play {
                studio.start_play().unwrap();
            }
            let frame =
                renderer.render_game_frame_to_texture(&gpu.device, &gpu.queue, &studio, 320, 180);
            let bytes = engine_render::read_texture_rgba8(&gpu, &frame).unwrap();
            let (pixels, _) = bytes.as_chunks::<4>();
            let (texels, _) = atlas.rgba.as_chunks::<4>();
            let mut errors = [0_u32; 2];
            for row in 0..=h {
                for col in 0..w {
                    let i = usize::try_from((24 + row) * 320 + 145 + col).unwrap();
                    let texel = if row == h {
                        [0; 4]
                    } else {
                        texels[usize::try_from((v + row) * ATLAS_W + u + col).unwrap()]
                    };
                    // The row below the soles and the transparent gaps
                    // between them must show the unmodified ground.
                    let clear = texel[3] == 0;
                    let want = if clear { pixels[0] } else { texel };
                    if (clear || texel[3] == 255)
                        && pixels[i].iter().zip(want).any(|(a, b)| a.abs_diff(b) > 1)
                    {
                        errors[usize::from(clear)] += 1;
                    }
                }
            }
            assert_eq!(errors, [0, 0], "x={x}, play={play}, [art, ground]");
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod external_png_tests {
    use super::*;

    fn write_png(path: &Path, w: u32, h: u32, depth: png::BitDepth) {
        let file = std::fs::File::create(path).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(depth);
        let px = if depth == png::BitDepth::Sixteen {
            8
        } else {
            4
        };
        let len = rgba_len(w, h).unwrap() / 4 * px;
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&vec![0xff; len]).unwrap();
        writer.finish().unwrap();
    }

    #[test]
    fn a_png_too_big_for_the_gpu_is_refused_before_decoding() {
        let dir = tempfile::tempdir().unwrap();
        let wide = dir.path().join("wide.png");
        write_png(&wide, 8193, 1, png::BitDepth::Eight);
        assert!(decode_rgba_png(&wide, 8192).is_none());
        assert!(decode_rgba_png(&wide, 8193).is_some());
        let tall = dir.path().join("tall.png");
        write_png(&tall, 1, 8193, png::BitDepth::Eight);
        assert!(decode_rgba_png(&tall, 8192).is_none());
    }

    /// Ages `key`'s probe past its recheck interval, as if time had passed.
    fn age_probe(renderer: &mut WgpuViewportRenderer, key: &str) {
        let probe = renderer.external_probes.get_mut(key).expect("probe");
        probe.checked -= std::time::Duration::from_secs(5);
    }

    #[test]
    fn external_textures_follow_the_files_and_the_open_project() {
        let Some((_guard, gpu)) = test_gpu() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut renderer = WgpuViewportRenderer::new(device, queue, &StudioAtlasData::build());
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("scenes")).unwrap();
        std::fs::create_dir_all(dir.path().join("art")).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(dir.path().to_path_buf());
        studio.scene_path = dir.path().join("scenes/a.scene.json");
        let hero = dir.path().join("art/hero.png");

        // Missing: nothing to draw, but it is looked for again.
        assert!(
            renderer
                .ensure_external_texture(device, queue, &studio, "../art/hero.png")
                .is_none()
        );
        let key = format!("{}::../art/hero.png", dir.path().display());
        write_png(&hero, 4, 4, png::BitDepth::Eight);
        age_probe(&mut renderer, &key);
        let got = renderer.ensure_external_texture(device, queue, &studio, "../art/hero.png");
        assert_eq!(got.as_deref(), Some(key.as_str()));
        let tex = renderer.external_textures[&key].as_ref().unwrap();
        assert_eq!((tex.width, tex.height), (4, 4));
        // A plain PNG keeps no CPU copy of its pixels.
        assert!(tex.rgba.is_empty());

        // Edited on disk: reloaded at the next check.
        write_png(&hero, 8, 2, png::BitDepth::Eight);
        age_probe(&mut renderer, &key);
        renderer.ensure_external_texture(device, queue, &studio, "../art/hero.png");
        let tex = renderer.external_textures[&key].as_ref().unwrap();
        assert_eq!((tex.width, tex.height), (8, 2));

        // Another project opened: the old project's textures are released.
        let other = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(other.path().join("scenes")).unwrap();
        studio.files.project_root = Some(other.path().to_path_buf());
        studio.scene_path = other.path().join("scenes/a.scene.json");
        renderer.ensure_external_texture(device, queue, &studio, "../art/hero.png");
        assert!(!renderer.external_textures.contains_key(&key));
        assert!(!renderer.external_probes.contains_key(&key));
    }

    /// The Aseprite sheet beside a project PNG is read only from inside the project: a
    /// `hero.json` that links out is not read, so nothing outside the project shapes what Studio
    /// draws. A real sheet, or a link to one inside the project, is still read.
    #[cfg(unix)]
    #[test]
    fn a_sheet_beside_a_project_png_is_never_read_from_outside_the_project() {
        let Some((_guard, gpu)) = test_gpu() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut renderer = WgpuViewportRenderer::new(device, queue, &StudioAtlasData::build());
        let outside = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("scenes")).unwrap();
        std::fs::create_dir_all(dir.path().join("art")).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(dir.path().to_path_buf());
        studio.scene_path = dir.path().join("scenes/a.scene.json");
        write_png(&dir.path().join("art/hero.png"), 4, 4, png::BitDepth::Eight);
        let sheet = serde_json::json!({"frames": [
            {"frame": {"x": 0, "y": 0, "w": 2, "h": 4}, "duration": 100},
            {"frame": {"x": 2, "y": 0, "w": 2, "h": 4}, "duration": 100},
        ]})
        .to_string();
        let mut sheet_read = |link: Option<&Path>| {
            let json = dir.path().join("art/hero.json");
            let _ = std::fs::remove_file(&json);
            match link {
                Some(target) => std::os::unix::fs::symlink(target, &json).unwrap(),
                None => std::fs::write(&json, &sheet).unwrap(),
            }
            renderer.external_textures.clear();
            renderer.external_probes.clear();
            let key = renderer
                .ensure_external_texture(device, queue, &studio, "../art/hero.png")
                .expect("the PNG itself is inside the project");
            renderer.external_textures[&key]
                .as_ref()
                .unwrap()
                .aseprite
                .is_some()
        };
        std::fs::write(outside.path().join("sheet.json"), &sheet).unwrap();
        assert!(
            !sheet_read(Some(&outside.path().join("sheet.json"))),
            "a link out"
        );
        assert!(sheet_read(None), "the project's own sheet");
        std::fs::write(dir.path().join("art/real.json"), &sheet).unwrap();
        assert!(
            sheet_read(Some(&dir.path().join("art/real.json"))),
            "a link inside"
        );
        assert!(
            sheet_read(Some(Path::new("real.json"))),
            "a relative link inside"
        );
        // A link to a sheet through the project's own link to a folder outside.
        std::os::unix::fs::symlink(outside.path(), dir.path().join("shared")).unwrap();
        assert!(
            !sheet_read(Some(Path::new("../shared/sheet.json"))),
            "a link through a folder link out"
        );
    }

    /// Studio's frames of a map with a FollowerSpawn walk the project for its followers once,
    /// not once a frame, and the next frame after a follower is added walks it again.
    #[test]
    fn frames_of_a_follower_map_walk_the_project_once() {
        let Some((_guard, gpu)) = test_gpu() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut renderer = WgpuViewportRenderer::new(device, queue, &StudioAtlasData::build());
        renderer.follower_stems.ahead = std::time::Duration::from_secs(60);
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("scenes")).unwrap();
        std::fs::create_dir_all(dir.path().join("pets")).unwrap();
        write_png(
            &dir.path().join("pets/follower_fox.png"),
            4,
            4,
            png::BitDepth::Eight,
        );
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(dir.path().to_path_buf());
        studio.scene_path = dir.path().join("scenes/a.scene.json");
        for at in [[160.0, 120.0], [200.0, 120.0]] {
            let id = studio.doc.allocate_entity_id();
            let mut components = std::collections::BTreeMap::new();
            components.insert(
                "engine.transform".to_owned(),
                serde_json::json!({ "xy": at }),
            );
            components.insert(
                "engine.ldtk_entity".to_owned(),
                serde_json::json!({"identifier": "FollowerSpawn", "fields": {},
                    "pivot": [0.5, 1.0], "size": [32, 32]}),
            );
            studio.doc.entities.insert(
                id,
                engine_scene::EntityRecord {
                    extra: Default::default(),
                    id,
                    prefab: None,
                    components,
                },
            );
        }
        for _ in 0..10 {
            renderer.render_game_frame_to_texture(device, queue, &studio, 640, 360);
        }
        assert_eq!(
            renderer.follower_stems.walks, 1,
            "two followers, ten frames"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
        write_png(
            &dir.path().join("pets/follower_owl.png"),
            8,
            8,
            png::BitDepth::Eight,
        );
        renderer.render_game_frame_to_texture(device, queue, &studio, 640, 360);
        assert_eq!(renderer.follower_stems.walks, 2, "the new follower is seen");
        assert_eq!(
            renderer.follower_stems.get(dir.path()),
            ["follower_owl", "follower_fox"]
        );
    }

    /// A sheet frame whose numbers do not fit `u32` is unreadable, never wrapped onto another
    /// part of the image (pointer-width rule 5).
    #[test]
    fn a_sheet_frame_past_u32_is_refused_not_wrapped() {
        let frame = |x: u64, duration: serde_json::Value| {
            parse_frame_item(&serde_json::json!({
                "frame": {"x": x, "y": 0, "w": 2, "h": 4}, "duration": duration
            }))
        };
        let ok = frame(2, serde_json::json!(100)).expect("an ordinary frame");
        assert_eq!((ok.x, ok.w, ok.duration_ms), (2, 2, 100));
        assert!(frame(1 << 32, serde_json::json!(100)).is_none());
        // Each number fits, but the far edge does not.
        assert!(frame(u64::from(u32::MAX), serde_json::json!(100)).is_none());
        assert!(frame(u64::from(u32::MAX - 2), serde_json::json!(100)).is_some());
        assert!(frame(2, serde_json::json!(1_u64 << 32)).is_none());
        assert_eq!(
            frame(2, serde_json::json!("slow")).unwrap().duration_ms,
            150
        );
    }

    /// Draws Studio's Play frame submits for a brick wall drawn from its own art, standing,
    /// while an explosive brings part of it down, and settled: every piece is cut from the
    /// one art texture, so the collapse adds no draw run. Measured against the plan's draw gate
    /// (`engine_destruction::preset::gates`); skipped without a GPU adapter.
    #[test]
    fn a_collapsing_wall_adds_no_draws_to_studios_play_frame() {
        use engine_destruction::{journal::DamageKind, preset::gates};
        let Some((_guard, gpu)) = test_gpu() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut renderer = WgpuViewportRenderer::new(device, queue, &StudioAtlasData::build());
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("scenes")).unwrap();
        std::fs::create_dir_all(dir.path().join("art")).unwrap();
        write_png(
            &dir.path().join("art/wall.png"),
            128,
            64,
            png::BitDepth::Eight,
        );
        std::fs::write(
            dir.path().join("art/wall.sprite.json"),
            serde_json::json!({"version":1,"id":"wall","name":"Wall","pivot":[64,64],
                "sources":[{"id":"wall","path":"art/wall.png"}],"layout":{"kind":"images"}})
            .to_string(),
        )
        .unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(dir.path().to_path_buf());
        studio.scene_path = dir.path().join("scenes/a.scene.json");
        let id = studio.doc.allocate_entity_id();
        let mut components = std::collections::BTreeMap::new();
        components.insert(
            "engine.transform".to_owned(),
            serde_json::json!({"xy": [160.0, 120.0]}),
        );
        components.insert(
            "engine.destructible".to_owned(),
            serde_json::json!({"preset":"structural","material":"brick","structure":"",
                "recipe":{"shape":"brick_wall","size_m":[4.0,2.0,0.2],"brick_m":[0.4,0.1]}}),
        );
        components.insert(
            "engine.sprite_source".to_owned(),
            serde_json::json!({"source":"art/wall.sprite.json","sheet":"merged","clip":"default"}),
        );
        studio.doc.entities.insert(
            id,
            engine_scene::EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components,
            },
        );
        studio.start_play().unwrap();
        // Draw runs, and those of the wall's art, for one Play frame.
        let frame = |renderer: &mut WgpuViewportRenderer, studio: &StudioState| {
            renderer.render_game_frame_to_texture(device, queue, studio, 640, 360);
            let art = renderer
                .draw_runs
                .iter()
                .filter(|(k, _)| k.as_deref().is_some_and(|k| k.starts_with("destruction/")))
                .count();
            (renderer.draw_runs.len(), art)
        };
        let standing = frame(&mut renderer, &studio);
        assert_eq!(
            standing.1, 1,
            "the standing wall is drawn from its art in one run"
        );
        studio
            .hit_in_play(&crate::replay::PlayHit {
                target: id,
                kind: DamageKind::Explosive,
                amount: 60_000.0,
                position: [100.0, 90.0],
            })
            .unwrap();
        let mut peak = standing;
        let mut fell = false;
        for _ in 0..200 {
            studio.step_play(0.05, Vec2::ZERO);
            let now = frame(&mut renderer, &studio);
            peak = peak.max(now);
            let (d, sim) = studio.play_destruction().unwrap();
            fell |= d
                .bodies_of(engine_destruction::StructureId(id.0), sim)
                .iter()
                .any(|b| b.state == engine_destruction_2d::PieceState::Falling);
        }
        let settled = frame(&mut renderer, &studio);
        assert!(fell, "the charge brings part of the wall down");
        let (d, _) = studio.play_destruction().unwrap();
        assert!(d.summary()[0].intact < 210, "{:?}", d.summary());
        println!(
            "DRAWS Studio Play, 2D wall, 60 kJ charge | standing {} runs ({} art) | collapse peak {} runs ({} art) | settled {} runs ({} art) | gate {} (WebGL2 {})",
            standing.0,
            standing.1,
            peak.0,
            peak.1,
            settled.0,
            settled.1,
            gates::COLLAPSE_EXTRA_DRAWS,
            gates::COLLAPSE_EXTRA_DRAWS_WEBGL2,
        );
        let added = u32::try_from(peak.0.saturating_sub(standing.0)).unwrap();
        assert!(added < gates::COLLAPSE_EXTRA_DRAWS_WEBGL2);
        assert_eq!((peak.1, settled.1), (1, 1), "the art stays one run");
    }

    #[test]
    fn a_16_bit_png_decodes_to_four_bytes_a_pixel() {
        let dir = tempfile::tempdir().unwrap();
        let deep = dir.path().join("deep.png");
        write_png(&deep, 3, 2, png::BitDepth::Sixteen);
        let (w, h, rgba) = decode_rgba_png(&deep, 8192).unwrap();
        assert_eq!((w, h, rgba.len()), (3, 2, 3 * 2 * 4));
    }

    #[test]
    fn tile_uvs_only_cover_whole_cells_of_the_image() {
        let last = AtlasUv::tileset_cell(5, 32, 96, 64).unwrap();
        assert_eq!(last.min, [2. / 3., 0.5]);
        assert_eq!(last.max, [1., 1.]);
        assert_eq!(last.px_size, [32, 32]);
        assert!(AtlasUv::tileset_cell(6, 32, 127, 95).is_none());
        assert!(AtlasUv::tileset_cell(0, 32, 31, 64).is_none());
        assert!(AtlasUv::tileset_cell(u32::MAX, 32, 32, 32).is_none());
    }

    #[test]
    fn viewport_totals_refuse_overflow_in_either_counter() {
        let mut stats = ViewportStats::new();
        assert_eq!(stats.counts, Some((0, 0)));
        stats.draw(3);
        stats.draw(1);
        assert_eq!(stats.counts, Some((2, 4)));
        stats.draw(u32::MAX - 4);
        assert_eq!(stats.counts, Some((3, u32::MAX)));
        stats.draw(1);
        stats.draw(1);
        assert_eq!(stats.counts, None);
        stats.counts = Some((u32::MAX, 0));
        stats.draw(1);
        assert_eq!(stats.counts, None);
    }

    #[test]
    fn viewport_quad_upload_respects_draw_count_and_device_bytes() {
        let bytes = 1_u64 << 32;
        let count = bytes / QUAD_INSTANCE_BYTES;
        assert_eq!(quad_buffer_bytes(count, bytes), Some(bytes));
        assert_eq!(quad_buffer_bytes(count, bytes - 1), None);
        let one_more = bytes + QUAD_INSTANCE_BYTES;
        assert_eq!(quad_buffer_bytes(count + 1, one_more), Some(one_more));
        assert_eq!(quad_buffer_bytes(17, bytes), Some(32 * QUAD_INSTANCE_BYTES));
        assert_eq!(quad_buffer_bytes(1_u64 << 32, u64::MAX), None);
        assert_eq!(quad_buffer_bytes(u64::MAX, u64::MAX), None);
    }

    #[test]
    fn image_sizes_never_wrap() {
        assert_eq!(rgba_len(8192, 8192), Some(8192 * 8192 * 4));
        // (2^32 - 1)^2 * 4 overflows u64 at every pointer width.
        assert_eq!(rgba_len(u32::MAX, u32::MAX), None);
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod glow_tests {
    use super::*;
    use engine_render::light_glow;
    use serde_json::json;

    fn light(
        studio: &mut StudioState,
        at: Vec2,
        name: &str,
        value: Value,
    ) -> engine_scene::SceneEntityId {
        let id = studio.doc.allocate_entity_id();
        let mut components = std::collections::BTreeMap::new();
        components.insert("engine.transform".to_owned(), json!({"xy": at.to_array()}));
        components.insert(name.to_owned(), value);
        studio.doc.entities.insert(
            id,
            engine_scene::EntityRecord {
                extra: Default::default(),
                id,
                prefab: None,
                components,
            },
        );
        id
    }

    /// The scene and egui share one texture where the adapter can view it as both `Rgba8Unorm`
    /// and `Rgba8UnormSrgb`. Otherwise (native GL) the scene draws into its own sRGB texture of
    /// the same size, copied each frame; the glow tests check the resulting bytes on either
    /// path. Skipped without a GPU adapter.
    #[test]
    fn the_scene_gets_its_own_texture_only_where_the_adapter_cannot_view_one_as_srgb() {
        let Some((_guard, gpu)) = test_gpu() else {
            return;
        };
        let backend = gpu.adapter.get_info().backend;
        let shares = gpu
            .adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::VIEW_FORMATS);
        let (texture, scene, _, _) = create_viewport_texture_and_views(&gpu.device, 96, 64);
        assert_eq!(scene.is_none(), shares, "{backend:?}");
        assert_eq!(texture.format(), wgpu::TextureFormat::Rgba8Unorm);
        if let Some(scene) = &scene {
            assert_eq!(scene.format(), wgpu::TextureFormat::Rgba8UnormSrgb);
            assert_eq!(scene.size(), texture.size());
        }
        eprintln!("{backend:?}: scene in its own texture: {}", scene.is_some());
    }

    /// Studio's game frame glows where the exported game's `PostLights` does: every pixel is
    /// the backdrop plus each light's colour times `light_glow`, in byte space, in Edit and in
    /// Play. Skipped without a GPU adapter.
    #[test]
    fn the_viewport_glows_with_the_games_point_and_spot_lights() {
        let Some((_guard, gpu)) = test_gpu() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut renderer = WgpuViewportRenderer::new(device, queue, &StudioAtlasData::build());
        let mut studio = StudioState::new_with_sample();
        studio.doc.entities.clear();
        for layer in &mut studio.doc.tile_layers {
            layer.chunks.clear();
        }
        let o = studio.clamped_game_camera_center().round();
        // A blue point light, a torch on the ground aimed along +X, and a lamp 24 px up aimed down.
        light(
            &mut studio,
            o + Vec2::new(-200.0, -60.0),
            "engine.point_light2d",
            json!({"color": [0.0, 0.2, 0.8, 1.0], "radius": 40}),
        );
        let torch = light(
            &mut studio,
            o + Vec2::new(-80.0, 60.0),
            "engine.spot_light2d",
            json!({"color": [0.8, 0.6, 0.2, 1.0], "radius": 150, "intensity": 0.75,
                "direction": [1.0, 0.0, 0.0], "inner_deg": 15, "outer_deg": 25}),
        );
        light(
            &mut studio,
            o + Vec2::new(160.0, -100.0),
            "engine.spot_light2d",
            json!({"color": [0.3, 0.8, 0.3, 1.0], "radius": 64, "height": 24,
                "direction": [0.0, 0.0, -1.0], "inner_deg": 20, "outer_deg": 30}),
        );
        // What the game draws, with the torch moved by `shift`.
        let glows = |studio: &StudioState, shift: Vec2| -> Vec<ExtractedLight> {
            studio
                .doc
                .entities
                .values()
                .filter_map(|r| {
                    let at =
                        extract_xy(&r.components) + if r.id == torch { shift } else { Vec2::ZERO };
                    r.components.get("engine.point_light2d").map_or_else(
                        || {
                            ExtractedLight::spot(
                                &spot_light(&r.components["engine.spot_light2d"]).unwrap(),
                                at,
                                None,
                            )
                        },
                        |v| ExtractedLight::point(&point_light(v).unwrap(), at),
                    )
                })
                .collect()
        };
        assert_eq!(glows(&studio, Vec2::ZERO).len(), 3);

        let check = |renderer: &mut WgpuViewportRenderer,
                     studio: &StudioState,
                     lights: &[ExtractedLight],
                     label: &str| {
            // `1280 × 720` is the game's `320 × 180` view at `4×`: 4 x 4 pixels per world texel.
            let (fw, fh) = (1280u32, 720u32);
            assert_eq!(game_frame_zoom(glam::UVec2::new(fw, fh)), 4);
            let tex = renderer.render_game_frame_to_texture(device, queue, studio, fw, fh);
            let px = engine_render::read_texture_rgba8(&gpu, &tex).unwrap();
            let cam = if studio.pie.is_some() {
                studio.camera().center_world
            } else {
                studio.clamped_game_camera_center()
            };
            let ink = [26.0f32, 22.0, 38.0];
            let (mut lit, mut dark, mut behind) = (0, 0, 0);
            for y in 0..fh {
                for x in 0..fw {
                    let i = usize::try_from((y * fw + x) * 4).unwrap();
                    let world =
                        (Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - Vec2::new(640.0, 360.0)) / 4.0
                            + cam;
                    let w = world.floor() + Vec2::splat(0.5);
                    // Play spawns a starter player at the camera's centre, drawn over the map.
                    if studio.pie.is_some() && (world - cam).abs().max_element() < 40.0 {
                        continue;
                    }
                    let mut want = ink;
                    for l in lights {
                        let g = light_glow(w, l);
                        for (v, c) in want.iter_mut().zip(l.color) {
                            *v += 255.0 * c * g;
                        }
                    }
                    for k in 0..3 {
                        assert!(
                            (f32::from(px[i + k]) - want[k].min(255.0)).abs() <= 1.5,
                            "{label}: pixel ({x}, {y}) world {w:?} ch {k}: got {:?}, want {want:?}",
                            &px[i..i + 3]
                        );
                    }
                    let raised = (0..3).any(|k| want[k] > ink[k] + 2.0);
                    lit += usize::from(raised);
                    dark += usize::from(!raised);
                    // Nothing behind the torch is lit by it.
                    behind += usize::from(w.x < o.x - 82.0 && w.y > o.y + 40.0 && !raised);
                }
            }
            assert!(
                lit > 2000 && dark > 100_000 && behind > 30_000,
                "{label}: lit {lit}, dark {dark}, behind {behind}"
            );
        };
        check(&mut renderer, &studio, &glows(&studio, Vec2::ZERO), "edit");
        studio.start_play().unwrap();
        check(&mut renderer, &studio, &glows(&studio, Vec2::ZERO), "play");
        // In Play the glow follows the light where the running game moves it.
        let pie = studio.pie.as_mut().unwrap();
        let e = pie.session.map.scene_to_ecs[&torch];
        pie.session
            .world_mut()
            .get::<&mut Transform>(e)
            .unwrap()
            .position += glam::Vec3::new(0.0, 30.0, 0.0);
        check(
            &mut renderer,
            &studio,
            &glows(&studio, Vec2::new(0.0, 30.0)),
            "moved",
        );
    }

    /// The isometric view draws the same glow as a billboard, like its sprites: each light's
    /// unskewed circle or cone at its projected position, over the chrome-on viewport, in Edit
    /// and in Play. This tests the transient view on an orthogonal game. Every pixel is the same
    /// view with black lights (identical pins and grid) plus each light's colour times
    /// `light_glow` about `logical_to_view` of its position. Skipped without a GPU adapter.
    #[test]
    fn the_isometric_view_glows_at_each_lights_projected_position() {
        let Some((_guard, gpu)) = test_gpu() else {
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut renderer = WgpuViewportRenderer::new(device, queue, &StudioAtlasData::build());
        let mut studio = StudioState::new_with_sample();
        studio.doc.entities.clear();
        for layer in &mut studio.doc.tile_layers {
            layer.chunks.clear();
        }
        let ts = f32::from(u16::try_from(studio.doc.tile_size.max(1)).unwrap());
        studio
            .set_projection(GridProjection::Isometric2to1)
            .unwrap();
        *studio.camera_zoom_index_mut() = 1;
        studio.set_pixels_per_point(1.0);
        let o = studio.clamped_game_camera_center().round();
        // The flat test's lights: a blue point light, a torch aimed along +X, a lamp aimed down.
        let lights = [
            light(
                &mut studio,
                o + Vec2::new(-200.0, -60.0),
                "engine.point_light2d",
                json!({"color": [0.0, 0.2, 0.8, 1.0], "radius": 40}),
            ),
            light(
                &mut studio,
                o + Vec2::new(-80.0, 60.0),
                "engine.spot_light2d",
                json!({"color": [0.8, 0.6, 0.2, 1.0], "radius": 150, "intensity": 0.75,
                    "direction": [1.0, 0.0, 0.0], "inner_deg": 15, "outer_deg": 25}),
            ),
            light(
                &mut studio,
                o + Vec2::new(160.0, -100.0),
                "engine.spot_light2d",
                json!({"color": [0.3, 0.8, 0.3, 1.0], "radius": 64, "height": 24,
                    "direction": [0.0, 0.0, -1.0], "inner_deg": 20, "outer_deg": 30}),
            ),
        ];
        let torch = lights[1];
        studio.set_camera_center(o).unwrap();
        let zoom = studio.camera().effective_px_scale();
        assert!((zoom - 1.0).abs() < f32::EPSILON);

        let shot = |renderer: &mut WgpuViewportRenderer, studio: &StudioState| -> Vec<u8> {
            let (texture, scene, render_view, egui_view) =
                create_viewport_texture_and_views(device, 640, 360);
            let target = ViewportRenderTarget {
                texture,
                render_view,
                egui_view,
                egui_texture_id: egui::TextureId::default(),
                width: 640,
                height: 360,
                scene,
                render_scale: 1.0,
            };
            let mut encoder = device.create_command_encoder(&Default::default());
            let stats =
                renderer.render_profiled(device, queue, &mut encoder, &target, studio, None, None);
            let glows = u32::try_from(renderer.glow.lights.len()).unwrap();
            let calls = u32::try_from(renderer.draw_runs.len()).unwrap() + u32::from(glows > 0);
            let instances = u32::try_from(renderer.instances.len()).unwrap() + glows;
            assert_eq!(stats.counts, Some((calls, instances)));
            assert!(!stats.surface_submission);
            queue.submit(std::iter::once(encoder.finish()));
            engine_render::read_texture_rgba8(&gpu, &target.texture).unwrap()
        };
        // The lights' projected glow, with the torch moved by `shift` in the logical plane.
        let glows = |studio: &StudioState, shift: Vec2| -> Vec<ExtractedLight> {
            lights
                .iter()
                .filter_map(|id| {
                    let r = &studio.doc.entities[id];
                    let at =
                        extract_xy(&r.components) + if *id == torch { shift } else { Vec2::ZERO };
                    // Projected centres can fall on half texels; `LightInstance::new` snaps
                    // them to whole texels, as sprite origins are.
                    let at = (studio.camera().logical_to_view(at, ts) + Vec2::splat(0.5)).floor();
                    r.components.get("engine.point_light2d").map_or_else(
                        || {
                            ExtractedLight::spot(
                                &spot_light(&r.components["engine.spot_light2d"]).unwrap(),
                                at,
                                None,
                            )
                        },
                        |v| ExtractedLight::point(&point_light(v).unwrap(), at),
                    )
                })
                .collect()
        };

        let check = |renderer: &mut WgpuViewportRenderer,
                     studio: &mut StudioState,
                     shift: Vec2,
                     label: &str| {
            let want_lights = glows(studio, shift);
            assert_eq!(want_lights.len(), 3);
            let lit_px = shot(renderer, studio);
            let colours: Vec<Value> = lights
                .iter()
                .map(|id| {
                    let c = studio.doc.entities.get_mut(id).unwrap();
                    let v = c.components.values_mut().find(|v| v.get("color").is_some());
                    std::mem::replace(&mut v.unwrap()["color"], json!([0.0, 0.0, 0.0, 1.0]))
                })
                .collect();
            let dark_px = shot(renderer, studio);
            for (id, colour) in lights.iter().zip(colours) {
                let c = studio.doc.entities.get_mut(id).unwrap();
                let v = c.components.values_mut().find(|v| v.get("color").is_some());
                v.unwrap()["color"] = colour;
            }
            let cam = studio.camera().center_world;
            let torch_at = studio.camera().world_to_screen(
                extract_xy(&studio.doc.entities[&torch].components) + shift,
                Vec2::new(640.0, 360.0),
                ts,
            );
            let (mut lit, mut behind) = (0, 0);
            // Blue-weighted centroid of where blue rises most: only the point light is blue.
            let (mut blue_sum, mut blue_at) = (0.0f32, Vec2::ZERO);
            for y in 0..360u32 {
                for x in 0..640u32 {
                    let i = usize::try_from((y * 640 + x) * 4).unwrap();
                    let screen = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let view = (screen - Vec2::new(320.0, 180.0)) / zoom + cam;
                    let w = view.floor() + Vec2::splat(0.5);
                    let mut want = [0.0f32; 3];
                    for (k, v) in want.iter_mut().enumerate() {
                        *v = f32::from(dark_px[i + k]);
                    }
                    for l in &want_lights {
                        let g = light_glow(w, l);
                        for (v, c) in want.iter_mut().zip(l.color) {
                            *v += 255.0 * c * g;
                        }
                    }
                    for k in 0..3 {
                        assert!(
                            (f32::from(lit_px[i + k]) - want[k].min(255.0)).abs() <= 1.5,
                            "{label}: pixel ({x}, {y}) view {w:?} ch {k}: got {:?}, want {want:?}",
                            &lit_px[i..i + 3]
                        );
                    }
                    let raised = (0..3).any(|k| lit_px[i + k] > dark_px[i + k].saturating_add(2));
                    lit += usize::from(raised);
                    // Nothing behind the torch is lit, on its row and beyond the other lights.
                    let d = screen - torch_at;
                    behind +=
                        usize::from(d.x < -2.0 && d.x > -150.0 && d.y.abs() <= 15.0 && !raised);
                    let rise = |k: usize| f32::from(lit_px[i + k]) - f32::from(dark_px[i + k]);
                    if rise(2) > rise(0).max(rise(1)) {
                        blue_sum += rise(2);
                        blue_at += screen * rise(2);
                    }
                }
            }
            // The blue point light centres on its projected position, not its flat one.
            let point_at = studio.camera().world_to_screen(
                extract_xy(&studio.doc.entities[&lights[0]].components),
                Vec2::new(640.0, 360.0),
                ts,
            );
            let centroid = blue_at / blue_sum;
            assert!(
                blue_sum > 0.0 && (centroid - point_at).length() <= 1.5,
                "{label}: blue centres on {centroid:?}, projected position {point_at:?}"
            );
            assert!(
                lit > 2000 && behind > 3000,
                "{label}: lit {lit}, behind {behind}"
            );
        };
        check(&mut renderer, &mut studio, Vec2::ZERO, "iso edit");
        studio.start_play().unwrap();
        studio.set_camera_center(o).unwrap();
        check(&mut renderer, &mut studio, Vec2::ZERO, "iso play");
        // In Play the glow follows the light where the running game moves it.
        let pie = studio.pie.as_mut().unwrap();
        let e = pie.session.map.scene_to_ecs[&torch];
        pie.session
            .world_mut()
            .get::<&mut Transform>(e)
            .unwrap()
            .position += glam::Vec3::new(0.0, 30.0, 0.0);
        check(
            &mut renderer,
            &mut studio,
            Vec2::new(0.0, 30.0),
            "iso moved",
        );
    }
}
