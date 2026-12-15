//! `PostLights`: additive 2D point and spot lights evaluated per art texel on `PostTarget`
//! (ADR-0006 §8). A spot light's glow is bounded by its cone ([`LightCone`]).

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

use crate::gpu::GpuContext;
use crate::look::{ExtractedLight, LightCone};
use crate::math::SceneView;
use crate::post::PostTarget;

/// `patina_light_glow`, the WGSL of [`light_glow`], for any pass that draws the same glow (Studio's
/// viewport does).
pub const LIGHT_GLOW_WGSL: &str = include_str!("shaders/light_glow.wgsl");

pub(crate) const LIGHTS_WGSL: &str = concat!(
    include_str!("shaders/post_common.wgsl"),
    "\n",
    include_str!("shaders/light_glow.wgsl"),
    "\n",
    include_str!("shaders/lights.wgsl")
);

const INITIAL_LIGHT_CAPACITY: usize = 32;
/// Bytes of one [`LightInstance`].
const LIGHT_INSTANCE_BYTES: u64 = 64;
const _: () = assert!(std::mem::size_of::<LightInstance>() == 64);
const INITIAL_LIGHT_BYTES: u64 = 32 * LIGHT_INSTANCE_BYTES;

/// Per-instance light vertex payload (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct LightInstance {
    /// A point light's plane position, or a spot light's ground point.
    pub center: [f32; 2],
    pub radius: f32,
    pub bands: f32,
    pub color: [f32; 4],
    /// A spot light's `[cos_inner, cos_outer, height, 1]`; all zero for a point light.
    pub cone: [f32; 4],
    /// A spot light's unit axis and 0; all zero for a point light.
    pub axis: [f32; 4],
}

impl LightInstance {
    /// `light` as drawn at whole-texel `zoom`: its centre snapped to whole scene texels exactly
    /// like sprite origins (`instance.rs`), and `global` intensity baked into its colour.
    pub fn new(light: &ExtractedLight, global: f32, zoom: u32) -> Self {
        let z = zoom.max(1) as f32;
        let center = (light.position * z + Vec2::splat(0.5)).floor() / z;
        Self {
            center: center.to_array(),
            radius: light.radius,
            bands: light.bands.max(1) as f32,
            color: [
                light.color[0] * global,
                light.color[1] * global,
                light.color[2] * global,
                1.0,
            ],
            cone: light
                .cone
                .map_or([0.0; 4], |c| [c.cos_inner, c.cos_outer, c.height, 1.0]),
            axis: light
                .cone
                .map_or([0.0; 4], |c| c.axis.extend(0.0).to_array()),
        }
    }

    pub const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x2, 1 => Float32x2, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4
    ];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: 64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// Band intensity at `distance` world px (mirror of `fs_light`).
pub fn light_band(distance: f32, radius: f32, bands: u32) -> f32 {
    let t = (1.0 - distance / radius.max(1e-4)).clamp(0.0, 1.0);
    let b = bands.max(1) as f32;
    (t * b).ceil() / b
}

/// Cone falloff of a spot light lighting along `to_texel` (unit, from the light): 1 inside the
/// inner half-angle, 0 outside the outer one, smoothstep between (mirror of `fs_light` and of
/// the `Lit` tier's lamps).
pub fn cone_falloff(to_texel: Vec3, cone: &LightCone) -> f32 {
    let cosine = to_texel.dot(cone.axis);
    if cone.cos_inner <= cone.cos_outer + 0.00001 {
        return if cosine >= cone.cos_outer { 1.0 } else { 0.0 };
    }
    let t = ((cosine - cone.cos_outer) / (cone.cos_inner - cone.cos_outer)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How strongly `light` glows at the art texel centre `at` (world px), before its colour: the
/// radial band, times the cone falloff for a spot light, which lights the ground (mirror of
/// `fs_light`).
pub fn light_glow(at: Vec2, light: &ExtractedLight) -> f32 {
    let Some(cone) = &light.cone else {
        return light_band(at.distance(light.position), light.radius, light.bands);
    };
    let delta = light.position.extend(cone.height) - at.extend(0.0);
    let distance = delta.length();
    let band = light_band(distance, light.radius, light.bands);
    if band <= 0.0 {
        return 0.0;
    }
    band * cone_falloff(-delta / distance.max(0.000001), cone)
}

/// Snaps each centre to whole scene texels exactly like sprite origins (`instance.rs`),
/// culls the disc (+1 texel) against `SceneView::world_bounds`, and bakes `global` intensity in.
pub(crate) fn light_instances(
    lights: &[ExtractedLight],
    global: f32,
    view: &SceneView,
    out: &mut Vec<LightInstance>,
) {
    out.clear();
    if global <= 0.0 {
        return;
    }
    let z = view.zoom.max(1) as f32;
    let (min, max) = view.world_bounds();
    for l in lights {
        let instance = LightInstance::new(l, global, view.zoom);
        let center = Vec2::from_array(instance.center);
        let reach = l.radius + 1.0 / z;
        if center.x + reach <= min.x
            || center.x - reach >= max.x
            || center.y + reach <= min.y
            || center.y - reach >= max.y
        {
            continue;
        }
        out.push(instance);
    }
}

/// Bytes of `count` instances, or `None` past `u64`.
fn instance_bytes(count: usize) -> Option<u64> {
    u64::try_from(count).ok()?.checked_mul(LIGHT_INSTANCE_BYTES)
}

fn create_light_buffer(device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("post_lights_instances"),
        size: bytes,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[derive(Debug)]
pub(crate) struct LightsPass {
    pipeline: wgpu::RenderPipeline,
    buffer: wgpu::Buffer,
    capacity: usize,
    count: u32,
}

impl LightsPass {
    pub(crate) fn new(gpu: &GpuContext, post_view_bgl: &wgpu::BindGroupLayout) -> Self {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("post_lights_shader"),
            source: wgpu::ShaderSource::Wgsl(LIGHTS_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post_lights_layout"),
            bind_group_layouts: &[Some(post_view_bgl)],
            immediate_size: 0,
        });
        const ADD: wgpu::BlendComponent = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("post_lights_pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_light"),
                compilation_options: Default::default(),
                buffers: &[Some(LightInstance::layout())],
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
                entry_point: Some("fs_light"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PostTarget::FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: ADD,
                        alpha: ADD,
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            pipeline,
            buffer: create_light_buffer(device, INITIAL_LIGHT_BYTES),
            capacity: INITIAL_LIGHT_CAPACITY,
            count: 0,
        }
    }

    /// Uploads this frame's lights. More than the device can hold in one vertex buffer are
    /// refused whole, with an error, rather than cut short: none is drawn.
    /// Returns how many it will draw.
    pub(crate) fn upload(&mut self, gpu: &GpuContext, instances: &[LightInstance]) -> u32 {
        self.count = 0;
        if instances.is_empty() {
            return 0;
        }
        let capacity = instances.len().max(self.capacity).next_power_of_two();
        let limit = gpu.device.limits().max_buffer_size;
        let (Ok(count), Some(bytes)) = (u32::try_from(instances.len()), instance_bytes(capacity))
        else {
            log::error!(
                "{} lights are more than PostLights can count",
                instances.len()
            );
            return 0;
        };
        if bytes > limit {
            log::error!(
                "{count} lights need a {bytes}-byte buffer, past this device's {limit}; none is drawn"
            );
            return 0;
        }
        if instances.len() > self.capacity {
            self.capacity = capacity;
            self.buffer = create_light_buffer(&gpu.device, bytes);
        }
        self.count = count;
        gpu.queue
            .write_buffer(&self.buffer, 0, bytemuck::cast_slice(instances));
        count
    }

    pub(crate) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        post_view_bg: &wgpu::BindGroup,
        scissor: [u32; 4],
    ) -> u32 {
        if self.count == 0 {
            return 0;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("post_lights_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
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
        pass.set_bind_group(0, post_view_bg, &[]);
        pass.set_scissor_rect(scissor[0], scissor[1], scissor[2], scissor[3]);
        let bytes = u64::from(self.count) * LIGHT_INSTANCE_BYTES;
        pass.set_vertex_buffer(0, self.buffer.slice(..bytes));
        pass.draw(0..4, 0..self.count);
        1
    }
}

#[cfg(test)]
mod tests {
    use engine_assets::{AssetServer, ImageAsset};
    use engine_core::{Color, RenderLayer};
    use glam::{Mat2, UVec2, Vec3};

    use super::*;
    use crate::extract::ExtractedSprite;
    use crate::instance::pack_sprite_instance_for_zoom;
    use crate::math::SpriteSortKey;

    #[test]
    fn light_instance_is_64_bytes() {
        assert_eq!(std::mem::size_of::<LightInstance>(), 64);
        assert_eq!(std::mem::offset_of!(LightInstance, center), 0);
        assert_eq!(std::mem::offset_of!(LightInstance, radius), 8);
        assert_eq!(std::mem::offset_of!(LightInstance, bands), 12);
        assert_eq!(std::mem::offset_of!(LightInstance, color), 16);
        assert_eq!(std::mem::offset_of!(LightInstance, cone), 32);
        assert_eq!(std::mem::offset_of!(LightInstance, axis), 48);
        assert_eq!(instance_bytes(3), Some(192));
        // Byte counts are u64: a count past u32 is no overflow, one past u64 is refused.
        if let Ok(many) = usize::try_from(1u64 << 33) {
            assert_eq!(instance_bytes(many), Some(1u64 << 39));
        }
        assert_eq!(
            instance_bytes(usize::MAX),
            u64::try_from(usize::MAX)
                .ok()
                .and_then(|n| n.checked_mul(64))
        );
    }

    fn spot(position: Vec2, height: f32, axis: Vec3, inner: f32, outer: f32) -> ExtractedLight {
        ExtractedLight {
            position,
            color: [1.0; 4],
            radius: 40.0,
            bands: 4,
            cone: Some(LightCone {
                height,
                axis: axis.normalize(),
                cos_inner: inner.to_radians().cos(),
                cos_outer: outer.to_radians().cos(),
            }),
        }
    }

    /// A point light packs no cone, so the shader keeps its disc; a spot packs its cone.
    #[test]
    fn spot_instances_carry_their_cone_and_point_instances_none() {
        let view = SceneView::new(Vec2::new(50.0, 50.0), 1, UVec2::new(100, 100));
        let point = ExtractedLight {
            position: Vec2::new(50.0, 50.0),
            color: [1.0; 4],
            radius: 20.0,
            bands: 4,
            cone: None,
        };
        let lights = [point, spot(Vec2::new(40.0, 50.0), 8.0, Vec3::X, 0.0, 60.0)];
        let mut out = Vec::new();
        light_instances(&lights, 1.0, &view, &mut out);
        assert_eq!((out[0].cone, out[0].axis), ([0.0; 4], [0.0; 4]));
        assert_eq!(out[1].center, [40.0, 50.0]);
        assert_eq!(out[1].cone[2..], [8.0, 1.0]);
        assert_eq!(out[1].axis, [1.0, 0.0, 0.0, 0.0]);
        assert!((out[1].cone[0] - 1.0).abs() < 1e-6 && (out[1].cone[1] - 0.5).abs() < 1e-6);
    }

    /// A spot lights only inside its cone and radius: aimed away it lights nothing there.
    #[test]
    fn a_spot_lights_only_where_its_cone_points() {
        let flashlight = spot(Vec2::ZERO, 0.0, Vec3::X, 15.0, 25.0);
        assert_eq!(light_glow(Vec2::new(10.0, 0.0), &flashlight), 0.75);
        for at in [
            Vec2::new(-10.0, 0.0),
            Vec2::new(0.0, 10.0),
            Vec2::new(0.0, -10.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(41.0, 0.0),
        ] {
            assert_eq!(light_glow(at, &flashlight), 0.0, "{at:?}");
        }
        // Between the half-angles the light fades, and the falloff is smooth.
        let edge = |deg: f32| {
            let d = Vec2::from_angle(deg.to_radians()) * 10.0;
            light_glow(d, &flashlight)
        };
        assert_eq!(edge(14.9), 0.75);
        assert!(edge(17.0) < 0.75 && edge(17.0) > edge(23.0) && edge(23.0) > 0.0);
        assert_eq!(edge(25.1), 0.0);
        // Aimed the other way, the same spot lights the other side only.
        let turned = spot(Vec2::ZERO, 0.0, Vec3::NEG_X, 15.0, 25.0);
        assert_eq!(light_glow(Vec2::new(10.0, 0.0), &turned), 0.0);
        assert_eq!(light_glow(Vec2::new(-10.0, 0.0), &turned), 0.75);
        // A lamp 10 px up aimed down lights a pool 10 tan 30° across, though its radius is 40;
        // inside 10 tan 20° it is at full strength.
        let lamp = spot(Vec2::ZERO, 10.0, Vec3::NEG_Z, 20.0, 30.0);
        assert!(light_glow(Vec2::new(3.0, 0.0), &lamp) > 0.0);
        assert_eq!(
            light_glow(Vec2::new(3.0, 0.0), &lamp),
            light_band(Vec2::new(3.0, 10.0).length(), 40.0, 4)
        );
        assert_eq!(light_glow(Vec2::new(0.0, 5.9), &lamp), 0.0);
        assert_eq!(light_glow(Vec2::new(20.0, 0.0), &lamp), 0.0);
        // At height 0 a downward spot touches no ground.
        let flat = spot(Vec2::ZERO, 0.0, Vec3::NEG_Z, 20.0, 30.0);
        assert_eq!(light_glow(Vec2::new(3.0, 0.0), &flat), 0.0);
        // A cone whose angles meet has a hard edge.
        let hard = spot(Vec2::ZERO, 0.0, Vec3::X, 20.0, 20.0);
        assert_eq!(light_glow(Vec2::new(10.0, 3.0), &hard), 0.75);
        assert_eq!(light_glow(Vec2::new(10.0, 4.0), &hard), 0.0);
    }

    #[test]
    fn light_band_has_four_steps() {
        assert_eq!(light_band(0.0, 10.0, 4), 1.0);
        assert_eq!(light_band(7.4, 10.0, 4), 0.5);
        assert_eq!(light_band(9.9, 10.0, 4), 0.25);
        assert_eq!(light_band(10.0, 10.0, 4), 0.0);
        let mut seen = Vec::new();
        for i in 0..1000 {
            let v = light_band(i as f32 * 0.01, 10.0, 4);
            if v > 0.0 && !seen.contains(&v.to_bits()) {
                seen.push(v.to_bits());
            }
        }
        seen.sort();
        let mut want = [0.25f32, 0.5, 0.75, 1.0].map(f32::to_bits).to_vec();
        want.sort();
        assert_eq!(seen, want);
    }

    #[test]
    fn lights_are_culled_and_scaled() {
        let view = SceneView::new(Vec2::new(50.0, 50.0), 1, UVec2::new(100, 100));
        let lights = [
            ExtractedLight {
                position: Vec2::new(50.0, 50.0),
                color: [1.0, 0.5, 0.25, 1.0],
                radius: 20.0,
                bands: 4,
                cone: None,
            },
            // Far outside view (bounds -1..101):
            ExtractedLight {
                position: Vec2::new(200.0, 50.0),
                color: [1.0, 1.0, 1.0, 1.0],
                radius: 10.0,
                bands: 4,
                cone: None,
            },
        ];
        let mut out = Vec::new();
        light_instances(&lights, 0.5, &view, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].color, [0.5, 0.25, 0.125, 1.0]);

        light_instances(&lights, 0.0, &view, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn light_centre_snaps_like_sprites() {
        let mut server = AssetServer::new("");
        let img = server.insert(ImageAsset::solid(1, 1, [255; 4]));
        for zoom in [1u32, 2] {
            let view = SceneView::new(Vec2::new(50.0, 50.0), zoom, UVec2::new(200, 200));
            for i in 0..50 {
                let pos = Vec2::new(10.0 + i as f32 * 0.37, 12.0 + i as f32 * 0.53);
                let spr = ExtractedSprite {
                    image: img.clone(),
                    source_rect: None,
                    flip_x: false,
                    flip_y: false,
                    tint: Color::WHITE,
                    pivot: Vec2::ZERO,
                    palette: None,
                    translation: Vec3::new(pos.x, pos.y, 0.0),
                    linear: Mat2::IDENTITY,
                    sort_key: SpriteSortKey::new(RenderLayer::ACTORS, None, pos.y),
                    stable_id: 1,
                    mask_interaction: Default::default(),
                };
                let packed = pack_sprite_instance_for_zoom(&spr, UVec2::ONE, zoom).unwrap();
                let mut out = Vec::new();
                light_instances(
                    &[ExtractedLight {
                        position: pos,
                        color: [1.0; 4],
                        radius: 16.0,
                        bands: 4,
                        cone: None,
                    }],
                    1.0,
                    &view,
                    &mut out,
                );
                assert_eq!(out[0].center, packed.origin, "zoom={zoom}, pos={pos:?}");
            }
        }
    }
}
