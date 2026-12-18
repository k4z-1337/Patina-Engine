//! The profiling GPU timer splits each measured World2d frame at a marker before every
//! `RenderPhase`, and the split sums to the frame. Adapters without timestamp queries report no
//! timing at all; only Gl may lack them, so a Vulkan run without them fails. Needs a GPU: set
//! `ENGINE_GPU_TESTS=1`.
#![cfg(all(not(target_family = "wasm"), feature = "profiling"))]

use engine_assets::{AssetServer, ImageAsset};
use engine_core::{Color, RenderLayer, Resources, ScalingMode, ViewportConfig};
use engine_render::{
    ExternalTarget, ExtractedCamera, ExtractedSprite, ExtractedSprites, ExtractedView, GPU_PHASES,
    GpuContext, RenderPhase, Renderer, SpriteSortKey, wgpu,
};
use glam::{Mat2, UVec2, Vec2, Vec3};

mod common;

#[test]
#[cfg_attr(not(engine_gpu_tests), ignore = "needs a GPU: set ENGINE_GPU_TESTS=1")]
fn measured_frames_split_at_each_phase_and_sum_to_the_frame() {
    let gpu: GpuContext = common::gpu();
    let timestamps = gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY);
    let viewport = ViewportConfig {
        internal_size: UVec2::new(160, 90),
        scaling_mode: ScalingMode::Letterbox,
        clear_color: Color::from_rgba8(10, 20, 30, 255),
        ..ViewportConfig::default()
    };
    let mut assets = AssetServer::new("");
    let image = assets.insert(ImageAsset::solid(24, 16, [200, 120, 40, 255]));
    let mut res = Resources::new();
    res.insert(assets);
    let mut render_world = Resources::new();
    render_world.insert(ExtractedSprites {
        sprites: vec![ExtractedSprite {
            image,
            source_rect: None,
            flip_x: false,
            flip_y: false,
            tint: Color::WHITE,
            pivot: Vec2::ZERO,
            palette: None,
            translation: Vec3::new(70.0, 40.0, 0.0),
            linear: Mat2::IDENTITY,
            sort_key: SpriteSortKey::new(RenderLayer::GROUND, None, 40.0),
            stable_id: 1,
            mask_interaction: Default::default(),
        }],
    });
    render_world.insert(ExtractedView {
        camera: ExtractedCamera {
            position: Vec2::new(80.0, 45.0),
            zoom: 1,
        },
        viewport: viewport.clone(),
    });
    let mut renderer = Renderer::new(gpu, None, &viewport);
    // Letterboxed: the composite draws bars around a 2x aperture.
    let size = UVec2::new(330, 200);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = renderer
        .gpu()
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("phase timing output"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
    let target = ExternalTarget {
        view: texture.create_view(&wgpu::TextureViewDescriptor::default()),
        size,
        format,
    };
    for _ in 0..40 {
        assert!(
            renderer
                .render_to_external(&render_world, &res, &target)
                .rendered
        );
        renderer
            .gpu()
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        if renderer.gpu_samples().count() >= 3 {
            break;
        }
    }
    eprintln!(
        "timestamp queries: {timestamps}; completed samples: {}",
        renderer.gpu_samples().count()
    );
    if !timestamps {
        // engine_render requests timestamps on every backend but Gl (src/gpu.rs), and lavapipe
        // offers them, so only Gl may land here: anywhere else the split was never measured.
        let backend = renderer.gpu().backend();
        assert_eq!(
            backend,
            wgpu::Backend::Gl,
            "{backend:?} adapter offered no TIMESTAMP_QUERY, so no phase split was measured; \
             only Gl may lack it: check the Vulkan ICD is lavapipe (VK_ICD_FILENAMES)"
        );
        assert_eq!(renderer.gpu_frame_ns(), None);
        assert_eq!(renderer.gpu_samples().count(), 0);
        eprintln!("no timestamp queries on {backend:?}: checked that no GPU time is reported");
        return;
    }
    let samples: Vec<_> = renderer.gpu_samples().copied().collect();
    assert!(
        samples.len() >= 3,
        "only {} samples completed",
        samples.len()
    );
    assert_eq!(GPU_PHASES, RenderPhase::ORDERED.len());
    for sample in &samples {
        let phases = sample.phase_ns.expect("markers are written in order");
        assert_eq!(phases.iter().sum::<u64>(), sample.duration_ns, "{sample:?}");
    }
    // The scene and the upscale run GPU work; a split that put everything in one slot would
    // mean the markers were not written between phases.
    let world = RenderPhase::ORDERED
        .iter()
        .position(|p| *p == RenderPhase::World2d)
        .unwrap();
    let composite = RenderPhase::ORDERED
        .iter()
        .position(|p| *p == RenderPhase::CompositeUpscale)
        .unwrap();
    assert!(
        samples
            .iter()
            .any(|s| { s.phase_ns.unwrap()[world] > 0 && s.phase_ns.unwrap()[composite] > 0 }),
        "{samples:?}"
    );
}
