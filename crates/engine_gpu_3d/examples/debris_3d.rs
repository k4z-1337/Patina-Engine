//! Dual-target native + browser Wasm proof for solver-independent instanced 3D destruction debris
//! rendering in `engine_gpu_3d` (WebGPU primary `< 50` draws + WebGL2 fallback `< 30` draws).

use engine_gpu::GpuTier;
use engine_gpu_3d::{
    Camera3d, Chunk3Input3d, DamageKind3d, DebrisBatchPool3d, DebrisBudget3d, DebrisChunkInput3d,
    DebrisClass3d, DebrisMaterialEntry3d, DestructionPreset3d, DirectionalLight3d, DrawItem3d,
    FrustumPlanes3d, FxJournalEvent3d, Material3d, MeshCollider3d, MeshHandle3d, PieceKey,
    PieceState3d, Renderer3d, Renderer3dConfig, SAG_DRAW_M_3D, Scene3d, debug_piece_colour_rgba8,
    decode_fx_journal_pdj1, encode_fx_journal_pdj1, generate_brushed_stone_textures,
    generate_fractured_chunk_lod0, generate_fractured_chunk_lod1, generate_ground_plane,
    generate_reference_collapse_chunks, generate_riveted_metal_textures, pick_scene_with_debris_3d,
};
use serde::Serialize;

const WIDTH: u32 = 320;
const HEIGHT: u32 = 180;

struct DebrisSceneAssets {
    floor: MeshHandle3d,
    materials: [DebrisMaterialEntry3d; 4],
}

#[derive(Debug, Serialize)]
struct DebrisProofSummary {
    tier_budget: &'static str,
    input_chunks: u32,
    structural_drawn: u32,
    rubble_drawn: u32,
    cosmetic_drawn: u32,
    cosmetic_dropped: u32,
    lod0_drawn: u32,
    lod1_drawn: u32,
    debris_forward_draws: u32,
    debris_shadow_draws: u32,
    total_debris_draws: u32,
    steady_state_reallocations: u64,
    zero_cost_disabled_exact: bool,
    piece_key_contract_exact: bool,
    fx_digest: String,
    fx_golden_exact: bool,
    ptr_bits: u32,
}

fn upload_debris_assets(
    renderer: &mut Renderer3d,
    gpu: &mut engine_gpu::GpuDevice,
) -> Result<DebrisSceneAssets, engine_gpu::GpuError> {
    let floor = renderer.upload_mesh(gpu, "debris_floor", &generate_ground_plane(28.0, 28.0))?;
    let lod0_mesh = renderer.upload_mesh(
        gpu,
        "debris_chunk_lod0",
        &generate_fractured_chunk_lod0([0.55, 0.48, 0.52]),
    )?;
    let lod1_mesh = renderer.upload_mesh(
        gpu,
        "debris_chunk_lod1",
        &generate_fractured_chunk_lod1([0.50, 0.44, 0.48]),
    )?;
    let stone_tex = renderer.upload_pbr_texture_set(
        gpu,
        "debris_stone",
        &generate_brushed_stone_textures(64),
    )?;
    let metal_tex = renderer.upload_pbr_texture_set(
        gpu,
        "debris_metal",
        &generate_riveted_metal_textures(64),
    )?;
    let materials = [
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.74, 0.72, 0.69], 0.04, 0.82)
                .with_textures(stone_tex, 1.5, 0.75, true),
            lod0_mesh,
            lod1_mesh,
        },
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.66, 0.30, 0.22], 0.02, 0.78)
                .with_textures(stone_tex, 2.0, 0.65, true),
            lod0_mesh,
            lod1_mesh,
        },
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.52, 0.36, 0.21], 0.0, 0.72),
            lod0_mesh,
            lod1_mesh,
        },
        DebrisMaterialEntry3d {
            material: Material3d::pbr([0.46, 0.50, 0.56], 0.85, 0.38)
                .with_textures(metal_tex, 1.5, 0.85, true),
            lod0_mesh,
            lod1_mesh,
        },
    ];
    Ok(DebrisSceneAssets { floor, materials })
}

fn build_debris_scene(assets: &DebrisSceneAssets) -> Scene3d {
    let mut floor_mat = Material3d::pbr([0.46, 0.48, 0.52], 0.02, 0.84);
    floor_mat.checker_scale = 18.0;
    Scene3d {
        camera: Camera3d {
            position_world: [0.0, 5.4, 14.2],
            target_world: [0.0, 2.1, -2.0],
            up: [0.0, 1.0, 0.0],
            fov_y_radians: 48.0_f32.to_radians(),
            near: 0.15,
            far: 120.0,
        },
        sun: DirectionalLight3d {
            direction_to_light: [0.58, 0.90, 0.40],
            color: [1.0, 0.96, 0.90],
            intensity: 2.9,
            shadow_extent: 10.5,
            shadow_far_extent: 28.0,
            csm_split_distance: 15.0,
            csm_max_distance: 52.0,
            shadow_distance: 28.0,
            shadow_focus_world: [0.0, 1.5, -2.0],
            stabilize_texels: true,
        },
        items: vec![DrawItem3d {
            mesh: assets.floor,
            position_world: [0.0, 0.0, -3.0],
            rotation_y_radians: 0.0,
            scale: [1.0, 1.0, 1.0],
            material: floor_mat,
            casts_shadow: false,
            skin_joint_base: None,
        }],
        ..Scene3d::default()
    }
}

fn select_tier_budget(tier: GpuTier) -> (&'static str, DebrisBudget3d) {
    if tier == GpuTier::Tier0WebGl2Compat {
        ("webgl2_compat", DebrisBudget3d::webgl2_compat())
    } else {
        ("desktop_webgpu", DebrisBudget3d::desktop_webgpu())
    }
}

fn run_60_tick_steady_state_check(
    pool: &mut DebrisBatchPool3d,
    scene: &Scene3d,
    material_count: usize,
    budget: &DebrisBudget3d,
) -> Vec<DebrisChunkInput3d> {
    let vp = scene.camera.view_proj_camera_relative(320.0 / 180.0);
    let frustum = FrustumPlanes3d::from_view_proj(vp);
    let mut final_chunks = Vec::new();
    for tick in 0..60u64 {
        let chunks = generate_reference_collapse_chunks(42, tick, 256, 256, 512, [0.0; 3]);
        let _ = pool.prepare_frame(&scene.camera, &frustum, material_count, &chunks, budget, 1);
        if tick == 24 {
            final_chunks = chunks;
        }
    }
    final_chunks
}

fn verify_piece_key_contract(
    scene: &Scene3d,
    materials: &[DebrisMaterialEntry3d],
    chunks: &[DebrisChunkInput3d],
) -> bool {
    let vp = scene.camera.view_proj_camera_relative(320.0 / 180.0);
    let frustum = FrustumPlanes3d::from_view_proj(vp);
    let auth_ok = chunks
        .iter()
        .filter(|c| c.class != DebrisClass3d::CosmeticShard)
        .all(|c| c.key.is_some_and(|k| k.structure > u64::from(u32::MAX)));
    let cosm_ok = chunks
        .iter()
        .filter(|c| c.class == DebrisClass3d::CosmeticShard)
        .all(|c| c.key.is_none());
    let k_a = PieceKey::new(0x0000_0001_0000_0009, 0xDEAD_BEEF);
    let k_b = PieceKey::new(0x0000_0002_0000_0009, 0xDEAD_BEEF);
    let probe = [
        DebrisChunkInput3d {
            key: Some(k_b),
            class: DebrisClass3d::StructuralPiece,
            material_slot: 0,
            position_world: [1.0, 2.0, -2.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.4, 0.4, 0.4],
            tint: [1.0, 1.0, 1.0],
            bounding_radius_local: 1.0,
        },
        DebrisChunkInput3d {
            key: Some(k_a),
            class: DebrisClass3d::StructuralPiece,
            material_slot: 0,
            position_world: [-1.0, 2.0, -2.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.4, 0.4, 0.4],
            tint: [1.0, 1.0, 1.0],
            bounding_radius_local: 1.0,
        },
        DebrisChunkInput3d {
            key: None,
            class: DebrisClass3d::StructuralPiece,
            material_slot: 0,
            position_world: [0.0, 2.0, -2.0],
            rotation_quat: [0.0, 0.0, 0.0, 1.0],
            scale: [0.4, 0.4, 0.4],
            tint: [1.0, 1.0, 1.0],
            bounding_radius_local: 1.0,
        },
    ];
    let mut probe_pool = DebrisBatchPool3d::with_capacity(16);
    let rep = probe_pool.prepare_frame(
        &scene.camera,
        &frustum,
        4,
        &probe,
        &DebrisBudget3d::desktop_webgpu(),
        1,
    );
    let cue_in = Chunk3Input3d {
        key: k_a,
        state: PieceState3d::Intact,
        position_world: [0.0, 2.0, -2.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_m: [0.5, 0.5, 0.5],
    };
    let gone_in = Chunk3Input3d {
        state: PieceState3d::Gone,
        ..cue_in
    };
    let cue_ok = gone_in
        .to_unit_half_extent_debris_chunk(0, 1.0, 1.0, true)
        .is_none()
        && cue_in
            .to_unit_half_extent_debris_chunk(0, 1.0, 1.0, true)
            .is_some_and(|c| {
                (c.position_world[1] - (2.0 - SAG_DRAW_M_3D)).abs() < 1e-9 && c.tint[1] < 0.2
            })
        && DestructionPreset3d::FullCollapse.active_bodies_3d(false) == Some(1_024)
        && DestructionPreset3d::MultiplayerSafe.active_bodies_3d(true) == Some(32)
        && DestructionPreset3d::MultiplayerSafe.as_str() == "multiplayer_safe"
        && debug_piece_colour_rgba8(PieceState3d::Intact, 1.0) == [230, 60, 40, 255]
        && {
            let pdj1_sample = vec![
                FxJournalEvent3d::Damage {
                    tick: 7,
                    structure: 0x0102_0304_0506_0708,
                    piece: 3,
                    kind: DamageKind3d::Explosive,
                    amount: 120.0,
                    position: [1.5, 2.0, -0.5],
                    direction: [0.0, 0.0, -1.0],
                    source: 99,
                },
                FxJournalEvent3d::BondBroken {
                    tick: 8,
                    structure: 0x0102_0304_0506_0708,
                    bond: 11,
                },
                FxJournalEvent3d::Detached {
                    tick: 9,
                    structure: 0x0102_0304_0506_0708,
                    island: vec![4, 5],
                },
                FxJournalEvent3d::Reset {
                    tick: 10,
                    structure: 0x0102_0304_0506_0708,
                },
            ];
            encode_fx_journal_pdj1(&pdj1_sample).is_ok_and(|bytes| {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in &bytes {
                    h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                }
                bytes.len() == 135
                    && h == 0xa010_aa04_0067_0fa9
                    && decode_fx_journal_pdj1(&bytes).as_ref() == Ok(&pdj1_sample)
            })
        };

    let pick_col_lod0 =
        MeshCollider3d::from_mesh(&generate_fractured_chunk_lod0([0.55, 0.48, 0.52]));
    let pick_col_lod1 =
        MeshCollider3d::from_mesh(&generate_fractured_chunk_lod1([0.50, 0.44, 0.48]));
    let lod0_h = materials[0].lod0_mesh;
    let lod1_h = materials[0].lod1_mesh;
    let ray_a = scene.camera.screen_pixel_to_ray(
        scene
            .camera
            .project_world_to_screen([-1.0, 2.0, -2.0], WIDTH, HEIGHT)
            .map_or(160.0, |p| p[0]),
        scene
            .camera
            .project_world_to_screen([-1.0, 2.0, -2.0], WIDTH, HEIGHT)
            .map_or(90.0, |p| p[1]),
        WIDTH,
        HEIGHT,
    );
    let pick_ok = pick_scene_with_debris_3d(
        &ray_a,
        scene,
        Some((&probe_pool, materials, &probe)),
        |mh| {
            if mh == lod0_h {
                Some(&pick_col_lod0)
            } else if mh == lod1_h {
                Some(&pick_col_lod1)
            } else {
                None
            }
        },
        120.0,
    )
    .is_some_and(|hit| probe_pool.resolve_cpu_pick(hit.target) == Some(k_a));

    auth_ok
        && cosm_ok
        && cue_ok
        && pick_ok
        && rep.structural_drawn == 2
        && rep.invalid_key_rejected == 1
        && rep.duplicate_key_rejected == 0
        && probe_pool.accepted_piece_key(0) == Some(k_a)
        && probe_pool.accepted_piece_key(1) == Some(k_b)
        && probe_pool.steady_state_reallocations() == 0
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu =
        engine_gpu::GpuDevice::new_headless_blocking(&engine_gpu::NegotiationPolicy::default())
            .expect("headless GpuDevice init failed");
    println!("{}", gpu.diagnostic_report());

    let mut renderer = Renderer3d::new(
        &mut gpu,
        Renderer3dConfig {
            width: WIDTH,
            height: HEIGHT,
            shadow_map_size: 512,
            enable_shadows: true,
            enable_ssao: false,
            enable_ssr: false,
            enable_cel_outlines: false,
            enable_bloom: false,
            msaa_samples: 1,
            force_cpu_clusters: false,
            force_cpu_culling: false,
            enable_hiz_occlusion: false,
            force_table_mode: None,
            present_format: None,
        },
    )
    .expect("Renderer3d::new failed");

    let assets = upload_debris_assets(&mut renderer, &mut gpu).expect("debris asset upload failed");
    let scene = build_debris_scene(&assets);
    let mut pool = DebrisBatchPool3d::with_capacity(1_024);
    let (tier_budget, budget) = select_tier_budget(gpu.capabilities().tier);

    // Zero-cost disabled proof BEFORE enabling debris.
    let (off_stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene,
            None,
            &mut pool,
            &assets.materials,
            &[],
            &DebrisBudget3d::default(),
        )
        .expect("disabled debris render failed");
    let zero_cost_disabled_exact = !renderer.has_debris_gpu_resources()
        && off_stats.debris_forward_draws == 0
        && off_stats.debris_shadow_draws == 0;

    let chunks = run_60_tick_steady_state_check(&mut pool, &scene, assets.materials.len(), &budget);
    let (stats, _) = renderer
        .render_frame_with_debris(
            &mut gpu,
            &scene,
            None,
            &mut pool,
            &assets.materials,
            &chunks,
            &budget,
        )
        .expect("active debris render failed");

    let summary = DebrisProofSummary {
        tier_budget,
        input_chunks: u32::try_from(chunks.len()).expect("debris chunk count fits in u32"),
        structural_drawn: stats.debris_structural_drawn,
        rubble_drawn: stats.debris_rubble_drawn,
        cosmetic_drawn: stats.debris_cosmetic_drawn,
        cosmetic_dropped: stats.debris_cosmetic_dropped,
        lod0_drawn: stats.debris_lod0_drawn,
        lod1_drawn: stats.debris_lod1_drawn,
        debris_forward_draws: stats.debris_forward_draws,
        debris_shadow_draws: stats.debris_shadow_draws,
        total_debris_draws: stats.debris_forward_draws + stats.debris_shadow_draws,
        steady_state_reallocations: pool.steady_state_reallocations(),
        zero_cost_disabled_exact,
        piece_key_contract_exact: verify_piece_key_contract(&scene, &assets.materials, &chunks),
        fx_digest: format!("{:016x}", engine_gpu_3d::cosmetic_fx_golden_digest()),
        fx_golden_exact: engine_gpu_3d::cosmetic_fx_golden_digest()
            == engine_gpu_3d::EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_3D,
        ptr_bits: usize::BITS,
    };
    println!(
        "Debris 3D proof summary: {}",
        serde_json::to_string_pretty(&summary).unwrap()
    );

    if let Some(out_path) = std::env::args().nth(1) {
        let rgba = gpu
            .readback_rgba8(renderer.ldr_output_texture())
            .expect("readback failed");
        let file = std::fs::File::create(&out_path).expect("failed to create output PNG");
        let w = std::io::BufWriter::new(file);
        let mut enc = png::Encoder::new(w, WIDTH, HEIGHT);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("PNG header write failed");
        writer
            .write_image_data(&rgba)
            .expect("PNG data write failed");
        println!("Saved {out_path} ({WIDTH}x{HEIGHT})");
    }

    // The same invariants `verify_browser.py --scene debris_3d` enforces on both browser
    // backends, so a native exit 0 means they held here too.
    let checks = [
        ("zero_cost_disabled_exact", summary.zero_cost_disabled_exact),
        ("piece_key_contract_exact", summary.piece_key_contract_exact),
        ("fx_golden_exact", summary.fx_golden_exact),
        (
            "steady_state_reallocations == 0",
            summary.steady_state_reallocations == 0,
        ),
    ];
    let failed: Vec<&str> = checks
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(name, _)| *name)
        .collect();
    let caps = gpu.capabilities();
    assert!(
        failed.is_empty(),
        "debris_3d native proof failed {failed:?} on {:?} {:?} ({}): expected every check true; \
         fx_digest={} (expected {:016x}), steady_state_reallocations={}. See the summary above",
        caps.backend,
        caps.tier,
        caps.adapter_name,
        summary.fx_digest,
        engine_gpu_3d::EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_3D,
        summary.steady_state_reallocations,
    );
    println!("debris_3d native proof: all {} checks passed", checks.len());

    renderer.destroy(&mut gpu).expect("renderer destroy failed");
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn main() {}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod wasm_entry {
    use engine_gpu::{GpuDevice, NegotiationPolicy, SurfaceConfig};
    use engine_gpu_3d::{DebrisBatchPool3d, DebrisBudget3d, Renderer3d};
    use wasm_bindgen::JsCast;
    use wasm_bindgen::prelude::*;

    use super::{
        DebrisProofSummary, HEIGHT, Renderer3dConfig, WIDTH, build_debris_scene,
        run_60_tick_steady_state_check, select_tier_budget, upload_debris_assets,
        verify_piece_key_contract,
    };

    #[wasm_bindgen(start)]
    pub fn start() {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);
        wasm_bindgen_futures::spawn_local(async {
            if let Err(err) = run_browser_proof().await {
                log::error!("debris_3d browser error: {err}");
                if let Some(canvas) = find_canvas() {
                    let _ = canvas.set_attribute("data-patina-gpu-error", &err);
                }
            }
        });
    }

    fn find_canvas() -> Option<web_sys::HtmlCanvasElement> {
        let doc = web_sys::window()?.document()?;
        doc.get_element_by_id("engine-canvas")?
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .ok()
    }

    async fn run_browser_proof() -> Result<(), String> {
        let canvas = find_canvas().ok_or_else(|| "missing #engine-canvas".to_owned())?;
        let surface_cfg = SurfaceConfig {
            width: WIDTH,
            height: HEIGHT,
            vsync: true,
            prefer_srgb: false,
        };
        let (mut gpu, mut surface) =
            GpuDevice::new_for_canvas(canvas.clone(), &surface_cfg, &NegotiationPolicy::default())
                .await
                .map_err(|e| e.to_string())?;

        let mut renderer = Renderer3d::new(
            &mut gpu,
            Renderer3dConfig {
                width: WIDTH,
                height: HEIGHT,
                shadow_map_size: 512,
                enable_shadows: true,
                enable_ssao: false,
                enable_ssr: false,
                enable_cel_outlines: false,
                enable_bloom: false,
                msaa_samples: 1,
                force_cpu_clusters: false,
                force_cpu_culling: false,
                enable_hiz_occlusion: false,
                force_table_mode: None,
                present_format: Some(surface.format()),
            },
        )
        .map_err(|e| e.to_string())?;

        let assets = upload_debris_assets(&mut renderer, &mut gpu).map_err(|e| e.to_string())?;
        let scene = build_debris_scene(&assets);
        let mut pool = DebrisBatchPool3d::with_capacity(1_024);
        let (tier_budget, budget) = select_tier_budget(gpu.capabilities().tier);

        // Zero-cost disabled proof BEFORE allocating any debris GPU buffer.
        let (off_stats, _) = renderer
            .render_frame_with_debris(
                &mut gpu,
                &scene,
                None,
                &mut pool,
                &assets.materials,
                &[],
                &DebrisBudget3d::default(),
            )
            .map_err(|e| e.to_string())?;
        let zero_cost_disabled_exact = !renderer.has_debris_gpu_resources()
            && off_stats.debris_forward_draws == 0
            && off_stats.debris_shadow_draws == 0;

        let chunks =
            run_60_tick_steady_state_check(&mut pool, &scene, assets.materials.len(), &budget);

        let frame = surface
            .acquire(&gpu)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "surface did not return a frame".to_owned())?;
        let (stats, _) = renderer
            .render_frame_with_debris(
                &mut gpu,
                &scene,
                Some(&frame),
                &mut pool,
                &assets.materials,
                &chunks,
                &budget,
            )
            .map_err(|e| e.to_string())?;
        gpu.present(frame);

        let summary = DebrisProofSummary {
            tier_budget,
            input_chunks: u32::try_from(chunks.len()).unwrap_or(0),
            structural_drawn: stats.debris_structural_drawn,
            rubble_drawn: stats.debris_rubble_drawn,
            cosmetic_drawn: stats.debris_cosmetic_drawn,
            cosmetic_dropped: stats.debris_cosmetic_dropped,
            lod0_drawn: stats.debris_lod0_drawn,
            lod1_drawn: stats.debris_lod1_drawn,
            debris_forward_draws: stats.debris_forward_draws,
            debris_shadow_draws: stats.debris_shadow_draws,
            total_debris_draws: stats.debris_forward_draws + stats.debris_shadow_draws,
            steady_state_reallocations: pool.steady_state_reallocations(),
            zero_cost_disabled_exact,
            piece_key_contract_exact: verify_piece_key_contract(&scene, &assets.materials, &chunks),
            fx_digest: format!("{:016x}", engine_gpu_3d::cosmetic_fx_golden_digest()),
            fx_golden_exact: engine_gpu_3d::cosmetic_fx_golden_digest()
                == engine_gpu_3d::EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_3D,
            ptr_bits: usize::BITS,
        };

        let stats_json = serde_json::to_string(&stats).map_err(|e| e.to_string())?;
        let proof_json = serde_json::to_string(&summary).map_err(|e| e.to_string())?;
        let report_json =
            serde_json::to_string(gpu.diagnostic_report()).map_err(|e| e.to_string())?;

        let _ = canvas.set_attribute("data-patina-3d-stats", &stats_json);
        let _ = canvas.set_attribute("data-patina-debris-proof", &proof_json);
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
        Ok(())
    }
}
