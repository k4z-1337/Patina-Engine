//! Dual native + browser (`wasm32-unknown-unknown`) 2D destruction `ArtQuad` batching & CPU/GPU
//! parity proof rendered 100% through `engine_gpu_2d` + `engine_gpu` with zero `wgpu` or
//! `engine_destruction` dependency.

use std::io::Write;

use engine_gpu::{BlendMode, GpuDevice, NegotiationPolicy, TextureHandle};
use engine_gpu_2d::{
    Camera2d, CollapsePhase2d, CosmeticFxPool2d, DamageKind2d, DestructionArtCache2d,
    DestructionBatch2d, DestructionPreset2d, EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D, FrameStats2d,
    FxJournalEvent2d, Layer2d, Renderer2d, Renderer2dConfig, Sprite2d,
    cosmetic_fx_golden_digest_2d, decode_fx_journal_pdj1, encode_fx_journal_pdj1,
    generate_brick_wall_210_fixture, generate_dollhouse_27_fixture, rasterize,
};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use serde::Serialize;

const W: u32 = 160;
const H: u32 = 90;

#[derive(Debug, Clone, Serialize)]
struct Destruction2dProofSummary {
    ptr_bits: u32,
    zero_cost_disabled_exact: bool,
    fx_disabled_zero_bytes: bool,
    fx_golden_exact: bool,
    fx_digest: String,
    cpu_standing_reconstructs_art_exact: bool,
    steady_state_reallocations: u32,
    wall_draws_standing: u32,
    wall_draws_peak: u32,
    wall_draws_settled: u32,
    dollhouse_draws_standing: u32,
    dollhouse_draws_peak: u32,
    dollhouse_draws_settled: u32,
    combined_pieces_drawn: u32,
    combined_sprite_draws: u32,
    cpu_rgb_zlib_hex: String,
}

fn build_cpu_reference_rgb_zlib_hex(
    combined_quads: &[engine_gpu_2d::ArtQuad],
    wall_art: &engine_gpu_2d::Art,
    dh_art: &engine_gpu_2d::Art,
) -> String {
    let mut canvas = vec![0u8; (W * H * 4) as usize];
    for px in canvas.as_chunks_mut::<4>().0 {
        *px = [14, 18, 28, 255];
    }
    // Paint floor `[0..160, 78..90]` matching `floor` Sprite2d
    for y in 78..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            canvas[i..i + 4].copy_from_slice(&[58, 68, 82, 255]);
        }
    }
    // Paint `ArtQuad`s via exact CPU `rasterize` oracle
    rasterize(
        combined_quads,
        |id| match id {
            5 => Some(wall_art),
            42 => Some(dh_art),
            _ => None,
        },
        &mut canvas,
        W,
        H,
        [0.0, 0.0],
    );
    // Paint HUD badge `[4..28, 4..10]` matching `hud` Sprite2d on `Layer2d::UI`
    for y in 4..10u32 {
        for x in 4..28u32 {
            let i = ((y * W + x) * 4) as usize;
            canvas[i..i + 4].copy_from_slice(&[232, 238, 246, 255]);
        }
    }

    let mut rgb = Vec::with_capacity((W * H * 3) as usize);
    for px in canvas.as_chunks::<4>().0 {
        rgb.extend_from_slice(&[px[0], px[1], px[2]]);
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    let _ = enc.write_all(&rgb);
    let compressed = enc.finish().unwrap_or_default();
    let mut hex = String::with_capacity(compressed.len() * 2);
    for b in compressed {
        use std::fmt::Write as _;
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

fn run_proof(
    gpu: &mut GpuDevice,
) -> Result<
    (
        Renderer2d,
        TextureHandle,
        FrameStats2d,
        Destruction2dProofSummary,
    ),
    engine_gpu::GpuError,
> {
    let mut renderer = Renderer2d::new(
        gpu,
        Renderer2dConfig {
            width: W,
            height: H,
            clear_rgba8: [14, 18, 28, 255],
            include_lighting_feature: false,
            ..Renderer2dConfig::default()
        },
    )?;
    let camera = Camera2d {
        center: [80.0, 45.0],
        viewport_px: [W, H],
        snap_to_texels: true,
    };

    // 1. Verify strict zero cost when disabled/empty
    let base_res = gpu.resource_stats();
    let mut cache = DestructionArtCache2d::new();
    let mut batch = DestructionBatch2d::new(0);
    let (wall_art, wall_peak) =
        generate_brick_wall_210_fixture(5, [96.0, 78.0], CollapsePhase2d::PeakCollapse, true);
    let rep_off = batch.prepare_art_quads(&cache, &wall_peak);
    let zero_cost_disabled_exact = !rep_off.enabled
        && rep_off.emitted_sprites == 0
        && batch.capacity() == 0
        && gpu.resource_stats() == base_res;
    let fx_disabled_zero_bytes = CosmeticFxPool2d::default().reserved_bytes() == 0;
    let fx_digest_u64 = cosmetic_fx_golden_digest_2d();
    let pdj1_sample = vec![
        FxJournalEvent2d::Damage {
            tick: 7,
            structure: 0x0102_0304_0506_0708,
            piece: 3,
            kind: DamageKind2d::Explosive,
            amount: 120.0,
            position: [1.5, 2.0, -0.5],
            direction: [0.0, 0.0, -1.0],
            source: 99,
        },
        FxJournalEvent2d::BondBroken {
            tick: 8,
            structure: 0x0102_0304_0506_0708,
            bond: 11,
        },
        FxJournalEvent2d::Detached {
            tick: 9,
            structure: 0x0102_0304_0506_0708,
            island: vec![4, 5],
        },
        FxJournalEvent2d::Reset {
            tick: 10,
            structure: 0x0102_0304_0506_0708,
        },
    ];
    let pdj1_ok = encode_fx_journal_pdj1(&pdj1_sample).is_ok_and(|bytes| {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in &bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        bytes.len() == 135
            && h == 0xa010_aa04_0067_0fa9
            && decode_fx_journal_pdj1(&bytes).as_ref() == Ok(&pdj1_sample)
    }) && DestructionPreset2d::MultiplayerSafe.as_str() == "multiplayer_safe";
    let fx_golden_exact = fx_digest_u64 == EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D && pdj1_ok;
    let fx_digest = format!("{fx_digest_u64:016x}");

    // 2. Verify standing 210-brick wall ArtQuads reconstruct source Art pixel-for-pixel on 32/64-bit
    let (_, wall_stand_exact) =
        generate_brick_wall_210_fixture(5, [64.0, 64.0], CollapsePhase2d::Standing, true);
    let mut stand_canvas = vec![0u8; 128 * 64 * 4];
    rasterize(
        &wall_stand_exact,
        |id| (id == 5).then_some(&wall_art),
        &mut stand_canvas,
        128,
        64,
        [0.0, 0.0],
    );
    let cpu_standing_reconstructs_art_exact = stand_canvas == wall_art.rgba8;

    // 3. Draw-call invariance across Standing -> PeakCollapse -> SettledRubble
    batch.set_enabled(true);
    batch.reserve_capacity(512);
    cache.upload_or_bind_art(&mut renderer, gpu, 5, &wall_art)?;

    let floor_tex = renderer.register_rgba8_texture(gpu, "floor", 1, 1, &[58, 68, 82, 255])?;
    let hud_tex = renderer.register_rgba8_texture(gpu, "hud", 1, 1, &[232, 238, 246, 255])?;
    let wrap_scene = |destruct: &[Sprite2d]| -> Vec<Sprite2d> {
        let mut s = Vec::with_capacity(destruct.len() + 2);
        let mut floor = Sprite2d::new(floor_tex, [0.0, 78.0], [160.0, 12.0]);
        floor.layer = Layer2d::GROUND;
        floor.blend = BlendMode::Opaque;
        floor.stable_id = 1;
        s.push(floor);
        s.extend_from_slice(destruct);
        let mut hud = Sprite2d::new(hud_tex, [4.0, 4.0], [24.0, 6.0]);
        hud.layer = Layer2d::UI;
        hud.stable_id = 2;
        s.push(hud);
        s
    };

    let mut steady_reallocs = 0u32;
    let mut wall_draws = [0u32; 3];
    for (i, ph) in [
        CollapsePhase2d::Standing,
        CollapsePhase2d::PeakCollapse,
        CollapsePhase2d::SettledRubble,
    ]
    .into_iter()
    .enumerate()
    {
        let (_, q) = generate_brick_wall_210_fixture(5, [96.0, 78.0], ph, false);
        let rep = batch.prepare_art_quads(&cache, &q);
        steady_reallocs += rep.steady_state_reallocations;
        let scene = wrap_scene(batch.sprites());
        let (_, st) = renderer.render(gpu, &camera, &scene, None)?;
        wall_draws[i] = st.sprite_draw_calls;
    }

    let (dh_art, _) =
        generate_dollhouse_27_fixture(42, [34.0, 78.0], CollapsePhase2d::Standing, false);
    cache.upload_or_bind_art(&mut renderer, gpu, 42, &dh_art)?;
    let mut dh_draws = [0u32; 3];
    for (i, ph) in [
        CollapsePhase2d::Standing,
        CollapsePhase2d::PeakCollapse,
        CollapsePhase2d::SettledRubble,
    ]
    .into_iter()
    .enumerate()
    {
        let (_, q) = generate_dollhouse_27_fixture(42, [34.0, 78.0], ph, false);
        let rep = batch.prepare_art_quads(&cache, &q);
        steady_reallocs += rep.steady_state_reallocations;
        let scene = wrap_scene(batch.sprites());
        let (_, st) = renderer.render(gpu, &camera, &scene, None)?;
        dh_draws[i] = st.sprite_draw_calls;
    }

    // 4. Final presented frame: simultaneous PeakCollapse 210-brick wall + 27-piece dollhouse
    let (_, mut combined) =
        generate_brick_wall_210_fixture(5, [110.0, 78.0], CollapsePhase2d::PeakCollapse, true);
    let (_, dh_left) =
        generate_dollhouse_27_fixture(42, [34.0, 78.0], CollapsePhase2d::PeakCollapse, true);
    combined.extend(dh_left);
    let cpu_rgb_zlib_hex = build_cpu_reference_rgb_zlib_hex(&combined, &wall_art, &dh_art);

    let rep_comb = batch.prepare_art_quads(&cache, &combined);
    steady_reallocs += rep_comb.steady_state_reallocations;
    let final_scene = wrap_scene(batch.sprites());
    let (final_tex, final_stats) = renderer.render(gpu, &camera, &final_scene, None)?;

    let summary = Destruction2dProofSummary {
        ptr_bits: usize::BITS,
        zero_cost_disabled_exact,
        fx_disabled_zero_bytes,
        fx_golden_exact,
        fx_digest,
        cpu_standing_reconstructs_art_exact,
        steady_state_reallocations: steady_reallocs,
        wall_draws_standing: wall_draws[0],
        wall_draws_peak: wall_draws[1],
        wall_draws_settled: wall_draws[2],
        dollhouse_draws_standing: dh_draws[0],
        dollhouse_draws_peak: dh_draws[1],
        dollhouse_draws_settled: dh_draws[2],
        combined_pieces_drawn: rep_comb.emitted_sprites,
        combined_sprite_draws: final_stats.sprite_draw_calls,
        cpu_rgb_zlib_hex,
    };
    Ok((renderer, final_tex, final_stats, summary))
}

#[cfg(not(target_family = "wasm"))]
fn main() {
    env_logger::init();
    let mut gpu = GpuDevice::new_headless_blocking(&NegotiationPolicy::default())
        .expect("headless GPU device");
    println!("{}", gpu.diagnostic_report());
    let (renderer, tex, stats, summary) = run_proof(&mut gpu).expect("run_proof");
    let pixels = gpu.readback_rgba8(tex).expect("readback");
    println!("stats: {stats:?}");
    println!(
        "destruction_2d_summary: ptr_bits={} wall_draws=[{}, {}, {}] dh_draws=[{}, {}, {}] combined_draws={} fx_digest={} fx_golden_exact={}",
        summary.ptr_bits,
        summary.wall_draws_standing,
        summary.wall_draws_peak,
        summary.wall_draws_settled,
        summary.dollhouse_draws_standing,
        summary.dollhouse_draws_peak,
        summary.dollhouse_draws_settled,
        summary.combined_sprite_draws,
        summary.fx_digest,
        summary.fx_golden_exact,
    );
    if let Some(out) = std::env::args().nth(1) {
        let file = std::fs::File::create(&out).expect("create PNG");
        let mut enc = png::Encoder::new(file, W, H);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().expect("header");
        w.write_image_data(&pixels).expect("pixels");
        println!("wrote 2D destruction PNG to {out}");
    }
    renderer.destroy(&mut gpu).expect("destroy");
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
fn main() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);

    wasm_bindgen_futures::spawn_local(async {
        use wasm_bindgen::JsCast;

        let window = web_sys::window().expect("window");
        let doc = window.document().expect("document");
        let canvas = doc
            .get_element_by_id("engine-canvas")
            .expect("#engine-canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("HtmlCanvasElement");
        let cw = W * 2;
        let ch = H * 2;
        canvas.set_width(cw);
        canvas.set_height(ch);

        let cfg = engine_gpu::SurfaceConfig {
            width: cw,
            height: ch,
            vsync: true,
            prefer_srgb: false,
        };
        let (mut gpu, mut surface) =
            match GpuDevice::new_for_canvas(canvas.clone(), &cfg, &NegotiationPolicy::default())
                .await
            {
                Ok(pair) => pair,
                Err(err) => {
                    let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                    return;
                }
            };

        let (mut renderer, out_tex, stats, summary) = match run_proof(&mut gpu) {
            Ok(res) => res,
            Err(err) => {
                let _ = canvas.set_attribute("data-patina-gpu-error", &err.to_string());
                return;
            }
        };

        if let Some(frame) = surface.acquire(&gpu).expect("acquire") {
            renderer
                .present_to_surface(&mut gpu, surface.format(), &frame, out_tex)
                .expect("present_to_surface");
            gpu.present(frame);
        }

        let report_json = serde_json::to_string(gpu.diagnostic_report()).unwrap_or_default();
        let stats_json = serde_json::to_string(&stats).unwrap_or_default();
        let summary_json = serde_json::to_string(&summary).unwrap_or_default();
        let _ = canvas.set_attribute("data-patina-gpu-report", &report_json);
        let _ = canvas.set_attribute("data-patina-2d-stats", &stats_json);
        let _ = canvas.set_attribute("data-patina-debris-proof", &summary_json);
        let _ = canvas.set_attribute("data-patina-gpu-ready", "1");
        log::info!("{}", gpu.diagnostic_report().adapter_summary_line());
    });
}

#[cfg(all(target_family = "wasm", not(target_os = "unknown")))]
fn main() {}
