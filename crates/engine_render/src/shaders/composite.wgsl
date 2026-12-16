// CompositeUpscale: integer nearest upscale of the SceneTarget to the surface with the
// sub-pixel camera shift, letterbox bars and sRGB-aware output (ADR-0002 sections 2 and 3),
// plus 4-tap sharp-bilinear upscale when dst_size differs from logical_size * scale.
//
// On exact integer multiples every physical pixel picks one scene texel with integer maths
// (textureLoad), so each texel becomes an exact S x S block on every backend. On fractional
// small-window viewports, 4-tap sharp-bilinear via textureLoad keeps flat pixel interiors
// crisp while anti-aliasing only the 1-pixel seam between source texels (WebGPU + WebGL2 safe).
//
// Each case is its own entry point, which `CompositePass` picks on the CPU and scissors: the
// bars outside the aperture, then the aperture with the integer or the sharp-bilinear path.
// One shader holding every case cost a software rasterizer (SwiftShader) the work of the
// cases no pixel took, about 15 ms of a 960x540 frame on two cores (HANDOFF item 310).

struct CompositeUniform {
    surface_size: vec2<f32>,
    sub_texel_frac: vec2<f32>,
    dst_origin: vec2<i32>,
    dst_size: vec2<i32>,
    shift: vec2<i32>,
    scale: i32,
    srgb_output: u32,
    bar_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: CompositeUniform;
@group(0) @binding(1) var scene: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) pixel: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    // Fullscreen triangle: uv (0,0), (2,0), (0,2).
    let uv = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    var out: VertexOutput;
    out.clip_position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.pixel = uv * params.surface_size;
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    let lo = clamped * 12.92;
    let hi = 1.055 * pow(clamped, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, clamped <= vec3<f32>(0.0031308));
}

// Letterbox bars: every output pixel outside the aperture (`CompositePass` scissors the draw).
@fragment
fn fs_bars(in: VertexOutput) -> @location(0) vec4<f32> {
    var bar = params.bar_color.rgb;
    if (params.srgb_output != 0u) {
        bar = srgb_to_linear(bar);
    }
    return vec4<f32>(bar, 1.0);
}

// Inside the aperture when `dst_size == logical_size * scale` for a positive `scale`.
@fragment
fn fs_integer(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.pixel));
    let d = p - params.dst_origin;
    let size = vec2<i32>(textureDimensions(scene));
    let texel = clamp(
        (d + params.shift) / params.scale + vec2<i32>(1),
        vec2<i32>(0),
        size - vec2<i32>(1),
    );
    var color = textureLoad(scene, texel, 0).rgb;
    if (params.srgb_output != 0u) {
        // The hardware re-encodes linear -> sRGB on write, giving back the exact source bytes.
        color = srgb_to_linear(color);
    }
    return vec4<f32>(color, 1.0);
}

// Inside the aperture otherwise: 4-tap sharp-bilinear.
@fragment
fn fs_sharp(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.pixel));
    let d = p - params.dst_origin;
    let size = vec2<i32>(textureDimensions(scene));
    let logical_size = max(size - vec2<i32>(2), vec2<i32>(1));
    let raw_scale_xy = max(
        vec2<f32>(params.dst_size) / vec2<f32>(logical_size),
        vec2<f32>(0.0001),
    );
    let sharpness = max(raw_scale_xy, vec2<f32>(1.0));
    let frac = clamp(params.sub_texel_frac, vec2<f32>(0.0), vec2<f32>(1.0));
    let src = (vec2<f32>(d) + vec2<f32>(0.5)) / raw_scale_xy + frac;
    let centered = src - vec2<f32>(0.5);
    let base_floor = floor(centered);
    let f = centered - base_floor;
    let f_sharp = clamp(
        (f - vec2<f32>(0.5)) * sharpness + vec2<f32>(0.5),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    let min_t = vec2<i32>(1);
    var max_tx = logical_size.x;
    if (frac.x > 0.0) {
        max_tx = size.x - 1;
    }
    var max_ty = logical_size.y;
    if (frac.y > 0.0) {
        max_ty = size.y - 1;
    }
    let max_t = vec2<i32>(max_tx, max_ty);
    let base_i = vec2<i32>(base_floor);
    let t0 = clamp(base_i + vec2<i32>(1), min_t, max_t);
    let t1 = clamp(base_i + vec2<i32>(2), min_t, max_t);

    let c00 = srgb_to_linear(textureLoad(scene, vec2<i32>(t0.x, t0.y), 0).rgb);
    let c10 = srgb_to_linear(textureLoad(scene, vec2<i32>(t1.x, t0.y), 0).rgb);
    let c01 = srgb_to_linear(textureLoad(scene, vec2<i32>(t0.x, t1.y), 0).rgb);
    let c11 = srgb_to_linear(textureLoad(scene, vec2<i32>(t1.x, t1.y), 0).rgb);
    let top = mix(c00, c10, f_sharp.x);
    let bot = mix(c01, c11, f_sharp.x);
    var blended = mix(top, bot, f_sharp.y);
    if (params.srgb_output == 0u) {
        blended = linear_to_srgb(blended);
    }
    return vec4<f32>(blended, 1.0);
}
