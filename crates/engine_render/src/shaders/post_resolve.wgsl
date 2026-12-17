struct ResolveParams {
    flags: vec4<u32>,                  // x srgb output, y bloom, z fog (0 off, 1 flat, 2 noise), w vignette
    bloom_l0: vec4<f32>,               // xy level-0 size (texels), zw bloom anchor (target texels)
    bloom_params: vec4<f32>,           // x scene density, y intensity
    fog_color_opacity: vec4<f32>,      // raw sRGB rgb, opacity
    fog_params: vec4<f32>,             // xy drift offset (world px, whole scene texels), z noise_world_px
    vignette_color_opacity: vec4<f32>, // raw sRGB rgb, edge opacity
    vignette_params: vec4<f32>,        // x width in logical px (>= 1)
};

@group(0) @binding(1) var<uniform> resolve: ResolveParams;
@group(0) @binding(2) var post_target: texture_2d<f32>;
@group(0) @binding(3) var bloom_glow: texture_2d<f32>;
@group(0) @binding(4) var fog_noise: texture_2d<f32>;
@group(0) @binding(5) var bloom_linear: sampler;

// Tileable 2D noise, manual bilinear with textureLoad (no 3D textures, no float modulo of
// negative ints: GLSL ES 3.00 `%` is undefined for negative operands).
fn fog_density(w: vec2<f32>) -> f32 {
    let size = textureDimensions(fog_noise);
    let sizef = vec2<f32>(size);
    let n = w / resolve.fog_params.z - vec2<f32>(0.5);
    let wrapped = max(n - sizef * floor(n / sizef), vec2<f32>(0.0));
    let base = floor(wrapped);
    let f = wrapped - base;
    let i0 = min(vec2<u32>(base), size - vec2<u32>(1u));
    let i1 = (i0 + vec2<u32>(1u)) % size;
    let a = textureLoad(fog_noise, i0, 0).r;
    let b = textureLoad(fog_noise, vec2<u32>(i1.x, i0.y), 0).r;
    let c = textureLoad(fog_noise, vec2<u32>(i0.x, i1.y), 0).r;
    let d = textureLoad(fog_noise, i1, 0).r;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// With no output conversion or resolve effects, lights and bars are already in the
// post target. Keep the opaque alpha of fs_post_resolve even if the source differs.
@fragment
fn fs_post_resolve_raw(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(textureLoad(post_target, post_frag_pixel(frag), 0).rgb, 1.0);
}

@fragment
fn fs_post_resolve(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = post_frag_pixel(frag);
    var c = textureLoad(post_target, p, 0).rgb;
    // Letterbox bars and cropped edges pass through untouched.
    if (post_is_visible(p)) {
        let s = post_scene_texel(p);
        if (resolve.flags.y != 0u) {
            let l = (s + resolve.bloom_l0.zw) / resolve.bloom_params.x;
            let glow = textureSampleLevel(bloom_glow, bloom_linear, l / resolve.bloom_l0.xy, 0.0).rgb;
            c = min(c + glow * resolve.bloom_params.y, vec3<f32>(1.0));
        }
        if (resolve.flags.z != 0u) {
            var af = resolve.fog_color_opacity.a;
            if (resolve.flags.z == 2u) {
                // One fog value per scene texel; the pattern travels along +drift.
                let w = post_texel_to_world(floor(s) + vec2<f32>(0.5)) - resolve.fog_params.xy;
                af = af * fog_density(w);
            }
            c = mix(c, resolve.fog_color_opacity.rgb, af);
        }
        if (resolve.flags.w != 0u) {
            let edge = post_logical_px_from_edge(p);
            let av = resolve.vignette_color_opacity.a * max(0.0, 1.0 - edge / resolve.vignette_params.x);
            c = mix(c, resolve.vignette_color_opacity.rgb, av);
        }
    }
    if (resolve.flags.x != 0u) {
        c = srgb_to_linear(c); // hardware re-encodes: exact bytes (ADR-0002 §2 as amended by ADR-0006)
    }
    return vec4<f32>(c, 1.0);
}
