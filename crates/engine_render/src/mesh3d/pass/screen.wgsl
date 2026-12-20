// The two draws are mutually exclusive. The uniform is either the camera clear
// colour or the scaled aperture in source pixels (origin.xy, size.zw).
struct NativeDraw {
    value: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: NativeDraw;
@group(0) @binding(1) var resolved: texture_2d<f32>;
@group(0) @binding(2) var bilinear: sampler;

@fragment
fn fs_background(in: FullscreenOut) -> @location(0) vec4<f32> {
    return params.value;
}

@fragment
fn fs_resample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let origin = params.value.xy;
    let size = params.value.zw;
    let half_pixel = vec2<f32>(0.5);
    // Restrict both taps of the linear filter to the scaled aperture. No bar
    // texel may bleed into the first or last physical pixel of the scene.
    let texel = clamp(origin + in.uv * size, origin + half_pixel, origin + size - half_pixel);
    let uv = texel / vec2<f32>(textureDimensions(resolved));
    return textureSampleLevel(resolved, bilinear, uv, 0.0);
}
