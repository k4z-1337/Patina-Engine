fn material_fragment(pixel: vec2<i32>, uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    let band = param_band();
    if uv.y < band.x || uv.y > band.y { return base; }
    let drift = i32(round(sin(f32(pixel.y) * 0.09 + param_phase()) * 2.0));
    return source_pixel(pixel + vec2<i32>(drift, 0));
}
