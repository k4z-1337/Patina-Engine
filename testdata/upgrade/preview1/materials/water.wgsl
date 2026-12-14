fn material_vertex(uv: vec2<f32>) -> vec2<f32> {
    return uv;
}
fn material_fragment(pixel: vec2<i32>, uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    if uv.y < 0.5 { return base; }
    let shift = i32(round(sin(f32(pixel.y) * 0.18 + param_phase()) * param_shift()));
    return source_pixel(pixel + vec2<i32>(shift, 0));
}
