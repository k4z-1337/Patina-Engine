fn material_fragment(pixel: vec2<i32>, uv: vec2<f32>, base: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(mix(base.rgb, param_tint().rgb, clamp(param_strength(), 0.0, 1.0)), base.a);
}
