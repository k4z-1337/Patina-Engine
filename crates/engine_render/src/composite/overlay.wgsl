// Scene colour and coverage accumulated together over a transparent clear. Both
// targets store raw sRGB bytes. Keep the same weights on all four channels to
// avoid dark fringes where the pixel canvas meets the native scene.
@fragment
fn fs_overlay(in: VertexOutput) -> @location(0) vec4<f32> {
    let d = vec2<i32>(floor(in.pixel)) - params.dst_origin;
    if (any(d < vec2<i32>(0)) || any(d >= params.dst_size)) {
        return vec4<f32>(0.0);
    }
    let size = vec2<i32>(textureDimensions(scene));
    if (params.scale > 0) {
        let p = (d + params.shift) / params.scale + vec2<i32>(1);
        return textureLoad(scene, clamp(p, vec2<i32>(0), size - vec2<i32>(1)), 0);
    }
    let inner = max(size - vec2<i32>(2), vec2<i32>(1));
    let scale = vec2<f32>(params.dst_size) / vec2<f32>(inner);
    let offset = params.sub_texel_frac;
    let pos = (vec2<f32>(d) + 0.5) / scale + offset - 0.5;
    let w = clamp((fract(pos) - 0.5) * max(scale, vec2<f32>(1.0)) + 0.5,
                  vec2<f32>(0.0), vec2<f32>(1.0));
    // The extra margin is visible only with fractional camera movement.
    // Explicit components avoid integer vector mix in WebGL2's GLSL ES 3.00.
    var last = inner;
    if (offset.x > 0.0) { last.x = size.x - 1; }
    if (offset.y > 0.0) { last.y = size.y - 1; }
    let p = vec2<i32>(floor(pos)) + vec2<i32>(1);
    let a = clamp(p, vec2<i32>(1), last);
    let b = clamp(p + vec2<i32>(1), vec2<i32>(1), last);
    let top = mix(textureLoad(scene, a, 0), textureLoad(scene, vec2<i32>(b.x, a.y), 0), w.x);
    let bottom = mix(textureLoad(scene, vec2<i32>(a.x, b.y), 0), textureLoad(scene, b, 0), w.x);
    return mix(top, bottom, w.y);
}
