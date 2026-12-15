struct LightIn {
    @location(0) center: vec2<f32>,
    @location(1) radius_bands: vec2<f32>,
    @location(2) color: vec4<f32>,
    // A spot light's (cos_inner, cos_outer, height, 1) and unit axis; zero for a point light.
    @location(3) cone: vec4<f32>,
    @location(4) axis: vec4<f32>,
};

struct LightOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) center: vec2<f32>,
    @location(1) radius_bands: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) @interpolate(flat) cone: vec4<f32>,
    @location(4) @interpolate(flat) axis: vec4<f32>,
};

@vertex
fn vs_light(@builtin(vertex_index) vertex_index: u32, light: LightIn) -> LightOut {
    // Strip corners as sprite.wgsl:41-42. The quad is the light disc + 1 scene texel, mapped with the
    // same shift / sub-texel frac the composite used, so it moves with the art.
    let corner = vec2<f32>(f32(vertex_index & 1u), f32((vertex_index >> 1u) & 1u));
    let reach = light.radius_bands.x + 1.0 / post_view.zoom;
    let world = light.center + (corner * 2.0 - vec2<f32>(1.0)) * reach;
    let pixel = post_texel_to_pixel(post_world_to_texel(world));
    var out: LightOut;
    out.clip_position = vec4<f32>(
        pixel.x / post_view.surface_size.x * 2.0 - 1.0,
        1.0 - pixel.y / post_view.surface_size.y * 2.0,
        0.0,
        1.0
    );
    out.center = light.center;
    out.radius_bands = light.radius_bands;
    out.color = light.color;
    out.cone = light.cone;
    out.axis = light.axis;
    return out;
}

@fragment
fn fs_light(in: LightOut) -> @location(0) vec4<f32> {
    // Evaluated at the centre of the art texel shown at this pixel: bands step on texel edges.
    let p = post_frag_pixel(in.clip_position);
    let w = post_texel_to_world(floor(post_scene_texel(p)) + vec2<f32>(0.5));
    let glow = patina_light_glow(w, in.center, in.radius_bands, in.cone, in.axis);
    return vec4<f32>(in.color.rgb * glow, 0.0);
}
