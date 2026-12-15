
// Native-only extension of sprite.wgsl. Plain sprites have no palette, so
// their spare row attribute carries the exact integer table slot instead.
@group(1) @binding(3) var images: binding_array<texture_2d<f32>, TABLE_SIZE>;

@fragment
fn fs_array(in: VertexOutput) -> @location(0) vec4<f32> {
    let slot = u32(round(in.palette_row));
    let color = textureSampleLevel(images[slot], sprite_sampler, in.uv, 0.0) * in.tint;
    if (color.a <= 0.0) {
        discard;
    }
    return color;
}
