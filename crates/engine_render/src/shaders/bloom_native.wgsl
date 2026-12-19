// One threshold decision per resolved output pixel, after the optional sprite
// overlay and LUT. Even bright letterbox colours contribute no light.
@fragment
fn fs_bloom_bright_native(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = post_frag_pixel(frag);
    if (post_is_visible(p)) {
        let c = textureLoad(bloom_src, p, 0).rgb;
        if (luma601(c) > bloom.threshold) {
            return vec4<f32>(c, 1.0);
        }
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
