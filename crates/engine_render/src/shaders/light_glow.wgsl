// How strongly one PostLights light glows at the art texel centre `w` (world px), before its
// colour: the radial band of a point light around `center`, or, for a spot light
// (`cone.w != 0`), the band at its lighting-space distance from a light `cone.z` above its
// ground point `center`, times the cone falloff about `axis`. Mirror of
// `engine_render::light_glow`; Studio's viewport draws the same glow with it.
fn patina_light_glow(
    w: vec2<f32>,
    center: vec2<f32>,
    radius_bands: vec2<f32>,
    cone: vec4<f32>,
    axis: vec4<f32>,
) -> f32 {
    if cone.w == 0.0 {
        let t = clamp(1.0 - distance(w, center) / max(radius_bands.x, 0.0001), 0.0, 1.0);
        let bands = max(radius_bands.y, 1.0);
        return ceil(t * bands) / bands;
    }
    // A spot light lights the ground: the texel is the ground point (w, 0) in lighting space.
    let delta = vec3<f32>(center - w, cone.z);
    let dist = sqrt((delta.x * delta.x + delta.y * delta.y) + delta.z * delta.z);
    let t = clamp(1.0 - dist / max(radius_bands.x, 0.0001), 0.0, 1.0);
    let bands = max(radius_bands.y, 1.0);
    let q = ceil(t * bands) / bands;
    let cosine = dot(-delta / max(dist, 0.000001), axis.xyz);
    if cone.x <= cone.y + 0.00001 {
        return select(0.0, q, cosine >= cone.y);
    }
    let s = clamp((cosine - cone.y) / (cone.x - cone.y), 0.0, 1.0);
    return q * (s * s * (3.0 - 2.0 * s));
}
