// Phase 2 3D Route A2 Surface, Local-Light & Stabilized Cascaded Shadow Shader (ADR-0010 M2–M5):
// - Matches `engine_mesh::Vertex3d` (64 B, @location(0..4)) and `engine_mesh::MeshInstanceGpu`
//   (128 B, @location(5..12): 5 + 8 = 13 <= 16 WebGL2 vertex attributes, 0 storage buffers).
// - Matches `engine_mesh::MaterialUniform3d` (96 B) bit-for-bit.
// - Supports both `ShadingModel3d::Pbr` (punctual-calibrated Cook-Torrance GGX + Schlick Fresnel
//   + hemispherical `SkyLight`) and `ShadingModel3d::StylizedBanded` (`ADR-0007` §2 wrapped
//   ceiling bands `Band_s(wrap(N·L))`, `v_k` shadow visibility, `Sky(N)`, unoccluded `E_ref(+Y)`
//   ratio, and view-grazing rim lift), sharing `g * light_band(|P_j - P|, r_j, b_j) * cone_j`
//   local-lamp (`PointLight2d + LightHeight` & `SpotLight`) parity across up to `32` local lights.
// - Evaluates 1- or 2-cascade stabilized directional shadows from a 2D `Depth24Plus` atlas using
//   `textureSampleCompareLevel` + `sampler_comparison` (`3×3` 9-tap hardware-bilinear PCF or 1-tap
//   texel-centered hard step; 0 implicit-derivative depth compares, 0 depth-array bindings).
// - 100% WebGL2 / GLSL ES 3.00 compatible (uniform control-flow `textureSample`, non-uniform-safe
//   `textureSampleCompareLevel`, 0 storage buffers, 0 deny-listed bitfield builtins, 0 int `mix`).

const PI: f32 = 3.141592653589793;
const MAX_DIR_LIGHTS: u32 = 4u;
const MAX_LOCAL_LIGHTS: u32 = 32u;

const MAT_TEX_BASE_COLOR: u32 = 1u;
const MAT_TEX_METALLIC_ROUGHNESS: u32 = 2u;
const MAT_TEX_NORMAL: u32 = 4u;
const MAT_TEX_OCCLUSION: u32 = 8u;
const MAT_TEX_EMISSIVE: u32 = 16u;

struct Frame3dUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    // xyz: camera world position (Y-up metres), w: camera exposure (> 0)
    camera_pos_exposure: vec4<f32>,
    // x: viewport width, y: viewport height, z: near, w: far
    viewport_near_far: vec4<f32>,
    // x: tonemap_mode (0=None, 1=PbrNeutral, 2=AcesFitted), y: encode_srgb (1=raw sRGB target), zw: reserved
    flags: vec4<u32>,
};

struct LocalLight3dUniform {
    // xyz: light world position in Y-up metres, w: reach radius in metres (> 0)
    position_radius: vec4<f32>,
    // xyz: linear RGB `color * intensity`, w: radial ceiling band count `b_j` (>= 1)
    color_bands: vec4<f32>,
    // xyz: unit cone axis direction in Y-up (from light outward), w: is_spot (1.0 spot, 0.0 point)
    direction_kind: vec4<f32>,
    // x: cos(inner_half_angle), y: cos(outer_half_angle), zw: reserved
    cone_cosines: vec4<f32>,
};

struct LightRig3dUniform {
    // xyz: SkyLight.sky linear RGB, w: SkyLight.intensity
    sky_color_intensity: vec4<f32>,
    // xyz: SkyLight.ground_bounce linear RGB, w: global lamp scale g (`LookSettings::lights.intensity`)
    ground_bounce_lamp_scale: vec4<f32>,
    // xyz: precomputed ADR-0007 `E_ref(+Y)` linear RGB (or vec3(1.0) without LightReference), w: max_gain
    stylized_ref_e_up: vec4<f32>,
    // x: rig_exposure (`LightingSettings::exposure`), y: has_reference (1.0 or 0.0), z: ref_wrap, w: ref_sun_bands
    stylized_ref_exposure: vec4<f32>,
    // x: dir_count (0..=4), y: local_count (0..=32), zw: reserved
    counts: vec4<u32>,
    // [k].xyz: unit vector TOWARD directional light k in right-handed Y-up (`xyh_to_yup(dir)`), [k].w: shadows flag
    dir_directions: array<vec4<f32>, 4>,
    // [k].xyz: linear RGB `color * intensity`, [k].w: intensity
    dir_colors: array<vec4<f32>, 4>,
    // [j]: up to 32 frustum-culled local point/spot lights (`64 B * 32 = 2,048 B`)
    local_lights: array<LocalLight3dUniform, 32>,
};

struct Shadow3dUniform {
    // World -> cascade [0, 1]-depth orthographic clip matrices (Cascade 0 and Cascade 1).
    cascade_view_proj: array<mat4x4<f32>, 2>,
    // [c]: (scale_u, scale_v, offset_u, offset_v) mapping [0, 1]^2 tile UV -> atlas UV.
    cascade_uv_scale_offset: array<vec4<f32>, 2>,
    // [c]: (u_min, v_min, u_max, v_max) inner PCF-safe clamp rect inside cascade tile.
    cascade_uv_bounds: array<vec4<f32>, 2>,
    // x: cascade_0_split_far, y: max_distance, z: cascade_0_world_texel_size, w: cascade_1_world_texel_size
    splits_and_texel_sizes: vec4<f32>,
    // x: normal_bias_texels, y: cascade_0_receiver_depth_bias_ndc, z: 1.0 / atlas_width, w: 1.0 / atlas_height
    bias_and_inv_atlas: vec4<f32>,
    // x: cascade_1_receiver_depth_bias_ndc, y: fade_start_distance (0.9 * max_distance), z: inv_fade_span, w: reserved
    cascade1_bias_and_fade: vec4<f32>,
    // x: enabled (0/1), y: cascade_count (1/2), z: shadowed_dir_index (0..3), w: pcf_3x3 (0/1)
    flags: vec4<u32>,
};

struct Atmosphere3dUniform {
    // x: sigma_0 (effective_fog_density * density_scale, >= 0), y: base_height_m, z: height_falloff_per_m (>= 0), w: start_distance_m (>= 0)
    fog_geometry: vec4<f32>,
    // xyz: linear RGB base horizon fog inscattering radiance (pre-exposure), w: max_opacity (0..=1)
    fog_inscatter_and_max_opacity: vec4<f32>,
    // xyz: primary directional light linear RGB `color * intensity`, w: sun_inscatter_strength (>= 0)
    fog_sun_color_and_strength: vec4<f32>,
    // xyz: primary directional light unit direction `L_sun` in Y-up, w: sun_inscatter_power (>= 1)
    fog_sun_dir_and_power: vec4<f32>,
    // x: sky_horizon_power, y: sky_horizon_glow_strength, z: sun_disc_cos_inner, w: sun_disc_cos_outer
    sky_curve_and_sun_disc: vec4<f32>,
    // x: sun_disc_intensity, y: star_intensity_effective, z: cloud_cover, w: cloud_desaturation
    sky_radiance_and_weather: vec4<f32>,
    // x: clock_phase_radians, y: sky_horizon_fog_blend, z: effective_fog_density, w: reserved
    sky_clock_and_fog_blend: vec4<f32>,
    // x: fog_enabled (0/1), y: sky_enabled (0/1), z: has_primary_sun (0/1), w: reserved
    flags: vec4<u32>,
};

// Exact 96-byte mirror of `engine_mesh::MaterialUniform3d`.
struct MaterialUniform3d {
    base_color_linear: vec4<f32>,
    // xyz: linear HDR emissive RGB (`emissive * intensity`), w: alpha_cutoff
    emissive_and_cutoff: vec4<f32>,
    // x: metallic, y: roughness, z: normal_scale, w: occlusion_strength
    pbr_params: vec4<f32>,
    // xy: uv_scale, zw: uv_offset
    uv_scale_offset: vec4<f32>,
    // x: stylized_wrap, y: rim_strength, zw: reserved (M8 weather deferred)
    stylized_params: vec4<f32>,
    // x: tex_presence_mask, y: alpha_mode_id (0=Opaque, 1=Mask, 2=Blend),
    // z: shading_model_id | (unlit << 8), w: f32::to_bits(bands)
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> frame: Frame3dUniform;
@group(0) @binding(1) var<uniform> lights: LightRig3dUniform;
@group(0) @binding(2) var shadow_atlas_tex: texture_depth_2d;
@group(0) @binding(3) var shadow_comp_sampler: sampler_comparison;
@group(0) @binding(4) var<uniform> shadows: Shadow3dUniform;
@group(0) @binding(5) var<uniform> atmosphere: Atmosphere3dUniform;

@group(1) @binding(0) var<uniform> material: MaterialUniform3d;
@group(1) @binding(1) var base_color_tex: texture_2d<f32>;
@group(1) @binding(2) var metallic_roughness_tex: texture_2d<f32>;
@group(1) @binding(3) var normal_tex: texture_2d<f32>;
@group(1) @binding(4) var occlusion_tex: texture_2d<f32>;
@group(1) @binding(5) var emissive_tex: texture_2d<f32>;
@group(1) @binding(6) var material_sampler: sampler;

struct MeshVertexInput {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color0: vec4<f32>,
    @location(5) model_col0: vec4<f32>,
    @location(6) model_col1: vec4<f32>,
    @location(7) model_col2: vec4<f32>,
    @location(8) model_col3: vec4<f32>,
    @location(9) normal_col0: vec4<f32>,
    @location(10) normal_col1: vec4<f32>,
    @location(11) normal_col2: vec4<f32>,
    @location(12) tint_rgba: vec4<f32>,
};

struct MeshVaryings {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) receive_shadow: f32,
};

@vertex
fn vs_main(in: MeshVertexInput) -> MeshVaryings {
    let model = mat4x4<f32>(in.model_col0, in.model_col1, in.model_col2, in.model_col3);
    let world_p4 = model * vec4<f32>(in.pos, 1.0);
    let world_pos = world_p4.xyz;

    // `normal_col0..2` already holds `(M_3x3^-1)^T`, which preserves outward normal orientation
    // even under negative-determinant mirrored transforms (`det_sign` stored in `normal_col0.w`,
    // `no_receive_shadow` flag stored in `normal_col1.w`).
    let normal_mat = mat3x3<f32>(
        in.normal_col0.xyz,
        in.normal_col1.xyz,
        in.normal_col2.xyz,
    );
    let det_sign = select(1.0, -1.0, in.normal_col0.w < 0.0);
    let raw_n = normal_mat * in.normal;
    let world_n = raw_n / max(length(raw_n), 1e-6);

    let raw_t = (model * vec4<f32>(in.tangent.xyz, 0.0)).xyz;
    let world_t = raw_t / max(length(raw_t), 1e-6);

    var out: MeshVaryings;
    out.clip_position = frame.view_proj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    out.world_normal = world_n;
    out.world_tangent = vec4<f32>(world_t, in.tangent.w * det_sign);
    out.uv = in.uv0 * material.uv_scale_offset.xy + material.uv_scale_offset.zw;
    out.color = in.color0 * in.tint_rgba;
    out.receive_shadow = select(1.0, 0.0, in.normal_col1.w > 0.5);
    return out;
}

fn sample_shadow_cascade(
    scale_off: vec4<f32>,
    bounds: vec4<f32>,
    tile_uv: vec2<f32>,
    clip_z: f32,
    receiver_depth_bias_ndc: f32,
) -> f32 {
    let raw_uv_center = tile_uv * scale_off.xy + scale_off.zw;
    let clamped_center = clamp(raw_uv_center, bounds.xy, bounds.zw);
    let depth_ref = clamp(clip_z - receiver_depth_bias_ndc, 0.0, 1.0);
    let texel_step = shadows.bias_and_inv_atlas.zw;

    if (shadows.flags.w != 0u) {
        var acc: f32 = 0.0;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                let uv = clamped_center + vec2<f32>(f32(dx), f32(dy)) * texel_step;
                acc = acc + textureSampleCompareLevel(
                    shadow_atlas_tex,
                    shadow_comp_sampler,
                    uv,
                    depth_ref,
                );
            }
        }
        return acc * (1.0 / 9.0);
    }

    // `pcf_3x3 == false`: snap to exact shadow texel centre so the linear comparison sampler
    // evaluates a crisp 1-tap binary `{0.0, 1.0}` comparison step without needing a 2nd sampler.
    let snapped_uv = clamp(
        (floor(raw_uv_center / max(texel_step, vec2<f32>(1e-6))) + vec2<f32>(0.5)) * texel_step,
        bounds.xy,
        bounds.zw,
    );
    return textureSampleCompareLevel(shadow_atlas_tex, shadow_comp_sampler, snapped_uv, depth_ref);
}

fn evaluate_directional_shadow(
    world_pos: vec3<f32>,
    n_geom: vec3<f32>,
    l_dir: vec3<f32>,
) -> f32 {
    if (shadows.flags.x == 0u) {
        return 1.0;
    }
    let view_pos = frame.view * vec4<f32>(world_pos, 1.0);
    let view_depth = -view_pos.z;
    let max_dist = shadows.splits_and_texel_sizes.y;
    if (view_depth >= max_dist) {
        return 1.0;
    }

    // Smooth final-10% max-distance shadow fade (`1.0` at `<= 0.9 * max_dist` -> `0.0` at `max_dist`).
    let fade_start = shadows.cascade1_bias_and_fade.y;
    let inv_fade_span = shadows.cascade1_bias_and_fade.z;
    let distance_fade = clamp(1.0 - max(view_depth - fade_start, 0.0) * inv_fade_span, 0.0, 1.0);

    let slope_scale = clamp(1.0 - max(dot(n_geom, l_dir), 0.0), 0.20, 1.0);
    let normal_bias_texels = shadows.bias_and_inv_atlas.x;

    let texel_c0 = shadows.splits_and_texel_sizes.z;
    let p_c0 = world_pos + n_geom * (normal_bias_texels * texel_c0 * slope_scale);
    let clip_c0 = shadows.cascade_view_proj[0] * vec4<f32>(p_c0, 1.0);
    let tile_uv_c0 = vec2<f32>(clip_c0.x * 0.5 + 0.5, 0.5 - clip_c0.y * 0.5);

    if (shadows.flags.y <= 1u) {
        if (any(tile_uv_c0 < vec2<f32>(0.0))
            || any(tile_uv_c0 > vec2<f32>(1.0))
            || clip_c0.z > 1.0)
        {
            return 1.0;
        }
        let raw_vis = sample_shadow_cascade(
            shadows.cascade_uv_scale_offset[0],
            shadows.cascade_uv_bounds[0],
            tile_uv_c0,
            clip_c0.z,
            shadows.bias_and_inv_atlas.y,
        );
        return mix(1.0, raw_vis, distance_fade);
    }

    // 2-cascade selection: prefer Cascade 0 while inside its split & `[0, 1]²` tile (protected by
    // the >= 2.0-texel post-snap guard margin and `1.5`-texel `cascade_uv_bounds` inset),
    // seamlessly falling back to Cascade 1 across `[split_0, max_distance]`.
    let in_c0_split = view_depth <= shadows.splits_and_texel_sizes.x;
    let in_c0_box = all(tile_uv_c0 >= vec2<f32>(0.0))
        && all(tile_uv_c0 <= vec2<f32>(1.0))
        && clip_c0.z <= 1.0;
    if (in_c0_split && in_c0_box) {
        let raw_vis = sample_shadow_cascade(
            shadows.cascade_uv_scale_offset[0],
            shadows.cascade_uv_bounds[0],
            tile_uv_c0,
            clip_c0.z,
            shadows.bias_and_inv_atlas.y,
        );
        return mix(1.0, raw_vis, distance_fade);
    }

    let texel_c1 = shadows.splits_and_texel_sizes.w;
    let p_c1 = world_pos + n_geom * (normal_bias_texels * texel_c1 * slope_scale);
    let clip_c1 = shadows.cascade_view_proj[1] * vec4<f32>(p_c1, 1.0);
    let tile_uv_c1 = vec2<f32>(clip_c1.x * 0.5 + 0.5, 0.5 - clip_c1.y * 0.5);
    if (any(tile_uv_c1 < vec2<f32>(0.0))
        || any(tile_uv_c1 > vec2<f32>(1.0))
        || clip_c1.z > 1.0)
    {
        return 1.0;
    }
    let raw_vis = sample_shadow_cascade(
        shadows.cascade_uv_scale_offset[1],
        shadows.cascade_uv_bounds[1],
        tile_uv_c1,
        clip_c1.z,
        shadows.cascade1_bias_and_fade.x,
    );
    return mix(1.0, raw_vis, distance_fade);
}

fn d_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn v_smith_ggx_correlated(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = n_dot_l * sqrt(max(n_dot_v * n_dot_v * (1.0 - a2) + a2, 1e-6));
    let gl = n_dot_v * sqrt(max(n_dot_l * n_dot_l * (1.0 - a2) + a2, 1e-6));
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m;
    return f0 + (vec3<f32>(1.0) - f0) * m5;
}

fn f_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m;
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * m5;
}

// ADR-0007 §2 `wrap(x) = clamp((x + w) / (1 + w), 0, 1)`.
fn adr0007_wrap(x: f32, w: f32) -> f32 {
    return clamp((x + w) / (1.0 + max(w, 0.0)), 0.0, 1.0);
}

// ADR-0007 §2 `Band_s(x) = ceil(x * s) / s`.
fn adr0007_band(x: f32, s: f32) -> f32 {
    let steps = max(s, 1.0);
    return ceil(x * steps) / steps;
}

// ADR-0007 §2 / `engine_render::light_band`:
// `t = clamp(1 - dist / max(radius, 1e-4), 0, 1); ceil(t * max(bands, 1)) / max(bands, 1)`.
fn adr0007_light_band(dist: f32, radius: f32, bands: f32) -> f32 {
    let r = max(radius, 1e-4);
    let t = clamp(1.0 - dist / r, 0.0, 1.0);
    // Zero marks continuous authored light. Legacy lights pack at least one band.
    if (bands < 0.5) { return t; }
    let b = max(bands, 1.0);
    return ceil(t * b) / b;
}

// ADR-0007 §2 / ADR-0010 §3.3 spot-light cone attenuation (`cone_j`):
// - `1.0` for `PointLight2d` (`is_spot < 0.5`),
// - hard step `((-l_j) · axis >= cos_outer) ? 1.0 : 0.0` when `cos_inner <= cos_outer + 1e-5`,
// - unbanded cubic Hermite `smoothstep` `t^2 * (3 - 2*t)` across `[cos_outer, cos_inner]` otherwise.
fn evaluate_spot_cone(
    from_light_to_frag: vec3<f32>,
    spot_axis: vec3<f32>,
    cos_inner: f32,
    cos_outer: f32,
    is_spot: f32,
) -> f32 {
    if (is_spot < 0.5) {
        return 1.0;
    }
    let cos_theta = dot(from_light_to_frag, normalize(spot_axis));
    let span = cos_inner - cos_outer;
    if (span <= 1e-5) {
        return select(0.0, 1.0, cos_theta >= cos_outer);
    }
    if (cos_theta <= cos_outer) {
        return 0.0;
    }
    if (cos_theta >= cos_inner) {
        return 1.0;
    }
    let t = clamp((cos_theta - cos_outer) / span, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// ADR-0007 §2 `Sky(N) = mix(ground_bounce, sky, 0.5 + 0.5 * N.y) * sky_intensity`.
fn evaluate_sky_irradiance(n_y: f32) -> vec3<f32> {
    let t = clamp(0.5 + 0.5 * n_y, 0.0, 1.0);
    return mix(
        lights.ground_bounce_lamp_scale.xyz,
        lights.sky_color_intensity.xyz,
        t,
    ) * lights.sky_color_intensity.w;
}

fn evaluate_pbr_directional(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    light_color_intensity: vec3<f32>,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    metallic: f32,
    roughness: f32,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-4);
    let h_raw = v + l;
    let h_len = length(h_raw);
    let h = select(n, h_raw / max(h_len, 1e-5), h_len > 1e-4);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let v_dot_h = clamp(dot(v, h), 0.0, 1.0);
    let alpha = max(roughness * roughness, 0.0016);

    let d = d_ggx(n_dot_h, alpha);
    let vis = v_smith_ggx_correlated(n_dot_v, n_dot_l, alpha);
    let f = f_schlick(v_dot_h, f0);

    // Punctual light calibration (`E_punctual = PI * C * I`): a unit-intensity directional light
    // produces unit diffuse response on a white dielectric Lambertian receiver (`1/PI` cancels `PI`),
    // keeping PBR and StylizedBanded exposure-matched under one shared `DirectionalLight` rig.
    let specular = (PI * d * vis) * f;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diffuse = kd * albedo;
    return (diffuse + specular) * light_color_intensity * n_dot_l;
}

fn tonemap_pbr_neutral(color: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var c = max(color - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(c.r, max(c.g, c.b));
    if (peak < start_compression) {
        return c;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    c = c * (new_peak / max(peak, 1e-6));
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(c, vec3<f32>(new_peak), g);
}

fn tonemap_aces_fitted(color: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp(
        (color * (a * color + b)) / (color * (c * color + d) + e),
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = clamped * 12.92;
    let hi = 1.055 * pow(max(clamped, vec3<f32>(1e-5)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, clamped <= vec3<f32>(0.0031308));
}

// Singularity-free `(1 - exp(-abs_u)) / abs_u` for `abs_u >= 0` (`ADR-0010` M6):
// 4-term Horner Taylor `1 - u/2 + u^2/6 - u^3/24` for `abs_u <= 0.05` eliminates both `0 / 0` on
// horizontal rays and `f32` `1 - exp(-u)` catastrophic cancellation (`< 1` `f32` ULP truncation).
fn expm1_neg_abs_over_abs(abs_u: f32) -> f32 {
    if (abs_u <= 0.05) {
        return 1.0 - abs_u * (0.5 - abs_u * ((1.0 / 6.0) - abs_u * (1.0 / 24.0)));
    }
    return (1.0 - exp(-min(abs_u, 80.0))) / abs_u;
}

// Analytical closed-form 3D exponential height-fog factor `f_fog in [0, max_opacity]` along
// `P(t) = cam_pos + t * D` over `t in [t_start, dist]` (`ADR-0010` M6, exact mirror of
// `engine_mesh::evaluate_exponential_height_fog_cpu`).
fn evaluate_height_fog_factor(cam_pos: vec3<f32>, frag_pos: vec3<f32>) -> f32 {
    if (atmosphere.flags.x == 0u) {
        return 0.0;
    }
    let sigma_0 = atmosphere.fog_geometry.x;
    if (sigma_0 <= 0.0) {
        return 0.0;
    }
    let delta = frag_pos - cam_pos;
    let dist = length(delta);
    let t_start = atmosphere.fog_geometry.w;
    if (dist <= t_start) {
        return 0.0;
    }
    let dt = dist - t_start;
    let dir_y = delta.y / max(dist, 1e-6);
    let y_base = atmosphere.fog_geometry.y;
    let k_h = atmosphere.fog_geometry.z;
    let y0 = cam_pos.y + t_start * dir_y;
    let y1 = frag_pos.y;
    let a0 = k_h * (y0 - y_base);
    let a1 = k_h * (y1 - y_base);
    let a_min = clamp(min(a0, a1), -40.0, 80.0);
    let abs_u = abs(a1 - a0);
    let tau = min(sigma_0 * dt * exp(-a_min) * expm1_neg_abs_over_abs(abs_u), 80.0);
    let max_opacity = clamp(atmosphere.fog_inscatter_and_max_opacity.w, 0.0, 1.0);
    return clamp(1.0 - exp(-tau), 0.0, max_opacity);
}

fn evaluate_fog_inscatter(view_ray_dir: vec3<f32>) -> vec3<f32> {
    var col = atmosphere.fog_inscatter_and_max_opacity.xyz;
    let sun_strength = atmosphere.fog_sun_color_and_strength.w;
    if (atmosphere.flags.z != 0u && sun_strength > 0.0) {
        let sun_dir = normalize(atmosphere.fog_sun_dir_and_power.xyz);
        let sun_pow = max(atmosphere.fog_sun_dir_and_power.w, 1.0);
        let align = max(dot(view_ray_dir, sun_dir), 0.0);
        col = col + atmosphere.fog_sun_color_and_strength.xyz * (sun_strength * pow(align, sun_pow));
    }
    return max(col, vec3<f32>(0.0));
}

@fragment
fn fs_main(in: MeshVaryings, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // 1. Sample all 5 material slots unconditionally in uniform control flow for WebGL2 safety.
    let base_sample = textureSample(base_color_tex, material_sampler, in.uv);
    let mr_sample = textureSample(metallic_roughness_tex, material_sampler, in.uv);
    let normal_sample = textureSample(normal_tex, material_sampler, in.uv);
    let occ_sample = textureSample(occlusion_tex, material_sampler, in.uv);
    let emissive_sample = textureSample(emissive_tex, material_sampler, in.uv);

    let tex_mask = material.flags.x;
    let alpha_mode = material.flags.y;
    let shading_mode = material.flags.z & 0xFFu;
    let is_unlit = (material.flags.z & 0x100u) != 0u;

    let raw_alpha = clamp(base_sample.a * material.base_color_linear.a * in.color.a, 0.0, 1.0);
    if (alpha_mode == 1u && raw_alpha < material.emissive_and_cutoff.w) {
        discard;
    }
    let out_alpha = select(raw_alpha, 1.0, alpha_mode == 0u);

    let albedo = base_sample.rgb * material.base_color_linear.rgb * in.color.rgb;
    // ADR-0007:48 / ADR-0010 §3.3 (`#1921`): scale 3D emissive by global lamp scale `g`
    // (`LookSettings::lights.intensity`, `1.0` default) across `Pbr`, `StylizedBanded`, and `unlit`
    // so 3D lantern cores turn off at `g = 0` by day alongside 2D `SpriteEmissive` sprites.
    let lamp_scale = max(lights.ground_bounce_lamp_scale.w, 0.0);
    let emissive = emissive_sample.rgb * material.emissive_and_cutoff.xyz * lamp_scale;
    let cam_exposure = max(frame.camera_pos_exposure.w, 1e-4);
    let f_fog = evaluate_height_fog_factor(frame.camera_pos_exposure.xyz, in.world_pos);
    let from_cam = in.world_pos - frame.camera_pos_exposure.xyz;
    let view_ray_dir = from_cam / max(length(from_cam), 1e-5);

    if (is_unlit) {
        var unlit_rgb = max(albedo + emissive, vec3<f32>(0.0));
        if (f_fog > 0.0) {
            unlit_rgb = mix(unlit_rgb, evaluate_fog_inscatter(view_ray_dir) * cam_exposure, f_fog);
        }
        if (frame.flags.y != 0u) {
            unlit_rgb = linear_to_srgb(unlit_rgb);
        }
        return vec4<f32>(unlit_rgb, out_alpha);
    }

    var n_geom = normalize(in.world_normal);
    if (!front_facing) {
        n_geom = -n_geom;
    }

    // 2. Apply MikkTSpace tangent-space normal map only when `MAT_TEX_NORMAL` is bound so
    // untextured geometric normals suffer zero 8-bit `128/255` quantization drift.
    // Khronos glTF 2.0 `doubleSided`: on `!front_facing`, `n_geom = -Ng_front`, so
    // `b = cross(n_geom, t) * in.world_tangent.w == -B_front` automatically; multiplying `n_ts.x`
    // by `face_sign` (`-1.0` on back faces) negates `T` as well so `n_back == -n_front` identically.
    var n = n_geom;
    if ((tex_mask & MAT_TEX_NORMAL) != 0u) {
        let t_ortho = in.world_tangent.xyz - n_geom * dot(n_geom, in.world_tangent.xyz);
        let t_len = length(t_ortho);
        let t = select(vec3<f32>(1.0, 0.0, 0.0), t_ortho / max(t_len, 1e-5), t_len > 1e-4);
        let face_sign = select(-1.0, 1.0, front_facing);
        let b = cross(n_geom, t) * in.world_tangent.w;
        let n_ts = vec3<f32>(
            (normal_sample.xy * 2.0 - vec2<f32>(1.0)) * material.pbr_params.z,
            max(normal_sample.z * 2.0 - 1.0, 1e-3),
        );
        n = normalize(t * (n_ts.x * face_sign) + b * n_ts.y + n_geom * n_ts.z);
    }

    let roughness = clamp(material.pbr_params.y * mr_sample.g, 0.04, 1.0);
    let metallic = clamp(material.pbr_params.x * mr_sample.b, 0.0, 1.0);
    let ao_strength = clamp(material.pbr_params.w, 0.0, 1.0);
    let ao = select(1.0, mix(1.0, occ_sample.r, ao_strength), (tex_mask & MAT_TEX_OCCLUSION) != 0u);

    let to_cam = frame.camera_pos_exposure.xyz - in.world_pos;
    let v = to_cam / max(length(to_cam), 1e-5);
    let n_dot_v = max(dot(n, v), 1e-4);
    let dir_count = min(lights.counts.x, MAX_DIR_LIGHTS);
    let local_count = min(lights.counts.y, MAX_LOCAL_LIGHTS);
    let sky_irradiance = evaluate_sky_irradiance(n.y);

    let receive_shadows = in.receive_shadow > 0.5 && shadows.flags.x != 0u;

    var out_linear = vec3<f32>(0.0);

    if (shading_mode == 1u) {
        // --- ADR-0007 §2 / ADR-0010 §3.3 `ShadingModel3d::StylizedBanded` ---
        let wrap_w = clamp(material.stylized_params.x, 0.0, 1.0);
        let rim_strength = max(material.stylized_params.y, 0.0);
        let bands = max(bitcast<f32>(material.flags.w), 1.0);

        var e_dir = vec3<f32>(0.0);
        var primary_sun_vis: f32 = 1.0;
        for (var k: u32 = 0u; k < dir_count; k = k + 1u) {
            let l_dir = normalize(lights.dir_directions[k].xyz);
            var v_k: f32 = 1.0;
            if (receive_shadows && k == shadows.flags.z) {
                v_k = evaluate_directional_shadow(in.world_pos, n_geom, l_dir);
                if (k == 0u) {
                    primary_sun_vis = v_k;
                }
            }
            let ndl = dot(n, l_dir);
            let b_val = adr0007_band(adr0007_wrap(ndl, wrap_w), bands);
            e_dir = e_dir + lights.dir_colors[k].xyz * v_k * b_val;
        }

        var e_local = vec3<f32>(0.0);
        if (lamp_scale > 0.0) {
            for (var j: u32 = 0u; j < local_count; j = j + 1u) {
                let loc = lights.local_lights[j];
                let to_light = loc.position_radius.xyz - in.world_pos;
                let dist = length(to_light);
                let radius = loc.position_radius.w;
                if (dist < radius) {
                    let lb = adr0007_light_band(dist, radius, loc.color_bands.w);
                    let l_dir = select(
                        vec3<f32>(0.0, 1.0, 0.0),
                        to_light / max(dist, 1e-5),
                        dist > 1e-5,
                    );
                    let cone = evaluate_spot_cone(
                        -l_dir,
                        loc.direction_kind.xyz,
                        loc.cone_cosines.x,
                        loc.cone_cosines.y,
                        loc.direction_kind.w,
                    );
                    let atten = lamp_scale * lb * cone;
                    if (atten > 0.0) {
                        let ndl = dot(n, l_dir);
                        let b_val = adr0007_band(adr0007_wrap(ndl, wrap_w), bands);
                        e_local = e_local + loc.color_bands.xyz * atten * b_val;
                    }
                }
            }
        }
        var e_total = e_dir + sky_irradiance * ao + e_local;

        if (rim_strength > 0.0) {
            let rim = rim_strength * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 3.0);
            let primary_sun = select(
                vec3<f32>(0.0),
                lights.dir_colors[0].xyz * primary_sun_vis,
                dir_count >= 1u,
            );
            let rim_tint = sky_irradiance * 0.5 + primary_sun * 0.35;
            e_total = e_total + rim * rim_tint * clamp(0.5 + 0.5 * n.y, 0.15, 1.0);
        }

        let rig_exposure = max(lights.stylized_ref_exposure.x, 1e-4);
        let denom = max(lights.stylized_ref_e_up.xyz * rig_exposure, vec3<f32>(1e-4));
        let max_gain = max(lights.stylized_ref_e_up.w, 1.0);
        let ratio = min((e_total / denom) * cam_exposure, vec3<f32>(max_gain));
        out_linear = albedo * ratio + emissive;
        if (f_fog > 0.0) {
            out_linear = mix(out_linear, evaluate_fog_inscatter(view_ray_dir) * cam_exposure, f_fog);
        }
    } else {
        // --- `ShadingModel3d::Pbr` (Cook-Torrance GGX + Hemisphere SkyLight + `g * light_band` Local Lamps) ---
        let f0 = mix(vec3<f32>(0.04), albedo, metallic);
        var direct_sum = vec3<f32>(0.0);
        for (var k: u32 = 0u; k < dir_count; k = k + 1u) {
            let l_dir = normalize(lights.dir_directions[k].xyz);
            var v_k: f32 = 1.0;
            if (receive_shadows && k == shadows.flags.z) {
                v_k = evaluate_directional_shadow(in.world_pos, n_geom, l_dir);
            }
            if (v_k > 0.0) {
                direct_sum = direct_sum + evaluate_pbr_directional(
                    n,
                    v,
                    l_dir,
                    lights.dir_colors[k].xyz * v_k,
                    albedo,
                    f0,
                    metallic,
                    roughness,
                );
            }
        }

        if (lamp_scale > 0.0) {
            for (var j: u32 = 0u; j < local_count; j = j + 1u) {
                let loc = lights.local_lights[j];
                let to_light = loc.position_radius.xyz - in.world_pos;
                let dist = length(to_light);
                let radius = loc.position_radius.w;
                if (dist < radius) {
                    let lb = adr0007_light_band(dist, radius, loc.color_bands.w);
                    let l_dir = select(
                        vec3<f32>(0.0, 1.0, 0.0),
                        to_light / max(dist, 1e-5),
                        dist > 1e-5,
                    );
                    let cone = evaluate_spot_cone(
                        -l_dir,
                        loc.direction_kind.xyz,
                        loc.cone_cosines.x,
                        loc.cone_cosines.y,
                        loc.direction_kind.w,
                    );
                    let atten = lamp_scale * lb * cone;
                    if (atten > 0.0) {
                        direct_sum = direct_sum + evaluate_pbr_directional(
                            n,
                            v,
                            l_dir,
                            loc.color_bands.xyz * atten,
                            albedo,
                            f0,
                            metallic,
                            roughness,
                        );
                    }
                }
            }
        }

        let f_env = f_schlick_roughness(n_dot_v, f0, roughness);
        let kd_env = (vec3<f32>(1.0) - f_env) * (1.0 - metallic);
        let ambient_diffuse = kd_env * albedo * sky_irradiance * ao;

        let r_dir = reflect(-v, n);
        let env_refl = evaluate_sky_irradiance(r_dir.y);
        let ambient_spec = f_env * env_refl * (1.0 - 0.75 * roughness) * ao;

        out_linear = (direct_sum + ambient_diffuse + ambient_spec) * cam_exposure + emissive;
        if (f_fog > 0.0) {
            out_linear = mix(out_linear, evaluate_fog_inscatter(view_ray_dir) * cam_exposure, f_fog);
        }
        if (frame.flags.x == 1u) {
            out_linear = tonemap_pbr_neutral(out_linear);
        } else if (frame.flags.x == 2u) {
            out_linear = tonemap_aces_fitted(out_linear);
        }
    }

    var out_rgb = max(out_linear, vec3<f32>(0.0));
    if (frame.flags.y != 0u) {
        out_rgb = linear_to_srgb(out_rgb);
    }
    return vec4<f32>(out_rgb, out_alpha);
}
