// Phase 2 3D Milestone M6 Procedural Rayleigh/Mie Sky Dome, Diurnal Solar/Lunar Discs,
// Night Starfield & Analytical Horizon Height-Fog Blend Shader (`ADR-0010` M6):
// - Drawn as a single 3-vertex fullscreen triangle at far clip `z_ndc = 1.0` (`LessEqual`,
//   `depth_write_enabled = false`) AFTER `Opaque`/`Mask` 3D batches (early-Z occludes covered
//   pixels) and BEFORE `AlphaMode3d::Blend` 3D batches (transparent glass blends over sky).
// - Reconstructs world-space view ray `D` per fragment from `frame.inv_view_proj` using clip-space
//   interpolated `ndc_xy` (100% invariant to `SceneTarget::MARGIN` `(1, 1)` offset and Vulkan vs
//   OpenGL/WebGL2 `FragCoord` Y orientation).
// - 100% WebGL2 / GLSL ES 3.00 compatible (0 vertex buffers, 0 storage buffers, 0 integer vector
//   `select`, 0 desktop bitfield intrinsics).

const MAX_DIR_LIGHTS: u32 = 4u;
const MAX_LOCAL_LIGHTS: u32 = 32u;

struct Frame3dUniform {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos_exposure: vec4<f32>,
    viewport_near_far: vec4<f32>,
    flags: vec4<u32>,
};

struct LocalLight3dUniform {
    position_radius: vec4<f32>,
    color_bands: vec4<f32>,
    direction_kind: vec4<f32>,
    cone_cosines: vec4<f32>,
};

struct LightRig3dUniform {
    sky_color_intensity: vec4<f32>,
    ground_bounce_lamp_scale: vec4<f32>,
    stylized_ref_e_up: vec4<f32>,
    stylized_ref_exposure: vec4<f32>,
    counts: vec4<u32>,
    dir_directions: array<vec4<f32>, 4>,
    dir_colors: array<vec4<f32>, 4>,
    local_lights: array<LocalLight3dUniform, 32>,
};

struct Atmosphere3dUniform {
    // x: sigma_0 (>= 0), y: base_height_m, z: height_falloff_per_m (>= 0), w: start_distance_m (>= 0)
    fog_geometry: vec4<f32>,
    // xyz: linear RGB base horizon fog inscattering radiance (pre-exposure), w: max_opacity (0..=1)
    fog_inscatter_and_max_opacity: vec4<f32>,
    // xyz: primary sun linear RGB `color * intensity`, w: sun_inscatter_strength (>= 0)
    fog_sun_color_and_strength: vec4<f32>,
    // xyz: primary sun unit direction `L_sun` in Y-up, w: sun_inscatter_power (>= 1)
    fog_sun_dir_and_power: vec4<f32>,
    // x: sky_horizon_power (> 0), y: sky_horizon_glow_strength (>= 0), z: sun_disc_cos_inner, w: sun_disc_cos_outer
    sky_curve_and_sun_disc: vec4<f32>,
    // x: sun_disc_intensity (>= 0), y: star_intensity_effective (>= 0), z: cloud_cover (0..=1), w: cloud_desaturation (0..=1)
    sky_radiance_and_weather: vec4<f32>,
    // x: clock_phase_radians, y: sky_horizon_fog_blend (0..=1), z: effective_fog_density (0..=1), w: primary_is_night (0/1)
    sky_clock_and_fog_blend: vec4<f32>,
    // x: fog_enabled (0/1), y: sky_enabled (0/1), z: has_primary_sun (0/1), w: reserved
    flags: vec4<u32>,
};

@group(0) @binding(0) var<uniform> frame: Frame3dUniform;
@group(0) @binding(1) var<uniform> lights: LightRig3dUniform;
@group(0) @binding(2) var<uniform> atmosphere: Atmosphere3dUniform;

struct SkyVaryings {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc_xy: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyVaryings {
    var ndc = vec2<f32>(-1.0, -1.0);
    if (vid == 1u) {
        ndc = vec2<f32>(3.0, -1.0);
    } else if (vid == 2u) {
        ndc = vec2<f32>(-1.0, 3.0);
    }
    var out: SkyVaryings;
    out.clip_pos = vec4<f32>(ndc, 1.0, 1.0);
    out.ndc_xy = ndc;
    return out;
}

fn pcg_hash_u32(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn evaluate_starfield(ray_dir: vec3<f32>, phase_rad: f32) -> vec3<f32> {
    if (ray_dir.y <= 0.04) {
        return vec3<f32>(0.0);
    }
    let c = cos(phase_rad);
    let s = sin(phase_rad);
    let d_rot = vec3<f32>(
        ray_dir.x * c - ray_dir.z * s,
        ray_dir.y,
        ray_dir.x * s + ray_dir.z * c,
    );

    let grid_scale = 72.0;
    let scaled = d_rot * grid_scale;
    let cell_f = floor(scaled);
    let local = fract(scaled);

    // Offset signed cell coords into positive u32 range before hashing.
    let cx = u32(i32(cell_f.x) + 4096);
    let cy = u32(i32(cell_f.y) + 4096);
    let cz = u32(i32(cell_f.z) + 4096);
    let h0 = pcg_hash_u32(cx ^ (cy * 73856093u) ^ (cz * 19349663u));
    // Sparse star occupancy (~4.7% of cells).
    if ((h0 & 255u) < 243u) {
        return vec3<f32>(0.0);
    }

    let h1 = pcg_hash_u32(h0 ^ 0x9e3779b9u);
    let h2 = pcg_hash_u32(h1 ^ 0x85ebca6bu);
    let jitter = vec3<f32>(
        0.22 + 0.56 * (f32((h0 >> 8u) & 255u) / 255.0),
        0.22 + 0.56 * (f32(h1 & 255u) / 255.0),
        0.22 + 0.56 * (f32((h1 >> 8u) & 255u) / 255.0),
    );
    let dist = length(local - jitter);
    let spot = smoothstep(0.42, 0.06, dist);
    if (spot <= 0.0) {
        return vec3<f32>(0.0);
    }

    let brightness = 0.45 + 0.95 * (f32(h2 & 255u) / 255.0);
    let temp = f32((h2 >> 8u) & 255u) / 255.0;
    let star_tint = mix(vec3<f32>(0.78, 0.86, 1.0), vec3<f32>(1.0, 0.94, 0.82), temp);
    let elev_fade = smoothstep(0.04, 0.28, ray_dir.y);
    return star_tint * (spot * brightness * elev_fade);
}

fn evaluate_fog_inscatter(ray_dir: vec3<f32>) -> vec3<f32> {
    var col = atmosphere.fog_inscatter_and_max_opacity.xyz;
    let sun_strength = atmosphere.fog_sun_color_and_strength.w;
    if (atmosphere.flags.z != 0u && sun_strength > 0.0) {
        let sun_dir = normalize(atmosphere.fog_sun_dir_and_power.xyz);
        let sun_pow = max(atmosphere.fog_sun_dir_and_power.w, 1.0);
        let align = max(dot(ray_dir, sun_dir), 0.0);
        col = col + atmosphere.fog_sun_color_and_strength.xyz * (sun_strength * pow(align, sun_pow));
    }
    return max(col, vec3<f32>(0.0));
}

fn evaluate_infinite_sky_fog_factor(cam_y: f32, ray_y: f32) -> f32 {
    if (atmosphere.flags.x == 0u) {
        return 0.0;
    }
    let sigma_0 = atmosphere.fog_geometry.x;
    if (sigma_0 <= 0.0) {
        return 0.0;
    }
    let y_base = atmosphere.fog_geometry.y;
    let k_h = atmosphere.fog_geometry.z;
    let t_start = atmosphere.fog_geometry.w;
    let max_opacity = clamp(atmosphere.fog_inscatter_and_max_opacity.w, 0.0, 1.0);

    // Analytical d -> infinity limit of the exponential height-fog line integral:
    // - Looking at or below the horizon (`ray_y <= 0`) or uniform fog (`k_h <= 1e-5`) traverses
    //   infinite optical depth (`tau -> +inf`, `1 - exp(-tau) -> 1.0`).
    // - Looking upward (`ray_y > 0`, `k_h > 1e-5`) integrates to `sigma_0 * exp(-k_h * (y0 - y_base)) / (k_h * ray_y)`.
    if (ray_y <= 1e-4 || k_h <= 1e-5) {
        return max_opacity;
    }
    let y0 = cam_y + t_start * ray_y;
    let a0 = clamp(k_h * (y0 - y_base), -40.0, 80.0);
    let tau = min((sigma_0 * exp(-a0)) / max(k_h * ray_y, 1e-5), 80.0);
    return clamp(1.0 - exp(-tau), 0.0, max_opacity);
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

@fragment
fn fs_sky(in: SkyVaryings) -> @location(0) vec4<f32> {
    let p_near4 = frame.inv_view_proj * vec4<f32>(in.ndc_xy, 0.0, 1.0);
    let p_far4 = frame.inv_view_proj * vec4<f32>(in.ndc_xy, 1.0, 1.0);
    let inv_w_near = select(-1.0, 1.0, p_near4.w >= 0.0) / max(abs(p_near4.w), 1e-6);
    let inv_w_far = select(-1.0, 1.0, p_far4.w >= 0.0) / max(abs(p_far4.w), 1e-6);
    let world_near = p_near4.xyz * inv_w_near;
    let world_far = p_far4.xyz * inv_w_far;
    let raw_ray = world_far - world_near;
    let d = raw_ray / max(length(raw_ray), 1e-6);

    let sky_int = max(lights.sky_color_intensity.w, 0.0);
    let zenith_col = lights.sky_color_intensity.xyz * sky_int;
    let bounce_col = lights.ground_bounce_lamp_scale.xyz * sky_int;
    let horizon_col = mix(bounce_col, zenith_col, 0.42);
    let nadir_col = bounce_col * 0.55;

    let horizon_power = max(atmosphere.sky_curve_and_sun_disc.x, 0.05);
    var sky_lin = vec3<f32>(0.0);
    if (d.y >= 0.0) {
        let up_t = pow(clamp(d.y, 0.0, 1.0), horizon_power);
        sky_lin = mix(horizon_col, zenith_col, up_t);
    } else {
        let dn_t = clamp(-d.y * 2.5, 0.0, 1.0);
        sky_lin = mix(horizon_col, nadir_col, dn_t);
    }

    let glow_strength = max(atmosphere.sky_curve_and_sun_disc.y, 0.0);
    let cos_inner = atmosphere.sky_curve_and_sun_disc.z;
    let cos_outer = atmosphere.sky_curve_and_sun_disc.w;
    let disc_intensity = max(atmosphere.sky_radiance_and_weather.x, 0.0);
    let star_eff = max(atmosphere.sky_radiance_and_weather.y, 0.0);
    let cloud_cover = clamp(atmosphere.sky_radiance_and_weather.z, 0.0, 1.0);
    let cloud_desat = clamp(atmosphere.sky_radiance_and_weather.w, 0.0, 1.0);

    let dir_count = min(lights.counts.x, MAX_DIR_LIGHTS);
    let horiz_band = exp(-abs(d.y) * 4.2);
    let above_horizon_vis = smoothstep(-0.04, 0.02, d.y);
    // Complete overcast (`cloud_cover = 1.0`) dims direct solar/lunar discs to 0 while leaving
    // diffuse overcast horizon scatter intact.
    let disc_cloud_trans = (1.0 - cloud_cover) * (1.0 - cloud_cover * 0.85);

    var disc_and_mie = vec3<f32>(0.0);
    for (var k: u32 = 0u; k < dir_count; k = k + 1u) {
        let l_dir = normalize(lights.dir_directions[k].xyz);
        let l_col = lights.dir_colors[k].xyz;
        let cos_ang = dot(d, l_dir);

        // Sunrise (East) / Sunset (West) azimuthal horizon glow peaking when sun sits near horizon:
        let low_sun = clamp(1.0 - abs(l_dir.y) * 1.15, 0.0, 1.0);
        let az_align = pow(max(cos_ang, 0.0), 3.0);
        let sunrise_glow = horiz_band * az_align * low_sun * glow_strength * (1.0 - cloud_cover * 0.55);

        // Circumsolar Mie scatter halo:
        let mie_halo = pow(max(cos_ang, 0.0), 18.0) * 0.28 * (1.0 - cloud_cover * 0.80) * above_horizon_vis;

        // Analytical solar / lunar disc:
        let span = max(cos_inner - cos_outer, 1e-6);
        let dt = clamp((cos_ang - cos_outer) / span, 0.0, 1.0);
        let disc = dt * dt * (3.0 - 2.0 * dt) * disc_intensity * disc_cloud_trans * above_horizon_vis;

        disc_and_mie = disc_and_mie + l_col * (sunrise_glow + mie_halo + disc);
    }

    sky_lin = sky_lin + disc_and_mie;

    // Weather overcast desaturation (`Environment::weather().cloud_cover`):
    if (cloud_cover > 0.0 && cloud_desat > 0.0) {
        let luma = dot(sky_lin, vec3<f32>(0.2126, 0.7152, 0.0722));
        let overcast = vec3<f32>(luma * 0.94, luma * 0.96, luma * 1.02);
        sky_lin = mix(sky_lin, overcast, clamp(cloud_cover * cloud_desat, 0.0, 1.0));
    }

    // Procedural night starfield (active when sun elevation < 0, occluded by clouds):
    if (star_eff > 0.0 && cloud_cover < 0.999) {
        let stars = evaluate_starfield(d, atmosphere.sky_clock_and_fog_blend.x);
        sky_lin = sky_lin + stars * (star_eff * (1.0 - cloud_cover));
    }

    let cam_exposure = max(frame.camera_pos_exposure.w, 1e-4);
    var out_linear = sky_lin * cam_exposure;

    // Seamless analytical `d -> inf` exponential height-fog blend near horizon:
    let fog_blend_weight = clamp(atmosphere.sky_clock_and_fog_blend.y, 0.0, 1.0);
    if (fog_blend_weight > 0.0 && atmosphere.flags.x != 0u) {
        let f_sky_fog = evaluate_infinite_sky_fog_factor(frame.camera_pos_exposure.y, d.y) * fog_blend_weight;
        let fog_col_exposed = evaluate_fog_inscatter(d) * cam_exposure;
        out_linear = mix(out_linear, fog_col_exposed, f_sky_fog);
    }

    if (frame.flags.x == 1u) {
        out_linear = tonemap_pbr_neutral(out_linear);
    } else if (frame.flags.x == 2u) {
        out_linear = tonemap_aces_fitted(out_linear);
    }

    var out_rgb = max(out_linear, vec3<f32>(0.0));
    if (frame.flags.y != 0u) {
        out_rgb = linear_to_srgb(out_rgb);
    }
    return vec4<f32>(out_rgb, 1.0);
}
