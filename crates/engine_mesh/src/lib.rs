#![forbid(unsafe_code)]
//! GPU-free 3D mesh data model, MikkTSpace procedural primitives, material assets,
//! right-handed Y-up `[0, 1]`-depth projections, 6-plane Gribb-Hartmann frustum culling,
//! stabilized `f64` directional shadow-cascade planning, analytical 3D exponential height-fog &
//! procedural sky-dome configuration, and self-contained binary glTF 2.0 (`.glb`) loading
//! (`ADR-0010` Milestones `M1`–`M6`).
//!
//! All geometry, surface normals, and MikkTSpace tangent frames (`B = (N × T.xyz) * T.w`) live
//! exclusively in glTF 2.0 right-handed Y-up coordinates (`+X` east/right, `+Y` up/height,
//! `+Z` south/toward-viewer, `-Z` north/forward) in metres (`1.0 == 1.0 m`) with counter-clockwise
//! front-face winding (`FrontFace::Ccw`).

pub mod authored;
pub mod authored_camera;
pub mod authored_mesh;
pub mod gltf_loader;
pub mod light3d;
pub mod material;
pub mod primitives;
pub mod projection;
pub mod render_resources3d;
pub mod resolve;
pub mod shadow;
pub mod vertex;

/// GPU-free Milestone `M6` procedural sky-dome settings, `Environment`-coupled 3D exponential
/// height-fog settings, and singularity-free closed-form CPU reference integral (`ADR-0010` `M6`).
pub mod atmosphere {
    use engine_core::Color;
    use glam::Vec3;

    use crate::material::srgb_channel_to_linear;

    #[inline]
    fn sanitize_range(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
        if !v.is_finite() {
            default
        } else if v < lo {
            lo
        } else if v > hi {
            hi
        } else {
            v
        }
    }

    /// Opt-in `Resources` configuration activating Milestone `M6` procedural Rayleigh/Mie sky-dome
    /// rendering (`sky3d.wgsl`) in `RenderPhase::Opaque3d` (`ADR-0010` `M6`).
    ///
    /// When absent from `Resources` or when `enabled == false`, zero sky-dome shaders or pipelines
    /// compile (`RenderStats3d::sky_pipeline_compiled == false`, `sky_drawn == false`) and
    /// `Opaque3d` preserves `M2`–`M5` clear-colour behaviour bit-for-bit.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct SkyDomeSettings3d {
        /// Master enable switch (`true` by default when inserted into `Resources`).
        pub enabled: bool,
        /// Vertical horizon-to-zenith Rayleigh gradient exponent (`0.05..=8.0`, default `0.65`).
        pub horizon_blend_power: f32,
        /// Sunrise-east / sunset-west low-sun azimuthal horizon glow multiplier (`0.0..=8.0`, default `0.55`).
        pub horizon_glow_strength: f32,
        /// Cosine of the solar/lunar disc full-intensity inner half-angle (`default 0.99935`, `~2.06°`).
        pub sun_disc_cos_inner: f32,
        /// Cosine of the solar/lunar disc outer corona edge (`default 0.99860`, `~3.03°`).
        pub sun_disc_cos_outer: f32,
        /// HDR radiance multiplier on analytical solar/lunar discs (`0.0..=64.0`, default `3.2`).
        pub sun_disc_intensity: f32,
        /// Procedural night starfield radiance multiplier (`0.0..=16.0`, default `0.85`).
        pub star_intensity: f32,
        /// Overcast sky desaturation strength driven by `Environment::weather().cloud_cover` (`0.0..=1.0`, default `0.65`).
        pub cloud_desaturation: f32,
        /// Weight `[0.0..=1.0]` blending the sky horizon into the active 3D height-fog colour (`default 1.0`).
        pub horizon_fog_blend: f32,
    }

    impl Default for SkyDomeSettings3d {
        fn default() -> Self {
            Self {
                enabled: true,
                horizon_blend_power: 0.65,
                horizon_glow_strength: 0.55,
                sun_disc_cos_inner: 0.99935,
                sun_disc_cos_outer: 0.99860,
                sun_disc_intensity: 3.2,
                star_intensity: 0.85,
                cloud_desaturation: 0.65,
                horizon_fog_blend: 1.0,
            }
        }
    }

    impl SkyDomeSettings3d {
        /// Explicitly disabled sky-dome resource (`sky_drawn == false`).
        #[inline]
        pub fn disabled() -> Self {
            Self {
                enabled: false,
                ..Self::default()
            }
        }

        /// Overrides night starfield intensity (`0.0..=16.0`).
        #[inline]
        pub fn with_star_intensity(mut self, intensity: f32) -> Self {
            self.star_intensity = intensity;
            self
        }

        /// Overrides solar/lunar disc HDR radiance multiplier (`0.0..=64.0`).
        #[inline]
        pub fn with_sun_disc_intensity(mut self, intensity: f32) -> Self {
            self.sun_disc_intensity = intensity;
            self
        }

        /// Overrides sunrise/sunset azimuthal horizon glow strength (`0.0..=8.0`).
        #[inline]
        pub fn with_horizon_glow_strength(mut self, strength: f32) -> Self {
            self.horizon_glow_strength = strength;
            self
        }

        /// Overrides horizon height-fog blend weight (`0.0..=1.0`).
        #[inline]
        pub fn with_horizon_fog_blend(mut self, weight: f32) -> Self {
            self.horizon_fog_blend = weight;
            self
        }

        /// Sanitizes all public floating-point fields without ever calling `.clamp()` on `NaN`.
        #[inline]
        #[must_use]
        pub fn sanitized(self) -> Self {
            let def = Self::default();
            let raw_outer = sanitize_range(
                self.sun_disc_cos_outer,
                -0.999,
                0.99998,
                def.sun_disc_cos_outer,
            );
            let min_inner = (raw_outer + 2e-5).min(0.999995);
            let raw_inner = sanitize_range(
                self.sun_disc_cos_inner,
                min_inner,
                0.999999,
                def.sun_disc_cos_inner.max(min_inner),
            );
            Self {
                enabled: self.enabled,
                horizon_blend_power: sanitize_range(
                    self.horizon_blend_power,
                    0.05,
                    8.0,
                    def.horizon_blend_power,
                ),
                horizon_glow_strength: sanitize_range(
                    self.horizon_glow_strength,
                    0.0,
                    8.0,
                    def.horizon_glow_strength,
                ),
                sun_disc_cos_inner: raw_inner,
                sun_disc_cos_outer: raw_outer,
                sun_disc_intensity: sanitize_range(
                    self.sun_disc_intensity,
                    0.0,
                    64.0,
                    def.sun_disc_intensity,
                ),
                star_intensity: sanitize_range(self.star_intensity, 0.0, 16.0, def.star_intensity),
                cloud_desaturation: sanitize_range(
                    self.cloud_desaturation,
                    0.0,
                    1.0,
                    def.cloud_desaturation,
                ),
                horizon_fog_blend: sanitize_range(
                    self.horizon_fog_blend,
                    0.0,
                    1.0,
                    def.horizon_fog_blend,
                ),
            }
        }

        /// Resolves sanitized `[0.0..=1.0]` cloud cover solely from `Environment::weather().cloud_cover` (`ADR-0008` §9).
        #[inline]
        pub fn resolve_cloud_cover(&self, env_cloud_cover: Option<f32>) -> f32 {
            env_cloud_cover.map_or(0.0, |c| sanitize_range(c, 0.0, 1.0, 0.0))
        }
    }

    /// Opt-in `Resources` configuration activating Milestone `M6` analytical closed-form 3D
    /// exponential height fog coupled to `Environment::weather().fog_density` (`ADR-0010` `M6`, `ADR-0008` §9).
    ///
    /// When absent from `Resources`, when `enabled == false`, or when resolved
    /// `effective_fog_density == 0.0` (e.g. `WeatherState::CLEAR` or absent `Environment`), `f_fog == 0.0`
    /// everywhere and all 3D surfaces preserve `M2`–`M5` output bit-for-bit.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HeightFogSettings3d {
        /// Master enable switch (`true` by default when inserted into `Resources`).
        pub enabled: bool,
        /// Maximum base extinction coefficient $\sigma_{\max}$ in $\text{m}^{-1}$ at
        /// `y = base_height_m` when normalized `WeatherState::fog_density == 1.0`
        /// (`0.0..=10.0`, default `0.045`; mapped as `max_extinction * fog_density` per `ADR-0008` §9 & `ADR-0010` `M6`).
        pub max_extinction: f32,
        /// Reference Y-up altitude $y_{\text{base}}$ in metres (`-10_000..=10_000`, default `0.0`).
        pub base_height_m: f32,
        /// Exponential vertical decay rate $k_h \ge 0$ in $\text{m}^{-1}$ (`0.0..=50.0`, default `0.18`).
        pub height_falloff_per_m: f32,
        /// Fog-free near buffer $t_{\text{start}} \ge 0$ in metres (`0.0..=10_000`, default `1.5`).
        pub start_distance_m: f32,
        /// Maximum fog opacity cap `[0.0..=1.0]` (`default 0.95`).
        pub max_opacity: f32,
        /// Optional sRGB base fog inscattering colour override (`None` = derive base inscattering
        /// from `SkyLight` horizon irradiance scaled by `inscatter_tint` per `ADR-0008` §9 & `ADR-0010` `M6`).
        pub color_override: Option<Color>,
        /// sRGB atmospheric inscattering tint multiplying diurnal `SkyLight` horizon irradiance
        /// when `color_override` is `None`.
        pub inscatter_tint: Color,
        /// Multiplier on diurnal `SkyLight` horizon irradiance (`0.0..=16.0`, default `1.25`).
        pub inscatter_sky_scale: f32,
        /// Additive linear radiance floor (`0.0..=16.0`, default `0.0`) scaled by `inscatter_tint`
        /// for unlit/dark test chambers without an active `SkyLight`.
        pub inscatter_ambient_floor: f32,
        /// Mie forward sun-inscattering strength (`0.0..=16.0`, default `0.35`).
        pub inscatter_sun_strength: f32,
        /// Mie forward sun-inscattering lobe exponent (`1.0..=128.0`, default `8.0`).
        pub inscatter_sun_power: f32,
    }

    impl Default for HeightFogSettings3d {
        fn default() -> Self {
            Self {
                enabled: true,
                max_extinction: 0.045,
                base_height_m: 0.0,
                height_falloff_per_m: 0.18,
                start_distance_m: 1.5,
                max_opacity: 0.95,
                color_override: None,
                inscatter_tint: Color::from_rgba8(208, 222, 240, 255),
                inscatter_sky_scale: 1.25,
                inscatter_ambient_floor: 0.0,
                inscatter_sun_strength: 0.35,
                inscatter_sun_power: 8.0,
            }
        }
    }

    impl HeightFogSettings3d {
        /// Explicitly disabled 3D height-fog resource (`f_fog == 0.0`).
        #[inline]
        pub fn disabled() -> Self {
            Self {
                enabled: false,
                ..Self::default()
            }
        }

        /// Overrides maximum base extinction $\sigma_{\max}$ in $\text{m}^{-1}$ (`0.0..=10.0`).
        #[inline]
        pub fn with_max_extinction(mut self, max_extinction: f32) -> Self {
            self.max_extinction = max_extinction;
            self
        }

        /// Sets or clears an explicit sRGB base inscattering colour override (`None` = follow `SkyLight`).
        #[inline]
        pub fn with_color_override(mut self, color: Option<Color>) -> Self {
            self.color_override = color;
            self
        }

        /// Overrides reference Y-up altitude $y_{\text{base}}$ in metres.
        #[inline]
        pub fn with_base_height_m(mut self, y_base_m: f32) -> Self {
            self.base_height_m = y_base_m;
            self
        }

        /// Overrides exponential vertical decay rate $k_h$ in $\text{m}^{-1}$ (`>= 0.0`).
        #[inline]
        pub fn with_height_falloff_per_m(mut self, falloff_per_m: f32) -> Self {
            self.height_falloff_per_m = falloff_per_m;
            self
        }

        /// Overrides fog-free near buffer $t_{\text{start}}$ in metres (`>= 0.0`).
        #[inline]
        pub fn with_start_distance_m(mut self, start_m: f32) -> Self {
            self.start_distance_m = start_m;
            self
        }

        /// Overrides maximum fog opacity cap (`0.0..=1.0`).
        #[inline]
        pub fn with_max_opacity(mut self, max_opacity: f32) -> Self {
            self.max_opacity = max_opacity;
            self
        }

        /// Overrides sRGB atmospheric scatter tint.
        #[inline]
        pub fn with_inscatter_tint(mut self, tint: Color) -> Self {
            self.inscatter_tint = tint;
            self
        }

        /// Overrides diurnal `SkyLight` horizon irradiance scale (`0.0..=16.0`).
        #[inline]
        pub fn with_inscatter_sky_scale(mut self, scale: f32) -> Self {
            self.inscatter_sky_scale = scale;
            self
        }

        /// Overrides additive linear ambient scatter floor (`0.0..=16.0`).
        #[inline]
        pub fn with_inscatter_ambient_floor(mut self, floor: f32) -> Self {
            self.inscatter_ambient_floor = floor;
            self
        }

        /// Overrides Mie forward sun-inscattering `(strength, power)`.
        #[inline]
        pub fn with_sun_inscatter(mut self, strength: f32, power: f32) -> Self {
            self.inscatter_sun_strength = strength;
            self.inscatter_sun_power = power;
            self
        }

        /// Sanitizes all public fields without ever calling `.clamp()` on `NaN` or `±Inf`.
        #[inline]
        #[must_use]
        pub fn sanitized(self) -> Self {
            let def = Self::default();
            let tint = Color::rgba(
                sanitize_range(self.inscatter_tint.r, 0.0, 1.0, def.inscatter_tint.r),
                sanitize_range(self.inscatter_tint.g, 0.0, 1.0, def.inscatter_tint.g),
                sanitize_range(self.inscatter_tint.b, 0.0, 1.0, def.inscatter_tint.b),
                1.0,
            );
            let ov_sanitized = self.color_override.map(|c| {
                Color::rgba(
                    sanitize_range(c.r, 0.0, 1.0, def.inscatter_tint.r),
                    sanitize_range(c.g, 0.0, 1.0, def.inscatter_tint.g),
                    sanitize_range(c.b, 0.0, 1.0, def.inscatter_tint.b),
                    1.0,
                )
            });
            Self {
                enabled: self.enabled,
                max_extinction: sanitize_range(self.max_extinction, 0.0, 10.0, 0.0),
                base_height_m: sanitize_range(
                    self.base_height_m,
                    -10_000.0,
                    10_000.0,
                    def.base_height_m,
                ),
                height_falloff_per_m: sanitize_range(
                    self.height_falloff_per_m,
                    0.0,
                    50.0,
                    def.height_falloff_per_m,
                ),
                start_distance_m: sanitize_range(
                    self.start_distance_m,
                    0.0,
                    10_000.0,
                    def.start_distance_m,
                ),
                max_opacity: sanitize_range(self.max_opacity, 0.0, 1.0, def.max_opacity),
                color_override: ov_sanitized,
                inscatter_tint: tint,
                inscatter_sky_scale: sanitize_range(
                    self.inscatter_sky_scale,
                    0.0,
                    16.0,
                    def.inscatter_sky_scale,
                ),
                inscatter_ambient_floor: sanitize_range(
                    self.inscatter_ambient_floor,
                    0.0,
                    16.0,
                    def.inscatter_ambient_floor,
                ),
                inscatter_sun_strength: sanitize_range(
                    self.inscatter_sun_strength,
                    0.0,
                    16.0,
                    def.inscatter_sun_strength,
                ),
                inscatter_sun_power: sanitize_range(
                    self.inscatter_sun_power,
                    1.0,
                    128.0,
                    def.inscatter_sun_power,
                ),
            }
        }

        /// Resolves effective normalized `[0.0..=1.0]` fog density solely from `Environment::weather().fog_density` (`0.0` when disabled or absent; `ADR-0008` §9).
        #[inline]
        pub fn resolve_effective_fog_density(&self, env_fog_density: Option<f32>) -> f32 {
            if !self.enabled {
                return 0.0;
            }
            env_fog_density.map_or(0.0, |d| sanitize_range(d, 0.0, 1.0, 0.0))
        }

        /// Decodes sanitized `inscatter_tint` into linear RGB.
        #[inline]
        pub fn inscatter_tint_linear(&self) -> Vec3 {
            let s = self.sanitized();
            Vec3::new(
                srgb_channel_to_linear(s.inscatter_tint.r),
                srgb_channel_to_linear(s.inscatter_tint.g),
                srgb_channel_to_linear(s.inscatter_tint.b),
            )
        }
    }

    /// Input bundle for [`evaluate_exponential_height_fog_cpu`] (`ADR-0010` `M6`).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HeightFogEvalParams3d {
        /// Camera world position $C$ in right-handed Y-up metres.
        pub camera_pos_yup: Vec3,
        /// Surface fragment world position $P$ in right-handed Y-up metres.
        pub fragment_pos_yup: Vec3,
        /// Height-fog settings.
        pub settings: HeightFogSettings3d,
        /// Optional `Environment::weather().fog_density` (`None` -> `0.0` unless overridden).
        pub env_fog_density: Option<f32>,
        /// Linear RGB `SkyLight.sky` zenith colour (`Vec3::ZERO` if unlit).
        pub sky_zenith_linear: Vec3,
        /// Linear RGB `SkyLight.ground_bounce` colour (`Vec3::ZERO` if unlit).
        pub sky_ground_bounce_linear: Vec3,
        /// `SkyLight.intensity` scalar (`>= 0.0`).
        pub sky_intensity: f32,
        /// Optional unit vector **toward** the primary sun/moon directional light in Y-up space.
        pub primary_sun_dir_yup: Option<Vec3>,
        /// Linear RGB `color * intensity` of the primary directional light.
        pub primary_sun_color_linear: Vec3,
    }

    /// Analytical height-fog evaluation output from [`evaluate_exponential_height_fog_cpu`].
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HeightFogSample3d {
        /// Resolved normalized `[0.0..=1.0]` fog density.
        pub effective_fog_density: f32,
        /// Line-integrated optical depth $\tau \in [0, 80]$.
        pub optical_depth_tau: f32,
        /// Clamped fog blend factor $f_{\text{fog}} = \min(1 - e^{-\tau}, \text{max\_opacity}) \in [0, 1]$.
        pub fog_factor: f32,
        /// Pre-exposure linear RGB atmospheric + Mie sun inscattering radiance.
        pub inscatter_linear: Vec3,
    }

    impl HeightFogSample3d {
        /// Blends pre-tonemap exposed linear surface radiance toward exposed fog inscattering,
        /// matching `mesh3d.wgsl` (`mix(shaded_linear, inscatter_linear * cam_exposure, fog_factor)`).
        #[inline]
        pub fn apply_exposed_linear(
            &self,
            shaded_exposed_linear: Vec3,
            camera_exposure: f32,
        ) -> Vec3 {
            if self.fog_factor <= 0.0 {
                return shaded_exposed_linear;
            }
            let exp = if camera_exposure.is_finite() && camera_exposure > 1e-4 {
                camera_exposure
            } else {
                1e-4
            };
            shaded_exposed_linear.lerp(self.inscatter_linear * exp, self.fog_factor)
        }
    }

    #[inline]
    fn expm1_neg_abs_over_abs(abs_u: f32) -> f32 {
        if abs_u <= 0.05 {
            1.0 - abs_u * (0.5 - abs_u * ((1.0 / 6.0) - abs_u * (1.0 / 24.0)))
        } else {
            let num = 1.0 - libm::exp(-f64::from(abs_u.min(80.0)));
            (num / f64::from(abs_u)) as f32
        }
    }

    #[inline]
    fn sanitize_vec3_nonneg(v: Vec3) -> Vec3 {
        Vec3::new(
            sanitize_range(v.x, 0.0, 1e6, 0.0),
            sanitize_range(v.y, 0.0, 1e6, 0.0),
            sanitize_range(v.z, 0.0, 1e6, 0.0),
        )
    }

    /// Evaluates the exact Base Horizon Fog Inscattering colour (`color_override` decoded to linear
    /// RGB when set, else `tint * (horizon_sky * sky_scale + floor)` from `SkyLight`),
    /// shared identically between CPU reference, `mesh3d.wgsl`, and `sky3d.wgsl`.
    #[inline]
    pub fn compute_base_fog_inscatter_linear(
        sanitized_settings: &HeightFogSettings3d,
        sky_zenith_linear: Vec3,
        sky_ground_bounce_linear: Vec3,
        sky_intensity: f32,
    ) -> Vec3 {
        if let Some(ov) = sanitized_settings.color_override {
            return Vec3::new(
                srgb_channel_to_linear(sanitize_range(ov.r, 0.0, 1.0, 0.0)),
                srgb_channel_to_linear(sanitize_range(ov.g, 0.0, 1.0, 0.0)),
                srgb_channel_to_linear(sanitize_range(ov.b, 0.0, 1.0, 0.0)),
            );
        }
        let tint = sanitized_settings.inscatter_tint_linear();
        let sky_int = sanitize_range(sky_intensity, 0.0, 1e4, 0.0);
        let z_col = sanitize_vec3_nonneg(sky_zenith_linear) * sky_int;
        let b_col = sanitize_vec3_nonneg(sky_ground_bounce_linear) * sky_int;
        let horizon_irr = b_col.lerp(z_col, 0.55);
        tint * (horizon_irr * sanitized_settings.inscatter_sky_scale
            + Vec3::splat(sanitized_settings.inscatter_ambient_floor))
    }

    /// Pure GPU-free CPU reference mirror of `mesh3d.wgsl`'s singularity-free analytical 3D
    /// exponential height-fog line integral (`ADR-0010` Milestone `M6`).
    ///
    /// Integrates $\sigma(y) = \sigma_0 \exp(-k_h (y - y_{\text{base}}))$ along $P(t) = C + t D$
    /// over $t \in [t_{\text{start}}, d]$ by factoring out the lower-altitude endpoint
    /// $a_{\min} = \min(a_0, a_1)$ and $|u| = |a_1 - a_0| \ge 0$:
    /// $$\tau = \sigma_0 \cdot \Delta t \cdot e^{-a_{\min}} \cdot \frac{1 - e^{-|u|}}{|u|}$$
    /// eliminating both the `0 / 0` & `f32` cancellation band on near-horizontal rays
    /// (`|u| <= 0.05` -> 4-term Taylor $1 - |u|/2 + |u|^2/6 - |u|^3/24$, `< 1` `f32` ULP) and
    /// the `0 * Inf = NaN` / high-altitude downward underflow hazard.
    pub fn evaluate_exponential_height_fog_cpu(
        params: &HeightFogEvalParams3d,
    ) -> HeightFogSample3d {
        let cfg = params.settings.sanitized();
        let eff_density = cfg.resolve_effective_fog_density(params.env_fog_density);
        let base_inscatter = compute_base_fog_inscatter_linear(
            &cfg,
            params.sky_zenith_linear,
            params.sky_ground_bounce_linear,
            params.sky_intensity,
        );

        if !cfg.enabled
            || eff_density <= 0.0
            || cfg.max_extinction <= 0.0
            || !params.camera_pos_yup.is_finite()
            || !params.fragment_pos_yup.is_finite()
        {
            return HeightFogSample3d {
                effective_fog_density: eff_density,
                optical_depth_tau: 0.0,
                fog_factor: 0.0,
                inscatter_linear: base_inscatter,
            };
        }

        let delta = params.fragment_pos_yup - params.camera_pos_yup;
        let dist = delta.length();
        if !dist.is_finite() {
            return HeightFogSample3d {
                effective_fog_density: eff_density,
                optical_depth_tau: 0.0,
                fog_factor: 0.0,
                inscatter_linear: base_inscatter,
            };
        }
        let ray_dir = if dist > 1e-6 {
            delta / dist
        } else {
            Vec3::NEG_Z
        };

        let mut inscatter = base_inscatter;
        if cfg.inscatter_sun_strength > 0.0
            && let Some(raw_sun_dir) = params.primary_sun_dir_yup
            && raw_sun_dir.is_finite()
            && let Some(sun_dir) = raw_sun_dir.try_normalize()
        {
            let sun_col = sanitize_vec3_nonneg(params.primary_sun_color_linear);
            let align = ray_dir.dot(sun_dir).max(0.0);
            let lobe = libm::pow(f64::from(align), f64::from(cfg.inscatter_sun_power)) as f32;
            inscatter += sun_col * (cfg.inscatter_sun_strength * lobe);
        }

        let sigma_0 = eff_density * cfg.max_extinction;
        if dist <= cfg.start_distance_m || sigma_0 <= 0.0 {
            return HeightFogSample3d {
                effective_fog_density: eff_density,
                optical_depth_tau: 0.0,
                fog_factor: 0.0,
                inscatter_linear: inscatter,
            };
        }

        let dt = dist - cfg.start_distance_m;
        let y0 = params.camera_pos_yup.y + cfg.start_distance_m * ray_dir.y;
        let y1 = params.fragment_pos_yup.y;
        let a0 = cfg.height_falloff_per_m * (y0 - cfg.base_height_m);
        let a1 = cfg.height_falloff_per_m * (y1 - cfg.base_height_m);
        let a_min = sanitize_range(a0.min(a1), -40.0, 80.0, 80.0);
        let abs_u = (a1 - a0).abs();
        let exp_neg_a_min = libm::exp(-f64::from(a_min)) as f32;
        let raw_tau = sigma_0 * dt * exp_neg_a_min * expm1_neg_abs_over_abs(abs_u);
        let tau = sanitize_range(raw_tau, 0.0, 80.0, 80.0);
        let one_minus_exp_tau = (1.0 - libm::exp(-f64::from(tau))) as f32;
        let f_fog = sanitize_range(one_minus_exp_tau, 0.0, cfg.max_opacity, 0.0);

        HeightFogSample3d {
            effective_fog_density: eff_density,
            optical_depth_tau: tau,
            fog_factor: f_fog,
            inscatter_linear: inscatter,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn height_fog_cpu_matches_riemann_quadrature_and_is_continuous_across_horizontal_taylor_seam()
         {
            let cfg = HeightFogSettings3d::default()
                .with_max_extinction(0.06)
                .with_base_height_m(1.0)
                .with_height_falloff_per_m(0.25)
                .with_start_distance_m(2.0)
                .with_max_opacity(1.0)
                .with_inscatter_ambient_floor(0.20);

            for (cam, frag) in [
                (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 1.0, -22.0)),
                (Vec3::new(0.0, 12.0, 0.0), Vec3::new(0.0, 0.0, -16.0)),
                (Vec3::new(0.0, -2.0, 0.0), Vec3::new(5.0, 9.0, -18.0)),
                (Vec3::new(0.0, 950.0, 0.0), Vec3::new(0.0, 0.0, -50.0)),
            ] {
                let sample = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
                    camera_pos_yup: cam,
                    fragment_pos_yup: frag,
                    settings: cfg,
                    env_fog_density: Some(0.80),
                    sky_zenith_linear: Vec3::new(0.2, 0.4, 0.8),
                    sky_ground_bounce_linear: Vec3::new(0.1, 0.1, 0.1),
                    sky_intensity: 0.5,
                    primary_sun_dir_yup: Some(Vec3::new(0.0, 0.6, -0.8)),
                    primary_sun_color_linear: Vec3::ONE,
                });

                // 8,000-step `f64` midpoint Riemann quadrature reference:
                let delta = (frag - cam).as_dvec3();
                let dist = delta.length();
                let dir = delta / dist;
                let t0 = f64::from(cfg.start_distance_m);
                let sigma0 = 0.80 * f64::from(cfg.max_extinction);
                let kh = f64::from(cfg.height_falloff_per_m);
                let yb = f64::from(cfg.base_height_m);
                let steps = 8_000usize;
                let h = (dist - t0) / (steps as f64);
                let mut tau_num = 0.0f64;
                for i in 0..steps {
                    let t = t0 + (i as f64 + 0.5) * h;
                    let y = f64::from(cam.y) + t * dir.y;
                    tau_num += sigma0 * (-kh * (y - yb)).exp() * h;
                }
                let f_num = (1.0 - (-tau_num).exp()) as f32;
                assert!(
                    (sample.fog_factor - f_num).abs() < 1e-4,
                    "Closed-form height fog ({}) drifted from numerical integral ({}) for {cam:?} -> {frag:?}",
                    sample.fog_factor,
                    f_num
                );
            }

            // Taylor seam continuity right across `|u| = 0.05` (`< 3e-6` with zero `1 - exp(-u)` cancellation):
            let left = expm1_neg_abs_over_abs(0.049_999);
            let right = expm1_neg_abs_over_abs(0.050_001);
            assert!(
                (left - right).abs() < 3e-6,
                "Taylor seam discontinuity: left={left} right={right}"
            );
            assert!((expm1_neg_abs_over_abs(0.0) - 1.0).abs() < 1e-7);
        }

        #[test]
        fn hostile_nan_and_infinite_sky_and_fog_parameters_never_panic_or_emit_nan() {
            let bad = [
                0.0f32,
                -0.0,
                -1.0,
                1.0,
                1e9,
                -1e9,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ];
            for &a in &bad {
                for &b in &bad {
                    let sky = SkyDomeSettings3d {
                        enabled: true,
                        horizon_blend_power: a,
                        horizon_glow_strength: b,
                        sun_disc_cos_inner: a,
                        sun_disc_cos_outer: b,
                        sun_disc_intensity: a,
                        star_intensity: b,
                        cloud_desaturation: a,
                        horizon_fog_blend: b,
                    }
                    .sanitized();
                    assert!(
                        sky.horizon_blend_power.is_finite()
                            && sky.sun_disc_cos_inner > sky.sun_disc_cos_outer
                            && sky.resolve_cloud_cover(Some(b)).is_finite()
                    );

                    let fog = HeightFogSettings3d {
                        enabled: true,
                        max_extinction: a,
                        base_height_m: a,
                        height_falloff_per_m: b,
                        start_distance_m: a,
                        max_opacity: b,
                        color_override: Some(Color::rgba(b, a, b, a)),
                        inscatter_tint: Color::rgba(a, b, a, b),
                        inscatter_sky_scale: a,
                        inscatter_ambient_floor: b,
                        inscatter_sun_strength: a,
                        inscatter_sun_power: b,
                    };
                    let out = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
                        camera_pos_yup: Vec3::new(a, b, 0.0),
                        fragment_pos_yup: Vec3::new(0.0, a, b),
                        settings: fog,
                        env_fog_density: Some(a),
                        sky_zenith_linear: Vec3::splat(a),
                        sky_ground_bounce_linear: Vec3::splat(b),
                        sky_intensity: a,
                        primary_sun_dir_yup: Some(Vec3::new(a, b, 1.0)),
                        primary_sun_color_linear: Vec3::splat(b),
                    });
                    assert!(
                        out.effective_fog_density.is_finite()
                            && out.optical_depth_tau.is_finite()
                            && out.fog_factor.is_finite()
                            && (0.0..=1.0).contains(&out.fog_factor)
                            && out.inscatter_linear.is_finite()
                    );
                }
            }
        }

        #[test]
        fn height_fog_cpu_mirror_pins_exact_ieee754_f32_to_bits_and_color_override() {
            // 1. Horizontal Taylor-branch (`|u| == 0.0`, `y0 == y1 == base_height_m == 1.0`,
            //    `max_extinction = 0.125`, `fog_density = 0.5`, `dt = 16.0` -> exact `tau == 1.0`)
            //    using `SkyLight`-derived base inscatter (`color_override: None`):
            let sky_cfg = HeightFogSettings3d::default()
                .with_max_extinction(0.125)
                .with_base_height_m(1.0)
                .with_height_falloff_per_m(0.25)
                .with_start_distance_m(4.0)
                .with_max_opacity(1.0)
                .with_inscatter_tint(Color::WHITE)
                .with_inscatter_sky_scale(1.0)
                .with_inscatter_ambient_floor(0.0)
                .with_sun_inscatter(0.25, 4.0)
                .with_color_override(None);
            let s_horiz = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
                camera_pos_yup: Vec3::new(0.0, 1.0, 0.0),
                fragment_pos_yup: Vec3::new(0.0, 1.0, -20.0),
                settings: sky_cfg,
                env_fog_density: Some(0.5),
                sky_zenith_linear: Vec3::new(0.20, 0.40, 0.80),
                sky_ground_bounce_linear: Vec3::new(0.10, 0.20, 0.30),
                sky_intensity: 0.5,
                primary_sun_dir_yup: Some(Vec3::new(0.0, 0.0, -1.0)),
                primary_sun_color_linear: Vec3::new(0.80, 0.60, 0.40),
            });
            assert_eq!(s_horiz.effective_fog_density.to_bits(), 0.5_f32.to_bits());
            assert_eq!(s_horiz.optical_depth_tau.to_bits(), 1.0_f32.to_bits());
            let exp_f_horiz = ((1.0 - libm::exp(-1.0_f64)) as f32).to_bits();
            assert_eq!(s_horiz.fog_factor.to_bits(), exp_f_horiz);
            assert_eq!(
                s_horiz.inscatter_linear.to_array().map(f32::to_bits),
                [0x3e8e_147b, 0x3e9c_28f6, 0x3ec6_6667],
                "SkyLight-derived + Mie sun inscatter f32::to_bits drifted: {:?}",
                s_horiz
                    .inscatter_linear
                    .to_array()
                    .map(|v| format!("0x{:08x}", v.to_bits()))
            );

            // 2. Explicit `color_override: Some(Color)` replaces `SkyLight`-derived base inscatter
            //    while preserving Mie sun lobe & slanted height-falloff integral `f32::to_bits`:
            let ov_color = Color::from_rgba8(240, 64, 180, 255);
            let ov_cfg = sky_cfg
                .with_sun_inscatter(0.0, 4.0)
                .with_color_override(Some(ov_color));
            let s_slanted_ov = evaluate_exponential_height_fog_cpu(&HeightFogEvalParams3d {
                camera_pos_yup: Vec3::new(0.0, 9.0, 0.0),
                fragment_pos_yup: Vec3::new(0.0, 1.0, -15.0),
                settings: ov_cfg,
                env_fog_density: Some(0.5),
                sky_zenith_linear: Vec3::new(0.90, 0.90, 0.90),
                sky_ground_bounce_linear: Vec3::new(0.90, 0.90, 0.90),
                sky_intensity: 4.0,
                primary_sun_dir_yup: None,
                primary_sun_color_linear: Vec3::ZERO,
            });
            let expected_ov_bits = [
                srgb_channel_to_linear(ov_color.r).to_bits(),
                srgb_channel_to_linear(ov_color.g).to_bits(),
                srgb_channel_to_linear(ov_color.b).to_bits(),
            ];
            assert_eq!(
                s_slanted_ov.inscatter_linear.to_array().map(f32::to_bits),
                expected_ov_bits
            );
            assert_ne!(
                s_slanted_ov.inscatter_linear.to_array().map(f32::to_bits),
                s_horiz.inscatter_linear.to_array().map(f32::to_bits)
            );
            assert_eq!(
                (
                    s_slanted_ov.optical_depth_tau.to_bits(),
                    s_slanted_ov.fog_factor.to_bits()
                ),
                (0x3ed5_1151, 0x3eae_4b29),
                "Slanted ray (tau, f_fog) f32::to_bits: (0x{:08x}, 0x{:08x})",
                s_slanted_ov.optical_depth_tau.to_bits(),
                s_slanted_ov.fog_factor.to_bits()
            );
        }
    }
}

pub use atmosphere::{
    HeightFogEvalParams3d, HeightFogSample3d, HeightFogSettings3d, SkyDomeSettings3d,
    compute_base_fog_inscatter_linear, evaluate_exponential_height_fog_cpu,
};
pub use authored::{Authored3dError, Authored3dProblem, UNIT_VEC3_TOLERANCE};
pub use authored_camera::{
    AuthoredCamera3d, AuthoredProjection3d, AuthoredResolution3d, AuthoredSkyMode3d,
    MIN_CLIP_GAP_M, MSAA_SAMPLES_3D,
};
pub use authored_mesh::{AuthoredMesh3d, AuthoredMeshSource3d, GLB_EXTENSION};
pub use gltf_loader::{
    DecodedGltfDocument, DecodedGltfMaterial, GlbMeshEntry, GlbNodeEntry, GltfDecodeStats,
    GltfError, GltfLoadError, GltfNode, GltfSceneAsset, MAX_GLTF_ACCESSORS, MAX_GLTF_BUFFER_BYTES,
    MAX_GLTF_BUFFER_VIEWS, MAX_GLTF_BUFFERS, MAX_GLTF_HIERARCHY_DEPTH, MAX_GLTF_IMAGE_DIMENSION,
    MAX_GLTF_IMAGE_RGBA_BYTES, MAX_GLTF_IMAGES, MAX_GLTF_INDICES_PER_PRIMITIVE,
    MAX_GLTF_JSON_BYTES, MAX_GLTF_JSON_DEPTH, MAX_GLTF_MATERIALS, MAX_GLTF_MESHES, MAX_GLTF_NODES,
    MAX_GLTF_PRIMITIVES_PER_MESH, MAX_GLTF_SAMPLERS, MAX_GLTF_SCENE_INSTANCED_INDICES,
    MAX_GLTF_SCENE_INSTANCED_VERTICES, MAX_GLTF_SCENE_SUBMESH_INSTANCES, MAX_GLTF_SCENES,
    MAX_GLTF_TEXTURES, MAX_GLTF_TOTAL_IMAGE_BYTES, MAX_GLTF_TOTAL_INDICES,
    MAX_GLTF_TOTAL_PNG_CHUNKS, MAX_GLTF_TOTAL_PNG_INPUT_BYTES, MAX_GLTF_TOTAL_PRIMITIVES,
    MAX_GLTF_TOTAL_VERTICES, MAX_GLTF_VERTICES_PER_PRIMITIVE, decode_glb_bytes,
    decode_glb_bytes_with_stats, decode_png_bytes_with_metadata_policy,
    encode_mesh_glb_with_node_matrix, encode_multi_node_glb, encode_single_mesh_glb,
    load_glb_from_bytes,
};
pub use light3d::{AuthoredLight3d, Light3d, LightKind3d, sanitize_spot_cone_cosines};
pub use material::{
    AlphaMode3d, MAT_TEX_BASE_COLOR, MAT_TEX_EMISSIVE, MAT_TEX_METALLIC_ROUGHNESS, MAT_TEX_NORMAL,
    MAT_TEX_OCCLUSION, MaterialUniform3d, ShadingModel3d, StandardMaterial3d,
    linear_channel_to_srgb, srgb_channel_to_linear, srgb_color_to_linear_rgba,
};
pub use primitives::{
    box_mesh, capsule, cylinder, icosphere, plane, subdivided_grid, torus, uv_sphere,
};
pub use projection::{
    Camera3d, Frustum3d, FrustumPlane3d, OBLIQUE_HEIGHT_RANGE_3D, OrbitFlyCameraController,
    Projection3d, Ray3d, RenderResolution3d, SkyMode3d, ndc_triangle_signed_area,
    oblique_view_proj_xyh, oblique_view_proj_yup_meters,
};
pub use render_resources3d::{
    AuthoredLighting3d, AuthoredRenderResources3d, AuthoredShadows3d, AuthoredSkyLight3d,
};
pub use resolve::{
    MAX_DERIVED_NODES_3D, MAX_GLB_TABLE_ENTRIES_3D, MAX_HIERARCHY_DEPTH_3D,
    MAX_MESH_DIAGNOSTICS_3D, MAX_MESH_SOURCE_BYTES_3D, MeshDiagnostic3d, MeshRequest3d,
    MeshResolveError3d, MeshSource3d, MeshTableCounts3d, MeshTotals3d, ResolvedDraw3d,
    ResolvedMeshes3d, resolve_meshes_3d, validate_meshes_3d,
};
pub use shadow::{
    DirectionalShadowConfig3d, MAX_DIRECTIONAL_SHADOW_CASCADES, MAX_SHADOW_CASCADE_RESOLUTION,
    MIN_SHADOW_CASCADE_RESOLUTION, POST_SNAP_MIN_GUARD_TEXELS, SHADOW_CASCADE_GUARD_TEXELS,
    ShadowCascadeCount3d, StabilizedDirectionalShadowPlan3d, StabilizedShadowCascade3d,
    WEBGL2_SPEC_MIN_MAX_TEXTURE_DIMENSION_2D, build_world_origin_light_basis,
    compute_stabilized_directional_cascades, compute_stabilized_directional_cascades_with_limit,
};
pub use vertex::{
    Aabb3d, BoundingSphere3d, IndexBuffer3d, Mesh3d, MeshAsset, MeshInstanceGpu,
    MeshValidationError, SubMesh3d, Vertex3d, compute_mikktspace_tangents, compute_smooth_normals,
    is_mirrored_winding,
};
