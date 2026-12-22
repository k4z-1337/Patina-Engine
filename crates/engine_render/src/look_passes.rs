//! Per-frame orchestration of the look stack (ADR-0006). GPU objects are created lazily the first
//! time their effect is active; with everything off nothing is allocated or recorded.

use engine_assets::AssetServer;
use glam::IVec2;

use crate::composite::OutputPlan;
use crate::extract::ExtractedSprite;
use crate::gpu::GpuContext;
use crate::grade::GradePass;
use crate::lighting::gpu_proxy::{ProxyFrame, ShadowDirections};
use crate::lighting::lit_pass::LitPass;
use crate::lighting::occlusion_pass::OcclusionPass;
use crate::lighting::{ExtractedLighting, ExtractedLitSprite, LightingFrameStats, LightingTier};
use crate::look::{
    ActiveLook, ExtractedLight, ExtractedLook, ExtractedShadowCaster, LookFrameStats,
};
use crate::math::SceneView;
use crate::post::{PostFrame, PostStack};
use crate::renderer::ZoomFrame;
use crate::scene_cache::{SlotMask, SlotRef};
use crate::scene_target::SceneTarget;
use crate::shadow::{ShadowFrame, ShadowPass};
use crate::sprite_batch::SpriteBatcher;

/// Everything the look needs from `Renderer::draw`, built once per frame.
pub(crate) struct LookFrame<'a> {
    /// The drawn plan (its layout is the zoomed one while a zoom step is drawn).
    pub plan: &'a OutputPlan,
    /// The unzoomed aperture, scale and bar clear while a zoom step is drawn.
    pub zoom: Option<&'a ZoomFrame>,
    /// The scene-cache slot of this frame's scene target.
    pub slot: SlotRef,
    pub output_format: wgpu::TextureFormat,
    pub view: &'a SceneView,
    pub shift: IVec2,
    pub look: Option<&'a ExtractedLook>,
    pub active: ActiveLook,
    pub casters: &'a [ExtractedShadowCaster],
    pub lights: &'a [ExtractedLight],
    pub sprites: &'a [ExtractedSprite],
    #[cfg(feature = "materials")]
    pub source_sprites: &'a [ExtractedSprite],
    pub assets: &'a AssetServer,
    pub world2d: bool,
    /// Route B grades the combined frame and samples bloom at output resolution.
    #[cfg(feature = "mesh3d")]
    pub native_3d: bool,
    pub period: i64,
    pub oblique: Option<&'a crate::oblique::ExtractedObliqueMeshes>,
    pub rig: Option<&'a ExtractedLighting>,
    pub lit: &'a [ExtractedLitSprite],
    /// Lighting counters of the extracted data.
    pub lighting: LightingFrameStats,
}

impl<'a> LookFrame<'a> {
    /// Proxy geometry and implicit alpha bounds belong to the authored art. Surface
    /// shading changes its displayed albedo independently of the physical caster.
    pub fn caster_sprites(&self) -> &'a [ExtractedSprite] {
        #[cfg(feature = "materials")]
        return self.source_sprites;
        #[cfg(not(feature = "materials"))]
        self.sprites
    }
}

#[derive(Debug, Default)]
pub(crate) struct LookPasses {
    pub(crate) stats: LookFrameStats,
    pub(crate) shadow: Option<ShadowPass>,
    pub(crate) grade: Option<GradePass>,
    grade_ready: bool,
    pub(crate) occlusion: Option<OcclusionPass>,
    pub(crate) lit: Option<LitPass>,
    pub(crate) lit_ready: bool,
    pub(crate) oblique_receivers_ready: bool,
    glows: Vec<ExtractedLight>,
    directions: ShadowDirections,
    pub(crate) post: PostStack,
    #[cfg(feature = "mesh3d")]
    native_size: Option<glam::UVec2>,
}

impl LookPasses {
    /// Uploads every uniform, instance and LUT before the encoder is created. Returns whether the
    /// native post stack runs (`CompositeUpscale` then targets the `PostTarget`).
    pub(crate) fn prepare(
        &mut self,
        gpu: &GpuContext,
        f: &LookFrame<'_>,
        batcher: &SpriteBatcher,
        scene: &SceneTarget,
    ) -> bool {
        let previous = self.stats.active.lighting;
        if f.active.lighting != LightingTier::Lit {
            self.occlusion = None;
            // The oblique depth receiver also needs the material table for
            // reconstruction when its colour path is unlit.
            if f.oblique.is_none() {
                self.lit = None;
            }
            if previous == LightingTier::Lit
                && let Some(grade) = &mut self.grade
            {
                grade.release_lamp_shares();
            }
        }
        if f.active.lighting == LightingTier::Off
            && previous != LightingTier::Off
            && let Some(shadow) = &mut self.shadow
        {
            shadow.release_proxies();
        }
        self.stats = LookFrameStats {
            active: f.active,
            ..LookFrameStats::default()
        };
        if f.active.lighting != LightingTier::Off {
            self.stats.lighting = f.lighting;
        }
        let shadows = if let Some(look) = f.look {
            self.directions.select(
                f.rig,
                &look.settings.lighting,
                look.reduced_motion.then_some(f.period),
            )
        } else {
            self.directions = Default::default();
            [None; 2]
        };
        match f.look {
            Some(look)
                if f.active.shadows
                    && (!f.casters.is_empty()
                        || (f.active.lighting != LightingTier::Off && f.lighting.proxies > 0)) =>
            {
                let pass = self
                    .shadow
                    .get_or_insert_with(|| ShadowPass::new(gpu, batcher));
                let s = pass.prepare(
                    gpu,
                    &ShadowFrame {
                        view: f.view,
                        slot: f.slot,
                        scene_size: scene.size(),
                        scene_density: f.plan.layout.scene_density.max(1),
                        settings: &look.settings.shadows,
                        proxy: (f.active.lighting != LightingTier::Off).then_some(ProxyFrame {
                            direction: shadows[0]
                                .filter(|_| f.active.lighting == LightingTier::ProxyMask)
                                .map(|(_, d)| d),
                            lit: f.lit,
                            settings: &look.settings.lighting,
                        }),
                        casters: f.casters,
                        sprites: f.caster_sprites(),
                        batcher,
                        assets: f.assets,
                    },
                );
                self.stats.shadow_casters = s.casters;
                self.stats.shadow_quads = s.quads;
                self.stats.shadow_culled = s.culled;
            }
            _ => {
                if let Some(pass) = self.shadow.as_mut() {
                    pass.clear();
                }
            }
        }
        if f.world2d
            && f.active.lighting == LightingTier::Lit
            && f.rig
                .is_some_and(|r| r.directionals.iter().any(|d| d.shadows))
            && (f.lighting.proxies > 0 || !f.casters.is_empty() || f.oblique.is_some())
        {
            let pass = self
                .occlusion
                .get_or_insert_with(|| OcclusionPass::new(gpu, batcher));
            pass.prepare(gpu, f, batcher, shadows);
            self.stats.lighting.occlusion_maps = pass.len() as u32;
            self.stats.lighting.elevation_adjustments = pass.elevation_adjustments;
            self.stats.lighting.oversized_maps = pass.oversized_maps;
            self.stats.extra_passes += pass.len() as u32;
        } else if let Some(pass) = &mut self.occlusion {
            pass.clear();
        }
        let receivers_prepared = f.world2d
            && (f.active.lighting == LightingTier::Lit || f.oblique.is_some())
            && (!batcher.instances().is_empty() || f.oblique.is_some())
            && {
                let pass = self.lit.get_or_insert_with(|| LitPass::new(gpu, batcher));
                pass.prepare(
                    gpu,
                    f,
                    batcher,
                    self.occlusion.as_ref(),
                    self.shadow
                        .as_ref()
                        .filter(|s| s.has_work())
                        .and_then(ShadowPass::mask_view),
                )
            };
        self.lit_ready = receivers_prepared && f.active.lighting == LightingTier::Lit;
        self.oblique_receivers_ready = receivers_prepared && f.oblique.is_some();
        self.grade_ready = false;
        #[cfg(feature = "mesh3d")]
        let effect_slot = self.effect_slot(f);
        // The native post target is validated after grade preparation. Never
        // allocate its scratch copy for an unsupported surface.
        #[cfg(feature = "mesh3d")]
        let grade = f.active.grade
            && (!f.native_3d
                || (f.plan.layout.surface_size.min_element() > 0
                    && f.plan.layout.surface_size.max_element() <= gpu.max_texture_dimension()));
        #[cfg(not(feature = "mesh3d"))]
        let grade = f.active.grade;
        if grade && let Some(look) = f.look {
            let pass = self.grade.get_or_insert_with(|| GradePass::new(gpu));
            let has_emission = f.lighting.point_lights > 0
                || f.lighting.spot_lights > 0
                || f.lighting.emissive_sprites > 0;
            let bypass = if self.lit_ready && has_emission && look.settings.lights.intensity > 0.0 {
                look.settings.lighting.light_grade_bypass
            } else {
                0.0
            };
            #[cfg(feature = "mesh3d")]
            let scene = if f.native_3d {
                f.plan.layout.surface_size
            } else {
                scene.size()
            };
            self.grade_ready = pass.prepare(
                gpu,
                scene,
                #[cfg(feature = "mesh3d")]
                effect_slot,
                #[cfg(not(feature = "mesh3d"))]
                f.slot,
                &look.settings.grade,
                f.assets,
                bypass,
            );
            self.stats.graded = self.grade_ready;
            self.stats.extra_passes += u32::from(self.grade_ready);
        }
        let graded = self.grade_share().is_some();
        if let Some(lit) = &mut self.lit {
            lit.prepare_grade(gpu, batcher, graded, f.oblique.is_some());
        }
        self.glows.clear();
        let mut post_active = f.active;
        let explicit_glows = f.world2d && f.active.lighting == LightingTier::Lit;
        #[cfg(feature = "mesh3d")]
        let explicit_glows = explicit_glows || (f.native_3d && !f.sprites.is_empty());
        let post_lights = if explicit_glows && f.active.lights {
            if let Some(rig) = f.rig {
                let points = rig
                    .point_lights
                    .iter()
                    .map(|p| (p.center, p.color, p.intensity, p.glow));
                let spots = rig
                    .spot_lights
                    .iter()
                    .map(|p| (p.center, p.color, p.intensity, p.glow));
                for (center, color, intensity, glow) in points.chain(spots) {
                    if let Some(glow) = glow.filter(|g| {
                        g.intensity.is_finite()
                            && g.intensity > 0.0
                            && g.radius.is_finite()
                            && g.radius > 0.0
                    }) {
                        let scale = intensity * glow.intensity;
                        self.glows.push(ExtractedLight {
                            position: engine_core::world_space::to_plane(center),
                            color: [color.r * scale, color.g * scale, color.b * scale, 1.0],
                            radius: glow.radius,
                            bands: glow.bands.max(1),
                            cone: None,
                        });
                    }
                }
            }
            post_active.lights = !self.glows.is_empty();
            self.glows.as_slice()
        } else {
            f.lights
        };
        let use_post = match f.look {
            Some(look) if post_active.needs_post_target() => self.post.prepare(
                gpu,
                &PostFrame {
                    world2d: f.world2d,
                    #[cfg(feature = "mesh3d")]
                    native_3d: f.native_3d,
                    layout: &f.plan.layout,
                    zoom: f.zoom,
                    #[cfg(feature = "mesh3d")]
                    slot: effect_slot,
                    #[cfg(not(feature = "mesh3d"))]
                    slot: f.slot,
                    srgb_output: f.plan.srgb_output,
                    output_format: f.output_format,
                    view: f.view,
                    shift: f.shift,
                    scene_target_size: scene.size(),
                    look,
                    active: &post_active,
                    lights: post_lights,
                    assets: f.assets,
                },
            ),
            _ => false,
        };
        if use_post {
            let p = self.post.frame();
            self.stats.post_target_used = true;
            self.stats.lights_drawn = p.lights;
            self.stats.bloom_levels = p.bloom_levels;
            self.stats.extra_passes += p.passes;
        }
        use_post
    }

    pub fn grade_share(&self) -> Option<&wgpu::TextureView> {
        self.grade
            .as_ref()
            .filter(|_| self.grade_ready)
            .and_then(GradePass::share_view)
    }
    /// Records copy(scene -> scratch) + `grade_pass`. Returns draw calls.
    pub(crate) fn encode_grade(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &SceneTarget,
    ) -> u32 {
        match (&self.grade, self.grade_ready) {
            (Some(grade), true) => grade.encode(encoder, scene),
            _ => 0,
        }
    }

    /// The native LUT runs once, after any sprite overlay and before PostLights.
    #[cfg(feature = "mesh3d")]
    pub(crate) fn encode_native_grade(&self, encoder: &mut wgpu::CommandEncoder) -> u32 {
        match (&self.grade, self.post.target()) {
            (Some(grade), Some(target)) if self.grade_ready && self.post.frame().in_use => {
                grade.encode_native(encoder, target, self.post.frame().scissor)
            }
            _ => 0,
        }
    }

    // A letterbox resize can change the output without changing any scene
    // size. Drop the old native entries even if the effects are off this frame.
    #[cfg(feature = "mesh3d")]
    fn effect_slot(&mut self, f: &LookFrame<'_>) -> SlotRef {
        use crate::scene_cache::NATIVE_OUTPUT;

        let size = f.native_3d.then_some(f.plan.layout.surface_size);
        if self.native_size.is_some() && self.native_size != size {
            self.evict_slots(1 << NATIVE_OUTPUT.index);
        }
        self.native_size = size;
        if f.native_3d { NATIVE_OUTPUT } else { f.slot }
    }

    /// Drops cached textures and bind groups for the indicated slots.
    pub(crate) fn evict_slots(&mut self, mask: SlotMask) {
        if mask == 0 {
            return;
        }
        if let Some(s) = self.shadow.as_mut() {
            s.evict_slots(mask);
        }
        if let Some(g) = self.grade.as_mut() {
            g.evict_slots(mask);
        }
        self.post.evict_slots(mask);
    }

    /// Slot-keyed resources (textures and bind groups) created so far.
    pub(crate) fn slot_allocations(&self) -> u64 {
        self.shadow.as_ref().map_or(0, ShadowPass::allocations)
            + self.grade.as_ref().map_or(0, GradePass::allocations)
            + self.post.allocations()
    }

    /// Bytes of the grade, post and bloom textures held now.
    #[cfg(feature = "mesh3d")]
    pub(crate) fn target_bytes(&self) -> u64 {
        self.grade.as_ref().map_or(0, GradePass::target_bytes) + self.post.target_bytes()
    }

    pub(crate) fn invalidate_image(&mut self, image: u64) {
        if let Some(pass) = &mut self.lit {
            pass.invalidate_image(image);
        }
        if let Some(pass) = &mut self.occlusion {
            pass.bounds.invalidate_image(image);
        }
        if let Some(s) = self.shadow.as_mut() {
            s.invalidate_image(image);
        }
        if let Some(g) = self.grade.as_mut() {
            g.invalidate_image(image);
        }
        self.post.invalidate_image(image);
    }

    pub(crate) fn invalidate_palette(&mut self, palette: u64) {
        if let Some(pass) = &mut self.occlusion {
            pass.bounds.invalidate_palette(palette);
        }
        if let Some(s) = self.shadow.as_mut() {
            s.invalidate_palette(palette);
        }
    }
}
