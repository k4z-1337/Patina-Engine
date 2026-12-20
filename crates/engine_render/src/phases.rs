//! Ordered render phases (ADR-0002 §4 plus the native-resolution post stack) and the
//! reserved UI target.

use engine_core::ViewportConfig;
use glam::UVec2;

/// Which resolution a phase works at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PhaseResolution {
    /// The low-resolution `SceneTarget` (`(W+2)×(H+2)` texels).
    Internal,
    /// The output (surface or external texture) at physical resolution, after the upscale.
    Native,
    /// The `UiTarget`, at its own integer UI scale.
    Ui,
}

/// Render phases in execution order. Optional effects record work only when enabled.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RenderPhase {
    /// Primary 3D geometry pass when an active `Camera3d` owns the frame (`ADR-0010` §4.1.2 Route
    /// A2 under `mesh3d`), or light-space prepasses in 2.5D hybrid mode (`ADR-0007` §8).
    Opaque3d,
    /// Sprites and tiles into the `SceneTarget`; casters' shadows are resolved between receiver and caster batches.
    World2d,
    /// Grade the scene. Native 3D first composites sprites over the resolved 3D image.
    LightingAndGrade,
    /// Transition on the graded scene or the graded native 3D aperture.
    Transition,
    /// Integer nearest upscale with the sub-pixel camera shift. Native 3D is already at output size.
    CompositeUpscale,
    /// Native-resolution post stack, step 1: additive 2D point lights into the `PostTarget`.
    PostLights,
    /// Native-resolution post stack, step 2: optional screen-space contact ellipses.
    PostContactShadows,
    /// Native-resolution post stack, step 3: world-anchored bloom chain, applied by `PostResolve`.
    PostBloom,
    /// Native-resolution post stack, step 4: optional 2D ground-plane focus band.
    PostDepthOfField,
    /// Native-resolution post stack, step 5: fog + vignette + bloom add, recorded with `PostResolve` to the output.
    PostFog,
    /// Retained pixel-art UI: `ExtractedUi` quads drawn into the `UiTarget` canvas and
    /// composited crisp-nearest at the integer UI scale.
    Ui,
    /// Developer overlay (`OverlayPass`, ADR-0011).
    DebugOverlay,
}

impl RenderPhase {
    /// Every phase, in execution order.
    pub const ORDERED: [Self; 12] = [
        Self::Opaque3d,
        Self::World2d,
        Self::LightingAndGrade,
        Self::Transition,
        Self::CompositeUpscale,
        Self::PostLights,
        Self::PostContactShadows,
        Self::PostBloom,
        Self::PostDepthOfField,
        Self::PostFog,
        Self::Ui,
        Self::DebugOverlay,
    ];

    /// The native-resolution post stack that runs right after `CompositeUpscale`, in order.
    pub const POST_STACK: [Self; 5] = [
        Self::PostLights,
        Self::PostContactShadows,
        Self::PostBloom,
        Self::PostDepthOfField,
        Self::PostFog,
    ];

    /// Stable name for logs and profilers.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Opaque3d => "opaque_3d",
            Self::World2d => "world_2d",
            Self::LightingAndGrade => "lighting_and_grade",
            Self::Transition => "transition",
            Self::CompositeUpscale => "composite_upscale",
            Self::PostLights => "post_lights",
            Self::PostContactShadows => "post_contact_shadows",
            Self::PostBloom => "post_bloom",
            Self::PostDepthOfField => "post_depth_of_field",
            Self::PostFog => "post_fog",
            Self::Ui => "ui",
            Self::DebugOverlay => "debug_overlay",
        }
    }

    /// Resolution for the pixel-art route. Native 3D grades and transitions at output resolution.
    pub const fn resolution(self) -> PhaseResolution {
        match self {
            Self::Opaque3d | Self::World2d | Self::LightingAndGrade | Self::Transition => {
                PhaseResolution::Internal
            }
            Self::Ui => PhaseResolution::Ui,
            Self::CompositeUpscale
            | Self::PostLights
            | Self::PostContactShadows
            | Self::PostBloom
            | Self::PostDepthOfField
            | Self::PostFog
            | Self::DebugOverlay => PhaseResolution::Native,
        }
    }

    /// Resolution for a selected 3D camera. The overlay still uses a pixel canvas.
    /// Native grading and transitions operate on the combined output aperture.
    #[cfg(feature = "mesh3d")]
    pub const fn resolution_for_camera(
        self,
        resolution: engine_mesh::RenderResolution3d,
    ) -> PhaseResolution {
        match (self, resolution) {
            (
                Self::Opaque3d | Self::LightingAndGrade | Self::Transition,
                engine_mesh::RenderResolution3d::Native { .. },
            ) => PhaseResolution::Native,
            _ => self.resolution(),
        }
    }

    /// Whether the phase records GPU work in this build configuration.
    pub const fn is_implemented(self) -> bool {
        true
    }
}

/// The retained-UI canvas (ADR-0004): its size in UI pixels and its integer scale, computed
/// every frame from the output size. The `Ui` phase allocates a matching texture (with the
/// same 1-texel margin as the `SceneTarget`) only while an `ExtractedUi` list is non-empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiTarget {
    /// UI canvas size in UI pixels (`output / scale`, floored, at least `1×1`).
    pub logical_size: UVec2,
    /// Integer UI scale: `ViewportConfig::ui_scale`, else the world's composite scale.
    pub scale: u32,
}

impl UiTarget {
    /// Computes the UI canvas for an output of `output_size` pixels.
    pub fn compute(config: &ViewportConfig, output_size: UVec2, world_scale: u32) -> Self {
        let scale = config.ui_scale.unwrap_or(world_scale).max(1);
        Self {
            logical_size: (output_size / scale).max(UVec2::ONE),
            scale,
        }
    }

    /// The canvas for an output of `output_size` pixels at an explicit integer `scale`.
    pub fn with_scale(output_size: UVec2, scale: u32) -> Self {
        let scale = scale.max(1);
        Self {
            logical_size: (output_size / scale).max(UVec2::ONE),
            scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phases_are_ordered_with_post_stack_after_composite() {
        let mut sorted = RenderPhase::ORDERED;
        sorted.sort();
        assert_eq!(sorted, RenderPhase::ORDERED);
        let composite = RenderPhase::ORDERED
            .iter()
            .position(|p| *p == RenderPhase::CompositeUpscale)
            .unwrap();
        assert_eq!(
            &RenderPhase::ORDERED[composite + 1..composite + 1 + RenderPhase::POST_STACK.len()],
            &RenderPhase::POST_STACK
        );
        assert!(
            RenderPhase::POST_STACK
                .iter()
                .all(|p| p.resolution() == PhaseResolution::Native)
        );
        assert!(RenderPhase::PostContactShadows.is_implemented());
        assert!(RenderPhase::PostDepthOfField.is_implemented());
        assert!(
            [
                RenderPhase::PostLights,
                RenderPhase::PostBloom,
                RenderPhase::PostFog
            ]
            .iter()
            .all(|p| p.is_implemented())
        );
        assert_eq!(RenderPhase::World2d.resolution(), PhaseResolution::Internal);
        assert_eq!(RenderPhase::Ui.name(), "ui");
    }

    #[test]
    fn ui_target_uses_explicit_or_world_scale() {
        let mut cfg = ViewportConfig::default();
        let auto = UiTarget::compute(&cfg, UVec2::new(3840, 2160), 6);
        assert_eq!((auto.scale, auto.logical_size), (6, UVec2::new(640, 360)));
        cfg.ui_scale = Some(4);
        let fixed = UiTarget::compute(&cfg, UVec2::new(3840, 2161), 3);
        assert_eq!((fixed.scale, fixed.logical_size), (4, UVec2::new(960, 540)));
        let explicit = UiTarget::with_scale(UVec2::new(1930, 1090), 3);
        assert_eq!(
            (explicit.scale, explicit.logical_size),
            (3, UVec2::new(643, 363))
        );
        assert!(RenderPhase::Ui.is_implemented());
    }

    #[test]
    fn lighting_and_grade_is_internal_and_implemented() {
        assert_eq!(
            RenderPhase::LightingAndGrade.resolution(),
            PhaseResolution::Internal
        );
        assert!(RenderPhase::LightingAndGrade.is_implemented());
        assert_eq!(RenderPhase::LightingAndGrade.name(), "lighting_and_grade");
    }

    #[cfg(feature = "mesh3d")]
    #[test]
    fn native_camera_grades_and_transitions_the_combined_image() {
        use engine_mesh::RenderResolution3d;

        let native = RenderResolution3d::Native {
            scale_factor: 0.5,
            msaa_samples: 4,
        };
        for phase in RenderPhase::ORDERED {
            let pixel = RenderResolution3d::PixelArtSceneTarget;
            assert_eq!(phase.resolution_for_camera(pixel), phase.resolution());
            let expected = match phase {
                RenderPhase::World2d => PhaseResolution::Internal,
                RenderPhase::Ui => PhaseResolution::Ui,
                _ => PhaseResolution::Native,
            };
            assert_eq!(phase.resolution_for_camera(native), expected, "{phase:?}");
        }
    }

    #[cfg(feature = "mesh3d")]
    #[test]
    fn opaque_3d_is_implemented_under_mesh3d() {
        assert!(RenderPhase::Opaque3d.is_implemented());
        assert_eq!(
            RenderPhase::Opaque3d.resolution(),
            PhaseResolution::Internal
        );
    }
}
