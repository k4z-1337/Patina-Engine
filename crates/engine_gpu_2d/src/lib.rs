//! Standalone lean 2D sprite & dynamic lighting renderer built purely on [`engine_gpu`].
//!
//! Notice that `engine_gpu_2d` has **zero direct dependency on `wgpu`**: every buffer,
//! texture, shader, pipeline, resource table, buffer ring, and render feature flows
//! through `engine_gpu`'s stable boundary.

#![forbid(unsafe_code)]
#![warn(
    missing_docs,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

pub mod anim;
pub mod aseprite;
pub mod atlas;
pub mod autotile_terrain2d;
pub mod bloom_post2d;
pub mod camera;
pub mod capture2d;
pub mod composite;
pub mod destruction2d;
pub mod destruction_fx2d;
pub mod diagnostics_hud2d;
pub mod distortion;
pub(crate) mod encode_copies;
pub mod light_proxy2d;
pub mod lighting;
pub mod lighting_25d;
pub mod lit_pass2d;
pub mod look2d;
pub mod look_passes2d;
pub mod material2d;
pub mod mesh2d;
pub mod oblique;
pub mod particles;
pub mod post_lights_resolve2d;
pub mod postfx;
pub mod proxy_occlusion2d;
pub mod psd;
pub mod renderer;
pub mod rig;
pub mod sdf_font;
pub mod shadow2d;
pub mod shapes;
pub mod skinned_mesh;
pub mod sort_key;
pub mod spline;
pub mod surface_cache2d;
pub mod text;
pub mod tilemap;
pub mod transition2d;
pub mod ttf_msdf;
pub mod ui;
pub mod ui_pass;
pub mod visibility2d;
pub mod water;
pub mod weather2d;
pub mod world_space;

pub use anim::{
    ClipFrame2d, FrameRect2d, LoopMode2d, MAX_SPRITE_GRID_DIM_2D, SpriteAnimator2d, SpriteClip2d,
    SpriteSheet2d,
};
pub use aseprite::{
    AseBlendMode, AseCel2d, AseColorDepth, AseError, AseFrame2d, AseLayer2d, AseSlice2d, AseTag2d,
    AseTagDirection, AsepriteDoc2d, MAX_ASE_BYTES, MAX_ASE_DIM, MAX_ASE_FRAMES, MAX_ASE_LAYERS,
    MAX_ASE_TOTAL_CEL_BYTES, MAX_ASE_UNCOMPRESSED_CEL_BYTES, encode_aseprite, parse_aseprite,
};
pub use atlas::{
    AtlasError, AtlasPackConfig2d, AtlasSpriteInput, MAX_ATLAS_DIM, MAX_ATLAS_ENTRIES,
    MAX_SIDE_WEBGL2, PackedAtlas2d, exceeds_webgl2_texture_side, pack_sprite_atlas,
    pack_sprite_atlas_webgl2_first, slice_rgba8_grid,
};
pub use autotile_terrain2d::{
    AutotileLayer2d, TerrainCell2d, TerrainChanges2d, TerrainDef2d, TerrainEntry2d,
    TerrainGround2d, TerrainLayout2d, TerrainSet2d, TerrainVariant2d, affected_terrain_cells_2d,
    apply_terrain_changes_to_chunk_2d, terrain_variant_hash_2d,
};
pub use bloom_post2d::{
    BloomGlowPrepared2d, BloomSettings2d, BloomUniform2d, GroundFocus2d, MAX_BLOOM_CPU_DIM_2D,
    MAX_BLOOM_DENSITY_2D, MAX_BLOOM_LEVELS_2D, MAX_POST_CONTACTS_2D, PostContact2d,
    PostContactWorld2d, PostEffects2d, PostScreenEffects2dPass, SCREEN_EFFECTS_2D_WGSL,
    ScreenEffectUniform2d, WORLD_BLOOM_BRIGHT_2D_WGSL, WORLD_BLOOM_KAWASE_2D_WGSL,
    WORLD_BLOOM_RESOLVE_2D_WGSL, WorldBloom2dPass, bloom_anchor_2d, bloom_anchor_i64_2d,
    bloom_blur_cpu_2d, bloom_bright_cpu_2d, bloom_level_sizes_2d, bloom_resolve_cpu_2d,
    bloom_sample_cpu_2d, post_contact_shadows_cpu_2d, post_ground_focus_dof_cpu_2d,
};
pub use camera::{
    BoundsConfig, BoundsExtents, BoundsTransition, Camera2d, Camera2dRig, Camera2dUniform,
    CameraCommand, CameraMotionPrefs, CameraPose, CameraRig, CameraRigConfig, CameraTarget,
    CameraTrace, EaseCurve, Engage, FocusMode, FollowConfig, FollowMode, KickEvent, KickPreset,
    LookaheadConfig, MAX_KICK_LEN, MAX_PENDING_COMMANDS, MAX_SHAKE_SOURCES, MAX_SHOTS,
    MAX_STARTS_PER_S_CAP, MIN_KICK_HOLD_TICKS, MIN_RUMBLE_STEP_TICKS, MovingQuantize,
    ParallaxLayer2d, QuantizeConfig, RecordedRig, ReplayEvent, ReplayHeader, ReplayLog,
    ResolvedCamera2d, RigInput, RigInputRecord, RigSnapshot, RigStats, RumbleEvent, RumblePreset,
    SUBPIXEL_GRID, ShakeConfig, ShakeLevel, Shot, ShotFocus, ShotHold, ShotId, ShotMove,
    ShotReduced, StampedCommand, StopPolicy, TraceRecord, ViewCrop, ViewInfo, ZoomConfig, ZoomMode,
    ZoomRequest, ZoomResolution, ZoomScales, ZoomStop, allowed_zoom_scales, camera_pose_digest_u64,
    camera_trace_digest_u64, engine_camera, mul_mat4_vec4_2d, replay_camera_rig, resolve_zoom,
    zoom_step_count, zoomed_scale,
};
pub use capture2d::{
    CaptureMode2d, HAssumptionSource2d, PinSpace2d, ResolvedPin2d, project_world_aabb_to_window_2d,
    project_world_xyh_to_window_2d, unproject_window_pin_2d, unproject_window_pin_oblique_2d,
};
pub use composite::{
    COMPOSITE_UPSCALE_2D_WGSL, CompositeUniform2d, CompositeUpscaler2d, ScalingMode2d,
    ViewportConfig2d, ViewportLayout2d, ZoomFrame2d, camera_view_info_2d,
    camera_view_info_for_mode_2d, composite_clear_color_2d, composite_sharp_bilinear_sample_2d,
    composite_source_texel_2d, composite_upscale_cpu_2d, intersect_scissor_2d, sub_pixel_shift_2d,
    zoomed_layout_2d,
};
pub use destruction_fx2d::{
    COSMETIC_FX_2D_TICK_SECONDS, CosmeticFxBudget2d, CosmeticFxPool2d, DamageKind2d,
    EXPECTED_COSMETIC_FX_GOLDEN_DIGEST_2D, FX_JOURNAL_FORMAT_VERSION_2D, FX_JOURNAL_MAGIC_2D,
    FxEventContext2d, FxIngestReport2d, FxJournalEvent2d, FxJournalWireError2d, MAX_FX_CUES_2D,
    MAX_FX_JOURNAL_EVENTS_2D, MAX_FX_JOURNAL_ISLAND_PIECES_2D, MAX_FX_SHARDS_2D, MaterialPreset2d,
    cosmetic_fx_golden_digest_2d, decode_fx_journal_pdj1, encode_fx_journal_pdj1,
};
pub use destruction2d::{
    Art, ArtError2d, ArtFallbackReason2d, ArtQuad, ArtQuadPickHit2d, BlastPush2d, CollapsePhase2d,
    DEFAULT_ANALYSIS_UNITS_PER_TICK_2D, DEFAULT_BLAST_PUSH_2D, DestructionArtCache2d,
    DestructionBatch2d, DestructionPrepareReport2d, DestructionPreset2d,
    DestructionPresetBudgets2d, DrawBody2d, DrawBodyPickHit2d, DrawBox2d, MAX_ART_SIDE,
    MAX_BLAST_SPEED_MPS_2D, MULTIPLAYER_SAFE_BODIES_2D, PieceKey, PieceSelection2dSettings,
    PieceState2d, SAG_DRAW_M, WEAK_DEVICE_ANALYSIS_UNITS_PER_TICK_2D, art_quads_for_bodies, crop,
    emit_art_quad_selection_gizmos_2d, emit_draw_body_selection_gizmos_2d,
    generate_brick_wall_210_fixture, generate_dollhouse_27_fixture, pick_art_quads_2d,
    pick_draw_bodies_2d, pick_top_art_quad_2d, pick_top_draw_body_2d, rasterize, stress_tint,
};
pub use diagnostics_hud2d::{
    DIAGNOSTICS_HUD_2D_WGSL, DiagnosticsHudOverlay2d, DiagnosticsHudUniform2d,
};
pub use distortion::{
    DISTORTION_2D_WGSL, Distortion2d, DistortionShape2d, GpuDistortion2d, MAX_DISTORTIONS_2D,
};
pub use light_proxy2d::{
    AoSettings2d, CAMERA_RAY_DIR_2D, CARD_NORMAL_2D, DEFAULT_PROXY_ALPHA_CUTOFF_2D,
    DirectionalRigLight2d, ExitGroup2d, GableAxis2d, LUMA709_2D, LightProxy2d, LightingSettings2d,
    LightingTier2d, MAX_PROXY_PARTS_2D, PaintedLightingRig2d, PartInterval2d, PartShape2d,
    PointLampRig2d, ProxyError2d, ProxyPart2d, ProxyReconstruction2d, ReceiverMask2d,
    ReferenceFromRatio2d, ReferenceRig2d, SHADOW_BIAS_PX_DEFAULT_2D, ShadeIn2d, ShadeOut2d,
    SkyRig2d, SrgbTables2d, UP_NORMAL_2D, band_2d, dot3_2d, e_ref_2d, exit_height_2d,
    exposure_from_ratio_2d, ground_ratio_2d, light_band_2d, luma709_2d, normalise_intensity_2d,
    normalise_terms_2d, np_clip_2d, np_max_2d, np_min_2d, part_aabb_2d, part_cover_2d,
    part_interval_2d, raycast_camera_proxy_2d, reconstruct_proxy_2d, reference_from_ratio_2d,
    shade_painted_art_2d, sky_term_2d, srgb_decode_2d, srgb_decode_f64_2d, srgb_encode_2d,
    srgb_tables_2d, sum3_2d, unit_tint_2d, wrap_2d,
};
pub use lighting::{
    DynamicLighting2dFeature, GpuLight2d, GpuLighting2dBlock, Lighting2dSettings, MAX_LIGHTS_2D,
    MAX_NORMAL_MAP_DIM_2D, MAX_SHADOW_SEGMENTS_2D, PointLight2d, ShadowSegment2d,
    generate_beveled_tile_normal_map_2d, generate_hemisphere_normal_map_2d, pack_raw_lights,
    pack_raw_lights_with_normal_height, preprocess_lights_cpu, segment_occludes_ray_2d,
    segment_penumbra_occlusion_2d, spot_cone_attenuation_2d,
};
pub use lighting_25d::{
    ContactGeometry2d, ContactMaskCpu2d, ContactSpec2d, CpuCaster2d, CpuEmissive2d, EmissiveRect2d,
    ExitSets2d, IRect2d, LightAnchor2d, LightGlow2d, LightGroup2d, LightHeight2d, LitFrameCpu2d,
    LitMode2d, LitSurface2d, LitTexel2d, MAX_OCCLUSION_MAP_CELLS_2D, MapBuild2d, MapSample2d,
    N_CHORD_2D, OcclusionMapCpu2d, ReceiverMaskCpu2d, ReceiverMode2d, ShadeMargins2d,
    SpotLampRig2d, SpriteAlpha2d, SpriteEmissive2d, SpriteReceiver2d, TIE_EPS_BAND_2D,
    TIE_EPS_GEOM_PX_2D, TexelMargins2d, ZMAX_STEPS_PER_PX_2D, bake_lit_sprite_rgba8_2d,
    band_margin_2d, carve_ok_2d, contact_from_bbox_2d, contact_from_footprint_2d, encode_margin_2d,
    footprint_parts_2d, footprint_x_2d, ground_zmax_2d, is_unit_normal_2d, light_band_margin_2d,
    light_ground_cpu_2d, light_sprite_cpu_2d, occlusion_map_rect_2d, part_cover_raw_2d,
    part_cutoff_2d, part_shadow_bbox_2d, proxy_mask_cpu_2d, quantise_zmax_2d,
    reconstruction_tie_2d, round_margin_2d, shade_painted_art_with_margins_2d, touches_ground_2d,
};
pub use lit_pass2d::{
    ExtractedLighting2d, ExtractedLitPointLight2d, ExtractedSpotLight2d, LIT_OBLIQUE_MESH_2D_WGSL,
    LIT_WORLD_PALETTE_2D_WGSL, LIT_WORLD_RGBA_2D_WGSL, LightReference2d, Lit2dPass, LitFrame2d,
    LitMaterialInstance2d, LitPassStats2d, LitQuadInstance2d, LitSpriteInput2d,
    LitSpriteMaskInput2d, LitViewUniform2d, MAX_LIT_INSTANCES_2D, MAX_LIT_MATERIAL_WORDS_2D,
    ObliqueSharedDepthContext2d, ObliqueSharedDepthEncodeFn2d, ObliqueSharedDepthStage2d,
    RigUniform2d, SkyLight2d,
};
pub use look_passes2d::{
    ActiveLook2d, LightSettings2d, LightingFrameStats2d, LookFrame2d, LookFrameMaterials2d,
    LookFramePhases2d, LookFrameStats2d, LookPasses2d, LookSettings2d, Opaque3dEncodeContext2d,
    Opaque3dEncodeFn2d, Opaque3dRoute2d, OverlayPass2d, PhaseResolution2d, PostLightWorld2d,
    RegisteredPostMaterial2d, RenderPhase2d, SCENE_SLOTS_2D, SceneCache2d, SceneCacheStats2d,
    SceneTarget2d, WindSettings2d,
};
pub use look2d::{
    FLASH_MIN_ONSET_INTERVAL_NS_2D, FOG_VIGNETTE_2D_WGSL, FlashLimiter2d, FogCpuInput2d,
    FogSettings2d, FogState2d, FogVignetteUniform2d, GRADE_2D_WGSL, GRADE_LUT_DEFAULT_SIZE_2D,
    GRADE_LUT_MAX_SIZE_2D, GRADE_LUT_MIN_SIZE_2D, Grade2dPass, GradeFrame2d, GradeLut2d,
    GradeLutHandle2d, GradePassStats2d, GradeSettings2d, GradeUniform2d, LookQuality2d,
    MAX_FOG_NOISE_DIM_2D, SCREEN_TRANSITION_2D_WGSL, ScreenTransition2d, TransitionDirection2d,
    TransitionKind2d, VignetteSettings2d, fog_density_cpu_2d, fog_noise_value_2d,
    fog_vignette_apply_cpu_2d, grade_apply_buffer_cpu_2d, grade_apply_buffer_with_bypass_cpu_2d,
    grade_apply_cpu_2d, grade_apply_with_bypass_cpu_2d, grade_lut_lookup_2d, grade_lut_node_2d,
    meadow_day_rgb_2d, screen_transition_cpu_2d, vignette_alpha_2d, vignette_width_for_zoom_2d,
};
pub use material2d::{
    Blend as MaterialBlend2d, HookSource as MaterialHookSource2d, MaterialDef,
    MaterialEffectUniform2d, MaterialImage2d, MaterialInstance2d, MaterialLibrary2d,
    Parameter as MaterialParameter2d, PostMaterialView2d, Stage as MaterialStage2d,
    SurfaceShadeRequest2d, TextureDef as MaterialTextureDef2d, TileSurfaceFilter,
    UniformDef as MaterialUniformDef2d, logical_path as material_logical_path,
    shade_surface_frame_cpu_2d,
};
pub use mesh2d::{
    LightningArc2d, MAX_MESH_INDICES_2D, MAX_MESH_VERTICES_2D, MESH_2D_WGSL, Mesh2d, RibbonTrail2d,
    Vertex2d,
};
pub use oblique::{
    GpuObliqueVertex2d, MAX_OBLIQUE_PROXIES_2D, MAX_OBLIQUE_VERTICES_2D, OBLIQUE_MESH_2D_WGSL,
    OBLIQUE_SPRITE_2D_WGSL, ObliqueGeometry2d, ObliqueGeometryError2d, ObliqueMesh2d,
    ObliqueMeshInput2d, ObliqueSprite2d, ObliqueVertex2d, rasterize_oblique_scene_cpu_2d,
};
pub use particles::{
    GpuParticleBatch2d, GpuParticleInput2d, GpuParticleInstance2d, MAX_GPU_PARTICLE_INSTANCES_2D,
    MAX_PARTICLES_2D, PARTICLES_2D_WGSL, Particle2d, Particle2dPass, ParticleBlend2d,
    ParticleEmitterConfig2d, ParticleFrame2d, ParticlePassStats2d, ParticlePool2d,
    ParticleViewUniform2d,
};
pub use post_lights_resolve2d::{
    ExtractedPostLight2d, FOG_FLAT_2D, FOG_NOISE_2D, FOG_OFF_2D, LightInstance2d,
    MAX_POST_LIGHTS_2D, POST_LIGHTS_2D_WGSL, POST_RESOLVE_2D_WGSL, PostLights2dPass,
    PostResolve2dPass, PostResolveUniform2d, PostViewUniform2d, build_post_light_instances_2d,
    post_is_visible_2d, post_light_band_2d, post_lights_cpu_2d, post_logical_px_from_edge_2d,
    post_pixel_to_texel_2d, post_resolve_cpu_2d, post_resolve_cpu_with_zoom_2d,
    post_scene_texel_2d, post_texel_to_pixel_2d, post_texel_to_world_2d, post_visible_rect_2d,
    post_world_to_texel_2d,
};
pub use postfx::{
    COLOR_LUT_DIM_2D, COLOR_LUT_STRIP_BYTES_2D, COLOR_LUT_STRIP_HEIGHT_2D,
    COLOR_LUT_STRIP_WIDTH_2D, ColorLut2d, ColorLutError2d, ColorLutPreset2d, GpuBloom2dUniform,
    GpuPostFx2dUniform, MAX_CUBE_LUT_BYTES_2D, MAX_CUBE_LUT_DIM_2D, POSTFX_2D_BLUR_WGSL,
    POSTFX_2D_COMPOSITE_WGSL, POSTFX_2D_EXTRACT_WGSL, PostFx2dSettings,
};
pub use proxy_occlusion2d::{
    CasterGroupKey2d, ExtractedDirectionalLight2d, GpuOcclusionMapEntry2d,
    MAX_PROXY_CONTACT_QUADS_2D, MAX_PROXY_INSTANCES_2D, OBLIQUE_MESH_CASTER_GROUP_2D,
    OBLIQUE_MESH_SHADOW_CASTER_2D_WGSL, OcclusionFrame2d, OcclusionMap2dPass, OcclusionPassStats2d,
    PROXY_OCCLUSION_PALETTE_2D_WGSL, PROXY_OCCLUSION_RGBA_2D_WGSL, ProxyCasterInput2d,
    ProxyContactInstance2d, ProxyInstance2d, ProxyMask2dPass, ProxyMaskFrame2d, ProxyMaskStats2d,
    ProxySpriteSource2d, ProxyViewUniform2d, ShadowDirections2d, ShadowLights2d,
    assign_dense_caster_groups_2d, fit_occlusion_map_2d, implicit_proxy_parts_2d,
    select_shadow_lights_2d, unpack_occlusion_texel_rgba8_2d,
};
pub use psd::{
    MAX_PSD_BYTES, MAX_PSD_DIM, MAX_PSD_LAYERS, MAX_PSD_TOTAL_PIXELS, PsdBlendMode, PsdCompression,
    PsdDocument2d, PsdError, PsdLayer2d, UploadedPsdLayer2d, emit_psd_layer_sprites, encode_psd,
    parse_psd,
};
pub use renderer::{
    FrameStats2d, INDEXED_SPRITE_2D_WGSL, IndexTextureHandle2d, IndexedSprite2d,
    IndexedSpriteMask2d, MAX_MASK_CHANNEL, MaskInteraction, PaletteTextureHandle2d, Renderer2d,
    Renderer2dConfig, SPRITE_TABLE_SLOTS, Sprite2d, SpriteFx2d, SpriteMask, SpriteMask2d,
    SpriteMaskInteraction, SwayClock2d, apply_sway_shear_2d, rasterize_indexed_sprites_2d,
    rasterize_masked_sprites_2d, strip_sway_shear_2d, sway_offset_2d, sway_row_shift_texels_2d,
};
pub use rig::{
    Bone2d, BoneChannel2d, BoneTransform2d, BoneWorld2d, FabrikIk2d, FabrikIkResult2d, Rig2d,
    RigBlender2d, RigClip2d, SpriteAttachment2d, SpriteSwapOverride2d, SpriteSwapTable2d,
    TwoBoneIk2d, TwoBoneIkResult2d, lerp_angle_rad, solve_fabrik_ik_2d, solve_two_bone_ik_2d,
};
pub use sdf_font::{
    GpuSdfGlyph2d, MAX_SDF_GLYPHS_2D, MAX_SDF_MASK_DIM_2D, SDF_FONT_ATLAS_COLS,
    SDF_FONT_ATLAS_ROWS, SDF_FONT_CELL_DIM, SDF_TEXT_2D_WGSL, SdfFont2d, SdfFontHandle2d,
    SdfGlyphQuad2d, SdfTextStyle2d, bake_builtin_sdf_font_atlas, bake_sdf_from_alpha_mask,
    pack_gpu_sdf_glyph, pack_gpu_sdf_glyph_rel,
};
pub use shadow2d::{
    CasterShadow2d, InPassShadowResolve2d, IndexedShadowCaster2d, MAX_CONTACT_ELLIPSE_DIM_2D,
    MAX_SHADOW_DENSITY_2D, MAX_SHADOW_QUADS_2D, MAX_SHADOW_ZOOM_2D, OpaqueBounds2d,
    SHADOW_CONTACT_2D_WGSL, SHADOW_CONTACT_STANDALONE_2D_WGSL, SHADOW_MASK_BINDING_ARRAY_2D_WGSL,
    SHADOW_MASK_BOUNDED_2D_WGSL, SHADOW_MASK_INDEXED_2D_WGSL,
    SHADOW_MASK_STANDALONE_PALETTE_2D_WGSL, SHADOW_MASK_STANDALONE_RGBA_2D_WGSL,
    SHADOW_RESOLVE_2D_WGSL, Shadow2dPass, ShadowCaster2d, ShadowCasterInput2d, ShadowFrame2d,
    ShadowPassStats2d, ShadowQuad2d, ShadowResolveFrame2d, ShadowSettings2d, ShadowSource2d,
    ShadowStandaloneUniform2d, SpriteShadowCaster2d, build_caster_shadow_2d,
    build_indexed_caster_shadow_2d, opaque_bounds_indexed_2d, opaque_bounds_rgba8_2d,
    pillow_ellipse_rows_2d, shadow_mask_cpu_2d, shadow_mask_standalone_cpu_2d,
    shadow_resolve_cpu_2d,
};
pub use shapes::{
    GpuSdfShape2d, MAX_SDF_SHAPES_2D, PickHit2d, SDF_SHAPE_2D_WGSL, SdfShapeKind2d, ShapePickHit2d,
    VectorShape2d, pack_gpu_sdf_shape, pack_gpu_sdf_shape_rel, pick_shapes_2d, pick_sprites_2d,
    pick_top_shape_2d, pick_top_sprite_2d, sprite_contains_world_point,
};
pub use skinned_mesh::{
    MAX_MESH_CAGE_CELLS_2D, MAX_SKINNED_GRID_SUBDIV_2D, MeshCage2d, SkinnedMesh2d, SkinnedVertex2d,
};
pub use sort_key::{
    Layer2d, RenderLayer2d, SortKey2d, SortingGroup2d, YSort2d, ordered_f32_bits, ordered_f64_bits,
};
pub use spline::{
    Spline2d, SplineRibbonStyle2d, SplineSample2d, SplineTerrainStyle2d,
    emit_spline_ribbon_sprites, emit_spline_terrain_sprites,
};
pub use surface_cache2d::{
    DEFAULT_SURFACE_BUDGET_BYTES_2D, SurfaceBinding2d, SurfaceBudget2d, SurfaceCache2d,
    SurfaceCacheReport2d, SurfaceSpan2d,
};
pub use text::{
    FONT_ADVANCE_X, FONT_ATLAS_COLS, FONT_ATLAS_ROWS, FONT_CELL_H, FONT_CELL_W, FONT_LINE_HEIGHT,
    PixelFont2d, TextAlign2d, TextStyle2d,
};
pub use tilemap::{
    AnimatedTileRule2d, AutoTileMode2d, AutoTileRuleSet2d, BIT_E, BIT_N, BIT_NE, BIT_NW, BIT_S,
    BIT_SE, BIT_SW, BIT_W, BLOB47_CANONICAL_MASKS, MAX_TILE_ANIM_FRAMES_2D,
    MAX_TILEMAP_CHUNK_DIM_2D, TILE_FLIP_X, TILE_FLIP_Y, TILE_ID_MASK, TileAnimation2d,
    TileAnimationSchema2d, TilePaletteCycle2d, TileProjection2d, TilemapChunk2d,
    blob47_index_from_neighbors, canonicalize_blob47_mask, cardinal16_index_from_neighbors,
    generate_blob47_tileset_rgba8, tile_phase_hash_2d, whole_ticks_per_frame_2d,
};
pub use transition2d::{Transition2dPass, TransitionRequest2d};
pub use ttf_msdf::{
    MAX_TTF_ATLAS_DIM, MAX_TTF_BYTES, MAX_TTF_CMAP_ENTRIES, MAX_TTF_COMPOSITE_COMPONENTS,
    MAX_TTF_COMPOSITE_DEPTH, MAX_TTF_CONTOURS, MAX_TTF_GLYPHS, MAX_TTF_KERN_PAIRS, MAX_TTF_POINTS,
    MAX_TTF_TABLES, MsdfBakeConfig2d, MsdfFont2d, MsdfGlyphMetric2d, RichTextSpan2d, TtfContour2d,
    TtfEdge2d, TtfError, TtfFont2d, TtfGlyphInput2d, TtfGlyphOutline2d, TtfKernPairInput2d,
    bake_ttf_msdf_atlas, encode_minimal_ttf, encode_minimal_ttf_with_kerning, parse_ttf,
};
pub use ui::{
    ClipStack2d, IndexedImage2d, IndexedPngError2d, MAX_INDEXED_IMAGE_DIM_2D,
    MAX_INDEXED_PNG_BYTES_2D, MAX_INDEXED_PNG_CHUNKS_2D, MAX_INDEXED_PNG_UNCOMPRESSED_BYTES_2D,
    MAX_NINE_SLICE_QUADS_2D, MAX_PALETTE_COLORS_PER_ROW_2D, MAX_PALETTE_ROWS_2D,
    MAX_UI_FRAME_DIM_2D, NineSlice2d, Palette2d, PaletteStrip2d, SliceMode2d,
    decode_indexed_png_2d, encode_indexed_png_2d, generate_ui_frame_rgba8, intersect_clip_rect_2d,
    tile_runs_2d,
};
pub use ui_pass::{
    ExtractedUi2d, MAX_UI_QUADS_PER_FRAME_2D, UI_CANVAS_QUAD_2D_WGSL, UI_COMPOSITE_2D_WGSL,
    UiCanvasUniform2d, UiCompositeUniform2d, UiLayer2dPass, UiLayerStats2d, UiQuad2d,
    UiQuadInstance2d, UiTarget2d, ui_canvas_rasterize_cpu_2d, ui_composite_cpu_2d,
    ui_source_pixel_2d,
};
pub use visibility2d::{
    FOG_OF_WAR_2D_WGSL, FogOfWar2dPass, FogOfWar2dSettings, FogOfWarGrid2d, GpuFogOfWar2dUniform,
    MAX_FOW_GRID_DIM, MAX_VISIBILITY_INDICES_2D, MAX_VISIBILITY_VERTICES_2D,
    VISIBILITY_MASK_2D_WGSL, VisibilityPolygon2d, VisibilityVertex2d,
    compute_visibility_polygon_2d,
};
pub use water::{GpuWater2d, MAX_WATER_REGIONS_2D, WATER_2D_WGSL, Water2dRegion};
pub use weather2d::{GpuWeather2dUniform, WEATHER_2D_WGSL, Weather2dSettings};
pub use world_space::{
    DEPTH_RANGE_2D, OBLIQUE_HEIGHT_RANGE_2D, PixelsPerMeter2d, XYH_YUP_REFLECTION_MATRIX_2D,
    depth_key_2d, from_plane_2d, from_shadow_screen_angle_2d, ground_under_2d,
    light_azimuth_deg_2d, light_direction_2d, light_direction_yup_2d, light_elevation_deg_2d,
    oblique_point_for_order_2d, quat_xyh_to_yup_2d, quat_yup_to_xyh_2d, shadow_ground_point_2d,
    shadow_offset_per_height_2d, to_plane_2d, xyh_to_yup_2d, xyh_to_yup_meters_2d,
    yup_meters_to_xyh_2d, yup_to_xyh_2d,
};
