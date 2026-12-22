//! These fixtures cover the same complete v1 byte streams on native and Wasm.

use engine_core::{Color, world_space::PixelsPerMeter};
use engine_mesh::{
    AuthoredRenderResources3d, DirectionalShadowConfig3d, SkyDomeSettings3d, SkyMode3d,
};
use std::fmt::Write;

#[test]
fn version_one_values_include_inactive_effects_and_bar_alpha() {
    let settings = AuthoredRenderResources3d::v1(SkyMode3d::ProceduralAtmosphere);
    assert_eq!(settings.version(), 1);
    assert!(settings.shadows().enabled);
    assert_eq!(
        settings.shadows().config,
        DirectionalShadowConfig3d::default()
    );
    assert_eq!(settings.sky_dome(), Some(SkyDomeSettings3d::default()));
    let sky = settings.sky_light();
    assert_eq!(sky.sky, [0.18, 0.20, 0.24]);
    assert_eq!(sky.ground, [0.06, 0.05, 0.04]);
    assert_eq!(sky.intensity, 1.0);
    assert_eq!(settings.lamp_scale(), 1.0);
    let lighting = settings.lighting();
    assert_eq!(lighting.max_gain, 4.0);
    assert_eq!(lighting.wrap, 0.5);
    assert_eq!(lighting.sun_bands, 3);
    assert_eq!(lighting.exposure, 1.0);
    assert!(!settings.has_light_reference());
    assert_eq!(settings.pixels_per_meter(), PixelsPerMeter::default());
    assert_eq!(settings.meters_per_pixel(), 1.0 / 32.0);
    assert_eq!(settings.viewport_clear(), [0.0, 0.0, 0.0, 1.0]);
    assert!(!settings.has_height_fog());
    assert_eq!(settings.clock_phase(), 0.0);
}

#[test]
fn canonical_v1_bytes_and_sha256_for_both_dome_states() {
    // Pinned independently of the runtime encoder. A change to any effective
    // default needs version review even when its Rust type stays the same.
    let prefix_and_shadows = concat!(
        "706174696e612e72656e64657233642f3100",
        "0102000000000400000000e0416666263f0000204200008040",
        "9a99593f8fc2753c020000000000e03f01"
    );
    let dome = "01016666263fcdcc0c3f67d57f3f40a47f3fcdcc4c409a99593f6666263f0000803f";
    let other_fields = concat!(
        "ec51383ecdcc4c3e8fc2753e8fc2753dcdcc4c3d0ad7233d0000803f",
        "0000803f000080400000003f030000000000803f00",
        "0000003d0000000000000000000000000000803f0000000000"
    );
    let no_dome = "fc983d4233d1799f2da9cdf5a113c3397c0c8a2de5b0bd0b18d5c25dc1dc7fc1";
    for (mode, middle, expected) in [
        (
            SkyMode3d::ProceduralAtmosphere,
            dome,
            "f2421659286b98aa045bbe6e99bb8ccd52893050d7155ccd63a78987f36e6f24",
        ),
        (
            SkyMode3d::SolidColor(Color::rgb(0.31, 0.5, 0.7)),
            "00",
            no_dome,
        ),
        (SkyMode3d::Transparent, "00", no_dome),
    ] {
        let settings = AuthoredRenderResources3d::v1(mode);
        let mut actual = String::new();
        for byte in settings.canonical_bytes() {
            write!(actual, "{byte:02x}").unwrap();
        }
        assert_eq!(
            actual,
            format!("{prefix_and_shadows}{middle}{other_fields}")
        );
        assert_eq!(settings.sha256(), expected);
    }
}
