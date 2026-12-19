//! Transcribed in source order from engine_render/tests/gpu_3d_m6.rs,
//! build_m6_golden_courtyard and configure_m6_panel (index 4).
use super::{Fixture, Item, Light, linear};
use engine_mesh::{box_mesh, cylinder, plane, srgb_channel_to_linear, torus, uv_sphere};
use glam::{Quat, Vec2, Vec3};

fn carved_stone() -> Result<Vec<u8>, String> {
    let mut bytes = Vec::with_capacity(32 * 32 * 4);
    let phase = |v: u8| f32::from(v) / 32.0 * std::f32::consts::TAU * 4.0;
    for y in 0..32 {
        for x in 0..32 {
            let normal = Vec3::new(phase(x).sin() * 0.34, phase(y).cos() * 0.28, 1.0).normalize();
            for c in normal.to_array() {
                let encoded = ((c * 0.5 + 0.5) * 255.0).round();
                if !(0.0..=255.0).contains(&encoded) {
                    return Err("invalid carved stone normal channel".into());
                }
                // The rounded integer is finite and within the checked u8 range.
                bytes.push(encoded as u8);
            }
            bytes.push(255);
        }
    }
    Ok(bytes)
}

pub(super) fn populate(f: &mut Fixture) -> Result<(), String> {
    let original = matches!(f.name.as_str(), "fog" | "clear");
    let lit = f.name == "lit";
    f.meshes = vec![
        plane(Vec2::new(8.5, 6.2)),
        plane(Vec2::new(28.0, 22.0)),
        box_mesh(Vec3::new(0.86, 0.42, 0.86)),
        uv_sphere(0.46, 22, 14),
        cylinder(0.22, 1.85, 16),
        torus(0.76, 0.13, 22, 12),
        box_mesh(Vec3::new(0.20, 1.05, 0.56)),
        box_mesh(Vec3::new(1.45, 3.60, 1.15)),
        uv_sphere(0.13, 12, 8),
        box_mesh(Vec3::new(0.52, 0.88, 0.10)),
    ];
    let slate = linear([64, 72, 86]);
    f.items.push(Item {
        roughness: 0.78,
        normal_strength: 0.70,
        ..Item::new(0, [0.0, 0.0, 0.2], linear([148, 142, 134]))
    });
    f.items.push(Item {
        roughness: 0.72,
        ..Item::new(1, [0.0, -0.85, -11.5], slate)
    });

    let stone = |mesh, translation, stylized| Item {
        roughness: if stylized { 0.55 } else { 0.52 },
        normal_strength: 0.85,
        bands: if stylized { 4 } else { 0 },
        wrap: if stylized { 0.24 } else { 0.0 },
        rim_strength: if stylized { 0.22 } else { 0.0 },
        cast_shadow: true,
        ..Item::new(mesh, translation, linear([204, 192, 174]))
    };
    for x in [-1.35, 1.35] {
        f.items.push(Item {
            rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2).to_array(),
            scale: [0.74; 3],
            ..stone(5, [x, 1.40, -1.35], x > 0.0)
        });
    }
    f.items.push(Item {
        roughness: 0.20,
        opacity: 0.42,
        ..Item::new(
            9,
            [0.0, 1.48, -1.25],
            [0.92, 0.54, 0.22].map(srgb_channel_to_linear),
        )
    });
    for x in [-1.75, 1.75] {
        let right = x > 0.0;
        f.items.push(stone(2, [x, 0.21, 0.35], right));
        f.items.push(Item {
            cast_shadow: true,
            metallic: if right { 0.0 } else { 0.82 },
            roughness: if right { 0.55 } else { 0.24 },
            bands: if right { 3 } else { 0 },
            wrap: if right { 0.28 } else { 0.0 },
            rim_strength: if right { 0.30 } else { 0.0 },
            ..Item::new(
                3,
                [x, 0.92, 0.35],
                linear(if right {
                    [96, 178, 218]
                } else {
                    [216, 172, 92]
                }),
            )
        });
        f.items.push(stone(4, [x * 1.42, 0.925, -0.95], right));
        f.items.push(Item {
            rotation: Quat::from_rotation_y(if right { -0.35 } else { 0.35 }).to_array(),
            scale: [if right { -1.0 } else { 1.0 }, 1.0, 1.0],
            ..stone(6, [x * 0.58, 0.52, 0.95], right)
        });
    }
    for pos in [
        [-3.35, 0.85, -11.2],
        [3.35, 0.85, -11.2],
        [-1.35, 1.15, -15.6],
        [1.35, 1.15, -15.6],
    ] {
        let right = pos[0] > 0.0;
        f.items.push(Item {
            roughness: if right { 0.55 } else { 0.72 },
            bands: if right { 3 } else { 0 },
            wrap: if right { 0.22 } else { 0.0 },
            rim_strength: if right { 0.18 } else { 0.0 },
            ..Item::new(7, pos, slate)
        });
    }

    for (pos, radius, intensity) in [
        ([-2.35, 0.48, 1.55], 1.95, 1.60),
        ([2.35, 0.48, 1.55], 1.95, 1.60),
        ([-1.45, 0.45, -1.45], 1.80, 1.35),
        ([1.45, 0.45, -1.45], 1.80, 1.35),
    ] {
        f.items.push(Item {
            unlit: true,
            roughness: 0.65,
            emissive: [1.0, 0.72, 0.28].map(|v| srgb_channel_to_linear(v) * 5.5),
            ..Item::new(8, pos, linear([255, 224, 152]))
        });
        if original || lit {
            f.lights
                .push(Light::point(pos, [255, 180, 86], radius, intensity));
        }
    }
    if original {
        f.sun_dir = Vec3::new(0.52, 0.64, -0.56).normalize().to_array();
        f.sun_color = [1.0, 0.93, 0.82];
        f.sun_intensity = 1.32;
        f.normal_map = carved_stone()?;
        f.lights.push(Light {
            spot: true,
            ..Light::point([0.0, 2.05, 0.25], [255, 218, 138], 2.90, 1.45)
        });
    } else {
        // Both opaque controls use the same topology and retain all base colours.
        for item in &mut f.items {
            *item = Item {
                unlit: !lit,
                rotation: item.rotation,
                scale: item.scale,
                ..Item::new(item.mesh, item.translation, item.color)
            };
        }
        if lit {
            f.sun_dir = Vec3::new(0.55, 0.68, -0.48).normalize().to_array();
            f.sun_color = [1.0, 0.94, 0.84];
            f.sun_intensity = 1.30;
        }
    }
    Ok(())
}
