//! Renderer-neutral scenes: the same images and sprites are handed to each renderer through its
//! own adapter, so both draw one workload.
//!
//! Every scene is generated from a fixed seed, so two processes (one per renderer) build
//! byte-identical inputs. Positions are whole pixels, sizes equal the source rectangle (no
//! scaling), and tints are white, so the pixels each renderer should produce are well defined.

use serde::Serialize;

/// An RGBA8 image, rows top to bottom.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    /// Width in texels.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
    /// `width * height * 4` bytes.
    pub rgba8: Vec<u8>,
}

/// One sprite: a source rectangle of an image drawn unscaled with its top-left at `pos`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sprite {
    /// Index into [`Scene::images`].
    pub image: u32,
    /// Source rectangle `[x, y, w, h]` in texels.
    pub src: [u32; 4],
    /// Top-left in world pixels (whole numbers).
    pub pos: [i32; 2],
    /// Render layer, as `engine_core::RenderLayer`'s value (`-10` ground, `0` actors).
    pub layer: i16,
    /// Y-sort coordinate within the layer (the sprite's foot).
    pub sort_y: f32,
    /// Stable tie-breaker.
    pub id: u64,
}

/// A point light drawn additively over the frame (the current renderer's `PostLights` look
/// pass; lean's `apply_post_lights_2d`), at full global intensity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Light {
    /// Centre in world pixels (whole numbers).
    pub pos: [i32; 2],
    /// Radius in world pixels.
    pub radius: u32,
    /// Discrete falloff bands.
    pub bands: u32,
    /// Additive colour, 0..=255 per channel (`/ 255` for each renderer).
    pub color: [u8; 3],
}

/// A UI quad, drawn after the world at UI scale 1 in painter's order (the current renderer's
/// UI pass; lean's `UiLayer2dPass`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiQuad {
    /// Index into [`Scene::images`], or `None` for a solid fill.
    pub image: Option<u32>,
    /// Source rectangle `[x, y, w, h]` in texels (ignored for a solid fill).
    pub src: [u32; 4],
    /// Top-left in UI pixels.
    pub pos: [i32; 2],
    /// Destination size in UI pixels (a source of another size is stretched, nearest).
    pub size: [u32; 2],
    /// Straight-alpha sRGB tint, 0..=255 per channel.
    pub tint: [u8; 4],
}

/// A scene: images, sprites and the view they are drawn in.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// Scene name, as given on the command line.
    pub name: String,
    /// Logical width = output width, in pixels (drawn at scale 1).
    pub width: u32,
    /// Logical height = output height, in pixels.
    pub height: u32,
    /// Clear colour.
    pub clear: [u8; 4],
    /// Images.
    pub images: Vec<Image>,
    /// Sprites, in no particular order (each renderer sorts).
    pub sprites: Vec<Sprite>,
    /// Point lights (none in most scenes).
    pub lights: Vec<Light>,
    /// UI quads (none in most scenes).
    pub ui: Vec<UiQuad>,
}

/// What a scene holds, for the report.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct SceneSummary {
    /// Scene name.
    pub name: String,
    /// Output width.
    pub width: u32,
    /// Output height.
    pub height: u32,
    /// Images.
    pub images: u32,
    /// Sprites.
    pub sprites: u64,
    /// Total texels of every sprite (the overdraw the scene asks for).
    pub sprite_texels: u64,
    /// Point lights.
    pub lights: u32,
    /// UI quads.
    pub ui_quads: u32,
}

/// The scenes this harness knows, with what each is for.
pub const SCENES: &[(&str, &str)] = &[
    (
        "sprites-10k",
        "10,000 16x16 sprites from 8 images over 1280x720, y-sorted",
    ),
    (
        "sprites-100k",
        "100,000 16x16 sprites from 8 images over 1280x720, y-sorted",
    ),
    (
        "textures-31",
        "4,096 sprites from 31 images (the lean Renderer2d's usable texture slots)",
    ),
    (
        "textures-256",
        "4,096 sprites from 256 images (beyond the lean Renderer2d's 31 slots)",
    ),
    (
        "tilemap",
        "a 1280x720 map of 16x16 tiles from one 256x256 atlas: a full ground layer and 30% decor",
    ),
    (
        "text-glyphs",
        "pixel text as glyph sprites (both renderers' bitmap-text path): 8x8 glyphs from one 128x48 font atlas, a screen of paragraphs",
    ),
    (
        "lights-64",
        "the tilemap with 64 additive point lights (radius 24 to 120, 4 bands)",
    ),
    (
        "lights-300",
        "the tilemap with 300 additive point lights (beyond lean's 256-light PostLights cap)",
    ),
    (
        "ui-hud",
        "the tilemap under a HUD: 24 translucent panels, 300 icons at 1x and 2x, 4,000 glyphs of text",
    ),
];

/// A small, fixed pseudo-random sequence (xorshift64*), identical on every target.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// Starts from `seed` (zero is replaced, as xorshift needs a non-zero state).
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A value in `0..n` (`n > 0`).
    pub fn below(&mut self, n: u32) -> u32 {
        // The high 32 bits, scaled: no modulo bias worth naming at these sizes.
        let high = u32::try_from(self.next_u64() >> 32).unwrap_or(u32::MAX);
        u32::try_from((u64::from(high) * u64::from(n)) >> 32).unwrap_or(0)
    }
}

/// A 16x16 image with a pattern and colour of its own, and a transparent corner, so blending
/// and each image's texels are both exercised.
fn sprite_image(index: u32) -> Image {
    let size = 16u32;
    let mut rgba8 = Vec::with_capacity(16 * 16 * 4);
    let base = [
        u8::try_from((index * 67 + 40) % 256).unwrap_or(0),
        u8::try_from((index * 131 + 90) % 256).unwrap_or(0),
        u8::try_from((index * 29 + 160) % 256).unwrap_or(0),
    ];
    for y in 0..size {
        for x in 0..size {
            let corner = x + y < 3;
            let stripe = (x / 4 + y / 4 + index).is_multiple_of(2);
            let shade = if stripe { 255 } else { 170 };
            let [r, g, b] = base.map(|c| u8::try_from(u32::from(c) * shade / 255).unwrap_or(0));
            let a = if corner {
                0
            } else if x == 0 || y == 0 {
                128
            } else {
                255
            };
            rgba8.extend_from_slice(&[r, g, b, a]);
        }
    }
    Image {
        width: size,
        height: size,
        rgba8,
    }
}

/// A 256x256 atlas of 16x16 tiles, each its own colour, the decor tiles (rows 8..) with
/// transparent texels.
fn tile_atlas() -> Image {
    let size = 256u32;
    let mut rgba8 = Vec::with_capacity(256 * 256 * 4);
    for y in 0..size {
        for x in 0..size {
            let (tx, ty) = (x / 16, y / 16);
            let (lx, ly) = (x % 16, y % 16);
            let tile = ty * 16 + tx;
            let r = u8::try_from((tile * 37 + lx * 3) % 256).unwrap_or(0);
            let g = u8::try_from((tile * 91 + ly * 5) % 256).unwrap_or(0);
            let b = u8::try_from((tile * 53 + 64) % 256).unwrap_or(0);
            let a = if ty >= 8 && (lx + ly) % 3 == 0 {
                0
            } else {
                255
            };
            rgba8.extend_from_slice(&[r, g, b, a]);
        }
    }
    Image {
        width: size,
        height: size,
        rgba8,
    }
}

/// `count` 16x16 sprites from `images` images, scattered over the view with a fixed seed.
fn scattered(name: &str, count: u32, images: u32, seed: u64) -> Scene {
    let (width, height) = (1280, 720);
    let mut rng = Rng::new(seed);
    let sprites = (0..count)
        .map(|i| {
            let x = i32::try_from(rng.below(width - 8)).unwrap_or(0) - 8;
            let y = i32::try_from(rng.below(height - 8)).unwrap_or(0) - 8;
            Sprite {
                image: rng.below(images),
                src: [0, 0, 16, 16],
                pos: [x, y],
                layer: 0,
                sort_y: f32::from(i16::try_from(y + 16).unwrap_or(i16::MAX)),
                id: u64::from(i) + 1,
            }
        })
        .collect();
    Scene {
        name: name.to_owned(),
        width,
        height,
        clear: [24, 28, 40, 255],
        images: (0..images).map(sprite_image).collect(),
        sprites,
        lights: Vec::new(),
        ui: Vec::new(),
    }
}

/// The tile scene: one ground tile per cell, and decor on 30% of cells, y-sorted by row.
fn tilemap() -> Scene {
    let (width, height) = (1280u32, 720u32);
    let mut rng = Rng::new(0x0071_17E5);
    let mut sprites = Vec::new();
    let mut id = 0u64;
    for row in 0..height / 16 {
        for col in 0..width / 16 {
            let (x, y) = (
                i32::try_from(col * 16).unwrap_or(0),
                i32::try_from(row * 16).unwrap_or(0),
            );
            let ground = rng.below(128);
            id += 1;
            sprites.push(Sprite {
                image: 0,
                src: [(ground % 16) * 16, (ground / 16) * 16, 16, 16],
                pos: [x, y],
                layer: -10,
                sort_y: f32::from(u16::try_from(row).unwrap_or(0)),
                id,
            });
            if rng.below(10) < 3 {
                let decor = 128 + rng.below(128);
                id += 1;
                sprites.push(Sprite {
                    image: 0,
                    src: [(decor % 16) * 16, (decor / 16) * 16, 16, 16],
                    pos: [x, y],
                    layer: 0,
                    sort_y: f32::from(u16::try_from(row * 16 + 16).unwrap_or(0)),
                    id,
                });
            }
        }
    }
    Scene {
        name: "tilemap".to_owned(),
        width,
        height,
        clear: [24, 28, 40, 255],
        images: vec![tile_atlas()],
        sprites,
        lights: Vec::new(),
        ui: Vec::new(),
    }
}

/// A 128x48 atlas of 96 8x8 glyphs (printable ASCII order), each a fixed pseudo-random
/// bitmap: opaque white ink on transparent texels, as a bitmap font's atlas is.
fn font_atlas() -> Image {
    let (width, height) = (128u32, 48u32);
    let mut rgba8 = vec![0u8; 128 * 48 * 4];
    let mut rng = Rng::new(0xF0_47);
    for glyph in 1..96u32 {
        let (gx, gy) = ((glyph % 16) * 8, (glyph / 16) * 8);
        // Ink in the 6x7 cell inside the 8x8 box, as a 5x7 font leaves a gap.
        for y in 0..7 {
            for x in 0..6 {
                if rng.below(100) < 45 {
                    let i = usize::try_from(((gy + y) * width + gx + x) * 4).unwrap_or(0);
                    rgba8[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
    }
    Image {
        width,
        height,
        rgba8,
    }
}

/// Paragraphs of glyphs over 1280x720 in 8x8 cells with a 10 px line height, words of 2 to 9
/// glyphs, spaces drawing nothing (as a text layout emits no quad for them).
fn text_glyphs() -> Scene {
    let (width, height) = (1280u32, 720u32);
    let mut rng = Rng::new(0x7E_47);
    let mut sprites = Vec::new();
    let mut id = 0u64;
    for line in 0..height / 10 {
        // Every eighth line is blank, between paragraphs.
        if line % 8 == 7 {
            continue;
        }
        let mut col = 1u32;
        let end = 158 - rng.below(30);
        while col < end {
            let word = 2 + rng.below(8);
            for _ in 0..word.min(end - col) {
                // An inked glyph: atlas cells 1..96 (cell 0, the space, is blank).
                let glyph = 1 + rng.below(95);
                id += 1;
                sprites.push(Sprite {
                    image: 0,
                    src: [(glyph % 16) * 8, (glyph / 16) * 8, 8, 8],
                    pos: [
                        i32::try_from(col * 8).unwrap_or(0),
                        i32::try_from(line * 10).unwrap_or(0),
                    ],
                    layer: 0,
                    sort_y: f32::from(u16::try_from(line * 10 + 8).unwrap_or(0)),
                    id,
                });
                col += 1;
            }
            col += 1;
        }
    }
    Scene {
        name: "text-glyphs".to_owned(),
        width,
        height,
        clear: [24, 28, 40, 255],
        images: vec![font_atlas()],
        sprites,
        lights: Vec::new(),
        ui: Vec::new(),
    }
}

/// The tilemap under `count` point lights placed from a fixed seed.
fn lit_tilemap(name: &str, count: u32) -> Scene {
    let mut scene = tilemap();
    scene.name = name.to_owned();
    let mut rng = Rng::new(0x11_6475 ^ u64::from(count));
    scene.lights = (0..count)
        .map(|_| Light {
            pos: [
                i32::try_from(rng.below(scene.width)).unwrap_or(0),
                i32::try_from(rng.below(scene.height)).unwrap_or(0),
            ],
            radius: 24 + rng.below(97),
            bands: 4,
            color: [
                u8::try_from(20 + rng.below(60)).unwrap_or(0),
                u8::try_from(20 + rng.below(60)).unwrap_or(0),
                u8::try_from(20 + rng.below(60)).unwrap_or(0),
            ],
        })
        .collect();
    scene
}

/// The tilemap under a HUD of translucent panels, icons from the tile atlas (some stretched 2x)
/// and lines of tinted glyph text from the font atlas.
fn ui_hud() -> Scene {
    let mut scene = tilemap();
    scene.name = "ui-hud".to_owned();
    scene.images.push(font_atlas());
    let (width, height) = (scene.width, scene.height);
    let mut rng = Rng::new(0x0_1D);
    let at = |v: u32| i32::try_from(v).unwrap_or(0);
    for _ in 0..24 {
        let size = [60 + rng.below(300), 24 + rng.below(136)];
        scene.ui.push(UiQuad {
            image: None,
            src: [0; 4],
            pos: [at(rng.below(width - 60)), at(rng.below(height - 24))],
            size,
            tint: [
                u8::try_from(20 + rng.below(40)).unwrap_or(0),
                u8::try_from(20 + rng.below(40)).unwrap_or(0),
                u8::try_from(40 + rng.below(50)).unwrap_or(0),
                u8::try_from(170 + rng.below(60)).unwrap_or(255),
            ],
        });
    }
    for i in 0..300u32 {
        let tile = rng.below(256);
        let scale = 1 + u32::from(i % 3 == 0);
        scene.ui.push(UiQuad {
            image: Some(0),
            src: [(tile % 16) * 16, (tile / 16) * 16, 16, 16],
            pos: [at(rng.below(width - 32)), at(rng.below(height - 32))],
            size: [16 * scale, 16 * scale],
            tint: [255, 255, 255, 255],
        });
    }
    let mut glyphs = 0u32;
    'lines: for line in 0..height / 10 {
        let mut col = 2 + rng.below(40);
        let end = col + 40 + rng.below(60);
        while col < end.min(158) {
            if glyphs == 4000 {
                break 'lines;
            }
            let glyph = 1 + rng.below(95);
            scene.ui.push(UiQuad {
                image: Some(1),
                src: [(glyph % 16) * 8, (glyph / 16) * 8, 8, 8],
                pos: [at(col * 8), at(line * 10 + 1)],
                size: [8, 8],
                tint: [255, 230, 120, 255],
            });
            glyphs += 1;
            col += 1 + u32::from(rng.below(6) == 0);
        }
    }
    scene
}

/// Builds the scene named `name`, or `None` for an unknown name.
#[must_use]
pub fn build(name: &str) -> Option<Scene> {
    Some(match name {
        "sprites-10k" => scattered(name, 10_000, 8, 0x10_000),
        "sprites-100k" => scattered(name, 100_000, 8, 0x100_000),
        "textures-31" => scattered(name, 4096, 31, 0x31),
        "textures-256" => scattered(name, 4096, 256, 0x256),
        "tilemap" => tilemap(),
        "text-glyphs" => text_glyphs(),
        "lights-64" => lit_tilemap(name, 64),
        "lights-300" => lit_tilemap(name, 300),
        "ui-hud" => ui_hud(),
        _ => return None,
    })
}

impl Scene {
    /// Orders the sprites as the current renderer draws them: layer, foot, image, id.
    pub fn presort(&mut self) {
        self.sprites.sort_by(|a, b| {
            (a.layer, a.sort_y, a.image, a.id)
                .partial_cmp(&(b.layer, b.sort_y, b.image, b.id))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    /// What the scene holds.
    #[must_use]
    pub fn summary(&self) -> SceneSummary {
        SceneSummary {
            name: self.name.clone(),
            width: self.width,
            height: self.height,
            images: u32::try_from(self.images.len()).unwrap_or(u32::MAX),
            sprites: u64::try_from(self.sprites.len()).unwrap_or(u64::MAX),
            sprite_texels: self
                .sprites
                .iter()
                .map(|s| u64::from(s.src[2]) * u64::from(s.src[3]))
                .sum(),
            lights: u32::try_from(self.lights.len()).unwrap_or(u32::MAX),
            ui_quads: u32::try_from(self.ui.len()).unwrap_or(u32::MAX),
        }
    }
}
