// build_scenes.py tilefilter web --diamond
// node tools/export_verify/diamond_tiles.mjs <exported web dir> <webgpu|webgl2>
// Read the actual presented canvas. The Aseprite reference is the upstream editor's
// export. The painted layer uses the same two-cell image as the published game.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {openGame} from '../browser_verify/game.mjs';

const [bundle, backend] = process.argv.slice(2);
const {scene, manifest} = JSON.parse(await readFile(resolve(bundle, 'assets/scene.json'), 'utf8'));
assert.equal(scene.properties.game_projection, 'isometric_2_to_1');
assert.equal(scene.tile_size, 32);
const layer = name => scene.tile_layers.find(l => l.name === name);
assert.deepEqual(layer('Decor').px_offset, [7, 5]);
assert.deepEqual(layer('Pebbles').px_offset, [3, -1]);
assert.equal(layer('Pebbles').int_grid_size, 16);
for (const name of ['Ground', 'Decor', 'Pebbles']) assert.equal(layer(name).tileset_rel_path, 'art/tiles.png');
const components = Object.values(scene.entities).map(e => e.components);
const filter = 'engine.tile_surface_filter';
const entity = components.find(c => c[filter]?.target === 'entity');
assert.equal(entity['engine.aseprite_tilemap'].source, 'art/tilemap.aseprite');
assert.deepEqual(entity[filter], {target: 'entity', layer: '', tile_id: 3});
assert.deepEqual(components.find(c => c[filter]?.target === 'painted_map')[filter],
    {target: 'painted_map', layer: 'Decor', tile_id: 1});
const rotated = components.find(c => c['engine.aseprite_tilemap'] &&
    Math.abs(c['engine.transform'].rotation_deg - 90) < .001);
assert.ok(rotated, 'Expected a rotated Aseprite tilemap in the diamond fixture');
assert.deepEqual(rotated['engine.transform'].xy, [224, 196]);
assert.deepEqual(rotated['engine.transform'].scale_xy, [2, 1]);

const files = {'/assets/scene.json': 'application/json'};
for (const path of Object.keys(manifest.files))
    files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';
const {page, browser, read, selected, adapter, errors, logs} =
    await openGame('authored_scene', [320, 180], bundle, backend, undefined, files);

async function reference(path, width) {
    const png = await readFile(path);
    const pixels = await page.evaluate(async b64 => {
        const image = await createImageBitmap(await (await fetch('data:image/png;base64,' + b64)).blob());
        const ctx = new OffscreenCanvas(image.width, image.height).getContext('2d');
        ctx.drawImage(image, 0, 0);
        return Array.from(ctx.getImageData(0, 0, image.width, image.height).data);
    }, png.toString('base64'));
    assert.equal(pixels.length, width * 32 * 4);
    return pixels;
}

// Player feet (80,112) project to (-16,48). Ground begins at (-64,-64),
// clamping camera y to -32+90=58. Screen (176,32) is logical (0,0).
// Invert the projection at pixel centres. All samples are strictly inside a
// texel even for the scaled map, so edge precision cannot hide a UV error.
function samples(tiles, aseprite) {
    const dye = [0.1, 0.6, 0.7];
    const points = [];
    const counts = {ground: 0, decor: 0, neighbor: 0, surround: 0, pebbles: 0,
        plain: [0, 0, 0, 0], dyed: [0, 0, 0, 0], rotated: [0, 0, 0, 0]};
    // A flat or symmetric reference would miss transposed or mirrored UVs.
    for (const column of [0, 32]) {
        const corners = [[3, 3], [27, 3], [3, 27], [27, 27]].map(([x, y]) => {
            const i = 4 * (y * 64 + column + x);
            return tiles.slice(i, i + 3).join(',');
        });
        assert.equal(new Set(corners).size, 4, 'Expected asymmetric art in both tiles');
    }
    function add(x, y, image, i, tint, label) {
        assert.equal(image[i + 3], 255, 'Expected opaque ' + label + ' texel');
        const rgb = image.slice(i, i + 3).map((v, k) => tint ? v * dye[k] : v);
        points.push({x, y, rgb, label});
    }
    function map(x, y, name, u, v) {
        if (u < 0 || u >= 32 || v < 0 || v >= 32) return;
        const tile = Math.floor(v / 16) * 2 + Math.floor(u / 16);
        counts[name][tile]++;
        add(x, y, aseprite, (Math.floor(v) * 32 + Math.floor(u)) * 4,
            name === 'dyed' && tile === 2, name + ' Aseprite tile ' + (tile + 1));
    }
    for (let y = 0; y < 180; y++) for (let x = 0; x < 320; x++) {
        const a = x + 0.5 - 176, b = 2 * (y + 0.5 - 32);
        const mx = b + a, my = b - a;
        // Check all three painted diamonds, the shared edge and surrounding
        // Ground. Moving Decor by even one pixel must change the sample set.
        if (x >= 79 && x < 145 && y >= 71 && y < 108) {
            const decor = mx >= 39 && mx < 103 && my >= 165 && my < 197;
            const blue = decor ? mx < 71 : mx >= 0 && mx < 32 && my >= 160 && my < 192;
            const label = decor ? (blue ? 'decor' : 'neighbor') : (blue ? 'ground' : 'surround');
            const u = ((Math.floor(mx) - (decor ? 7 : 0)) % 32 + 32) % 32;
            const v = (Math.floor(my) - (decor ? 5 : 0)) % 32;
            add(x, y, tiles, (v * 64 + u + (blue ? 32 : 0)) * 4, decor && blue, label);
            counts[label]++;
        }
        // Cell (12,10) on a separate 16px grid, offset (3,-1), uses
        // tile 7, image column 2 of row 1. Its projected top is (194,120.5).
        if (mx >= 195 && mx < 211 && my >= 159 && my < 175) {
            const u = 32 + Math.floor(mx - 195), v = 16 + Math.floor(my - 159);
            add(x, y, tiles, (v * 64 + u) * 4, false, 'Pebbles');
            counts.pebbles++;
        }
        // Two 2x2 maps of 16px cells. Undo R(90 degrees)*S(2,1) on the third.
        map(x, y, 'plain', mx - 122, my - 60);
        map(x, y, 'dyed', mx - 186, my - 60);
        map(x, y, 'rotated', (my - 196) / 2, 224 - mx);
    }
    assert.deepEqual([counts.ground, counts.decor, counts.neighbor], [256, 256, 256]);
    for (const name of ['plain', 'dyed']) assert.deepEqual(counts[name], [64, 64, 64, 64]);
    assert.equal(counts.pebbles, 64);
    assert.deepEqual(counts.rotated, [128, 128, 128, 128]);
    return {points, counts};
}

let why = 'No frame';
try {
    const tiles = await reference(resolve(bundle, 'assets/art/tiles.png'), 64);
    const aseprite = await reference(new URL('../../testdata/aseprite/tilemap.png', import.meta.url), 32);
    const {points, counts} = samples(tiles, aseprite);
    const checked = await read([0, 0, 320, 180], pixels => {
        for (const {x, y, rgb, label} of points) {
            const i = (y * 320 + x) * 4;
            if (rgb.every((v, k) => Math.abs(pixels[i + k] - v) <= 2)) continue;
            why = label + ' at (' + x + ',' + y + ') expected ' + rgb + ', got ' + pixels.slice(i, i + 3);
            return false;
        }
        return points.length;
    }, 'diamond-tiles');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({backend, selected, adapter: await adapter(), checked, counts}));
} catch (error) {
    console.error(why, logs.slice(-15));
    throw error;
} finally {
    await browser.close();
}
