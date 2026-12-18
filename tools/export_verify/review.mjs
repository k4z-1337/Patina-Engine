// Replay two saved WebGPU walks without running the game or changing the PNGs.
// node tools/export_verify/review.mjs <reference dir> <capture dir> <new output dir>
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {browserType} from '../browser_verify/engines.mjs';
import {camera, sampleCenters} from './crossing.mjs';

const width = 320, height = 180;
const labels = ['01-spawn', '01-fireflies', '02-behind-guide', '03-in-front-of-villager',
    '04-approach', '05-stopped', '06-held'];
const title = ['At the creek', 'Fireflies', 'Behind Wren', 'In front of Bram',
    'Approach', 'At the rocks', 'Still holding Right'];
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

// Positive dx means that the camera moved right, so a world point in the
// current image was farther right in the reference. Never wrap across rows.
export function difference(reference, current, dx) {
    assert.equal(reference.length, width * height * 4);
    assert.equal(current.length, reference.length);
    assert.ok(Number.isInteger(dx) && Math.abs(dx) < width, 'Invalid camera displacement');
    const mask = Buffer.alloc(reference.length);
    let changed = 0, compared = 0, peak = 0;
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const i = 4 * (y * width + x);
        if (x + dx < 0 || x + dx >= width) {
            mask.set([112, 126, 139, 255], i);
            continue;
        }
        const j = i + 4 * dx;
        let delta = 0;
        for (let c = 0; c < 3; c++) delta = Math.max(delta, Math.abs(reference[j + c] - current[i + c]));
        compared++;
        peak = Math.max(peak, delta);
        if (delta > 2) changed++;
        mask.set(delta > 2 ? [255, 194, 84, 255] : [24, 39, 51, 255], i);
    }
    return {mask, stats: {compared, changed, peak}};
}

async function walk(page, dir) {
    const file = name => readFile(join(dir, 'crossing-webgpu-' + name));
    const report = JSON.parse(await file('report.json'));
    assert.equal(report.backend, 'webgpu');
    assert.equal(report.selected.backend, 'BrowserWebGpu');
    assert.deepEqual(report.viewport, {width: 960, height: 540});
    assert.deepEqual(report.sequence.map(s => s.label), labels);
    const frames = [];
    for (const step of report.sequence) {
        const png = await file(step.label + '.png');
        const bitmap = await page.evaluateHandle(async encoded => {
            const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,' + encoded)).blob());
            try {
                const {width, height} = bitmap;
                if (width !== 960 || height !== 540) throw Error('Expected a full-size 960×540 capture');
                const ctx = new OffscreenCanvas(width, height).getContext('2d');
                ctx.drawImage(bitmap, 0, 0);
                return ctx.getImageData(0, 0, width, height);
            } finally {
                bitmap.close();
            }
        }, png.toString('base64'));
        let pixels;
        try {
            pixels = Buffer.from(await bitmap.evaluate(sampleCenters, {width, height, scale: 3}));
        } finally {
            await bitmap.dispose();
        }
        const motion = camera(pixels, frames[0]?.pixels ?? pixels);
        if (step.motion) assert.deepEqual(motion, step.motion, 'Camera mismatch at ' + step.label);
        else assert.equal(motion.dx, 0, 'Unexpected camera movement at ' + step.label);
        frames.push({pixels, dx: motion.dx, sha256: hash(png)});
    }
    return frames;
}

// Only labels and margins use canvas drawing. Put the sampled pixels back
// unchanged and use integer nearest-neighbour zoom for the close-ups.
function sheets(rows) {
    const canvas = document.createElement('canvas');
    function sheet(w, h, heading, subhead) {
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#0b1b25';
        ctx.fillRect(0, 0, w, h);
        ctx.imageSmoothingEnabled = false;
        const label = (s, x, y, size = 16, color = '#f4f1df', weight = 600) => {
            ctx.font = weight + ' ' + size + 'px "DejaVu Sans", sans-serif';
            ctx.fillStyle = color;
            ctx.fillText(s, x, y);
        };
        label(heading, 24, 42, 26);
        label(subhead, 24, 70, 16, '#bcdbd2', 400);
        return {ctx, label};
    }
    const decoded = rows.map(r => r.images.map(data => {
        const pixels = Uint8ClampedArray.from(atob(data), c => c.charCodeAt(0));
        const image = new OffscreenCanvas(320, 180);
        image.getContext('2d').putImageData(new ImageData(pixels, 320, 180), 0, 0);
        return image;
    }));
    const png = () => canvas.toDataURL().split(',')[1];
    const contact = sheet(1040, 130 + rows.length * 226,
        'Firefly Crossing    /    WebGPU walk',
        'Gold marks a change above two levels in any RGB channel after alignment. Grey falls outside the shared view.');
    ['Reference', 'Current', 'Aligned difference'].forEach((s, col) =>
        contact.label(s, 24 + col * 336, 110, 17, '#9fe0bf'));
    rows.forEach((r, row) => {
        const y = 142 + row * 226;
        contact.label(r.title, 24, y);
        contact.label('Camera    ' + r.before + ' → ' + r.after + ' px', 360, y, 15, '#bcdbd2', 400);
        contact.label(r.changed + ' changed pixels', 696, y, 15, '#ffc254', 400);
        decoded[row].forEach((image, col) => contact.ctx.drawImage(image, 24 + 336 * col, y + 10));
    });
    const contacts = png();
    const detail = sheet(1088, 788, 'Firefly Crossing    /    Detail at 4×',
        'Current WebGPU frames    ·    Centre of each 3×3 block    ·    Nearest-neighbour enlargement');
    function crop(i, col, top, caption, x, y, h) {
        const left = 24 + col * 352;
        detail.label(caption, left, top, 17, '#9fe0bf');
        detail.ctx.drawImage(decoded[i][1], x, y, 84, h, left, top + 12, 336, h * 4);
    }
    crop(0, 0, 112, 'Pip and Wren at the creek', 141, 10, 96);
    crop(2, 1, 112, 'Wren covers Pip', 126, 10, 96);
    crop(3, 2, 112, 'Pip covers Bram', 111, 10, 96);
    crop(0, 0, 550, 'Feet on the path', 141, 59, 50);
    crop(1, 1, 550, 'Lantern and stones', 236, 45, 50);
    crop(6, 2, 550, 'Stopped at the rocks', 119, 51, 50);
    return {contacts, depth: png()};
}

async function main([reference, current, output]) {
    assert.ok(reference && current && output, 'Supply the two WebGPU walk directories and a new output directory');
    const browser = await browserType().launch();
    try {
        const page = await browser.newPage();
        const before = await walk(page, reference);
        const after = await walk(page, current);
        const frames = [], rows = [];
        for (const [i, label] of labels.entries()) {
            const a = before[i], b = after[i];
            const direct = difference(a.pixels, b.pixels, 0);
            const aligned = difference(a.pixels, b.pixels, b.dx - a.dx);
            frames.push({label, reference: {dx: a.dx, sha256: a.sha256},
                current: {dx: b.dx, sha256: b.sha256}, direct: direct.stats, aligned: aligned.stats});
            rows.push({title: title[i], before: a.dx, after: b.dx, changed: aligned.stats.changed,
                images: [a.pixels, b.pixels, aligned.mask].map(image => image.toString('base64'))});
        }
        const pngs = await page.evaluate(sheets, rows);
        await mkdir(output);
        await writeFile(join(output, 'comparison.json'), JSON.stringify(frames, null, 2) + '\n');
        for (const [name, png] of Object.entries(pngs))
            await writeFile(join(output, name + '.png'), Buffer.from(png, 'base64'));
    } finally {
        await browser.close();
    }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
    await main(process.argv.slice(2));
