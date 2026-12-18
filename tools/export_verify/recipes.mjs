// Play the first encounter of each exported recipe with real browser input.
import assert from 'node:assert/strict';
import {readFile, readdir} from 'node:fs/promises';
import {join} from 'node:path';
import {openGame} from '../browser_verify/game.mjs';

const [root, backend] = process.argv.slice(2);
const asJson = async path => JSON.parse(await readFile(path, 'utf8'));
const games = (await readdir(join(root, 'proof'))).sort();
assert.deepEqual(games, ['boss', 'combat', 'dialogue', 'inventory', 'isometric', 'platformer']);
for (const id of games) {
    const receipt = await asJson(join(root, 'proof', id, 'export-web.json'));
    const dir = join(root, id, receipt.directory);
    const level = await asJson(join(dir, 'assets/scene.json'));
    assert.ok(Object.values(level.scripts).some(text => text.includes(receipt.first_dialogue)));
    const files = {'/assets/scene.json':'application/json'};
    for (const path of Object.keys(level.manifest.files))
        files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';
    const {page, browser, adapter, read, errors, logs} = await openGame(
        'authored_scene', [320, 180], dir, backend, undefined, files);
    const banner = [10, 142, 300, 30];
    const stats = pixels => {
        let dark = 0, white = 0;
        for (let i = 0; i < pixels.length; i += 4) {
            if (pixels[i] < 60 && pixels[i+1] < 60 && pixels[i+2] < 70) dark++;
            if (pixels[i] > 230 && pixels[i+1] > 230 && pixels[i+2] > 230) white++;
        }
        return {dark: dark * 4 / pixels.length, white};
    };
    try {
        // Wait for a populated map. A loading screen must not count as a prompt.
        await read([0,0,320,130], pixels => {
            const colors = new Set();
            for (let i = 0; i < pixels.length; i += 4) {
                colors.add(pixels[i] * 65536 + pixels[i+1] * 256 + pixels[i+2]);
            }
            return colors.size > 64;
        }, id + '-spawn');
        await page.keyboard.down('ArrowRight');
        const hint = await read(banner, pixels => {
            const {dark, white} = stats(pixels);
            return dark > 0.5 && white > 10 && white;
        }, id + '-in-reach');
        await page.keyboard.up('ArrowRight');
        await page.keyboard.press('KeyE');
        const spoken = await read(banner, pixels => {
            const {dark, white} = stats(pixels);
            return dark > 0.5 && white > hint && white;
        }, id + '-dialogue');
        assert.ok(logs.some(line => line.includes('PATINA_DIALOGUE ') &&
            line.includes(receipt.first_dialogue)), JSON.stringify(logs.slice(-10)));
        assert.deepEqual(errors, []);
        console.log(JSON.stringify({id, backend, adapter:await adapter(), hint, spoken,
            line:receipt.first_dialogue}));
    } finally {
        await browser.close();
    }
}
