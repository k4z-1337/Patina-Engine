// A Web export with a game menu (build_scenes.py menu): Esc opens it over the paused game, Tab
// moves the browser's focus from the name field to Options and Enter presses it, which shows the page whose caption cue is reported
// as not played, Esc steps back and then closes it on its starting page, and no fixed tick ran
// while it was open. Usage:
// node tools/export_verify/menu.mjs <exported web dir> <webgpu|webgl2>
// Given a directory that is not an export (CI passes the built player), it reads the export's
// path from PATINA_MENU_EXPORT or target/menu-export-path.txt.
// The menu fills the 320 x 180 view in its deep violet (40, 20, 80), drawn nowhere else.
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {openGame, count} from '../browser_verify/game.mjs';

const VIOLET = [40, 20, 80];
const VIEW = [0, 0, 320, 180];

const [given, backend] = process.argv.slice(2);
const bundle = existsSync(given + '/assets/scene.json') ? given
    : (await readFile(process.env.PATINA_MENU_EXPORT || 'target/menu-export-path.txt', 'utf8')).trim();
const document = JSON.parse(await readFile(bundle + '/assets/scene.json', 'utf8'));
assert.equal(document.scene.properties.accessible_menu.start, 'main', 'the export carries the menu');
const files = {'/assets/scene.json': 'application/json'};
for (const path of Object.keys(document.manifest.files))
    files['/assets/' + path] = path.endsWith('.png') ? 'image/png' : 'application/octet-stream';
const {browser, page, canvas, adapter, read, errors, logs} = await openGame(
    'authored_scene', [320, 180], bundle, backend, undefined, files);

const menuLines = () => logs.filter(l => l.includes('PATINA_MENU'));
const line = (pattern, label) => page.waitForFunction(() => true).then(async () => {
    for (let i = 0; i < 200; i++) {
        const found = menuLines().find(l => pattern.test(l));
        if (found) return found;
        await page.waitForTimeout(50);
    }
    throw new Error('no ' + label + ' line: ' + JSON.stringify(menuLines()));
});
const tick = l => Number(l.match(/fixed_tick=(\d+)/)[1]);
try {
    await read(VIEW, p => count(p, VIOLET) === 0, 'scene-before');
    assert.deepEqual(menuLines(), [], 'the menu starts closed');
    await canvas.click();
    await page.keyboard.press('Escape');
    const opened = await line(/PATINA_MENU opened page=main/, 'opened');
    const shown = await read(VIEW, p => count(p, VIOLET) > 20000 && count(p, VIOLET), 'menu-open');
    // A second later the game still stands at the tick it paused on.
    await page.waitForTimeout(1000);
    // The page's controls are the browser's own: the name field has focus, and Tab moves it to
    // Options, which Enter presses.
    const focused = () => page.evaluate(() => document.activeElement?.getAttribute('aria-label'));
    await page.waitForFunction(() => document.activeElement?.getAttribute('aria-label') === 'Name');
    await page.keyboard.press('Tab');
    assert.equal(await focused(), 'Options');
    await page.keyboard.press('Enter');
    const options = await line(/PATINA_MENU page page=options/, 'options page');
    const cue = await line(/PATINA_MENU_CUE_NOT_PLAYED cue=chime page=options/, 'cue');
    await page.keyboard.press('Escape');
    const back = await line(/PATINA_MENU page page=main/, 'back to main');
    await page.keyboard.press('Escape');
    const closed = await line(/PATINA_MENU closed page=main/, 'closed');
    for (const l of [options, back, closed])
        assert.equal(tick(l), tick(opened), 'no fixed tick runs while the menu is open: ' + l);
    await read(VIEW, p => count(p, VIOLET) === 0, 'scene-after');
    assert.equal(menuLines().filter(l => l.includes('CUE_NOT_PLAYED')).length, 1, 'the cue is reported once');
    // Closed, the game runs again: a second later the menu opens at a later tick.
    await page.waitForTimeout(1000);
    await canvas.click();
    const before = menuLines().length;
    await page.keyboard.press('Escape');
    const reopened = await line(
        new RegExp('PATINA_MENU opened page=main fixed_tick=(?!' + tick(opened) + '\\b)'), 'reopened');
    assert.ok(menuLines().length > before && tick(reopened) > tick(opened), reopened);
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({backend, adapter: await adapter(), violet: shown,
        lines: menuLines(), cue}));
} catch (error) {
    console.error(logs.slice(-20));
    throw error;
} finally {
    await browser.close();
}
