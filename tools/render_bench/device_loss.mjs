// Force WebGPU loss on sprite_masks' actual presentation device. The normal
// browser gate treats any loss as a failure, so attach its watcher only after
// the deliberately destroyed device is gone.
import assert from 'node:assert/strict';
import {openGame, count} from '../browser_verify/game.mjs';

const {page, browser, canvas, read, selected, logs, errors} = await openGame(
    'sprite_masks', [320, 180], process.argv[2], 'webgpu',
);
try {
    await page.waitForFunction(() => document.querySelector('canvas')
        .getContext('webgpu')?.getConfiguration()?.device);
    await canvas.evaluate(async node => {
        const device = node.getContext('webgpu').getConfiguration().device;
        await device.queue.onSubmittedWorkDone();
        node.originalDevice = device;
    });
    const before = await canvas.screenshot();
    await canvas.evaluate(async node => {
        node.originalDevice.destroy();
        const info = await node.originalDevice.lost;
        if (info.reason !== 'destroyed') throw Error('unexpected loss: ' + info.reason);
    });
    await page.waitForFunction(() => {
        const node = document.querySelector('canvas');
        const device = node.getContext('webgpu')?.getConfiguration()?.device;
        return device && device !== node.originalDevice;
    });
    await read([214, 84, 12, 12], p => count(p, [232, 48, 64]) >= 120, 'recovered-mask');
    assert.ok(before.equals(await canvas.screenshot()), 'recovered frame differs');
    // Prove the frame is live, even if a compositor retained the old image.
    await canvas.click();
    await page.keyboard.down('ArrowDown');
    await read([74, 110, 12, 12], p => count(p, [248, 224, 64]) >= 120, 'recovered-motion');
    await page.keyboard.up('ArrowDown');
    assert.deepEqual(errors, []);
    console.log(JSON.stringify({selected, replacedDevice: true, identicalFrame: true, input: true}));
} catch (error) {
    console.error(logs, errors);
    throw error;
} finally {
    await browser.close();
}
