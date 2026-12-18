// Drag a wall across the lane, walk into it, erase it, then walk through the same position.
import assert from 'node:assert/strict';
import {openGame,count} from '../browser_verify/game.mjs';
const [bundle,backend]=process.argv.slice(2);
const {browser,page,canvas,errors,logs,read,adapter}=await openGame('terrain_painter',[448,266],bundle,backend);
try {
    const gold=[249,184,85],coat=[64,139,145],stone=[137,144,124];
    const top=31;
    const centreX=16*16+8, centreY=top+5*16+8;
    // The courier's computed path initially crosses the middle of the opening.
    await read([centreX-3,centreY-2,9,5],p=>count(p,gold)>2,'open-route');
    const device=await adapter();
    await canvas.click({position:{x:20,y:20}});
    await page.keyboard.press('r',{delay:100});
    const box=await canvas.boundingBox();
    const pointer=async(x,y)=>page.mouse.move(box.x+x*2,box.y+y*2,{steps:3});
    async function drag() {
        await pointer(centreX,centreY);
        await page.mouse.down();
        await page.waitForTimeout(120);
        await pointer(centreX,centreY+16);
        await page.waitForTimeout(120);
        await page.mouse.up();
        await pointer(16,14);
    }
    // Sample both brushed cells in one presentation. The courier takes row 5,
    // but the mason walks through row 6.
    const wall=[centreX-6,centreY-5,12,16+12];
    const cellBytes=12*12*4;
    const contacts=()=>logs.filter(line=>line.includes('yard mason contacted painted terrain')).length;
    async function walkTo(face,label) {
        const before=contacts();
        await page.keyboard.down('ArrowRight');
        try {
            // The mason stops three pixels before the wall. Its coat spans
            // 5, 7, 5 pixels on successive rows. The contact log can arrive
            // before that frame, so require the full coat at rest until keyup.
            await read([face-6,top+6*16+5,7,3],p=>contacts()>before && count(p,coat)===17,label);
        } finally {await page.keyboard.up('ArrowRight');}
    }
    await drag();
    await read(wall,p=>count(p.slice(0,cellBytes),stone)>15 &&
        count(p.slice(-cellBytes),stone)>15 && count(p,gold)===0,'wall');
    // The rerouted courier can cross at the lower lane or through the grass above the wall.
    await read([centreX-2,top+15,5,160],p=>{
        const row=y=>count(p.slice(y*5*4,(y+1)*5*4),gold);
        return [1,9,10].some(cell=>row(cell*16+8-15)>0);
    },'detour');
    await walkTo(16*16,'contact');
    await page.keyboard.press('3',{delay:100});
    await drag();
    await read(wall,p=>count(p,stone)===0,'erased');
    await walkTo(27*16,'through'); // The next wall is the yard's eastern boundary.
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({backend,adapter:device,route:'detoured',wall:'painted, contacted, erased, crossed'}));
} finally {await browser.close();}
