// A Web export of a layer drawn from its own tileset draws that image's cells, as Studio does, and
// stacks its layers as Studio does.
// Usage: node tools/export_verify/tileset.mjs <exported web dir> <webgpu|webgl2>
// The scene (build_scenes.py tileset) has no actors, so the camera sits at the origin: cell (0, 0)
// fills screen (160..192, 90..122) of the 320 x 180 frame. Ground is drawn from tiles/props.png:
// tile 2 (blue) at (0, 0) and tile 1 (red) elsewhere. Decor paints starter meadow grass at (1, 0),
// which Studio draws above Ground; the starter map and Ground's own map are separate tilemaps, so
// this checks that the game stacks them in Studio's order.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {openGame} from '../browser_verify/game.mjs';

const [bundle,backend]=process.argv.slice(2);
const document=JSON.parse(await readFile(bundle+'/assets/scene.json','utf8'));
assert.equal(document.scene.tile_layers.find(l=>l.name==='Ground').tileset_rel_path,'tiles/props.png');
const files={'/assets/scene.json':'application/json'};
for(const path of Object.keys(document.manifest.files))
    files['/assets/'+path]=path.endsWith('.png')?'image/png':'application/octet-stream';
const {page,browser,adapter,read,errors,logs}=await openGame('authored_scene',[320,180],bundle,backend,undefined,files);
try {
    const RED=[200,40,40],BLUE=[40,60,200];
    const near=(p,i,rgb)=>rgb.every((c,k)=>Math.abs(p[i+k]-c)<=2);
    const all=rgb=>p=>{
        for(let i=0;i<p.length;i+=4)if(!near(p,i,rgb))return 0;
        return p.length/4;
    };
    const bluePixels=await read([160,90,32,32],all(BLUE),'tileset-blue');
    const redPixels=await read([224,90,32,32],all(RED),'tileset-red');
    // Starter meadow grass covers Ground's red cell at (1, 0): no pixel of it is Ground's red.
    const grassPixels=await read([192,90,32,32],p=>{
        for(let i=0;i<p.length;i+=4)if(near(p,i,RED)||near(p,i,BLUE))return 0;
        return p.length/4;
    },'tileset-grass-over-ground');
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({backend,adapter:await adapter(),bluePixels,redPixels,grassPixels}));
} catch(error){console.error(logs);throw error;}finally{await browser.close();}
