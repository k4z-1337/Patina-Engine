// Exercise a real exported SDK example in a pinned Playwright browser, optionally through its software adapters.
import assert from 'node:assert/strict';
import {browserName, browserType, launchOptions, watchDevice, compositorInfo, selectedBackend, checkBackend} from './engines.mjs';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';

export async function openGame(name, logicalSize, bundle, backend, beforeLoad, bundledFiles = {}) {
    assert.ok(bundle && ['webgpu','webgl2'].includes(backend), 'supply web bundle and webgpu or webgl2');
    const options = launchOptions(backend, process.env.PATINA_SOFTWARE_GPU === '1');
    const origin='http://127.0.0.1:7315';
    const files = new Map(Object.entries({
        '/':'text/html', ['/'+name+'.js']:'text/javascript', ['/'+name+'_bg.wasm']:'application/wasm',
        '/manifest.webmanifest':'application/manifest+json','/icon-192.png':'image/png','/icon-512.png':'image/png', ...bundledFiles,
    }));
    const browser=await browserType().launch(options);
    try {
        const [width,height]=logicalSize;
        const page=await browser.newPage({viewport:{width:width*2,height:height*2}});
        const errors=[], logs=[];
        async function receipt(label,png) {
            // CI logs need repository rights to read; annotations do not, so a failed read says
            // what it last saw there too.
            if(process.env.GITHUB_ACTIONS) annotate(name+' '+backend+' '+label,{errors,logs:logs.slice(-15)});
            const output=process.env.PATINA_BROWSER_ARTIFACTS;
            if (!output) return;
            await mkdir(output,{recursive:true});
            const prefix=resolve(output,artifactName(name,backend)+'-'+label);
            if(png) await writeFile(prefix+'-failed.png',png);
            const state={browser:browserName(),version:browser.version(),options,gpu:await compositorInfo(browser),logs,errors};
            await writeFile(prefix+'-diagnostics.json',JSON.stringify(state,null,2)+'\n');
        }
        page.on('pageerror',e=>errors.push(e.message));
        const adapterLogs=[];
        page.on('console',m=>{if(m.text().includes('engine_render adapter:'))adapterLogs.push(m.text());logs.push(m.text());if(logs.length>256)logs.shift();if(/GL_INVALID|shader compilation failed|uncaptured GPU error|GPU device lost|GPU initialisation failed/i.test(m.text())) errors.push(m.text());});
        if (backend==='webgl2') await page.addInitScript(()=>Object.defineProperty(navigator,'gpu',{value:undefined}));
        if (beforeLoad) await beforeLoad(page);
        await page.route(origin+'/**',async route=>{
            const path=new URL(route.request().url()).pathname;
            if(!files.has(path))return route.fulfill({status:404});
            return route.fulfill({contentType:files.get(path),body:await readFile(resolve(bundle,path==='/'?'index.html':path.slice(1)))});
        });
        await page.goto(origin);
        const canvas=page.locator('canvas');
        await canvas.waitFor();
        const selected=checkBackend(backend,await selectedBackend(page,adapterLogs,errors));
        const read = async (region, predicate, label) => {
            const deadline=Date.now()+30_000;
            let result;
            let lastScreenshot;
            while (Date.now()<deadline && !errors.length) {
                if(backend==='webgpu') await watchDevice(canvas);
                if(errors.length){await receipt(label,lastScreenshot);throw Error(errors.join('\n'));}
                const png=await canvas.screenshot();
                lastScreenshot=png;
                const pixels=await page.evaluate(async ({base64,region,width,height})=>{
                    const bitmap=await createImageBitmap(await (await fetch('data:image/png;base64,'+base64)).blob());
                    const ctx=new OffscreenCanvas(width,height).getContext('2d');
                    ctx.imageSmoothingEnabled=false;
                    ctx.drawImage(bitmap,0,0,width,height);
                    bitmap.close();
                    return Array.from(ctx.getImageData(...region).data);
                }, {base64:png.toString('base64'),region,width,height});
                result=predicate(pixels);
                if(result){
                    if(process.env.PATINA_BROWSER_ARTIFACTS){
                        await mkdir(process.env.PATINA_BROWSER_ARTIFACTS,{recursive:true});
                        await writeFile(resolve(process.env.PATINA_BROWSER_ARTIFACTS,artifactName(name,backend)+'-'+label+'.png'),png);
                    }
                    return result;
                }
                await page.waitForTimeout(60);
            }
            await receipt(label,lastScreenshot);
            throw Error('Missing presented '+label+' on '+backend+': '+errors.join('\n'));
        };
        const adapter = () => canvasAdapter(canvas, backend, selected);
        return {browser,page,canvas,errors,logs,read,adapter,selected};
    } catch(error) {await browser.close();throw error;}
}

export async function canvasAdapter(canvas, backend, selected) {
    return canvas.evaluate((node,kind)=>{
        if(kind==='webgpu'){
            const configuration=node.getContext('webgpu')?.getConfiguration?.();
            if(!configuration)return null;
            const info=configuration.device.adapterInfo;
            return info?.description || info?.architecture || null;
        }
        const gl=node.getContext('webgl2'),ext=gl?.getExtension('WEBGL_debug_renderer_info');
        if(!gl||navigator.gpu)throw Error('WebGL2 fallback missing');
        return ext?gl.getParameter(ext.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);
    },backend).then(name=>name||selected.adapter);
}

// Chromium keeps the historical receipt names so existing CI evidence paths stay stable.
// A GitHub Actions error annotation titled `title` holding `detail` as one line of JSON.
export function annotate(title, detail) {
    const escape=t=>String(t).replace(/%/g,'%25').replace(/\r/g,'%0D').replace(/\n/g,'%0A');
    console.log('::error title='+escape(title).replace(/[:,]/g,' ')+'::'+escape(JSON.stringify(detail)).slice(0,4000));
}

export function artifactName(name, backend) {
    const engine = browserName();
    return engine === 'chromium' ? name+'-'+backend : name+'-'+engine+'-'+backend;
}

export function count(pixels, expected) {
    let matches=0;
    for(let i=0;i<pixels.length;i+=4) {
        if(expected.every((v,k)=>Math.abs(v-pixels[i+k])<=2))matches++;
    }
    return matches;
}
