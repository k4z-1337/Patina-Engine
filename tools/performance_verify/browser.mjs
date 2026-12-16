// Run a diagnostic export in Chromium and retain the renderer identity alongside the CPU gate.
import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {basename,resolve} from 'node:path';
import {openGame} from '../browser_verify/game.mjs';
import {budgetSummary,checkBudget} from './browser_report.mjs';
const [bundle,backend]=process.argv.slice(2);
const name=basename(resolve(bundle));
let summary='no report';
// Hosted job logs and artifacts need repository admin rights; annotations are public, so failures name their cause there.
function annotate(error){
    if(process.env.GITHUB_ACTIONS!=='true')return;
    const text=`${error.message}\nreport: ${summary}`.replace(/%/g,'%25').replace(/\r/g,'').replace(/\n/g,'%0A');
    console.log(`::error title=${name} on ${backend}::${text.slice(0,4000)}`);
}
const {browser,canvas,logs,errors,adapter,page}=await openGame(name,[480,270],bundle,backend);
try{
    await canvas.click();
    const until=Date.now()+85000;
    let line;
    while(Date.now()<until && !errors.length){
        line=logs.find(s=>s.includes('PATINA_FRAME_BUDGET '));
        if(line)break;
        await page.waitForTimeout(150);
    }
    assert.deepEqual(errors,[]);
    assert.ok(line,'No completed frame budget capture: '+logs.slice(-3).join('\n'));
    const r=JSON.parse(line.slice(line.indexOf('PATINA_FRAME_BUDGET ')+'PATINA_FRAME_BUDGET '.length));
    r.browser={version:browser.version(),adapter:await adapter()};
    summary=JSON.stringify(budgetSummary(r,name,backend));
    const dir=process.env.PATINA_BROWSER_ARTIFACTS||'target/performance-proof';
    await mkdir(dir,{recursive:true});await writeFile(resolve(dir,name+'-'+backend+'.json'),JSON.stringify(r,null,2)+'\n');
    checkBudget(r,name,backend);
    console.log(summary);
}catch(error){annotate(error);throw error;}
finally{await browser.close();}
