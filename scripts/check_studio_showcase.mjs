// Browser smoke check against a server started with --example examples/studio-showcase.
import {createRequire} from 'node:module';
import fs from 'node:fs/promises';
const require=createRequire(import.meta.url);
const {chromium}=require(process.env.PLAYWRIGHT_MODULE||'playwright');
const browser=await chromium.launch({channel:'chrome',headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1600,height:1000},acceptDownloads:true});
const errors=[];page.on('pageerror',e=>errors.push(e.message));
function check(condition,message){if(!condition)throw new Error(message);}
try{
  await page.goto(process.env.DEMO_URL||'http://127.0.0.1:7871',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>document.querySelectorAll('#runtime-chart .chart-row').length===3);
  const result=await page.evaluate(async()=>await(await fetch('/api/benchmarks')).json());
  check(new Set(result.jobs.map(j=>j.id)).size===3,'Catalog has duplicate jobs');
  check(result.jobs.filter(j=>j.quality.llm_ad_eval===null).length===2,'Missing semantic scores lost');
  await page.locator('#example').click();
  await page.waitForFunction(()=>document.querySelectorAll('#cue-list button').length===2);
  check(await page.locator('.tick.shot').count()===11,'Expected 11 shots');
  check(await page.locator('.tick.scene').count()===6,'Expected 6 scene groups');
  await page.locator('#inspect-audio').click();
  await page.waitForFunction(()=>document.querySelector('#audio-track').options.length>=2);
  const vtt=page.waitForEvent('download');await page.locator('#export-vtt').click();
  const file=await vtt;const temporary=await file.path();
  const text=await fs.readFile(temporary,'utf8');
  check((text.match(/-->/g)||[]).length===2,'Exported VTT has wrong cue count');
  await page.locator('#quality-metric').selectOption('tts_fit_rate');
  check((await page.locator('#quality-chart').textContent()).includes('100.0%'),'Fit chart failed');
  await page.locator('#quality-metric').selectOption('llm_ad_eval');
  check((await page.locator('#quality-chart').textContent()).includes('2.4 / 5'),'Judge chart failed');
  check(errors.length===0,errors.join('\n'));
  console.log(JSON.stringify({jobs:result.jobs.length,shots:11,scenes:6,cues:2,errors,subtitleExport:'passed'}));
}finally{await browser.close();}
