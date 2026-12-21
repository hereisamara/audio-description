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
  const speech=[];
  if(process.env.CHECK_REMOTE_TTS==='1'){
    const caps=await page.evaluate(async()=>await(await fetch('/api/capabilities')).json());
    check(caps.tts_service&&caps.voice&&caps.thai_voice,'Both service voices must be staged');
    await page.locator('#files').setInputFiles({name:'ad-th.vtt',mimeType:'text/vtt',
      buffer:Buffer.from('WEBVTT\n\n00:00:18.869 --> 00:00:24.837\nมือข้างหนึ่งกำลังถือไข่กบอยู่ในน้ำ\n')});
    await page.waitForFunction(()=>tracks.adThai.length===1);
    await page.evaluate(()=>{document.querySelector('#video').muted=true;document.querySelector('#narration-audio').muted=true});
    for(const language of ['en','th']){
      await page.locator('#narration-language').selectOption(language);
      const responsePromise=page.waitForResponse(r=>r.url().includes('/narration')&&r.request().method()==='POST',{timeout:120000});
      await page.locator('#generate-audio').click();
      const response=await responsePromise;const result=await response.json();
      check(response.ok(),JSON.stringify(result));
      check(result.voice===('mms-tts-'+(language==='th'?'tha':'eng')),'Wrong service voice');
      const audio=await page.request.get(new URL(result.url,page.url()).href);
      check(audio.ok()&&(await audio.body()).length>1000,'Audio mix missing');
      await page.waitForFunction(()=>!document.querySelector('#generate-audio').disabled);
      speech.push({language,voice:result.voice});
    }
    if(process.env.CHECK_EXPORT_PATH){
      const downloadPromise=page.waitForEvent('download',{timeout:120000});
      await page.locator('#export-video').click();
      const exported=await downloadPromise;await exported.saveAs(process.env.CHECK_EXPORT_PATH);
    }
  }
  check(errors.length===0,errors.join('\n'));
  console.log(JSON.stringify({jobs:result.jobs.length,shots:11,scenes:6,cues:2,errors,subtitleExport:'passed',speech}));
}finally{await browser.close();}
