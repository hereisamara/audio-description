// Capture the real Studio UI. Requires Playwright; no mocked model responses.
import { createRequire } from 'node:module';
import fs from 'node:fs/promises';
import path from 'node:path';
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const root = process.env.DEMO_OUTPUT;
if (!root) throw new Error('Set DEMO_OUTPUT to a production output directory');
const mode = process.argv[2] || 'start';
await fs.mkdir(path.join(root, 'captures'), { recursive: true });
const browser = await chromium.launch({channel:'chrome', headless:true,
  args:['--no-sandbox','--autoplay-policy=no-user-gesture-required']});
const context = await browser.newContext({viewport:{width:1600,height:1000},deviceScaleFactor:1,
  recordVideo:{dir:path.join(root,'captures'),size:{width:1600,height:1000}},acceptDownloads:true});
const page = await context.newPage();
const errors=[];page.on('pageerror',error=>errors.push(error.message));
const markers=[];let started;
async function hold(name,ms=4000){
  await page.waitForTimeout(350);
  markers.push({name,time_seconds:(Date.now()-started)/1000});
  await page.screenshot({path:path.join(root,'captures',`${mode}-${name}.png`)});
  await page.waitForTimeout(ms);
}
async function click(selector){
  const loc=page.locator(selector).first();await loc.scrollIntoViewIfNeeded();
  const box=await loc.boundingBox();
  if(box)await page.mouse.move(box.x+box.width*.5,box.y+box.height*.5,{steps:18});
  await page.waitForTimeout(350);await loc.click();
}
try{
  await page.goto(process.env.DEMO_URL||'http://127.0.0.1:7870',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>document.querySelector('#worker-info').textContent!=='Checking for a local worker…');
  await page.addStyleTag({content:`.demo-pointer{position:fixed;z-index:99999;width:20px;height:20px;
    border:2px solid #8ef2c5;border-radius:50%;background:#8ef2c533;pointer-events:none;
    transform:translate(-50%,-50%);box-shadow:0 0 0 5px #8ef2c510}`});
  await page.evaluate(()=>{const dot=document.createElement('div');dot.className='demo-pointer';
    document.body.append(dot);document.addEventListener('mousemove',e=>{dot.style.left=e.clientX+'px';dot.style.top=e.clientY+'px'})});
  started=Date.now();
  if(mode==='detail'){
    await click('#example');
    await page.waitForFunction(()=>document.querySelectorAll('#cue-list button').length===2);
    await page.locator('#caption-mode').selectOption('ad');
    await page.evaluate(async()=>{const v=document.querySelector('#video');v.muted=true;v.currentTime=22.8;await v.play()});
    await page.waitForTimeout(800);await page.evaluate(()=>document.querySelector('#video').pause());
    await hold('overview',4000);
    await click('.tick.shot:nth-child(4)');await hold('shots',3500);
    await click('.tick.scene:nth-child(4)');await hold('scenes',3500);
    await click('.tick.gap:nth-child(2)');await hold('speech-gaps',3500);
    let selected;
    for(const item of await page.locator('.tick.frame.anchor').all()){
      if(/00:(?:1[6-9]|2[0-4])\./.test(await item.getAttribute('title')||'')){selected=item;break}
    }
    if(!selected)throw new Error('Missing accepted egg-cue evidence marker');
    await selected.scrollIntoViewIfNeeded();await selected.click();
    await page.evaluate(()=>document.querySelector('#timeline-detail').scrollIntoView({block:'start'}));
    await hold('model-response',5500);
    const prompt=page.locator('#timeline-responses details').filter({has:page.locator('summary', {hasText:'VLM prompt'})}).first();
    await prompt.locator('summary').click();await prompt.scrollIntoViewIfNeeded();await hold('model-prompt',4500);
    await prompt.locator('summary').click();
    await page.locator('#cue-list button').nth(1).scrollIntoViewIfNeeded();
    await page.locator('#cue-list button').nth(1).click();await hold('cue-editor',5000);
    await page.locator('#cue-input').scrollIntoViewIfNeeded();await hold('cue-context',4500);
    await page.locator('#export-video').scrollIntoViewIfNeeded();await hold('export',4000);
  }else if(mode==='compare'){
    await click('#example');
    await page.waitForFunction(()=>document.querySelectorAll('#cue-list button').length>0);
    await page.locator('#refresh-comparison').click();
    await page.evaluate(()=>document.querySelector('#comparison-title').closest('section').scrollIntoView({block:'start'}));
    await hold('job-comparison',5000);
    await page.locator('#quality-metric').selectOption('detected_speech_overlap_seconds');await hold('overlap-comparison',5000);
    await page.locator('#quality-metric').selectOption('tts_fit_rate');await hold('fit-comparison',5000);
    await page.locator('#quality-metric').selectOption('llm_ad_eval');await hold('accuracy-evidence',5000);
  }else if(mode==='input'){
    await page.locator('#video-file').setInputFiles(process.env.DEMO_INPUT);
    await page.waitForFunction(()=>document.querySelector('#video').readyState>=2);
    await page.evaluate(async()=>{const v=document.querySelector('#video');v.muted=true;v.currentTime=18.72;await v.play()});
    await page.waitForTimeout(1500);await page.evaluate(()=>document.querySelector('#video').pause());
    await hold('input-video',6500);
    await page.locator('#device').selectOption('cpu');
    await page.locator('#generate').scrollIntoViewIfNeeded();await hold('submitter',5500);
  }else if(mode==='start'){
    await hold('empty-workspace',3000);
    await page.locator('#video-file').setInputFiles(process.env.DEMO_INPUT);
    await page.waitForFunction(()=>document.querySelector('#video').readyState>=2);
    await page.evaluate(()=>document.querySelector('#video').currentTime=18.72);
    await page.waitForFunction(()=>!document.querySelector('#video').seeking);
    await hold('input-video',4500);
    await page.locator('#device').selectOption('cpu');
    await page.locator('#generate').scrollIntoViewIfNeeded();
    await hold('choose-cpu',3500);
    const request=page.waitForResponse(r=>r.url().includes('/generate')&&r.request().method()==='POST');
    await click('#generate');
    const response=await request;const job=await response.json();
    if(!response.ok()||!job.id)throw new Error(JSON.stringify(job));
    await fs.writeFile(path.join(root,'job.json'),JSON.stringify(job,null,2));
    await page.waitForTimeout(5000);await hold('real-job-running',4000);
  }else{
    if(mode==='gpu'){
      await click('#example');
      await page.waitForFunction(()=>document.querySelectorAll('#cue-list button').length>0);
    }else{
      const job=JSON.parse(await fs.readFile(path.join(root,'job.json'),'utf8'));
      await page.evaluate(async id=>{await followJob(id)},job.id);
    }
    await page.waitForFunction(()=>document.querySelector('#video').readyState>=2);
    await page.locator('#caption-mode').selectOption('ad');
    await page.evaluate(()=>{const v=document.querySelector('#video');v.currentTime=22.8;v.pause()});
    await hold('overview',5000);
    await page.locator('#timeline').scrollIntoViewIfNeeded();
    await click('.tick.shot:nth-child(3)');await hold('shots',4500);
    await click('.tick.scene:nth-child(2)');await hold('scenes',4500);
    await click('.tick.gap');await hold('speech-gaps',4500);
    const anchors=page.locator('.tick.frame.anchor');
    const target=(await anchors.count())?anchors.last():page.locator('.tick.frame').last();
    await target.scrollIntoViewIfNeeded();const frameBox=await target.boundingBox();
    if(frameBox)await page.mouse.move(frameBox.x+frameBox.width/2,frameBox.y+frameBox.height/2,{steps:16});
    await target.click();await hold('visual-evidence',5000);
    await page.locator('#timeline-detail').scrollIntoViewIfNeeded();await hold('model-response',4500);
    await page.locator('.tabs button[data-track="dialogue"]').click();
    await page.locator('#cue-list').scrollIntoViewIfNeeded();await hold('dialogue',4000);
    await page.locator('.tabs button[data-track="ad"]').click();
    await click('#cue-list button');await hold('cue-editor',4500);
    await page.locator('#cue-input').scrollIntoViewIfNeeded();await hold('cue-context',4500);
    await page.locator('#artifact').selectOption('runtime-summary.json');
    await page.locator('#stage-summary').scrollIntoViewIfNeeded();await hold('stage-timings',5000);
    await page.locator('#artifact').selectOption('shots.json');await hold('shots-json',3500);
    await page.locator('#artifact').selectOption('scenes.json');await hold('scenes-json',3500);
    await page.locator('#artifact').selectOption('ad-decisions.json');await hold('decisions-json',3500);
    await page.locator('#export-vtt').scrollIntoViewIfNeeded();
    const download=page.waitForEvent('download');await click('#export-vtt');
    const file=await download;await file.saveAs(path.join(root,`${mode}-export.vtt`));
    await hold('export-subtitles',3500);
    const mp4Download=page.waitForEvent('download',{timeout:120000});
    await click('#export-video');const mp4=await mp4Download;
    await mp4.saveAs(path.join(root,`${mode}-ui-export.mp4`));
    await hold('export-mp4',3500);
    await page.locator('#comparison-title').scrollIntoViewIfNeeded();
    await page.locator('#refresh-comparison').click();await hold('job-comparison',5500);
    await page.locator('#quality-metric').selectOption('detected_speech_overlap_seconds');await hold('overlap-comparison',4500);
    await page.locator('#quality-metric').selectOption('tts_fit_rate');await hold('fit-comparison',4500);
    await page.locator('#quality-metric').selectOption('llm_ad_eval');await hold('accuracy-evidence',4500);
    await page.evaluate(()=>window.scrollTo({top:0,behavior:'smooth'}));await page.waitForTimeout(700);
    await page.evaluate(()=>{const v=document.querySelector('#video');v.currentTime=21.5;v.muted=true;v.play()});
    await hold('playback',6500);
  }
  await fs.writeFile(path.join(root,'captures',`${mode}-markers.json`),JSON.stringify({markers,errors,end_seconds:(Date.now()-started)/1000},null,2));
}finally{
  if(started)await fs.writeFile(path.join(root,'captures',`${mode}-markers.json`),JSON.stringify({markers,errors,end_seconds:(Date.now()-started)/1000},null,2));
  const video=page.video();await context.close();
  await video.saveAs(path.join(root,'captures',`${mode}-raw.webm`));await browser.close();
}
