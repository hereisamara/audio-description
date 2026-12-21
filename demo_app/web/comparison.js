/* Missing measurements stay unmeasured; user-provided labels use textContent. */
(() => {
  const $=id=>document.getElementById(id);let jobs=[];
  const finite=x=>typeof x==='number'&&Number.isFinite(x);
  function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
  function buckets(job){
    const sums=[0,0,0,0,0];
    for(const s of job.stages||[]){
      const k=s.name==='asr'?0:/visual_backend|ad_decisions|scene_fallback_visual/.test(s.name)?1:/ad_preparation|scene_fallback_preparation/.test(s.name)?2:/^tts$|scene_fallback_tts/.test(s.name)?3:4;
      if(finite(s.seconds))sums[k]+=s.seconds;
    }
    if(finite(job.total_seconds))sums[4]+=Math.max(0,job.total_seconds-sums.reduce((a,b)=>a+b,0));
    return sums;
  }
  function row(label){const r=node('div',undefined,'chart-row');r.append(node('div',label,'chart-label'));return r;}
  function quality(){
    const key=$('quality-metric').value;
    const max=key==='llm_ad_eval'?5:key==='tts_fit_rate'?1:Math.max(1,...jobs.map(j=>j.quality?.[key]||0));
    $('quality-note').textContent=key==='llm_ad_eval'?'Local judge agreement with aligned human AD; higher is better. Small-sample experimental evidence.':key==='tts_fit_rate'?'Fraction of TTS candidates delivered. Internal fit check; higher is better.':'Overlap against detected speech only; lower is better. This is not human-reference accuracy.';
    $('quality-chart').replaceChildren();
    for(const j of jobs){
      const r=row(j.label),value=j.quality?.[key],bar=node('div',undefined,'chart-track');
      if(finite(value)){
        const fill=node('span',undefined,'quality-fill');fill.style.width=Math.max(1,Math.min(100,value/max*100))+'%';bar.append(fill);
        r.append(bar,node('strong',key==='tts_fit_rate'?(value*100).toFixed(1)+'%':value.toFixed(key==='llm_ad_eval'?1:3)+(key==='llm_ad_eval'?' / 5':' s'),'chart-value'));
      }else{bar.classList.add('unmeasured');r.append(bar,node('span','Not evaluated','chart-value muted'));}
      $('quality-chart').append(r);
    }
  }
  function render(){
    const largest=Math.max(1,...jobs.map(j=>j.total_seconds||0));
    $('runtime-chart').replaceChildren();$('comparison-jobs').replaceChildren();
    for(const j of jobs){
      const r=row(j.label),bar=node('div',undefined,'chart-track');
      buckets(j).forEach((value,i)=>{if(value>0){const fill=node('span',undefined,'runtime-fill bucket-'+i);fill.style.width=value/largest*100+'%';fill.title=`${['ASR','Vision','Cue preparation','TTS','Other'][i]}: ${value.toFixed(3)} s`;bar.append(fill);}});
      r.append(bar,node('strong',finite(j.total_seconds)?j.total_seconds.toFixed(2)+' s':'Pending','chart-value'));$('runtime-chart').append(r);
      const tr=node('tr'),identity=node('td');identity.append(node('strong',j.label),node('small',j.source||'Saved result'));const q=j.quality?.llm_ad_eval;
      tr.append(identity,node('td',`${j.device} · ${j.profile||'recorded profile'}`),node('td',Object.entries(j.models||{}).map(([k,v])=>`${k}: ${v}`).join('\n')),node('td',finite(j.total_seconds)?j.total_seconds.toFixed(2)+' s':'—'),node('td',`${j.shots??'—'} / ${j.scenes??'—'} / ${j.cues??'—'}`),node('td',finite(q)?`${q.toFixed(1)}/5 local semantic judge (${j.quality_samples||'unknown'} pairs). ${j.quality_note||''}`:j.quality_note||'Reference-based accuracy not evaluated.'));
      $('comparison-jobs').append(tr);
    }
    quality();
  }
  async function refresh(){const response=await fetch('/api/benchmarks');if(!response.ok)throw new Error('Could not load results');const data=await response.json();jobs=data.jobs||[];$('comparison-note').textContent=data.note;render();}
  $('quality-metric').onchange=quality;
  $('refresh-comparison').onclick=()=>refresh().catch(e=>$('comparison-note').textContent=e.message);
  window.addEventListener('studio-job-finished',()=>refresh().catch(()=>{}));
  refresh().catch(e=>$('comparison-note').textContent=e.message);
})();
