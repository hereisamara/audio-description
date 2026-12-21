"""Curate measured historical runs for public Studio plots, omitting local paths."""
import argparse
import json
from pathlib import Path
from demo_app.benchmarks import summarize_run
from scripts.package_studio_showcase import clean


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lanta-results',type=Path,required=True)
    parser.add_argument('--judge-report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cpu-run',type=Path)
    parser.add_argument('--thai-evaluations',type=Path)
    args=parser.parse_args()
    jobs=[]
    def save_evidence(directory,identity):
        dest=args.output.parent/'runs'/identity
        dest.mkdir(parents=True,exist_ok=True)
        for filename in ['runtime-summary.json','evaluation-report.json']:
            data=json.loads((directory/'work'/filename).read_text())
            (dest/filename).write_text(json.dumps(clean(data),ensure_ascii=False,indent=2)+'\n')
    for identity,label in [('oregon-spotted-frog-qwen-gpu-6704639','Oregon frog · Lanta A100'),
                           ('ask-dad-qwen-gpu-6706653','Ask Dad · Lanta A100')]:
        directory=args.lanta_results/identity
        save_evidence(directory,identity)
        row=summarize_run(directory,identity,label,'Qwen2.5-VL-3B historical')
        if row is None:raise ValueError(f'Missing measured runtime: {directory}')
        row['source']='Historical Lanta run · '+identity.rsplit('-',1)[-1]
        row['models']={'ASR':'Whisper Small English','VLM':'Qwen2.5-VL-3B-Instruct',
                       'Cue preparer':'Qwen3-1.7B Q4_K_M (CPU)','TTS':'MMS-TTS English'}
        raw=json.loads((directory/'work/runtime-summary.json').read_text())
        row['hardware']='NVIDIA A100-SXM4-40GB'
        row['main_process_peak_rss_mb']=max(s.get('process_peak_rss_mb',0) for s in raw['stages'])
        row['peak_pytorch_allocated_mb']=max(s.get('gpu_memory_peak_allocated_mb',0) for s in raw['stages'])
        if identity.startswith('ask-dad'):
            judge=json.loads(args.judge_report.read_text())
            row['quality']['llm_ad_eval']=judge['summary']['mean_score']
            row['quality_samples']=judge['summary']['scored']
            row['quality_note']='Local Qwen3-4B judge, five aligned predictions, 0–5 scale; not a published benchmark reproduction or percentage accuracy.'
            evidence={key:judge[key] for key in ['metric','prompt_version','score_range','protocol_note','source','summary']}
            evidence['judge']={key:judge['judge'][key] for key in ['backend','model','temperature']}
            (args.output.parent/'semantic-judge-summary.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
        jobs.append(row)
    if args.thai_evaluations:
        baseline=json.loads((args.thai_evaluations/'evaluation.json').read_text())
        typhoon=json.loads((args.thai_evaluations/'typhoon-evaluation.json').read_text())
        summary={'scope':'Single 304.41-second Thai PBS exercise episode, 14 Jan 2019. Transcription only; different model and segmentation configurations.',
                 'video_duration_seconds':baseline['video_duration_seconds'],
                 'reference':baseline['reference'],
                 'baseline':{k:baseline['asr'][k] for k in ['model','elapsed_seconds','edit_distance','corpus_cer']},
                 'typhoon':typhoon}
        (args.output.parent/'thai-asr-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    if args.cpu_run:
        save_evidence(args.cpu_run,args.cpu_run.name)
        row=summarize_run(args.cpu_run,args.cpu_run.name,'Oregon frog · Mac CPU','Qwen3-VL-2B GGUF Q4_K_M')
        if row is None:raise ValueError('CPU run has no measured runtime')
        row.update(source='Recorded Studio CPU run',hardware='Apple M3 Pro · 11 logical cores',
                   models={'ASR':'Whisper Tiny English','VLM':'Qwen3-VL-2B Q4_K_M',
                           'Cue preparer':'Qwen3-1.7B Q4_K_M (CPU; fallback wording used)',
                           'TTS':'MMS-TTS English'})
        raw=json.loads((args.cpu_run/'work/runtime-summary.json').read_text())
        row['main_process_peak_rss_mb']=max(s.get('process_peak_rss_mb',0) for s in raw['stages'])
        row['quality_note']+=' OpenCV shot fallback; both accepted cues used fallback preparation. Recorded while capturing the UI; not a controlled hardware comparison.'
        jobs.append(row)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps({'jobs':jobs},ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
