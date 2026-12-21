"""Build a small, attributed playback example from an actual completed run."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ARTIFACTS=['runtime-summary.json','evaluation-report.json','media.json','shots.json','scenes.json',
           'speech-and-gaps.json','transcript.json','shot-boundary-validation.json',
           'ad-proposals.json','ad-decisions.json','ad-preparation.json','descriptions.vtt']


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,str) and value.startswith(('/Users/','/home/','/lustrefs/')):
        if '/models/' in value:return 'models/'+value.split('/models/',1)[1]
        if '/work/' in value:return 'work/'+value.split('/work/',1)[1]
        return Path(value).name
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-manifest',type=Path,help='Attribution manifest for a new run of the same input')
    p.add_argument('--title',default='Oregon spotted frog · Lanta job 6704639')
    args=p.parse_args();dest=args.output;work=dest/'work';work.mkdir(parents=True,exist_ok=True)
    for filename in ARTIFACTS:
        source=args.run/'work'/filename
        if source.exists():
            if filename.endswith('.json'):
                (work/filename).write_text(json.dumps(clean(json.loads(source.read_text())),ensure_ascii=False,indent=2)+'\n')
            else:shutil.copyfile(source,work/filename)
    frames=args.run/'work'/'keyframes'
    if frames.is_dir():
        if (work/'keyframes').is_dir():shutil.rmtree(work/'keyframes')
        shutil.copytree(frames,work/'keyframes')
    for filename in ['original.mp4','video-ad.mp4']:
        cmd=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-i',str(args.run/filename),
             '-map','0:v:0','-map','0:a','-vf','scale=1280:-2','-c:v','libx264','-preset','fast','-crf','27',
             '-c:a','aac','-b:a','96k','-metadata:s:a:0','title=Original soundtrack','-disposition:a:0','default']
        if filename=='video-ad.mp4':
            cmd+=['-metadata:s:a:1','title=Audio Description (English)','-disposition:a:1','visual_impaired']
        cmd+=['-movflags','+faststart',str(dest/filename)];subprocess.run(cmd,check=True)
    source=json.loads((args.source_manifest or args.run/'source.json').read_text())
    source.update(title=args.title,
                  benchmark_input_sha256=hashlib.sha256((args.run/'original.mp4').read_bytes()).hexdigest(),
                  benchmark_resolution='1920x1080',packaged_resolution='1280x720 playback proxy',
                  note='Actual model results; packaged MP4s are recompressed playback proxies. Their encode time is excluded from benchmark runtimes.')
    (dest/'source.json').write_text(json.dumps(source,ensure_ascii=False,indent=2)+'\n')
    print(dest)


if __name__=='__main__':main()
