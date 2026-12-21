"""Align real screenshots with the recorded frames instead of assuming recorder latency."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def align(root, mode):
    path=root/f'{mode}-markers.json'
    data=json.loads(path.read_text())
    targets=[cv2.resize(cv2.imread(str(root/f'{mode}-{m["name"]}.png')),(240,150)).astype(float)
             for m in data['markers']]
    cap=cv2.VideoCapture(str(root/f'{mode}-raw.webm'))
    fps=cap.get(cv2.CAP_PROP_FPS)
    index=0
    samples=[]
    errors=[]
    while True:
        ok,frame=cap.read()
        if not ok:break
        if index%5==0:
            image=cv2.resize(frame,(240,150)).astype(float)
            samples.append(index/fps)
            errors.append([np.abs(image-target).mean() for target in targets])
        index+=1
    cap.release()
    if not samples:raise ValueError(f'No video frames for {mode}')
    errors=np.array(errors)
    times=np.array(samples)
    matches=[times[errors[:,i]<=errors[:,i].min()+.3] for i in range(len(targets))]
    # Short, distinct holds estimate latency. Repeated views use the nearest
    # matching occurrence, so an export confirmation cannot jump backward.
    offsets=[match[0]-m['time_seconds'] for match,m in zip(matches,data['markers'])
             if match[-1]-match[0]<9]
    offset=float(np.median(offsets))
    for m,match in zip(data['markers'],matches):
        expected=m['time_seconds']+offset
        chosen=match[np.abs(match-expected).argmin()]
        m['video_seconds']=float(chosen+.25)
    data['alignment']='Screenshot-to-recorded-frame mean absolute pixel difference, 240x150, sampled every 5 frames'
    path.write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures',type=Path,required=True)
    parser.add_argument('modes',nargs='*',default=['start','input','cpu'])
    args=parser.parse_args()
    for mode in args.modes:align(args.captures,mode)
