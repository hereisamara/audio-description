"""Create a compact, silent README showcase from the actual edited demo."""
import argparse
from pathlib import Path
import subprocess


# Seconds in the published 110.51-second film. Skip narration-only pauses.
WINDOWS=[(7.3,2.0),(14.2,2.0),(35.2,2.1),(45.2,2.0),
         (55.6,2.1),(61.6,2.1),(79.0,2.0)]


def render(video,output,width,fps,colors):
    args=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y']
    for start,duration in WINDOWS:
        args+=['-ss',str(start),'-t',str(duration),'-i',str(video)]
    filters=[]
    for i in range(len(WINDOWS)):
        filters.append(f'[{i}:v]fps={fps},scale={width}:-2:flags=lanczos,setsar=1,setpts=PTS-STARTPTS[v{i}]')
    inputs=''.join(f'[v{i}]' for i in range(len(WINDOWS)))
    filters+=[f'{inputs}concat=n={len(WINDOWS)}:v=1:a=0,split[palette_source][frames]',
              f'[palette_source]palettegen=max_colors={colors}:reserve_transparent=1:stats_mode=diff[palette]',
              '[frames][palette]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle[gif]']
    args+=['-filter_complex',';'.join(filters),'-map','[gif]','-an','-loop','0',str(output)]
    subprocess.run(args,check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('docs/assets/studio-showcase.gif'))
    parser.add_argument('--max-bytes',type=int,default=5_000_000)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for width,fps,colors in [(960,10,192),(896,10,160),(800,9,128)]:
        render(args.video,args.output,width,fps,colors)
        size=args.output.stat().st_size
        print(f'{width}px / {fps} fps / {colors} colors: {size:,} bytes',flush=True)
        if size<=args.max_bytes:break
    if args.output.stat().st_size>args.max_bytes:
        raise ValueError('GIF exceeds the requested size budget; shorten the showcase windows.')


if __name__=='__main__':main()
