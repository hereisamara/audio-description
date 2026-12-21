"""Render the polished Studio film: real UI, camera moves and animated graphics.

All rendering is local. Narration/music preparation lives in studio_demo_audio.
The UI footage and measured results are never fabricated. Output is a
YouTube-ready H.264/AAC MP4 with chapters and selectable narration captions.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from studio_demo_audio import plan, prepare_mix, prepare_voices

W,H=1920,1080
WHITE='#f3f7fa';MUTED='#a6b6c8';MINT='#86f1c5';LAVENDER='#ada0f3';BG='#0b1119'
FONT='/System/Library/Fonts/Avenir Next.ttc'


def ease(t):
    t=max(0,min(1,t));return 1-(1-t)**3


def smooth(t):
    t=max(0,min(1,t));return t*t*(3-2*t)


@lru_cache(maxsize=48)
def font(size,bold=False):
    return ImageFont.truetype(FONT,size,index=2 if bold else 7)


@lru_cache(maxsize=256)
def sprite(value,size,color,bold):
    f=font(size,bold)
    box=f.getbbox(value)
    im=Image.new('RGBA',(max(1,int(f.getlength(value))+8),size*2),(0,0,0,0))
    ImageDraw.Draw(im).text((3,-box[1]+3),value,font=f,fill=color)
    return im.crop(im.getbbox() or (0,0,1,1))


def text(im,value,xy,size=32,color=WHITE,bold=False,alpha=1):
    if alpha<=0:return
    x,y=xy
    for line in str(value).split('\n'):
        layer=sprite(line,size,color,bold)
        if alpha<.999:
            layer=layer.copy();layer.putalpha(layer.getchannel('A').point(lambda a:int(a*alpha)))
        im.paste(layer,(int(x),int(y)),layer)
        y+=size*1.25


def reveal(im,value,xy,t,delay=0,size=58,color=WHITE,bold=True):
    p=ease((t-delay)/.65)
    text(im,value,(xy[0],xy[1]+(1-p)*26),size,color,bold,p)


def pill(im,label,xy,t=10,delay=0,color=MINT):
    p=ease((t-delay)/.45)
    if p<=0:return
    x,y=xy;y+=(1-p)*18
    width=int(font(22,True).getlength(label))+40
    layer=Image.new('RGBA',(width,48),(0,0,0,0))
    ImageDraw.Draw(layer).rounded_rectangle((0,0,width-1,47),radius=24,fill='#162a2b',outline='#33564e')
    text(layer,label,(20,12),22,color,True)
    if p<1:layer.putalpha(layer.getchannel('A').point(lambda a:int(a*p)))
    im.paste(layer,(int(x),int(y)),layer)


@lru_cache(maxsize=24)
def rounded_mask(w,h,radius):
    mask=Image.new('L',(w,h),0)
    ImageDraw.Draw(mask).rounded_rectangle((0,0,w-1,h-1),radius=radius,fill=255)
    return mask


def panel(im,box,fill='#121c28',outline='#2b3a49',radius=26):
    x,y,w,h=[int(v) for v in box]
    ImageDraw.Draw(im).rounded_rectangle((x,y,x+w,y+h),radius=radius,fill=fill,outline=outline,width=1)


def paste_picture(im,picture,box,crop=None,crop_to=None,p=0,radius=24):
    x,y,w,h=[int(v) for v in box]
    src=np.asarray(picture) if isinstance(picture,Image.Image) else picture
    ih,iw=src.shape[:2]
    if crop is None:crop=(0,0,iw,ih)
    if crop_to is None:crop_to=crop
    rect=np.array(crop)*(1-p)+np.array(crop_to)*p
    cx,cy=rect[0]+rect[2]/2,rect[1]+rect[3]/2
    cw=max(rect[2],rect[3]*w/h);ch=cw*h/w
    if cw>iw:cw=iw;ch=cw*h/w
    if ch>ih:ch=ih;cw=ch*w/h
    cx=np.clip(cx,cw/2,iw-cw/2);cy=np.clip(cy,ch/2,ih-ch/2)
    transform=np.array([[w/cw,0,w/2-cx*w/cw],[0,h/ch,h/2-cy*h/ch]],dtype=np.float32)
    content=cv2.warpAffine(src,transform,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    layer=Image.fromarray(content)
    im.paste(layer,(x,y),rounded_mask(w,h,radius))
    ImageDraw.Draw(im).rounded_rectangle((x,y,x+w,y+h),radius=radius,outline='#334250',width=2)
    return (cx-cw/2,cy-ch/2,cw,ch)


def outline_focus(im,source,viewport,rect,t):
    sx,sy,sw,sh=source;x,y,w,h=viewport;rx,ry,rw,rh=rect
    a=max(x,x+(rx-sx)/sw*w);b=max(y,y+(ry-sy)/sh*h)
    c=min(x+w,x+(rx+rw-sx)/sw*w);d=min(y+h,y+(ry+rh-sy)/sh*h)
    if c<=a or d<=b:return
    strength=int(160+60*math.sin(t*3))
    layer=Image.new('RGBA',(W,H),(0,0,0,0))
    draw=ImageDraw.Draw(layer)
    draw.rounded_rectangle((a,b,c,d),radius=14,outline=(134,241,197,strength),width=3)
    im.paste(layer,(0,0),layer)


class Clip:
    def __init__(self,path,start=0,active=10000):
        self.capture=cv2.VideoCapture(str(path));self.fps=self.capture.get(cv2.CAP_PROP_FPS)
        if not self.fps:raise ValueError(f'Cannot decode {path}')
        self.start=start;self.active=active;self.current=-1;self.last=None
    def frame(self,t):
        target=int((self.start+min(max(0,t),self.active))*self.fps)
        if target==self.current and self.last is not None:return self.last
        if self.current<0 or target<self.current or target-self.current>30:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES,target);self.current=target-1
        while self.current<target:
            ok,frame=self.capture.read()
            if not ok:break
            self.last=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);self.current+=1
        if self.last is None:raise ValueError('Source has no video frame')
        return self.last
    def close(self):self.capture.release()


class Film:
    def __init__(self,production,result,chapters,sounds):
        self.root=production;self.result=result;self.chapters=chapters;self.sounds=sounds
        self.clips={};self.index={c['key']:i for i,c in enumerate(chapters)}
        y,x=np.mgrid[0:H,0:W]
        light=np.exp(-((x-1400)**2/(1300**2)+(y-200)**2/(900**2)))
        rng=np.random.default_rng(81)
        grain=rng.normal(0,.65,(H,W))
        base=np.stack([10+light*6+grain,15+light*12+grain,23+light*15+grain],axis=-1)
        self.background=Image.fromarray(np.clip(base,0,255).astype('uint8'))
        self.catalog=json.loads((Path(__file__).resolve().parents[1]/'docs/benchmarks/results.json').read_text())['jobs']
        self.cpu=next(j for j in self.catalog if j['device']=='cpu')
        decisions=json.loads((self.result/'work/ad-decisions.json').read_text())
        self.saved_egg_description=next(row['description'] for row in decisions if
            row.get('decision')=='AD' and abs(row.get('cue_start',0)-18.869)<.02)
    def raw(self,mode,marker,t,hold=None):
        key=(mode,marker)
        if key not in self.clips:
            meta=json.loads((self.root/'captures'/f'{mode}-markers.json').read_text())['markers']
            index=next(i for i,m in enumerate(meta) if m['name']==marker)
            item=meta[index]
            start=item['video_seconds']
            available=max(.5,meta[index+1]['video_seconds']-start-.25) if index+1<len(meta) else 3.5
            self.clips[key]=Clip(self.root/'captures'/f'{mode}-raw.webm',start,hold or available)
        return self.clips[key].frame(t)
    def source(self,key,t,start=18.4):
        if key not in self.clips:self.clips[key]=Clip(self.result/'original.mp4',start,12)
        return self.clips[key].frame(t)
    def header(self,im,c,t):
        i=self.index[c['key']]
        text(im,'AD  /  REVIEW STUDIO',(76,38),21,MINT,True)
        text(im,f'{i+1:02d}   /   {len(self.chapters):02d}',(1727,38),20,MUTED)
        reveal(im,c['title'].replace('\n',' '),(76,90),t,.05,55)
        draw=ImageDraw.Draw(im)
        draw.line((78,1048,1842,1048),fill='#263643',width=2)
        progress=(c['start']+t)/self.chapters[-1]['end']
        draw.line((78,1048,78+1764*progress,1048),fill=MINT,width=3)
        text(im,'REAL UI CAPTURE  •  MEASURED RESULTS',(80,1022),15,MUTED)
    def ui(self,im,frame,t,box=(80,180,1760,820),crop=None,end=None,duration=7):
        entrance=ease(t/.8)
        box=(box[0]+(1-entrance)*36,box[1]+(1-entrance)*16,box[2],box[3])
        return paste_picture(im,frame,box,crop,end,smooth(t/max(1,duration)),22),box
    def caption(self,im,label,xy,t,delay=0):
        pill(im,label,xy,t,delay)
    def frame(self,c,t):
        im=self.background.copy();d=ImageDraw.Draw(im);layout=c['layout'];duration=c['duration'];p=smooth(t/duration)
        if layout in {'hero','outro'}:
            frame=self.source('hero-video',t,72)
            panel(im,(1020,185,825,700),outline='#36594f',radius=32)
            paste_picture(im,frame,(1032,197,801,676),(250,150,1350,850),(400,180,1100,800),p,26)
            text(im,'AD  /  REVIEW STUDIO',(82,62),24,MINT,True)
            if layout=='hero':
                reveal(im,'From video.',(80,272),t,.1,102)
                reveal(im,'To spoken',(80,400),t,.4,102)
                reveal(im,'context.',(80,528),t,.75,102,MINT)
                reveal(im,'A local workflow you can inspect.',(85,690),t,1.25,32,MUTED,False)
            else:
                reveal(im,'Inspect. Review.',(80,266),t,.15,88)
                reveal(im,'Make it',(80,388),t,.4,88)
                reveal(im,'accessible.',(80,508),t,.7,88,MINT)
                reveal(im,'github.com/hereisamara/audio-description',(85,694),t,1.3,26,MUTED,False)
            for i,label in enumerate(['IMPORT','INSPECT','REVIEW','EXPORT']):
                pill(im,label,(85+i*218,875),t,1.55+i*.16)
            text(im,'Source footage: U.S. Fish & Wildlife Service  •  Synthetic demo narration: Kokoro',(85,1010),17,MUTED)
            return im
        self.header(im,c,t)
        if layout=='import':
            frame=self.raw('input','input-video',t)
            self.ui(im,frame,t,crop=(70,110,1460,780),end=(110,160,1370,710),duration=duration)
            pill(im,'ORIGINAL VIDEO + SOUNDTRACK',(120,912),t,.7)
        elif layout=='submit':
            reveal(im,'Choose a device.',(84,280),t,.2,70)
            reveal(im,'Submit a job.',(84,375),t,.6,70,MINT)
            reveal(im,'Your models. Your compute.',(88,510),t,1.1,31,MUTED,False)
            for i,label in enumerate(['CPU or NVIDIA CUDA','Active model profile','Live job status']):
                pill(im,label,(90,610+i*70),t,1.4+i*.23)
            first=t<duration*.52
            frame=self.raw('input','submitter',t) if first else self.raw('start','real-job-running',t-duration*.52)
            crop=(977,262,526,430) if first else (975,260,540,650)
            source,viewport=self.ui(im,frame,t,(975,190,868,807),crop,crop,duration)
            if first:outline_focus(im,source,viewport,(994,382,490,146),t)
        elif layout=='runtime':
            value=self.cpu['total_seconds']*ease((t-.4)/2.2)
            reveal(im,'PROCESSING TIME',(88,235),t,.2,25,MINT)
            text(im,f'{value:06.2f}',(80,304),138,WHITE,True)
            text(im,'seconds',(88,487),37,MUTED)
            pill(im,'CPU  /  APPLE M3 PRO',(90,591),t,.7)
            reveal(im,'104.78 seconds of source video',(90,690),t,1.1,31,MUTED,False)
            reveal(im,'Processing wait omitted',(90,755),t,1.4,29,MINT,False)
            frame=self.raw('cpu','stage-timings',t)
            self.ui(im,frame,t,(1040,185,804,815),(100,0,880,1000),(110,50,850,930),duration)
        elif layout=='overview':
            frame=self.raw('detail','overview',t)
            self.ui(im,frame,t,crop=(80,125,1460,800),end=(110,190,1370,715),duration=duration)
            for i,(value,label) in enumerate([(11,'SHOTS'),(6,'SCENE GROUPS'),(2,'DELIVERED AD CUES')]):
                delay=.65+i*.23;q=ease((t-delay)/.6)
                if q<=0:continue
                x=1020+i*260
                panel(im,(x,839+(1-q)*20,246,135),fill='#122b2c',outline='#3d7766',radius=20)
                text(im,str(value),(x+20,855+(1-q)*20),49,MINT,True,q)
                text(im,label,(x+20,922+(1-q)*20),16,WHITE,True,q)
        elif layout=='timeline':
            phase=min(2,int(t/(duration/3)));local=t-phase*duration/3
            marker=['shots','scenes','speech-gaps'][phase]
            frame=self.raw('detail',marker,local)
            original=self.source('timeline-'+str(phase),local,14.214)
            paste_picture(im,original,(80,180,1140,440),radius=24)
            panel(im,(1260,180,582,440),fill='#111f2b')
            text(im,'A TIMELINE YOU CAN READ',(1290,211),22,MINT,True)
            for i,(label,desc,color) in enumerate([
                ('Shots','Inspect camera cuts.','#75c5d5'),('Scene groups','See connected shots.','#b3a6f5'),
                ('Speech gaps','Find narration space.',MINT)]):
                active=i==phase;y=278+i*106
                if active:panel(im,(1282,y-10,535,96),fill='#20343c',outline=color,radius=17)
                text(im,label,(1306,y+2),30,color if active else MUTED,True)
                text(im,desc,(1306,y+48),21,WHITE if active else MUTED)
            # Reframe the genuine UI timeline as a wide strip under the source.
            paste_picture(im,frame,(80,650,1760,350),(110,460,860,187),radius=20)
        elif layout=='evidence':
            prompt=t>=duration*.54
            frame=self.raw('detail','model-prompt' if prompt else 'model-response',t-duration*.54 if prompt else t)
            source=self.source('evidence-frame',0,18.719)
            paste_picture(im,source,(80,201,767,455),radius=25)
            pill(im,'SOURCE FRAME  /  00:18.719',(112,588),t,.55)
            reveal(im,'Frame / prompt / response',(88,728),t,1.1,31,MINT)
            reveal(im,'A saved decision you can inspect.',(88,789),t,1.4,27,MUTED,False)
            panel(im,(890,198,955,794),fill='#101b27')
            text(im,'SAVED MODEL EVIDENCE',(920,230),22,MINT,True)
            if prompt:
                self.ui(im,frame,t,(913,286,908,396),(116,130,843,376),(126,150,824,350),duration)
            else:
                self.ui(im,frame,t,(913,286,908,396),(116,0,843,268),(126,28,824,223),duration)
            if t>duration*.75:
                panel(im,(913,286,908,396),fill='#142d31',outline='#467d6c')
                reveal(im,'SAVED DESCRIPTION',(943,323),t-duration*.75,0,23,MINT)
                for i,line in enumerate(textwrap.wrap(self.saved_egg_description,45)):
                    reveal(im,line,(943,382+i*51),t-duration*.75,.15+i*.1,33,WHITE,False)
                pill(im,'Actual model reply / review required',(945,600),t-duration*.75,.45)
            for i,label in enumerate(['Selected visual frame','Dialogue context + prompt','Raw reply + outcome']):
                pill(im,label,(927,733+i*70),t,1.3+i*.25)
        elif layout=='editor':
            context=t>=duration*.63
            frame=self.raw('detail','cue-context' if context else 'cue-editor',t-duration*.63 if context else t)
            source=self.source('editor-source',0,18.869)
            paste_picture(im,source,(80,180,920,820),radius=24)
            reveal(im,'Text. Timing. Context.',(1040,202),t,.3,43)
            crop=(990,423,500,380) if context else (990,375,500,385)
            self.ui(im,frame,t,(1040,293,805,640),crop,crop,duration)
            pill(im,'AI DRAFT  /  HUMAN REVIEW',(1060,956),t,1.2)
        elif layout=='compare':
            frame=self.raw('compare','job-comparison',t)
            source,viewport=self.ui(im,frame,t,crop=(100,100,1400,855),end=(110,180,1380,735),duration=duration)
            if t>1 and t<4.1:outline_focus(im,source,viewport,(112,280,655,280),t)
            elif t>=4.1:outline_focus(im,source,viewport,(120,590,1360,325),t)
            pill(im,'DIFFERENT PROFILES  /  OBSERVATIONAL RESULTS',(112,930),t,.8)
        elif layout=='quality':
            phase=min(2,int(t/(duration/3)));local=t-phase*duration/3
            marker=['overlap-comparison','fit-comparison','accuracy-evidence'][phase]
            frame=self.raw('compare',marker,local)
            self.ui(im,frame,t,(80,180,1760,520),(110,205,1370,430),(115,215,1360,418),duration)
            rows=[('TIMING','0.000 s','Detected speech overlap'),('DELIVERY','2 / 2','TTS candidates delivered'),
                  ('SEMANTICS','Not evaluated','CPU frog: no reference score')]
            for i,(label,value,note) in enumerate(rows):
                x=80+i*600
                panel(im,(x,738,570,242),fill='#11232b',outline=MINT if phase==i else '#30434d')
                text(im,label,(x+27,769),20,MINT,True)
                text(im,value,(x+25,816),46 if i<2 else 36,WHITE,True)
                text(im,note,(x+27,902),22,MUTED)
            text(im,'Separate measures, not a single accuracy %. Ask Dad local judge: 2.4/5, five aligned predictions.',(90,997),18,MUTED)
        elif layout=='export':
            frame=self.raw('cpu','export-mp4',t)
            self.ui(im,frame,t,(975,200,868,794),(980,200,510,600),(985,250,505,520),duration)
            reveal(im,'Subtitles. Audio. Video.',(84,290),t,.2,60)
            for i,(ext,label) in enumerate([('VTT','Editable captions'),('MP4','Selected audio mix')]):
                q=ease((t-.8-i*.7)/.6);y=455+i*185
                if q>0:
                    panel(im,(88,y+(1-q)*20,770,150),fill='#142b2c',outline='#3c7867')
                    text(im,ext,(118,y+27),39,MINT,True,q)
                    text(im,label,(246,y+39),29,WHITE,False,q)
                    ImageDraw.Draw(im).line([(786,y+66),(797,y+77),(822,y+49)],fill=MINT,width=5,joint='curve')
            reveal(im,'Export what you reviewed.',(92,861),t,2.0,30,MUTED,False)
        elif layout=='listen':
            frame=self.source('listen-video',t,20)
            paste_picture(im,frame,(80,180,1760,820),radius=26)
            layer=Image.new('RGBA',(W,H),(0,0,0,0));draw=ImageDraw.Draw(layer)
            draw.rounded_rectangle((320,420,1600,770),radius=36,fill=(9,19,27,235),outline=(112,192,168,240),width=2)
            im.paste(layer,(0,0),layer)
            reveal(im,'Same moment. Two experiences.',(390,474),t,.25,49)
            pill(im,'01  ORIGINAL',(442,602),t,.7)
            pill(im,'02  AUDIO DESCRIPTION',(850,602),t,1.1)
            text(im,'Added demo music stops for the listening comparison.',(445,713),23,MUTED)
        elif layout=='source':
            frame=self.source(c['key'],t,18.4)
            paste_picture(im,frame,(0,0,W,H),radius=0)
            # Readable overlays leave the source visible; no added demo soundtrack.
            layer=Image.new('RGBA',(W,H),(0,0,0,0));draw=ImageDraw.Draw(layer)
            for y in range(230):draw.line((0,y,W,y),fill=(5,12,19,int(230*(1-y/230))))
            for y in range(800,H):draw.line((0,y,W,y),fill=(5,12,19,int(220*(y-800)/(H-800))))
            im.paste(layer,(0,0),layer)
            text(im,c['title'],(75,65),52,MINT if c['audio'] else WHITE,True)
            text(im,'SAME SOURCE INTERVAL  /  18.40–25.20 s',(78,148),23,WHITE)
            if c['audio']:
                pill(im,'ACTUAL GENERATED OUTPUT  /  MMS-TTS',(1070,66),t,.2)
                if .469<=t<=6.437:
                    line='A hand holds a cluster of small, dark eggs in water,\nlikely from a frog or toad.'
                    text(im,line,(180,881),35,WHITE,True)
            else:text(im,'Original soundtrack',(78,916),27,WHITE)
            sound=self.sounds[c['audio']]
            bars=90
            widths=(1700/bars)
            d=ImageDraw.Draw(im)
            for i in range(bars):
                a=int(i*len(sound)/bars);b=int((i+1)*len(sound)/bars)
                energy=np.sqrt(np.mean(sound[a:b]**2))
                height=min(25,3+energy*160)
                x=80+i*widths
                color=MINT if c['audio'] and i/bars<t/duration else '#b6c6cf'
                d.rounded_rectangle((x,1040-height,x+6,1040),radius=3,fill=color)
        return im
    def render(self,t):
        current=[c for c in self.chapters if c['start']<=t<c['end']]
        if not current:return self.frame(self.chapters[-1],self.chapters[-1]['duration']-.01)
        first=current[0]
        frame=self.frame(first,t-first['start'])
        if len(current)>1:
            incoming=current[1]
            blend=smooth((t-incoming['start'])/incoming['transition'])
            frame=Image.blend(frame,self.frame(incoming,t-incoming['start']),blend)
        return frame
    def close(self):
        for clip in self.clips.values():clip.close()


def stamp(t):
    ms=round(t*1000);return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d}.{ms%1000:03d}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production',type=Path,required=True)
    parser.add_argument('--result',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--voices',action='store_true')
    parser.add_argument('--scale',type=float,default=1)
    parser.add_argument('--start',type=float,default=0)
    parser.add_argument('--seconds',type=float)
    parser.add_argument('--stills',action='store_true')
    args=parser.parse_args();root=args.production/'edit-v2';root.mkdir(exist_ok=True)
    if args.voices:prepare_voices(args.production);return
    chapters=plan(args.production)
    cues,sounds=prepare_mix(args.production,args.result,chapters)
    (root/'edit-plan.json').write_text(json.dumps(chapters,indent=2)+'\n')
    film=Film(args.production,args.result,chapters,sounds)
    if args.stills:
        for c in chapters:
            frame=film.frame(c,min(c['duration']-1,2.5))
            frame.save(root/(c['key']+'-review.jpg'),quality=90)
        film.close();print('Review stills:',root);return
    args.output.parent.mkdir(parents=True,exist_ok=True)
    subtitles=args.output.with_suffix('.vtt')
    captions=['WEBVTT','']
    for cue in cues:
        captions+=[f'{stamp(cue["start"])} --> {stamp(cue["end"])}','\n'.join(textwrap.wrap(cue['text'],72)),'']
    subtitles.write_text('\n'.join(captions))
    metadata=root/'film.ffmetadata'
    lines=[';FFMETADATA1','title=AD Review Studio — From video to spoken context',
           'comment=Real UI and measured job data. Synthetic narration: Kokoro af_heart. Original instrumental score.']
    for c in chapters:
        lines+=['[CHAPTER]','TIMEBASE=1/1000',f'START={round(c["start"]*1000)}',
                f'END={round(c["end"]*1000)}','title='+c['title'].replace('\n',' ')]
    metadata.write_text('\n'.join(lines)+'\n')
    width,height=round(W*args.scale/2)*2,round(H*args.scale/2)*2
    duration=min(args.seconds or chapters[-1]['end'],chapters[-1]['end']-args.start)
    command=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s',f'{width}x{height}','-r','30','-i','pipe:0','-ss',str(args.start),'-i',str(root/'master.wav'),
             '-i',str(subtitles),'-i',str(metadata),'-map','0:v','-map','1:a','-map','2:0','-map_metadata','3',
             '-map_chapters','3','-t',str(duration),'-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
             '-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
             '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
             '-c:a','aac','-b:a','192k','-ar','48000','-c:s','mov_text','-metadata:s:s:0','language=eng',
             '-metadata:s:s:0','title=Demo narration','-movflags','+faststart',str(args.output)]
    process=subprocess.Popen(command,stdin=subprocess.PIPE)
    try:
        for n in range(math.ceil(duration*30)):
            frame=film.render(args.start+n/30)
            if args.scale!=1:frame=frame.resize((width,height),Image.Resampling.LANCZOS)
            process.stdin.write(frame.tobytes())
            if n%300==0:print(f'Rendered {n/30:.0f} / {duration:.1f} seconds',flush=True)
        process.stdin.close()
        if process.wait()!=0:raise RuntimeError('FFmpeg encode failed')
    finally:
        film.close()
        if process.poll() is None:process.terminate()
    args.output.with_suffix('.chapters.json').write_text(json.dumps(chapters,indent=2)+'\n')
    print(args.output,flush=True)


if __name__=='__main__':main()
