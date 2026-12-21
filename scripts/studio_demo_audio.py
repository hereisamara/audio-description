"""Neural narration and an original, reproducible instrumental demo score.

These are presentation assets, separate from the measured AD pipeline.
Requires kokoro-onnx, NumPy, SciPy, SoundFile and locally downloaded Kokoro
model/voice files. No system speech voice or stock music is used.
"""
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import resample_poly, butter, sosfilt
from scipy.ndimage import uniform_filter1d
import soundfile as sf

RATE=48000


def story():
    return [
        dict(key='hero',title='From video.\nTo spoken context.',minimum=7.0,layout='hero',
             voice='A video tells a story. Audio description makes the visual details part of that story.'),
        dict(key='import',title='Start with the source.',minimum=6.8,layout='import',
             voice='Start with a video. Keep the original soundtrack, and bring every step into one workspace.'),
        dict(key='submit',title='Run it on your compute.',minimum=8.0,layout='submit',
             voice='Choose your compute device and submit a job. Studio shows the active model profile and tracks its progress.'),
        dict(key='runtime',title='Real run.\nRecorded time.',minimum=7.0,layout='runtime',
             voice='The processing wait is skipped here. This CPU run took four minutes, forty-four seconds.'),
        dict(key='overview',title='One workspace. Every stage.',minimum=6.6,layout='overview',
             voice='The finished run brings video, captions, and an inspectable timeline together.'),
        dict(key='timeline',title='Find the right moment.',minimum=9.0,layout='timeline',
             voice='Move through shots and scene groups. Inspect the detected speech gaps to see where narration can fit.'),
        dict(key='evidence',title='Every cue has a trail.',minimum=10.0,layout='evidence',
             voice='Open the selected frame, the prompt, and the model response. You can see the evidence behind each proposed description.'),
        dict(key='editor',title='You make the final edit.',minimum=9.0,layout='editor',
             voice='Review the draft against the picture. Adjust its wording and timing, with the preparation context close at hand.'),
        dict(key='compare',title='Compare the work.',minimum=9.0,layout='compare',
             voice='Compare jobs by elapsed time and model profile. The CPU and GPU runs shown here use different configurations.'),
        dict(key='quality',title='Different checks. Clear meaning.',minimum=9.0,layout='quality',
             voice='Speech overlap, narration fit, and semantic agreement answer different questions. Unmeasured scores stay unmeasured.'),
        dict(key='export',title='Take the result with you.',minimum=7.0,layout='export',
             voice='Export editable subtitles and a video with your chosen audio mix. Then listen to the result.'),
        dict(key='listen',title='Hear the difference.',minimum=4.7,layout='listen',
             voice='Here is the same moment, before and after audio description.'),
        dict(key='before',title='Original soundtrack',minimum=6.8,layout='source',audio=0),
        dict(key='after',title='Generated AD mix',minimum=6.8,layout='source',audio=1),
        dict(key='outro',title='Inspect. Review.\nMake it accessible.',minimum=7.0,layout='outro',
             voice='From source video to reviewable narration. Explore the demo, inspect the evidence, and export.'),
    ]


def prepare_voices(production):
    from kokoro_onnx import Kokoro
    root=production/'edit-v2'
    root.mkdir(exist_ok=True)
    models=production/'voice-models'
    engine=Kokoro(str(models/'kokoro-v1.0.onnx'),str(models/'voices-v1.0.bin'))
    details=[]
    for chapter in story():
        if not chapter.get('voice'):continue
        path=root/(chapter['key']+'-voice.wav')
        samples,rate=engine.create(chapter['voice'],voice='af_heart',speed=.99,
                                   lang='en-us',sentence_pause=.32,clause_pause=.12)
        sf.write(path,samples,rate,subtype='PCM_16')
        details.append({'chapter':chapter['key'],'voice':'af_heart','sample_rate':rate,
                        'seconds':len(samples)/rate,'text':chapter['voice']})
        print('Narration:',chapter['key'],round(len(samples)/rate,2),'s',flush=True)
    (root/'voice-production.json').write_text(json.dumps(details,indent=2)+'\n')


def plan(production):
    chapters=story()
    for chapter in chapters:
        voice=production/'edit-v2'/(chapter['key']+'-voice.wav')
        chapter['duration']=round(max(chapter['minimum'],sf.info(voice).duration+1.25 if voice.exists() else 0)*30)/30
        # Listening examples have clean cuts, with only a short visual dissolve.
        chapter['transition']=.2 if chapter['key'] in {'before','after','outro'} else .42
    cursor=0
    for i,c in enumerate(chapters):
        c['start']=cursor;c['end']=cursor+c['duration']
        cursor=c['end']-chapters[i+1]['transition'] if i+1<len(chapters) else c['end']
    return chapters


def hz(note):return 440*2**((note-69)/12)


def score(seconds):
    """A restrained Rhodes/pad/bass score with soft, humanized percussion."""
    rng=np.random.default_rng(20261221)
    result=np.zeros((int((seconds+5)*RATE),2),dtype=np.float32)
    beat=60/92
    def add(samples,start,level=1,pan=0):
        position=int(start*RATE)
        if position<0:return
        n=min(len(samples),len(result)-position)
        if n<=0:return
        a=np.asarray(samples[:n],dtype=np.float32)*level
        result[position:position+n,0]+=a*np.sqrt((1-pan)/2)
        result[position:position+n,1]+=a*np.sqrt((1+pan)/2)
    chords=[([60,64,67,71,74],36),([57,60,64,67,71],33),
            ([53,57,60,64,67],29),([55,60,62,65,69],31)]
    for bar in range(int(seconds/(4*beat))+3):
        notes,bass=chords[(bar//2)%4]
        start=bar*4*beat
        if bar%2==0:
            t=np.arange(int(6.4*RATE))/RATE
            env=np.minimum(t/.65,1)*np.minimum((6.4-t)/1.8,1)
            for j,note in enumerate(notes):
                pad=(np.sin(2*np.pi*(hz(note)+.22)*t)+.42*np.sin(2*np.pi*(hz(note)-.28)*t))
                add(pad*env,start,.028,(-.6 if j%2 else .6))
        for j,(step,note) in enumerate(zip([.25,1.75,2.5,3.5],[notes[0],notes[2],notes[3],notes[1]])):
            t=np.arange(int(2.3*RATE))/RATE
            mod=1.7*np.sin(2*np.pi*hz(note)*2*t)*np.exp(-3.6*t)
            sound=(np.sin(2*np.pi*hz(note)*t+mod)+.13*np.sin(2*np.pi*hz(note)*3*t))*np.exp(-2.1*t)
            sound*=np.minimum(t/.008,1)
            add(sound,start+step*beat+rng.uniform(-.014,.014),.085*rng.uniform(.87,1.0),(-.35 if j%2 else .35))
        if start>5:
            for step in [0,2.5]:
                t=np.arange(int(.85*RATE))/RATE
                add(np.sin(2*np.pi*hz(bass)*t)*np.minimum(t/.015,1)*np.exp(-4*t),start+step*beat,.18)
            for step in [0,2]:
                t=np.arange(int(.30*RATE))/RATE
                kick=np.sin(2*np.pi*(48*t+2.2*(1-np.exp(-35*t))))*np.exp(-18*t)
                add(kick,start+step*beat,.13)
            for step in [1,3]:
                t=np.arange(int(.075*RATE))/RATE
                noise=rng.normal(0,1,len(t))
                snap=sosfilt(butter(2,[1300,6200],btype='bandpass',fs=RATE,output='sos'),noise)
                add(snap*np.exp(-t*90),start+step*beat,.045,.15)
            for step in np.arange(.5,4,.5):
                t=np.arange(int(.06*RATE))/RATE
                noise=sosfilt(butter(2,6500,btype='highpass',fs=RATE,output='sos'),rng.normal(0,1,len(t)))
                add(noise*np.exp(-t*100),start+step*beat+rng.uniform(-.012,.012),.017,rng.uniform(-.55,.55))
    # Short, dark stereo reflections add depth without a long washed-out tail.
    dry=result.copy()
    for delay,gain in [(.113,.18),(.227,.11),(.347,.075),(.491,.045)]:
        k=int(delay*RATE)
        result[k:]+=dry[:-k,::-1]*gain
    result=sosfilt(butter(2,9000,btype='lowpass',fs=RATE,output='sos'),result,axis=0).astype(np.float32)
    result=result[:int(seconds*RATE)]
    rms=np.sqrt(np.mean(result**2))
    return result*(.037/max(rms,1e-6))


def source_audio(production,result):
    root=production/'edit-v2'
    sounds={}
    for kind in [0,1]:
        path=root/f'source-audio-{kind}.wav'
        subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-ss','18.4',
                        '-i',str(result/'video-ad.mp4'),'-t','6.8','-map',f'0:a:{kind}',
                        '-ar',str(RATE),'-ac','2',str(path)],check=True)
        sounds[kind]=sf.read(path,dtype='float32')[0]
    return sounds


def prepare_mix(production,result,chapters):
    root=production/'edit-v2'
    length=int(np.ceil(chapters[-1]['end']*RATE))
    narration=np.zeros((length,2),dtype=np.float32)
    sources=source_audio(production,result)
    cues=[]
    for chapter in chapters:
        if chapter.get('voice'):
            original=root/(chapter['key']+'-voice.wav')
            normalized=root/(chapter['key']+'-voice-master.wav')
            subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-i',str(original),
                            '-af','loudnorm=I=-17:TP=-2:LRA=7','-ar',str(RATE),'-ac','2',str(normalized)],check=True)
            sound,_=sf.read(normalized,dtype='float32')
            start=int((chapter['start']+.38)*RATE)
            sound=sound[:length-start]
            narration[start:start+len(sound)]+=sound
            cues.append({'start':start/RATE,'end':(start+len(sound))/RATE,'text':chapter['voice']})
        elif chapter['layout']=='source':
            sound=sources[chapter['audio']].copy()
            fade=int(.2*RATE)
            sound[:fade]*=np.linspace(0,1,fade)[:,None]
            sound[-fade:]*=np.linspace(1,0,fade)[:,None]
            start=int(chapter['start']*RATE)
            sound=sound[:length-start]
            narration[start:start+len(sound)]+=sound
            if chapter['key']=='after':
                cues.append({'start':chapter['start']+.469,'end':chapter['start']+6.437,
                    'text':'A hand holds a cluster of small, dark eggs in water, likely from a frog or toad.'})
    music=score(length/RATE)
    envelope=np.sqrt(np.maximum(0,uniform_filter1d(np.mean(narration**2,axis=1),size=int(.10*RATE))))
    duck=1-.52*np.clip(envelope/.055,0,1)
    music*=duck[:,None]
    # Keep the original/AD comparison free of added music and sound effects.
    before=next(c for c in chapters if c['key']=='before')
    after=next(c for c in chapters if c['key']=='after')
    mute=np.ones(length,dtype=np.float32)
    a=int((before['start']-.45)*RATE);b=int((after['end']+.15)*RATE)
    mute[a:b]=0
    ramp=int(.45*RATE)
    mute[a-ramp:a]=np.linspace(1,0,ramp)
    mute[b:b+ramp]=np.linspace(0,1,min(ramp,length-b))
    music*=mute[:,None]
    music[:int(.8*RATE)]*=np.linspace(0,1,int(.8*RATE))[:,None]
    music[-int(1.1*RATE):]*=np.linspace(1,0,int(1.1*RATE))[:,None]
    mixed=narration+music
    rng=np.random.default_rng(914)
    for chapter in chapters:
        if chapter['key'] not in {'import','overview','compare','export','outro'}:continue
        n=int(.24*RATE);t=np.arange(n)/RATE
        air=sosfilt(butter(2,[1000,6200],btype='bandpass',fs=RATE,output='sos'),rng.normal(size=n))
        sound=air*np.sin(np.pi*t/t[-1])**2*.022
        start=int((chapter['start']+.08)*RATE)
        mixed[start:start+n]+=sound[:,None]
    mixed=np.tanh(mixed*1.04)/1.04
    peak=np.max(np.abs(mixed))
    if peak>.88:mixed*=.88/peak
    raw_master=root/'master-raw.wav'
    sf.write(raw_master,mixed,RATE,subtype='PCM_16')
    meter=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-i',str(raw_master),
                          '-af','loudnorm=I=-16:TP=-1.5:LRA=9:print_format=json',
                          '-f','null','-'],capture_output=True,text=True,check=True)
    measured=json.loads(meter.stderr[meter.stderr.rfind('{'):meter.stderr.rfind('}')+1])
    gain_db=min(-16-float(measured['input_i']),-1.5-float(measured['input_tp']))
    mixed*=10**(gain_db/20)
    sf.write(root/'master.wav',mixed,RATE,subtype='PCM_16')
    sf.write(root/'original-instrumental.wav',music,RATE,subtype='PCM_16')
    (root/'soundtrack.json').write_text(json.dumps({'narrator':'Kokoro v1.0 / af_heart / speed 0.99',
        'music':'Original procedural Rhodes, pad, bass and soft-percussion score; seed 20261221; 92 BPM',
        'source_audio':'Actual CPU run, source interval 18.40–25.20 s; original then MMS-TTS AD mix',
        'added_music_muted_between_seconds':[before['start']-.45,after['end']+.15],
        'narration_target_lufs':-17,'master_target_lufs':-16,'master_gain_db':gain_db,
        'measured_raw_lufs':float(measured['input_i']),
        'peak_dbfs':float(20*np.log10(np.max(np.abs(mixed))))},indent=2)+'\n')
    return cues,sources
