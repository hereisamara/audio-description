"""Edit real Studio captures into a chaptered, narrated 1080p demo.

Requires FFmpeg, Pillow, macOS say, and the captures produced by
capture_studio_demo.mjs. Model waiting is omitted explicitly; no results are
mocked. Use --prepare-voices before rendering, with access to macOS speech.
"""
import argparse
import json
from pathlib import Path
import subprocess
import textwrap

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BG, WHITE, MUTED, MINT = '#0c1016', '#f1f5fa', '#a4b3c6', '#8ef2c5'
FONT = Path('/System/Library/Fonts/Supplemental')


def run(args):
    subprocess.run([str(a) for a in args], check=True)


def font(size, bold=False):
    return ImageFont.truetype(str(FONT / ('Arial Bold.ttf' if bold else 'Arial.ttf')), size)


def wrapped(draw, text, xy, size, width, color=WHITE, bold=False, spacing=10):
    x, y = xy
    words, line = text.split(), ''
    lines = []
    for word in words:
        candidate = (line + ' ' + word).strip()
        if line and draw.textlength(candidate, font=font(size, bold)) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    for line in lines:
        draw.text((x, y), line, font=font(size, bold), fill=color)
        y += size + spacing
    return y


def chapters():
    # The numbered workflow is the actual Mac CPU job from import to export.
    return [
        dict(key='intro', title='Video to audio description.', seconds=7, card=True,
             subtitle='AD REVIEW STUDIO', detail='An inspectable, local workflow',
             voice='From a video to an audio described experience. Review every stage in A D Review Studio.'),
        dict(key='input', title='Start with a video', seconds=6, mode='input', marker='input-video',
             detail='Import an MP4.\nPreview the source.\nKeep its soundtrack.',
             voice='Import a video. Studio keeps the original soundtrack available for comparison.'),
        dict(key='submit', title='Submit a job', seconds=6, mode='input', marker='submitter',
             detail='Choose CPU or CUDA.\nSee the active profile.\nStart processing.',
             voice='Choose the compute device, inspect the available model profile, and submit a real job.'),
        dict(key='running', title='Follow the job', seconds=5, mode='start', marker='real-job-running',
             detail='A real submitted job.\nStatus and job history.\nResults open on completion.',
             voice='Track the submitted job, then open its completed results.'),
        dict(key='elapsed', title='284.16 seconds', seconds=5, card=True,
             subtitle='PROCESSING WAIT OMITTED', detail='104.78-second input • Mac CPU\nMeasured pipeline time; upload excluded',
             voice='The processing wait is omitted here. This CPU run took two hundred eighty four seconds.'),
        dict(key='overview', title='Open the result', seconds=6, mode='cpu', marker='overview',
             detail='11 shots.\n6 scene groups.\n2 delivered AD cues.',
             voice='The result opens with the source, the generated track, captions, and an inspectable timeline.'),
        dict(key='shots', title='Inspect shots', seconds=6, mode='cpu', marker='shots',
             detail='Seek to each cut.\nInspect its source frame.\nCheck boundary evidence.',
             voice='Inspect detected shot boundaries. Each marker seeks to its source frame.'),
        dict(key='scenes', title='Review scenes', seconds=6, mode='cpu', marker='scenes',
             detail='Shots become scene groups.\nVisual, audio and text cues.\nLightweight segmentation.',
             voice='Scene groups combine shots using visual, audio, and transcript cues.'),
        dict(key='gaps', title='Find narration space', seconds=6, mode='cpu', marker='speech-gaps',
             detail='Inspect dialogue.\nReview detected speech.\nCheck narration gaps.',
             voice='Dialogue intervals define narration gaps. Review them against the source before accepting timing.'),
        dict(key='evidence', title='See model inputs', seconds=6, mode='cpu', marker='visual-evidence',
             detail='Selected visual frames.\nTimestamped evidence.\nInspect the decision.',
             voice='Open a visual marker to inspect the evidence behind a proposed description.'),
        dict(key='response', title='Read the response', seconds=6, mode='cpu', marker='model-response',
             detail='Stored prompt and reply.\nEvent and frame references.\nAD or WAIT decisions.',
             voice='Review the stored model response, event timing, and the decision to describe or wait.'),
        dict(key='editor', title='Review every cue', seconds=6, mode='cpu', marker='cue-editor',
             detail='Edit text and timing.\nCheck visible facts.\nGenerated wording needs review.',
             voice='Review each cue against the visible action. Generated wording still needs human review.'),
        dict(key='context', title='Inspect the context', seconds=6, mode='cpu', marker='cue-context',
             detail='Local dialogue context.\nCue preparation record.\nFallbacks stay visible.',
             voice='Inspect the context used for cue preparation. Fallback wording stays visible in the record.'),
        dict(key='timing', title='Measure each stage', seconds=6, mode='cpu', marker='stage-timings',
             detail='Elapsed time by stage.\nCPU or CUDA recorded.\nStored JSON artifacts.',
             voice='Inspect elapsed time by stage, with the device and saved processing artifacts available.'),
        dict(key='compare', title='Compare jobs', seconds=8, mode='compare', marker='job-comparison',
             detail='Stacked runtime plots.\nModels beside every run.\nDifferent profiles; observational results.',
             voice='Compare measured processing time across jobs. These runs use different models and hardware, so they are observational results.'),
        dict(key='quality', title='Keep scores honest', seconds=10, mode='compare', marker='overlap-comparison', capture_seconds=10,
             detail='Semantic judge score.\nDetected overlap and TTS fit.\nMissing scores: not evaluated.',
             voice='Quality measurements stay separate. Jobs without a reference evaluation are marked not evaluated. A judge score is not percentage accuracy.'),
        dict(key='export', title='Export the result', seconds=6, mode='cpu', marker='export-mp4',
             detail='Editable subtitle files.\nMP4 with the selected mix.\nPipeline also saves dual audio.',
             voice='Export subtitles or an M P four with the selected audio mix and editable subtitle tracks.'),
        dict(key='before', title='Original soundtrack', seconds=7, source=True, audio=0,
             detail='Same source interval.\n18.40 to 25.40 seconds.\nListen before AD is added.'),
        dict(key='after', title='Generated AD mix', seconds=7, source=True, audio=1,
             detail='Same source interval.\nGenerated CPU result.\nWording requires review.'),
        dict(key='outro', title='Inspect. Review. Export.', seconds=7, card=True,
             subtitle='AD REVIEW STUDIO', detail='Local processing • Traceable evidence • Measured results\ngithub.com/hereisamara/audio-description',
             voice='Run locally, review the evidence, and export an accessible video. Find the walkthrough and measured results in the repository.'),
    ]


def make_overlay(chapter, index, count, output):
    card = chapter.get('card')
    im = Image.new('RGBA', (W, H), BG if card else (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if card:
        for x in range(1150, 2000, 70):
            d.line((x, 0, x - 320, H), fill='#17232a', width=2)
        d.rounded_rectangle((1160, 208, 1804, 850), radius=36, outline='#2d5149', width=2)
        for y, label in [(270, '01   VIDEO + AUDIO'), (402, '02   SHOTS + SCENES'),
                         (534, '03   EVIDENCE + CUES'), (666, '04   SELECTABLE AD')]:
            d.text((1210, y), label, fill=MINT, font=font(28, True))
        d.text((86, 160), chapter.get('subtitle', ''), fill=MINT, font=font(24, True))
        y = wrapped(d, chapter['title'], (80, 260), 92, 1040, bold=True, spacing=16)
        wrapped(d, chapter['detail'], (86, y + 64), 29, 1000, MUTED, spacing=15)
        d.line((86, 944, 1834, 944), fill='#34444e', width=2)
        d.text((86, 976), 'REAL CAPTURE  /  LOCAL INFERENCE  /  HUMAN REVIEW REQUIRED', font=font(21), fill=MUTED)
    else:
        d.rectangle((0, 0, 352, H), fill=BG)
        d.rectangle((352, 0, W, 100), fill=BG)
        d.rectangle((352, 1050, W, H), fill=BG)
        d.text((48, 36), 'AD REVIEW STUDIO', font=font(23, True), fill=WHITE)
        d.text((376, 38), 'VIDEO → EVIDENCE → AUDIO DESCRIPTION', font=font(21), fill=MUTED)
        d.text((1734, 38), f'{index:02d} / {count:02d}', font=font(22), fill=MINT)
        d.text((48, 166), f'{index:02d}  /  WORKFLOW', font=font(20, True), fill=MINT)
        y = wrapped(d, chapter['title'], (46, 220), 43, 270, bold=True, spacing=9)
        for line in chapter['detail'].splitlines():
            y = wrapped(d, line, (48, y + 36), 23, 260, MUTED, spacing=8)
        d.line((48, 885, 300, 885), fill='#34444e', width=2)
        wrapped(d, 'Oregon spotted frog\n104.78-second input\nMac CPU demo', (48, 910), 18, 270, MUTED, spacing=8)
        d.text((376, 1058), 'U.S. Fish & Wildlife Service · Public-domain source · Demo voiceover: macOS Samantha', font=font(14), fill=MUTED)
    im.save(output)


def probe_duration(path):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                         '-of', 'default=nw=1:nk=1', str(path)], text=True))


def stamp(t):
    ms = round(t * 1000)
    return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d}.{ms%1000:03d}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--production', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True, help='The actual CPU job directory')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-voices', action='store_true')
    args = p.parse_args()
    edit = args.production / 'edit'
    edit.mkdir(exist_ok=True)
    items = chapters()
    if args.prepare_voices:
        for c in items:
            if c.get('voice'):
                run(['/usr/bin/say', '-v', 'Samantha', '-r', '180', '-o', edit / (c['key'] + '.aiff'), c['voice']])
        return
    paths, metadata, captions = [], [], ['WEBVTT', '']
    cursor = 0
    for i, c in enumerate(items, 1):
        overlay = edit / (c['key'] + '.png')
        make_overlay(c, i, len(items), overlay)
        segment = edit / (c['key'] + '.mp4')
        duration = c['seconds']
        paths.append(segment)
        metadata.append({'chapter': c['title'], 'start_seconds': cursor, 'end_seconds': cursor + duration,
                         'capture': c.get('mode'), 'marker': c.get('marker'), 'voiceover': c.get('voice')})
        if c.get('voice'):
            captions += [f'{stamp(cursor+.15)} --> {stamp(cursor+duration-.15)}',
                         '\n'.join(textwrap.wrap(c['voice'], 78)), '']
        if c['key'] == 'after':
            captions += [f'{stamp(cursor+.469)} --> {stamp(cursor+6.437)}',
                         'A hand holds a cluster of small, dark eggs in water, likely from a frog or toad.', '']
        cursor += duration
        cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y']
        if c.get('card'):
            cmd += ['-loop', '1', '-i', overlay]
            visual = '[0:v]format=yuv420p[v0]'
        elif c.get('source'):
            cmd += ['-ss', '18.4', '-i', args.result / 'video-ad.mp4', '-loop', '1', '-i', overlay]
            visual = ('[0:v]scale=1520:950:force_original_aspect_ratio=decrease,pad=1520:950:(ow-iw)/2:(oh-ih)/2:color=0x0c1016[src];'
                      'color=c=0x0c1016:s=1920x1080:r=30[bg];[bg][src]overlay=352:100[body];[body][1:v]overlay=0:0[v0]')
        else:
            capture = args.production / 'captures' / (c['mode'] + '-raw.webm')
            recorded = json.loads((args.production / 'captures' / (c['mode'] + '-markers.json')).read_text())
            markers = recorded['markers']
            mark = next(x for x in markers if x['name'] == c['marker'])
            # Playwright starts recording before page navigation/capabilities.
            # Align the UI clock to the recording, including legacy captures.
            last_hold = 6.5 if c['mode'] == 'cpu' else 5.5 if c['mode'] == 'input' else 4
            relative_end = recorded.get('end_seconds', markers[-1]['time_seconds'] + last_hold + .15)
            lead_in = probe_duration(capture) - relative_end
            start = mark.get('video_seconds', mark['time_seconds'] + lead_in + .35)
            following = next((x['time_seconds'] for x in markers if x['time_seconds'] > mark['time_seconds']), start + 4)
            active = c.get('capture_seconds', max(1, min(duration, following - mark['time_seconds'] - .7)))
            cmd += ['-ss', str(start), '-t', str(active), '-i', capture,
                    '-loop', '1', '-i', overlay]
            visual = (f'[0:v]scale=1520:950,tpad=stop_mode=clone:stop_duration={duration}[src];'
                      'color=c=0x0c1016:s=1920x1080:r=30[bg];[bg][src]overlay=352:100[body];[body][1:v]overlay=0:0[v0]')
        if c.get('source'):
            audio = f'[0:a:{c["audio"]}]apad,atrim=0:{duration},afade=t=in:d=0.08,afade=t=out:st={duration-.12}:d=0.12[a]'
        elif c.get('voice'):
            voice = edit / (c['key'] + '.aiff')
            if not voice.exists() or probe_duration(voice) < .2:
                raise ValueError(f'Missing speech audio: run --prepare-voices first ({voice})')
            audio_index = 1 if c.get('card') else 2
            cmd += ['-i', voice]
            speed = max(1, probe_duration(voice) / (duration - .5))
            audio = (f'[{audio_index}:a]atempo={speed:.5f},loudnorm=I=-18:TP=-2:LRA=7,adelay=150|150,'
                     f'apad,atrim=0:{duration},afade=t=out:st={duration-.12}:d=0.12[a]')
        else:
            raise ValueError('Every chapter needs voiceover or a source soundtrack')
        cmd += ['-filter_complex', visual + f';[v0]fps=30,fade=t=in:d=0.16,fade=t=out:st={duration-.16}:d=0.16[v];' + audio,
                '-map', '[v]', '-map', '[a]', '-t', str(duration), '-c:v', 'libx264', '-preset', 'fast', '-crf', '22',
                '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-ar', '48000', '-ac', '2', '-movflags', '+faststart', segment]
        run(cmd)
        print(f'{i}/{len(items)} {c["title"]}', flush=True)
    concat = edit / 'concat.txt'
    concat.write_text(''.join("file '" + str(path) + "'\n" for path in paths))
    subtitles = args.output.with_suffix('.vtt')
    subtitles.parent.mkdir(parents=True, exist_ok=True)
    subtitles.write_text('\n'.join(captions))
    chapters_file = edit / 'chapters.ffmetadata'
    chapter_lines = [';FFMETADATA1', 'title=AD Review Studio — video to audio description',
                     'comment=Real CPU job, human review required. Historical GPU comparisons use different profiles.']
    for item in metadata:
        chapter_lines += ['[CHAPTER]', 'TIMEBASE=1/1000', f'START={round(item["start_seconds"]*1000)}',
                          f'END={round(item["end_seconds"]*1000)}', 'title=' + item['chapter']]
    chapters_file.write_text('\n'.join(chapter_lines) + '\n')
    run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', concat,
         '-i', subtitles, '-i', chapters_file, '-map', '0:v', '-map', '0:a', '-map', '1:0', '-map_metadata', '2', '-map_chapters', '2',
         '-c:v', 'copy', '-c:a', 'copy', '-c:s', 'mov_text', '-metadata:s:s:0', 'language=eng',
         '-metadata:s:s:0', 'title=Demo narration', '-movflags', '+faststart', args.output])
    args.output.with_suffix('.chapters.json').write_text(json.dumps(metadata, indent=2) + '\n')
    run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y', '-ss', '36', '-i', args.output,
         '-frames:v', '1', args.output.with_name('studio-demo-poster.jpg')])
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
