#!/usr/bin/env python3
"""Split a video folder's ASR into ad-narration.srt and dialogue.srt by speaker ID.

The AD narrator's diarization speaker IDs differ per video, so they are given
explicitly (found by reading the transcript). Writes, in the video folder:
  ad-narration.srt   segments of the narrator speaker IDs
  dialogue.srt       every other nonempty segment
  ad-speakers.json   the IDs used, confidence, note and counts
Speaker labels are kept as in thai.srt. Assignment is per segment: a segment
where diarization merged narration with dialogue goes wholly to one file.

  python scripts/split_ad_narration.py FOLDER --ad SPEAKER_00 [--ad SPEAKER_02]
      [--confidence high|medium|low] [--note TEXT]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def timestamp(seconds):
    ms = round(float(seconds) * 1000)
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    seconds, ms = divmod(ms, 1000)
    return f'{hours:02}:{minutes:02}:{seconds:02},{ms:03}'


def write_srt(path, segments):
    blocks = [f"{i}\n{timestamp(s['start'])} --> {timestamp(s['end'])}\n[{s['speaker']}] {s['text']}"
              for i, s in enumerate(segments, 1)]
    path.write_text('\n\n'.join(blocks) + ('\n' if blocks else ''), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', type=Path)
    p.add_argument('--ad', action='append', required=True, help='Narrator speaker ID; repeat for several')
    p.add_argument('--confidence', choices=['high', 'medium', 'low'], default='medium')
    p.add_argument('--note', default='')
    args = p.parse_args()
    folder = args.folder.expanduser().resolve()
    asr = json.loads((folder / 'asr-typhoon.json').read_text(encoding='utf-8'))
    segments = [s for s in asr['segments'] if s['text'].strip()]
    known = {s['speaker'] for s in segments}
    unknown = sorted(set(args.ad) - known)
    if unknown:
        raise SystemExit(f'Speaker IDs not in this transcript: {", ".join(unknown)}')
    ad = [s for s in segments if s['speaker'] in args.ad]
    dialogue = [s for s in segments if s['speaker'] not in args.ad]
    write_srt(folder / 'ad-narration.srt', ad)
    write_srt(folder / 'dialogue.srt', dialogue)
    seconds = lambda xs: round(sum(s['end'] - s['start'] for s in xs), 1)
    info = {
        'ad_speakers': sorted(args.ad), 'confidence': args.confidence, 'note': args.note,
        'method': 'speaker IDs chosen by description-vs-conversation word scoring and reading samples',
        'ad_segments': len(ad), 'ad_seconds': seconds(ad),
        'dialogue_segments': len(dialogue), 'dialogue_seconds': seconds(dialogue),
    }
    (folder / 'ad-speakers.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"{folder.name}: AD {len(ad)} lines / {info['ad_seconds']} s, dialogue {len(dialogue)} lines / "
          f"{info['dialogue_seconds']} s")


if __name__ == '__main__':
    main()
