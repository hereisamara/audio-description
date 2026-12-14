#!/usr/bin/env python3
"""Transcribe selected.tsv episodes offline and report transparent AD/dialogue counts."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import wave
from pathlib import Path

from youtube_thai_pipeline import MODEL_FILES, export_subtitles, timestamp

ROLES = {'ad', 'dialogue', 'mixed', 'other', 'uncertain'}


def write_tsv(path, rows, fields):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def episodes(dataset):
    result = []
    with (dataset / 'selected.tsv').open(encoding='utf-8') as stream:
        for row in csv.reader(stream, delimiter='\t'):
            if not row:
                continue
            if len(row) != 3 or not row[1].isdigit():
                raise ValueError('selected.tsv must contain ID, duration seconds, title; no header')
            if Path(row[0]).name != row[0] or '/' in row[0] or '\\' in row[0]:
                raise ValueError('Invalid episode ID')
            result.append({'youtube_id': row[0], 'title': row[2]})
    if not result or len({x['youtube_id'] for x in result}) != len(result):
        raise ValueError('Episode IDs must be nonempty and unique')
    for item in result:
        identity = item['youtube_id']
        wav = dataset / 'audio' / f'{identity}.wav'
        video = dataset / 'videos' / f'{identity}.mp4'
        if not video.is_file():
            raise FileNotFoundError(video)
        with wave.open(str(wav), 'rb') as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f'Expected mono 16 kHz PCM16 WAV: {wav}')
            item['audio_seconds'] = stream.getnframes() / 16000
        probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                '-of', 'default=nw=1:nk=1', str(video)],
                               check=True, capture_output=True, text=True)
        item['video_seconds'] = float(probe.stdout.strip())
    return result


def annotations(path):
    if path is None:
        return {}
    labels = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            key = (row['youtube_id'], int(row['cue']))
            if key in labels or row['role'] not in ROLES:
                raise ValueError(f'Duplicate or invalid annotation: {key}')
            labels[key] = row
    return labels


def report(items, output, labels_path):
    labels = annotations(labels_path)
    notes_path = output / 'metadata-notes.json'
    metadata_notes = json.loads(notes_path.read_text(encoding='utf-8')) if notes_path.exists() else {}
    review = []
    rows = []
    seen = set()
    for item in items:
        folder = output / item['youtube_id']
        if not (folder / 'asr-typhoon.json').exists():
            raise ValueError(f'Missing ASR output: {folder}')
        raw = json.loads((folder / 'asr-typhoon.json').read_text(encoding='utf-8'))
        segments = sorted((s for s in raw['segments'] if s['text'].strip()),
                          key=lambda s: (s['start'], s['end'], s['speaker']))
        export_subtitles(folder)
        counts = dict.fromkeys(ROLES, 0)
        subsets = {role: [] for role in ROLES}
        for index, segment in enumerate(segments, 1):
            key = (item['youtube_id'], index)
            seen.add(key)
            label = labels.get(key, {})
            # Bind reviewed annotations to exact text so a rerun cannot silently reuse stale labels.
            if label and label.get('text') != segment['text']:
                raise ValueError(f'Annotation text no longer matches ASR at {key}')
            role = label.get('role', 'uncertain')
            counts[role] += 1
            subsets[role].append(segment)
            review.append({'youtube_id': item['youtube_id'], 'cue': index,
                           'start': segment['start'], 'end': segment['end'],
                           'speaker': segment['speaker'], 'role': role,
                           'review_basis': label.get('review_basis', ''),
                           'notes': label.get('notes', ''), 'text': segment['text']})
        for role, role_segments in subsets.items():
            blocks = [f"{i}\n{timestamp(s['start'])} --> {timestamp(s['end'])}\n"
                      f"[{s['speaker']}] {s['text']}" for i,s in enumerate(role_segments,1)]
            (folder/f'{role}-estimated.srt').write_text(
                '\n\n'.join(blocks)+ ('\n' if blocks else ''),encoding='utf-8')
        summary = json.loads((folder / 'summary.json').read_text())
        row = dict(item, genre='Exercise programme', length_min=round(item['video_seconds']/60, 3),
                   transcript_cues=len(segments), dialogue_segments=counts['dialogue'],
                   estimated_ad_segments=counts['ad'], mixed_segments=counts['mixed'],
                   other_segments=counts['other'], uncertain_segments=counts['uncertain'],
                   annotation_rows=sum((item['youtube_id'], i) in labels for i in range(1,len(segments)+1)),
                   professional_ad_lines_verified='not verified',
                   metadata_note=metadata_notes.get(item['youtube_id'], ''),
                   analysis_seconds=round(sum(summary['runtime_seconds'].values()),3))
        rows.append(row)
    if set(labels) - seen:
        raise ValueError('Annotations contain IDs/cues absent from this run')
    write_tsv(output / 'cue-review.tsv', review,
              ['youtube_id','cue','start','end','speaker','role','review_basis','notes','text'])
    write_tsv(output / 'episode-report.tsv', rows, list(rows[0]))
    totals = {field: sum(r[field] for r in rows) for field in
              ['video_seconds','audio_seconds','transcript_cues','dialogue_segments',
               'estimated_ad_segments','mixed_segments','other_segments','uncertain_segments',
               'annotation_rows','analysis_seconds']}
    (output / 'report.json').write_text(json.dumps({'episodes':rows,'totals':totals},
                                                   ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines = ['# Thai exercise programmes with transcripts', '',
             'Genre: Exercise programme. Durations are measured from the MP4 files.', '',
             'Counts below are ASR transcript chunks classified by review, not manually segmented source-script lines. '
             '“Professional AD lines” remain unverified without audio/reference review. '
             'Mixed passages and uncertain roles are counted separately; speaker clusters alone do not establish roles.', '',
             '| Programme / ID | Length (min) | Dialogue segments | Estimated source AD segments | Mixed | Uncertain | Other |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['title']} / `{row['youtube_id']}` | {row['length_min']:.2f} | "
                     f"{row['dialogue_segments']} | {row['estimated_ad_segments']} | "
                     f"{row['mixed_segments']} | {row['uncertain_segments']} | {row['other_segments']} |")
    lines += [f"| **Total: {len(items)} episodes** | **{totals['video_seconds']/60:.2f}** | "
              f"**{totals['dialogue_segments']}** | **{totals['estimated_ad_segments']}** | "
              f"**{totals['mixed_segments']}** | **{totals['uncertain_segments']}** | **{totals['other_segments']}** |", '',
              f"Total transcript cues: {totals['transcript_cues']}. "
              f"Annotated cue rows: {totals['annotation_rows']}. "
              f"Summed model-stage runtime: {totals['analysis_seconds']:.3f} seconds.", '',
              'See `cue-review.tsv` for each decision, its text, and the review basis. '
              'No CER or diarization error rate is measured without matching ground truth.']
    if metadata_notes:
        lines += ['', '## Dataset metadata checks', '']
        lines += [f'- `{identity}`: {note}' for identity,note in metadata_notes.items()]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(totals,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--models-dir',type=Path,default=Path('models'))
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--stage',choices=['all','report'],default='all')
    p.add_argument('--annotations',type=Path)
    args=p.parse_args()
    args.dataset=args.dataset.resolve(); args.output_dir=args.output_dir.resolve()
    args.models_dir=args.models_dir.resolve()
    items=episodes(args.dataset)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.stage=='all':
        for name in MODEL_FILES:
            if not (args.models_dir/name).is_file():
                raise FileNotFoundError(args.models_dir/name)
        failures=[]
        for n,item in enumerate(items,1):
            identity=item['youtube_id']; folder=args.output_dir/identity
            folder.mkdir(exist_ok=True)
            wav=args.dataset/'audio'/f'{identity}.wav'
            signature={'wav_size':wav.stat().st_size,'wav_mtime_ns':wav.stat().st_mtime_ns,
                       'models_dir':str(args.models_dir),'threads':args.threads}
            stamp=folder/'completed.json'
            if stamp.exists() and json.loads(stamp.read_text())==signature and all(
                (folder/name).exists() for name in ['summary.json','asr-typhoon.json','diarization.json','audio-labels.json']):
                print(f'[{n}/{len(items)}] cached {identity}',flush=True); continue
            print(f'[{n}/{len(items)}] transcribing {identity}: {item["title"]}',flush=True)
            with (folder/'analysis.log').open('w') as log:
                result=subprocess.run([sys.executable,str(Path(__file__).with_name('run_thai_audio_stack.py')),
                                       '--wav',str(wav),'--output-dir',str(folder),
                                       '--models-dir',str(args.models_dir),'--threads',str(args.threads)],
                                      stdout=log,stderr=log)
            if result.returncode:
                failures.append(identity); print(f'FAILED {identity}; see analysis.log',flush=True)
            else:
                stamp.write_text(json.dumps(signature)+'\n')
        if failures:
            raise SystemExit('Incomplete episodes: '+', '.join(failures))
    report(items,args.output_dir,args.annotations)


if __name__=='__main__':
    main()
