#!/usr/bin/env python3
"""Download YouTube URLs and run the local Thai audio stack; no cloud API needed."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
MODEL_FILES = (
    'typhoon-asr-realtime-onnx/encoder.int8.onnx',
    'typhoon-asr-realtime-onnx/decoder.int8.onnx',
    'typhoon-asr-realtime-onnx/joiner.int8.onnx',
    'typhoon-asr-realtime-onnx/tokens.txt',
    'sherpa-diarization/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx',
    'sherpa-diarization/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx',
    'yamnet-onnx/yamnetonnx/yamnet.onnx',
)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--url', action='append', help='Repeat for multiple YouTube links')
    source.add_argument('--links-file', type=Path, help='One YouTube URL per line; # comments allowed')
    source.add_argument('--input', type=Path, help='Existing local video for offline testing')
    source.add_argument('--manifest', type=Path, help='Resume a downloaded batch')
    p.add_argument('--stage', choices=['all', 'download', 'analyze'], default='all')
    p.add_argument('--output-dir', type=Path, default=REPO / 'outputs/youtube-thai')
    p.add_argument('--models-dir', type=Path, default=REPO / 'models')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--max-height', type=int, default=720)
    p.add_argument('--ffmpeg', help='Explicit FFmpeg executable path')
    p.add_argument('--force', action='store_true', help='Re-run completed analysis')
    return p.parse_args()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def validate_url(url):
    parsed = urlparse(url)
    if parsed.scheme != 'https' or parsed.hostname not in {
        'youtube.com', 'www.youtube.com', 'm.youtube.com', 'youtu.be', 'music.youtube.com'
    }:
        raise ValueError(f'Expected an HTTPS YouTube video URL: {url}')
    return url


def ffmpeg_executable(explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f'FFmpeg executable does not exist: {path}')
        return str(path)
    path = shutil.which('ffmpeg')
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise ValueError('Install FFmpeg or pass --ffmpeg /path/to/ffmpeg')


def download(item, folder, args, ffmpeg):
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
           '--no-progress', '--quiet', '--no-overwrites', '--write-info-json',
           '--socket-timeout', '30', '--retries', '3', '--fragment-retries', '3',
           '--format', f'bv*[height<={args.max_height}]+ba/b[height<={args.max_height}]',
           '--merge-output-format', 'mkv', '--ffmpeg-location', ffmpeg,
           '--output', str(folder / 'source.%(ext)s'),
           '--print', 'after_move:filepath', '--', item['url']]
    started = time.perf_counter()
    result = subprocess.run(cmd, text=True, capture_output=True)
    (folder / 'download.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'yt-dlp failed; see {folder / "download.log"}')
    paths = [Path(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    if len(paths) != 1 or not paths[0].is_file():
        raise RuntimeError('yt-dlp did not return exactly one downloaded video')
    item.update(video=str(paths[0].resolve()), download_seconds=round(time.perf_counter()-started, 3))
    info = folder / 'source.info.json'
    if info.exists():
        metadata = json.loads(info.read_text(encoding='utf-8'))
        item.update(title=metadata.get('title'), youtube_id=metadata.get('id'))


def timestamp(seconds):
    ms = round(float(seconds) * 1000)
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    seconds, ms = divmod(ms, 1000)
    return f'{hours:02}:{minutes:02}:{seconds:02},{ms:03}'


def export_subtitles(folder):
    asr = json.loads((folder / 'asr-typhoon.json').read_text(encoding='utf-8'))
    segments = sorted((s for s in asr['segments'] if s['text'].strip()),
                      key=lambda s: (s['start'], s['end'], s['speaker']))
    blocks = [f"{i}\n{timestamp(s['start'])} --> {timestamp(s['end'])}\n"
              f"[{s['speaker']}] {s['text']}" for i, s in enumerate(segments, 1)]
    (folder / 'thai.srt').write_text('\n\n'.join(blocks) + '\n', encoding='utf-8')
    (folder / 'transcript-thai.txt').write_text(
        '\n'.join(f"[{timestamp(s['start'])}] {s['speaker']}: {s['text']}" for s in segments)+'\n',
        encoding='utf-8')


def analyze(item, folder, args, ffmpeg):
    folder.mkdir(parents=True, exist_ok=True)
    video = Path(item['video'])
    if not video.is_file():
        raise ValueError(f'Input video is missing: {video}')
    missing = [str(args.models_dir / p) for p in MODEL_FILES if not (args.models_dir / p).is_file()]
    if missing:
        raise ValueError('Missing staged models: ' + ', '.join(missing))
    wav = folder / 'analysis-16k.wav'
    with (folder / 'analysis.log').open('w', encoding='utf-8') as log:
        subprocess.run([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
                        '-i', str(video), '-vn', '-ac', '1', '-ar', '16000',
                        '-c:a', 'pcm_s16le', str(wav)], check=True, stdout=log, stderr=log)
        subprocess.run([sys.executable, str(REPO / 'scripts/run_thai_audio_stack.py'),
                        '--wav', str(wav), '--output-dir', str(folder),
                        '--models-dir', str(args.models_dir), '--threads', str(args.threads)],
                       check=True, stdout=log, stderr=log)
    export_subtitles(folder)
    item['summary'] = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    # This exact reproducible intermediate belongs to this run; retain on failure for diagnosis.
    wav.unlink()


def main():
    args = arguments()
    if args.threads < 1 or args.max_height < 1:
        raise ValueError('Threads and max-height must be positive')
    args.output_dir = args.output_dir.expanduser().resolve()
    args.models_dir = args.models_dir.expanduser().resolve()
    ffmpeg = ffmpeg_executable(args.ffmpeg)
    if args.manifest:
        manifest_path = args.manifest.expanduser().resolve()
        data = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / 'manifest.json'
        if manifest_path.exists():
            raise ValueError(f'Batch already exists; resume with --manifest {manifest_path}')
        if args.input:
            inputs = [{'video': str(args.input.expanduser().resolve()), 'key': 'local-video'}]
        else:
            urls = args.url or [line.strip() for line in args.links_file.read_text(encoding='utf-8').splitlines()
                                if line.strip() and not line.lstrip().startswith('#')]
            urls = list(dict.fromkeys(validate_url(url) for url in urls))
            if not urls:
                raise ValueError('No video URLs provided')
            inputs = [{'url': url, 'key': hashlib.sha256(url.encode()).hexdigest()[:16]} for url in urls]
        data = {'version': 1, 'items': inputs}
        for item in inputs:
            item.update(folder=str(args.output_dir / item['key']), status='pending')
        write_json(manifest_path, data)
    if args.stage == 'analyze' and any(not item.get('video') for item in data['items']):
        raise ValueError('Download all videos first using --manifest ... --stage download')
    failures = 0
    for item in data['items']:
        folder = Path(item['folder'])
        if item['status'] == 'complete' and not args.force and (folder / 'thai.srt').exists():
            print(f"Skipping completed item: {item['key']}", flush=True)
            continue
        try:
            item.pop('error', None)
            if args.stage != 'analyze' and not (item.get('video') and Path(item['video']).is_file()):
                if 'url' not in item:
                    raise ValueError('Local input video does not exist')
                item['status'] = 'downloading'
                write_json(manifest_path, data)
                download(item, folder, args, ffmpeg)
            item['status'] = 'downloaded'
            write_json(manifest_path, data)
            if args.stage != 'download':
                item['status'] = 'analyzing'
                write_json(manifest_path, data)
                analyze(item, folder, args, ffmpeg)
                item['status'] = 'complete'
            print(f"{item['status']}: {folder}", flush=True)
        except Exception as exc:
            failures += 1
            item.update(status='failed', error=str(exc))
            print(f"Failed {item['key']}: {exc}", file=sys.stderr, flush=True)
        write_json(manifest_path, data)
    print(f'Manifest: {manifest_path}', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
