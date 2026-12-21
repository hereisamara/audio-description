# YouTube to Thai subtitles on Mac and Lanta

`scripts/youtube_thai_pipeline.py` accepts one or more HTTPS YouTube video
links, downloads each video at up to 720p, extracts mono 16 kHz audio, runs
Typhoon ASR, sherpa-ONNX speaker diarization and YAMNet, and exports Thai SRT.
No GPU or hosted model API is needed. Playlists are disabled; supply each
video link individually. A URL containing a playlist parameter still selects
only that video.

## Environment and assets

Create the environment on an internet-enabled node:

```bash
module load Mamba/23.11.0-0  # Lanta only
conda env create -f environment-thai-audio.yml
conda activate thai-audio
python -m yt_dlp --version
ffmpeg -version
deno --version
```

Stage the same seven model files used by the Mac test under `models/`:

```text
typhoon-asr-realtime-onnx/{encoder.int8.onnx,decoder.int8.onnx,joiner.int8.onnx,tokens.txt}
sherpa-diarization/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx
sherpa-diarization/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
yamnet-onnx/yamnetonnx/yamnet.onnx
```

Copy these existing local assets to shared Lanta storage. Do not copy the Mac
Python environment to Linux; recreate it from the YAML. The workflow validates
model paths before analysis. The YouTube downloader changes frequently; keep
`yt-dlp[default]` current in the Python 3.11 environment. Deno supports YouTube
JavaScript challenge handling in current yt-dlp releases.

## Local test with a link

From the repository root in the environment:

```bash
python scripts/youtube_thai_pipeline.py \
  --url 'https://www.youtube.com/watch?v=VIDEO_ID' \
  --output-dir outputs/youtube-local
```

Repeat `--url` for several links, or use `--links-file links.txt` with one URL
per line. Blank lines and lines starting with `#` are ignored. Each unique URL
gets a stable folder key. Supply a fresh output directory for a new batch.
Resume an existing batch with `--manifest`; completed items are skipped:

```bash
python scripts/youtube_thai_pipeline.py \
  --manifest "$PWD/outputs/youtube-local/manifest.json"
```

`--force` re-runs completed analysis. A failed video is recorded in the
manifest and other items continue; any failures produce exit status 1. Inspect
`download.log` or `analysis.log` in the affected video folder before retrying.
The downloader uses yt-dlp's normal public access and reports site errors in
the log. It does not automatically use browser cookies or credentials.

## Lanta: download, then submit offline analysis

Run the download stage on the internet-enabled transfer node, storing outputs
on storage accessible to compute nodes. Use the absolute repository path in
`REPO_DIR` if submitting from somewhere else.

```bash
conda activate thai-audio
python scripts/youtube_thai_pipeline.py \
  --links-file links.txt --stage download \
  --output-dir "$PWD/outputs/youtube-batch"

sbatch -A YOUR_ACCOUNT -p compute \
  scripts/submit_lanta_thai_audio.sh \
  "$PWD/outputs/youtube-batch/manifest.json"
```

Choose the account and partition assigned to you. The job requests four CPU
cores, 8 GB RAM, and two hours; adjust these for long videos/batches. Analysis
runs in Slurm with local models, with no downloads. The manifest stores
absolute paths, so downloads and analysis must see the same shared mount. If
moving a local batch to Lanta, create a new manifest there or update the stored
paths. The pipeline holds a video's decoded audio in memory, so multi-hour
videos may need more memory. Run only one writer per manifest/output folder.

## Offline local input test

```bash
python scripts/youtube_thai_pipeline.py \
  --input '/absolute/path/to/video.mp4' \
  --output-dir outputs/local-video-test
```

FFmpeg is resolved from PATH or `imageio_ffmpeg` when installed. You can also
pass `--ffmpeg /absolute/path/to/ffmpeg`.

## Outputs for each video

- Downloaded `source.*` video, metadata JSON and download log for URL inputs.
- `asr-typhoon.json` and `diarization.json`: Thai text, speaker IDs and timing.
- `thai.srt` and `transcript-thai.txt`: nonempty ASR segments with speaker IDs.
- `audio-labels.json`: independent, potentially overlapping speech/music scores.
- `summary.json` and `analysis.log`: runtimes and model output statistics.

The temporary analysis WAV is removed after successful analysis and retained
if analysis fails. Source videos and result files remain. Cue timing follows
diarization chunks, including overlaps and long cues. These are draft
subtitles; speaker clusters are not verified people or narrator/presenter
roles. No accuracy score is computed without a matching reference.

English translation is a separate step. The existing
`scripts/export_bilingual_srt.py` accepts an English translations JSON for an
ASR result; its role labels are specific to the earlier exercise test. This
batch pipeline automatically exports neutral Thai subtitles only. The earlier
English translations were produced during review and are not a deployed
offline translation model.

Sources: [yt-dlp documentation](https://github.com/yt-dlp/yt-dlp),
[Lanta overview and Slurm guidance](https://thaisc.atlassian.net/wiki/spaces/LANTA/pages/733085704/LANTA+overview).
