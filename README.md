# AD Review Studio

A research prototype for generating and reviewing a selectable audio
description track from video. Submit CPU or CUDA jobs, inspect shots, scenes,
model evidence and cue timing, then export the result. The core AD pipeline
runs offline with locally staged checkpoints and supports Lanta deployment.

For a chronological record of experiments, results, failures, and next
decisions, see [`docs/experiment-progress-record.md`](docs/experiment-progress-record.md).

Large inputs, model checkpoints, and routine generated outputs are excluded
from Git. A small attributed showcase is included so the UI can be explored
without downloading model weights.

For YouTube links → Thai ASR, speaker turns, music labels, and SRT, see the
[Mac and Lanta batch pipeline guide](docs/youtube-thai-pipeline.md).

## Local Studio

[![Watch the narrated Studio demo](docs/assets/studio-demo-poster.jpg)](docs/assets/studio-demo.mp4)

[Watch the narrated demo · 2 min 8 s, 1080p](docs/assets/studio-demo.mp4) ·
[Demo captions](docs/assets/studio-demo.vtt) ·
[Walkthrough and chapter guide](docs/studio-showcase.md)

The demo follows a real CPU job from video upload and **Submit a job** through
shots, scene groups, detected speech gaps, visual model evidence, cue review,
job comparisons, subtitle export, and MP4 export. It ends with the same source
interval before and after generated AD. Processing waits are explicitly omitted.

Try the completed example with Python 3.10+ and FFmpeg/ffprobe on PATH:

```bash
python -m demo_app.server --example examples/studio-showcase
```

Open [Studio on localhost](http://127.0.0.1:7860), then **Open sample**.
The [included run](examples/studio-showcase/README.md) has the input and output
videos, generated captions, shots, scenes, proposals, decisions, preparation
records, and measured runtime. Its 720p playback proxies retain the timeline;
the measured processing used the original 1080p input.

[Run Studio with separate Whisper and AD workers](demo_app/README.md#run-studio-with-separate-whisper-and-ad-workers)
to upload a video, submit a persistent job, and stream the finished result.
See the [worker integration guide](docs/worker-integration.md) for the
architecture, data contracts, and replacement instructions.

**Job comparison** plots each completed job's processing stages and lets you
switch between semantic judge score, detected speech overlap, and TTS fit.
The table shows the models, compute device, shots, scenes, and delivered cues.
Missing accuracy scores appear as **Not evaluated**. Persistent history uses
the split-worker deployment; native job history lasts for the server session.

[Measured CPU/GPU results and quality checks](#measured-results) are reported below.

## Quick start

Install [Docker with Compose](https://docs.docker.com/compose/install/) and the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) for
the initial checkpoint download.

```bash
git clone https://github.com/hereisamara/audio-description.git
cd audio-description

hf download openai/whisper-tiny.en --local-dir models/whisper-tiny.en
hf download facebook/mms-tts-eng config.json tokenizer_config.json special_tokens_map.json vocab.json model.safetensors \
  --local-dir models/mms-tts-eng-local
hf download facebook/mms-tts-tha config.json tokenizer_config.json special_tokens_map.json vocab.json model.safetensors \
  --local-dir models/mms-tts-tha
hf download Qwen/Qwen3-VL-2B-Instruct-GGUF \
  Qwen3VL-2B-Instruct-Q4_K_M.gguf mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
  --local-dir models/qwen3-vl-2b-instruct-gguf

docker compose up --build -d
```

Open [Studio](http://127.0.0.1:7860). Choose **Import video**, pick an MP4
with an audio stream, and select **Start job**. Keep **Auto** for the default
profile. Choose **Inspect dialogue and gaps** as soon as Whisper finishes.
Open completed jobs under **Recent jobs** and use the right panel to edit cues
or export the result. Use **Import run** to review results from another host.
In the audio panel, choose English or Thai and select **Generate AD audio**
after adding or importing cues in that language. Automatic jobs draft
English cues. For Thai audio, add, import, or translate Thai cues before
selecting **Generate AD audio**.

The initial build and downloads need internet access. Inference uses the
staged models offline.

## Docker specifications

- All four services use Linux-based Micromamba images. On macOS, Docker Desktop runs them in a Linux VM.
- The default Compose profile runs on CPU. The CUDA override runs Whisper and AD Maker on an x86-64 Linux host with an NVIDIA GPU. Studio and TTS stay on CPU.
- Studio is published at `127.0.0.1:7860` by default. TTS is internal to the Compose network on port `7861`.
- Model checkpoints mount read-only at `/models`. The `job-data` volume persists uploads, SQLite job state, and results across `docker compose stop`.

## How the containers interact

The browser talks to Studio over HTTP. Studio, Whisper, and AD Maker mount
`job-data` at `/data`. SQLite in that volume holds the job queue and
dialogue records. The original video, analysis WAV, and finished artifacts
are files on the same volume. The TTS container loads English and Thai
MMS checkpoints from `/models` and serves WAV clips on the Compose
network. Whisper and AD Maker also load models from read-only mounts.

```mermaid
sequenceDiagram
    actor Browser
    participant Studio as studio
    participant DB as SQLite
    participant Files as Files on job-data
    participant Whisper as whisper
    participant AD as ad-maker
    participant TTS as tts

    Browser->>Studio: POST /api/media with MP4 bytes
    Studio->>Files: Save source.mp4
    Studio->>DB: Register media_id and source path
    Studio-->>Browser: Media ID and audio track metadata

    Browser->>Studio: POST /api/media/{media_id}/generate with device preference
    Studio->>DB: Enqueue the Whisper stage with media_id and device preference
    Studio-->>Browser: HTTP 202 with job_id and queued state

    Whisper->>DB: Claim a Whisper job and look up its source
    DB-->>Whisper: Job ID, source path, and selected device
    Files-->>Whisper: Original MP4
    Whisper->>Files: Save 16 kHz mono analysis-audio.wav
    Whisper->>DB: Save timestamped dialogue and gaps, then queue AD

    AD->>DB: Claim an AD job and load its Whisper result
    DB-->>AD: Source path, analysis WAV path, dialogue, gaps, and device
    Files-->>AD: Original MP4 and analysis WAV
    AD->>TTS: POST /v1/synthesize with each English draft cue
    TTS-->>AD: WAV bytes and actual duration
    AD->>Files: Save described MP4, WebVTT, narration plan, and cue WAVs
    AD->>DB: Mark the job finished and record the result directory

    Browser->>Studio: GET /api/jobs/{job_id}
    Studio->>DB: Read job state and result directory
    Studio-->>Browser: Stage and worker devices, plus file URLs once finished
    Browser->>Studio: GET /result/{job_id}/... with an optional Range header
    Studio->>Files: Read the requested file or byte range
    Studio-->>Browser: File bytes, with HTTP 206 for a requested range

    Browser->>Studio: POST /api/media/{media_id}/narration with edited cues and language
    Studio->>TTS: POST /v1/synthesize with each English or Thai cue
    TTS-->>Studio: WAV bytes and actual duration
    Studio->>Files: Mix with original soundtrack and save M4A
    Studio-->>Browser: Narration URL and voice name
```

- **Studio** saves the uploaded MP4 once. The browser polls the job endpoint
  during processing and can request the transcript and gaps at
  `GET /api/jobs/{job_id}/dialogue` as soon as Whisper publishes them.
- **Whisper** extracts the analysis audio and transcribes it. Saving the
  dialogue and queuing AD happens in one transaction, so AD Maker picks up
  the job with its input ready.
- **AD Maker** combines the original frames with the saved dialogue and gaps.
  It plans cues, runs the available cue editor, and sends the text to TTS.
  It uses the returned clip durations to place cues, then mixes the
  narration into a selectable track and publishes the result directory.
  Studio serves MP4s and cue WAVs by byte range.
- **TTS** takes text and a language code and returns a mono WAV clip. It
  runs on CPU in both Compose profiles. Studio calls the same service
  when you generate English or Thai audio from reviewed cues.

Click a VLM marker to inspect the saved prompt, selected frames, and reply.
The timeline also shows shots, scenes, dialogue, and placed cues. Review the
draft cues before publishing, especially around missed or overlapping dialogue.

![Studio evidence panel with a selected VLM frame, prompt, and raw response](docs/images/studio-evidence.jpg)

The screenshots use illustrative cue and timing data with public-domain
Apollo 11 footage digitized by Kipp Teague. [NASA Apollo 11 Video Library](https://www.nasa.gov/wp-content/uploads/static/history/alsj/a11/video11.html)

## Optional models

**Cue editor.** Stage Qwen3-1.7B to have AD Maker rewrite drafts into short,
grounded narration using the dialogue and available time. Compose detects
the checkpoint automatically.

```bash
hf download Qwen/Qwen3-1.7B-GGUF Qwen3-1.7B-Q4_K_M.gguf --local-dir models/cpu-llm
docker compose up -d --force-recreate ad-maker
```

**NVIDIA CUDA.** On an x86-64 Linux host with [NVIDIA GPU support for Docker](https://docs.docker.com/compose/how-tos/gpu-support/),
Auto can use Whisper Small English and Qwen3-VL-8B-Instruct. The default
Compose file uses the Qwen3-VL-2B CPU profile.

```bash
hf download openai/whisper-small.en --local-dir models/whisper-small.en-transformers
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir models/Qwen3-VL-8B-Instruct

docker compose -f compose.yaml -f compose.cuda.yaml up --build -d
```

For endpoints, JSON types, and request examples, see the [API reference](docs/api.md).
For standalone commands and replacing a worker, see the
[worker integration guide](docs/worker-integration.md).

For Slurm launchers, offline checkpoint staging, and research benchmarks, see
the [Lanta pipeline guide](docs/lanta-pipeline.md). For YouTube downloads and
Thai transcription, see the [Thai batch guide](docs/youtube-thai-pipeline.md).


## Measured results

These are observed runs, not a controlled CPU-versus-GPU speed test. The Mac
and Lanta runs use different ASR/VLM models, frame budgets, libraries, and
pipeline revisions. The Mac run was recorded while capturing the UI. Upload,
queue wait, demo editing, proxy encoding, and browser export are excluded from
the pipeline elapsed times. Downloads are not part of these local AD jobs.

![Measured processing time by stage](docs/assets/runtime-comparison.svg)

| Input / run | Hardware | Input length | ASR / visual model | Pipeline time | Shots / scenes / AD cues |
|---|---|---:|---|---:|---:|
| Oregon frog · recorded CPU demo | Apple M3 Pro, 11 logical cores; CPU inference | 104.78 s | Whisper Tiny English / Qwen3-VL-2B Q4_K_M | **284.16 s** | 11 / 6 / 2 |
| Oregon frog · Lanta 6704639 | NVIDIA A100-SXM4-40GB | 104.78 s | Whisper Small English / Qwen2.5-VL-3B | **241.44 s** | 12 / 6 / 3 |
| Ask Dad · Lanta 6706653 | NVIDIA A100-SXM4-40GB | 178.58 s | Whisper Small English / Qwen2.5-VL-3B | **250.42 s** | 14 / 1 / 5 |

All three use MMS-TTS English and a Qwen3-1.7B Q4_K_M CPU cue preparer.
The recorded CPU run used four llama.cpp threads, two evidence frames per
window at 384 px, no follow-ups, and zero preparer reasoning tokens. Both
accepted cues used fallback wording when the preparer could not supply an
accepted rewrite; shot detection used the logged OpenCV fallback.
The current CUDA default is **Qwen3-VL-8B**, while the measured historical
GPU runs above used **Qwen2.5-VL-3B**. There is no measured 8B result here.
Current Compose uses a separate CPU TTS service. The recorded native and
historical jobs used their local TTS backend.

Peak main-process RSS was 1,414.88 MiB for the Mac run and 5,604.64 MiB for
the Lanta frog run. The latter recorded 7,543.20 MiB peak PyTorch allocation.
RSS excludes llama.cpp child-process memory; PyTorch allocation is not total
GPU memory. These are process measurements, not whole-machine memory use.
See [measurement definitions and sanitized raw reports](docs/benchmarks/README.md).

### Quality and accuracy

![Separate quality measurements](docs/assets/quality-comparison.svg)

| Run | Detected speech overlap | Internal TTS fit | Reference-based semantic evaluation |
|---|---:|---:|---|
| Oregon frog · Mac CPU | 0.000 s | 100% (2/2 candidates) | Not evaluated |
| Oregon frog · Lanta | 3.216 s | 60% (3/5 candidates) | Not evaluated |
| Ask Dad · Lanta | 0.000 s | 100% (5/5 candidates) | **2.4/5**, local Qwen3-4B judge, 5 aligned predictions |

Overlap is measured against detected speech, so zero does not establish
correct timing against a human reference. TTS fit measures delivery, not
factual correctness or coverage. The 2.4/5 local judge score is a small-sample
text-pair comparison, not percentage accuracy or a published benchmark result.
The frog descriptions need human review: the CPU opening cue adds an
unsupported “window,” and the egg cue hedges about species. No human-approved
AD accuracy is claimed for this showcase.

The **separate Thai transcription pipeline** has a one-clip reference test:

| Thai ASR configuration | Corpus character error rate ↓ | ASR stage time |
|---|---:|---:|
| Faster-Whisper Small baseline | 66.48% | 311.569 s |
| Typhoon ASR realtime ONNX, int8 CPU, diarized chunks | **8.00%** (223 edits / 2,789 reference characters) | **2.397 s** |

This is the 304.41-second ข.ขยับ episode from 14 Jan 2019, compared with the
provided Thai SRT after Unicode/text normalization. The Typhoon ASR time
excludes audio extraction and its separate 31.260-second diarization stage.
The model and segmentation differ between configurations. This single-clip
test measures Thai transcription, not AD-role extraction or generated AD
accuracy; the English Studio showcase uses Whisper Tiny English instead.

