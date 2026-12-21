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

## Pipeline

```text
real input video
  -> FFmpeg media inspection and analysis audio
  -> local Whisper word timestamps (Conda-native Transformers backend)
  -> speech-safe narration gaps
  -> PySceneDetect ContentDetector when available; logged OpenCV fallback otherwise
  -> lightweight visual/audio/transcript scene grouping
  -> local SQLite timestamped evidence index
  -> adaptive frame selection from visual change, hard cuts, and soft transitions
  -> local visual backend: heuristic or Qwen3-VL
  -> AD or WAIT decision with grounded event timestamps
  -> local Transformers VITS TTS
  -> event-aware narration placement inside the safe gap
  -> FFmpeg soundtrack ducking and mixing
  -> MP4 with original and audio-description tracks
```

The `heuristic` backend tests the complete media path but does not produce
meaningful semantic descriptions. Use a locally staged Qwen3-VL checkpoint
for real visual descriptions.

## Repository contents

```text
offline_ad_poc/
  knowledge_db.py
  pipeline.py
  prepare_real_scene.py
scripts/
  create_conda_env.sh
  run_lanta.sh
  submit_lanta_gpu.sh
tests/
  test_pipeline.py
environment-cpu.yml
environment-gpu.yml
```

The curated [Studio showcase](examples/studio-showcase/) is the only bundled
input/output video example. Other media and model files remain outside Git.

## 1. Create a Conda environment

No `venv` or `pip` command is required. From the repository root, create one
of the supplied environments.

On Lanta, load Conda first:

```bash
module load Mamba/23.11.0-0
```

CPU environment:

```bash
bash scripts/create_conda_env.sh cpu
conda activate offline-ad-cpu
```

GPU environment:

```bash
bash scripts/create_conda_env.sh gpu
conda activate offline-ad-gpu
```

The setup script creates a missing environment or updates the existing one
with `--prune`, so it is safe to run again after pulling dependency changes.

The GPU file uses `pytorch-cuda=12.1`. The cluster's NVIDIA driver must be
new enough for that runtime; no system CUDA toolkit is required inside the
environment. If Lanta requires a different approved CUDA runtime, change only
that version in `environment-gpu.yml` before creating the environment.
The GPU environment uses Transformers 4.57.6 or newer with Qwen's
PIL image processor for sampled frames.

Verify the environment:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
ffmpeg -version
python -m unittest discover -s tests -v
```

## 2. Stage offline assets on Lanta

Upload these separately from Git:

```text
/path/to/input.mp4
/path/to/whisper-small.en-transformers/
/path/to/Qwen3-VL-8B-Instruct/
/path/to/mms-tts-eng/
```

Stage the [official Qwen3-VL-8B-Instruct Transformers checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/main)
with all four Safetensors shards. The download is about 17.5 GB. On a
transfer node with internet access, from the repository root:

```bash
conda run --no-capture-output -n offline-ad-gpu hf download \
  Qwen/Qwen3-VL-8B-Instruct --local-dir "$PWD/models/Qwen3-VL-8B-Instruct"
```

The Whisper and TTS directories also use Transformers format. Use
`facebook/mms-tts-eng` for TTS. The compute job reads local model files
and runs offline. The Mac's Qwen3-VL GGUF files are for the CPU profile.

## 3. Optional real-scene preparation

```bash
python -m offline_ad_poc.prepare_real_scene \
  --input /data/full-film.mp4 \
  --output inputs/real-scene-01.mp4 \
  --start 00:05:30 \
  --duration 120 \
  --title "Real scene 01" \
  --source-url "SOURCE_PAGE_URL" \
  --license "LICENSE_OR_RESEARCH_ACCESS_NOTE"
```

The generated scene and manifest are ignored by Git.

## 4. CPU smoke test

```bash
bash scripts/run_lanta.sh \
  inputs/real-scene-01.mp4 \
  outputs/real-scene-01-cpu.mp4 \
  outputs/real-scene-01-cpu-work \
  --device cpu \
  --asr-backend transformers \
  --asr-model /models/whisper-small.en-transformers \
  --visual-backend heuristic \
  --tts-backend transformers \
  --tts-model /models/mms-tts-eng \
  --maximum-gaps 6
```

## 5. GPU local-VLM test

```bash
bash scripts/run_lanta.sh \
  inputs/real-scene-01.mp4 \
  outputs/real-scene-01-qwen.mp4 \
  outputs/real-scene-01-qwen-work \
  --device cuda \
  --asr-backend transformers \
  --asr-model /models/whisper-small.en-transformers \
  --visual-backend qwen3vl8b \
  --vlm-model /models/Qwen3-VL-8B-Instruct \
  --tts-backend transformers \
  --tts-model /models/mms-tts-eng \
  --maximum-gaps 12
```

The 8B profile places the model on one visible CUDA device. It uses
BF16 on Ampere and newer GPUs and FP16 on older CUDA devices.
Studio's Auto profile selects Qwen3-VL-2B when using the CPU.

## 6. Submit a Lanta GPU job

The supplied Slurm script uses the `gpu` partition, project `lt200246`, one
GPU, one Python task, and 16 CPU cores. It loads `Mamba/23.11.0-0` and runs the
`offline-ad-gpu` Conda environment.

By default, it expects this layout inside the repository:

```text
models/whisper-small.en-transformers/
models/Qwen3-VL-8B-Instruct/
models/mms-tts-eng/
inputs/real-scene-01.mp4
```

Submit from the repository root:

```bash
sbatch scripts/submit_lanta_gpu.sh \
  "$PWD/inputs/real-scene-01.mp4"
```

Optionally provide explicit output and work paths:

```bash
sbatch scripts/submit_lanta_gpu.sh \
  /lustrefs/disk/home/khtun/audio-description/inputs/real-scene-01.mp4 \
  /lustrefs/disk/home/khtun/audio-description/outputs/real-scene-01-ad.mp4 \
  /lustrefs/disk/home/khtun/audio-description/outputs/real-scene-01-work
```

For models stored elsewhere, override their locations when submitting:

```bash
ASR_MODEL=/lustrefs/disk/home/khtun/models/whisper-small.en-transformers \
VLM_MODEL=/lustrefs/disk/home/khtun/models/Qwen3-VL-8B-Instruct \
TTS_MODEL=/lustrefs/disk/home/khtun/models/mms-tts-eng \
EVIDENCE_FRAMES=6 \
sbatch scripts/submit_lanta_gpu.sh "$PWD/inputs/real-scene-01.mp4"
```

Monitor the job with:

```bash
squeue -u "$USER"
tail -f audio_ad.JOB_ID.out
```

The pipeline also writes a dedicated live log inside the work directory:

```bash
tail -f outputs/real-scene-01-work/runtime.log
```

For Qwen runs, each dialogue gap is covered by consecutive windows of at most
12 seconds. `EVIDENCE_FRAMES` caps the images per Qwen call. The multi-event
planner considers one proposal per window and schedules measured TTS near each
description-ready time, with clearance between cues. Nearby similar proposals
can share a targeted visual review. A cue that looks too late to fit can trigger
a short scan just before its supporting frame.

The VLM draft is one short sentence by default and allows a second for
an essential detail. When the staged Qwen3-1.7B model and its
`llama-completion` executable are available, the Slurm launcher uses the
editor with a 96-token reasoning budget. It publishes one grounded
sentence or WAIT. Set `AD_PREPARER=1` to require the editor, or
`AD_PREPARER_REASONING_TOKENS=0` to skip its reasoning pass.

To replay the previous GPU baseline, set `VLM_BACKEND=qwen25` and stage
its Qwen2.5-VL-3B-Instruct checkpoint.

For a controlled Slurm comparison, keep the input, models and frame limit the
same. Set `AD_PLAN=single` for the first-eligible baseline or
`AD_PLAN=multi EVENT_FOLLOWUPS=0` for multi-cue scheduling with no extra Qwen
calls. The default `AD_PLAN=multi EVENT_FOLLOWUPS=2` allows up to two extra
calls across the entire video. Use a fresh work directory for each run.
Pass `QWEN_SECONDS_PER_CALL=4.8` to estimate decision-stage time using the
average from job `6694977`. The call plan appears in the run log and report.
The estimate covers the initial windows and extra-call allowance, with a
separate maximum call count that includes initial validation retries.

- `ad-proposals.json` records every window, frame ID and timestamp, raw model
  output, validation error, proposals selected before TTS, and any follow-up
  calls and elapsed time.
- `ad-decisions.json` records the final outcome, including the selected window,
  description-ready timestamp and cue placement.
- `evidence-knowledge.sqlite3` stores time-aligned frames, dialogue, boundaries,
  decisions, and cue positions.
- `evaluation-report.json` records initial and extra Qwen attempts, seconds
  spent on follow-ups, dropped duplicates, cue conflicts, and gaps with multiple
  delivered cues.

The job performs a CUDA preflight before loading the models. It records
`CUDA_VISIBLE_DEVICES`, the PyTorch build, PyTorch's CUDA runtime, availability,
and visible device count in the output log. If this preflight fails after an
environment update, inspect the installed variants with:

```bash
conda list -n offline-ad-gpu | grep -E 'pytorch|cuda|cudnn'
```

## 7. Runtime profiling and optimization logs

Every run records the selected implementation, fallback reason, elapsed time,
and compute resources for each pipeline stage. The work directory contains:

- `runtime.log`: human-readable live events, including method selection,
  fallbacks, stage start/end, elapsed time, CPU time, and CUDA peak memory;
- `runtime-events.jsonl`: one structured record appended immediately after each
  stage, so completed timings remain available if a later stage fails;
- `runtime-summary.json`: completed-run hardware information, totals grouped by
  compute device, the five slowest stages, and all stage records;
- `evaluation-report.json`: quality metrics plus paths to the three runtime
  profiling files.

Whisper timestamps are validated before they become dialogue intervals. Zero or
near-zero word spans and implausibly stretched words are excluded from gap
detection, while the unmodified ASR output remains in `transcript.json` under
`raw_segments` and `raw_words`. The filtered output is stored under `segments`
and `words`, and `dialogue-validation.json` records rejection counts and
thresholds. Use `--dialogue-filter none` only to reproduce the legacy behavior;
adjust `--maximum-word-duration` when evaluating a different ASR model.

Method lines make optional fallbacks explicit. For example, because
PySceneDetect is not part of the minimal Conda environments, the normal log is:

```text
fallback stage=shot_detection from=scenedetect.ContentDetector to=opencv_frame_difference reason=...
method stage=shot_detection backend=opencv_frame_difference threshold=27.000 shots=14
```

Shot detection is followed by an independent validation stage. It checks that
the shots cover the whole video without gaps or overlaps, decodes frames before
and after every detected boundary, and records pixel/histogram differences.
Review these artifacts after a run:

- `shot-boundary-validation.json`: timeline checks, boundary measurements, and
  possible lower-confidence candidates;
- `shot-boundary-evidence/boundary-*.jpg`: before/after images for every
  boundary used by the pipeline;
- `shot-boundary-evidence/soft-candidates/*.jpg`: large frame changes that did
  not pass the configured shot threshold.

Soft candidates are review-only. They are deliberately not promoted to shots,
because motion, gestures, film damage, and animated title cards can all create
large frame differences. `validation_passed=true` means the selected timeline
is continuous and every selected boundary produced evidence; it does not prove
that no gradual transition was missed.

Each structured stage record includes:

- `stage`, `method`, `status`, and any stage-specific counts;
- `elapsed_seconds`: wall-clock latency;
- `cpu_seconds`: Python plus completed child-process CPU time, including FFmpeg;
- `average_cpu_cores`: `cpu_seconds / elapsed_seconds`, which may be greater
  than one for multithreaded work;
- `compute_device`, `uses_cpu`, and `uses_gpu`;
- `process_peak_rss_mb`: cumulative process peak memory observed by that point;
- CUDA stages additionally record PyTorch allocated/reserved memory at the
  start and end and peak allocated/reserved memory.

Inspect the selected methods and fallback decisions:

```bash
grep -E 'method|fallback' outputs/real-scene-01-work/runtime.log
```

Print the slowest completed stages without installing an extra analysis tool:

```bash
python -c 'import json,sys; d=json.load(open(sys.argv[1])); [print("{:9.3f}s  {:4s}  {}  {}".format(x["elapsed_seconds"], x["compute_device"], x["stage"], x.get("method", ""))) for x in d["slowest_stages"]]' \
  outputs/real-scene-01-work/runtime-summary.json
```

The CUDA fields measure PyTorch memory and synchronize timed CUDA stages so
their wall time includes completed GPU work. They do not continuously sample
GPU utilization; use the Slurm job's monitoring facilities or NVIDIA tooling
if utilization-over-time traces are required later.

## 8. Compare VLM evidence resolutions

For a small first benchmark, run Qwen3-VL-8B with one fixed
video frame. This path does not load Whisper or TTS, does not create output
videos, and runs every resolution sequentially with one Qwen model on one GPU:

```bash
sbatch scripts/submit_lanta_vlm_frame_sweep.sh \
  "$PWD/inputs/real-scene-01.mp4" \
  "$PWD/outputs/vlm-frame-sweep-real-scene-01-v1"
```

The default frame is at 31.72 seconds and the default long-edge resolutions are
160, 320, 480, and 640 pixels. Override them without editing the script:

```bash
FRAME_TIMESTAMP=31.72 RESOLUTIONS="160 320 480 640" \
sbatch scripts/submit_lanta_vlm_frame_sweep.sh \
  "$PWD/inputs/real-scene-01.mp4" \
  "$PWD/outputs/vlm-frame-sweep-real-scene-01-v2"
```

The output directory contains the exact image tested at every resolution plus
`vlm-frame-resolution-results.csv` and `vlm-frame-resolution-results.json`.
They record model initialization separately from each inference, Qwen visual
tokens, synchronized wall time, peak and incremental GPU allocation, and the
complete AD/WAIT result. One excluded warm-up inference at each resolution
removes first-use and input-shape overhead, and the reported time is the median
of three sequential measured inferences per resolution. The report also flags
an `AD` response with an empty description as invalid and records whether
repeated outputs were consistent. Use this isolated benchmark before the full
pipeline sweep below.

### Full-pipeline resolution sweep

The resolution sweep runs the same video at four evidence-frame sizes while
keeping the model, six-frame limit per window, prompt, audio, and pipeline
parameters fixed. For a 640x480 source, the defaults test long edges of 160,
320, 480, and 640 pixels. The sampler never upscales a source frame, so do not
add 720 or 1080 to a 640x480 source: those settings cannot add visual
information.

Submit one sequential four-run job:

```bash
sbatch scripts/submit_lanta_resolution_sweep.sh \
  "$PWD/inputs/real-scene-01.mp4" \
  "$PWD/outputs/resolution-sweep-real-scene-01-v1"
```

Override the tested long-edge values when the source video has a different
native resolution:

```bash
RESOLUTIONS="240 360 540 720 1080" \
sbatch scripts/submit_lanta_resolution_sweep.sh \
  "$PWD/inputs/example-1080p.mp4" \
  "$PWD/outputs/resolution-sweep-example-1080p-v1"
```

Each run has its own final video, work artifacts, and runtime logs. The job
also writes `resolution-comparison.csv` and `resolution-comparison.json` with:

- total, VLM initialization, VLM decision, and TTS times;
- VLM-stage CUDA peak allocation and Qwen visual-token count;
- AD/WAIT decisions and generated descriptions;
- speedup, decision agreement, and description-token overlap relative to the
  largest tested resolution;
- an empty `manual_quality_score_1_to_5` column for human review.

Description-token overlap measures output stability, not semantic correctness.
Choose the smallest resolution whose descriptions retain the important visible
actions and details when compared with the source video and any human AD ground
truth. Inspect the report after completion with:

```bash
column -s, -t \
  outputs/resolution-sweep-real-scene-01-v1/resolution-comparison.csv | less -S
```

## 9. Run LLM-AD-Eval

`offline_ad_poc.llm_ad_eval` implements a hardened, schema-constrained version
of the AutoAD-III text-pair judge prompt
with two backends: a local GGUF through `llama-completion`, or an OpenAI-style
chat endpoint such as `llama-server`. It accepts the official `text_gt` and
`text_gen` CSV columns as well as `reference` and `prediction` aliases.

```bash
python -m offline_ad_poc.llm_ad_eval \
  --pairs predictions.csv \
  --backend llama-cpp \
  --model models/cpu-llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --llama-executable outputs/cpu-llm-runtime/bin/llama-completion \
  --output outputs/llm-ad-eval/predictions.json
```

For pipeline output, prefer `ad-decisions.json`: the adapter aligns its visual
event interval with the professional reference, rather than aligning the later
TTS playback interval. Tiny subtitle-boundary overlaps below the default 0.1
ratio are ignored.

```bash
python -m offline_ad_poc.llm_ad_eval \
  --candidate-decisions work/ad-decisions.json \
  --reference-vtt inputs/ask-dad/reference-ad.vtt \
  --include-unmatched \
  --backend openai-compatible \
  --model Qwen3-4B-Instruct-2507-Q4_K_M \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --output outputs/llm-ad-eval/ask-dad.json
```

The report includes each pair, raw judge output, score distribution, alignment
coverage, failures, judge identity, and prompt version. Failed calls are not
converted to zero. The released AutoAD-III prompt accepts 0--5 even though the
paper describes 1--5; the report records this discrepancy. LLM-AD-Eval is a
text-content metric only: report dialogue overlap, cue fit, timing, and omitted
reference events separately. Scores from different judge models are not
directly comparable.

## 10. Compare offline ASR models

Before changing the main pipeline's ASR model, run the isolated benchmark
against the supplied human-dialogue timestamps. The recommended four-model
comparison is:

- `whisper-small`: current baseline;
- `whisper-turbo`: Whisper Large-v3 Turbo;
- `distil-whisper`: Distil-Whisper Large-v3;
- `wav2vec2-large`: a non-Whisper CTC control.

Stage each complete Transformers model in the matching local directory:

```text
models/whisper-small.en-transformers/
models/whisper-large-v3-turbo/
models/distil-large-v3/
models/wav2vec2-large-960h-lv60-self/
```

The job loads the models sequentially, never concurrently, and uses only local
files. Submit it on Lanta with:

```bash
sbatch scripts/submit_lanta_asr_benchmark.sh \
  "$PWD/inputs/real-scene-01.mp4" \
  "$PWD/outputs/asr-comparison-real-scene-01-v1"
```

To test a subset or different local checkpoints, separate `NAME=PATH` entries
with semicolons:

```bash
ASR_MODELS="small=$PWD/models/whisper-small.en-transformers;turbo=$PWD/models/whisper-large-v3-turbo" \
  sbatch scripts/submit_lanta_asr_benchmark.sh \
  "$PWD/inputs/real-scene-01.mp4" \
  "$PWD/outputs/asr-comparison-real-scene-01-v1"
```

The output includes `asr-comparison.csv`, `asr-comparison.json`, and one
`transcript.json` per model. Compare temporal precision, recall, F1, intro
false-positive seconds, missed-dialogue seconds, WER, runtime, real-time factor,
and peak PyTorch GPU memory. The ranking prioritizes temporal F1 because the AD
pipeline needs reliable speech boundaries, then WER and runtime. Do not select a
model from WER alone.

## 11. Tests

```bash
python -m unittest discover -s tests -v
```

## Outputs

The final MP4 contains:

- the original video;
- the original soundtrack;
- a selectable English `Audio Description` track marked `visual_impaired`.

The ignored work directory contains transcript, gap, shot, scene, evidence,
decision, narration, WebVTT, evaluation, and runtime profiling files.

## Current limitations

- The Conda Transformers Whisper, Qwen, and VITS paths still need validation on Lanta.
- Piper and system speech tools remain optional, but the strict Conda-only
  examples use a locally staged Transformers VITS model.
- The heuristic backend is for plumbing only.
- Scene segmentation is a lightweight baseline, not EARS4SEE reproduction.
- Character recognition and object tracking are not implemented yet.
- Music and sound-effect preservation requires a future audio-event model.
- Human review is required for factual correctness and AD usefulness.

