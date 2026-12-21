# AD Review Studio

The demo opens a completed run and provides a local cue editor. You can also
launch the existing pipeline from the app on a machine with its Conda
environment and staged checkpoints.

For a bundled real run and narrated UI demo, see the
[Studio showcase](../docs/studio-showcase.md). Start a review without model
weights using `python -m demo_app.server --example examples/studio-showcase`.

## Job submission and comparison

**Submit a job** offers Auto, CPU, and CUDA selection, an explicit CPU fallback
option, status, and recent jobs. The **Job comparison** panel plots completed
jobs' stage runtimes beside their models/devices. Switch the quality plot
between local semantic judge score, detected speech overlap, and internal TTS
fit. A job without a reference score reads **Not evaluated**. The three
[published measurements](../docs/benchmarks/README.md) remain visible alongside
newly completed jobs; historical and current profiles are identified separately.

`GET /api/benchmarks` returns this sanitized catalog and measured live jobs.
For split workers, runtime includes the upstream Whisper stage and downstream
AD processing. Queue wait is excluded. Native history lasts for the server
session; the split-worker SQLite store preserves history across restarts.

## Free local deployment

From the repository root, start Docker Desktop or a Docker-compatible engine
such as Colima, then build and run the review container.

```bash
docker build -t offline-ad-review -f demo_app/Dockerfile .
docker run --rm -p 127.0.0.1:7860:7860 offline-ad-review
```

Open http://127.0.0.1:7860. The build downloads a base image and Conda packages.
After the build the review container can run offline. Its job and media cache
is temporary. Download edited files before closing the app.

You can also run the review app directly with Python 3.10 or newer. Put FFmpeg
and ffprobe on PATH for audio selection and MP4 export.

```bash
python demo_app/server.py
```

## Run Studio with separate Whisper and AD workers

From the repository root, start Docker Desktop and run:

```bash
docker compose up --build
```

Open `http://127.0.0.1:7860`, choose **Import video**, and click **Start job**.
**Recent jobs** reopens a run after a browser refresh or Studio restart.
**Inspect dialogue and gaps** becomes available as soon as Whisper has
published its result. Successful jobs open directly in the video player.
The review panel lists the Whisper worker’s runtime separately from the
AD worker’s runtime, including each stage’s elapsed time and device.
Choose another port with `STUDIO_PORT=7867` if needed.

The stack has four services and a shared Docker volume named `job-data`.

| Service | Input | Output |
|---|---|---|
| `studio` | An uploaded MP4 and the device preference | A media ID, a persistent job ID, job status, and range-streamed results |
| `whisper` | Job ID and the video already stored on the shared volume | Versioned dialogue, words, speech intervals, and candidate gaps in SQLite, plus the analysis WAV on disk |
| `ad-maker` | The same stored video, analysis WAV, and dialogue/gaps from SQLite | The usual described MP4, VTT and review artifacts, plus a TTS-compatible narration plan and cue WAVs |
| `tts` | English or Thai cue text over the internal HTTP API | Mono WAV clips and their measured durations, generated on CPU |

The database is `studio-jobs.sqlite3` on the shared volume. Each
`dialogue_results` row is linked to the job and its uploaded video.
Publishing dialogue and queuing AD happen together. The AD worker reads
that saved result and uses the existing scene analysis, visual review,
cue preparation and scheduling code, requesting WAV clips from `tts` before
placing narration. Studio uses the same TTS service for edited English or Thai
cues. A worker interrupted mid-job
can be retried after its claim expires. Keep the named volume to preserve
uploads, dialogue records, and completed results.

Both workers and TTS mount the local `models/` directory read-only. In **Auto** mode
the selected device determines the profile.

| Device | Whisper | VLM | Evidence and TTS |
| --- | --- | --- | --- |
| CPU | Whisper Tiny English | Qwen3-VL-2B-Instruct Q4_K_M with a Q8_0 vision projector | Up to two frames per window, 384 px maximum edge; MMS-TTS English on the CPU TTS service |
| NVIDIA CUDA | Whisper Small English | Qwen3-VL-8B-Instruct | Up to six frames at source resolution and two follow-ups; the Compose TTS service stays on CPU |

Both Qwen profiles use the same prompt and validate the model's event and
frame IDs before placing narration. They ask for one short sentence and
allow a second for an essential visible detail. Drafts over two sentences
are rejected and may be retried. The prompt includes the local Whisper
transcript overlapping the window and up to 30 seconds before it.
The VLM markers expose the saved dialogue, prompt, and reply.

Use `docker compose up --build` on CPU. The worker image installs
`llama-mtmd-cli` via Conda. Place both CPU vision files in
`models/qwen3-vl-2b-instruct-gguf/` alongside the Whisper and MMS-TTS folders:

- `Qwen3VL-2B-Instruct-Q4_K_M.gguf`
- `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf`

On an x86-64 Linux host with NVIDIA support for Docker, start the CUDA
workers with the [Compose GPU override](../compose.cuda.yaml). Stage
`whisper-small.en-transformers/`, `Qwen3-VL-8B-Instruct/`, and
the English and optional Thai MMS checkpoints in `models/`. Use the
[Transformers Safetensors checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/main)
for the 8B model. See the [checkpoint staging command](../docs/lanta-pipeline.md#2-stage-offline-assets-on-lanta).

```bash
docker compose -f compose.yaml -f compose.cuda.yaml up --build
```

The same Auto selection is available when starting Studio natively in
a CUDA-enabled Conda environment. Stage the CPU model files as well if
you want to select CPU or use CPU fallback there. `ASR_MODEL`, `VLM_MODEL`,
`VLM_MMPROJ` and `VLM_EXECUTABLE` override the worker paths.
Compose configures Studio and AD Maker with `TTS_URL=http://tts:7861`.
Set `TTS_MODEL_EN` and `TTS_MODEL_TH` to override that service's checkpoints.
Native workers without `TTS_URL` can still use a local `TTS_MODEL`.
`EVIDENCE_FRAMES`, `EVIDENCE_MAX_EDGE`, and `EVENT_FOLLOWUPS` override the
Compose worker's visual settings. Both worker images default to four
OpenMP threads and one OpenBLAS thread per worker.
`AD_PROFILE=smolvlm` is available for replaying older experiments.

When `models/cpu-llm/Qwen3-1.7B-Q4_K_M.gguf` is staged, Compose enables
the CPU cue editor. It uses up to 96 reasoning tokens and exports one
grounded sentence or WAIT. Set `AD_PREPARER_REASONING_TOKENS=0` for a
direct rewrite without the extra reasoning pass, or use `AD_PREPARER=0`
to run without the editor.

The existing Slurm launcher remains available on Lanta.
See the [main quick start](../README.md#quick-start) and
[TTS API contract](../docs/api.md#tts-service-api) for the four-service setup.

### Integration interfaces

See the [worker integration guide](../docs/worker-integration.md) for the
architecture diagram, payload examples, and how to substitute either worker.

Another service on the Compose network can call `http://studio:7860`.
The published host port binds to localhost.

- Register the original bytes once with `POST /api/media`, then submit
  `POST /api/media/{media_id}/generate` with
  `{"device":"auto","title":"My clip","fallback":true}`.
- Poll `GET /api/jobs/{job_id}`. Read the completed Whisper payload from
  `GET /api/jobs/{job_id}/dialogue`. Its version 1 fields include
  `media`, `transcript`, `dialogue_validation`, and `speech_and_gaps`.
- The finished job response lists the video and review artifacts.
  `GET /result/{job_id}/narration-plan.json` provides `cues` with
  `start`, `end`, and `text` in the same format Studio sends to TTS.
  Each cue also has an `audio` path relative to `/result/{job_id}/`
  for its rendered WAV and any dialogue-overlap flags.
- To use the pipeline boundary from another program, call
  `python -m offline_ad_poc.pipeline --dialogue-only --input VIDEO --work-dir ASR_DIR`
  with the desired Whisper options. Resume with
  `--dialogue-input ASR_DIR/dialogue-result.json --analysis-audio ASR_DIR/analysis-audio.wav`
  alongside the usual AD-generation options. The `job_worker` module
  wraps those commands for the shared database.

This deployment uses SQLite on a single host. For a native smoke test,
run `python -m demo_app.server --split-workers --data DATA` from the repo
root and start both `python -m offline_ad_poc.job_worker whisper` and
`python -m offline_ad_poc.job_worker ad` with the same `--data DATA`
and `--models MODELS` paths in a working Conda environment.

## Review a Lanta run

From the Lanta repository root, submit one folder per clip. Name the
browser-playable MP4 with its original soundtrack `original.mp4`. Add
`source.json`, `dialogue.vtt` or `dialogue.srt`, and `reference-ad.vtt`
alongside the video when available. Keep reference subtitles on the same
timeline as the input.

```bash
sbatch --time=00:30:00 scripts/submit_lanta_gpu.sh --studio-package "$PWD/inputs/CLIP"
```

For an input folder that includes a pipeline source snapshot under `code/`,
submit its `code/scripts/submit_lanta_gpu.sh` from the Lanta repository
root. The job reuses the repository's local checkpoints. After the job
succeeds, download `outputs/studio-runs/CLIP-qwen-gpu-JOBID.tar` and
extract it with `tar -xf`. The archive contains one folder with
`original.mp4`, `video-ad.mp4`, and `work/`.

To use the same Qwen3 AD preparer as the local CPU profile, put
`Qwen3-1.7B-Q4_K_M.gguf` in the Lanta repository's `models/` directory
and install the Linux CPU runtime once from the repository root.

```bash
module load Mamba/23.11.0-0
conda create -y -p "$PWD/outputs/lanta-ad-preparer" --override-channels -c conda-forge 'llama.cpp=12418=cpu_mkl*'
```

Enable it in the next submission. For a lighter visual test, use three
frames per window with a 640-pixel maximum edge.

```bash
AD_PREPARER=1 EVIDENCE_FRAMES=3 EVIDENCE_MAX_EDGE=640 \
  sbatch --time=00:30:00 scripts/submit_lanta_gpu.sh --studio-package "$PWD/inputs/CLIP"
```

Use the bundled submit script when the input includes a `code/` snapshot.
Qwen3-VL-8B runs on the allocated GPU. The optional Qwen3-1.7B editor runs on the CPU and receives the
full visual draft and dialogue context, and applies the narration word
budget before TTS. Studio loads the saved preparer prompt and context
from `work/ad-preparation.json`. The editor defaults to a 96-token
reasoning budget. The audit stores the budget and final JSON. TTS reads
the validated cue text.

Download the results directory and unpack it if transferred as an archive.
Choose **Import run** and select the folder containing the MP4 and its
`work/` directory. You can also import an MP4 first and add subtitle or JSON
files separately. The browser uses these conventional names.

| File | Use |
|---|---|
| `video-ad.mp4` | Video plus original and AD audio streams |
| `work/descriptions.vtt` | Predicted narration cue text and times |
| `work/transcript.json` | ASR dialogue subtitles |
| `dialogue.vtt` or `dialogue.srt` | Optional reviewed dialogue subtitles |
| `reference-ad.vtt` | Optional human narration reference |
| `work/runtime-summary.json` | Stage timings and compute devices |
| `work/shots.json`, `work/scenes.json` | Detected shot boundaries and scene groups on the timeline |
| `work/speech-and-gaps.json` | Speech breaks, usable gap lengths, and why a gap was skipped before visual review |
| `work/ad-proposals.json`, `work/ad-decisions.json` | Visual-model frame markers, raw replies, and final outcomes per window |
| `work/ad-preparation.json` | Per-cue LLM prompt and context when saved by the run |

Click a shot, scene, or VLM marker to seek and inspect its details. For
SmolVLM, each point represents the single frame used for captioning.
For Qwen, thin markers show window inputs and dots show cue anchors when
recorded. Older packages can show frame times from their saved evidence
filenames. The raw output panel displays stored SmolVLM captions or Qwen
replies for each attempt. New Qwen runs also show the prompt and its
recent dialogue. A missing reply leaves its field blank.
Click an **AD gaps** segment to see the outcome of every window in that
gap. Skipped breaks show the usable length and the minimum and explain
why the model was never called. Click a **VLM frames** marker to see the
same outcome for its window next to the raw reply. Older packages only
show reasons available in their saved files.
The **Scene fallback** lane lists scenes the pipeline reviewed after
gap-based cues were placed. The pipeline tries a nearby dialogue-free
slot, then may add a cue with the least dialogue overlap it can find.
Those cues carry a **Dialogue overlap** label in the timeline and cue list,
with the overlap duration calculated from detected speech.
Select a predicted AD cue to inspect its **LLM input** in the cue editor.
Open **System prompt** or **Exact context JSON** to read the recorded
messages. Older runs can still display their saved context fields.
Click a cue to edit its text and times. Download VTT for the current cue type,
or download the complete edits JSON and reimport it later. MP4 export embeds
selectable AD and dialogue subtitle tracks. **Revoice edited AD on export**
uses macOS Samantha or eSpeak NG if installed and a clean original soundtrack
is available. The original can be an audio track in a Lanta MP4 or the
`original.mp4` in an imported folder. Each new spoken cue must fit its
edited time range. When revoicing is off, the export preserves the selected
existing mix. Imported browser files are read locally. With the server
running, it receives the video on the app host for track selection, export,
or generation.

## English and Thai AD from a completed run

Open a Lanta package and choose **Translate AD to Thai**. Edit the translated
cues in the Thai AD tab. Under **Narration**, choose English or Thai and click
**Generate AD audio** for each language you want. The **Audio** menu chooses
the mix you hear and the default audio track on export. The **Captions** menu
independently chooses English, Thai, or both.

Use **Download audio mix** for an M4A or **Export MP4** for the video with
selectable audio and subtitles. MP4 export includes both audio mixes when both
have been generated for the run. The bilingual subtitle option includes
individual English and Thai tracks and a combined track.

To enable offline Thai translation, launch Studio with a local Qwen3 GGUF
and its existing llama.cpp executable:

```bash
bash scripts/run_local_compact.sh studio \
  --translation-model "$PWD/models/cpu-llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" \
  --translation-executable "$PWD/outputs/cpu-llm-runtime/bin/llama-completion" \
  --example "/path/to/extracted-lanta-run"
```

Compose uses the local English and Thai MMS-TTS checkpoints through the TTS
service. Native Studio can select that service with `--tts-url URL`; without
it, Thai audio on macOS uses an installed Thai system voice such as Kanya,
and English uses Samantha or eSpeak NG if installed. If a cue is too long
even after a moderate speed adjustment, shorten it or edit its timing.
For server-opened runs such as **Open sample**, Studio reads the original in
place. Narration preview writes audio mixes only.

For a preconfigured sample, start the server with
`--example /absolute/path/to/run` or mount the folder read-only in the container
and pass its path to the server.

In this workspace, the following commands prepare and open the *Ask Dad*
sample using the local recreation of job `6700693` and aligned reference cues.

```bash
python demo_app/prepare_example.py
python demo_app/server.py --example outputs/review-studio-example
```

```bash
docker run --rm -p 127.0.0.1:7860:7860 \
  --mount "type=bind,source=/absolute/path/to/run,target=/example,readonly" \
  offline-ad-review python -m demo_app.server --host 0.0.0.0 --example /example
```

## Generate AD on the app host

Activate a working pipeline Conda environment on the machine doing inference.
Supply the local model directory containing the Whisper, Qwen, and MMS-TTS
checkpoints. This is the same setup used by the pipeline.

```bash
conda activate offline-ad-cpu
python demo_app/server.py --models ./models
```

For NVIDIA inference, start in `offline-ad-gpu` on the GPU host instead. Open
the app through an SSH tunnel if that host is remote.

```bash
ssh -N -L 7860:127.0.0.1:7860 your-gpu-host
```

The worker accepts one active job. Auto selects CUDA if PyTorch reports it
available, otherwise CPU. An explicit CUDA request can fall back to CPU with
the checkbox selected. A failure during active GPU inference appears in the
job log. The requested and selected devices appear with the job status.

The lightweight container is the review and export image. Use the Conda
worker above to run inference. On Lanta, submit `scripts/submit_lanta_gpu.sh`
through Slurm and then import the result. Keep the web server on your machine
or a separate approved server. Lanta SSH submission and two-factor login
remain manual in this demo.

## Browser-only hosting

The `web/` folder can also be served as a static site. Browser-only mode supports
import, playback, editing, and VTT or JSON downloads. The FFmpeg features and
generation buttons need the Python server. The local server is designed for
trusted personal use via localhost or SSH forwarding.
