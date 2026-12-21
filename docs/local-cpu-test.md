# Compact local CPU test

This profile runs offline with Whisper Tiny English, Qwen3-VL-2B-Instruct,
and MMS-TTS English. It reviews up to two numbered frames per window at a
384-pixel maximum edge. It uses the same event prompt and timestamp
validation as Lanta, with the recent Whisper transcript as evidence.
The Qwen3-VL model runs on CPU through the local Conda `llama-mtmd-cli`.

## Test sources

| Clip | Source and credit | Local copy |
|---|---|---|
| Buzz Aldrin descends the ladder | [NASA Apollo 11 Video Library](https://www.nasa.gov/wp-content/uploads/static/history/alsj/a11/video11.html), mission time 109:42:28–109:43:41. Television clip by Kipp Teague, listed in NASA's public-domain archive. | `outputs/local-test-apollo11-aldrin/original.mp4` |
| States of water | [Water Video by Yangchee](https://commons.wikimedia.org/wiki/File:Water_Video.webm), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). | `outputs/local-test-states-of-water/original.mp4` |

The sources were converted to H.264/AAC for playback, with the water
clip scaled to 640 pixels wide. The AD export adds a selectable mixed
audio track when a cue is delivered. If sharing the water clip or its
AD adaptation, retain the attribution and license information.

## Local run

The Mac checkout has the compact checkpoints in `models/`, the isolated
Conda runtime in `outputs/local-test-deps`, and local OpenCV and Pillow
module links in `outputs/local-test-media-deps`. On another device, use an
environment with PyTorch, Transformers 4.57, Accelerate, OpenCV, Pillow,
and FFmpeg, and set `LOCAL_AD_RUNTIME` and `LOCAL_AD_MODELS` accordingly.
The linked modules are specific to this Mac. An environment that already
includes OpenCV and Pillow can use its own packages.
The CPU model requires the Q4_K_M weights and Q8_0 projector under
`models/qwen3-vl-2b-instruct-gguf/`. Set `VLM_EXECUTABLE` if
`llama-mtmd-cli` is installed outside the checkout's Conda runtime.

To rerun a clip, put its `original.mp4` in a fresh output folder and run:

```bash
bash scripts/run_local_compact.sh /path/to/run-folder
```

Add `--prepare-ad` to enable the optional offline Qwen3-1.7B cue editor.
The local wrapper uses `models/cpu-llm/Qwen3-1.7B-Q4_K_M.gguf` and the
Conda `llama-completion` executable in `outputs/cpu-llm-runtime/bin/`.
The preparation record in `work/ad-preparation.json` includes the visual
draft, up to eight seconds of preceding dialogue within the same shot,
any corroborating visual caption, the final wording, and the outcome.
It also records the verified dialogue phrase when an explicit spoken
identification resolves an object someone visibly holds or shows.
AD Review Studio lists it under **AD preparation and dialogue context**.

The context also includes earlier dialogue, the last prepared cue, and
up to three earlier prepared cues in the current scene. These cues come
from the preparation step before TTS placement.
The editor uses up to 96 reasoning tokens by default, followed by a
separately bounded 72-token JSON response. It rewrites the two-sentence
visual draft as one grounded sentence or WAIT. Set
`AD_PREPARER_REASONING_TOKENS=0` to skip the reasoning pass.

```bash
AD_PREPARER_REASONING_TOKENS=128 bash scripts/run_local_compact.sh /path/to/run-folder --prepare-ad
```

The extra pass runs in the local executable and only the validated final
cue can enter TTS. The audit records both limits and the result.

Studio shows the prompt, dialogue snapshot, and raw Qwen response for
each visual attempt. These are also in `work/ad-proposals.json`.
The Qwen3-VL command uses a 160-token output cap for event JSON.

Open `outputs/local-test-apollo11-single-image` or
`outputs/local-test-states-of-water` with **Import run** in AD Review Studio.
Each folder includes source attribution, the two-track video, and a `work/`
folder with timestamps, captions, and stage timings. To start the studio
with Auto device selection and the Apollo rerun available as a sample:

```bash
bash scripts/run_local_compact.sh studio --port 7861 \
  --example outputs/local-test-apollo11-single-image
```

The compact launcher attaches the local model directory and Conda
environment. Starting `demo_app/server.py` without `--models` opens
review mode, with **Start job** disabled. To include the cue editor in
generation from the app, add the local Qwen3 checkpoint and executable.

```bash
bash scripts/run_local_compact.sh studio --port 7863 \
  --example outputs/local-test-oregon-spotted-frog-llm-inputs \
  --ad-preparer-model models/cpu-llm/Qwen3-1.7B-Q4_K_M.gguf \
  --ad-preparer-executable "$PWD/outputs/cpu-llm-runtime/bin/llama-completion"
```
