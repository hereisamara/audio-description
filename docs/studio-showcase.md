# Video to AD: Studio showcase

[Watch the narrated 1080p walkthrough](assets/studio-demo.mp4) ·
[Demo narration captions](assets/studio-demo.vtt) ·
[Exact chapter timestamps](assets/studio-demo.chapters.json)

The walkthrough records the actual browser UI and a newly submitted CPU run.
It shows input upload, the job submitter, completion, shots and scene groups,
speech gaps, model evidence and responses, cue text/timing/context, job runtime
and quality comparisons, and export. Its final listening comparison uses the
same 18.40–25.40-second source interval first with the original soundtrack and
then with the generated CPU AD mix. Model waiting is omitted and clearly labeled.

The edit uses chapter cards, consistent framing, a visible pointer, transitions,
an English Samantha voiceover generated locally with macOS `say`, selectable
demo narration captions, and MP4 chapters. It contains actual generated wording,
including documented issues; it does not present that wording as human-approved.

![Job submitter with device selection](assets/studio-job-submitter.jpg)

![Runtime and quality comparison for completed jobs](assets/studio-job-comparison.jpg)

## Open the included result

```bash
python -m demo_app.server --example examples/studio-showcase
```

Visit http://127.0.0.1:7860 and choose **Open sample**. The
[package inventory](../examples/studio-showcase/README.md) links each input and
output. FFmpeg/ffprobe enable audio inspection and MP4 export. Model weights
are needed only to submit a new inference job.

1. Preview the original video. Select captions or an audio mix below the player.
2. Click shot, scene, speech-gap, and frame markers to seek and inspect evidence.
3. Open AD and Dialogue tabs. Click a cue to inspect or edit text and timing.
4. Read cue-preparation context and saved model responses. Check fallbacks.
5. Use Pipeline outputs to inspect shots/scenes/decisions and runtime JSON.
6. Compare completed jobs. The runtime plot has ASR, vision, preparation, TTS,
   and other work. Quality measures have independent scales and meanings.
7. Download VTT or edits, or export an MP4 with the selected audio mix and
   editable subtitle tracks. The pipeline's `video-ad.mp4` separately retains
   original and AD audio tracks; use a player supporting audio track selection.

## Models and measured scope

The recorded job processed a 104.78-second, 1920×1080 video in **284.164 s** on
an Apple M3 Pro using CPU inference. It generated 11 shots, 6 scene groups,
7 candidate gaps, and 2 delivered AD cues. Models were Whisper Tiny English,
Qwen3-VL-2B Q4_K_M with a Q8 vision projector, Qwen3-1.7B Q4_K_M cue
preparation, and MMS-TTS English. Four llama.cpp threads, two 384 px frames
per window, no visual follow-ups, and zero preparer reasoning tokens were used.
This recording used native Studio and local Transformers TTS. The current
four-service Compose setup obtains English and Thai clips from a separate CPU
TTS service; native Studio supports both local synthesis and `--tts-url`.

Shot detection fell back to OpenCV because PySceneDetect was unavailable.
Both delivered cues used fallback wording. The opening's “window” is unsupported
by the frame; the egg cue's species hedge also warrants editing. Detected
speech overlap was zero and internal TTS fit was 2/2, but neither establishes
semantic correctness, human-reference timing, or complete event coverage.

The [results section](../README.md#measured-results) and
[raw measurement guide](benchmarks/README.md) compare this run with two archived
Lanta A100 runs. Those GPU runs used older Qwen2.5-VL-3B and Whisper Small en.
Current CUDA defaults use Qwen3-VL-8B, which was not benchmarked for this demo.
No hardware-only speedup or unmeasured accuracy percentage is claimed.

## Reproduce the recording and edit

`scripts/capture_studio_demo.mjs` records actual UI interactions with Playwright
and an isolated Chrome profile. It submits a job only in `start` mode; `input`
records the upload/device selector, and `cpu` opens the saved completed job.
Install Playwright and its FFmpeg capture helper in a separate tooling directory.
Set `PLAYWRIGHT_MODULE` to that installation when it is outside this repository.

```bash
export DEMO_OUTPUT=/path/to/demo-production
export DEMO_INPUT=/path/to/original.mp4
export DEMO_URL=http://127.0.0.1:7860
node scripts/capture_studio_demo.mjs start
# Wait for the submitted job to complete.
node scripts/capture_studio_demo.mjs input
node scripts/capture_studio_demo.mjs cpu
node scripts/capture_studio_demo.mjs compare
```

The script checks browser errors and saves WebM captures, screenshots, markers,
the submitted job ID, and actual VTT/MP4 downloads. It never supplies mocked
inference responses. Preserve the data directory and server session between
submission and capture when using native jobs.

On macOS with Pillow and FFmpeg installed, create the voiceover and final edit:

```bash
python scripts/align_studio_captures.py --captures "$DEMO_OUTPUT/captures" start input cpu compare
python scripts/render_studio_demo.py \
  --production "$DEMO_OUTPUT" --result /path/to/completed-job \
  --output docs/assets/studio-demo.mp4 --prepare-voices
python scripts/render_studio_demo.py \
  --production "$DEMO_OUTPUT" --result /path/to/completed-job \
  --output docs/assets/studio-demo.mp4
```

This edit script describes the recorded showcase and has fixed chapter text
and listening-example timing. Update those values when recording another run.
Capture alignment additionally uses OpenCV and NumPy to match the saved
screenshots to video frames, accounting for recorder startup latency.
Use `scripts/package_studio_showcase.py` to prepare attributed 720p playback
proxies and sanitize artifact paths; inference runtime remains the original
1080p measurement. The source is the public-domain U.S. Fish & Wildlife Service
[Oregon spotted frog video](https://commons.wikimedia.org/wiki/File:Up_Close_With_the_Oregon_Spotted_Frog.webm).
