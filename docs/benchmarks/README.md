# Studio measurements

[results.json](results.json) is the public, sanitized catalog consumed by
`GET /api/benchmarks`, the Studio comparison panel, and the README plots.
Completed live jobs are added from native session history or the persistent
split-worker store. A catalog snapshot and a live job with the same ID appear
once. Failed and unfinished jobs are excluded from measured plots.

Raw evidence, with local absolute paths removed:

- [Recorded Mac CPU runtime](runs/7c907f00b273478aa5a687bca20c3ef0/runtime-summary.json) and [evaluation](runs/7c907f00b273478aa5a687bca20c3ef0/evaluation-report.json).
- [Lanta frog runtime, job 6704639](runs/oregon-spotted-frog-qwen-gpu-6704639/runtime-summary.json) and [evaluation](runs/oregon-spotted-frog-qwen-gpu-6704639/evaluation-report.json).
- [Lanta Ask Dad runtime, job 6706653](runs/ask-dad-qwen-gpu-6706653/runtime-summary.json) and [evaluation](runs/ask-dad-qwen-gpu-6706653/evaluation-report.json).
- [Local semantic judge summary](semantic-judge-summary.json), without the reference subtitle text.
- [Separate Thai ASR reference-test summary](thai-asr-summary.json).

Pipeline elapsed time starts inside the processing CLI and includes analysis,
inference, narration preparation/TTS, media mixing, and output validation.
Upload, queue wait, demo capture/editing, playback-proxy encoding, and browser
export are outside that clock. Split-worker comparisons add upstream dialogue
processing to the downstream AD processing time, excluding inter-worker wait.

The runtime plot groups ASR, vision initialization/decisions/fallbacks, cue
preparation/fallback preparation, TTS/fallback TTS, and all remaining work.
CPU cue preparation is included even in a CUDA-labeled job. A CUDA job is
not a claim that every stage runs on GPU. Totals come from the measured
summary rather than rounding and adding the displayed values.

These observations use different model profiles, versions, frame budgets,
and shot detection implementations. Both frog runs used the exact same
104.78-second 1080p input; see the package's source hash. The Mac run used
Whisper Tiny en and Qwen3-VL-2B Q4_K_M, while the historical A100 runs used
Whisper Small en and Qwen2.5-VL-3B. Current CUDA defaults use Qwen3-VL-8B,
which has no measured row in this catalog. No hardware speedup is inferred.

Quality metrics have distinct meanings:

- `llm_ad_eval`: local Qwen3-4B-Instruct-2507 Q4_K_M judge, temperature zero,
  for five Ask Dad predictions aligned to professional AD by visual-event
  intervals. Mean 2.4/5, median 2, distribution `{1: 1, 2: 3, 5: 1}`;
  five successful scores, no failures. It does not evaluate missing reference
  cues or timing. This is not a published AutoAD-III benchmark reproduction.
- `detected_speech_overlap_seconds`: delivered narration overlap with the
  detected speech mask. Zero may still miss human speech or be mistimed.
- `tts_fit_rate`: delivered candidates divided by attempted TTS candidates.
  A higher value does not imply factual correctness or complete visual coverage.
- `null`: not evaluated. It never becomes a zero score or a made-up accuracy.

Peak RSS is the main Python process's high-water mark, not the sum of child
llama.cpp processes. PyTorch peak allocation excludes non-PyTorch GPU use.
The included CPU descriptions are unreviewed generation, with documented
wording issues and preparer fallbacks.

Rebuild the catalog from the original local run archives:

```bash
PYTHONPATH=. python scripts/prepare_demo_benchmarks.py \
  --lanta-results /path/to/lanta-results \
  --judge-report /path/to/ask-dad-qwen3-4b.json \
  --cpu-run /path/to/7c907f00b273478aa5a687bca20c3ef0 \
  --output docs/benchmarks/results.json
```

Rebuild the static figures with Matplotlib and NumPy installed in your tooling
environment:

```bash
python scripts/plot_demo_benchmarks.py
```

Thai ASR figures in the main README are a separate single-clip transcription
experiment. They do not supply reference accuracy for these English AD jobs.
