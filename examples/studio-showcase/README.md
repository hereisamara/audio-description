# Inspect the completed Studio demo

This package is the actual 284.164-second CPU job shown in the demo, with
720p H.264/AAC playback proxies of its 1080p input and output. No model weights
are needed to inspect it. Proxy encoding is excluded from the recorded runtime.

```bash
python -m demo_app.server --example examples/studio-showcase
```

Open http://127.0.0.1:7860 and click **Open sample**. Python 3.10+ is enough
to serve the files; FFmpeg/ffprobe enable audio inspection and MP4 export.
Generating a new job additionally requires the staged model dependencies.

| File | What to inspect |
|---|---|
| [original.mp4](original.mp4) | Source video and original soundtrack |
| [video-ad.mp4](video-ad.mp4) | Original audio plus a selectable generated AD audio track |
| [Generated AD captions](work/descriptions.vtt) | The two delivered cues and their playback timing |
| [shots.json](work/shots.json) | 11 detected shots; OpenCV fallback logged in the runtime |
| [scenes.json](work/scenes.json) | 6 heuristic scene groups |
| [speech-and-gaps.json](work/speech-and-gaps.json) | Detected speech mask and 7 candidate gaps |
| [ad-proposals.json](work/ad-proposals.json) | Saved visual evidence, prompt/reply records, and event proposals |
| [ad-decisions.json](work/ad-decisions.json) | AD/WAIT decisions and delivered narration intervals |
| [ad-preparation.json](work/ad-preparation.json) | Cue context, rewrite attempts, and fallbacks |
| [runtime-summary.json](work/runtime-summary.json) | 284.164 s total with individual stage/device records |
| [evaluation-report.json](work/evaluation-report.json) | Internal timing and fit checks; no human semantic accuracy score |

The CPU run used Whisper Tiny English, Qwen3-VL-2B Q4_K_M, a Qwen3-1.7B
Q4_K_M preparer with zero reasoning tokens, and MMS-TTS English. Both delivered
cues used fallback wording. Review the unsupported “window” in the opening
cue and the species hedge in the egg cue before using the narration.

Source: [Up Close With the Oregon Spotted Frog](https://commons.wikimedia.org/wiki/File:Up_Close_With_the_Oregon_Spotted_Frog.webm),
U.S. Fish & Wildlife Service. Wikimedia Commons identifies it as U.S. public
domain. Changes: H.264/AAC conversion, smaller playback proxies, generated AD,
and generated captions. [source.json](source.json) records attribution and the
SHA-256 of the exact 1080p benchmark input. No professional reference AD is
bundled for this clip.
