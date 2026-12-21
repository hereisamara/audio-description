# Audio Description POC: Experiment and Progress Record

Last updated: 2026-11-25

This document records what was attempted, why it was attempted, what evidence
was produced, how it helped, why the preceding approach was insufficient, and
what decision follows. It deliberately separates completed experiments from
planned work.

Status labels:

- **Completed**: implemented and exercised successfully.
- **Partially validated**: implemented, but the available results are not yet
  sufficient for a final choice.
- **Proposed**: designed or discussed, but not yet implemented and tested.

## Quick reconnect: minimal progress list

1. **Completed — Offline real-video POC:** built a Conda-only, no-API pipeline
   that accepts a real video and exports an MP4 with an Audio Description track.
2. **Completed — Repeatable Lanta environment:** made environment creation
   update an existing Conda environment instead of failing when its prefix
   already exists.
3. **Completed — CUDA execution:** pinned the CUDA PyTorch variant and added a
   job preflight after CUDA was unavailable on a non-GPU/login context.
4. **Completed — First full semantic run:** Whisper + shot/scene analysis +
   Qwen2.5-VL + MMS-TTS completed on a 178.584-second real scene.
5. **Completed — Method and runtime logging:** every stage now records method,
   fallback, CPU/GPU use, time, memory, and counts.
6. **Partially validated — VLM resolution study:** isolated one-frame tests
   exposed cold-start and output-validity problems; the benchmark was changed
   to warm up and use repeated median measurements.
7. **Partially validated — Whisper gap correction:** invalid/stretched word
   timestamps are filtered, but the baseline still has measurable false
   positive and missed-dialogue time.
8. **Completed — Shot-boundary evidence:** 14 shots and 13 selected cuts were
   checked with before/after frames; 24 lower-confidence candidates were saved.
9. **Problem confirmed — Scene segmentation:** all 14 shots were merged into
   one scene, so the current scene result is too coarse to guide AD placement.
10. **Partially validated — Four-model ASR comparison:** the sequential offline
    benchmark exists; the recorded Whisper-small smoke result is available, but
    a complete comparable four-model result has not yet been recorded here.
11. **Completed — Dialogue review video:** original and predicted dialogue
    intervals can be rendered on the video for human inspection.
12. **Partially validated — Timestamped visual knowledge database:** SQLite
    indexing and gap retrieval are implemented; the next Lanta run must verify
    the resulting evidence and overhead.
13. **Partially validated — Event-centered AD placement:** event grounding and
    scheduling are implemented and unit tested; semantic quality still requires
    a Qwen/Lanta run.

## Current conclusion

The complete offline media path works. The largest verified runtime cost is
ASR. The largest quality problems are now upstream timing and context problems,
not video export: dialogue intervals are imperfect, gradual transitions may
remain soft candidates, global scene grouping is too coarse, and the VLM does
not return the timestamp of the event it describes. The next full-pipeline
improvement should therefore focus on timestamped evidence and event-aware
placement before increasing model size or image resolution.

## Detailed record

### 1. Offline real-video proof of concept

**Status:** Completed

**What was tried**

- A real input video with its original audio, rather than synthetic test media.
- A fully offline pipeline using local checkpoints and no external API calls.
- CPU and CUDA execution selected through a command-line device option.
- FFmpeg/FFprobe for media handling, Transformers Whisper for ASR, Qwen2.5-VL
  for visual AD decisions, Transformers MMS-TTS for narration, and FFmpeg for
  the final mix.
- Generated media and multi-gigabyte checkpoints were excluded from Git and
  staged directly on Lanta.

**Why**

The POC needed to remain close to the eventual use case and be reproducible on
Lanta without depending on internet services.

**How it helped**

It established that the entire path from real video to a selectable AD audio
track could run as one offline batch job.

**Why this did not solve quality by itself**

End-to-end completion verifies integration, not the accuracy of ASR gaps,
scene boundaries, descriptions, or narration placement. Those components
needed isolated evaluation.

**Evidence**

- Initial implementation: Git commit `c505159`.
- CPU/GPU Conda support: Git commit `2f74598`.
- Lanta Slurm submission: Git commit `756da63`.

### 2. Repeatable Conda environment on Lanta

**Status:** Completed

**What was tried**

The first environment command failed in two ways:

1. `conda` was unavailable before loading `Mamba/23.11.0-0`.
2. `conda env create` failed because `offline-ad-gpu` already existed.

The setup script was changed to create a missing environment or update an
existing environment with pruning.

**Why**

Cluster jobs and collaborators need a setup command that can be safely rerun
after pulling dependency changes.

**How it helped**

The same command now converges an existing environment instead of requiring
manual removal or a second undocumented update command.

**Why the previous approach failed**

`conda env create` is only an initial-creation operation and treats an existing
prefix as an error.

**Evidence**

- Repeatable setup: Git commit `aa95edc`.
- Current script: `scripts/create_conda_env.sh`.

### 3. CUDA availability and GPU job preflight

**Status:** Completed

**What was tried**

The environment initially reported PyTorch `2.5.1` with
`torch.cuda.is_available() == False`, and a pipeline run requested `--device
cuda` and failed. The GPU environment was pinned to `pytorch-cuda=12.1`, and
the Slurm script was extended to record the allocation, visible devices,
PyTorch build, CUDA build, availability, and device count before running the
pipeline.

**Why**

CUDA can be unavailable because the command is running outside a GPU
allocation, because Slurm did not expose a device, or because a CPU PyTorch
variant was installed. These cases need to be distinguished.

**How it helped**

The successful job reported one visible NVIDIA A100-SXM4-40GB device and
`CUDA available: True`. Failures now occur before model loading with enough
information to diagnose the environment.

**Why the previous approach failed**

Loading the Conda module does not allocate a GPU, and an environment named
"gpu" does not guarantee that its PyTorch build includes CUDA support.

**Evidence**

- CUDA dependency and preflight: Git commit `ce60e30`.
- Job entry point: `scripts/submit_lanta_gpu.sh`.

### 4. Qwen image-processing compatibility

**Status:** Completed

**What was tried**

Torchvision was first added for Qwen visual processing, then removed in favor
of the Transformers PIL/image-processor path.

**Why**

The visual backend had to load local Qwen2.5-VL frames without introducing an
unnecessary compiled dependency that could conflict with the cluster PyTorch
build.

**How it helped**

The current Qwen path uses locally opened PIL images and the model's
`AutoImageProcessor`, reducing environment coupling.

**Why the previous approach was insufficient**

Adding Torchvision treated a preprocessing symptom as another environment
dependency. The model could be driven directly through the Transformers image
processor instead.

**Evidence**

- Torchvision attempt: Git commit `d853554`.
- Image-only processing: Git commit `25aed37`.

### 5. First complete semantic pipeline result

**Status:** Completed, with quality problems identified

**What was tried**

The first saved complete run used:

- input duration: 178.584 seconds;
- Whisper Small English Transformers checkpoint;
- OpenCV frame-difference shot detector fallback;
- lightweight multimodal scene grouping;
- Qwen2.5-VL-3B-Instruct;
- MMS-TTS English;
- CUDA for model stages and CPU for media/feature stages.

**Result**

- 14 shots;
- 1 scene;
- 1 candidate speech gap;
- 1 processed gap;
- 1 accepted AD event;
- no measured dialogue overlap;
- TTS fit rate of 1.0;
- 137.617 seconds total processing time in the first saved report;
- real-time factor 0.7706.

The generated description was:

> A woman walks into a room with a chandelier and a desk.

The candidate gap was 25.750–38.750 seconds. The 4.096-second narration was
placed at 30.202–34.298 seconds.

**How it helped**

This run proved that all local models and media stages could complete together
and produced concrete artifacts for component-level diagnosis.

**Why the result was not yet acceptable**

- A single candidate gap meant most of the film had no opportunity for AD.
- One scene containing all 14 shots provided almost no narrative segmentation.
- The selected evidence frames mixed title/transition material and the later
  action.
- The narration was centered in the complete gap rather than attached to the
  timestamp of the described action.
- One plausible sentence is not evidence of consistent factual grounding.

**Evidence**

- Saved report: `lanta-results/real-scene-01-work/evaluation-report.json`
  in the parent project results directory.
- Decision: `lanta-results/real-scene-01-work/ad-decisions.json` in the parent
  project results directory.

### 6. AD excerpt and placement investigation

**Status:** Problem confirmed

**What was tried**

The single generated AD event was isolated and rendered with voice-over and
captions for review. Its four evidence frames were at approximately 17.75,
24.73, 31.72, and 38.70 seconds.

**Why**

Reviewing only the full three-minute output made it difficult to see exactly
which visual evidence caused the sentence and whether the narration was placed
near the relevant action.

**How it helped**

The excerpt connected one model decision to its gap, evidence frames, TTS
duration, and final cue interval.

**Why the current placement approach is insufficient**

The VLM returns `AD` or `WAIT`, a description, a reason, and importance, but no
event timestamp. The TTS scheduler therefore has no event location and centers
the synthesized audio in the full speech gap. In a long gap, this can place a
correct sentence too early or too late.

**Decision**

The next placement algorithm should localize the described event first and
select an audio-safe slot close to that event. It should not treat the center
of the gap as the default ground truth.

### 7. Method, fallback, timing, and device profiling

**Status:** Completed

**What was tried**

Logging was added incrementally for:

- selected method and fallback reason;
- per-stage elapsed and CPU time;
- average CPU cores;
- process peak resident memory;
- CPU/GPU classification;
- synchronized PyTorch CUDA peak allocation and reservation;
- JSONL events that survive a later pipeline failure;
- a final structured runtime summary.

**Why**

Before optimizing resolution or changing models, the actual bottlenecks and
fallback methods needed to be observable.

**Profiled result (134.552-second run)**

| Stage | Time | Device | Method | Observed peak GPU allocation |
|---|---:|---|---|---:|
| ASR | 88.797 s | CUDA | Transformers Whisper | 2020.539 MB |
| Qwen initialization | 13.407 s | CUDA | Qwen2.5-VL | 7236.447 MB |
| Qwen AD decision | 6.975 s | CUDA | Qwen2.5-VL | 7527.621 MB |
| TTS | 8.830 s | CUDA | Transformers | 7406.967 MB |
| Video mixing | 4.049 s | CPU | FFmpeg filter graph | Not applicable |
| Shot detection | 2.073 s | CPU | OpenCV frame difference | Not applicable |
| Scene segmentation | 0.001 s | CPU | Weighted visual/audio/text distance | Not applicable |

ASR consumed approximately 66% of the total measured run, making it the first
runtime optimization target.

**How it helped**

It separated model initialization from inference, made the OpenCV shot fallback
explicit, and prevented optimization effort from being guided by assumption.

**Why the previous logs were insufficient**

A final total time could not identify which model or CPU stage caused delay,
and `nvidia-smi` snapshots did not attribute memory or time to pipeline stages.

**Evidence**

- Method/fallback logging: `df0cd30`.
- Stage timing: `9d41f58`.
- CPU/GPU resources: `543f112`.
- Profiling documentation: `881a882`.

### 8. VLM input-resolution experiments

**Status:** Partially validated

**What was tried**

Qwen was isolated from Whisper, TTS, and video rendering and tested on one
fixed frame at 31.72 seconds with long edges of 160, 320, 480, and 640 pixels.

The first recorded sweep produced:

| Long edge | Actual image | Time | Vision tokens | Incremental GPU peak | Output validity |
|---:|---:|---:|---:|---:|---|
| 160 | 160x120 | 16.008 s | 24 | 31.7 MB | `AD`, empty description |
| 320 | 320x240 | 1.942 s | 99 | 34.7 MB | `AD`, empty description |
| 480 | 480x360 | 2.446 s | 221 | 50.6 MB | Valid description |
| 640 | 640x480 | 1.696 s | 391 | 81.8 MB | `AD`, empty description |

At 480 pixels the model described the Educational Pictures title/logo. The
other three outputs were invalid because `AD` had no description.

**Why**

The goal was to find the smallest useful evidence resolution without repeatedly
running the entire pipeline or overloading the GPU.

**How it helped**

It showed that visual-token and incremental-memory cost increase with
resolution, while output quality was not monotonically related to resolution.
It also exposed that the 160-pixel timing contained first-use overhead.

**Why the first comparison could not select a resolution**

- Each resolution had only one measured output.
- The first run included cold-start/input-shape overhead.
- Three runs returned structurally invalid model output.
- One frame cannot measure action understanding across a scene.

**Correction made**

The benchmark now performs an excluded warm-up, uses three sequential measured
inferences per resolution, reports the median, and explicitly flags empty `AD`
descriptions and inconsistent repeated output.

**Remaining work**

Run the stabilized benchmark and then test the smallest reliable resolutions
on multiple event types, not only the title frame.

**Evidence**

- Configurable evidence resolution: `c06fa40`.
- Vision-token logging: `6c17ddd`.
- One-frame benchmark: `c544be8`.
- Stabilized measurements: `b2e4736`.

### 9. Whisper timestamp validation and dialogue-gap quality

**Status:** Partially validated

**Problem observed**

Whisper sometimes assigned words to intervals that were nearly zero length or
implausibly long. Treating every raw word timestamp as speech allowed one bad
word span to cover a real silence and remove a potential AD gap.

**What was tried**

- Preserve the unmodified ASR segments and words for auditing.
- Reject invalid or excessively stretched word intervals before generating
  speech masks.
- Rebuild segments from validated words.
- Record rejection counts and thresholds.
- Keep a `--dialogue-filter none` path to reproduce the legacy behavior.

**Why**

The AD opportunity detector depends on temporal speech coverage, not only the
transcript text. A readable transcript can still have unusable time spans.

**How it helped**

One validated full-pipeline run reduced ASR wall time from the earlier 88.797
seconds to 61.690 seconds, and the pipeline now makes the filtering step
explicit. More importantly, invalid word spans no longer silently become
dialogue intervals.

**Recorded Whisper-small smoke comparison**

- overlap with reference dialogue: 70.794 seconds;
- false-positive speech: 13.260 seconds;
- missed dialogue: 16.630 seconds;
- intro false-positive speech: 0 seconds;
- temporal precision: 0.842244;
- temporal recall: 0.809778;
- temporal F1: 0.825692.

**Why this is not a complete fix**

Timestamp filtering removes structurally implausible spans; it cannot correct
plausible-looking hallucinated speech or recover words that the model missed.
The remaining false-positive and missed-dialogue durations can still create or
remove AD gaps incorrectly.

**Evidence**

- Timestamp validation: Git commit `79824e8`.
- Dialogue reference: `references/real-scene-01-dialogue.json`.

### 10. Offline ASR model comparison

**Status:** Partially validated

**What was tried**

A sequential, one-model-at-a-time benchmark was added for:

- Whisper Small English;
- Whisper Large-v3 Turbo;
- Distil-Whisper Large-v3;
- Wav2Vec2 Large 960h LV60 Self.

It compares temporal precision, recall, F1, false-positive speech, missed
dialogue, intro false positives, WER, runtime, real-time factor, and peak GPU
memory. Ranking prioritizes temporal F1 before WER because safe AD gaps depend
on time coverage.

**Why**

Adjusting only timestamp post-processing may not overcome the baseline model's
recognition and hallucination errors. A fair model comparison is needed before
replacing Whisper Small in the main pipeline.

**How it helped**

All candidates use the same audio, human timestamp reference, metric code, and
offline execution constraints. Loading them sequentially limits GPU pressure.

**Why no model change is recorded yet**

The available record contains the Whisper-small smoke result, but not a complete
comparable result set for all four models. Therefore no alternative model is
yet documented as the winner.

**Evidence**

- Benchmark implementation: Git commit `b713de9`.
- Script: `scripts/submit_lanta_asr_benchmark.sh`.

### 11. Dialogue timeline and review-video visualization

**Status:** Completed

**What was tried**

Human dialogue and validated Whisper intervals were rendered as timed overlays
on the source video, with separate subtitles and cue metadata.

**Why**

Aggregate F1 can hide where timing errors occur. A visual review connects each
false positive or missed interval to the actual film audio and image.

**How it helped**

The project can now inspect dialogue errors one interval at a time rather than
relying only on a continuous timeline or scalar score.

**Why metrics alone were insufficient**

The same number of error seconds can have different consequences: a small
boundary drift may be harmless, while a false word across a quiet action can
eliminate the only usable AD slot.

**Evidence**

- Renderer: Git commit `5f7ca67`.
- Script: `scripts/render_dialogue_comparison.py`.
- Local ignored result: `outputs/dialogue-comparison-review/`.

### 12. Shot detection and boundary validation

**Status:** Completed for selected-boundary evidence; recall remains open

**What was tried**

The configured PySceneDetect path was unavailable in the minimal environment,
so the logged fallback used OpenCV frame differences. A separate validation
stage then:

- verified continuous, non-overlapping coverage of the video;
- decoded frames immediately before and after each selected boundary;
- measured pixel and histogram differences;
- wrote a before/after image for every selected boundary;
- collected lower-confidence frame changes as soft candidates.

**Result**

- 14 shot intervals;
- 13 selected boundaries;
- 13 decoded boundary evidence pairs;
- continuous valid timeline;
- complete evidence for the selected boundaries;
- 24 soft transition candidates.

Selected boundary timestamps in seconds:

`1.435, 49.783, 81.114, 89.556, 93.727, 101.568, 104.204, 114.815,
119.052, 123.757, 148.548, 151.451, 166.733`

**Why**

The initial result "14 shots" did not reveal whether boundaries corresponded
to visible cuts or whether gradual transitions were missed.

**How it helped**

Every boundary actually used by the pipeline can now be inspected. Soft
candidates make transition misses visible without automatically creating many
false cuts from motion, gestures, film damage, or animated titles.

**Why validation does not prove perfect shot detection**

`validation_passed=true` means the chosen shot intervals form a valid timeline
and have evidence. It does not establish recall. Gradual title transitions at
approximately 8.709, 12.880, 23.657, and 29.496 seconds remained soft
candidates rather than selected cuts.

**Evidence**

- Boundary validation: Git commit `6b81f6e`.
- Runtime method: `opencv_frame_difference`, CPU.

### 13. Multimodal scene segmentation

**Status:** Problem confirmed

**What was tried**

Adjacent shots were compared using weighted visual histogram, audio, and
transcript/topic distance. The resulting shot-level scores were thresholded to
form scenes.

**Result**

All 14 shots from 0.000–178.584 seconds were merged into Scene 1. Scene
boundary confidence was 0.0. The measured scene-segmentation stage took about
0.001 seconds on CPU.

**Why**

Shots are camera/editing units, while scenes should group shots that share a
location, time, and narrative event. The scene layer was intended to provide
larger narrative context to Qwen.

**How it helped**

The failed result is still informative: it proves that the current feature and
threshold combination contributes almost no segmentation information for this
film.

**Why the current approach did not work**

- Lightweight color histograms are sensitive to appearance but weak at
  semantic location/action understanding.
- Audio continuity and noisy ASR can make adjacent shots appear related.
- A global threshold can miss transitions whose evidence is distributed over
  several frames.
- The current AD placement does not use detected boundaries as scheduling
  anchors, so even correct shots do not position narration.

**Decision**

Do not make AD placement depend on a correct global scene ID. Use confirmed
cuts, soft candidates, frame embeddings, object/action changes, and audio
events as local evidence around each gap.

### 14. Timestamp-indexed visual knowledge database

**Status:** Implemented and unit tested; awaiting full Lanta validation

**Design implemented**

Create a local SQLite evidence store with:

- video metadata;
- frames with requested/decoded timestamps, shot IDs, scene IDs, and paths;
- dialogue intervals and text;
- confirmed boundaries and soft candidates;
- AD/WAIT decisions with the evidence timestamps used;
- final cue placement and timing method.

Images remain on disk; SQLite stores their references and structured knowledge.

**Implementation update (2026-11-19)**

- Added `offline_ad_poc/knowledge_db.py` using Python's built-in SQLite.
- Added `evidence-knowledge.sqlite3` to every work directory.
- Indexed validated transcript segments, shots, scenes, confirmed cuts, soft
  transition candidates, selected frame timestamps, AD decisions, event times,
  cue times, and placement methods.
- The VLM gap context is now retrieved from the database after the selected
  evidence frames are recorded.
- Per-frame semantic observations (objects, people, actions, location, and OCR)
  and consolidated narrative facts are not implemented yet; they remain the
  next database extension after timestamp placement is validated.

**Why**

The current pipeline resamples frames independently for every gap and retains
only previous AD strings. It cannot reliably answer what changed, when an
action occurred, or whether the same fact was already described.

**Expected benefit**

- reproducible evidence for every AD decision;
- chronological retrieval around a candidate gap;
- narrative continuity across gaps;
- less repeated description;
- easier comparison with human AD and dialogue ground truth.

**Risk and limitation**

Persisted model observations can also persist mistakes. Raw observations must
remain distinguishable from consolidated facts, and every fact should retain
its source frame timestamps. A database cannot correct an incorrect ASR gap by
itself.

### 15. Event-centered AD placement inside large gaps

**Status:** Implemented and unit tested; awaiting full Lanta validation

**Previous behavior being replaced**

For a gap, the pipeline samples four frames between up to eight seconds before
the gap and the gap end. Qwen produces one untimed description. After TTS, the
narration is centered in the full speech gap.

**Design implemented**

1. Coarsely sample a large gap at low resolution.
2. Combine frame similarity, motion, confirmed cuts, soft candidates, object
   changes, and audio changes into event candidates.
3. Densely sample only around the strongest candidate timestamps.
4. Ask Qwen to return event start/end and evidence timestamps with each
   description.
5. Fit TTS into safe candidate slots and minimize distance from the event,
   dialogue overlap, important-sound overlap, shot-crossing, and excessive
   narration delay.
6. Permit multiple non-redundant descriptions in a long gap when enough safe
   time exists.

**Implementation update (2026-11-19)**

- Large gaps are sampled on a low-cost time grid enriched with confirmed cuts
  and soft candidates.
- CPU pixel/histogram change plus boundary bonuses select up to six frames.
- Every selected frame carries timestamp, shot, scene, salience, and role.
- Qwen must return `event_start`, `event_end`, and supporting timestamps.
- Returned timestamps are snapped to frames that were actually decoded.
- TTS is placed near `event_start`; a cue is rejected when it can fit only by
  describing a late event too early.
- Scene IDs are prompt context only and cannot block local event selection.
- Multiple AD events inside one gap remain future work; the current
  implementation still returns at most one event per candidate gap.

**Why this is better than the nearest single frame**

A single nearest frame may show only the middle or end of an action. Placement
should use an event interval and begin after the action becomes understandable,
while still finishing before dialogue resumes.

**How this handles missed scene boundaries**

The scheduler uses local micro-events rather than treating scene IDs as gates.
Correct shot/scene results improve its evidence, but a globally merged scene
does not prevent local action detection or placement.

### 16. First event-aware Lanta validation

**Status:** Completed run; placement mechanism validated, decision quality still
requires correction

**Run information**

- Date: 2026-11-19
- Slurm job: `6694977`
- Git implementation: `f0bb7b7`
- Input duration: 178.584 seconds
- Output: `outputs/real-scene-01-event-aware-v1-ad.mp4`
- Work directory: `outputs/real-scene-01-event-aware-v1-work`
- Evidence-frame limit: 6 per candidate gap

**Result summary**

- total processing time: 123.167 seconds;
- real-time factor: 0.6897;
- 7 candidate gaps were processed;
- 1 final AD event was accepted;
- 1 initially accepted event was rejected because no safe post-event TTS slot
  remained;
- 0 seconds of measured dialogue overlap;
- 1 event-aligned cue;
- mean cue-start offset from recorded event: 0.150 seconds;
- SQLite indexing/finalization added only about 0.048 seconds;
- Qwen decisions took 33.583 seconds for seven gaps and six frames per gap;
- peak Qwen decision allocation was approximately 7688 MB.

**Accepted AD event**

- candidate gap: 146.930–159.610 seconds;
- description: "the man walks away from the desk and out of the room.";
- evidence timestamps: 145.946, 146.913, 147.781, 148.548, 151.451,
  and 159.559 seconds;
- recorded event timestamp: 148.548 seconds;
- cue: 148.698–152.346 seconds;
- TTS duration: 3.648 seconds;
- placement method: `event_aligned`.

Frame inspection showed the man beginning to leave around 146.913 seconds,
continuing through the cut at 148.548 seconds, and being gone by 151.451
seconds. The narration therefore overlaps the visible action and ends shortly
after the exit. This is materially better than centering the sentence in the
entire 12.68-second gap.

**Important limitation of the accepted event**

Qwen did not return the requested event timestamp. The pipeline selected
148.548 seconds through `highest_salience_evidence_frame`; that timestamp is a
hard cut inside the action, not the verified beginning of the action. Placement
worked, but model-grounded temporal localization was not validated.

**Other decision problems exposed**

1. Four gaps returned `WAIT` with importance 0.9 and reasons that described
   visible actions rather than explaining why AD was unnecessary. These outputs
   are internally inconsistent.
2. Gap 4 failed because Qwen output contained no parseable JSON object.
3. Both initially accepted AD decisions omitted usable model timestamps and
   required the salience fallback.
4. Gap 7 repeated the leaving action near 166.733 seconds instead of recognizing
   it as already described; it was ultimately rejected only because TTS could
   not fit safely.
5. The 53.07-second first gap selected frames heavily around early title cuts
   and the cut at 49.783 seconds. Six frames did not preserve adequate temporal
   coverage of the long interval, including the action previously observed near
   31.72 seconds.
6. When TTS rejects a proposed event, the final decision currently overwrites
   the proposed description and reason, reducing auditability.

**Runtime interpretation**

The total was 11.385 seconds lower than the earlier 134.552-second profiled run,
but this is not a controlled speed comparison because gap count and decision
work changed. ASR decreased from 88.797 to 57.167 seconds, while Qwen decision
time increased from 6.975 to 33.583 seconds because seven gaps and more frames
were processed.

**Decision from this experiment**

Keep the event-aware TTS scheduler and SQLite evidence store. Before evaluating
description quality again:

1. preserve temporal coverage in long gaps by selecting evidence per time bin
   or processing bounded micro-windows;
2. request frame identifiers rather than floating-point timestamps and map the
   returned IDs to timestamps in code;
3. add one structured-output repair retry and log the raw model output;
4. reject or retry contradictory high-importance `WAIT` outputs;
5. preserve the original model proposal separately from the final post-TTS
   decision;
6. compare each new cue with human AD timing after these output-contract fixes.

### 17. Phase 1 visual decisions

**Status:** Implemented on `ad-decision-phase-1`. Qwen evaluation on Lanta is pending.

Job `6694977` concentrated six images near the edges of the 53-second opening
gap. Both AD proposals also relied on salience for timing, and one response
failed JSON parsing. The new sampler gives each consecutive window of up to
12 seconds its own frame budget, so the middle of the gap gets reviewed.

Qwen now proposes a visual event with numbered supporting frames and the first
frame that supports the full description. Python validates those IDs, retries
one invalid response, and applies the AD policy based on importance,
uncertainty, and whether dialogue already communicates the event. The window
audit is written before TTS to `ad-proposals.json`. Timing comes from the
cited frames, and narration must start at or after the description-ready
frame. The earliest eligible window supplies one proposal per speech gap.

All 27 Conda tests passed. A local scan of the real opening covered all five
windows and selected a frame at 31.999 seconds. On Lanta, compare job
`6694977` with the new run using the same clip, models and per-call frame
count. Review frame-ID-grounded cues, retry and failure counts, dialogue
overlap, Qwen time, and peak GPU memory.

### 18. Multi-event scheduling and bounded visual review

**Status:** Implemented and tested on Lanta in job `6700444`.

The initial Phase 1 scheduler advanced just the first eligible visual proposal
in each gap. The multi-event planner keeps distinct proposals and fits each
measured TTS clip after the frame that supports its full description. Nearby
potential duplicates can trigger a visual comparison. An event that appears
too late for its sentence can trigger a short scan for earlier supporting
evidence. These reviews share a configurable video-wide Qwen call budget.

The seven gaps from job `6694977` produce 12 initial windows under the
12-second maximum. Budgeting two extra calls at 4.8 seconds each gives a
67.2-second estimate for the decision stage before initial retries. Compare
`AD_PLAN=single`, `AD_PLAN=multi EVENT_FOLLOWUPS=0`, and
`AD_PLAN=multi EVENT_FOLLOWUPS=2` with the same input and models. Review
useful cues added, false duplicates removed, cue conflicts, actual extra-call
time, and peak GPU memory.

#### Lanta result for job 6700444

The 178.584-second clip finished in 149.763 seconds, compared with 123.167
seconds for job `6694977`. The CUDA decision stage took 66.762 seconds and
peaked at 7687 MiB of PyTorch allocated memory, essentially the previous peak.
The four delivered cues all came from the opening dialogue gap.

| Cue seconds | Proposal category |
|---|---|
| 8.859–13.179 | On-screen text |
| 17.701–20.757 | On-screen text |
| 29.246–33.166 | On-screen text |
| 36.019–38.819 | Action |

All four cues cited visual frame IDs and started about 0.15 seconds after
their model-selected description-ready frame. The report's 3.095-second
mean offset is measured from the earliest event evidence. The pipeline
reported zero overlap against the detected speech intervals and zero
cue conflicts.

The WebVTT and source frames revealed a separate problem with readiness.
The *Ask Dad* title and Joseph A. Jackson credit are clear at 3.804 and
5.572 seconds. The cue starts at 8.859 seconds during the dissolve to
production credits and continues after the title is gone. The Players
cue starts during the dissolve into the cast list and refers to the list
generically. The Educational Pictures cue matches the incoming logo.
The action cue starts at 36.019 seconds on an almost black frame. The
woman is visible by 37.5 seconds, already beside a desk. The later frames
support her walking across the room, while the cue claims she walks into
it. The 35.869-second ready ID cites a nearly black frame. A valid ID
therefore confirms frame alignment in code while leaving semantic support
to be evaluated.

Eleven of the 12 initial windows needed a retry and seven still failed
validation. The logged errors involve invalid image IDs and citations of
context-only frames. The single targeted timing review added 2.063 seconds.
The original late proposal was retained and subsequently rejected because
its TTS could not fit. No duplicate proposals were removed. These results
show that multiple cues can fit in a long gap. For this run the more frequent
extra work came from initial validation retries, so inspect the raw outputs
and fix the frame-ID contract before raising the follow-up budget. Review
selected readiness around fades and dissolves as a separate quality check.

### 19. Fade evidence and action readiness

**Status:** Verified locally and run on Lanta in job `6700693`. The fade cue starts after the picture returns. Wording and late placement still need improvement.

- A local CPU comparison on `real-scene-01.mp4` found 13 hard cuts with each
  detector. PySceneDetect `ContentDetector` and the OpenCV fallback agreed on
  12 cuts. The median timings were 1.654 and 1.416 seconds, respectively.
- PySceneDetect `ThresholdDetector` reported a fade boundary at 36.503 seconds
  with intensity threshold 12. The prototype brightness-and-detail check
  identified a sustained near-blank interval from 35.335 to 37.437 seconds.
- Job `6700444` cited frame ID 3 at 35.869 seconds, when the mean brightness
  was about 1.77 out of 255. The action narration began at 36.019 seconds. The
  woman is clearly visible crossing the room at the sampled frame at 38.772
  seconds. That image can support a description of her crossing. A claim
  that she enters the room requires its own visual evidence.
- The existing soft-transition scan now reports sustained near-blank ranges
  in `shot-boundary-validation.json`. The evidence sampler also records
  `near_blank` on each selected frame. Qwen gets explicit lists of eligible
  evidence IDs and action anchor IDs. The validator rejects action anchors
  marked near-blank. The existing retry can supply a valid anchor, after which
  the usual readiness and TTS checks apply.
- A regression test replays the relevant Lanta IDs with scripted model
  responses. The validator rejects 35.869 seconds, accepts a valid retry at
  38.772 seconds, and returns WAIT after two invalid responses. A separate
  test checks that a dark frame with visible detail can stay eligible.

#### Lanta result for job 6700693

The patched run completed with Slurm exit code `0:0` and elapsed time
`00:03:06`. It produced six placements. The opening gap contained five
cues at 3.954–8.386, 13.030–15.958, 25.409–29.009, 38.922–41.402, and
46.663–49.271 seconds. A later cue ran at 151.601–154.385 seconds.

The cue around the opening fade now begins at 38.922 seconds versus
36.019 seconds in job `6700444`. This is consistent with the scheduler's
0.15-second offset from the sampled 38.772-second frame where the woman
is visible. The placement log still lists early event evidence at
35.869 seconds. This event range can include fade frames while a later
frame determines cue start. The pasted output contains no near-blank
rejection line, so it does not show whether the validator rejected an
attempt or Qwen chose a clearer frame on its own.

The AD decision stage took 42.175 seconds versus 66.762 seconds in the
earlier run, with peak PyTorch allocation essentially unchanged at
7687 MiB. Pipeline wall time was 124.808 seconds versus 149.763 seconds.
On the same 12 initial windows, Qwen used 14 initial attempts versus 23,
retried two windows versus 11, and ended with two invalid windows versus
seven. The two extra follow-up calls took 2.977 seconds. The changed
prompt and guard were tested together, so the speed gain is an observed
run difference. Five proposed cues could not fit a safe slot, up from
one. The report's TTS fit rate of 1.0 covers only delivered cues.

The WebVTT and source-frame review confirmed that the *Ask Dad* cue now
matches its card. The credits and cast cues refer to the correct cards
in generic terms. Around 38.922 seconds the woman is already inside the
room and moves across it, so “walks into a room” still makes an unsupported
entrance claim. At 46.663 seconds she is already at the desk and is seated
by 49.271 seconds, making “walks towards a desk” late for the observed
action. The man is visibly walking away at 147.781 seconds, but the cue
starts at 151.601 seconds on the empty desk shot. The next comparison
should check whether each exact verb is supported near cue start and
track slot rejections separately from TTS fit among delivered cues.

The local seek/decode/resize benchmark measured 1.71 seconds for 97
one-second samples across the 12 windows, a baseline for a separate
sampling experiment.

## 20. Compact offline CPU runs on two new videos

On 2026-11-21, the Mac ran the full pipeline with Whisper Tiny English,
SmolVLM-256M-Instruct, and MMS-TTS English in an isolated Conda runtime.
The local checkpoints and runtime were prepared in advance. The runs kept
inference offline and used CPU for every measured stage. See
[local setup and source credits](local-cpu-test.md) for the commands.

| Run | Clip | Shots / scenes | Candidate gaps | AD cues | ASR | Visual decisions | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apollo 11, initial image tiling | 74.583 s | 1 / 1 | 8 | 4 | 15.384 s | 115.807 s | 144.639 s |
| Apollo 11, one image per window | 74.583 s | 1 / 1 | 8 | 3 | 13.650 s | 12.079 s | 36.242 s |
| States of water, one image per window | 79.335 s | 7 / 1 | 1 | 1 | 92.601 s | 1.273 s | 101.121 s |

- The existing Mac environment exposed an incompatible TorchVision module
  and failed before inference. The successful runs used the isolated Conda
  runtime and explicitly linked only the existing OpenCV and Pillow modules.
- The initial Apollo run used the model processor's default image tiling.
  Disabling its resize and splitting and padding the selected frame to its
  image size produced nine vision crops for nine windows in the rerun. The
  visual decision stage was 9.6 times faster on this input. The two runs
  generated different captions, so this is a measured speed difference with
  a change in the visual input representation.
- The optimized Apollo output misidentifies the dim footage as a ship on a
  river at 4.983 s and confuses the spacecraft for a building at 28.733 s.
  The ladder caption at 52.192 s identifies the visible object. The water
  clip's only cue (3.754–6.314 s) describes a person using an ice machine,
  consistent with the sampled frame showing a cup at the dispenser. These
  test clips have no imported human AD or dialogue reference.
- Each MP4 passed FFmpeg decode and includes selectable original and AD
  audio. The profiler measured zero overlap with automatically detected
  speech. The run folders also retain transcript, gaps, shots, evidence,
  AD decisions, narration, captions, and runtime logs for review.
- Outputs are under `outputs/local-test-apollo11-aldrin`,
  `outputs/local-test-apollo11-single-image`, and
  `outputs/local-test-states-of-water`.

#### Water clip audio diagnosis

The source WebM and the prepared MP4 each have a stereo track with a peak
of negative infinity dB in both channels. All 1,269,529 PCM samples sent
to Whisper were zero. Whisper Tiny via Transformers repeated “Thank you
for watching” on the silent input and produced 804 timestamped word
entries in 92.601 seconds. The duration validator rejected 742 entries
and kept 62 hallucinated words. Those words produced about 68 seconds of
false dialogue and left only the 0.200–6.490 s AD gap. The zero-overlap
metric used that false dialogue mask.

#### Silent-track fix and rerun

The pipeline now checks the extracted 16-bit waveform before loading ASR.
An all-zero waveform skips inference and records `silent_pcm`; any
nonzero sample keeps the usual transcription path. On the same water
clip, the check took 0.001 seconds and the transcript was empty. The
eligible gap expanded to 0.200–79.135 s, with seven visual windows and
seven generated cues. Wall time fell from 101.121 to 24.999 seconds. The
new two-track MP4 passed decode validation. One cue describes a person
looking out a window around 32 seconds, where the frame shows the person
drinking from a glass. That caption is a remaining visual-model error.

The Apollo 11 regression run still invoked Whisper and reproduced all 118
raw words, 56 validated words, and the previous gap timeline. The local
unit suite passed all 34 tests, including a WAV that starts with several
seconds of silence and ends with a nonzero sample.

The revised water package is `outputs/local-test-states-of-water-silence-check`.
A pending experiment is to evaluate voice activity detection on clips that
contain music, background sound, or quiet speech.

#### Direct narration wording

The water clip included “I see a glass with water on top of a table.” A
trial with revised SmolVLM prompt wording delivered only two cues because
five windows returned incomplete captions such as “Cooking.” The final
version kept the previous prompt and removes leading phrases such as
“I see,” “we can see,” and “the image shows” before cue selection and
synthesis. The shared cleanup preserves visible actors and quoted text
inside a caption. It also runs before the Qwen word-budget check.

The local water rerun reproduced all seven raw captions and delivered
seven cues. At 12.295–15.239 s, the exported caption and TTS input read
“A glass with water on top of a table.” The regenerated MP4 passed decode
validation. The test suite passed all 35 tests. The revised package is
`outputs/local-test-states-of-water-narration-style`.

#### HD color clips prepared for the next tests

- [Up Close With the Oregon Spotted Frog](https://commons.wikimedia.org/wiki/File:Up_Close_With_the_Oregon_Spotted_Frog.webm),
  U.S. Fish & Wildlife Service, is a 1080p landscape clip of about 1:45.
  The [timed English captions](https://commons.wikimedia.org/wiki/TimedText:Up_Close_With_the_Oregon_Spotted_Frog.webm.en.srt)
  mark speech, birds, and pauses. The MP4 is
  `inputs/local-tests/oregon-spotted-frog/original.mp4`.
- [NASA and SpaceX Demo-2 Launch Recap](https://commons.wikimedia.org/wiki/File:Launch_Recap_NASA_and_SpaceX_fly_Astronauts_to_the_Space_Station.webm)
  is a 720p landscape clip of about 1:19. The edited launch footage can
  exercise shot segmentation and event placement. The MP4 is
  `inputs/local-tests/demo2-launch-recap/original.mp4`.

Each input folder includes its original WebM, an MP4 at the source
resolution with sound, and source credit. Pipeline runs are pending.

## 21. Offline CPU comparison for narration rewriting

On 2026-11-22, three Qwen3 text checkpoints rewrote the same four drafts
from the local video runs with the same prompt and word budgets. The
benchmark used the Conda build of llama.cpp 12418, Q4_K_M checkpoints,
four CPU threads, no GPU offload, a 1,024-token context, and at most 24
generated tokens. Each draft launched its own CLI process on the Apple
M3 Pro (18 GB RAM). The inference column uses llama.cpp's recorded
prompt-plus-generation time and excludes process startup and model load.

| Model | Weight file (GiB) | Median inference | Median process wall time |
|---|---:|---:|---:|
| Qwen3-0.6B | 0.37 | 0.17 s | 0.73 s |
| Qwen3-1.7B | 1.04 | 0.36 s | 1.59 s |
| Qwen3-4B-Instruct-2507 | 2.33 | 0.86 s | 5.51 s |

The 0.6B model repeated “I see.” The 1.7B model rewrote the cue as “A
glass with water on a table” and followed all four word budgets. The 4B
model added “in sink” to a draft that only said someone washes vegetables.
All three saw text alone. These timings and examples support trying 1.7B
as a cue editor, with a factuality check and the existing safe-slot
scheduler. Audio classification remains a separate experiment. The
runtime and test artifacts are local under `outputs/cpu-llm-runtime` and
`outputs/cpu-llm-benchmark`; the benchmark has no effect on normal runs.

## 22. AD preparation with dialogue from the same shot

An optional Qwen3-1.7B CPU stage now edits selected VLM drafts between
visual planning and TTS. It reads up to eight seconds of preceding
Whisper words within the shot that contains the visual anchor. It only
accepts a completion of an unfinished draft when a prior nearby visual
caption in that shot supports the completion. A text-only smoke test
replayed “A person is holding a.” The model completed it as “A person
is holding a glass” with supporting visual text. The cue stayed on hold
when “glass” appeared only in the dialogue. Those inputs were test
fixtures for the exact example.

The 1080p frog run generated five cues. AD preparation took 17.981 s of a
78.875 s run with eight separate llama.cpp invocations. It accepted six
drafts, one with changed wording, and held two because it produced no
complete line within budget. TTS rejected a further cue for slot length.
The AD prep step shortened the cue at 32.616 s to “Water is visible in the
palm.” The [English source captions](https://commons.wikimedia.org/wiki/TimedText:Up_Close_With_the_Oregon_Spotted_Frog.webm.en.srt)
mark speech over that cue and the cue beginning at 18.869 s. The current
Whisper speech mask missed those intervals. The five automatic cues still
need visual and speech-overlap review.

Artifacts are in `outputs/local-test-oregon-spotted-frog-ad-prepared`.
`work/ad-preparation.json` records each draft, dialogue, corroboration,
prepared text, and timing. The next test should compare dialogue against
the source captions and measure a persistent model process if cue-editing
latency matters.

#### Correct a visual object using identifying dialogue

In the frog run, the visual draft at 18.719 s labeled the material on a
hand as dirt and debris. The evidence frame shows an egg mass, and the
preceding same-shot transcript says “an example of an egg mass.” The
original vocabulary check prevented the preparer from using the new noun.

The revised prompt highlights direct spoken identifications and gives
examples for correcting a held object's label, keeping an object when the
dialogue discusses an unrelated topic, and shortening a cue. The editor
returns a cue and an optional quoted reference in JSON. Validation checks
the visual handling context and matches the new noun to a direct phrase
such as “an example of.” It can recover the quoted phrase from the cue and
dialogue when the model leaves the reference field empty.

Replaying the original frame caption and Whisper context produced “A
person holds an egg mass.” The verification recorded `egg mass` in 2.892 s
on CPU. Unit coverage exercises an unrelated mention, dialogue across
the cut, and a model that invents a jar. The suite passed all 37 tests.

The full frog rerun wrote and synthesized the new line at 18.869–21.621 s.
AD preparation took 21.987 s on CPU. The full run took 83.154 s and
exported four cues in `outputs/local-test-oregon-spotted-frog-contextual-ad`.
The egg-mass cue remains inside speech according to the reference captions.
This run verifies the wording and synthesis path, while dialogue timing
still needs its own evaluation.

#### Timeline review in AD Review Studio

The timeline now plots detected shots and grouped scenes as seekable
ranges, with a separate lane for frame timestamps. The compact model
uses its recorded single caption frame. Qwen shows recorded window inputs
and highlights a recorded cue anchor. For older runs with no window
artifacts, the UI recovers timestamps from decision evidence when present.

Browser verification with the frog package showed 12 shots, six scenes,
and nine caption frames. Clicking its 18.719 s point sought to 18.7187 s
and showed the raw visual draft. The older Ask Dad Lanta artifacts showed
14 shots, one scene, and four legacy evidence timestamps in a data check.

The frame inspector displays the saved raw caption or Qwen response for
each model attempt and leaves the field blank when the run lacks raw text.
Browser checks on the frog run verified the raw egg-mass draft at 18.719 s
and the still-visible raw caption for the rejected window at 71.471 s.
A data check verified multiple Qwen replies, failed attempts with blank
fields, and the legacy evidence fallback.

#### Dialogue and cue audit of the latest frog run

The audit used the 17 English source caption intervals containing speech
as a timing reference and excluded the two sound-only or silence captions.
The Whisper-derived speech mask covered 53.580 s, the reference covered
73.650 s, and their intersection was 45.446 s. This gives 84.8% temporal
precision and 61.7% recall, with 28.204 s missed and 8.134 s marked as
speech outside the caption intervals. Subtitle bounds are a proxy for
speech timing.

Two of four delivered cues intersected the reference intervals by 4.754 s
in total. The egg-mass cue at 18.869–21.621 s overlapped throughout. The
plant cue at 52.536–55.608 s overlapped from 53.606 s onward. The run's
reported zero overlap was measured against its own detected speech mask.
Frame review also found that the bird at 7.341 s is part of a sign and
that the clear frog close-up at 76.777 s produced a draft that TTS could
not place. These cases separate dialogue recall, visual accuracy, and
placement limits for the next comparison.

#### Final cue editing instruction

The Qwen3-1.7B preparer now asks which visible detail the listener would
otherwise miss. Its instruction includes shortening, same-shot object
identification, and a `WAIT` case for information already spoken. The
preparer honors a valid `WAIT` and logs the hold reason. An exact action
match after removing a generic subject can also hold a cue before inference.
The scheduler still bases placement on the speech mask and TTS duration.

In CPU replays the frog draft became “A person shows an egg mass,” a
five-word limit produced “A person lifts a glass,” and the exact spoken
window-closing action was held without a model call. All 39 tests passed.
The replays are saved as `outputs/ad-preparer-final-editor-frog-replay.json`
and `outputs/ad-preparer-final-editor-controls.json`.

#### Show the preparer's inputs for each AD cue

The preparer logs the actual system message, serialized context, and
response schema in `llm_input` before it starts a model request. The
decision keeps its existing structured context. Skipped requests record
`llm_input: null`. The browser matches an exported cue to that record
through the decision index and the original cue timestamps.

The frog rerun in `outputs/local-test-oregon-spotted-frog-llm-inputs`
exported four cues in 82.691 s. Browser checks verified that selecting
the 18.869 s egg-mass cue showed decision 3 and its saved messages.
Selecting the earlier monument cue switched the context to decision 2.
An older frog package still showed context with its system prompt
unavailable. The rerun also delivered a poor caption at 52.536 s, so
the output remains a review sample.

#### Earlier scene context and a separate reasoning budget

The editor now receives earlier dialogue, the latest earlier prepared
cue, the current scene, and up to three earlier prepared cues in that
scene. Earlier dialogue is limited to 36 words from the previous 30 s,
before the current same-shot dialogue window. Prior cues describe
preparation candidates. Their TTS placement is checked later. The
current shot's identifying dialogue remains the source for grounding
object-name changes.

The default CPU path keeps the 72-token limit for final JSON and uses a
2,048-token context. The optional two-pass path has an independent
reasoning token cap. It carries the generated planning text in memory to
the constrained final step. The audit and narration retain the final
reply and discard the planning text.

Two fixed-input frog comparisons took 2.985–3.821 s in the direct mode
and 8.424–8.636 s with 128 reasoning tokens. Both modes returned JSON.
The direct egg-mass reply passed the evidence guard. The reasoning reply
reused the prompt example's “cluster of tiny seeds,” which the guard
rejected. At 32.466 s, the direct reply echoed the prior cue and the
reasoning reply changed the draft wording beyond its permitted
vocabulary. Both failed validation. Keep the faster mode as the default
while comparing reasoning on more cases. All 42 tests passed. The paired
results are in `outputs/ad-preparer-reasoning-comparison.json`.

#### Studio job launch with the local preparer

The 7863 preview had been started in review mode without a model
directory, so its capabilities disabled the generation button. It now
runs through the compact Conda launcher with the local checkpoints
and the optional Qwen3 preparer enabled. The server forwards the
preparer flags to newly submitted jobs.

A browser-submitted frog job selected CPU under Auto and finished in
90.798 s. Studio opened the generated run with two AD cues. The output
passed decode validation and included five recorded model requests
in the preparation artifact.

#### SmolVLM evidence budget at 96 tokens

The compact VLM now defaults to 96 generated tokens per frame. The
visual proposal keeps the raw response and its token count. When the
response reaches the cap after at least one full sentence, the evidence
passed to the preparer drops an unfinished trailing sentence. The short
fallback caption uses the first sentence. The finalizer receives the
full evidence with its own narration word budget.

On two fixed frog frames, the 28-token calls took 1.014–1.620 s and the
96-token calls took 1.801–1.854 s. Both limits were reached in these
comparisons. The longer responses included more visual detail and still
misidentified the egg-mass frame as hair. The raw comparison is saved
in `outputs/smolvlm-cap-comparison.json`.

The full frog rerun reached the 96-token cap in all nine windows. The
VLM stage took 25.516 s. Eight requests reached the preparer and it
received evidence up to 406 characters. The pipeline exported five
cues in 97.673 s and passed decode validation. The egg-mass cue was
grounded by the same-shot dialogue. The opening incorrectly describes
a humanoid robot, so the larger cap is a context improvement with
remaining visual errors. All 44 tests passed. The package is in
`outputs/local-test-oregon-spotted-frog-96-tokens`.

#### Reasons for skipped gaps and VLM windows

The pipeline now records detected breaks that are too short after speech
protection or exceed the scan limit. Each inspected window preserves its
raw reply and records its final cue timestamp or the stage and reason it
was held. Studio displays the same outcome from the gap and frame lanes.

The local frog rerun finished in 121.924 s, passed decode validation, and
recorded 7 gaps, 9 VLM windows, and 5 cues. Three windows stopped during
AD preparation and one at narration placement. In Studio, gap 5 showed
that no complete sentence fit the word budget, and gap 6 showed no safe
post-event slot. Both still displayed their raw captions. The 18.719 s
frame showed its placed cue. All 46 tests passed, including short breaks,
the scan limit, and empty replies. The package is in
`outputs/local-test-oregon-spotted-frog-gap-review`. A new Lanta run can
verify these diagnostics with the Qwen visual backend.

#### Lanta GPU package for Studio

The Slurm script's `--studio-package` mode writes a job-numbered run
directory and archives it after successful inference and output validation.
The folder includes both videos, pipeline artifacts, and any supplied
source metadata or reference subtitles. The ready-to-upload frog input
is in `outputs/lanta-upload/oregon-spotted-frog`. Its 1920×1080,
104.780-second H.264/AAC MP4 is byte-for-byte identical to the local
CPU input. The upload includes the pipeline source needed for gap and
window diagnostics.

A local smoke test exercised the Slurm script's packaging path with
mocked cluster commands and completed CPU artifacts. Both videos matched
after extraction. Studio imported the folder and displayed the cues,
dialogue, gap and frame lanes, and runtime summary. The Qwen inference
run on Lanta completed as job `6703625`.

#### Frog Qwen GPU run on Lanta

The downloaded package `oregon-spotted-frog-qwen-gpu-6703625` contains
the same byte-for-byte 1080p frog input as the CPU run. The GPU profile
used Whisper Small English, Qwen2.5-VL-3B-Instruct with six source-size
images per window, and MMS-TTS. The optional AD preparer LLM was disabled.
Whisper yielded seven usable gaps. The opening gap split into two
windows, giving eight in total. The 48 saved frames were submitted
90 times across 15 calls including seven retries. The VLM stage used
242,190 image tokens and took 121.003 s out of 219.466 s.

Five windows returned only exclamation marks on both attempts. Two
returned parseable events whose descriptions exceeded the 9- or
4-word budgets. The only accepted cue described the animated logo
landscape and continued over cuts at 4.238 s and 6.974 s. The frog
in cupped hands at 72.239 s was visible and named in the raw reply,
but no cue reached TTS for that window. The egg-mass window at
16.510–26.410 s returned only punctuation despite having visible
evidence and dialogue identifying the egg mass.

To isolate the failures, replay those saved windows with fixed timings
and prompt. Change the image size first, then the number of frames.
Compare schema validity, evidence accuracy, and latency before rerunning
the whole video. Review word fitting and cue end times separately.

#### Enable the local Qwen3 AD preparer on Lanta

Job `6703625` included the shared pipeline diagnostics. Its launcher
did not enable the Qwen3 editor. The refreshed input code snapshot
supports the CPU preparer through `AD_PREPARER=1` and an optional
reasoning budget. When enabled with the Qwen visual backend, a valid
visual observation can reach the preparer at full length. The final
cue is checked against the gap's word budget before TTS. Studio still
reads the exact prep prompt and context from `work/ad-preparation.json`.
The launcher also exposes the visual input limit via
`EVIDENCE_MAX_EDGE`.

All 47 tests passed. A shell smoke test exercised both launcher modes
and confirmed the prep artifacts are in the archive. A replay of the
archived gap 5 observation with the real local Qwen3 model confirmed
the full draft reached the preparer. Its seven-word reply exceeded
the four-word budget, so the guard still held the cue. Two prompt
variants also failed the length or evidence check and were discarded.
The Linux Conda runtime and new GPU run still need to be verified on
Lanta. Non-interactive SSH could not authenticate.

#### Sync the Lanta runtime through Git

Published the code-only branch `lanta-studio-qwen3`. Commit `b4ee3e5`
shares the pipeline stages and their tests. Commit `a72ab34` adds the
Lanta launcher, Studio packaging, and setup instructions. All 47 tests
passed from a clean branch worktree. To use the Git checkout with the
existing frog input, set `REPO_DIR="$PWD"` when submitting. The input
folder still contains the earlier copied source snapshot.

#### Lanta job 6703910 finished

The submitted job completed in 4:46 of Slurm wall time and exported
`oregon-spotted-frog-qwen-gpu-6703910.tar`. The reported pipeline
time was 224.269 s, compared with 219.466 s in job `6703625`.
Invalid VLM windows fell from seven to two and retried windows from
seven to zero. There was one event-aligned cue and two candidates
without safe placement slots. The full artifact review is pending
transfer. Check the preparer inputs and replies, per-stage timing,
the two placement rejections, and the final cue against the video.

#### Review of the downloaded job 6703910 artifacts

All eight initial VLM calls returned valid, accepted proposals. Both
timing follow-ups failed validation. Five candidates stopped at AD
preparation and two stopped after speech synthesis. The one exported
cue describes the agency sign at 7.124–13.412 s. It used the visual
draft as a fallback after the preparer introduced the verb “appears.”

The clearest lost cue is Gap 2. The preparer returned “A person shows
an egg mass” at six words with an 18-word budget. The evidence check
failed to detect “an example of an egg mass” nested inside “here's an
example of an egg mass.” A check with the saved text reproduced the
failure and confirmed that extracting the inner phrase makes the same
cue pass. Gaps 3 and 6 likewise failed the strict draft vocabulary
check within budget. Gaps 4 and 5 exceeded their budgets. The reported
`no_complete_description_within_word_budget` code conflates these
different causes. Gap 5's sampled image shows a juvenile frog, while
the VLM repeated an earlier egg-mass description.

The second sign cue synthesized 6.144 s of audio with 1.943 s available
after its visual anchor. Gap 7 synthesized 2.944 s against a 2.870 s
whole-gap allowance after margins, with only 0.068 s after its anchor.
Grounded cues did not get a shorter TTS retry. The VLM stage fell from
121.003 s to 33.976 s, while the new CPU preparer took 97.692 s.
The next experiments should fix the evidence parser and test
anchor-aware cue length on the saved candidates before rerunning vision.

#### Recover grounded cues after visual review

The preparer now recognizes nested same-shot references such as “here's
an example of an egg mass,” accepts limited supported inflection changes,
and records separate reasons for grounding, word budget, model errors,
and insufficient time. It sees the seconds available after the anchor.
If a grounded cue synthesizes too long, it can receive one measured,
validated rewrite. Studio shows the preparer reply, visual validation
errors, and measured TTS fit in the gap and frame views. The VLM no longer
receives earlier visual drafts when the preparer is enabled, and a
timing follow-up can start at an earlier cited frame.

Local replay reused the saved Qwen proposals from job `6703910` and ran
Qwen3 and MMS-TTS on CPU. It produced two cues and passed FFmpeg decode
validation. The recovered egg-mass cue runs from 22.572 to 25.084 s.
Three candidates had too little time after their saved anchors to call
the preparer. Three other replies exceeded the resulting word budgets.
All 50 tests passed, including a measured TTS retry, and Studio's timeline
rendering was checked against the replay JSON. Replay files are in
`outputs/lanta-6703910-ad-replay`. Commit `59b6267` includes the
pipeline and tests on `lanta-studio-qwen3`. A fresh GPU run is needed
to measure the change in VLM grounding and anchor selection.

#### Describe uncovered scenes and flag dialogue overlap

The default pipeline now reviews the opening of scenes without a
rendered cue after the gap pass. It places at most one grounded
fallback cue in a scene. The scheduler prefers a nearby dialogue-free
slot, then minimizes measured overlap with detected speech while
avoiding other AD cues. The decision JSON, VTT notes, Studio scene lane,
and cue list record dialogue overlap. Scene fallback has separate stage
timings and counts. Set `SCENE_FALLBACK=0` in the Slurm launch to use
only the speech-gap pass.

An offline CPU test on a 12-second frog excerpt found zero candidate
gaps and rendered one scene fallback cue at 1.752–4.872 s. The measured
overlap was 3.120 s. Decode validation and all 52 tests passed. A
Studio rendering check confirmed the flag on the scene lane and that
moving a cue recomputes its overlap. The import folder is
`outputs/scene-fallback-frog`. The pipeline change is commit
`516c5ee` on the Lanta branch. A GPU run with Qwen remains to be tested.

#### English and Thai narration from completed Lanta cues

Studio can translate the English cues to editable Thai using a local
Qwen3 GGUF and synthesize each language against the original soundtrack.
Preview switches the audio language independently of the English, Thai,
or combined captions. Generated preview audio uses M4A sidecars, and
server-opened run videos are read in place. Export carries both AD audio
tracks when generated and supports a combined bilingual caption track.

Verified with all three cues from job `6704639` on the Mac. The initial
Qwen3 drafts sometimes changed a visible animal, so the translator
supplies and checks a small glossary. The tested Thai frog cue kept the
frog, color, and size. Samantha and Kanya audio passed decode validation
in the exported video with Thai audio and combined captions selected
as the defaults. The browser rendered the English and Thai egg-mass
captions together. All 54 tests passed. Thai speech currently requires
an installed macOS Thai voice.

#### Qwen3-VL-2B offline CPU benchmark on the Mac

**Status:** Single-frame benchmark completed. Full-pipeline integration is pending.

On 2026-11-24, the Apple M3 Pro Mac with 18 GB RAM ran Qwen3-VL-2B-Instruct
using the Conda `llama.cpp=12418=cpu_accelerate_h4eac91a_0` build. The
official Qwen GGUF revision `52d6c8f` supplied Q4_K_M language weights
and a Q8_0 vision projector. Both files occupy 1.55 GB together. Runs used
four CPU threads, a 2,048-token context, a 64-token generation cap, and
temperature zero. The model and vision projector ran without GPU offload.

Each condition used one JPEG with a 640-pixel longest edge and the same
factual-caption instruction. The inputs came from the original videos in
Lanta jobs `6704639` and `6706653`. The dialogue condition supplied one
short transcript excerpt. Each condition was repeated three times per mode.
The fresh mode launched the CLI each time. The resident mode loaded it
once and cleared chat context between requests. The resident CLI used a
space in place of the dialogue prompt's newline.

| Input | Fresh process median | Resident median | Fresh-mode median vision encode |
| --- | ---: | ---: | ---: |
| Frog egg mass at 18.719 s, 640×360 | 6.842 s | 4.130 s | 2.003 s |
| Same frog frame with dialogue | 6.463 s | 4.063 s | 1.913 s |
| Ask Dad title card at 31.720 s, 640×480 | 7.819 s | 5.435 s | 2.866 s |

The resident process took 2.079 s to reach its ready prompt on this run,
after earlier processes had read the checkpoint. macOS `wait4` reported
2.892 GiB peak resident memory across fresh runs and 2.959 GiB for the
resident process. These numbers measure the VLM process. Whole-pipeline
memory remains unmeasured. One traced dialogue-condition call logged
220 image tokens, 1.969 s for vision encoding, 1.126 s to process the image
embeddings, and 0.446 s of text decode over 24 runs.

With the frog frame alone, the model guessed tadpoles or fish. Adding
the egg-mass dialogue excerpt produced a description of eggs. The title
card output picked up three visible text strings. The constrained JSON
smoke test succeeded with `llama-mtmd-cli`. In this Conda build,
`llama-cli` failed to initialize its grammar for the same JSON schema.
The tested CLI is available through `smoke_caption.sh` in the benchmark
folder.

The exact prompts, source frames, raw text, timing traces, and replay
scripts are in `outputs/qwen3-vl-2b-cpu-benchmark/`. The next evaluation
should compare this captioner with SmolVLM on the same held-out frames and
test multi-frame window grounding before offering it as a Studio backend.

#### Qwen3-VL-8B offline CPU comparison on the Mac

**Status:** Matched single-frame benchmark completed on 2026-11-24.

After the Mac had about 21 GiB of free disk space, the official
Qwen3-VL-8B-Instruct GGUF revision `f982a07` was staged under
`models/qwen3-vl-8b-instruct-gguf/`. The Q4_K_M model and Q8_0 vision
projector occupy 5.78 GB together. The language weight file passed its
published SHA-256 check.

The benchmark reused the same two JPEGs, three prompt conditions,
llama.cpp build, CPU settings, and three repeats per mode as the 2B test.

| Input | 8B fresh median | 8B resident median | 2B resident median | 8B vision encode median |
| --- | ---: | ---: | ---: | ---: |
| Frog frame only | 25.616 s | 11.720 s | 4.130 s | 4.201 s |
| Frog frame and dialogue | 25.193 s | 12.180 s | 4.063 s | 4.190 s |
| Ask Dad title card | 29.905 s | 17.447 s | 5.435 s | 5.905 s |

The 8B resident process reached its ready prompt in 11.710 s and peaked
at 7.968 GiB of process RSS. The highest fresh-run peak was 8.147 GiB.
The 2B resident process peaked at 2.959 GiB. These measurements cover
each VLM process in isolation.

8B correctly identified frog eggs from the image alone. 2B guessed
tadpoles or fish and recognized eggs when given dialogue. On the title
card, 2B read all three text strings. 8B omitted “Coronet Talking
Comedies” and inferred that the brand was associated with educational
content. With the dialogue hint, 8B repeated the spoken claim that the
eggs were recently laid. The offline JSON smoke test passed using
`llama-mtmd-cli`, returning “A hand is holding a cluster of frog eggs in
water.”

Keep 2B as the faster Mac baseline and evaluate 8B on difficult visual
examples before considering it for general batch use. The benchmark used
two images and did not test multi-frame event reasoning, final cue
placement, or whole-pipeline memory. The comparison, raw model outputs,
and runnable smoke script are under `outputs/qwen3-vl-8b-cpu-benchmark/`.

#### Same-video comparison of the Mac and Lanta inference profiles

On 2026-11-24 the Mac compact profile reran the 104.780-second Oregon
spotted frog source from Lanta job `6704639`. The inputs matched by
SHA-256. Both runs used the Qwen3-1.7B cue preparer and scene fallback.
The comparison varies ASR and vision checkpoints, frame budgets,
hardware, and code snapshots.

The Mac took 139.889 s and peaked at 2.159 GiB of main-process RSS.
Lanta took 241.439 s and peaked at 5.473 GiB of main-process RSS and
7.366 GiB of PyTorch-allocated VRAM. The main visual stage took
27.337 s for nine single-image Mac calls and 32.967 s for eight initial
Lanta calls plus two follow-ups. Those ten Lanta calls processed
30 image inputs and 8,970 visual tokens. The main and scene-fallback
cue preparation stages together took 49.147 s on the Mac and 87.248 s
on Lanta, both on CPU. Lanta's TTS stage also recorded 10.357 s in
an LLM timing rewrite. Process RSS excludes separate subprocesses.

The Mac exported six cues and Lanta exported three. Both described
the egg mass. Frame inspection found that the Mac's “A post-apocalyptic
world” cue describes an opening graphic, and its face cue is anchored
on an arm and vegetation. The Lanta frog cue is supported by the
close-up at its cited frame.

Against 17 speech-bearing intervals from the source captions, the
Mac's speech mask had 61.71% temporal recall and Lanta's had 73.22%.
The rendered cues overlapped those reference intervals by 6.301 s on
the Mac and 5.968 s on Lanta, compared with their internal speech-mask
scores of 0.000 s and 3.216 s. Subtitle bounds are an approximate
dialogue reference. The Mac output passed FFmpeg decode validation.
The reports, caption audit, and checked frames live in
`outputs/frog-mac-lanta-comparison.kDG2QL/`.

#### Separate Whisper and AD jobs with persistent Studio review

On 2026-11-24, a 12-second excerpt of the Oregon spotted frog video ran
through the native Studio API and two separate worker processes. Whisper
saved one dialogue segment and zero regular gaps in SQLite. The AD
worker resumed from those records and produced one scene-fallback cue
flagged for dialogue overlap. The same compact profile and source run
through the monolithic entry point gave matching transcript, gap, scene,
and selected AD decision fields.

A headless Chrome run uploaded and submitted the clip, streamed the
described video and reopened a finished job. API checks returned HTTP
206 for the original, described MP4, and cue WAV. The job persisted
across a Studio restart. All 59 unit tests passed. Compose configuration
validated. The local Docker engine was unavailable for an image build
or container runtime test. Run artifacts are in
`outputs/split-job-smoke.pHU2SJ/`.

#### Database handoff and AD worker restart on Ask Dad

On 2026-11-24, a new 72.005-second Ask Dad excerpt was uploaded once
through Studio's local API. The AD worker was stopped before Whisper
finished. SQLite committed one transcript segment, five validated
words, and two candidate gaps while the AD worker was down. A fresh
AD worker read the same record and video, skipped ASR, and produced
five cues using the compact CPU profile with the Qwen3-1.7B preparer.
Whisper took about 32 s and AD took about 49 s. The job completed about
84 s after the test started, including worker restart.

After Studio restarted, the database returned the same dialogue and
its integrity check passed. Original and rendered MP4 requests at
multiple offsets and requests to all cue WAVs returned HTTP 206.
The exported gap audit adds AD outcomes while preserving the saved
speech intervals and candidate gaps. All 59 tests passed. Docker
Desktop's engine socket was still unavailable, so this run used
three separate native processes.

The opening candidate gap extended to 65.550 s even though the source
dialogue subtitles start at 50.670 s. The resulting cue at
49.933–53.405 s overlaps the subtitle interval by 2.735 s. Whisper
returned 748 raw words and five survived timestamp validation. This run
confirmed the database handoff and exposed a missed-dialogue case in
the compact ASR profile. The test database, video, and verification
report are under `outputs/split-db-ask-dad.SHn6oQ/`.

#### Docker Compose database recovery and playback on Ask Dad

On 2026-11-25, the Studio, Whisper, and AD Maker images built and ran
on Docker Desktop for Apple Silicon. The Whisper container reached
Studio's API over the Compose network. With AD Maker stopped, Whisper
saved the 72.005-second excerpt's one segment, five validated words,
and two gaps in SQLite. The stored video matched the upload by SHA-256.

The first AD attempt stalled at the second visual window. The same
frame finished in around two seconds with four OpenMP threads and
one OpenBLAS thread. These limits became defaults in Compose. The
recreated AD container reclaimed the same queued job after the lease
expired, loaded the saved dialogue, completed seven visual windows
in 14.514 s, and rendered six cues. The initial Whisper worker took
97.902 s and the successful capped AD attempt took 126.946 s, including
86.813 s in cue preparation. The retry and lease wait are excluded
from the stage times.

SQLite integrity passed and the dialogue record was unchanged after
AD completed. Studio reopened the saved job after restart, both MP4s
and every cue WAV returned HTTP 206, and Chrome sought to 39 s on the
streamed result. The same Whisper timing error persisted, and two cues
overlapped source subtitle intervals by 5.807 s total. The report and
render are under `outputs/docker-compose-ask-dad/`.

The [worker integration guide](worker-integration.md) documents this
handoff. Its direct commands generated an MP4 and a narration plan
from a 12-second frog excerpt. The replacement Compose override
validated and kept the shared volume and the other services intact.

#### Shared Lanta prompt with Qwen3-VL-2B on CPU

On 2026-11-25, Auto selection used Qwen3-VL-2B on Mac CPU and selected
the Lanta Qwen2.5-VL-3B profile for CUDA in routing tests. Both share
the numbered-frame event prompt, Whisper dialogue context, and
frame-ID validation. The CPU profile uses two frames per window at a
384-pixel maximum edge and launches offline llama-mtmd-cli. The CUDA
profile uses the Lanta defaults of six frames at source resolution
and two follow-ups.

A native two-frame egg-mass check returned a valid event in 15.816 s.
Docker Studio then processed a 27.094-second frog excerpt on CPU. The
main visual stage made three calls with six images in 81.635 s. The
AD worker took 199.635 s including cue preparation, fallback review,
TTS, and mixing. Two saved visual attempts included dialogue. The
model described a hand holding a cluster that looked like eggs or
larvae in the window supported by the egg-mass transcript. The
final export placed two other cues. Chrome reopened the job and
displayed the saved dialogue and prompt from the timeline. Both cue
WAVs and the MP4 supported byte-range requests.

All 61 unit tests passed. The NVIDIA Compose configuration validated.
An isolated Linux x86-64 Conda dry run resolved PyTorch 2.5.1 with
CUDA 12.1. The CUDA container and live inference remain to be tested
on an NVIDIA host. Test artifacts are in
`outputs/qwen3vl-compose.RYzGQS/` and `outputs/qwen3vl-context.jJIPh4/`.

#### Qwen3-VL-8B defaults on Lanta and CUDA Studio

On 2026-11-25, the Lanta batch job, both GPU resolution sweep
launchers, and Studio's Auto CUDA profile were switched to the
Qwen3-VL-8B-Instruct Transformers checkpoint. It loads on one CUDA
device, uses the shared event prompt and dialogue context, and
retains the six-frame budget and two visual follow-ups. The CPU
default remains Qwen3-VL-2B.

A local Transformers test used the official 8B tokenizer and image
processor with small random Qwen3-VL weights. It generated with
two real frog frames and nearby dialogue and verified 304 image
tokens against the processed image grids. Mocked CUDA loading
verified BF16 selection on Ampere and placement on a single device.
All 62 unit tests passed. A dry dispatch checked all three Slurm
launchers and the legacy override. The CUDA Compose configuration
validated. Full 8B inference, processing time, and VRAM are pending
a run on Lanta or another CUDA host after staging the checkpoint.
The local verification artifacts are under
`outputs/qwen3vl8b-check.WsoHWp/`.

#### Concise Qwen visual drafts and reasoned cue editing

On 2026-11-25, both Qwen VLM routes were given the same one-sentence
instruction, with a second sentence reserved for an essential detail.
Validation rejects longer drafts and permits up to 32 words when the
cue editor is active. The staged editor defaults to a 96-token
reasoning pass and produces a single grounded sentence or WAIT.

On two real Ask Dad frames, CPU Qwen3-VL-2B gave a one-sentence
description in 11.342 s. An initial editor trial inferred that a
standing man entered. The grounding check rejected the changed
verb. With a tighter instruction to preserve the visible action,
the editor returned “A woman sits at a desk.” in 11.649 s and passed
validation. Only the final JSON was saved as the editor's response.
All 64 unit tests passed. The example artifacts are under
`outputs/concise-ad-check.3FJHpT/`.

#### Qwen3-VL-8B CPU smoke test at 480p

On 2026-11-25, the staged Qwen3-VL-8B Q4_K_M weights and Q8_0 vision
projector processed one 854×480 frog frame at 18.719 s with the shared
event prompt and nearby spoken dialogue. The offline run used four
CPU threads and took 56.954 s including model load. The child
process peak RSS was 5.629 GiB. The lowest sampled macOS system-wide
free-memory percentage was 29%. The inference finished within the
75-second test limit.

The validated event described a hand holding a cluster of frog eggs.
A second sentence repeated the dialogue's claim that they were
recently laid. This was a single inference with the VLM. Batch
performance and combined pipeline memory remain unmeasured at 480p
with this model. The frame, command, and report are under
`outputs/qwen3-vl-8b-480p.nh8zoV/`.

#### Qwen3-VL-8B reads the first three Ask Dad title cards at 480p

On 2026-11-25, three distinct cards at 3.5, 11.5 and 21.5 s were
sampled after their fades. Each inference used one native 640×480
frame, the concise event prompt, and four CPU threads. Independent
processes ran sequentially. All three produced valid one-sentence AD
proposals. The first identified the title and Joseph A. Jackson. The
second read Hugh Faulcon and William Hyer and skipped sound credit
Lodge Cunningham. The third read all three cast names and skipped
the role assignments.

Including model load, the calls took 47.741, 38.786 and 37.959 s.
Peak process RSS was 7.773 GiB across calls. The lowest sampled
system-wide free-memory percentage was 31%. The frames, prompts,
raw replies, and combined report are in
`outputs/ask-dad-8b-intro.XJbEKQ/`.

#### Separate English and Thai TTS from Studio and AD Maker

On 2026-11-25, the Docker stack gained a CPU TTS service. AD Maker sends
English draft text over internal HTTP and uses the returned WAV to check
placement. Studio sends edited English or Thai text to the same service
and mixes each language over the original soundtrack. Thai narration
uses Thai cues supplied through editing, import, or translation.

The real MMS checkpoints synthesized both languages offline. Studio
streamed both mixes and exported an MP4 with separate English and Thai
tracks. The automatic pipeline rendered one separately synthesized cue
in a deterministic test on a real clip. A separate test with real
Qwen3-VL-2B completed and returned no cues on the short clip. All 62
unit tests passed. CPU and CUDA Compose configurations validated, and a
live Compose rebuild remains pending because the Docker Desktop daemon
timed out.

#### Thai film audio analysis with overlapping music and speakers

On 2026-12-05 the 3,175.137-second Thai PBS Audio Description video
[AD] มอม ตอนจบ - Thai PBS Audio Description (720p, h264).mp4 was tested
with three 60-second samples starting at 0, 1,557, and 3,115 seconds.
Multilingual Faster-Whisper Small ran on CPU with int8 compute, Thai
forced as the input language, Silero VAD, and word timestamps. It
reported Thai with probability 1.0 for all samples and took 15.059,
61.502, and 71.357 seconds respectively. The transcript was not accurate
enough for production, particularly over music and credits, and the Thai
word timestamps frequently split text into individual characters.

YAMNet ONNX processed the complete soundtrack in 20.919 seconds. With a
provisional 0.2 score threshold on 6,614 overlapping frames, it labeled
38.37% as speech only, 26.37% as music only, 24.49% as simultaneous
speech and music, and 10.77% as other audio. The approximate frame-hop
durations were 1,218.24, 837.12, 777.60, and 341.76 seconds. These are
classifier estimates rather than human-validated ground truth.

Sherpa-ONNX speaker diarization used the int8 pyannote segmentation 3.0
conversion and the 3D-Speaker ERes2Net base embedding model. The full
track took 282.828 seconds and returned 724 turns in 44 automatic
clusters at threshold 0.75. One cluster covered 1,295.1 seconds while
most others were short. The result is useful as a speech-turn mask but
is not yet a trustworthy character identity map: the dominant voices
appear over-merged and short/music-covered speech is fragmented. The
opening, middle, and ending samples independently produced one, two,
and two clusters.

The local mms-tts-tha VITS checkpoint synthesized
ทดสอบระบบเสียงบรรยายภาษาไทย as a 2.928-second, 16 kHz WAV. Test reports,
sample audio, and the TTS output are under
outputs/thai-video-audio-test/. The reproducible 97 MB full-track
analysis WAV and unpacked download archive were removed after testing
because the disk was nearly full.

Before integration, compare multilingual Large-v3 or Large-v3-Turbo on
a manually transcribed Thai excerpt, use diarization turns rather than
Whisper character timestamps for the dialogue mask, and tune speaker
clustering against manually identified speakers. Treat speech and music
as independent labels because this film contains substantial overlap.

On 2026-12-05 the subsequently supplied VTT ground truth was checked
before scoring and rejected as a mismatched reference. It contains 24
cues ending at 302.020 seconds and describes a chair-stretch exercise
program mentioning โค้ชเป้ง and คอขยับ. The tested มอม video lasts
3,175.137 seconds and opens with the title and cast credits. The
similarly named SRT in Downloads contains the same exercise captions.
No CER, temporal recall, or speaker metric was computed from the
mismatched reference. The validation result is stored in
outputs/thai-video-audio-test/ground-truth-validation.json.

#### Matching Thai exercise ground-truth evaluation

On 2026-12-05 the matching 304.407-second Thai PBS ข.ขยับ exercise
video was evaluated against its 24-cue SRT. The reference contains 17
speech cues and seven standalone music tags and ends at 302.020 seconds.

Multilingual Faster-Whisper Small ran on CPU with int8 compute, Thai
forced as the input language, Silero VAD, and segment timestamps. It
took 311.569 seconds and produced 47 segments. After Unicode NFC
normalization and removal of whitespace, punctuation, and symbols while
preserving Thai combining marks, corpus character error rate was
66.48%. Macro cue CER was 87.25% and median cue CER was 90.48%.
Mixed-script hallucinations, long repeated-character output, and a
missing reference cue made this model unsuitable for the Thai
transcription stage.

Against the SRT speech intervals, Faster-Whisper segment timing reached
72.44% precision, 76.68% recall, and 74.50% F1. Sherpa-ONNX
diarization turns reached 98.51% precision, 98.35% recall, and 98.43%
F1. YAMNet speech scores at the provisional 0.2 threshold reached
92.69% precision, 99.94% recall, and 96.18% F1.

Sherpa-ONNX returned three speaker clusters across 23 turns: two major
clusters covering 106.680 and 98.651 seconds and one minor cluster
covering 9.771 seconds. Speaker DER was not computed because the SRT
does not identify speakers.

The seven explicit music tags cover 28.440 seconds. YAMNet recovered
28.240 seconds for 99.30% recall at threshold 0.2. Its 10.27% precision
against those tags is not a reliable false-positive measure because
the SRT omits background music underneath speech; YAMNet predicted
275.040 seconds of music across the soundtrack.

The evaluation, aligned cue errors, raw predictions, and report are
under outputs/thai-exercise-ground-truth-test/. The result supports
using diarization for the dialogue-exclusion mask, using YAMNet as an
independent overlapping music label, and replacing Small with a
stronger Thai ASR before production transcription.

#### Thai-specific Typhoon ASR comparison

On 2026-12-05 the same matching exercise video and SRT were evaluated with
`typhoon-ai/typhoon-asr-realtime` through the third-party int8 ONNX conversion
`juti-ai/typhoon-asr-realtime-onnx` and sherpa-ONNX 2.0.3. The existing
sherpa-ONNX diarization turns were used as speech chunks with 120 ms padding;
turns longer than 29.5 seconds were split. The run produced 24 chunks and took
2.397 seconds of ASR decode time on CPU, excluding audio extraction and the
separately measured 31.260-second diarization stage.

Using the same Unicode-aware Thai normalization and corpus scorer as the
Faster-Whisper Small test, Typhoon produced 2,714 normalized characters for a
2,789-character reference. Edit distance was 223 and corpus CER was 8.00%,
compared with 66.48% for Faster-Whisper Small. Macro cue CER was 11.76% and
median cue CER was 6.94%, compared with 87.25% and 90.48%. Typhoon chunk timing
against the SRT speech intervals reached 96.98% precision, 98.97% recall, and
97.96% F1. The any-overlap cue scorer inflates two Typhoon cue errors near the
182.8-second boundary because a padded diarization chunk overlaps both adjacent
cues and its entire text is assigned to each; corpus CER is therefore the
primary transcription result.

For this offline CPU target, Typhoon ASR Realtime is now the recommended Thai
transcription model. The pipeline should continue to use diarization for
speaker identity and speech timing and YAMNet for an independent overlapping
music label. The tested ONNX checkpoint is a format conversion of the official
model rather than an official Typhoon release, so the official checkpoint or a
locally controlled export should be used where model provenance is critical.

#### Thai lower-body warm-up video test

On 2026-12-05 the same offline Thai stack was run on the 300.855-second Thai
PBS video `[AD] ท่าวอร์มร่างกายช่วงล่าง ข.ขยับ (10 พ.ค. 62)`. No matching
SRT/VTT was found in Downloads and the MP4 has no embedded subtitle stream, so
CER, diarization error rate, and music precision/recall were not computed.

Typhoon ASR Realtime int8 ONNX decoded the diarization chunks in 2.894 seconds
on CPU. It returned 45 chunks, 39 with text, containing 2,224 characters.
Qualitative inspection found a coherent opening audio description, the four
warm-up exercises, presenter explanations, and closing recommendation. Names
and English exercise terms still contained visible errors; this inspection is
not a substitute for reference-based scoring.

Sherpa-ONNX diarization took 36.825 seconds and returned 44 turns in four
clusters. Two major clusters covered 87.346 and 88.846 seconds and produced
1,038 and 1,170 ASR characters; their text primarily corresponds to the audio
description narrator and coach/presenter. A 10.564-second six-turn cluster
produced no ASR text and is likely nonspeech/music leakage. A 1.097-second
cluster produced a 16-character presenter fragment and is likely
over-fragmentation. The automatic result therefore supports two provisional
major voices, not four verified people.

YAMNet took 1.527 seconds. At threshold 0.2 it marked 179.520 seconds as speech
and 190.080 seconds as music. These independent labels overlap and the music
coverage remains an unvalidated classifier estimate. Total runtime for
diarization, ASR, and YAMNet was 41.246 seconds, about 7.3 times faster than the
audio duration. Raw artifacts and the review report are under
`outputs/thai-lower-body-warmup-test/`. The reusable runner is
`scripts/run_thai_audio_stack.py`.

On the same date, the 39 nonempty speaker-aligned ASR chunks were exported to
Thai-only, English-only, and bilingual SRT files. The bilingual file stores the
recognized Thai line and English translation in each cue, with provisional
speaker roles. Original diarization timestamps, including overlaps and long
chunks, were retained to avoid inventing word-level timing. English text uses
context to interpret visible ASR errors and is not reference-verified. The
translation source and export tool are `english-translations.json` and
`scripts/export_bilingual_srt.py`; rendered subtitles are under
`outputs/thai-lower-body-warmup-test/`.

#### YouTube batch pipeline and local validation

On 2026-12-05 a resumable link-based runner was added at
`scripts/youtube_thai_pipeline.py`. It supports repeated YouTube URLs, a text
file of links, local video inputs, and separate download/analyze stages. The
download stage uses yt-dlp, records metadata and errors per video, and caps
resolution at 720p by default. Each video gets its own folder and an atomic
batch manifest records completion or failure. Offline analysis invokes the
existing Thai stack and exports `thai.srt` and `transcript-thai.txt` with neutral
speaker IDs. Successful runs remove only their temporary analysis WAV.

`environment-thai-audio.yml` provides a portable Python 3.11 CPU environment,
FFmpeg, Deno, ONNX Runtime, sherpa-ONNX 2.0.3, and yt-dlp. The Slurm entry point
is `scripts/submit_lanta_thai_audio.sh`. Downloading is separated from offline
compute analysis so the batch can be staged on internet-enabled shared
storage. Deployment instructions are in `docs/youtube-thai-pipeline.md`.

The local integration test used the existing 300.815-second lower-body warm-up
audio via its MP4 input, through the new extraction/orchestration path. The
analysis stage runtimes were 37.181 seconds for diarization, 2.849 seconds for
ASR and 1.516 seconds for YAMNet (41.546 seconds summed). It reproduced 39
nonempty subtitle cues and the prior 2,224-character transcript. The manifest
was marked complete and a subsequent resume skipped the completed item. Four
offline unit tests passed for URL validation, neutral SRT export, downloader
command construction/output path handling, and failure isolation plus resume.
Shell syntax and diff whitespace checks passed. The source video and outputs
remain; the generated 16 kHz WAV was removed by the successful runner.

A real YouTube download test is pending the user's requested test URL. yt-dlp
was installed in the existing local Python 3.9 environment, which selected the
older compatible 2025.10.14 release; the recommended fresh Python 3.11
environment should be used for current YouTube extraction. No Slurm job was
submitted from this Mac. Automated English translation is not integrated; the
earlier English subtitle translation was generated during review.

#### First reported Lanta YouTube run: job 6765319

On 2026-12-06 the user supplied job output for YouTube video `gssI0RdI9tU`.
The batch runner reported `complete` under
`outputs/lanta-test-01/c78c5bc5cadf3af4`. The pasted summary reports
1,448.554 seconds of audio, 207.857 seconds of diarization, 51.752 seconds of
ASR and 0.556 seconds of YAMNet inference. The sum of stage runtimes is
260.165 seconds (about 5.57 times faster than the audio); this excludes
downloading, extraction, model initialization, and Slurm queue time.

The run produced 288 ASR segments, 257 nonempty, containing 13,486 characters.
The SRT exporter writes nonempty segments, so 257 cues are expected. It
reported 288 diarization turns in 49 automatic clusters, with many short
clusters. This raises a likely speaker-fragmentation concern; neither the
actual number of people nor speaker accuracy can be inferred from the summary.
YAMNet speech/music coverage was 1,157.760/681.600 seconds at threshold 0.2.
These are overlapping classifier estimates, not human-validated labels. CER
was not computed. The summary's reference-availability fields are currently
fixed by the runner rather than established by subtitle discovery.

The user encountered a Lua interpreter permission error and a possible-binary
warning while opening `thai.srt` with `less`, after the runner had completed.
The excerpt does not establish the root cause of the pager/module issue.
Reading the SRT as UTF-8 with Python can verify the output independently of
the pager. The result is user-reported evidence; raw Lanta outputs have not
been retrieved or independently inspected on this Mac.

#### Downloaded Lanta subtitle inspection

On 2026-12-06 the downloaded
`/Users/khineaindrayhtun/Downloads/lanta-test-01-thai.srt` was inspected
independently on this Mac. It decodes as UTF-8 with no NUL bytes or replacement
characters. All 257 cues have valid timestamps, positive durations, and
chronological starts. There are 49 speaker IDs and 116 adjacent cue overlaps;
the runner's 120 ms turn padding can introduce overlap even without simultaneous
speech, so this count is not a human speech-overlap measure. Median cue duration
is 3.632 seconds and the longest is 26.329 seconds.

Sampled opening, middle, and ending cues identify the program as ข้างหลังเพลง
and contain coherent narration and conversation, but show visible recognition
errors in names, credits, and some conversational passages. This remains a
qualitative review without audio alignment or reference-based CER. The file is
readable UTF-8 text, so the earlier pager warning did not establish file
corruption. Actual speaker identities and timing still require audio review.

#### Twelve prepared exercise episodes: local run (2026-12-14)

The twelve selected MP4s and supplied mono 16 kHz WAVs under `khayab_eval`
were processed with Typhoon ASR Realtime int8, sherpa-ONNX diarization, and
YAMNet on the local Mac. Measured duration totals 3,613.791 seconds (60.230
minutes). Every supplied WAV exactly matches decoded PCM from its paired MP4.
The run produced 349 nonempty cues; summed model-stage runtime was 605.719
seconds, excluding initialization, metadata checks and review.

Full transcript-context review, without listening-based verification, assigned
228 dialogue chunks, 106 estimated source AD chunks, six mixed chunks, six
uncertain chunks and three likely duplicate fragments. Counts refer to ASR
chunks rather than professional-script lines and remain provisional. All
decisions are tied to exact ASR text in the output annotations TSV. No CER or
DER was measured. The original screenshot's professional AD count requires
additional source/audio verification and consistent manual segmentation.

The title for `gxECrbtVW10` says stairs, whereas the transcript and an inspected
frame at 65 seconds show exercise on a bed. Audio/video PCM pairing is correct;
the report preserves the supplied title and flags the metadata mismatch.
Subtitle export was fixed to chronologically sort overlapping split turns.
The new runner, `scripts/run_khayab_eval.py`, and Slurm launcher,
`scripts/submit_lanta_khayab_eval.sh`, are documented in `docs/khayab-eval.md`.
Per-episode SRTs, raw ASR, reviewed role estimates, provenance and aggregate
Markdown/TSV/JSON reports are under `outputs/khayab-eval-12/`.

#### Fifteen added Khayab episodes: transcription and AD candidates (2026-12-17)

The dataset's selected.tsv now contains 27 episodes. IDs already present in
`outputs/khayab-eval-12/report.json` were excluded, leaving exactly 15 new
episodes. A generated selection snapshot and directory links under
`outputs/khayab-eval-new-15/input-selection/` allowed the existing runner to
process only those additions. Source dataset files and the earlier twelve
episode outputs were preserved.

The new videos total 4,533.534 seconds (75.559 minutes). Typhoon ASR Realtime
int8, sherpa-ONNX diarization, and YAMNet ran locally with four requested
threads. Summed model-stage runtime was 598.345 seconds, excluding loading,
input checks, role review and report generation. All fifteen episodes
completed, producing 463 nonempty ASR cues.

Supplied WAVs were not bit-identical to a fresh FFmpeg decode of their MP4s.
Pairing checks nevertheless found time-aligned near-identical audio: minimum
sample correlation 0.9997638445, minimum 10 ms RMS-envelope correlation
0.9999930240, and maximum duration difference one 16 kHz sample (0.0000625 s).
This supports correct video/audio pairing but is not an ASR accuracy metric.
Hashes and measurements are recorded in input-integrity.json.

Complete transcript-context review provisionally assigned 138 source AD
chunks, 307 dialogue chunks, five mixed chunks, six uncertain chunks and seven
likely repeated/duplicate fragments. Decisions include exact cue counts,
per-cue notes and ASR JSON hashes; generated annotations are bound to exact
recognized text. Source words and speaker roles have not been comprehensively
verified by listening. Counts remain estimated ASR chunk counts and are not
verified professional AD script lines. Mixed and uncertain cues are excluded
from the AD-only extract and retained separately for review.

Outputs under `outputs/khayab-eval-new-15/` include per-episode full Thai SRT,
AD/dialogue/mixed/uncertain/other estimated SRTs, AD-only timestamped text, raw
ASR/diarization/music labels, and aggregate Markdown/TSV/JSON reports.
AD-EXTRACTS.md and ad-extracts.tsv collect the 138 AD candidates. Validation
confirmed all fifteen full SRTs and 75 role-specific SRTs have valid positive
and chronological timing, and all 463 cues are accounted for exactly once
across role categories. The results archive is
`outputs/khayab-new-15-AD-and-transcripts.zip`. No Lanta job or new code push
was performed for this local data run.

#### Local LLM-AD-Eval implementation and Ask Dad baseline (2026-12-20)

Implemented a hardened, schema-constrained version of the AutoAD-III
LLM-AD-Eval text-pair prompt in
`offline_ad_poc/llm_ad_eval.py`. The evaluator accepts official
`text_gt`/`text_gen` CSV, TSV, or JSONL pairs; generated VTT; or pipeline
`ad-decisions.json`. For decisions, visual-event intervals are preferred over
later TTS playback intervals when pairing against a reference VTT. Temporal
pairing ignores overlaps below 10% of both cue durations by default. Local
llama.cpp GGUF and OpenAI-compatible endpoints are supported. Reports preserve
the prompt version, judge identity, every raw response, failures, score
distribution, and alignment coverage. Failed parses/calls remain failures and
are not silently assigned zero.

Seven focused unit tests pass. They cover subtitle parsing and temporal
pairing, visual-event timing, official table columns, constrained llama.cpp
invocation, score parsing, and failure aggregation.

The five delivered cues from `ask-dad-qwen-gpu-6706653` were aligned to the
15-cue professional `inputs/ask-dad/reference-ad.vtt` using their visual-event
intervals. All five predictions found a temporal reference. A local
Qwen3-4B-Instruct-2507 Q4_K_M judge, temperature 0, scored all five without
failure: mean 2.4, median 2, distribution `{1: 1, 2: 3, 5: 1}` on the released
0--5 scale. The opening-title cue received 5; the other descriptions lost
content relative to the reference, and the final cue contradicted its matched
reference action. The machine-readable report is
`outputs/llm-ad-eval/ask-dad-qwen3-4b.json`.

This is a functional local baseline, not a reproduction of a published
AutoAD-III number: the judge is Qwen3-4B rather than GPT-3.5-Turbo or
Llama-2-7B-Chat, the sample has only five predictions, and event-to-subtitle
alignment is an adapter for this end-to-end pipeline. LLM-AD-Eval does not
measure missing reference events, timing quality, dialogue overlap, or cue fit.
A benchmark claim requires a fixed published judge and official paired split,
with those production metrics reported separately.

#### Studio showcase, real CPU submission, and per-job plots (2026-12-21)

Prepared an isolated `codex/studio-demo-showcase` branch containing the current
Studio/pipeline source and a complete, attributed playback example. Recorded
the actual UI importing the 104.78-second 1080p Oregon spotted frog input and
submitting native CPU job `7c907f00b273478aa5a687bca20c3ef0`. Its source SHA-256
matches Lanta frog job 6704639 exactly. CPU inference on the Apple M3 Pro
finished in 284.164010 seconds: Whisper Tiny en, Qwen3-VL-2B Q4_K_M, two
384-pixel frames/window, four llama.cpp threads, no follow-ups, Qwen3-1.7B
Q4_K_M preparer with zero reasoning tokens, MMS-TTS en. The run produced
11 shots, 6 scene groups, 7 candidate gaps, and 2 delivered cues.

ASR took 17.178974 s; visual decisions 147.178574 s; visual fallback 32.933814 s;
preparation 44.980835 s plus 13.226920 s fallback preparation; primary TTS
4.845265 s. Shot detection logged an OpenCV fallback because PySceneDetect
was missing. Both accepted cues used fallback wording. Main-process peak RSS
was 1,414.875 MiB, excluding llama.cpp child processes. The run was recorded
while capturing the UI and is not a controlled CPU/GPU benchmark.

Detected speech overlap was 0 s and TTS fit was 2/2, with no semantic reference
score. Inspection found unsupported “window” wording in the opening cue and
a species hedge in the egg cue. These results remain unreviewed generation;
zero detected overlap is not human-validated timing or factual accuracy.

Added `GET /api/benchmarks` and Job comparison UI: stacked stage runtimes,
semantic judge/overlap/TTS-fit plots, models/devices/counts, and explicit
unmeasured scores. Completed live jobs join the sanitized archived catalog;
same-ID snapshots are deduplicated, and pending/failed jobs are excluded.
Split-worker runtime includes upstream ASR. Native recent jobs now work for
the current server session; persistence remains the split-worker option.
Native jobs retain a link/copy of the original source for playback comparison.

The catalog includes historical Lanta frog 241.438934 s and Ask Dad
250.420220 s A100 runs, both using Whisper Small en / Qwen2.5-VL-3B rather
than the current Qwen3-VL-8B default. Ask Dad retains its 2.4/5 local judge
score (five predictions); frog semantic scores remain null. README reports
these as observational results and separates the prior one-clip Thai ASR
CER test from English AD quality. No hardware-only speedup is claimed.

Produced a narrated 1080p UI walkthrough with chapters, captions, clear wait
omission, and an original/generated-AD listening comparison. The curated
`examples/studio-showcase` contains attributed 720p playback proxies and
sanitized intermediate JSON, captions, and keyframes. The measured runtime
remains the 1080p inference run; proxy encoding and edit/export time are
excluded. Public-domain source: U.S. Fish & Wildlife Service, via Wikimedia
Commons. Production captures and full-resolution originals remain local.

Validation: all 85 unit tests passed in the prepared Python environment.
Actual browser capture completed with no page errors and downloaded VTT/MP4.
The bundled sample browser check verified three comparison jobs, preserved
missing scores, 11 shots, six scenes, two cues, both audio choices, and VTT
export. FFmpeg fully decoded the edited video; ffprobe confirms H.264 video,
AAC audio, narration captions and chapters, and the sample's two audio tracks.
The review Docker image built successfully with its curated sample/catalog;
the same browser check passed against the container and both native Python
entry points. The final edit is 128 seconds at 1920×1080, approximately 10.7 MB.
Published `codex/studio-demo-showcase` to GitHub and synchronized the showcase
files into the shared checkout. GitHub connector PR creation returned 403
(`Resource not accessible by integration`); the branch and assets are published.
Remaining work: human wording/timing review and a same-profile repeated
CPU/GPU experiment before asserting hardware speed or AD accuracy.

#### Prepare the showcase branch for a PR into main

Integrated `origin/main` at `4e6c696` into `codex/studio-demo-showcase` and
resolved the older research branch's conflicts with the current Studio.
Main's four-service Compose configuration, CPU/CUDA overrides, TTS HTTP
client/service/model implementation, worker profile selection, and pipeline
are preserved. The comparison API and plots, native session history, original
video retention, and completed showcase are additive to that implementation.
The review Docker image now includes the dependency-free TTS client required
by main's Studio module; the Compose Studio image includes the comparison
module and sanitized results catalog.

Kept main's API reference, screenshots, package name, and ignore rules.
The README combines its current four-service quick start and API links with
the new demo and measured results. Offline Lanta commands and benchmarks
remain available in `docs/lanta-pipeline.md` and their existing scripts rather
than replacing the current Compose instructions. Documentation distinguishes
the recorded native/local-TTS run from current Compose's separate CPU TTS
service. The published video and measurements are unchanged.

Validation: all 90 tests passed, including main's TTS tests and two HTTP
integration checks covering TTS capabilities alongside native history and
comparisons, plus review availability during a TTS outage. CPU and CUDA
Compose configurations validate. Both the standalone review image and the
Compose Studio target build. Browser checks pass for the completed example,
three comparison jobs, and VTT export. Real existing English and Thai MMS
checkpoints were exercised through the local TTS service, both through the
pipeline/client and through Studio's Generate AD audio UI. The reviewed MP4
export contains two selectable AD audio tracks and English, Thai, combined,
and dialogue subtitle tracks. No new GPU inference benchmark was run.

This preparation updates the feature branch only. The user will open the PR
and decide when to merge it into main.

#### Revised presentation film for the user's YouTube upload

Prepared a new 110.51-second, 1920×1080/30 fps demo in
`outputs/demo-production/final/AD-Review-Studio-Demo-YouTube-1080p.mp4`.
It replaces the presentation's system voice with locally generated Kokoro
v1.0 `af_heart` narration and uses an original 92 BPM instrumental score,
speech ducking, restrained transition effects, animated typography and
callouts, reframed UI footage, and a measured-time counter. Fresh UI captures
show the accepted egg cue's actual evidence, prompt, response, and editor.
The recorded AD listening example remains the original MMS-TTS output; added
music is muted for that comparison. No pipeline accuracy or runtime result
was changed.

The upload copy contains H.264 video and stereo 48 kHz AAC with faststart.
Full decoding passes without warnings. Measured output loudness is -16.01
LUFS integrated, -2.49 dBTP. The package also contains SRT/VTT captions, a
YouTube thumbnail, and suggested title/description/chapters with source and
voice credits. An archival copy with embedded captions and chapters remains
under `outputs/demo-production/edit-v2/`. Editing source is
`scripts/render_studio_film.py` and `scripts/studio_demo_audio.py`; the local
voice weights and production intermediates remain outside Git.

The user will upload the new MP4 to YouTube and return its URL. The README's
YouTube thumbnail/link update is pending that URL; no upload, PR creation, or
merge to main was performed for this revision.

#### Published YouTube showcase

The user supplied `https://youtu.be/hk8OWsknyI0` for the revised film. Its
public YouTube oEmbed metadata resolves to “AD Review Studio Demo,” by Amara.
Updated the README and showcase guide with a clickable local thumbnail
linking to that video. The thumbnail, VTT/SRT, and chapter timestamps now
match the revised 110.51-second edit. The guide documents Kokoro narration,
the original score, and the reproducible editing tools. Model inference,
measured results, and main's four-service implementation are unchanged.
Publication is on the existing showcase branch; the user retains the PR and
merge step.

#### README video presentation without UI screenshots

Removed the README's static UI thumbnail and separate evidence screenshot
at the user's request, retaining the measured-results plots and a prominent
link to the published YouTube demo. Tested the supplied YouTube iframe through
GitHub's public Markdown API: it escapes the iframe as text rather than
rendering a player. Unsupported iframe markup was therefore not added to the
GitHub README. The showcase guide retains its detailed inspection images.

#### Animated README showcase

Created `docs/assets/studio-showcase.gif` from seven short excerpts of the
published film: import, job submission, timeline, evidence, cue editor, job
comparison, and export. The silent preview loops indefinitely and links to
`https://youtu.be/hk8OWsknyI0` from the README and showcase guide. It is
896×504, 10 fps, 143 frames / 14.3 seconds, and 4,444,828 bytes. Frames were
visually sampled and decoded; palette optimization keeps the asset below
5 MB. `scripts/make_studio_showcase_gif.py` reproduces the excerpt selection
and enforces the size budget. Static README UI screenshots remain removed.
The application and measured results are unchanged.

## Next experiment order

1. Run the updated event-aware pipeline on Lanta and inspect selected evidence,
   grounded event timestamps, cue placement, SQLite records, runtime, and GPU
   memory.
2. Compare its AD timing with the previous centered 30.202–34.298-second cue
   and with human AD timing.
3. Run the complete four-model ASR benchmark and select by temporal F1, then
   WER/runtime as tie-breakers.
4. Rerun the event-aware pipeline with the selected ASR and review gap intervals
   against the human dialogue timeline.
5. Evaluate placement error and description quality before adding multiple AD
   events per gap or replacing global scene segmentation.

## Recording template for future experiments

Copy this block for every new run:

```text
Experiment:
Date and Git commit:
Status: completed / partially validated / failed
Question being tested:
Input video and interval:
Models and checkpoint versions:
Parameters changed:
Parameters held constant:
Device and Slurm job ID:
Measured runtime and memory:
Quality metrics:
Human-review result:
What improved:
What failed or remained uncertain:
Why:
Artifacts and paths:
Decision / next experiment:
```
