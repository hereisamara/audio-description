# Twelve-episode Thai exercise transcription and counts

The dataset layout is `videos/ID.mp4`, `audio/ID.wav`, and `selected.tsv`
(ID, listed duration, title; three tab-separated columns without a header).
The WAVs must be mono 16 kHz PCM16. The runner verifies every selected file,
measures video duration using ffprobe, and transcribes the existing WAVs.

Activate the `thai-audio` environment and stage the model files documented in
`youtube-thai-pipeline.md`. There is no YouTube download in this workflow.

## Run on Lanta

From the repository root on the frontend:

```bash
sbatch -A lt200246 -p compute scripts/submit_lanta_khayab_eval.sh \
  "$PWD/data/khayab_eval" "$PWD/outputs/khayab-eval-12"
```

Use your assigned account if it differs. The job requests four CPU cores and
8 GB RAM for two hours. It runs all selected episodes sequentially, retaining
per-episode logs. The same command resumes completed episodes when the input
audio signature matches. Do not run two jobs against the same output folder.

For a local run:

```bash
python scripts/run_khayab_eval.py --dataset /absolute/path/to/khayab_eval \
  --models-dir "$PWD/models" --output-dir "$PWD/outputs/khayab-eval-12"
```

Each episode produces ASR JSON, diarization JSON, YAMNet speech/music scores,
Thai SRT, a readable Thai transcript and stage timings. The batch produces
`REPORT.md`, `episode-report.tsv`, `report.json` and `cue-review.tsv`.
After role annotation, each episode also has `ad-estimated.srt`,
`dialogue-estimated.srt`, and separate mixed/other/uncertain subtitle files.

## What the counts mean

A counted segment is one **nonempty ASR chunk**, with the diarization turn
boundaries and 29.5-second chunk limit of the existing runner. It is not a
sentence count or a manually segmented line from the broadcaster's script.
This distinction matters when comparing with human-transcribed datasets.

Speaker IDs alone do not determine AD versus dialogue: a cluster can fragment
one voice or merge voices. Review cues and label them as `ad`, `dialogue`,
`mixed`, `other`, or `uncertain` in a copy of `cue-review.tsv`.
`ad` means existing source narration describing visual action or text;
`dialogue` includes the instructor speaking to viewers. `mixed` contains both
roles and is excluded from the separate AD/dialogue counts. Leave ambiguous
passages `uncertain`. Add `review_basis` and notes (for example `transcript
context only` or `audio verified`). Keep the exact ASR text to guard against
stale annotations after re-transcription.

Regenerate the table without re-running inference:

```bash
python scripts/run_khayab_eval.py --dataset "$PWD/data/khayab_eval" \
  --output-dir "$PWD/outputs/khayab-eval-12" --stage report \
  --annotations "$PWD/outputs/khayab-eval-12/annotations.tsv"
```

The report labels the count **estimated source AD segments**. The screenshot's
**Professional AD lines** requires verified source AD identity and a consistent
human line/utterance segmentation policy. Transcript-only labels cannot
establish that count as ground truth. Runtime is the sum of model stages,
excluding initialization, queueing, and report generation. Accuracy metrics
require a matching reference and are not inferred from this run.
