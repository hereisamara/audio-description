"""Prepare the Ask Dad sample from media already downloaded to this workspace."""

from pathlib import Path
import json
import shutil


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
PREVIEW = WORKSPACE / "outputs" / "lanta-6700693-preview"
OUT = REPO / "outputs" / "review-studio-example"


def vtt_clock(value: str) -> str:
    hour, minute, second = value.split(":")
    return f"{int(hour):02d}:{minute}:{float(second):06.3f}"


def main() -> None:
    sources = {
        "video-ad.mp4": PREVIEW / "ask-dad-6700693-preview.mp4",
        "descriptions.vtt": PREVIEW / "descriptions.vtt",
        "original.mp4": REPO / "inputs" / "real-scene-01.mp4",
    }
    reference = WORKSPACE / "outputs" / "describealign" / "ask_dad_dialogue_vs_ad.ass"
    for asset in (*sources.values(), reference):
        if not asset.is_file():
            raise FileNotFoundError(asset)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, path in sources.items():
        output = OUT / name
        if not output.exists():
            shutil.copyfile(path, output)
    tracks = {"AD": [], "Dialogue": []}
    for line in reference.read_text(encoding="utf-8").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        _, start, end, style, _, _, _, _, _, text = line.split(",", 9)
        if style in tracks:
            cue = text.split("] ", 1)[-1].replace(r"\N", " ").replace("well- appointed", "well-appointed")
            tracks[style].append(f"{vtt_clock(start)} --> {vtt_clock(end)}\n{cue}")
    for style, name in (("AD", "reference-ad.vtt"), ("Dialogue", "dialogue.vtt")):
        (OUT / name).write_text("WEBVTT\n\n" + "\n\n".join(tracks[style]) + "\n", encoding="utf-8")
    (OUT / "evaluation-report.json").write_text(json.dumps({
        "display_name": "Ask Dad · Lanta 6700693",
        "device": "cuda",
        "visual_backend": "qwen25",
        "slurm_job": 6700693,
        "preview_audio": "Local macOS Samantha recreation using the recorded Lanta cue texts and start times.",
        "metrics": {"duration_seconds": 178.584, "candidate_gaps": 7, "accepted_ad_events": 6,
                    "first_pass_qwen_attempts": 14, "invalid_vlm_windows": 2, "processing_seconds": 124.808},
    }, indent=2) + "\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
