#!/usr/bin/env python3
"""Export Thai, English, and bilingual SRT files from speaker-aligned ASR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


THAI_ROLES = {
    "SPEAKER_00": "ผู้บรรยายภาพ",
    "SPEAKER_02": "โค้ช/ผู้ดำเนินรายการ",
    "SPEAKER_03": "โค้ช/ผู้ดำเนินรายการ (ส่วนแยก)",
}

ENGLISH_ROLES = {
    "SPEAKER_00": "Audio description",
    "SPEAKER_02": "Coach/presenter",
    "SPEAKER_03": "Coach/presenter (fragment)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--asr-json", type=Path, required=True)
    parser.add_argument("--translations-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def render_srt(entries: list[tuple[dict, str]]) -> str:
    blocks = []
    for index, (segment, text) in enumerate(entries, start=1):
        blocks.append(
            f"{index}\n"
            f"{timestamp(float(segment['start']))} --> "
            f"{timestamp(float(segment['end']))}\n"
            f"{text}"
        )
    return "\n\n".join(blocks) + "\n"


def main() -> None:
    args = parse_args()
    asr = json.loads(args.asr_json.read_text(encoding="utf-8"))
    translation_data = json.loads(args.translations_json.read_text(encoding="utf-8"))
    translations = translation_data["translations"]
    segments = [segment for segment in asr["segments"] if segment["text"].strip()]
    if len(segments) != len(translations):
        raise ValueError(
            f"Expected {len(segments)} translations, received {len(translations)}"
        )

    thai_entries = []
    english_entries = []
    bilingual_entries = []
    for segment, translation in zip(segments, translations):
        speaker = segment["speaker"]
        thai_role = THAI_ROLES.get(speaker, speaker)
        english_role = ENGLISH_ROLES.get(speaker, speaker)
        thai_line = f"[{thai_role} | {speaker}] {segment['text'].strip()}"
        english_line = f"[{english_role} | {speaker}] {translation.strip()}"
        thai_entries.append((segment, thai_line))
        english_entries.append((segment, english_line))
        bilingual_entries.append((segment, f"{thai_line}\n{english_line}"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "thai": args.output_dir / "thai-speaker-labeled.srt",
        "english": args.output_dir / "english-speaker-labeled.srt",
        "bilingual": args.output_dir / "thai-english-bilingual.srt",
    }
    outputs["thai"].write_text(render_srt(thai_entries), encoding="utf-8")
    outputs["english"].write_text(render_srt(english_entries), encoding="utf-8")
    outputs["bilingual"].write_text(render_srt(bilingual_entries), encoding="utf-8")
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
