#!/usr/bin/env python3
"""Run the offline Thai ASR, speaker diarization, and music classifiers.

The input must be a mono 16 kHz PCM WAV. Video audio can be prepared with:

    ffmpeg -i input.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le analysis.wav
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sherpa_onnx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cluster-threshold", type=float, default=0.75)
    parser.add_argument("--label-threshold", type=float, default=0.2)
    return parser.parse_args()


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("Expected mono 16-bit PCM WAV")
        sample_rate = wav.getframerate()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz WAV, got {sample_rate} Hz")
    return samples.astype(np.float32) / 32768.0, sample_rate


def dump_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def make_diarizer(models: Path, threads: int, threshold: float):
    pyannote = sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
        model=str(
            models
            / "sherpa-diarization"
            / "sherpa-onnx-pyannote-segmentation-3-0"
            / "model.int8.onnx"
        )
    )
    segmentation = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=pyannote,
        num_threads=threads,
        debug=False,
        provider="cpu",
    )
    embedding = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(
            models
            / "sherpa-diarization"
            / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
        ),
        num_threads=threads,
        debug=False,
        provider="cpu",
    )
    clustering = sherpa_onnx.FastClusteringConfig(
        num_clusters=-1,
        threshold=threshold,
        compute_confidence=True,
    )
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=segmentation,
        embedding=embedding,
        clustering=clustering,
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise ValueError(f"Invalid diarization config: {config}")
    return sherpa_onnx.OfflineSpeakerDiarization(config)


def run_diarization(
    samples: np.ndarray,
    models: Path,
    threads: int,
    threshold: float,
) -> dict:
    diarizer = make_diarizer(models, threads, threshold)
    started = time.perf_counter()
    result = diarizer.process(samples)
    elapsed = time.perf_counter() - started
    turns = [
        {
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "speaker": f"SPEAKER_{int(segment.speaker):02d}",
            "confidence": round(float(segment.confidence), 4),
        }
        for segment in result.sort_by_start_time()
    ]
    return {
        "model": "sherpa-onnx pyannote-segmentation-3.0 int8 + 3D-Speaker ERes2Net base",
        "elapsed_seconds": round(elapsed, 3),
        "cluster_threshold": threshold,
        "num_speakers": int(result.num_speakers),
        "num_segments": int(result.num_segments),
        "turns": turns,
    }


def split_turns(turns: list[dict], duration: float) -> list[dict]:
    chunks = []
    for turn in turns:
        start = max(0.0, float(turn["start"]) - 0.12)
        end = min(duration, float(turn["end"]) + 0.12)
        while end - start > 29.5:
            chunks.append({"start": start, "end": start + 29.5, "speaker": turn["speaker"]})
            start += 29.5
        chunks.append({"start": start, "end": end, "speaker": turn["speaker"]})
    return chunks


def make_recognizer(models: Path, threads: int):
    model_dir = models / "typhoon-asr-realtime-onnx"
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(model_dir / "encoder.int8.onnx"),
        decoder=str(model_dir / "decoder.int8.onnx"),
        joiner=str(model_dir / "joiner.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=threads,
        provider="cpu",
        debug=False,
    )


def run_asr(
    samples: np.ndarray,
    sample_rate: int,
    diarization: dict,
    models: Path,
    threads: int,
) -> dict:
    recognizer = make_recognizer(models, threads)
    chunks = split_turns(diarization["turns"], len(samples) / sample_rate)
    segments = []
    started = time.perf_counter()
    for chunk in chunks:
        start_sample = int(chunk["start"] * sample_rate)
        end_sample = int(chunk["end"] * sample_rate)
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples[start_sample:end_sample])
        recognizer.decode_stream(stream)
        text = stream.result.text.replace("ํา", "ำ").strip()
        segments.append(
            {
                "start": round(chunk["start"], 3),
                "end": round(chunk["end"], 3),
                "speaker": chunk["speaker"],
                "text": text,
            }
        )
    elapsed = time.perf_counter() - started
    return {
        "model": "juti-ai/typhoon-asr-realtime-onnx",
        "base_model": "typhoon-ai/typhoon-asr-realtime",
        "runtime": "sherpa-onnx",
        "device": "cpu",
        "quantization": "int8",
        "segmentation": "sherpa diarization turns, 120 ms padding, split at 29.5 s",
        "elapsed_seconds": round(elapsed, 3),
        "segments": segments,
    }


def run_yamnet(samples: np.ndarray, models: Path, threshold: float) -> dict:
    model_dir = models / "yamnet-onnx" / "yamnetonnx"
    session = ort.InferenceSession(
        str(model_dir / "yamnet.onnx"), providers=["CPUExecutionProvider"]
    )
    started = time.perf_counter()
    scores = session.run(None, {"waveform": samples})[0]
    elapsed = time.perf_counter() - started
    frames = [
        {
            "start": round(index * 0.48, 3),
            "end": round(index * 0.48 + 0.96, 3),
            "speech": round(float(row[0]), 6),
            "music": round(float(row[132]), 6),
        }
        for index, row in enumerate(scores)
    ]
    return {
        "model": "YAMNet ONNX",
        "elapsed_seconds": round(elapsed, 3),
        "threshold": threshold,
        "frames": frames,
    }


def coverage_seconds(frames: list[dict], field: str, threshold: float) -> float:
    intervals = [
        (float(frame["start"]), float(frame["end"]))
        for frame in frames
        if float(frame[field]) >= threshold
    ]
    if not intervals:
        return 0.0
    merged = [list(intervals[0])]
    for start, end in intervals[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged)


def build_summary(
    samples: np.ndarray,
    sample_rate: int,
    diarization: dict,
    asr: dict,
    labels: dict,
) -> dict:
    speaker_seconds: dict[str, float] = defaultdict(float)
    speaker_turns: dict[str, int] = defaultdict(int)
    for turn in diarization["turns"]:
        speaker = str(turn["speaker"])
        speaker_seconds[speaker] += float(turn["end"]) - float(turn["start"])
        speaker_turns[speaker] += 1
    threshold = float(labels["threshold"])
    return {
        "duration_seconds": round(len(samples) / sample_rate, 3),
        "reference_available": False,
        "cer_computed": False,
        "cer_reason": "No matching SRT/VTT or embedded subtitle stream was available.",
        "runtime_seconds": {
            "diarization": diarization["elapsed_seconds"],
            "asr": asr["elapsed_seconds"],
            "yamnet": labels["elapsed_seconds"],
        },
        "diarization": {
            "speakers": diarization["num_speakers"],
            "turns": diarization["num_segments"],
            "speaker_summary": {
                speaker: {
                    "seconds": round(speaker_seconds[speaker], 3),
                    "turns": speaker_turns[speaker],
                }
                for speaker in sorted(speaker_seconds)
            },
        },
        "asr": {
            "segments": len(asr["segments"]),
            "characters": sum(len(segment["text"]) for segment in asr["segments"]),
            "nonempty_segments": sum(bool(segment["text"]) for segment in asr["segments"]),
        },
        "audio_labels": {
            "threshold": threshold,
            "speech_coverage_seconds": round(
                coverage_seconds(labels["frames"], "speech", threshold), 3
            ),
            "music_coverage_seconds": round(
                coverage_seconds(labels["frames"], "music", threshold), 3
            ),
        },
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples, sample_rate = load_wav(args.wav)
    diarization = run_diarization(
        samples, args.models_dir, args.threads, args.cluster_threshold
    )
    dump_json(args.output_dir / "diarization.json", diarization)
    asr = run_asr(samples, sample_rate, diarization, args.models_dir, args.threads)
    dump_json(args.output_dir / "asr-typhoon.json", asr)
    labels = run_yamnet(samples, args.models_dir, args.label_threshold)
    dump_json(args.output_dir / "audio-labels.json", labels)
    summary = build_summary(samples, sample_rate, diarization, asr, labels)
    dump_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
