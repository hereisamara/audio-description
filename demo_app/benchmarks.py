"""Measured job summaries. Unavailable reference scores stay null."""
import json
import math
from pathlib import Path


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def summarize_run(directory, identity, label, profile="", dialogue_runtime=None):
    work = directory / "work"
    runtime = read_json(work / "runtime-summary.json", {})
    evaluation = read_json(work / "evaluation-report.json", {})
    if not runtime:
        return None
    stages = list(runtime.get("stages", []))
    total = number(runtime.get("total_elapsed_seconds"))
    if dialogue_runtime:
        stages = [*dialogue_runtime.get("stages", []), *stages]
        upstream = number(dialogue_runtime.get("total_elapsed_seconds"))
        total = total + upstream if total is not None and upstream is not None else None
    metrics = evaluation.get("metrics", {})
    models = {}
    normalized = []
    for stage in stages:
        elapsed = number(stage.get("elapsed_seconds"))
        if elapsed is None:
            continue
        name = stage.get("stage", "unknown")
        if stage.get("model"):
            models[name] = Path(stage["model"]).name
        normalized.append({"name": name, "seconds": elapsed, "device": stage.get("compute_device", "unknown")})
    return {"id": identity, "label": label, "profile": profile,
            "device": evaluation.get("device", "unknown"), "source": "Live Studio job",
            "duration_seconds": number(metrics.get("duration_seconds")), "total_seconds": total,
            "stages": normalized, "models": models, "cues": metrics.get("accepted_ad_events"),
            "shots": metrics.get("shots"), "scenes": metrics.get("scenes"),
            "quality": {"detected_speech_overlap_seconds": number(metrics.get("speech_overlap_seconds")),
                        "tts_fit_rate": number(metrics.get("tts_fit_rate")), "llm_ad_eval": None},
            "quality_note": "Overlap uses the detected speech mask; TTS fit is an internal delivery check. Reference-based semantic accuracy has not been evaluated."}


def collect(server):
    catalog = read_json(server.repository / "docs/benchmarks/results.json", {"jobs": []})
    rows = list(catalog.get("jobs", []))
    if server.job_store is not None:
        for job in server.job_store.recent():
            if job["state"] != "finished" or not job.get("result_dir"):
                continue
            saved = server.job_store.dialogue(job["id"])
            dialogue = read_json(saved[0] / "runtime-summary.json", {}) if saved else None
            row = summarize_run(server.data / job["result_dir"], job["id"], job["title"], job["profile"], dialogue)
            if row:
                rows.append(row)
    else:
        for identity, job in list(server.jobs.items()):
            if job["state"] == "finished":
                row = summarize_run(server.data / identity, identity, job.get("title", identity), job.get("profile", ""))
                if row:
                    rows.append(row)
    # A published snapshot and its still-running Studio instance may share a job.
    # Keep the curated metadata for that identity without plotting it twice.
    unique = {}
    for row in rows:
        unique.setdefault(row['id'], row)
    return {"jobs": list(unique.values()), "note": "Observed runs use different models and hardware. Compare settings before interpreting runtime differences. Missing reference scores remain unmeasured."}
