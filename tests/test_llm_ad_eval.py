import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from offline_ad_poc.llm_ad_eval import (
    EvaluationPair,
    LlamaCppJudge,
    align_vtt_pairs,
    build_report,
    evaluate_pairs,
    parse_score,
    read_decision_cues,
    read_pairs,
    read_vtt,
)


class SubtitleTests(unittest.TestCase):
    def test_reads_multiline_vtt_and_aligns_all_overlapping_references(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.vtt"
            prediction = root / "prediction.vtt"
            reference.write_text(
                "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nA man\nwalks.\n\n"
                "00:00:03.000 --> 00:00:05.000\nHe waves.\n",
                encoding="utf-8",
            )
            prediction.write_text(
                "WEBVTT\n\n00:00:02.000 --> 00:00:04.000\nSomeone walks and waves.\n",
                encoding="utf-8",
            )
            pairs = align_vtt_pairs(read_vtt(reference), read_vtt(prediction))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].reference, "A man walks. He waves.")
        self.assertEqual(pairs[0].reference_cues, 2)

    def test_unmatched_predictions_are_skipped_or_retained_explicitly(self):
        references = read_vtt(self.fixture("00:00:01.000 --> 00:00:02.000\nReference.\n"))
        predictions = read_vtt(self.fixture("00:00:03.000 --> 00:00:04.000\nPrediction.\n"))
        self.assertEqual(align_vtt_pairs(references, predictions), [])
        [pair] = align_vtt_pairs(references, predictions, include_unmatched=True)
        self.assertEqual(pair.reference, "")

    def test_decisions_prefer_visual_event_timing_and_skip_waits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ad-decisions.json"
            path.write_text(json.dumps([
                {"decision": "AD", "description": "A man waves.", "event_start": 1,
                 "event_end": 2, "cue_start": 4, "cue_end": 5},
                {"decision": "WAIT", "description": "", "event_start": 2, "event_end": 3},
            ]), encoding="utf-8")
            [cue] = read_decision_cues(path)
        self.assertEqual((cue.start, cue.end, cue.text), (1.0, 2.0, "A man waves."))

    def fixture(self, body):
        temporary = tempfile.NamedTemporaryFile("w", suffix=".vtt", delete=False, encoding="utf-8")
        self.addCleanup(Path(temporary.name).unlink, missing_ok=True)
        temporary.write("WEBVTT\n\n" + body)
        temporary.close()
        return Path(temporary.name)


class PairAndScoreTests(unittest.TestCase):
    def test_reads_official_csv_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.csv"
            path.write_text("text_gt,text_gen\nA man runs.,He sprints.\n", encoding="utf-8")
            [pair] = read_pairs(path)
        self.assertEqual((pair.reference, pair.prediction), ("A man runs.", "He sprints."))

    def test_parse_score_accepts_json_or_fence_and_rejects_prose(self):
        self.assertEqual(parse_score('{"score": 5}'), 5)
        self.assertEqual(parse_score("```json\n{'score': 3}\n```"), 3)
        with self.assertRaises(ValueError):
            parse_score("I would give it a score of five")
        with self.assertRaises(ValueError):
            parse_score('{"score": 3.5}')
        with self.assertRaises(ValueError):
            parse_score('{"score": true}')

    def test_llama_judge_constrains_output_and_parses_it(self):
        runner = Mock(return_value=subprocess.CompletedProcess([], 0, stdout='{"score":4}\n', stderr=""))
        judge = LlamaCppJudge(Path("llama-completion"), Path("judge.gguf"), runner=runner)
        score, _ = judge.score(EvaluationPair("one", "A man runs.", "He sprints."))
        self.assertEqual(score, 4)
        command = runner.call_args.args[0]
        self.assertIn("--json-schema", command)
        self.assertIn("--reasoning", command)
        self.assertIn("off", command)

    def test_failures_are_not_silently_scored_zero(self):
        class FakeJudge:
            metadata = {"backend": "fake"}

            def score(self, pair):
                if pair.pair_id == "bad":
                    raise ValueError("invalid output")
                return 5, '{"score":5}'

        pairs = [
            EvaluationPair("good", "reference", "prediction"),
            EvaluationPair("bad", "reference", "prediction"),
        ]
        items = evaluate_pairs(pairs, FakeJudge())
        report = build_report(pairs, items, FakeJudge.metadata, source={"type": "test"})
        self.assertEqual(report["summary"]["mean_score"], 5.0)
        self.assertEqual(report["summary"]["failures"], 1)
        self.assertIsNone(items[1]["score"])

    def test_temporal_coverage_counts_candidates_skipped_before_scoring(self):
        pairs = [EvaluationPair("matched", "reference", "prediction")]
        items = [{**pairs[0].__dict__, "score": 4, "raw_output": '{"score":4}', "error": None}]
        report = build_report(
            pairs,
            items,
            {"backend": "fake"},
            source={"type": "temporal-vtt-alignment", "candidate_cues": 2},
        )
        self.assertEqual(report["summary"]["alignment_coverage"], 0.5)


if __name__ == "__main__":
    unittest.main()
