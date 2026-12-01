"""No-model mutation tests for the blind seal and independent evaluator."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import english_voxcpm_v7_evaluate as evaluate

IDENTITY = {"repository": "jiying2007/kws-data", "commit": "a" * 40,
            "run_id": "1234", "run_attempt": "1", "event": "push"}
ROW = {"id": "clip-00000000000000000000", "candidate": "MERO", "requested_text": "Hey Mero.",
       "ipa": "/heɪ ˈmɛroʊ/", "source_group_id": "test-group", "source_role": "train",
       "wav_sha256": "b" * 64, "pcm_sha256": "c" * 64, "generation_status": "success"}


class BlindSealTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.blind = self.root / "blind"
        self.blind.mkdir()
        (self.blind / "BLIND_SOURCE.json").write_text('{"fixture":true}\n')
        self.observers = {}
        for provider in evaluate.PROVIDERS:
            directory = self.root / provider
            directory.mkdir()
            (directory / "RESULT.json").write_text('{"fixture":true}\n')
            (directory / "FILES.json").write_text('{"fixture":true}\n')
            self.observers[provider] = directory
        self.seal = self.root / "BLIND_SEAL.json"
        patcher = mock.patch.object(evaluate.generate, "validate_blind_source", return_value=({}, [ROW]))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_seal_checks_every_observer_file_and_contains_no_private_text(self):
        canary = "PRIVATE_NATIVE_RETURN_SEAL_CANARY"
        (self.observers["qwen"] / "CAPTURE.json").write_text(json.dumps({"raw_transcript": canary}))
        result = evaluate.seal_observers(self.blind, self.observers, self.seal, IDENTITY)
        self.assertEqual(result["new_model_calls"], 0)
        self.assertNotIn(canary, self.seal.read_text())
        verified = evaluate.verify_seal(self.blind, self.observers, self.seal, IDENTITY)
        self.assertEqual(verified["sha256"], result["sha256"])
        self.assertEqual(verified["status"], "PASS")

    def test_modified_return_after_sealing_is_rejected(self):
        evaluate.seal_observers(self.blind, self.observers, self.seal, IDENTITY)
        (self.observers["whisper"] / "RESULT.json").write_text('{"modified":true}\n')
        with self.assertRaisesRegex(ValueError, "SEALED_BLIND_RECEIPTS_UNCHANGED"):
            evaluate.verify_seal(self.blind, self.observers, self.seal, IDENTITY)

    def test_added_or_deleted_receipt_after_sealing_is_rejected(self):
        evaluate.seal_observers(self.blind, self.observers, self.seal, IDENTITY)
        extra = self.observers["phoneme"] / "extra.json"
        extra.write_text('{}\n')
        with self.assertRaises(ValueError):
            evaluate.verify_seal(self.blind, self.observers, self.seal, IDENTITY)
        extra.unlink()
        (self.observers["phoneme"] / "FILES.json").unlink()
        with self.assertRaises(ValueError):
            evaluate.verify_seal(self.blind, self.observers, self.seal, IDENTITY)

    def test_cannot_overwrite_an_existing_seal(self):
        evaluate.seal_observers(self.blind, self.observers, self.seal, IDENTITY)
        with self.assertRaisesRegex(ValueError, "FRESH_BLIND_SEAL"):
            evaluate.seal_observers(self.blind, self.observers, self.seal, IDENTITY)

    def test_partial_execution_cannot_unlock_labels(self):
        (self.observers["parakeet"] / "FILES.json").unlink()
        with self.assertRaisesRegex(ValueError, "OBSERVER_EXECUTION_NOT_TERMINAL"):
            evaluate.seal_observers(self.blind, self.observers, self.seal, IDENTITY)

    def test_missing_seal_stops_before_full_source_is_read(self):
        with mock.patch.object(evaluate.observe, "source_check"), \
             mock.patch.object(evaluate.generate, "validate_source") as full_source:
            report = evaluate.evaluate(self.root / "full", self.blind, self.observers,
                                       None, IDENTITY, seal_path=self.seal)
        full_source.assert_not_called()
        self.assertEqual(report["status"], "INCOMPLETE_BLIND_SEAL")
        self.assertEqual(report["source_status"], "UNKNOWN")

    def test_changed_blind_manifest_is_rejected(self):
        evaluate.seal_observers(self.blind, self.observers, self.seal, IDENTITY)
        (self.blind / "BLIND_SOURCE.json").write_text('{"modified":true}\n')
        with self.assertRaises(ValueError):
            evaluate.verify_seal(self.blind, self.observers, self.seal, IDENTITY)


class IndependentEvaluationTests(unittest.TestCase):
    def test_missing_and_failed_outputs_are_unknown_not_exact_matches(self):
        observations = {provider: {ROW["id"]: {
            "status": "failed", "raw_transcript": ROW["requested_text"],
            "phone_tokens": [ROW["ipa"]], "forward_attempts": 1,
        }} for provider in evaluate.PROVIDERS}
        row = evaluate._row_result(ROW, observations)
        self.assertFalse(row["four_observers_complete"])
        self.assertFalse(row["three_asr_exact_agreement"])
        self.assertFalse(row["independent_phoneme_support"])
        for provider in evaluate.TEXT_PROVIDERS:
            self.assertIsNone(row["observers"][provider]["exact_text_match"])
        self.assertIsNone(row["observers"]["phoneme"]["exact_ipa_support"])

    def test_three_asr_agreement_is_distinct_from_target_accuracy(self):
        observations = {provider: {ROW["id"]: {
            "status": "success", "raw_transcript": "Hey Vosen.", "phone_tokens": [],
        }} for provider in evaluate.PROVIDERS}
        row = evaluate._row_result(ROW, observations)
        self.assertTrue(all(row["asr_pairwise_agreement"].values()))
        self.assertFalse(row["three_asr_exact_agreement"])
        for provider in evaluate.TEXT_PROVIDERS:
            self.assertTrue(row["observers"][provider]["other_candidate_match"])

    def test_failed_readback_retains_proven_forward_lower_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "rows" / ROW["id"]
            directory.mkdir(parents=True)
            receipt = {"provider": "qwen", "id": ROW["id"], "run": dict(IDENTITY),
                       "input_pcm_sha256": ROW["pcm_sha256"], "input_wav_sha256": ROW["wav_sha256"],
                       "observer": evaluate.observe.identity("qwen")}
            for name in ("STARTED.json", "FORWARD_STARTED.json", "FORWARD_RETURNED.json"):
                (directory / name).write_text(json.dumps(receipt))
            result = evaluate._fallback_summary("qwen", root, [ROW], IDENTITY)
            self.assertIsNone(result["actual_forward_attempts"])
            self.assertEqual(result["attempts_lower_bound"], 1)
            self.assertEqual(result["native_returns_lower_bound"], 1)
            self.assertEqual(result["capture_receipts_lower_bound"], 0)
            receipt["run"]["run_id"] = "different"
            (directory / "FORWARD_STARTED.json").write_text(json.dumps(receipt))
            result = evaluate._fallback_summary("qwen", root, [ROW], IDENTITY | {"run_id": "1234"})
            self.assertEqual(result["attempts_lower_bound"], 0)


if __name__ == "__main__":
    unittest.main()
