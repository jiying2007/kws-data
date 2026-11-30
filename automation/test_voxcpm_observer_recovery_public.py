from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import voxcpm_observer_recovery_public as public

IDENTITY = {
    "repository": "jiying2007/kws-data",
    "commit": "a" * 40,
    "run_id": "123456789",
    "run_attempt": "1",
    "event": "push",
}
HASH = "a" * 64
CANARIES = (
    "TARGET_TEXT_CANARY_7d3e",
    "RAW_ASR_CANARY_9f12",
    "NORMALIZED_ASR_CANARY_1b8c",
    "IPA_TARGET_CANARY_4a61",
    "PHONE_TOKENS_CANARY_6c20",
    "PRIVATE_ERROR_CANARY_0e91",
)


def make_report(plan):
    rows = []
    for candidate in public.CANDIDATES:
        for index in range(6):
            observers = {
                provider: {
                    "status": "success",
                    "capture_sha256": HASH,
                    "exact_text_match": True,
                    "raw_transcript": CANARIES[1],
                    "normalized_transcript": CANARIES[2],
                    "error": CANARIES[5],
                }
                for provider in ("qwen", "whisper", "parakeet")
            }
            observers["phoneme"] = {
                "status": "success",
                "capture_sha256": HASH,
                "exact_ipa_support": True,
                "phone_tokens": [CANARIES[4]],
                "normalized_ipa": CANARIES[3],
            }
            rows.append({
                "id": f"{candidate}-TRAIN-{index:02d}",
                "candidate": candidate,
                "requested_text": CANARIES[0],
                "ipa": CANARIES[3],
                "source_role": "TRAIN",
                "source_group_id": f"group-{index}",
                "generation_status": "success",
                "wav_sha256": HASH,
                "pcm_sha256": HASH,
                "observers": observers,
                "four_observers_complete": True,
                "three_asr_exact_agreement": True,
                "independent_phoneme_support": True,
            })
    candidate_summary = {
        candidate: {
            "denominator": 6,
            "all_four_observers_complete": 6,
            "three_asr_exact_agreement": 6,
            "independent_phoneme_support": 6,
            "source_audio_quality_pass": 6,
        }
        for candidate in public.CANDIDATES
    }
    summaries = {
        provider: {
            "provider": provider,
            "denominator": 12,
            "terminal_receipt_present": True,
            "actual_forward_attempts": 12,
            "attempts_lower_bound": 12,
            "attempts_upper_bound": 12,
            "native_forward_returns": 12,
            "completed_count": 12,
            "failed_count": 0,
            "not_started_count": 0,
            "unknown_count": 0,
            "status": "COMPLETE",
            "error": CANARIES[5],
        }
        for provider in public.PROVIDERS
    }
    return {
        "schema": public.EVALUATION_SCHEMA,
        "run": plan["source_run"],
        "diagnostic_only": True,
        "training_allowed": False,
        "product_promotion_allowed": False,
        "calibration_locked_bytes_opened": False,
        "retry_count": 0,
        "source_status": "PASS",
        "blind_source_status": "PASS",
        "source": {"requested_text": CANARIES[0], "ipa": CANARIES[3]},
        "observer_summaries": summaries,
        "rows": rows,
        "candidate_summary": candidate_summary,
        "observation_collection": "COMPLETE",
        "machine_pronunciation_gate": "PASS",
        "naturalness_gate": "REQUIRES_BLIND_HUMAN_LISTENING",
        "commercial_derivative_clearance": "NOT_ASSERTED_LEGAL_REVIEW_REQUIRED",
        "scale_up_allowed": False,
        "scale_up_blockers": [
            "BLIND_HUMAN_NATURALNESS_REVIEW",
            "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW",
        ],
        "status": "FOUR_OBSERVER_COLLECTION_COMPLETE",
    }


class PublicProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = json.loads(public.observe.regular(public.PLAN_PATH))

    def test_public_projection_excludes_all_text_and_error_canaries(self):
        report = make_report(self.plan)
        aggregate = public.build_aggregate(report, self.plan, IDENTITY)
        serialized = json.dumps(aggregate, ensure_ascii=False, sort_keys=True)
        for canary in CANARIES:
            self.assertNotIn(canary, serialized)
        self.assertEqual(aggregate["status"], "FOUR_OBSERVER_COLLECTION_COMPLETE")
        self.assertEqual(aggregate["gates"]["machine_pronunciation_gate"], "PASS")
        self.assertFalse(aggregate["gates"]["scale_up_allowed"])
        self.assertEqual(aggregate["candidate_summary"]["MERO"]["three_asr_exact_agreement"], 6)
        self.assertEqual(aggregate["candidate_summary"]["VOSEN"]["independent_phoneme_support"], 6)
        self.assertEqual(aggregate["observer_summaries"]["qwen"]["actual_forward_attempts"], 12)

    def test_public_artifact_contains_exactly_two_allowlisted_files(self):
        report = make_report(self.plan)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "public"
            public.write_public_artifacts(output, report, self.plan, IDENTITY)
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"aggregate-status.json", "artifact-index.json"},
            )
            aggregate_text = (output / "aggregate-status.json").read_text()
            index_text = (output / "artifact-index.json").read_text()
            for canary in CANARIES:
                self.assertNotIn(canary, aggregate_text)
                self.assertNotIn(canary, index_text)
            index = json.loads(index_text)
            self.assertTrue(index["public_projection_only"])
            self.assertFalse(index["raw_transcripts_uploaded"])
            self.assertFalse(index["target_text_uploaded"])
            self.assertFalse(index["phone_tokens_uploaded"])
            self.assertFalse(index["raw_observer_receipts_uploaded"])

    def test_missing_report_is_unknown_not_zero_or_pass(self):
        aggregate = public.build_aggregate(None, self.plan, IDENTITY)
        self.assertEqual(aggregate["status"], "INCOMPLETE_OR_UNKNOWN")
        self.assertEqual(aggregate["gates"]["observation_collection"], "INCOMPLETE_OR_UNKNOWN")
        self.assertEqual(aggregate["gates"]["machine_pronunciation_gate"], "NOT_PASSED")
        self.assertFalse(aggregate["gates"]["scale_up_allowed"])
        self.assertFalse(aggregate["source_evidence"]["evaluation_report_present"])
        self.assertIsNone(aggregate["observer_summaries"]["qwen"]["actual_forward_attempts"])

    def test_summary_counter_mismatch_fails_closed(self):
        report = make_report(self.plan)
        report["observer_summaries"]["qwen"]["completed_count"] = 11
        aggregate = public.build_aggregate(report, self.plan, IDENTITY)
        self.assertEqual(aggregate["status"], "INCOMPLETE_OR_UNKNOWN")
        self.assertEqual(aggregate["source_evidence"]["evaluation_consistency"], "UNKNOWN_OR_FAIL")
        self.assertFalse(aggregate["gates"]["scale_up_allowed"])

    def test_workflow_runs_blind_first_and_uploads_only_two_aggregate_files(self):
        workflow_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "voxcpm-v7-observers-recovery.yml"
        workflow = workflow_path.read_text()
        blind = workflow.index("Download and authenticate the immutable blind VoxCPM packet only")
        observers = workflow.index("Run the four pinned observers once on the same blind audio")
        full = workflow.index("Download and authenticate the full source only after all blind observers finish")
        self.assertLess(blind, observers)
        self.assertLess(observers, full)
        self.assertIn("public-evidence/aggregate-status.json", workflow)
        self.assertIn("public-evidence/artifact-index.json", workflow)
        self.assertNotIn("path: ${{ runner.temp }}/observers", workflow)
        self.assertNotIn("path: ${{ runner.temp }}/evaluation-private", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-qwen-", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-whisper-", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-parakeet-", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-phoneme-", workflow)


if __name__ == "__main__":
    unittest.main()
