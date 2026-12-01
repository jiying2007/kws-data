from __future__ import annotations

import copy
import json
import tempfile
import unittest
from unittest import mock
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
                    "input_started": True, "forward_attempts": 1, "forward_attempts_lower_bound": 1,
                    "native_return_observed": True,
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
                    "input_started": True, "forward_attempts": 1, "forward_attempts_lower_bound": 1,
                    "native_return_observed": True,
                "exact_ipa_support": True,
                "phone_tokens": [CANARIES[4]],
                "normalized_ipa": CANARIES[3],
            }
            rows.append({
                "id": f"clip-{(index + (0 if candidate == 'MERO' else 6)):020x}",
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
                "asr_pairwise_agreement": {"qwen_whisper": True, "qwen_parakeet": True, "whisper_parakeet": True},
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
        "blind_seal": {"status": "PASS", "sha256": HASH, "new_model_calls": 0},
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
        with mock.patch.object(public, "_recompute_from_raw", return_value=copy.deepcopy(report)):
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
            with mock.patch.object(public, "_recompute_from_raw", return_value=copy.deepcopy(report)):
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
        measured = copy.deepcopy(report)
        report["observer_summaries"]["qwen"]["completed_count"] = 11
        with mock.patch.object(public, "_recompute_from_raw", return_value=measured):
            aggregate = public.build_aggregate(report, self.plan, IDENTITY)
        self.assertEqual(aggregate["status"], "INCOMPLETE_OR_UNKNOWN")
        self.assertEqual(aggregate["source_evidence"]["evaluation_consistency"], "UNKNOWN_OR_FAIL")
        self.assertFalse(aggregate["gates"]["scale_up_allowed"])

    def test_forged_consistent_summary_without_raw_receipts_never_passes(self):
        aggregate = public.build_aggregate(make_report(self.plan), self.plan, IDENTITY)
        self.assertEqual(aggregate["status"], "INCOMPLETE_OR_UNKNOWN")
        self.assertIsNone(aggregate["observer_summaries"]["qwen"]["actual_forward_attempts"])
        self.assertFalse(aggregate["source_evidence"]["counters_recomputed_from_raw_receipts"])

    def test_twelve_public_rows_keep_hashes_counts_and_booleans_only(self):
        report = make_report(self.plan)
        with mock.patch.object(public, "_recompute_from_raw", return_value=copy.deepcopy(report)):
            aggregate = public.build_aggregate(report, self.plan, IDENTITY)
        self.assertEqual(len(aggregate["rows"]), 12)
        for row in aggregate["rows"]:
            self.assertEqual(row["wav_sha256"], HASH)
            self.assertEqual(row["pcm_sha256"], HASH)
            self.assertNotIn("requested_text", row)
            self.assertNotIn("source_group_id", row)
            self.assertNotIn("ipa", row)
            for provider, observation in row["observers"].items():
                self.assertEqual(observation["forward_attempts"], 1)
                self.assertTrue(observation["native_return_observed"])
                self.assertEqual(observation["capture_sha256"], HASH)
                self.assertNotIn("raw_transcript", observation)
                self.assertNotIn("phone_tokens", observation)
                self.assertNotIn("normalized_transcript", observation)
                self.assertNotIn("error", observation)
        self.assertEqual(aggregate["observer_agreement"]["qwen_whisper"]["agreement_count"], 12)

    def test_text_in_allowed_identifier_is_rejected(self):
        report = make_report(self.plan)
        report["rows"][0]["id"] = CANARIES[0]
        with mock.patch.object(public, "_recompute_from_raw", return_value=copy.deepcopy(report)):
            aggregate = public.build_aggregate(report, self.plan, IDENTITY)
        self.assertEqual(aggregate["status"], "INCOMPLETE_OR_UNKNOWN")
        self.assertNotIn(CANARIES[0], json.dumps(aggregate))

    def test_recompute_failure_text_never_leaks_or_becomes_zero(self):
        with mock.patch.object(public, "_recompute_from_raw", side_effect=ValueError(CANARIES[5])):
            aggregate = public.build_aggregate(make_report(self.plan), self.plan, IDENTITY)
        self.assertNotIn(CANARIES[5], json.dumps(aggregate))
        self.assertIsNone(aggregate["observer_summaries"]["qwen"]["actual_forward_attempts"])

    def test_actual_failure_preserves_nonzero_forward_lower_bound(self):
        report = make_report(self.plan)
        summary = report["observer_summaries"]["qwen"]
        summary.update(actual_forward_attempts=None, attempts_lower_bound=1, attempts_upper_bound=12,
                       native_forward_returns=None, native_returns_lower_bound=1,
                       completed_count=None, failed_count=None, unknown_count=12,
                       not_started_count=None, terminal_receipt_present=False, status="READBACK_FAILED")
        for row in report["rows"]:
            row["observers"]["qwen"].update(status="unknown", forward_attempts=None,
                                           exact_text_match=None, capture_sha256=None)
        report["candidate_summary"] = public._recompute_candidates(report["rows"])
        with mock.patch.object(public, "_recompute_from_raw", return_value=copy.deepcopy(report)):
            aggregate = public.build_aggregate(report, self.plan, IDENTITY)
        self.assertEqual(aggregate["status"], "INCOMPLETE_OR_UNKNOWN")
        self.assertIsNone(aggregate["observer_summaries"]["qwen"]["actual_forward_attempts"])
        self.assertEqual(aggregate["observer_summaries"]["qwen"]["attempts_lower_bound"], 1)
        self.assertEqual(aggregate["observer_summaries"]["qwen"]["native_returns_lower_bound"], 1)

    def test_workflow_runs_blind_first_and_uploads_only_two_aggregate_files(self):
        workflow_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "assets.yml"
        workflow = workflow_path.read_text()
        blind = workflow.index('"$RUNNER_TEMP/blind-source.zip"')
        observers = workflow.index("automation/voxcpm_observer_recovery.py --run-all")
        seal = workflow.index("evaluate.seal_observers(")
        full = workflow.index('"$RUNNER_TEMP/full-source.zip"')
        self.assertLess(blind, observers)
        self.assertLess(observers, seal)
        self.assertLess(seal, full)
        self.assertIn("steps.blind_seal.outcome == 'success'", workflow[seal:full])
        self.assertIn("steps.public_projection.outcome == 'success'", workflow)
        self.assertIn("public-evidence/aggregate-status.json", workflow)
        self.assertIn("public-evidence/artifact-index.json", workflow)
        self.assertNotIn("path: ${{ runner.temp }}/observers", workflow)
        self.assertNotIn("path: ${{ runner.temp }}/evaluation-private", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-qwen-", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-whisper-", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-parakeet-", workflow)
        self.assertNotIn("voxcpm-v7-observer-recovery-phoneme-", workflow)

    def test_final_directory_verifier_rejects_extra_files_and_nested_private_fields(self):
        report = make_report(self.plan)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "public"
            with mock.patch.object(public, "_recompute_from_raw", return_value=copy.deepcopy(report)):
                public.write_public_artifacts(output, report, self.plan, IDENTITY)
            extra = output / "private.json"
            extra.write_text(json.dumps({"error": CANARIES[5]}))
            with self.assertRaisesRegex(ValueError, "EXACT_TWO_PUBLIC_FILES"):
                public.verify_public_artifact_directory(output)
            extra.unlink()
            path = output / "aggregate-status.json"
            aggregate = json.loads(path.read_bytes())
            aggregate["observer_summaries"]["qwen"]["private_diagnostic"] = CANARIES[5]
            raw = public.canonical(aggregate)
            path.write_bytes(raw)
            index_path = output / "artifact-index.json"
            index = json.loads(index_path.read_bytes())
            index["files"][0].update(bytes=len(raw), sha256=public.sha(raw))
            index_path.write_bytes(public.canonical(index))
            with self.assertRaisesRegex(ValueError, "PUBLIC_SUMMARY_FIELDS"):
                public.verify_public_artifact_directory(output)

    def test_artifact_names_are_frozen_not_free_text_fields(self):
        plan = copy.deepcopy(self.plan)
        plan["source_artifacts"]["full"]["name"] = CANARIES[0]
        with self.assertRaisesRegex(ValueError, "FROZEN_SOURCE_ARTIFACT_IDENTITIES"):
            public.build_aggregate(make_report(plan), plan, IDENTITY)

    def test_missing_full_source_and_seal_still_emit_two_unknown_files_with_safe_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            observers = root / "observers"
            qwen = observers / "qwen"
            qwen.mkdir(parents=True)
            receipt = {"stage": "qwen", "run": self.plan["source_run"],
                       "environment_stage": "resource_preflight", "environment_status": "ENVIRONMENT_BLOCKED",
                       "failure_code": "INSUFFICIENT_MEMORY", "private_error": CANARIES[5],
                       "resources": {"cpu_count": 4, "disk_free_bytes": 20 * 1024**3,
                                     "memory_total_bytes": 4 * 1024**3, "memory_available_bytes": 3 * 1024**3,
                                     "private_diagnostic": CANARIES[5]}}
            (qwen / "UNOBSERVED.json").write_text(json.dumps(receipt))
            output = root / "public"
            aggregate = public.write_public_artifacts(output, None, self.plan, IDENTITY,
                                                      root / "missing-source", root / "missing-blind", observers)
            verified = public.verify_public_artifact_directory(output)
            self.assertEqual(verified["public_files"], 2)
            self.assertEqual(aggregate["status"], "INCOMPLETE_OR_UNKNOWN")
            summary = aggregate["observer_summaries"]["qwen"]
            self.assertIsNone(summary["actual_forward_attempts"])
            self.assertEqual(summary["environment"]["failure_code"], "INSUFFICIENT_MEMORY")
            self.assertEqual(summary["environment"]["resources"]["memory_available_bytes"], 3 * 1024**3)
            self.assertNotIn(CANARIES[5], (output / "aggregate-status.json").read_text())
            self.assertFalse(aggregate["source_evidence"]["blind_seal_verified"])

    def test_environment_free_text_and_wrong_resource_types_become_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "UNOBSERVED.json").write_text(json.dumps({
                "stage": "qwen", "run": self.plan["source_run"], "environment_stage": {"error": CANARIES[5]},
                "environment_status": CANARIES[5], "failure_code": CANARIES[5],
                "resources": {"cpu_count": True, "disk_free_bytes": CANARIES[5],
                              "memory_total_bytes": -1, "memory_available_bytes": 2**100}}))
            result = public._environment_public_summary("qwen", directory)
            self.assertEqual(result["stage"], "UNKNOWN")
            self.assertEqual(result["status"], "UNKNOWN")
            self.assertEqual(result["failure_code"], "UNKNOWN")
            self.assertTrue(all(value is None for value in result["resources"].values()))
            self.assertNotIn(CANARIES[5], json.dumps(result))

    def test_initialization_diagnostic_is_only_class_and_exact_private_error_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            blind = root / "blind"
            observer = root / "qwen"
            blind.mkdir()
            observer.mkdir()
            blind_raw = b'{"blind_fixture":true}\n'
            (blind / "BLIND_SOURCE.json").write_bytes(blind_raw)
            error = "ModuleNotFoundError: " + CANARIES[5]
            receipt = {"schema": public.observe.SCHEMA, "provider": "qwen", "run": self.plan["source_run"],
                       "source_sha256": public.sha(blind_raw), "initialization_error": error}
            (observer / "RESULT.json").write_text(json.dumps(receipt))
            result = public._initialization_diagnostic("qwen", observer, blind)
            self.assertEqual(result["initialization_failure_class"], "ModuleNotFoundError")
            self.assertEqual(result["private_diagnostic_sha256"], public.sha(error.encode()))
            self.assertNotIn(CANARIES[5], json.dumps(result))
            receipt["source_sha256"] = "0" * 64
            (observer / "RESULT.json").write_text(json.dumps(receipt))
            self.assertEqual(public._initialization_diagnostic("qwen", observer, blind), {
                "initialization_failure_class": None, "private_diagnostic_sha256": None})


if __name__ == "__main__":
    unittest.main()
