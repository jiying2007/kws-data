#!/usr/bin/env python3
"""Independent, standard-library-only validation of the public V7 projection.

This reader never imports the production observer, evaluator, or projector. It
never opens audio, labels, raw receipts, transcriptions, or model weights. A PASS
means the supplied public projection is internally verified at the documented
scope; it is not a substitute for private receipt readback, blind-order proof,
human listening, legal clearance, or a complete first-acceptance decision.

Unknown counters remain null. Bounds are reconstructed per input, not obtained
by replacing null with zero. An absent phase commitment is not proof of no call.
The optional expected recovery identity must be obtained independently (for
example from GitHub's run API); without both values this reader cannot PASS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import sys
from pathlib import Path


PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
CANDIDATES = ("MERO", "VOSEN")
STAGES = ("STARTED", "FORWARD_STARTED", "FORWARD_RETURNED", "CAPTURE")
PAIRS = {"qwen_whisper": ("qwen", "whisper"),
         "qwen_parakeet": ("qwen", "parakeet"),
         "whisper_parakeet": ("whisper", "parakeet")}
SHA = re.compile(r"[0-9a-f]{64}\Z")
COMMIT = re.compile(r"[0-9a-f]{40}\Z")
RUN_ID = re.compile(r"[1-9][0-9]*\Z")
CLIP_ID = re.compile(r"clip-[0-9a-f]{20}\Z")
SOURCE_IDENTITY = {"repository": "jiying2007/kws-data", "run_id": "46224271719",
                   "commit": "665db462623ef877dd62e98ae2f96734d4fb6c08",
                   "run_attempt": "1", "event": "push"}
SOURCE_ARTIFACTS = {
    "full": {"id": 15295008777, "name": "voxcpm-v7-source-46224271719", "bytes": 1049302,
             "sha256": "1e3b5832c357215fe6571809fb90cf34d38b2c8ea21b2f13448689809afc0d17"},
    "blind": {"id": 15294824534, "name": "voxcpm-v7-blind-source-46224271719", "bytes": 642058,
              "sha256": "5386418d2a15aeff215d89e14bfe462aa70d2e36baf8057f2f7ab8ca68bc5df5"},
}
# These values were copied from the frozen implementation, not loaded at runtime.
MODEL_PINS = {
    "qwen": {"recognizer_id": "qwen", "model_family": "qwen3-asr",
        "model_id": "Qwen/Qwen3-ASR-0.6B", "model_revision": "5eb144179a02acc5e5ba31e748d22b0cf3e303b0",
        "model_sha256": "79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea",
        "decode_config": {"language": "English", "context": "", "max_new_tokens": 128,
            "batch_size": 1, "dtype": "float32", "device": "cpu", "attention": "sdpa"}},
    "whisper": {"recognizer_id": "whisper", "model_family": "whisper",
        "model_id": "openai/whisper-small", "model_revision": "31243bad24cc746f07d4c8bfdd2d974872cb1803",
        "model_sha256": "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794",
        "decode_config": {"language": "en", "task": "transcribe", "fp16": False,
            "prompt": None, "prefix": None, "temperature": 0.0, "device": "cpu",
            "without_timestamps": True, "beam_size": None, "best_of": None,
            "decoder": "ONE_PADDED_WINDOW_GREEDY_DECODE", "maximum_input_seconds": 30,
            "input_padding": "RIGHT_ZERO_PAD_WAVEFORM_TO_480000_BEFORE_LOG_MEL",
            "input_trimming": False, "input_sample_rate": 16000}},
    "parakeet": {"recognizer_id": "parakeet", "model_family": "parakeet-tdt",
        "model_id": "nvidia/parakeet-tdt-0.6b-v3", "model_revision": "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
        "model_sha256": "e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e",
        "decode_config": {"device": "cpu", "prompt": None, "threads": 4,
            "timeout_seconds": 180, "warmup": False, "streaming": False}},
    "phoneme": {"recognizer_id": "phoneme", "model_family": "wav2vec2-xlsr",
        "model_id": "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
        "model_revision": "2c733782da5604684829819a5eb744c193fe9398",
        "model_sha256": "04366b6c8d24099ef313cf02f0e58d26f5dddfda16edbfc8eb2c713d94a9f551",
        "decode_config": {"device": "cpu", "decoder": "ctc-greedy", "target_input": None,
            "special_tokens_removed": True, "phonemizer_used": False, "weights_only": True}},
}
RUNTIME_PINS = {
    "qwen": {"torch": "2.9.1+cpu", "torchaudio": "2.9.1+cpu", "qwen-asr": "0.0.6", "huggingface-hub": "0.36.2"},
    "whisper": {"torch": "2.9.1+cpu", "openai-whisper": "20250625"},
    "parakeet": {"huggingface-hub": "0.36.2", "hf-xet": "1.2.0"},
    "phoneme": {"torch": "2.9.1+cpu", "transformers": "4.46.3", "numpy": "1.26.4", "huggingface-hub": "0.36.2"},
}
CALL_ACCOUNTING = {"unit": "ONE_COMPLETE_AUDIO_NATIVE_INFERENCE_INVOCATION",
    "maximum_invocations_per_input": 1, "automatic_inference_retries": 0,
    "warmup_invocations": 0,
    "autoregressive_decoder_steps": "INTERNAL_TO_ONE_INVOCATION_NOT_INPUT_RETRIES",
    "individual_torch_forward_count_claimed": False}
ROW_STATUSES = {"success", "failed", "not_started", "unknown", "missing"}
RUN_STATUSES = {"COMPLETE", "INCOMPLETE", "INCOMPLETE_UNKNOWN_COUNTERS",
    "INCOMPLETE_OR_UNKNOWN", "FOUR_OBSERVER_COLLECTION_COMPLETE", "INCOMPLETE_SOURCE",
    "INCOMPLETE_BLIND_SOURCE", "INCOMPLETE_BLIND_SEAL", "READBACK_FAILED"}
ENV_STAGES = {"resource_preflight", "dependency_install", "dependency_validation", "observer_execution", "UNKNOWN"}
ENV_STATUSES = {"UNKNOWN", "PROCESS_RETURNED", "PROCESS_FAILED", "TIMEOUT", "DEPENDENCY_FAILED", "ENVIRONMENT_BLOCKED"}
ENV_FAILURES = {"INSUFFICIENT_DISK", "INSUFFICIENT_MEMORY", "DEPENDENCY_INSTALL_TIMEOUT",
    "DEPENDENCY_INSTALL_FAILED", "DEPENDENCY_VALIDATION_FAILED", "OBSERVER_TIMEOUT",
    "OBSERVER_PROCESS_FAILED", "UNKNOWN"}
INIT_FAILURES = {"PackageNotFoundError", "ModuleNotFoundError", "ImportError", "ValueError",
    "OSError", "RuntimeError", "TimeoutError", "HTTPError", "UNKNOWN"}
RESOURCE_FIELDS = {"cpu_count", "disk_free_bytes", "memory_total_bytes", "memory_available_bytes"}
COUNTERS = {"actual_forward_attempts", "attempts_lower_bound", "attempts_upper_bound",
    "native_forward_returns", "native_returns_lower_bound", "capture_receipts_lower_bound",
    "completed_count", "failed_count", "not_started_count", "unknown_count"}
SUMMARY_HASHES = {"resolved_distributions_sha256", "requirements_sha256", "verified_asset_files_sha256",
    "observer_code_sha256", "model_lock_sha256", "result_sha256", "files_manifest_sha256",
    "private_diagnostic_sha256"}
ROW_FLAGS = ("four_observers_complete", "three_asr_exact_agreement",
             "independent_phoneme_support", "source_audio_quality_pass")
CHECK_NAMES = ("artifact_file_closure", "public_fixed_schema", "public_privacy_allowlist",
    "frozen_source_identity", "g0_source_integrity", "audio_row_join", "model_runtime_pins",
    "forward_count_recalculation", "stage_commitments", "candidate_group_pairwise_recalculation",
    "gate_recalculation", "recovery_identity_external_binding")


class InvalidEvidence(Exception):
    """Only fixed, non-private codes are carried across this boundary."""


def require(condition, code):
    if not condition:
        raise InvalidEvidence(code)


def equal(left, right):
    """JSON equality retaining the distinction between booleans and integers."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def fields(value, names, code):
    require(type(value) is dict and set(value) == set(names), code)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def is_hash(value):
    return type(value) is str and SHA.fullmatch(value) is not None


def is_count(value, maximum=12):
    return type(value) is int and 0 <= value <= maximum


def optional_hash(value):
    return value is None or is_hash(value)


def nullable_bool(value):
    return value is None or type(value) is bool


def exact_sum(values):
    return sum(values) if all(type(value) is int for value in values) else None


def parse_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def reject_constant(_value):
    raise InvalidEvidence("NONFINITE_JSON_VALUE")


def regular_bytes(path):
    path = Path(path).absolute()
    require(not any(item.is_symlink() for item in (path, *path.parents)), "SYMLINK_INPUT_REJECTED")
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= 8 * 1024 * 1024,
            "INPUT_NOT_REGULAR_BOUNDED_FILE")
    raw = path.read_bytes()
    require(len(raw) == info.st_size, "INPUT_CHANGED_DURING_READ")
    return raw


def load_json(path):
    raw = regular_bytes(path)
    return json.loads(raw, object_pairs_hook=parse_object, parse_constant=reject_constant), raw


class Review:
    def __init__(self):
        self.report = {
            "schema": "voxcpm-v7-independent-public-readback-v1",
            "verification_status": "UNKNOWN", "execution_status": "UNKNOWN",
            "scope": {"public_projection_only": True, "new_model_calls": 0,
                "production_modules_imported": False, "raw_private_receipts_opened": False,
                "source_audio_bytes_reopened": False, "private_text_recomputed": False,
                "private_raw_readback": "RUNNER_EVALUATOR_AND_PROJECTOR_ATTESTATION_ONLY",
                "blind_order": "RUNNER_SEAL_ATTESTATION_ONLY",
                "stage_binding": "PUBLIC_HASH_PRESENCE_SEQUENCE_AND_CAPTURE_EQUALITY_ONLY",
                "candidate_label_binding": "PUBLIC_ENUMS_AND_SIX_ROWS_EACH_ONLY",
                "source_group_binding": "PUBLIC_HASH_GROUPS_ONLY",
                "pairwise_text_equality": "PUBLIC_BOOLEAN_AGGREGATION_AND_LOGICAL_CONSISTENCY_ONLY",
                "privacy_canary_execution": "NOT_PRESENT_IN_THESE_INPUTS",
                "first_acceptance_decision": "REQUIRES_RUNNER_AND_CI_EVIDENCE_BEYOND_THIS_REPORT",
                "naturalness": "REQUIRES_BLIND_HUMAN_LISTENING",
                "commercial_rights": "NOT_ASSERTED_LEGAL_REVIEW_REQUIRED"},
            "limitations": {
                "process_label_isolation": "NOT_PASSED_PHASE_A_IMPORTED_SOURCE_LABEL_CONSTANTS",
                "label_conditioning": "MODEL_INPUT_LABEL_CONDITIONING_NOT_ESTABLISHED_BY_THIS_READER",
                "blind_file_release_order": "REQUIRES_RUNNER_SEAL_AND_WORKFLOW_EVIDENCE",
                "calibration_locked_history": "PRIOR_ACCESS_EVENT_REPORTED_BY_COORDINATOR_NOT_REVERIFIED_HERE",
                "public_calibration_flag_scope": "CURRENT_PROJECTION_CLAIM_DOES_NOT_CLEAR_HISTORICAL_ACCESS",
                "public_hash_scope": "HASHES_CANNOT_RECONSTRUCT_OR_REOPEN_PRIVATE_RECEIPT_TEXT",
                "source_audio_scope": "JOINS_G0_HASHES_WITHOUT_REHASHING_OR_MODIFYING_AUDIO",
                "first_acceptance_scope": "PUBLIC_VERIFICATION_PASS_DOES_NOT_OVERRIDE_COORDINATOR_AUDIT_FAILURES"},
            "inputs": {"aggregate_sha256": None, "aggregate_bytes": None,
                "index_sha256": None, "index_bytes": None, "source_integrity_sha256": None,
                "source_integrity_bytes": None},
            "original_source_run": dict(SOURCE_IDENTITY), "recovery_run": None,
            "recovery_identity_external_binding": "NOT_CHECKED",
            "checks": {key: "NOT_RUN" for key in CHECK_NAMES}, "issues": [],
            "expected_model_pins": MODEL_PINS, "providers": {}, "rows": [],
            "totals": {"denominator": 48, "actual_forward_attempts": None,
                "attempts_lower_bound": None, "attempts_upper_bound": None,
                "native_forward_returns": None, "native_returns_lower_bound": None,
                "native_returns_upper_bound": None, "completed_count": None,
                "failed_count": None, "not_started_count": None, "unknown_count": None},
            "candidate_summary_recomputed": {}, "source_group_summary_recomputed": {},
            "observer_agreement_recomputed": {}, "gates_recomputed": None,
        }

    def issue(self, section, code, provider=None, row_id=None, unknown=False):
        status = "UNKNOWN" if unknown else "FAIL"
        if self.report["checks"][section] != "FAIL":
            self.report["checks"][section] = status
        entry = {"check": section, "code": code, "severity": status,
                 "provider": provider if provider in PROVIDERS else None,
                 "id": row_id if type(row_id) is str and CLIP_ID.fullmatch(row_id) else None}
        if entry not in self.report["issues"]:
            self.report["issues"].append(entry)

    def test(self, condition, section, code, provider=None, row_id=None, unknown=False):
        if not condition:
            self.issue(section, code, provider, row_id, unknown)
        return bool(condition)

    def finish(self, section):
        if self.report["checks"][section] == "NOT_RUN":
            self.report["checks"][section] = "PASS"

    def run_section(self, section, function, *args):
        try:
            value = function(*args)
        except InvalidEvidence as exc:
            self.issue(section, str(exc))
            return None
        except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError):
            self.issue(section, "INPUT_UNREADABLE_OR_INVALID")
            return None
        self.finish(section)
        return value

    def finalize(self):
        states = list(self.report["checks"].values())
        self.report["verification_status"] = (
            "FAIL" if "FAIL" in states else "PASS" if all(s == "PASS" for s in states) else "UNKNOWN")
        return self.report


def read_public(directory, review):
    directory = Path(directory).absolute()
    require(directory.is_dir() and not any(p.is_symlink() for p in (directory, *directory.parents)),
            "PUBLIC_DIRECTORY_NOT_REGULAR")
    require({p.name for p in directory.iterdir()} == {"aggregate-status.json", "artifact-index.json"},
            "PUBLIC_FILE_ALLOWLIST_VIOLATION")
    aggregate, raw = load_json(directory / "aggregate-status.json")
    index, index_raw = load_json(directory / "artifact-index.json")
    review.report["inputs"].update(aggregate_sha256=digest(raw), aggregate_bytes=len(raw),
                                  index_sha256=digest(index_raw), index_bytes=len(index_raw))
    expected = {"schema": "english-voxcpm-v7-public-artifact-index-v2", "public_projection_only": True,
        "raw_transcripts_uploaded": False, "normalized_transcripts_uploaded": False,
        "ipa_uploaded": False, "private_errors_uploaded": False, "target_text_uploaded": False,
        "phone_tokens_uploaded": False, "raw_observer_receipts_uploaded": False,
        "files": [{"path": "aggregate-status.json", "bytes": len(raw), "sha256": digest(raw)}],
        "self_excluded": "artifact-index.json"}
    require(equal(index, expected), "PUBLIC_INDEX_HASH_BYTE_CLOSURE_MISMATCH")
    return aggregate


def validate_public_shape(data):
    fields(data, {"schema", "status", "diagnostic_only", "training_allowed", "product_promotion_allowed",
        "calibration_locked_bytes_opened", "retry_count", "recovery_run", "original_source_run",
        "source_artifacts", "source_evidence", "observer_summaries", "rows", "candidate_summary",
        "source_group_summary", "observer_agreement", "gates", "source_generator_sha256",
        "observer_code_sha256", "recovery_runner_sha256", "public_projection_code_sha256"}, "PUBLIC_TOP_LEVEL_SCHEMA")
    require(data["schema"] == "english-voxcpm-v7-public-aggregate-v2" and
            data["status"] in {"FOUR_OBSERVER_COLLECTION_COMPLETE", "INCOMPLETE_OR_UNKNOWN"}, "PUBLIC_SCHEMA_VERSION_OR_STATUS")
    require(data["diagnostic_only"] is True and data["training_allowed"] is False and
            data["product_promotion_allowed"] is False and data["calibration_locked_bytes_opened"] is False and
            type(data["retry_count"]) is int and data["retry_count"] == 0, "PUBLIC_CONTROL_FLAGS")
    for key in ("source_generator_sha256", "observer_code_sha256", "recovery_runner_sha256", "public_projection_code_sha256"):
        require(is_hash(data[key]), "PUBLIC_CODE_HASH_TYPE")
    require(equal(data["original_source_run"], SOURCE_IDENTITY), "FROZEN_SOURCE_RUN_MISMATCH")
    require(equal(data["source_artifacts"], SOURCE_ARTIFACTS), "FROZEN_ARTIFACT_IDENTITY_MISMATCH")
    identity = data["recovery_run"]
    fields(identity, SOURCE_IDENTITY, "RECOVERY_IDENTITY_FIELDS")
    require(identity["repository"] == SOURCE_IDENTITY["repository"] and
            type(identity["commit"]) is str and COMMIT.fullmatch(identity["commit"]) and
            type(identity["run_id"]) is str and RUN_ID.fullmatch(identity["run_id"]) and
            identity["run_attempt"] == "1" and identity["event"] == "push" and
            identity["run_id"] != SOURCE_IDENTITY["run_id"] and
            identity["commit"] != SOURCE_IDENTITY["commit"], "RECOVERY_IDENTITY_INVALID")
    evidence = data["source_evidence"]
    fields(evidence, {"source_status", "blind_source_status", "source_manifest_sha256", "blind_manifest_sha256",
        "blind_seal_sha256", "blind_seal_verified", "source_row_count", "evaluation_report_present",
        "evaluation_consistency", "counters_recomputed_from_raw_receipts"}, "SOURCE_EVIDENCE_FIELDS")
    require(evidence["source_status"] in {"PASS", "FAIL", "UNKNOWN"} and
            evidence["blind_source_status"] in {"PASS", "FAIL", "UNKNOWN"} and
            evidence["evaluation_consistency"] in {"PASS", "UNKNOWN_OR_FAIL"}, "SOURCE_EVIDENCE_ENUMS")
    require(all(optional_hash(evidence[k]) for k in ("source_manifest_sha256", "blind_manifest_sha256", "blind_seal_sha256")) and
            all(type(evidence[k]) is bool for k in ("blind_seal_verified", "evaluation_report_present", "counters_recomputed_from_raw_receipts")) and
            (evidence["source_row_count"] is None or is_count(evidence["source_row_count"])), "SOURCE_EVIDENCE_TYPES")
    fields(data["observer_summaries"], PROVIDERS, "SUMMARY_PROVIDERS")
    summary_fields = {"provider", "model", "runtime_versions", "python_version", "model_identity_verified",
        "call_accounting", "environment", "initialization_failure_class", "denominator",
        "terminal_receipt_present", "status"} | COUNTERS | SUMMARY_HASHES
    for provider in PROVIDERS:
        summary = data["observer_summaries"][provider]
        fields(summary, summary_fields, "SUMMARY_FIELD_ALLOWLIST")
        require(summary["provider"] == provider and summary["status"] in RUN_STATUSES and
                type(summary["denominator"]) is int and summary["denominator"] == 12 and
                type(summary["terminal_receipt_present"]) is bool and type(summary["model_identity_verified"]) is bool,
                "SUMMARY_FIXED_VALUES")
        require(equal(summary["model"], MODEL_PINS[provider]) and equal(summary["runtime_versions"], RUNTIME_PINS[provider]) and
                equal(summary["call_accounting"], CALL_ACCOUNTING), "MODEL_RUNTIME_OR_DECODE_PIN_MISMATCH")
        require(all(summary[k] is None or is_count(summary[k]) for k in COUNTERS) and
                all(optional_hash(summary[k]) for k in SUMMARY_HASHES), "SUMMARY_COUNTER_OR_HASH_TYPE")
        require(summary["python_version"] is None or summary["python_version"] == "3.12.16", "PYTHON_PIN_MISMATCH")
        require(summary["initialization_failure_class"] is None or summary["initialization_failure_class"] in INIT_FAILURES,
                "INITIALIZATION_FAILURE_ENUM")
        env = summary["environment"]
        fields(env, {"receipt_sha256", "source_binding_verified", "stage", "status", "failure_code", "resources"}, "ENVIRONMENT_FIELDS")
        require(optional_hash(env["receipt_sha256"]) and type(env["source_binding_verified"]) is bool and
                env["stage"] in ENV_STAGES and env["status"] in ENV_STATUSES and env["failure_code"] in ENV_FAILURES,
                "ENVIRONMENT_FIXED_TYPES")
        fields(env["resources"], RESOURCE_FIELDS, "RESOURCE_FIELDS")
        require(all(v is None or is_count(v, 2**60 - 1) for v in env["resources"].values()), "RESOURCE_NUMERIC_TYPES")
    require(type(data["rows"]) is list and len(data["rows"]) in (0, 12), "PUBLIC_ROW_COUNT")
    for row in data["rows"]:
        fields(row, {"id", "candidate", "source_group_sha256", "wav_sha256", "pcm_sha256", "observers",
            "asr_pairwise_agreement"} | set(ROW_FLAGS), "ROW_FIELD_ALLOWLIST")
        require(type(row["id"]) is str and CLIP_ID.fullmatch(row["id"]) and row["candidate"] in CANDIDATES,
                "ROW_ID_OR_CANDIDATE_TYPE")
        require(all(is_hash(row[k]) for k in ("source_group_sha256", "wav_sha256", "pcm_sha256")) and
                all(type(row[k]) is bool for k in ROW_FLAGS), "ROW_HASH_OR_BOOLEAN_TYPE")
        fields(row["asr_pairwise_agreement"], PAIRS, "ROW_PAIRWISE_FIELDS")
        require(all(nullable_bool(v) for v in row["asr_pairwise_agreement"].values()), "ROW_PAIRWISE_TYPES")
        fields(row["observers"], PROVIDERS, "ROW_OBSERVER_PROVIDERS")
        for provider in PROVIDERS:
            observation = row["observers"][provider]
            matches = {"exact_ipa_support", "other_candidate_support"} if provider == "phoneme" else {"exact_text_match", "other_candidate_match"}
            fields(observation, {"status", "input_started", "forward_attempts", "forward_attempts_lower_bound",
                "native_return_observed", "capture_sha256", "stage_receipt_sha256"} | matches, "OBSERVATION_FIELD_ALLOWLIST")
            require(observation["status"] in ROW_STATUSES and
                    all(nullable_bool(observation[k]) for k in {"input_started", "native_return_observed"} | matches) and
                    all(observation[k] is None or is_count(observation[k], 1) for k in ("forward_attempts", "forward_attempts_lower_bound")) and
                    optional_hash(observation["capture_sha256"]), "OBSERVATION_VALUE_TYPES")
            fields(observation["stage_receipt_sha256"], STAGES, "FOUR_STAGE_HASH_FIELDS")
            require(all(optional_hash(v) for v in observation["stage_receipt_sha256"].values()), "STAGE_HASH_TYPES")
    require(type(data["candidate_summary"]) is dict and set(data["candidate_summary"]) <= set(CANDIDATES), "CANDIDATE_SUMMARY_KEYS")
    for value in data["candidate_summary"].values():
        fields(value, {"denominator", "all_four_observers_complete", "three_asr_exact_agreement", "independent_phoneme_support", "source_audio_quality_pass"}, "CANDIDATE_SUMMARY_FIELDS")
        require(all(is_count(v, 6) for v in value.values()), "CANDIDATE_SUMMARY_TYPES")
    require(type(data["source_group_summary"]) is dict, "SOURCE_GROUP_MAP")
    for key, value in data["source_group_summary"].items():
        require(is_hash(key), "SOURCE_GROUP_HASH_TYPE")
        fields(value, {"denominator"} | set(ROW_FLAGS), "SOURCE_GROUP_SUMMARY_FIELDS")
        require(all(is_count(v) for v in value.values()), "SOURCE_GROUP_SUMMARY_TYPES")
    fields(data["observer_agreement"], PAIRS, "PAIRWISE_SUMMARY_KEYS")
    for value in data["observer_agreement"].values():
        fields(value, {"comparable_count", "agreement_count", "disagreement_count", "unknown_count"}, "PAIRWISE_SUMMARY_FIELDS")
        require(all(is_count(v) for v in value.values()), "PAIRWISE_SUMMARY_TYPES")
    fields(data["gates"], {"observation_collection", "machine_pronunciation_gate", "naturalness_gate",
        "commercial_derivative_clearance", "scale_up_allowed", "scale_up_blockers"}, "GATE_FIELDS")
    gates = data["gates"]
    require(gates["observation_collection"] in {"COMPLETE", "INCOMPLETE_OR_UNKNOWN"} and
            gates["machine_pronunciation_gate"] in {"PASS", "NOT_PASSED"} and
            gates["naturalness_gate"] == "REQUIRES_BLIND_HUMAN_LISTENING" and
            gates["commercial_derivative_clearance"] == "NOT_ASSERTED_LEGAL_REVIEW_REQUIRED" and
            gates["scale_up_allowed"] is False and type(gates["scale_up_blockers"]) is list and
            all(type(v) is str and v in {"FOUR_OBSERVER_COMPLETENESS", "THREE_ASR_EXACT_AGREEMENT",
                "INDEPENDENT_PHONEME_SUPPORT", "BLIND_HUMAN_NATURALNESS_REVIEW", "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"}
                for v in gates["scale_up_blockers"]), "GATE_FIXED_VALUES")
    return True


def read_g0(path, review):
    source, raw = load_json(path)
    review.report["inputs"].update(source_integrity_sha256=digest(raw), source_integrity_bytes=len(raw))
    require(type(source) is dict and source.get("schema") == "voxcpm-v7-source-integrity-v1" and
            source.get("status") == "SOURCE_INTEGRITY_PASS" and source.get("source_run_id") == SOURCE_IDENTITY["run_id"] and
            source.get("source_commit") == SOURCE_IDENTITY["commit"], "G0_FROZEN_IDENTITY_OR_STATUS")
    require(source.get("complete_inputs") == 12 and source.get("unique_pcm_sha256") == 12 and
            source.get("unique_wav_sha256") == 12 and source.get("all_waveforms_nonempty") is True and
            source.get("audio_modified") is False and source.get("labels_parsed") is False and
            type(source.get("new_model_forward_calls")) is int and source["new_model_forward_calls"] == 0 and
            is_hash(source.get("blind_source_sha256")), "G0_INTEGRITY_FLAGS")
    require(type(source.get("artifact_integrity")) is dict, "G0_ARTIFACT_MAP")
    for kind, pin in SOURCE_ARTIFACTS.items():
        artifact = source["artifact_integrity"].get(kind, {})
        require(type(artifact) is dict and equal({k: artifact.get(k) for k in pin}, pin) and
                artifact.get("all_member_hashes_match") is True and is_hash(artifact.get("files_manifest_sha256")),
                "G0_ARTIFACT_IDENTITY_OR_HASH_FAILURE")
    rows = source.get("rows")
    require(type(rows) is list and len(rows) == 12, "G0_TWELVE_ROWS")
    ids, wav_hashes, pcm_hashes = set(), set(), set()
    for row in rows:
        require(type(row) is dict and type(row.get("id")) is str and CLIP_ID.fullmatch(row["id"]) and
                is_hash(row.get("wav_sha256")) and is_hash(row.get("pcm_sha256")), "G0_ROW_IDENTIFIERS")
        require(row["id"] not in ids and row["wav_sha256"] not in wav_hashes and row["pcm_sha256"] not in pcm_hashes,
                "G0_DUPLICATED_AUDIO")
        ids.add(row["id"]); wav_hashes.add(row["wav_sha256"]); pcm_hashes.add(row["pcm_sha256"])
        require(row.get("status") == "VALID" and row.get("full_blind_bytes_equal") is True and
                row.get("wav_data_equals_pcm") is True and type(row.get("samples")) is int and 0 < row["samples"] < 480000 and
                type(row.get("pcm_bytes")) is int and row["pcm_bytes"] == 2 * row["samples"] and
                type(row.get("wav_bytes")) is int and row["wav_bytes"] > row["pcm_bytes"] and
                row.get("sample_rate_hz") == 16000 and row.get("channels") == 1 and row.get("sample_width_bits") == 16,
                "G0_AUDIO_FORMAT_OR_IDENTITY")
        require(type(row.get("duration_seconds")) in (int, float) and math.isfinite(row["duration_seconds"]) and
                abs(row["duration_seconds"] - row["samples"] / 16000) < 1e-9, "G0_DURATION_SAMPLE_MISMATCH")
    require(source.get("total_samples") == sum(r["samples"] for r in rows), "G0_TOTAL_SAMPLES_MISMATCH")
    return source


def identities(data, source, expected_run, expected_commit, review):
    review.report["recovery_run"] = dict(data["recovery_run"])
    review.finish("frozen_source_identity")
    section = "recovery_identity_external_binding"
    supplied = expected_run is not None and expected_commit is not None
    if not supplied:
        review.report["recovery_identity_external_binding"] = "NOT_CHECKED"
        review.issue(section, "INDEPENDENT_RECOVERY_IDENTITY_NOT_SUPPLIED", unknown=True)
    elif not (RUN_ID.fullmatch(expected_run) and COMMIT.fullmatch(expected_commit)):
        review.report["recovery_identity_external_binding"] = "FAIL"
        review.issue(section, "EXPECTED_RECOVERY_IDENTITY_FORMAT")
    elif data["recovery_run"]["run_id"] != expected_run or data["recovery_run"]["commit"] != expected_commit:
        review.report["recovery_identity_external_binding"] = "FAIL"
        review.issue(section, "RECOVERY_IDENTITY_EXTERNAL_MISMATCH")
    else:
        review.report["recovery_identity_external_binding"] = "PASS"
        review.finish(section)
    evidence = data["source_evidence"]
    if source is not None:
        review.test(evidence["blind_manifest_sha256"] == source["blind_source_sha256"],
                    "audio_row_join", "G0_BLIND_MANIFEST_COMMITMENT_MISMATCH", unknown=evidence["blind_manifest_sha256"] is None)
    ready = (evidence["source_status"] == evidence["blind_source_status"] == "PASS" and
        evidence["source_row_count"] == 12 and evidence["evaluation_report_present"] is True and
        evidence["evaluation_consistency"] == "PASS" and evidence["counters_recomputed_from_raw_receipts"] is True and
        evidence["blind_seal_verified"] is True and is_hash(evidence["blind_seal_sha256"]) and
        is_hash(evidence["source_manifest_sha256"]) and is_hash(evidence["blind_manifest_sha256"]))
    review.test(ready, "audio_row_join", "SEALED_RUNNER_EVIDENCE_INCOMPLETE", unknown=True)
    return ready


def review_row(row, provider, terminal, review):
    obs = row["observers"][provider]
    phase = obs["stage_receipt_sha256"]
    present = {key: phase[key] is not None for key in STAGES}
    row_id = row["id"]
    def check(condition, code, unknown=False):
        return review.test(condition, "stage_commitments", code, provider, row_id, unknown)
    check(not present["FORWARD_STARTED"] or present["STARTED"], "FORWARD_BEFORE_STARTED_COMMITMENT")
    check(not present["FORWARD_RETURNED"] or present["FORWARD_STARTED"], "RETURN_BEFORE_FORWARD_COMMITMENT")
    check(not present["CAPTURE"] or present["FORWARD_RETURNED"], "CAPTURE_BEFORE_RETURN_COMMITMENT")
    if obs["input_started"] is not None:
        check(obs["input_started"] == present["STARTED"], "INPUT_STARTED_FLAG_MISMATCH")
    else:
        check(False, "INPUT_STARTED_FLAG_UNKNOWN", unknown=True)
    lower = int(present["STARTED"] and present["FORWARD_STARTED"])
    if obs["forward_attempts_lower_bound"] is not None:
        check(obs["forward_attempts_lower_bound"] == lower, "ROW_FORWARD_LOWER_BOUND_MISMATCH")
    else:
        check(False, "ROW_FORWARD_LOWER_BOUND_UNKNOWN", unknown=True)
    attempt = obs["forward_attempts"]
    if attempt is not None:
        check(attempt == lower, "ROW_EXACT_FORWARD_COUNT_MISMATCH")
        check(terminal, "EXACT_FORWARD_COUNT_WITHOUT_TERMINAL_RECEIPT")
    else:
        review.issue("forward_count_recalculation", "ROW_EXACT_FORWARD_COUNT_UNKNOWN", provider, row_id, unknown=True)
    native = obs["native_return_observed"]
    if present["FORWARD_RETURNED"]:
        check(native is True, "RETURN_COMMITMENT_WITHOUT_RETURN_FLAG", unknown=native is None)
    if native is True:
        check(lower == 1, "RETURN_FLAG_WITHOUT_FORWARD")
        check(present["FORWARD_RETURNED"], "NATIVE_RETURN_ONLY_IN_PRIVATE_FAILURE_RECEIPT", unknown=True)
    if native is None:
        review.issue("forward_count_recalculation", "ROW_NATIVE_RETURN_UNKNOWN", provider, row_id, unknown=True)
    capture_bound = bool(all(present.values()) and obs["capture_sha256"] is not None and
                         phase["CAPTURE"] == obs["capture_sha256"])
    if obs["capture_sha256"] is not None:
        check(capture_bound, "CAPTURE_COMMITMENT_BINDING_MISMATCH")
    if obs["status"] == "success":
        check(attempt == 1 and native is True and capture_bound, "SUCCESS_WITHOUT_FOUR_STAGE_NATIVE_EVIDENCE")
    else:
        check(obs["capture_sha256"] is None, "NONSUCCESS_HAS_SUCCESS_CAPTURE")
        if present["CAPTURE"]:
            check(False, "UNVERIFIED_CAPTURE_COMMITMENT", unknown=True)
    if obs["status"] == "not_started":
        check(terminal and attempt == 0 and native is False and not any(present.values()), "NOT_STARTED_HAS_EXECUTION_EVIDENCE")
    matches = ("exact_ipa_support", "other_candidate_support") if provider == "phoneme" else ("exact_text_match", "other_candidate_match")
    check(all(type(obs[k]) is bool for k in matches) if obs["status"] == "success" else all(obs[k] is None for k in matches),
          "MATCH_RESULT_WITHOUT_SUCCESS_OR_MISSING_MATCH")
    check(not all(obs[k] is True for k in matches), "BOTH_CANDIDATES_MATCHED_EXACTLY")
    return {"status": obs["status"], "actual_forward_attempts": attempt,
        "attempts_lower_bound": lower, "attempts_upper_bound": attempt if attempt is not None else 1,
        "native_return_observed": native,
        "native_forward_returns": int(native) if terminal and type(native) is bool else None,
        "native_returns_lower_bound": int(native is True or present["FORWARD_RETURNED"]),
        "native_returns_upper_bound": int(native) if terminal and type(native) is bool else (attempt if attempt is not None else 1),
        "capture_receipt_present": present["CAPTURE"], "capture_binding_verified": capture_bound,
        "capture_sha256": obs["capture_sha256"], "stage_receipt_sha256": dict(phase),
        "exact_candidate_support": obs[matches[0]], "other_candidate_support": obs[matches[1]]}


def review_rows_and_counts(data, source, review):
    rows = data["rows"]
    if len(rows) != 12:
        review.issue("audio_row_join", "TWELVE_PUBLIC_ROWS_UNAVAILABLE", unknown=True)
    source_map = {} if source is None else {r["id"]: r for r in source["rows"]}
    stage_commitments_seen = set()
    if source is None:
        review.issue("audio_row_join", "G0_JOIN_UNAVAILABLE", unknown=True)
    ids = [row["id"] for row in rows]
    review.test(len(ids) == len(set(ids)), "audio_row_join", "DUPLICATED_PUBLIC_ROW_ID")
    if rows and source is not None:
        review.test(set(ids) == set(source_map), "audio_row_join", "G0_PUBLIC_ROW_ID_SET_MISMATCH")
        for field in ("wav_sha256", "pcm_sha256"):
            review.test(len({row[field] for row in rows}) == 12, "audio_row_join", "DUPLICATED_PUBLIC_AUDIO_HASH")
    for row in rows:
        g0 = source_map.get(row["id"])
        joined = bool(g0 is not None and all(row[key] == g0[key] for key in ("wav_sha256", "pcm_sha256")))
        review.test(joined, "audio_row_join", "G0_AUDIO_HASH_JOIN_MISMATCH", row_id=row["id"], unknown=source is None)
        if joined:
            review.test(row["source_audio_quality_pass"] is True, "audio_row_join", "G0_VALID_AUDIO_FLAG_MISMATCH", row_id=row["id"])
        measured = {"id": row["id"], "candidate": row["candidate"], "source_group_sha256": row["source_group_sha256"],
            "wav_sha256": row["wav_sha256"], "pcm_sha256": row["pcm_sha256"], "g0_audio_join_verified": joined,
            "source_audio_quality_pass": row["source_audio_quality_pass"], "observers": {}}
        for provider in PROVIDERS:
            measured["observers"][provider] = review_row(row, provider,
                data["observer_summaries"][provider]["terminal_receipt_present"], review)
            for value in row["observers"][provider]["stage_receipt_sha256"].values():
                if value is not None:
                    review.test(value not in stage_commitments_seen, "stage_commitments",
                                "STAGE_HASH_REUSED_ACROSS_PHASES_OR_INPUTS", provider, row["id"])
                    stage_commitments_seen.add(value)
        review.report["rows"].append(measured)
    review.finish("audio_row_join")
    review.finish("stage_commitments")
    for provider in PROVIDERS:
        summary = data["observer_summaries"][provider]
        terminal = summary["terminal_receipt_present"]
        values = [row["observers"][provider] for row in review.report["rows"]]
        complete_rows = len(values) == 12
        actual = exact_sum([v["actual_forward_attempts"] for v in values]) if complete_rows else None
        lower = sum(v["attempts_lower_bound"] for v in values) if complete_rows else None
        upper = sum(v["attempts_upper_bound"] for v in values) if complete_rows else None
        returns = exact_sum([v["native_forward_returns"] for v in values]) if complete_rows else None
        returns_lower = sum(v["native_returns_lower_bound"] for v in values) if complete_rows else None
        returns_upper = sum(v["native_returns_upper_bound"] for v in values) if complete_rows else None
        counts = {"completed_count": sum(v["status"] == "success" and v["capture_binding_verified"] for v in values),
            "failed_count": sum(v["status"] == "failed" for v in values),
            "not_started_count": sum(v["status"] == "not_started" for v in values),
            "unknown_count": 12 - sum(v["status"] in {"success", "failed", "not_started"} for v in values)}
        measured = {"denominator": 12, "terminal_receipt_present": terminal,
            "actual_forward_attempts": actual, "attempts_lower_bound": lower, "attempts_upper_bound": upper,
            "native_forward_returns": returns, "native_returns_lower_bound": returns_lower,
            "native_returns_upper_bound": returns_upper,
            "capture_receipts_with_stage_commitment": sum(v["capture_receipt_present"] for v in values) if complete_rows else None,
            **counts, "model_identity_verified_by_runner": summary["model_identity_verified"],
            "python_version": summary["python_version"], "model_lock_sha256": summary["model_lock_sha256"],
            "resolved_distributions_sha256": summary["resolved_distributions_sha256"],
            "requirements_sha256": summary["requirements_sha256"],
            "verified_asset_files_sha256": summary["verified_asset_files_sha256"],
            "initialization_failure_class": summary["initialization_failure_class"],
            "private_diagnostic_sha256": summary["private_diagnostic_sha256"],
            "environment": summary["environment"]}
        review.report["providers"][provider] = measured
        for key, value in {"actual_forward_attempts": actual, "native_forward_returns": returns}.items():
            if complete_rows:
                review.test(summary[key] == value, "forward_count_recalculation", "SUMMARY_EXACT_COUNTER_MISMATCH", provider)
            else:
                review.issue("forward_count_recalculation", "SUMMARY_EXACT_COUNTERS_NOT_RECONSTRUCTIBLE", provider, unknown=True)
        for key, value in {"attempts_lower_bound": lower, "attempts_upper_bound": upper,
                           "native_returns_lower_bound": returns_lower}.items():
            if value is None or summary[key] is None:
                review.issue("forward_count_recalculation", "SUMMARY_BOUND_NOT_PUBLICLY_RECONSTRUCTIBLE", provider, unknown=True)
            else:
                review.test(summary[key] == value, "forward_count_recalculation", "SUMMARY_BOUND_MISMATCH", provider)
        if complete_rows:
            captures = measured["capture_receipts_with_stage_commitment"]
            if summary["capture_receipts_lower_bound"] is None:
                review.issue("forward_count_recalculation", "CAPTURE_LOWER_BOUND_UNKNOWN", provider, unknown=True)
            else:
                review.test(summary["capture_receipts_lower_bound"] == captures, "forward_count_recalculation", "CAPTURE_LOWER_BOUND_MISMATCH", provider)
            for key, value in counts.items():
                if summary[key] is None:
                    review.issue("forward_count_recalculation", "SUMMARY_STATUS_COUNT_UNKNOWN", provider, unknown=True)
                else:
                    review.test(summary[key] == value, "forward_count_recalculation", "SUMMARY_STATUS_COUNT_MISMATCH", provider)
        else:
            review.issue("forward_count_recalculation", "OBSERVER_ROWS_MISSING_COUNTS_UNKNOWN", provider, unknown=True)
            for key in ("completed_count", "failed_count", "not_started_count"):
                measured[key] = None
        if actual is None or returns is None:
            review.issue("forward_count_recalculation", "EXACT_MODEL_COUNTERS_UNKNOWN", provider, unknown=True)
        if terminal:
            review.test(is_hash(summary["result_sha256"]) and is_hash(summary["files_manifest_sha256"]),
                        "stage_commitments", "TERMINAL_FILE_HASH_COMMITMENTS_MISSING", provider)
            if counts["unknown_count"]:
                review.issue("forward_count_recalculation", "TERMINAL_ROWS_REMAIN_UNKNOWN", provider, unknown=True)
        else:
            review.test(summary["actual_forward_attempts"] is None and summary["native_forward_returns"] is None,
                        "forward_count_recalculation", "NONTERMINAL_CLAIMS_EXACT_ZERO_OR_COUNT", provider)
        runtime_ready = (summary["model_identity_verified"] is True and summary["python_version"] == "3.12.16" and
            all(is_hash(summary[k]) for k in ("model_lock_sha256", "resolved_distributions_sha256", "requirements_sha256", "verified_asset_files_sha256")))
        review.test(runtime_ready, "model_runtime_pins", "INITIALIZED_MODEL_AND_RUNTIME_COMMITMENTS_INCOMPLETE", provider, unknown=True)
        review.test(summary["observer_code_sha256"] == data["observer_code_sha256"], "model_runtime_pins", "OBSERVER_CODE_HASH_MISMATCH", provider)
        if summary["initialization_failure_class"] is not None:
            review.test(is_hash(summary["private_diagnostic_sha256"]) and is_hash(summary["result_sha256"]),
                        "model_runtime_pins", "INITIALIZATION_DIAGNOSTIC_HASH_MISSING", provider)
        else:
            review.test(summary["private_diagnostic_sha256"] is None, "model_runtime_pins", "UNCLASSIFIED_DIAGNOSTIC_HASH", provider)
        env = summary["environment"]
        if env["source_binding_verified"]:
            review.test(is_hash(env["receipt_sha256"]), "stage_commitments", "ENVIRONMENT_RECEIPT_HASH_MISSING", provider)
        else:
            review.test(env["stage"] == env["status"] == env["failure_code"] == "UNKNOWN" and
                        all(v is None for v in env["resources"].values()), "stage_commitments", "UNBOUND_ENVIRONMENT_DIAGNOSTIC", provider)
    review.finish("model_runtime_pins")
    review.finish("forward_count_recalculation")
    totals = review.report["totals"]
    for key in totals:
        if key != "denominator":
            totals[key] = exact_sum([review.report["providers"][p][key] for p in PROVIDERS])
    review.test(totals["attempts_upper_bound"] is None or totals["attempts_upper_bound"] <= 48,
                "forward_count_recalculation", "TOTAL_FORWARD_LIMIT_EXCEEDED")
    if totals["actual_forward_attempts"] is None or totals["native_forward_returns"] is None:
        review.report["execution_status"] = "UNKNOWN"
    elif (totals["actual_forward_attempts"] == totals["native_forward_returns"] == totals["completed_count"] == 48
          and totals["unknown_count"] == totals["failed_count"] == totals["not_started_count"] == 0):
        review.report["execution_status"] = "COMPLETE"
    else:
        review.report["execution_status"] = "INCOMPLETE"


def recompute_groupings(data, ready, review):
    rows = data["rows"]
    section = "candidate_group_pairwise_recalculation"
    row_flags = {}
    for row in rows:
        observed = row["observers"]
        flags = {"four_observers_complete": all(observed[p]["status"] == "success" for p in PROVIDERS),
            "three_asr_exact_agreement": all(observed[p]["status"] == "success" and observed[p]["exact_text_match"] is True for p in PROVIDERS[:3]),
            "independent_phoneme_support": observed["phoneme"]["status"] == "success" and observed["phoneme"]["exact_ipa_support"] is True,
            "source_audio_quality_pass": row["source_audio_quality_pass"]}
        row_flags[row["id"]] = flags
        review.test(all(row[k] is v for k, v in flags.items()), section, "DERIVED_ROW_BOOLEAN_MISMATCH", row_id=row["id"])
        for pair, (left, right) in PAIRS.items():
            value = row["asr_pairwise_agreement"][pair]
            comparable = all(observed[p]["status"] == "success" for p in (left, right))
            review.test(type(value) is bool if comparable else value is None, section, "PAIRWISE_COMPARABILITY_MISMATCH", row_id=row["id"])
            if comparable:
                for key in ("exact_text_match", "other_candidate_match"):
                    a, b = observed[left][key], observed[right][key]
                    if a is True or b is True:
                        review.test(value is (a is b), section, "PAIRWISE_CONTRADICTS_EXACT_MATCH_FLAGS", row_id=row["id"])
        pairs = row["asr_pairwise_agreement"].values()
        if all(type(value) is bool for value in pairs):
            review.test(sum(value is True for value in pairs) != 2, section, "PAIRWISE_EQUALITY_NOT_TRANSITIVE", row_id=row["id"])
    def grouped(selected, candidate=False):
        result = {"denominator": len(selected)}
        for key in ROW_FLAGS:
            output_key = "all_four_observers_complete" if candidate and key == "four_observers_complete" else key
            result[output_key] = sum(row_flags[row["id"]][key] is True for row in selected)
        return result
    candidates = {c: grouped([row for row in rows if row["candidate"] == c], True) for c in CANDIDATES} if rows else {}
    if rows:
        review.test(all(v["denominator"] == 6 for v in candidates.values()), section, "CANDIDATE_NOT_SIX_ROWS_EACH")
    groups = {g: grouped([row for row in rows if row["source_group_sha256"] == g])
              for g in sorted({row["source_group_sha256"] for row in rows})}
    pairwise = {}
    for key in PAIRS:
        values = [row["asr_pairwise_agreement"][key] for row in rows]
        pairwise[key] = {"comparable_count": sum(type(v) is bool for v in values),
            "agreement_count": sum(v is True for v in values), "disagreement_count": sum(v is False for v in values),
            "unknown_count": 12 - sum(type(v) is bool for v in values)}
    for field, measured in (("candidate_summary", candidates), ("source_group_summary", groups), ("observer_agreement", pairwise)):
        review.test(equal(data[field], measured), section, "GROUP_OR_PAIRWISE_SUMMARY_MISMATCH")
        review.report[field + "_recomputed"] = measured
    review.finish(section)
    all_complete = (len(rows) == 12 and ready and review.report["execution_status"] == "COMPLETE" and
                    all(row_flags[row["id"]]["four_observers_complete"] for row in rows) and
                    all(data["observer_summaries"][p]["terminal_receipt_present"] for p in PROVIDERS))
    all_asr = len(rows) == 12 and all(row_flags[row["id"]]["three_asr_exact_agreement"] for row in rows)
    all_phone = len(rows) == 12 and all(row_flags[row["id"]]["independent_phoneme_support"] for row in rows)
    blockers = []
    if not all_complete: blockers.append("FOUR_OBSERVER_COMPLETENESS")
    if not all_asr: blockers.append("THREE_ASR_EXACT_AGREEMENT")
    if not all_phone: blockers.append("INDEPENDENT_PHONEME_SUPPORT")
    blockers += ["BLIND_HUMAN_NATURALNESS_REVIEW", "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"]
    gates = {"observation_collection": "COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN",
        "machine_pronunciation_gate": "PASS" if all_complete and all_asr and all_phone else "NOT_PASSED",
        "naturalness_gate": "REQUIRES_BLIND_HUMAN_LISTENING",
        "commercial_derivative_clearance": "NOT_ASSERTED_LEGAL_REVIEW_REQUIRED",
        "scale_up_allowed": False, "scale_up_blockers": blockers}
    review.report["gates_recomputed"] = gates
    review.test(equal(data["gates"], gates), "gate_recalculation", "GATE_RECALCULATION_MISMATCH")
    review.test(data["status"] == ("FOUR_OBSERVER_COLLECTION_COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN"),
                "gate_recalculation", "TOP_LEVEL_COMPLETENESS_MISMATCH")
    review.finish("gate_recalculation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-directory", type=Path, required=True)
    parser.add_argument("--source-integrity", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--expected-recovery-run")
    parser.add_argument("--expected-recovery-commit")
    args = parser.parse_args()
    # Do not overwrite or add a file to either evidence input location.
    output = args.output_json.absolute()
    public = args.public_directory.absolute()
    source_path = args.source_integrity.absolute()
    if (output == source_path or output == Path(__file__).absolute() or output == public or public in output.parents
            or output.exists() or any(p.is_symlink() for p in (output, *output.parents)) or not output.parent.is_dir()):
        print('{"status":"OUTPUT_PATH_REJECTED"}')
        return 2
    review = Review()
    data = review.run_section("artifact_file_closure", read_public, public, review)
    source = review.run_section("g0_source_integrity", read_g0, source_path, review)
    if data is not None:
        valid = review.run_section("public_fixed_schema", validate_public_shape, data)
        if valid:
            review.finish("public_privacy_allowlist")
            ready = identities(data, source, args.expected_recovery_run, args.expected_recovery_commit, review)
            review.run_section("forward_count_recalculation", review_rows_and_counts, data, source, review)
            review.run_section("candidate_group_pairwise_recalculation", recompute_groupings, data, ready, review)
    report = review.finalize()
    report["reader_sha256"] = digest(Path(__file__).read_bytes())
    raw = (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode()
    try:
        with output.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except OSError:
        print('{"status":"OUTPUT_WRITE_FAILED"}')
        return 2
    print(json.dumps({"verification_status": report["verification_status"],
        "execution_status": report["execution_status"], "issues": len(report["issues"]),
        "report_sha256": digest(raw), "new_model_calls": 0}, sort_keys=True))
    return 0 if report["verification_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
