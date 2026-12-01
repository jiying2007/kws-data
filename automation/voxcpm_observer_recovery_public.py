"""Build a strict public projection from sealed, independently re-read receipts.

Raw ASR transcripts, target text, IPA strings, phone tokens, raw receipts and exception
diagnostics stay on the ephemeral runner. Only two fixed-schema JSON files are uploaded, including per-input safe evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automation"))
import english_voxcpm_v7_observe as observe

PLAN_PATH = ROOT / ".github/triggers/voxcpm-v7-observer-recovery-plan.json"
EVALUATION_SCHEMA = "english-voxcpm-v7-pilot-evaluation-v1"
PUBLIC_SCHEMA = "english-voxcpm-v7-public-aggregate-v2"
INDEX_SCHEMA = "english-voxcpm-v7-public-artifact-index-v2"
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
CANDIDATES = ("MERO", "VOSEN")
COUNT_FIELDS = (
    "actual_forward_attempts", "attempts_lower_bound", "attempts_upper_bound",
    "native_forward_returns", "completed_count", "failed_count",
    "not_started_count", "unknown_count",
)
CANDIDATE_FIELDS = (
    "denominator", "all_four_observers_complete", "three_asr_exact_agreement",
    "independent_phoneme_support", "source_audio_quality_pass",
)
SAFE_OBSERVER_STATUSES = {"success", "failed", "not_started", "unknown", "missing"}
SAFE_RUN_STATUSES = {
    "COMPLETE", "INCOMPLETE", "INCOMPLETE_UNKNOWN_COUNTERS",
    "INCOMPLETE_OR_UNKNOWN", "FOUR_OBSERVER_COLLECTION_COMPLETE",
    "INCOMPLETE_SOURCE", "INCOMPLETE_BLIND_SOURCE", "INCOMPLETE_BLIND_SEAL", "READBACK_FAILED",
}
SAFE_BLOCKERS = {
    "FOUR_OBSERVER_COMPLETENESS", "THREE_ASR_EXACT_AGREEMENT",
    "INDEPENDENT_PHONEME_SUPPORT", "BLIND_HUMAN_NATURALNESS_REVIEW",
    "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW",
}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
RUN_ID_RE = re.compile(r"^[1-9][0-9]*$")
CLIP_ID_RE = re.compile(r"^clip-[0-9a-f]{20}$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
SOURCE_RUN = {"repository": "jiying2007/kws-data", "commit": "665db462623ef877dd62e98ae2f96734d4fb6c08",
              "run_id": "46224271719", "run_attempt": "1", "event": "push"}
ENVIRONMENT_STAGES = {"resource_preflight", "dependency_install", "dependency_validation", "observer_execution"}
ENVIRONMENT_STATUSES = {"UNKNOWN", "PROCESS_RETURNED", "PROCESS_FAILED", "TIMEOUT", "DEPENDENCY_FAILED", "ENVIRONMENT_BLOCKED"}
ENVIRONMENT_FAILURES = {"INSUFFICIENT_DISK", "INSUFFICIENT_MEMORY", "DEPENDENCY_INSTALL_TIMEOUT",
                        "DEPENDENCY_INSTALL_FAILED", "DEPENDENCY_VALIDATION_FAILED", "OBSERVER_TIMEOUT",
                        "OBSERVER_PROCESS_FAILED", "UNKNOWN"}
INITIALIZATION_FAILURE_CLASSES = {"PackageNotFoundError", "ModuleNotFoundError", "ImportError", "ValueError",
                                  "OSError", "RuntimeError", "TimeoutError", "HTTPError", "UNKNOWN"}
RESOURCE_FIELDS = ("cpu_count", "disk_free_bytes", "memory_total_bytes", "memory_available_bytes")


def need(value: Any, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_sha(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return sha(observe.regular(path))
    except (OSError, ValueError):
        return None


def load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        value = json.loads(observe.regular(path))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return value if type(value) is dict else None


def current_identity() -> dict[str, str]:
    identity = {
        "repository": os.environ.get("GITHUB_REPOSITORY", ""),
        "commit": os.environ.get("GITHUB_SHA", ""),
        "run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", ""),
        "event": os.environ.get("GITHUB_EVENT_NAME", ""),
    }
    need(identity["repository"] == "jiying2007/kws-data", "FIXED_PUBLIC_REPOSITORY")
    need(COMMIT_RE.fullmatch(identity["commit"]) is not None, "FIXED_RECOVERY_COMMIT")
    need(RUN_ID_RE.fullmatch(identity["run_id"]) is not None, "FIXED_RECOVERY_RUN_ID")
    need(identity["run_attempt"] == "1" and identity["event"] == "push"
         and os.environ.get("GITHUB_REF") == "refs/heads/main", "FIRST_PUBLIC_MAIN_PUSH_ONLY")
    return identity


def _bounded_count(value: Any, maximum: int = 12) -> int | None:
    return value if type(value) is int and 0 <= value <= maximum else None


def _safe_hash(value: Any) -> str | None:
    return value if type(value) is str and SHA_RE.fullmatch(value) else None


def _artifact_identity(value: dict[str, Any]) -> dict[str, Any]:
    need(type(value.get("id")) is int and value["id"] > 0, "SOURCE_ARTIFACT_ID")
    need(type(value.get("bytes")) is int and value["bytes"] > 0, "SOURCE_ARTIFACT_BYTES")
    need(type(value.get("name")) is str and SAFE_ID_RE.fullmatch(value["name"]) is not None,
         "SOURCE_ARTIFACT_NAME")
    digest = _safe_hash(value.get("sha256"))
    need(digest is not None, "SOURCE_ARTIFACT_SHA256")
    return {"id": value["id"], "name": value["name"], "bytes": value["bytes"], "sha256": digest}


def _model_identity(provider: str) -> tuple[dict[str, Any], dict[str, str]]:
    if provider in observe.TEXT_MODELS:
        identity = observe.TEXT_MODELS[provider]
        runtime = observe.TEXT_RUNTIME[provider]
    else:
        native = observe.native_module()
        identity = native.OBSERVERS[provider]
        runtime = native.RUNTIME_VERSIONS
    model = {
        "recognizer_id": identity["recognizer_id"],
        "model_family": identity["model_family"],
        "model_id": identity["model_id"],
        "model_revision": identity["model_revision"],
        "model_sha256": identity["model_sha256"],
    }
    need(all(type(v) is str and v for v in model.values()), "FIXED_MODEL_IDENTITY")
    need(all(type(k) is str and type(v) is str for k, v in runtime.items()), "FIXED_RUNTIME_IDENTITY")
    model["decode_config"] = identity["decode_config"]
    return model, dict(sorted(runtime.items()))


def _environment_public_summary(provider, observer_root):
    path = None if observer_root is None else observer_root / "UNOBSERVED.json"
    receipt = load_json(path) or {}
    bound = receipt.get("stage") == provider and receipt.get("run") == SOURCE_RUN
    resources = receipt.get("resources") if bound and type(receipt.get("resources")) is dict else {}
    stage = receipt.get("environment_stage") if bound else None
    status = receipt.get("environment_status") if bound else None
    failure = receipt.get("failure_code") if bound else None
    return {"receipt_sha256": file_sha(path), "source_binding_verified": bound,
            "stage": stage if type(stage) is str and stage in ENVIRONMENT_STAGES else "UNKNOWN",
            "status": status if type(status) is str and status in ENVIRONMENT_STATUSES else "UNKNOWN",
            "failure_code": failure if type(failure) is str and failure in ENVIRONMENT_FAILURES else "UNKNOWN",
            "resources": {key: resources.get(key) if type(resources.get(key)) is int
                           and 0 <= resources[key] < 2**60 else None for key in RESOURCE_FIELDS}}


def _initialization_diagnostic(provider, observer_root, blind_source_root):
    result = load_json(None if observer_root is None else observer_root / "RESULT.json") or {}
    blind_sha = file_sha(None if blind_source_root is None else Path(blind_source_root) / "BLIND_SOURCE.json")
    bound = (blind_sha is not None and result.get("schema") == observe.SCHEMA
             and result.get("provider") == provider and result.get("run") == SOURCE_RUN
             and result.get("source_sha256") == blind_sha)
    error = result.get("initialization_error") if bound else None
    if type(error) is not str or not error:
        return {"initialization_failure_class": None, "private_diagnostic_sha256": None}
    failure_class = error.split(":", 1)[0]
    return {"initialization_failure_class": failure_class if failure_class in INITIALIZATION_FAILURE_CLASSES else "UNKNOWN",
            "private_diagnostic_sha256": sha(error.encode())}


def _observer_public_summary(provider: str, summary: Any, root: Path | None,
                             blind_source_root: Path | None = None) -> dict[str, Any]:
    summary = summary if type(summary) is dict else {}
    model, runtime = _model_identity(provider)
    observer_root = None if root is None else root / provider
    lock = load_json(None if observer_root is None else observer_root / "MODEL_LOCK.json") or {}
    python_version = lock.get("python_version")
    python_version = python_version if type(python_version) is str and re.fullmatch(r"3\.12\.[0-9]+", python_version) else None
    return {
        "provider": provider,
        "model": model,
        "runtime_versions": runtime,
        "python_version": python_version,
        "model_identity_verified": bool(lock) and summary.get("model_identity_verified") is True,
        "resolved_distributions_sha256": _safe_hash(lock.get("resolved_distributions_sha256")),
        "requirements_sha256": _safe_hash(lock.get("requirements_sha256")),
        "verified_asset_files_sha256": _safe_hash(lock.get("verified_asset_files_sha256")),
        "call_accounting": dict(observe.CALL_ACCOUNTING),
        "environment": _environment_public_summary(provider, observer_root),
        **_initialization_diagnostic(provider, observer_root, blind_source_root),
        "observer_code_sha256": file_sha(Path(observe.__file__)),
        "model_lock_sha256": file_sha(None if observer_root is None else observer_root / "MODEL_LOCK.json"),
        "result_sha256": file_sha(None if observer_root is None else observer_root / "RESULT.json"),
        "files_manifest_sha256": file_sha(None if observer_root is None else observer_root / "FILES.json"),
        "denominator": 12,
        "terminal_receipt_present": summary.get("terminal_receipt_present") is True,
        "actual_forward_attempts": _bounded_count(summary.get("actual_forward_attempts")),
        "attempts_lower_bound": _bounded_count(summary.get("attempts_lower_bound")),
        "attempts_upper_bound": _bounded_count(summary.get("attempts_upper_bound")),
        "native_forward_returns": _bounded_count(summary.get("native_forward_returns")),
        "native_returns_lower_bound": _bounded_count(summary.get("native_returns_lower_bound", summary.get("native_forward_returns"))),
        "capture_receipts_lower_bound": _bounded_count(summary.get("capture_receipts_lower_bound", summary.get("completed_count"))),
        "completed_count": _bounded_count(summary.get("completed_count")),
        "failed_count": _bounded_count(summary.get("failed_count")),
        "not_started_count": _bounded_count(summary.get("not_started_count")),
        "unknown_count": _bounded_count(summary.get("unknown_count")),
        "status": summary.get("status") if summary.get("status") in SAFE_RUN_STATUSES
                  else "INCOMPLETE_UNKNOWN_COUNTERS",
    }


def _recompute_candidates(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    need(len(rows) == 12, "EXACT_TWELVE_EVALUATION_ROWS")
    seen: set[str] = set()
    per_candidate: dict[str, dict[str, int]] = {}
    for candidate in CANDIDATES:
        selected = [row for row in rows if row.get("candidate") == candidate]
        need(len(selected) == 6, "EXACT_SIX_ROWS_PER_CANDIDATE")
        for row in selected:
            row_id = row.get("id")
            need(type(row_id) is str and CLIP_ID_RE.fullmatch(row_id) is not None, "SAFE_ROW_ID")
            need(row_id not in seen, "UNIQUE_EVALUATION_ROW_IDS")
            seen.add(row_id)
            need(type(row.get("observers")) is dict, "OBSERVER_ROW_MAP")
            need(row.get("generation_status") in ("success", "failed", "unknown"), "GENERATION_STATUS")
            for provider in PROVIDERS:
                observation = row["observers"].get(provider)
                need(type(observation) is dict, "OBSERVER_ROW_ENTRY")
                need(observation.get("status") in SAFE_OBSERVER_STATUSES, "OBSERVER_ROW_STATUS")
                if provider in ("qwen", "whisper", "parakeet"):
                    need(observation.get("exact_text_match") is None
                         or type(observation.get("exact_text_match")) is bool, "ASR_MATCH_BOOLEAN")
                else:
                    need(observation.get("exact_ipa_support") is None
                         or type(observation.get("exact_ipa_support")) is bool, "PHONEME_SUPPORT_BOOLEAN")
                need(observation.get("capture_sha256") is None
                     or _safe_hash(observation.get("capture_sha256")) is not None, "CAPTURE_HASH_COMMITMENT")
        per_candidate[candidate] = {
            "denominator": 6,
            "all_four_observers_complete": sum(
                all(row["observers"][p].get("status") == "success" for p in PROVIDERS)
                for row in selected
            ),
            "three_asr_exact_agreement": sum(
                all(row["observers"][p].get("status") == "success" and row["observers"][p].get("exact_text_match") is True
                    for p in ("qwen", "whisper", "parakeet"))
                for row in selected
            ),
            "independent_phoneme_support": sum(
                row["observers"]["phoneme"].get("status") == "success" and row["observers"]["phoneme"].get("exact_ipa_support") is True
                for row in selected
            ),
            "source_audio_quality_pass": sum(row.get("generation_status") == "success" for row in selected),
        }
    return per_candidate


def _recompute_from_raw(source_root, blind_source_root, observer_root, source_run):
    if any(root is None for root in (source_root, blind_source_root, observer_root)):
        return None
    import english_voxcpm_v7_evaluate as evaluator
    roots = {provider: Path(observer_root) / provider for provider in PROVIDERS}
    # This path cannot reach a model. It verifies the blind seal, source manifests,
    # complete file closure, model locks, each stage, and recomputes all counters.
    return evaluator.evaluate(source_root, blind_source_root, roots, None, source_run,
                              seal_path=Path(observer_root) / "BLIND_SEAL.json")


def _public_row(row, observer_root=None):
    need(type(row.get("id")) is str and CLIP_ID_RE.fullmatch(row["id"]), "SAFE_PUBLIC_CLIP_ID")
    need(row.get("candidate") in CANDIDATES, "FIXED_PUBLIC_CANDIDATE")
    need(all(_safe_hash(row.get(key)) is not None for key in ("pcm_sha256", "wav_sha256")),
         "PUBLIC_INPUT_HASHES_REQUIRED")
    group = row.get("source_group_id")
    need(type(group) is str and group, "SOURCE_GROUP_FOR_HASH_ONLY")
    observers = {}
    for provider in PROVIDERS:
        original = row["observers"][provider]
        status = original.get("status")
        need(status in SAFE_OBSERVER_STATUSES, "PUBLIC_OBSERVER_STATUS")
        observers[provider] = {
            "status": status,
            "input_started": original.get("input_started") if type(original.get("input_started")) is bool else None,
            "forward_attempts": _bounded_count(original.get("forward_attempts"), 1),
            "forward_attempts_lower_bound": _bounded_count(original.get("forward_attempts_lower_bound"), 1),
            "native_return_observed": original.get("native_return_observed") if type(original.get("native_return_observed")) is bool else None,
            "capture_sha256": _safe_hash(original.get("capture_sha256")),
        }
        keys = ("exact_ipa_support", "other_candidate_support") if provider == "phoneme" else ("exact_text_match", "other_candidate_match")
        for key in keys:
            value = original.get(key)
            observers[provider][key] = value if type(value) is bool else None
        directory = None if observer_root is None else Path(observer_root) / provider / "rows" / row["id"]
        observers[provider]["stage_receipt_sha256"] = {
            stage: file_sha(None if directory is None else directory / (stage + ".json"))
            for stage in ("STARTED", "FORWARD_STARTED", "FORWARD_RETURNED", "CAPTURE")}
        if status == "success":
            need(observers[provider]["forward_attempts"] == 1
                 and observers[provider]["native_return_observed"] is True
                 and observers[provider]["capture_sha256"] is not None, "SUCCESS_REQUIRES_NATIVE_EVIDENCE")
            if observer_root is not None:
                stages = observers[provider]["stage_receipt_sha256"]
                need(all(stages.values()) and stages["CAPTURE"] == observers[provider]["capture_sha256"],
                     "PUBLIC_STAGE_RECEIPTS_UNCHANGED_AFTER_READBACK")
    pairs = {}
    for key in ("qwen_whisper", "qwen_parakeet", "whisper_parakeet"):
        value = row.get("asr_pairwise_agreement", {}).get(key)
        pairs[key] = value if type(value) is bool else None
    return {"id": row["id"], "candidate": row["candidate"],
            "source_group_sha256": sha(group.encode()),
            "wav_sha256": row["wav_sha256"], "pcm_sha256": row["pcm_sha256"],
            "source_audio_quality_pass": row.get("generation_status") == "success",
            "observers": observers, "asr_pairwise_agreement": pairs,
            "four_observers_complete": all(observers[p]["status"] == "success" for p in PROVIDERS),
            "three_asr_exact_agreement": all(observers[p]["exact_text_match"] is True for p in PROVIDERS[:3]),
            "independent_phoneme_support": observers["phoneme"]["exact_ipa_support"] is True}


def _safe_group_summary(rows):
    result = {}
    for group in sorted({row["source_group_sha256"] for row in rows}):
        selected = [row for row in rows if row["source_group_sha256"] == group]
        result[group] = {"denominator": len(selected), **{
            key: sum(row[key] is True for row in selected) for key in (
                "four_observers_complete", "three_asr_exact_agreement",
                "independent_phoneme_support", "source_audio_quality_pass")}}
    return result


def build_aggregate(
    report: dict[str, Any] | None,
    plan: dict[str, Any],
    recovery_identity: dict[str, str],
    source_root: Path | None = None,
    blind_source_root: Path | None = None,
    observer_root: Path | None = None,
) -> dict[str, Any]:
    need(plan.get("schema") == "english-voxcpm-v7-observer-recovery-v1", "FIXED_RECOVERY_PLAN_SCHEMA")
    need(plan.get("repository") == "jiying2007/kws-data" and plan.get("enabled") is True,
         "FIXED_RECOVERY_PLAN")
    source_run = plan.get("source_run")
    need(source_run == {
        "repository": "jiying2007/kws-data", "commit": "665db462623ef877dd62e98ae2f96734d4fb6c08",
        "run_id": "46224271719", "run_attempt": "1", "event": "push",
    }, "FROZEN_ORIGINAL_VOXCPM_RUN")
    need(set(recovery_identity) == {"repository", "commit", "run_id", "run_attempt", "event"}
         and recovery_identity["repository"] == "jiying2007/kws-data"
         and COMMIT_RE.fullmatch(recovery_identity["commit"])
         and RUN_ID_RE.fullmatch(recovery_identity["run_id"])
         and recovery_identity["run_attempt"] == "1" and recovery_identity["event"] == "push",
         "FIXED_RECOVERY_IDENTITY_FIELDS")
    artifacts = {kind: _artifact_identity(plan["source_artifacts"][kind]) for kind in ("full", "blind")}
    need(artifacts == {
        "full": {"id": 15295008777, "name": "voxcpm-v7-source-46224271719", "bytes": 1049302,
                 "sha256": "1e3b5832c357215fe6571809fb90cf34d38b2c8ea21b2f13448689809afc0d17"},
        "blind": {"id": 15294824534, "name": "voxcpm-v7-blind-source-46224271719", "bytes": 642058,
                  "sha256": "5386418d2a15aeff215d89e14bfe462aa70d2e36baf8057f2f7ab8ca68bc5df5"},
    }, "FROZEN_SOURCE_ARTIFACT_IDENTITIES")
    claimed = report if type(report) is dict else None
    try:
        measured = _recompute_from_raw(source_root, blind_source_root, observer_root, source_run)
    except Exception:
        # Exception text is private. Without authenticated receipts, counts remain
        # unknown even when a supplied report claims complete execution.
        measured = None
    report_valid = (
        type(measured) is dict and measured.get("schema") == EVALUATION_SCHEMA
        and measured.get("run") == source_run and measured.get("diagnostic_only") is True
        and measured.get("training_allowed") is False and measured.get("product_promotion_allowed") is False
        and measured.get("calibration_locked_bytes_opened") is False and measured.get("retry_count") == 0)
    report = measured if report_valid else None
    consistency = bool(report is not None and claimed is not None and canonical(report) == canonical(claimed))
    source_status = report.get("source_status") if report else "UNKNOWN"
    blind_status = report.get("blind_source_status") if report else "UNKNOWN"
    source_status = source_status if source_status in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"
    blind_status = blind_status if blind_status in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"
    seal = report.get("blind_seal", {}) if report else {}
    seal_verified = seal.get("status") == "PASS" and _safe_hash(seal.get("sha256")) is not None
    raw_rows = report.get("rows", []) if report else []
    rows = []
    candidates = {}
    if source_status == blind_status == "PASS" and seal_verified:
        try:
            candidates = _recompute_candidates(raw_rows)
            rows = [_public_row(row, observer_root) for row in raw_rows]
            if report.get("candidate_summary") != candidates:
                consistency = False
        except (ValueError, TypeError, KeyError):
            consistency = False
            candidates = {}
            rows = []
    summaries = report.get("observer_summaries", {}) if report else {}
    observers = {provider: _observer_public_summary(provider, summaries.get(provider), observer_root, blind_source_root)
                 for provider in PROVIDERS}
    all_complete = bool(rows) and all(row["four_observers_complete"] for row in rows)
    all_complete = all_complete and all(
        summary["terminal_receipt_present"] is True and summary["actual_forward_attempts"] == 12
        and summary["native_forward_returns"] == 12 and summary["completed_count"] == 12
        for summary in observers.values())
    if rows:
        for provider in PROVIDERS:
            summary = summaries.get(provider, {})
            values = [row["observers"][provider] for row in rows]
            if summary.get("terminal_receipt_present") is True:
                expected = {
                    "actual_forward_attempts": sum(row["forward_attempts"] or 0 for row in values),
                    "native_forward_returns": sum(row["native_return_observed"] is True for row in values),
                    "completed_count": sum(row["status"] == "success" for row in values),
                    "failed_count": sum(row["status"] == "failed" for row in values),
                    "not_started_count": sum(row["status"] == "not_started" for row in values),
                    "unknown_count": sum(row["status"] in ("unknown", "missing") for row in values),
                }
                if any(type(summary.get(key)) is not int or summary[key] != value
                       for key, value in expected.items()):
                    consistency = False
    all_complete = bool(all_complete and consistency and seal_verified)
    all_asr = bool(rows) and all(row["three_asr_exact_agreement"] for row in rows)
    all_phone = bool(rows) and all(row["independent_phoneme_support"] for row in rows)
    blockers = []
    if not all_complete:
        blockers.append("FOUR_OBSERVER_COMPLETENESS")
    if not all_asr:
        blockers.append("THREE_ASR_EXACT_AGREEMENT")
    if not all_phone:
        blockers.append("INDEPENDENT_PHONEME_SUPPORT")
    blockers.extend(("BLIND_HUMAN_NATURALNESS_REVIEW", "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"))
    agreement = {}
    for key in ("qwen_whisper", "qwen_parakeet", "whisper_parakeet"):
        values = [row["asr_pairwise_agreement"][key] for row in rows]
        agreement[key] = {"comparable_count": sum(value is not None for value in values),
                          "agreement_count": sum(value is True for value in values),
                          "disagreement_count": sum(value is False for value in values),
                          "unknown_count": 12 - sum(value is not None for value in values)}
    return {
        "schema": PUBLIC_SCHEMA,
        "status": "FOUR_OBSERVER_COLLECTION_COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN",
        "diagnostic_only": True, "training_allowed": False, "product_promotion_allowed": False,
        "calibration_locked_bytes_opened": False, "retry_count": 0,
        "recovery_run": recovery_identity, "original_source_run": source_run, "source_artifacts": artifacts,
        "source_evidence": {
            "source_status": source_status, "blind_source_status": blind_status,
            "source_manifest_sha256": file_sha(None if source_root is None else source_root / "SOURCE.json"),
            "blind_manifest_sha256": file_sha(None if blind_source_root is None else blind_source_root / "BLIND_SOURCE.json"),
            "blind_seal_sha256": _safe_hash(seal.get("sha256")),
            "blind_seal_verified": seal_verified,
            "source_row_count": _bounded_count(report.get("source", {}).get("successful_rows")) if report and source_status == "PASS" else None,
            "evaluation_report_present": claimed is not None,
            "evaluation_consistency": "PASS" if consistency else "UNKNOWN_OR_FAIL",
            "counters_recomputed_from_raw_receipts": report is not None and seal_verified,
        },
        "observer_summaries": observers, "rows": rows, "candidate_summary": candidates,
        "source_group_summary": _safe_group_summary(rows), "observer_agreement": agreement,
        "gates": {
            "observation_collection": "COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN",
            "machine_pronunciation_gate": "PASS" if all_complete and all_asr and all_phone else "NOT_PASSED",
            "naturalness_gate": "REQUIRES_BLIND_HUMAN_LISTENING",
            "commercial_derivative_clearance": "NOT_ASSERTED_LEGAL_REVIEW_REQUIRED",
            "scale_up_allowed": False, "scale_up_blockers": blockers,
        },
        "source_generator_sha256": file_sha(ROOT / "automation/english_voxcpm_v7_generate.py"),
        "observer_code_sha256": file_sha(ROOT / "automation/english_voxcpm_v7_observe.py"),
        "recovery_runner_sha256": file_sha(ROOT / "automation/voxcpm_observer_recovery.py"),
        "public_projection_code_sha256": file_sha(Path(__file__)),
    }


def write_public_artifacts(
    output: Path,
    report: dict[str, Any] | None,
    plan: dict[str, Any],
    recovery_identity: dict[str, str],
    source_root: Path | None = None,
    blind_source_root: Path | None = None,
    observer_root: Path | None = None,
) -> dict[str, Any]:
    output = Path(output)
    need(not output.exists(), "FRESH_PUBLIC_PROJECTION_DIRECTORY")
    output.mkdir(parents=True)
    aggregate = build_aggregate(report, plan, recovery_identity, source_root, blind_source_root, observer_root)
    aggregate_raw = canonical(aggregate)
    aggregate_path = output / "aggregate-status.json"
    with aggregate_path.open("xb") as stream:
        stream.write(aggregate_raw)
    index = {
        "schema": INDEX_SCHEMA,
        "public_projection_only": True,
        "raw_transcripts_uploaded": False,
        "normalized_transcripts_uploaded": False,
        "ipa_uploaded": False,
        "private_errors_uploaded": False,
        "target_text_uploaded": False,
        "phone_tokens_uploaded": False,
        "raw_observer_receipts_uploaded": False,
        "files": [{"path": "aggregate-status.json", "bytes": len(aggregate_raw), "sha256": sha(aggregate_raw)}],
        "self_excluded": "artifact-index.json",
    }
    index_raw = canonical(index)
    with (output / "artifact-index.json").open("xb") as stream:
        stream.write(index_raw)
    need({p.name for p in output.iterdir()} == {"aggregate-status.json", "artifact-index.json"},
         "EXACT_TWO_PUBLIC_FILES")
    verify_public_artifact_directory(output)
    return aggregate


def verify_public_artifact_directory(output: Path) -> dict[str, Any]:
    """Read the final upload directory and reject non-allowlisted files or fields."""
    output = Path(output)
    need(output.is_dir() and not output.is_symlink(), "PUBLIC_DIRECTORY_REGULAR")
    need({path.name for path in output.iterdir()} == {"aggregate-status.json", "artifact-index.json"},
         "EXACT_TWO_PUBLIC_FILES")
    raw = observe.regular(output / "aggregate-status.json")
    aggregate = json.loads(raw)
    index = json.loads(observe.regular(output / "artifact-index.json"))
    need(set(index) == {"schema", "public_projection_only", "raw_transcripts_uploaded",
                        "normalized_transcripts_uploaded", "ipa_uploaded", "private_errors_uploaded",
                        "target_text_uploaded", "phone_tokens_uploaded", "raw_observer_receipts_uploaded",
                        "files", "self_excluded"}, "PUBLIC_INDEX_FIELDS")
    need(index["schema"] == INDEX_SCHEMA and index["public_projection_only"] is True
         and all(index[key] is False for key in index if key.endswith("_uploaded"))
         and index["self_excluded"] == "artifact-index.json"
         and index["files"] == [{"path": "aggregate-status.json", "bytes": len(raw), "sha256": sha(raw)}],
         "PUBLIC_INDEX_BINDING")
    need(set(aggregate) == {"schema", "status", "diagnostic_only", "training_allowed", "product_promotion_allowed",
                           "calibration_locked_bytes_opened", "retry_count", "recovery_run", "original_source_run",
                           "source_artifacts", "source_evidence", "observer_summaries", "rows", "candidate_summary",
                           "source_group_summary", "observer_agreement", "gates", "source_generator_sha256",
                           "observer_code_sha256", "recovery_runner_sha256", "public_projection_code_sha256"},
         "PUBLIC_TOP_LEVEL_FIELDS")
    need(aggregate["schema"] == PUBLIC_SCHEMA and type(aggregate["rows"]) is list
         and len(aggregate["rows"]) in (0, 12), "PUBLIC_SCHEMA_AND_ROW_COUNT")
    need(set(aggregate["source_evidence"]) == {
        "source_status", "blind_source_status", "source_manifest_sha256", "blind_manifest_sha256",
        "blind_seal_sha256", "blind_seal_verified", "source_row_count", "evaluation_report_present",
        "evaluation_consistency", "counters_recomputed_from_raw_receipts"}, "PUBLIC_SOURCE_EVIDENCE_FIELDS")
    need(set(aggregate["observer_summaries"]) == set(PROVIDERS), "PUBLIC_SUMMARY_PROVIDERS")
    summary_fields = {"provider", "model", "runtime_versions", "python_version", "model_identity_verified",
                      "resolved_distributions_sha256", "requirements_sha256", "verified_asset_files_sha256",
                      "call_accounting", "environment", "initialization_failure_class", "private_diagnostic_sha256",
                      "observer_code_sha256", "model_lock_sha256", "result_sha256", "files_manifest_sha256",
                      "denominator", "terminal_receipt_present", "actual_forward_attempts", "attempts_lower_bound",
                      "attempts_upper_bound", "native_forward_returns", "native_returns_lower_bound",
                      "capture_receipts_lower_bound", "completed_count", "failed_count", "not_started_count",
                      "unknown_count", "status"}
    for provider, summary in aggregate["observer_summaries"].items():
        model, runtime = _model_identity(provider)
        need(set(summary) == summary_fields and summary["provider"] == provider
             and summary["model"] == model and summary["runtime_versions"] == runtime
             and summary["call_accounting"] == observe.CALL_ACCOUNTING
             and summary["status"] in SAFE_RUN_STATUSES, "PUBLIC_SUMMARY_FIELDS")
        need(all(summary[key] is None or _bounded_count(summary[key]) is not None
                 for key in COUNT_FIELDS + ("native_returns_lower_bound", "capture_receipts_lower_bound")),
             "PUBLIC_SUMMARY_COUNTER_TYPES")
        need(summary["python_version"] is None or (type(summary["python_version"]) is str
             and re.fullmatch(r"3\.12\.[0-9]+", summary["python_version"])), "PUBLIC_PYTHON_VERSION")
        need(summary["initialization_failure_class"] is None
             or summary["initialization_failure_class"] in INITIALIZATION_FAILURE_CLASSES,
             "PUBLIC_INITIALIZATION_FAILURE_CLASS")
        need(all(summary[key] is None or _safe_hash(summary[key]) is not None for key in (
            "resolved_distributions_sha256", "requirements_sha256", "verified_asset_files_sha256",
            "private_diagnostic_sha256")), "PUBLIC_RUNTIME_AND_DIAGNOSTIC_HASHES")
        environment = summary["environment"]
        need(set(environment) == {"receipt_sha256", "source_binding_verified", "stage", "status", "failure_code", "resources"}
             and environment["stage"] in ENVIRONMENT_STAGES | {"UNKNOWN"}
             and environment["status"] in ENVIRONMENT_STATUSES
             and environment["failure_code"] in ENVIRONMENT_FAILURES
             and type(environment["source_binding_verified"]) is bool,
             "PUBLIC_ENVIRONMENT_FIELDS")
        need(environment["receipt_sha256"] is None or _safe_hash(environment["receipt_sha256"]) is not None,
             "PUBLIC_ENVIRONMENT_RECEIPT_HASH")
        need(set(environment["resources"]) == set(RESOURCE_FIELDS)
             and all(value is None or type(value) is int and 0 <= value < 2**60
                     for value in environment["resources"].values()), "PUBLIC_ENVIRONMENT_RESOURCE_VALUES")
    need(set(aggregate["candidate_summary"]) <= set(CANDIDATES), "PUBLIC_CANDIDATE_KEYS")
    for summary in aggregate["candidate_summary"].values():
        need(set(summary) == set(CANDIDATE_FIELDS)
             and all(_bounded_count(value, 6) is not None for value in summary.values()),
             "PUBLIC_CANDIDATE_COUNTS")
    for group, summary in aggregate["source_group_summary"].items():
        need(_safe_hash(group) is not None and set(summary) == {
            "denominator", "four_observers_complete", "three_asr_exact_agreement",
            "independent_phoneme_support", "source_audio_quality_pass"}
             and all(_bounded_count(value) is not None for value in summary.values()), "PUBLIC_SOURCE_GROUP_COUNTS")
    need(set(aggregate["observer_agreement"]) == {"qwen_whisper", "qwen_parakeet", "whisper_parakeet"},
         "PUBLIC_PAIRWISE_KEYS")
    for summary in aggregate["observer_agreement"].values():
        need(set(summary) == {"comparable_count", "agreement_count", "disagreement_count", "unknown_count"}
             and all(_bounded_count(value) is not None for value in summary.values()), "PUBLIC_PAIRWISE_COUNTS")
    need(set(aggregate["gates"]) == {"observation_collection", "machine_pronunciation_gate", "naturalness_gate",
                                   "commercial_derivative_clearance", "scale_up_allowed", "scale_up_blockers"}
         and set(aggregate["gates"]["scale_up_blockers"]) <= SAFE_BLOCKERS, "PUBLIC_GATE_FIELDS")
    row_fields = {"id", "candidate", "source_group_sha256", "wav_sha256", "pcm_sha256",
                  "source_audio_quality_pass", "observers", "asr_pairwise_agreement",
                  "four_observers_complete", "three_asr_exact_agreement", "independent_phoneme_support"}
    for row in aggregate["rows"]:
        need(set(row) == row_fields and CLIP_ID_RE.fullmatch(row["id"])
             and row["candidate"] in CANDIDATES, "PUBLIC_ROW_FIELDS")
        need(all(_safe_hash(row[key]) is not None for key in ("source_group_sha256", "wav_sha256", "pcm_sha256")),
             "PUBLIC_ROW_HASH_FIELDS")
        need(set(row["observers"]) == set(PROVIDERS), "PUBLIC_ROW_PROVIDERS")
        for provider, observation in row["observers"].items():
            expected = {"status", "input_started", "forward_attempts", "forward_attempts_lower_bound",
                        "native_return_observed", "capture_sha256", "stage_receipt_sha256"}
            expected |= {"exact_ipa_support", "other_candidate_support"} if provider == "phoneme" else {"exact_text_match", "other_candidate_match"}
            need(set(observation) == expected and observation["status"] in SAFE_OBSERVER_STATUSES,
                 "PUBLIC_OBSERVER_ROW_FIELDS")
            need(set(observation["stage_receipt_sha256"]) == {"STARTED", "FORWARD_STARTED", "FORWARD_RETURNED", "CAPTURE"},
                 "PUBLIC_STAGE_HASH_FIELDS")
            need(all(value is None or _safe_hash(value) is not None
                     for value in observation["stage_receipt_sha256"].values()), "PUBLIC_STAGE_HASH_VALUES")
    forbidden = {"raw_transcript", "raw_transcripts", "normalized_transcript", "requested_text", "target_text",
                 "ipa", "phone_tokens", "normalized_ipa", "error", "initialization_error", "failure"}
    def check_keys(value):
        if type(value) is dict:
            need(not forbidden.intersection(value), "PRIVATE_FIELD_IN_PUBLIC_ARTIFACT")
            for child in value.values():
                check_keys(child)
        elif type(value) is list:
            for child in value:
                check_keys(child)
    check_keys(aggregate)
    return {"status": "PASS", "public_files": 2, "rows": len(aggregate["rows"]),
            "aggregate_sha256": sha(raw)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--blind-source", type=Path, required=True)
    parser.add_argument("--observers", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(observe.regular(PLAN_PATH))
    report = load_json(args.report)
    identity = current_identity()
    result = write_public_artifacts(
        args.output, report, plan, identity, args.source, args.blind_source, args.observers
    )
    print(json.dumps({
        "status": result["status"],
        "observation_collection": result["gates"]["observation_collection"],
        "machine_pronunciation_gate": result["gates"]["machine_pronunciation_gate"],
        "scale_up_allowed": result["gates"]["scale_up_allowed"],
        "public_files": ["aggregate-status.json", "artifact-index.json"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
