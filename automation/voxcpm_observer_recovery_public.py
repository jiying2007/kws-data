"""Build a strict aggregate-only public projection for the VoxCPM observer pilot.

Raw ASR transcripts, target text, IPA strings, phone tokens, raw receipts and exception
diagnostics stay on the ephemeral runner. Only two fixed-schema JSON files are uploaded.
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
PUBLIC_SCHEMA = "english-voxcpm-v7-public-aggregate-v1"
INDEX_SCHEMA = "english-voxcpm-v7-public-artifact-index-v1"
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
    "INCOMPLETE_SOURCE", "INCOMPLETE_BLIND_SOURCE", "READBACK_FAILED",
}
SAFE_BLOCKERS = {
    "FOUR_OBSERVER_COMPLETENESS", "THREE_ASR_EXACT_AGREEMENT",
    "INDEPENDENT_PHONEME_SUPPORT", "BLIND_HUMAN_NATURALNESS_REVIEW",
    "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW",
}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
RUN_ID_RE = re.compile(r"^[1-9][0-9]*$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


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
    return model, dict(sorted(runtime.items()))


def _observer_public_summary(provider: str, summary: Any, root: Path | None) -> dict[str, Any]:
    summary = summary if type(summary) is dict else {}
    model, runtime = _model_identity(provider)
    observer_root = None if root is None else root / provider
    return {
        "provider": provider,
        "model": model,
        "runtime_versions": runtime,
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
            need(type(row_id) is str and SAFE_ID_RE.fullmatch(row_id) is not None, "SAFE_ROW_ID")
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
                all(row["observers"][p].get("exact_text_match") is True
                    for p in ("qwen", "whisper", "parakeet"))
                for row in selected
            ),
            "independent_phoneme_support": sum(
                row["observers"]["phoneme"].get("exact_ipa_support") is True
                for row in selected
            ),
            "source_audio_quality_pass": sum(row.get("generation_status") == "success" for row in selected),
        }
    return per_candidate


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
        "repository": "jiying2007/kws-data",
        "commit": "665db462623ef877dd62e98ae2f96734d4fb6c08",
        "run_id": "46224271719",
        "run_attempt": "1",
        "event": "push",
    }, "FROZEN_ORIGINAL_VOXCPM_RUN")
    artifacts = {
        "full": _artifact_identity(plan["source_artifacts"]["full"]),
        "blind": _artifact_identity(plan["source_artifacts"]["blind"]),
    }
    report_valid = (
        type(report) is dict
        and report.get("schema") == EVALUATION_SCHEMA
        and report.get("run") == plan.get("source_run")
        and report.get("diagnostic_only") is True
        and report.get("training_allowed") is False
        and report.get("product_promotion_allowed") is False
        and report.get("calibration_locked_bytes_opened") is False
        and report.get("retry_count") == 0
    )
    report = report if report_valid else None
    source_status = report.get("source_status") if report else "UNKNOWN"
    blind_status = report.get("blind_source_status") if report else "UNKNOWN"
    source_status = source_status if source_status in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"
    blind_status = blind_status if blind_status in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"

    rows = report.get("rows") if report and type(report.get("rows")) is list else []
    candidate_summary: dict[str, dict[str, int]] = {}
    consistency = False
    if report and source_status == "PASS" and blind_status == "PASS":
        try:
            candidate_summary = _recompute_candidates(rows)
            all_complete = all(v["all_four_observers_complete"] == 6 for v in candidate_summary.values())
            all_asr = all(v["three_asr_exact_agreement"] == 6 for v in candidate_summary.values())
            all_phone = all(v["independent_phoneme_support"] == 6 for v in candidate_summary.values())
            observation_collection = "COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN"
            machine_gate = "PASS" if all_asr and all_phone else "NOT_PASSED"
            expected_status = "FOUR_OBSERVER_COLLECTION_COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN"
            expected_blockers = []
            if not all_complete:
                expected_blockers.append("FOUR_OBSERVER_COMPLETENESS")
            if not all_asr:
                expected_blockers.append("THREE_ASR_EXACT_AGREEMENT")
            if not all_phone:
                expected_blockers.append("INDEPENDENT_PHONEME_SUPPORT")
            expected_blockers.extend(("BLIND_HUMAN_NATURALNESS_REVIEW", "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"))
            consistency = (
                report.get("observation_collection") == observation_collection
                and report.get("machine_pronunciation_gate") == machine_gate
                and report.get("status") == expected_status
                and report.get("candidate_summary") == candidate_summary
                and report.get("scale_up_allowed") is False
            )
            if not consistency:
                all_complete = all_asr = all_phone = False
        except (ValueError, TypeError, KeyError):
            all_complete = all_asr = all_phone = False
            observation_collection = "INCOMPLETE_OR_UNKNOWN"
            machine_gate = "NOT_PASSED"
            expected_blockers = ["FOUR_OBSERVER_COMPLETENESS", "THREE_ASR_EXACT_AGREEMENT",
                                 "INDEPENDENT_PHONEME_SUPPORT", "BLIND_HUMAN_NATURALNESS_REVIEW",
                                 "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"]
            candidate_summary = {}
    else:
        all_complete = all_asr = all_phone = False
        observation_collection = "INCOMPLETE_OR_UNKNOWN"
        machine_gate = "NOT_PASSED"
        expected_blockers = ["FOUR_OBSERVER_COMPLETENESS", "THREE_ASR_EXACT_AGREEMENT",
                             "INDEPENDENT_PHONEME_SUPPORT", "BLIND_HUMAN_NATURALNESS_REVIEW",
                             "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"]

    summaries = report.get("observer_summaries", {}) if report else {}
    public_observers = {
        provider: _observer_public_summary(provider, summaries.get(provider), observer_root)
        for provider in PROVIDERS
    }
    # Cross-check terminal observer counters against the independently reconstructed row statuses.
    if report and candidate_summary:
        for provider in PROVIDERS:
            summary = summaries.get(provider, {})
            statuses = [row["observers"][provider].get("status") for row in rows]
            if type(summary) is not dict:
                consistency = False
                continue
            for field, expected in (
                ("completed_count", statuses.count("success")),
                ("failed_count", statuses.count("failed")),
                ("unknown_count", statuses.count("unknown") + statuses.count("missing")),
            ):
                if summary.get(field) != expected:
                    consistency = False
            if summary.get("terminal_receipt_present") is True:
                if summary.get("not_started_count") != statuses.count("not_started"):
                    consistency = False
            if summary.get("denominator") != 12:
                consistency = False
            if (summary.get("terminal_receipt_present") is not True
                    or summary.get("actual_forward_attempts") != 12
                    or summary.get("native_forward_returns") != 12
                    or summary.get("completed_count") != 12):
                consistency = False
        if not consistency:
            all_complete = all_asr = all_phone = False
            observation_collection = "INCOMPLETE_OR_UNKNOWN"
            machine_gate = "NOT_PASSED"
            expected_blockers = ["FOUR_OBSERVER_COMPLETENESS", "THREE_ASR_EXACT_AGREEMENT",
                                 "INDEPENDENT_PHONEME_SUPPORT", "BLIND_HUMAN_NATURALNESS_REVIEW",
                                 "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"]

    final_status = "FOUR_OBSERVER_COLLECTION_COMPLETE" if all_complete and consistency else "INCOMPLETE_OR_UNKNOWN"
    return {
        "schema": PUBLIC_SCHEMA,
        "status": final_status,
        "diagnostic_only": True,
        "training_allowed": False,
        "product_promotion_allowed": False,
        "calibration_locked_bytes_opened": False,
        "retry_count": 0,
        "recovery_run": recovery_identity,
        "original_source_run": source_run,
        "source_artifacts": artifacts,
        "source_evidence": {
            "source_status": source_status,
            "blind_source_status": blind_status,
            "source_manifest_sha256": file_sha(None if source_root is None else source_root / "SOURCE.json"),
            "blind_manifest_sha256": file_sha(None if blind_source_root is None else blind_source_root / "BLIND_SOURCE.json"),
            "source_row_count": 12,
            "evaluation_report_present": report is not None,
            "evaluation_consistency": "PASS" if consistency else "UNKNOWN_OR_FAIL",
        },
        "observer_summaries": public_observers,
        "candidate_summary": candidate_summary,
        "gates": {
            "observation_collection": observation_collection,
            "machine_pronunciation_gate": machine_gate,
            "naturalness_gate": "REQUIRES_BLIND_HUMAN_LISTENING",
            "commercial_derivative_clearance": "NOT_ASSERTED_LEGAL_REVIEW_REQUIRED",
            "scale_up_allowed": False,
            "scale_up_blockers": expected_blockers,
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
    return aggregate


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
