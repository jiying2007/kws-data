"""Independent, model-free readback of sealed VoxCPM observer receipts.

The blind seal is created before the full source is downloaded. Evaluation first
checks that seal, then reads labels, and derives all counters from native receipts.
Private text never belongs in the public projection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import english_voxcpm_v7_generate as generate
import english_voxcpm_v7_observe as observe

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / ".github/triggers/voxcpm-v7-pilot-plan.json"
PROVIDERS = ("qwen", "whisper", "parakeet", "phoneme")
TEXT_PROVIDERS = PROVIDERS[:3]
PAIRS = (("qwen", "whisper"), ("qwen", "parakeet"), ("whisper", "parakeet"))
SEAL_SCHEMA = "english-voxcpm-v7-blind-observer-seal-v1"


def need(value, code):
    if not value:
        raise ValueError(code)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def read(path):
    return json.loads(observe.regular(path))


def normalize_text(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def normalize_ipa(tokens):
    value = "".join(tokens) if isinstance(tokens, list) else str(tokens or "")
    return (value.replace("/", "").replace("ˈ", "").replace("ˌ", "")
            .replace(".", "").replace(" ", "").replace("ɹ", "r"))


def expected_ipa(candidate):
    need(candidate in ("MERO", "VOSEN"), "FIXED_CANDIDATE")
    return "heɪmɛroʊ" if candidate == "MERO" else "heɪvoʊsən"


def _files_for_seal(root):
    root = Path(root)
    need(root.is_dir() and not any(p.is_symlink() for p in (root, *root.parents)),
         "REGULAR_SEALED_OBSERVER_DIRECTORY")
    files = []
    for path in sorted(root.rglob("*")):
        need(not path.is_symlink(), "NO_SEAL_SYMLINK")
        if path.is_file():
            raw = observe.regular(path)
            files.append({"path": path.relative_to(root).as_posix(),
                          "bytes": len(raw), "sha256": sha(raw)})
    return files


def _blind_seal_value(blind_source_root, observer_roots, identity):
    """Read only blind audio and observer files; never load full source labels."""
    generate.validate_blind_source(blind_source_root, identity)
    need(set(observer_roots) == set(PROVIDERS), "FOUR_SEALED_OBSERVER_ROOTS")
    snapshots = {}
    for provider in PROVIDERS:
        root = observer_roots[provider]
        need(root is not None, "OBSERVER_EXECUTION_NOT_TERMINAL")
        root = Path(root)
        # An explicit UNOBSERVED receipt remains UNKNOWN. A half-written process
        # directory is not terminal and must not unlock labels.
        need(((root / "RESULT.json").is_file() and (root / "FILES.json").is_file())
             or (root / "UNOBSERVED.json").is_file(), "OBSERVER_EXECUTION_NOT_TERMINAL")
        snapshots[provider] = {"files": _files_for_seal(root)}
    return {"schema": SEAL_SCHEMA, "source_run": identity,
            "blind_manifest_sha256": sha(observe.regular(Path(blind_source_root) / "BLIND_SOURCE.json")),
            "providers": list(PROVIDERS), "observers": snapshots,
            "full_labels_loaded": False, "new_model_calls": 0}


def seal_observers(blind_source_root, observer_roots, output_path, identity):
    """Seal all four completed execution directories before releasing labels."""
    output_path = Path(output_path)
    need(not output_path.exists() and output_path.parent.is_dir(), "FRESH_BLIND_SEAL")
    value = _blind_seal_value(blind_source_root, observer_roots, identity)
    raw = canonical(value)
    with output_path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    output_path.chmod(0o400)
    return {"schema": SEAL_SCHEMA, "sha256": sha(raw), "providers": 4,
            "new_model_calls": 0}


def verify_seal(blind_source_root, observer_roots, seal_path, identity):
    need(seal_path is not None, "BLIND_SEAL_REQUIRED_BEFORE_LABELS")
    raw = observe.regular(seal_path)
    need(json.loads(raw) == _blind_seal_value(blind_source_root, observer_roots, identity),
         "SEALED_BLIND_RECEIPTS_UNCHANGED")
    return {"status": "PASS", "sha256": sha(raw), "new_model_calls": 0}


def _fallback_summary(provider, root, blind_rows, identity):
    """Keep proven stage lower bounds even if full readback rejects a directory."""
    attempts = returned = captures = 0
    for row in blind_rows:
        directory = None if root is None else Path(root) / "rows" / row["id"]
        def valid(filename):
            if directory is None or not (directory / filename).is_file():
                return False
            try:
                receipt = read(directory / filename)
                return all(receipt.get(k) == v for k, v in {
                    "provider": provider, "id": row["id"], "run": identity,
                    "input_pcm_sha256": row["pcm_sha256"],
                    "input_wav_sha256": row["wav_sha256"],
                    "observer": observe.identity(provider),
                }.items())
            except (OSError, ValueError, KeyError, TypeError):
                return False
        started = valid("STARTED.json")
        forward = started and valid("FORWARD_STARTED.json")
        returned_row = forward and valid("FORWARD_RETURNED.json")
        attempts += int(forward)
        returned += int(returned_row)
        captures += int(returned_row and valid("CAPTURE.json"))
    return {"provider": provider, "status": "READBACK_FAILED", "denominator": 12,
            "terminal_receipt_present": False, "actual_forward_attempts": None,
            "attempts_lower_bound": attempts, "attempts_upper_bound": 12,
            "native_forward_returns": None, "native_returns_lower_bound": returned,
            "capture_receipts_lower_bound": captures, "completed_count": None,
            "failed_count": None, "not_started_count": None, "unknown_count": 12}


def _row_result(row, observations):
    item = {key: row.get(key) for key in (
        "id", "candidate", "requested_text", "ipa", "speed", "tempo_factor", "source_role",
        "source_group_id", "wav_sha256", "pcm_sha256", "generation_status")}
    item["observers"] = {}
    other = "Hey Vosen." if row["candidate"] == "MERO" else "Hey Mero."
    for provider in PROVIDERS:
        observed = observations[provider].get(row["id"], {})
        success = observed.get("status") == "success"
        value = {"status": observed.get("status", "unknown"),
                 "input_started": observed.get("input_started"),
                 "forward_attempts": observed.get("forward_attempts"),
                 "forward_attempts_lower_bound": observed.get("forward_attempts_lower_bound"),
                 "native_return_observed": observed.get("native_return_observed"),
                 "capture_sha256": observed.get("capture_sha256")}
        if provider == "phoneme":
            tokens = observed.get("phone_tokens")
            normalized = normalize_ipa(tokens) if success else None
            value.update(phone_tokens=tokens, normalized_ipa=normalized,
                         exact_ipa_support=bool(normalized == expected_ipa(row["candidate"])) if success else None,
                         other_candidate_support=bool(normalized == expected_ipa(
                             "VOSEN" if row["candidate"] == "MERO" else "MERO")) if success else None)
        else:
            transcript = observed.get("raw_transcript")
            normalized = normalize_text(transcript or "") if success else None
            value.update(raw_transcript=transcript, normalized_transcript=normalized,
                         exact_text_match=bool(normalized == normalize_text(row["requested_text"])) if success else None,
                         other_candidate_match=bool(normalized == normalize_text(other)) if success else None)
        item["observers"][provider] = value
    item["four_observers_complete"] = all(item["observers"][p]["status"] == "success" for p in PROVIDERS)
    item["three_asr_exact_agreement"] = all(
        item["observers"][p].get("exact_text_match") is True for p in TEXT_PROVIDERS)
    item["independent_phoneme_support"] = item["observers"]["phoneme"].get("exact_ipa_support") is True
    item["asr_pairwise_agreement"] = {
        left + "_" + right: (
            item["observers"][left]["normalized_transcript"] == item["observers"][right]["normalized_transcript"]
            if all(item["observers"][p]["status"] == "success" for p in (left, right)) else None
        ) for left, right in PAIRS
    }
    return item


def summarize_rows(rows):
    return {
        "denominator": len(rows),
        "all_four_observers_complete": sum(r["four_observers_complete"] for r in rows),
        "three_asr_exact_agreement": sum(r["three_asr_exact_agreement"] for r in rows),
        "independent_phoneme_support": sum(r["independent_phoneme_support"] for r in rows),
        "source_audio_quality_pass": sum(r["generation_status"] == "success" for r in rows),
    }


def evaluate(source_root, blind_source_root, observer_roots, output, identity, seal_path=None):
    plan = read(PLAN)
    observe.source_check(plan)
    report = {"schema": "english-voxcpm-v7-pilot-evaluation-v1", "run": identity,
              "diagnostic_only": True, "training_allowed": False, "product_promotion_allowed": False,
              "calibration_locked_bytes_opened": False, "retry_count": 0, "providers": list(PROVIDERS),
              "source_status": "UNKNOWN", "observer_summaries": {}, "rows": []}
    def finish():
        return write_report(output, report) if output is not None else report
    try:
        report["blind_seal"] = verify_seal(blind_source_root, observer_roots, seal_path, identity)
    except Exception as exc:
        report.update(status="INCOMPLETE_BLIND_SEAL", blind_seal={"status": "FAIL", "sha256": None},
                      error=type(exc).__name__ + ": " + str(exc)[:1500],
                      scale_up_allowed=False, naturalness_gate="NOT_RUN")
        return finish()
    try:
        source, successful = generate.validate_source(source_root, identity)
        report["source_status"] = "PASS"
        report["source"] = {"schema": source["schema"], "plan_sha256": source["plan_sha256"],
                            "donor_artifact": source["donor_artifact"], "tts": source["tts"],
                            "historical_duplicate_check": source["historical_duplicate_check"],
                            "historical_audio_members_opened": False, "successful_rows": len(successful)}
    except Exception as exc:
        report.update(status="INCOMPLETE_SOURCE", error=type(exc).__name__ + ": " + str(exc)[:1500],
                      scale_up_allowed=False, naturalness_gate="NOT_RUN")
        return finish()
    try:
        _, blind_rows = generate.validate_blind_source(blind_source_root, identity)
        need(observe.regular(Path(source_root) / "BLIND_SOURCE.json")
             == observe.regular(Path(blind_source_root) / "BLIND_SOURCE.json"), "FULL_BLIND_MANIFEST_IDENTICAL")
        need({(r["id"], r["wav_sha256"], r["pcm_sha256"]) for r in source["rows"]}
             == {(r["id"], r["wav_sha256"], r["pcm_sha256"]) for r in blind_rows}, "FULL_BLIND_AUDIO_JOIN")
        report["blind_source_status"] = "PASS"
    except Exception as exc:
        report.update(status="INCOMPLETE_BLIND_SOURCE", blind_source_status="FAIL",
                      error=type(exc).__name__ + ": " + str(exc)[:1500],
                      scale_up_allowed=False, naturalness_gate="NOT_RUN")
        return finish()

    observations = {}
    for provider in PROVIDERS:
        root = observer_roots.get(provider)
        try:
            result = observe.readback(provider=provider, source_root=blind_source_root,
                                      observer_root=root, plan=plan, run_identity=identity)
            report["observer_summaries"][provider] = result["summary"]
            observations[provider] = {row["id"]: row for row in result["rows"]}
        except Exception as exc:
            report["observer_summaries"][provider] = _fallback_summary(provider, root, blind_rows, identity)
            report["observer_summaries"][provider]["error"] = type(exc).__name__ + ": " + str(exc)[:1200]
            observations[provider] = {}
    report["rows"] = [_row_result(row, observations) for row in source["rows"]]
    per_candidate = {candidate: summarize_rows([r for r in report["rows"] if r["candidate"] == candidate])
                     for candidate in ("MERO", "VOSEN")}
    need(all(summary["denominator"] == 6 for summary in per_candidate.values()), "SIX_ROWS_EACH_CANDIDATE")
    report["candidate_summary"] = per_candidate
    report["source_group_summary"] = {
        sha(group.encode()): summarize_rows([r for r in report["rows"] if r["source_group_id"] == group])
        for group in sorted({r["source_group_id"] for r in report["rows"]})
    }
    report["observer_agreement"] = {
        left + "_" + right: {
            "comparable_count": sum(r["asr_pairwise_agreement"][left + "_" + right] is not None for r in report["rows"]),
            "agreement_count": sum(r["asr_pairwise_agreement"][left + "_" + right] is True for r in report["rows"]),
            "disagreement_count": sum(r["asr_pairwise_agreement"][left + "_" + right] is False for r in report["rows"]),
            "unknown_count": sum(r["asr_pairwise_agreement"][left + "_" + right] is None for r in report["rows"]),
        } for left, right in PAIRS
    }
    all_complete = all(summary["all_four_observers_complete"] == 6 for summary in per_candidate.values())
    all_complete = all_complete and all(
        summary.get("terminal_receipt_present") is True and summary.get("actual_forward_attempts") == 12
        and summary.get("native_forward_returns") == 12 and summary.get("completed_count") == 12
        for summary in report["observer_summaries"].values())
    all_asr = all(summary["three_asr_exact_agreement"] == 6 for summary in per_candidate.values())
    all_phone = all(summary["independent_phoneme_support"] == 6 for summary in per_candidate.values())
    report["observation_collection"] = "COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN"
    report["machine_pronunciation_gate"] = "PASS" if all_complete and all_asr and all_phone else "NOT_PASSED"
    report["naturalness_gate"] = "REQUIRES_BLIND_HUMAN_LISTENING"
    report["commercial_derivative_clearance"] = "NOT_ASSERTED_LEGAL_REVIEW_REQUIRED"
    report["scale_up_allowed"] = False
    report["scale_up_blockers"] = []
    if not all_complete:
        report["scale_up_blockers"].append("FOUR_OBSERVER_COMPLETENESS")
    if not all_asr:
        report["scale_up_blockers"].append("THREE_ASR_EXACT_AGREEMENT")
    if not all_phone:
        report["scale_up_blockers"].append("INDEPENDENT_PHONEME_SUPPORT")
    report["scale_up_blockers"].extend(("BLIND_HUMAN_NATURALNESS_REVIEW", "COMMERCIAL_DERIVATIVE_RIGHTS_REVIEW"))
    report["status"] = "FOUR_OBSERVER_COLLECTION_COMPLETE" if all_complete else "INCOMPLETE_OR_UNKNOWN"
    return finish()


def write_report(output, report):
    output = Path(output)
    need(not output.exists(), "FRESH_EVALUATION_OUTPUT")
    output.mkdir(parents=True, mode=0o700)
    raw = canonical(report)
    with (output / "PILOT_EVALUATION.json").open("xb") as stream:
        stream.write(raw)
    with (output / "FILES.json").open("xb") as stream:
        stream.write(canonical({"schema": "english-voxcpm-v7-evaluation-files-v1",
                                "files": [{"path": "PILOT_EVALUATION.json", "bytes": len(raw), "sha256": sha(raw)}],
                                "self_excluded": "FILES.json"}))
    return report


def main():
    if sys.argv[1:2] == ["composite-ipa-v7"]:
        from final_ipa_seventh_private_bundle import main as seventh_main
        raise SystemExit(seventh_main(sys.argv[2:]))
    if sys.argv[1:2] == ["composite-ipa"]:
        from final_ipa_private_bundle import main as composite_main
        raise SystemExit(composite_main(sys.argv[2:]))
    if sys.argv[1:2] == ["segmental-ipa"]:
        import runpy
        entry = ROOT / "research/segmental-ipa-v5/evaluate.py"
        raise SystemExit(runpy.run_path(str(entry))["main"](sys.argv[2:]))
    if sys.argv[1:2] == ["contrastive-ipa"]:
        import runpy
        entry = ROOT / "research/contrastive-ipa-v4/evaluate.py"
        raise SystemExit(runpy.run_path(str(entry))["main"](sys.argv[2:]))
    if sys.argv[1:2] == ["acoustic-ipa"]:
        import runpy
        entry = ROOT / "research/acoustic-ipa-v3/evaluate.py"
        raise SystemExit(runpy.run_path(str(entry))["main"](sys.argv[2:]))
    if sys.argv[1:2] == ["aligned-ipa"]:
        import runpy
        entry = ROOT / "research/aligned-ipa-v2/evaluate.py"
        raise SystemExit(runpy.run_path(str(entry))["main"](sys.argv[2:]))
    if sys.argv[1:2] == ["final-ipa"]:
        from final_ipa_release import main as evaluate_final
        raise SystemExit(evaluate_final(sys.argv[2:]))
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--blind-source", type=Path, required=True)
    parser.add_argument("--observers", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identity = {"repository": os.environ["GITHUB_REPOSITORY"], "commit": os.environ["GITHUB_SHA"],
                "run_id": os.environ["GITHUB_RUN_ID"], "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
                "event": os.environ["GITHUB_EVENT_NAME"]}
    roots = {provider: args.observers / provider for provider in PROVIDERS}
    result = evaluate(args.source, args.blind_source, roots, args.output, identity, args.seal)
    print(json.dumps({"status": result["status"], "observation_collection": result.get("observation_collection"),
                      "machine_pronunciation_gate": result.get("machine_pronunciation_gate"),
                      "scale_up_allowed": result.get("scale_up_allowed")}, sort_keys=True))


if __name__ == "__main__":
    main()
