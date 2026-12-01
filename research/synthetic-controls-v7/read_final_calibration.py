"""Rebuild the public G1 stop receipt from a restored sealed calibration archive."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automation"))
import final_ipa_evaluate as e
import final_ipa_score as s


def project(root, registration_path):
    reg = e.read(registration_path)
    pin = reg["preregistered"]["scorer_calibration"]["design_sha256"]
    manifest = root / "controls/blind/manifest.json"
    design, pcm, receipts, ff = e.read_native(root, root / "design.json", pin)
    s.require(design["role"] == "scorer_calibration" and design["batch_id"] ==
              reg["preregistered"]["scorer_calibration"]["batch_id"] and
              s.file_hash(manifest) == reg["calibration_source"]["manifest_sha256"] and
              reg["worker_sha256"] == s.object_hash(e.expected_worker()), "pre-registration mismatch")
    thresholds, counts = s.fit_grid(design, ff)
    s.require(thresholds is None and not (root / "assessment/THRESHOLDS.json").exists(),
              "a calibrated scorer requires a different evidence report")
    engines = set(r["engine"] for r in design["rows"])
    per_engine = {}
    for engine in sorted(engines):
        own = [(r["condition_id"], f) for r, f in zip(design["rows"], ff, strict=True)
               if r["engine"] == engine and r["condition_id"] in s.NAMED]
        strict_rank = [f for c, f in own if c == f["winner"] and f["margin"] > 0]
        per_engine[engine] = {
            "planned_named": len(own),
            "own_strict_first_of_eight": len(strict_rank),
            "free_decode_has_registered_prefix": sum(f["free_segments"].startswith(s.P["prefix"]) for _, f in own),
            "own_strict_first_with_all_key_positions_covered": sum(f["key_frames"] > 0 for f in strict_rank),
            "max_own_named_supported_across_zero_false_accept_settings": 0,
        }
    for threshold in s.grid():
        predicted = [s.decide(f, threshold)[0] for f in ff]
        if any(p in s.NAMED and p != r["condition_id"] for r, p in zip(design["rows"], predicted)):
            continue
        for engine, stats in per_engine.items():
            correct = sum(r["engine"] == engine and p in s.NAMED and p == r["condition_id"]
                          for r, p in zip(design["rows"], predicted))
            k = "max_own_named_supported_across_zero_false_accept_settings"
            stats[k] = max(stats[k], correct)
    # Reconstruct every field from the frozen input, worker, outputs and code.
    cal = {"schema": "kws-final-ipa-calibration-v1", "batch_id": design["batch_id"],
           "role": design["role"], "scorer_sha256": s.scorer_hash(),
           "protocol_sha256": s.file_hash(s.REGISTRY), "design_sha256": pin,
           "planned_rows": len(design["rows"]), "receipt_count": sum(map(len, receipts.values())),
           "receipt_set_sha256": s.object_hash(receipts), "passed": False, "counts": counts,
           "planned_named_rows_per_engine": {k: x["planned_named"] for k, x in per_engine.items()}}
    stop_receipt = root / "assessment/CALIBRATION.json"
    s.require(cal == e.read(stop_receipt) and reg["scorer_sha256"] == cal["scorer_sha256"]
              and reg["protocol_sha256"] == cal["protocol_sha256"], "frozen receipt readback")
    return {"schema": "kws-final-ipa-calibration-stop-public-v1",
            "scope": "synthetic-only registered scorer calibration",
            "registration_file_sha256": s.file_hash(registration_path),
            "native_calibration_file_sha256": s.file_hash(stop_receipt),
            "manifest_sha256": s.file_hash(manifest), "worker_sha256": reg["worker_sha256"],
            "independent_pcm": len(set(pcm.values())),
            "provider_native_attempts_returns_captures": {
                p: {k: len(receipts) for k in ("attempts", "returns", "captures")} for p in s.P["observers"]},
            "calibration": cal, "named_diagnostics": per_engine,
            "decision": "STOP_NO_CALIBRATED_ACOUSTIC_SCORER",
            "blind_role": {"registered_rows": reg["preregistered"]["scorer_blind"]["planned_rows"],
                          "design_sha256": reg["preregistered"]["scorer_blind"]["design_sha256"],
                          "state": "RESERVED_NOT_GENERATED", "generated_under_this_registration": 0},
            "downstream_counts_basis": "Execution owner ledger at this registration stop; scoped to new study work.",
            "subsequent_actions_under_this_registration": {
                "voxcpm_comparison_or_confirmation_rows": 0, "formal_training_corpus_rows": 0,
                "optimization_updates": 0, "kws_working_points": 0, "board_trials": 0},
            "research_winner": None}


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("private_calibration_run", type=Path)
    a.add_argument("registered_sources", type=Path)
    args = a.parse_args()
    print(json.dumps(project(args.private_calibration_run, args.registered_sources),
                     ensure_ascii=False, sort_keys=True, indent=2))
